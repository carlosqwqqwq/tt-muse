// This module is compiled only for the library test binary. Measurements call
// exactly the public Card prefill path. Downloads and validation are untimed.
use super::*;
use crate::{
    safetensors::{Store, V, default_model_dir},
    tokenizer::Tokenizer,
};
use std::{env, fs, path::PathBuf, time::Instant};

#[test]
fn live_kv_bytes() {
    for (n, bytes) in [(512, 14_483_456), (4096, 72_417_280)] {
        let regions = full_regions(false, n);
        assert_eq!(regions.0.iter().map(|r| r.2).sum::<u32>(), bytes);
        // Check coalescing never aliases parallel live regions.
        let sorted = regions.coalesce();
        for pair in sorted.0.windows(2) {
            let [(b, a, size), (bb, aa, _)] = pair else {
                unreachable!()
            };
            assert!(b != bb || a + size < *aa);
        }
    }
}

#[test]
fn partial_pack_and_wrapped_swa_history() {
    for (million, capacity, row_block, global) in [
        (false, 262144, 1_810_432, 26 * BLOCK),
        (true, CTX_1M, 1_597_440, 26 * BLOCK_BFP4),
    ] {
        let bytes = |end| {
            live_regions(million, end, end)
                .coalesce()
                .0
                .into_iter()
                .map(|r| u64::from(r.2))
                .sum::<u64>()
        };
        assert_eq!(bytes(1), row_block);
        assert_eq!(bytes(63), bytes(64));
        assert_eq!(bytes(520), row_block * 9);
        assert_eq!(bytes(2049), bytes(2048) + u64::from(global));
        assert_eq!(bytes(capacity - 1), bytes(capacity));
    }
}

#[test]
fn short_raw_rows_and_million_end() {
    for (packed, n) in [(0, 2), (0, 127), (0, 256), (256, 383), (512, 640)] {
        let live = live_regions(false, n, packed).coalesce();
        let size = live.0.iter().map(|r| u64::from(r.2)).sum::<u64>();
        let cache = u64::from(packed / 64) * 52 * 2 * 17_408;
        assert_eq!(size, cache + 52 * 2048 * u64::from(n - packed));
        for pair in live.0.windows(2) {
            assert!(pair[0].0 != pair[1].0 || pair[0].1 + pair[0].2 < pair[1].1);
        }
    }
    let end = live_regions(true, CTX_1M, CTX_1M).coalesce();
    assert_eq!(end.0.len(), 8);
    for (b, (bank, addr, bytes)) in end.0.into_iter().enumerate() {
        assert_eq!((bank, addr, bytes), (b as u32, KV_1M, BANK_1M));
    }
}

fn live_regions(million: bool, n: u32, packed: u32) -> Regions {
    assert!(packed <= n);
    let mut regions = full_regions(million, packed);
    if packed != n {
        assert!(!million && n < 1152);
        for layer in 0..52 {
            for p in packed..n {
                let (bank, addr) = crate::ondevice_attn::address(layer, p);
                regions.add(bank, addr, 2048);
            }
        }
    }
    regions
}

fn full_regions(million: bool, n: u32) -> Regions {
    let mut ret = Regions::default();
    let count = n.div_ceil(64);
    for l in 0..52 {
        let blocks = if l % 4 == 3 { count } else { count.min(32) };
        for b in 0..blocks {
            for g in 0..2 {
                ret.add(
                    packed_bank(l, g, b),
                    kv_address(million, l, b),
                    kv_bytes(million, l),
                );
            }
        }
    }
    ret
}

// K rows in a face share an exponent and BFP4 lanes can share a byte.
// Compare the full touched panel, including all unused lanes. Give those
// lanes a deterministic initial value in both arms before any prefix runs.
// An old SWA row at a wrapped address will be populated by the real prompt.
fn clear_partial(c: &mut Card, million: bool, end: u32) {
    assert_eq!(c.pos, 0);
    if end.is_multiple_of(64) {
        return;
    }
    let b = end / 64;
    let mut regions = Regions::default();
    let mut size = 0;
    for l in 0..52 {
        for g in 0..2 {
            let n = kv_bytes(million, l);
            regions.add(packed_bank(l, g, b), kv_address(million, l, b), n);
            size += n as usize;
        }
    }
    Image {
        regions,
        data: vec![0; size],
    }
    .restore(c);
}

// Force cold packer mask and unpacker face width without a board reset.
// Launch only as a diagnostic, outside the timed region.
#[tt_bare::tile]
mod cold_mask {
    #[brisc]
    fn r0(_: u32, _: u32) -> u32 {
        0
    }
    #[trisc0]
    fn r2(_: u32, _: u32) -> u32 {
        unsafe {
            crate::tt_bare::tensix::cfg(24, 0);
            crate::tt_bare::tensix::cfg(28, 0);
            crate::tt_bare::tensix::cfg(86, 0);
        }
        crate::tt_bare::fence();
        0
    }
}

fn num(name: &str, init: usize) -> usize {
    env::var(name).map_or(init, |s| s.parse().unwrap())
}

fn feed(
    c: &mut Card,
    m: &crate::safetensors::Model<'_>,
    ids: &[usize],
    pos: usize,
) -> (usize, Vec<f32>) {
    c.greedy = false;
    let (offset, mut z) = c.long_prefix(m, ids);
    if offset != ids.len() {
        z = c.prefill_prompt(m, &ids[offset..], true);
    }
    assert_eq!(c.pos, pos + ids.len());
    (offset, z)
}

#[test]
#[ignore = "exclusive P150a, requires PEAK_DIR and local checkpoint"]
fn measure() {
    let out = PathBuf::from(env::var_os("PEAK_DIR").unwrap());
    let dir = env::var_os("PEAK_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(default_model_dir);
    let n = num("PEAK_N", 512);
    let dummy_to = num("PEAK_DUMMY_TO", 0);
    let prefix = if dummy_to == 0 {
        num("PEAK_PREFIX", 0)
    } else {
        assert_eq!(num("PEAK_PREFIX", 0), 0);
        // Leave space for decode when measuring the final context window.
        assert!(dummy_to.is_power_of_two() || dummy_to.is_multiple_of(512));
        assert!(dummy_to > n && n.is_power_of_two() && n >= 64);
        dummy_to - n
    };
    let steps = num("PEAK_STEPS", 3);
    let million = env::var("MUSE_KV").as_deref() == Ok("bfp4");
    let taps = num("PEAK_TAPS", 0) != 0;
    let tok = Tokenizer::load(&dir);
    let prompt = fs::read_to_string(out.join("prompt.txt")).unwrap();
    let seq = tok.encode(&prompt);
    assert!(n > 0 && steps > 0 && !seq.is_empty());
    // Only the appended IDs are real inputs in a synthetic-depth run.
    // Keep their positions in the source token stream consistent with
    // the corresponding suffix of a full request.
    let skipped = if dummy_to == 0 { 0 } else { prefix };
    let phase = skipped % seq.len();
    let ids: Vec<usize> = seq.into_iter().cycle().skip(phase).take(prefix + n - skipped).collect();
    let words = |values: &[usize]| {
        values
            .iter()
            .flat_map(|&x| (x as u32).to_le_bytes())
            .collect::<Vec<_>>()
    };
    fs::write(out.join("input.u32"), words(&ids)).unwrap();
    let load = Instant::now();
    let store = Store::open(&dir);
    let model = store.model();
    let mut c = Card::load_with_kv(&model, million);
    eprintln!("card_load_ns={}", load.elapsed().as_nanos());
    assert!(
        prefix + n + steps - 1 <= c.limit(),
        "requested decode exceeds context"
    );
    let repeat = num("PEAK_REPEAT", 1);
    for round in 0..repeat {
        c.reset();
        if num("PEAK_DUMP", 0) != 0 && round == 0 {
            clear_partial(&mut c, million, prefix as u32);
            clear_partial(&mut c, million, (prefix + n) as u32);
        }
        if dummy_to != 0 {
            let t = Instant::now();
            let panels = c.seed_dummy_prefix(prefix);
            eprintln!("dummy_history pos={prefix} elapsed_ns={}", t.elapsed().as_nanos());
            if round == 0 {
                fs::write(out.join("dummy.panels"), panels).unwrap();
            }
        } else if prefix != 0 {
            let t = Instant::now();
            feed(&mut c, &model, &ids[..prefix], 0);
            c.report("history", t.elapsed().as_secs_f32());
        }
        c.configure_taps_range(taps, prefix, n + prefix);
        if num("PEAK_COLD", 0) != 0 {
            cold_mask(&mut c.device, &[1; 120]).unwrap();
        }
        let trace = env::var_os("PEAK_TRACE");
        if let Some(path) = &trace {
            crate::perfetto::start(path).unwrap();
        }
        let power_path = env::var_os("PEAK_POWER").map(PathBuf::from);
        if power_path.is_some() {
            crate::p150a::power::start(&mut c.device);
        }
        // Short single prompts may take less than two ARC heartbeats.
        // For a sustained power trace, reset the logical KV position for
        // each independent prompt, with no decode or disk I/O in between.
        let passes = num("PEAK_POWER_PASSES", 1);
        assert!(passes > 0 && (passes == 1 ||
            (prefix == 0 && !taps && power_path.is_some() && repeat == 1)));
        let begin = Instant::now();
        let (long, mut z) = feed(&mut c, &model, &ids[prefix - skipped..], prefix);
        for _ in 1..passes {
            c.reset();
            let (route, next) = feed(&mut c, &model, &ids, 0);
            assert_eq!(route,long);
            assert!(z.iter().zip(&next).all(|(a,b)| a.to_bits()==b.to_bits()));
            z=next;
        }
        let dt = begin.elapsed();
        if let Some(path) = power_path {
            crate::p150a::power::finish(&mut c.device,&path);
        }
        if trace.is_some() {
            crate::perfetto::finish().unwrap();
        }
        assert_eq!(z.len(), V);
        assert!(z.iter().all(|x| x.is_finite()));
        if passes>1 {
            eprintln!("power_passes={passes}");
        }
        eprintln!(
            "case round={round} n={n} prefix={prefix} long={long} packed={} elapsed_ns={}",
            c.packed_prefix,
            dt.as_nanos()
        );
        c.report("prefill", dt.as_secs_f32());
        let raw: Vec<u8> = z.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(out.join(format!("logits{round}.f32")), raw).unwrap();
        if num("PEAK_DUMP", 0) != 0 && round == 0 {
            let data =
                live_regions(million, (prefix + n) as u32, c.packed_prefix as u32).read(&mut c);
            fs::write(out.join("kv.bin"), &data.data).unwrap();
            if taps {
                let bytes: Vec<u8> = c
                    .pending_taps
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                fs::write(out.join("taps.bin"), bytes).unwrap();
            }
        }
        c.configure_taps(false, 0);
        let mut id = z
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .unwrap()
            .0;
        let mut generated = vec![id];
        let start = Instant::now();
        for _ in 1..steps {
            c.decode_step(&model, id, false);
            id = c.token.unwrap();
            generated.push(id);
        }
        let sec = start.elapsed().as_secs_f32();
        eprintln!("ids={generated:?}");
        if steps > 1 {
            c.report("decode", sec);
        }
    }
}
