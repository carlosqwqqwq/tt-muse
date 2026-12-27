//! Real-device oracle. Use one ignored test per lock. The reference appends
//! the same token IDs through Decode to exercise shared exponents and wraps.
use super::*;
use crate::{
    cpu_ref, ondevice_attn,
    safetensors::{Store, default_model_dir},
};
use std::path::Path;

// Capture the unmodified status of the regular suffix images before
// the last-row head replaces two fields. Sorting and I/O are untimed.
struct TileCounters {
    launches: usize,
    values: [[u64; 4]; 120],
}
thread_local! {
    static TILES: std::cell::RefCell<Option<Box<TileCounters>>> = const {
        std::cell::RefCell::new(None)
    };
}

fn begin_tiles() {
    TILES.replace(Some(Box::new(TileCounters {
        launches: 0,
        values: [[0; 4]; 120],
    })));
}

pub(super) fn record_tiles(status: &[[u32; 5]]) {
    TILES.with_borrow_mut(|capture| {
        if let Some(log) = capture {
            assert_eq!(status.len(), 120);
            log.launches += 1;
            for (row, status) in log.values.iter_mut().zip(status) {
                for (sum, &value) in row.iter_mut().zip(status) {
                    *sum += u64::from(value);
                }
            }
        }
    });
}

fn end_tiles(case: &str, run: usize) -> usize {
    let log = TILES.take().expect("unpaired suffix metrics");
    let launches = log.launches;
    if launches == 0 {
        return 0;
    }
    for (h, stage) in ["projection", "attention", "norm", "x"]
        .into_iter()
        .enumerate()
    {
        let values = log.values.map(|row| row[h]);
        let mut sorted = values;
        sorted.sort_unstable();
        let tile = values.iter().position(|&v| v == sorted[119]).unwrap();
        eprintln!(
            "tail_tiles case={case} run={run} launches={launches} stage={stage} min={} p50={} p95={} max={} tile={tile}",
            sorted[0],
            (sorted[59] + sorted[60]) / 2,
            sorted[113],
            sorted[119]
        );
        if std::env::var("MUSE_TAIL_PROFILE").as_deref() == Ok("1") {
            eprintln!("tail_raw case={case} run={run} stage={stage} cycles={values:?}");
        }
    }
    launches
}

// The eight BFP8 panels come first for both pools. Million-mode
// appends eight BFP4 panels generated from the same random stream.
pub(super) fn history_seed(million: bool) -> Vec<u8> {
    let mut bits = 723389u32;
    let mut sample = || {
        bits = bits.wrapping_mul(1664525).wrapping_add(1013904223);
        ((bits >> 23) as i32 - 256) as f32 / 256.
    };
    let mut data = vec![];
    for (bytes, append) in [
        (
            BLOCK,
            crate::fpu_attn::append8 as fn(&mut [u8], usize, &[f32], &[f32]),
        ),
        (BLOCK_BFP4, crate::kv_bfp4::append4),
    ] {
        if !million && bytes == BLOCK_BFP4 {
            break;
        }
        for _bank in 0..8 {
            let mut panel = vec![0; bytes as usize];
            for row in 0..64 {
                let kv: [f32; 256] = std::array::from_fn(|_| sample());
                append(&mut panel, row, &kv[..128], &kv[128..]);
            }
            data.extend(panel);
        }
    }
    data
}

#[test]
fn seeded_panels_have_the_same_bfp8_prefix_in_both_pools() {
    let half = history_seed(false);
    let full = history_seed(true);
    assert_eq!(half.len(), 8 * BLOCK as usize);
    assert_eq!(full.len(), 8 * (BLOCK + BLOCK_BFP4) as usize);
    assert!(full.starts_with(&half));
    assert!(
        half.as_chunks::<{ BLOCK as usize }>().0.iter()
            .all(|b| b.iter().any(|&x| x != 0))
    );
    assert!(
        full[half.len()..]
            .as_chunks::<{ BLOCK_BFP4 as usize }>().0.iter()
            .all(|b| b.iter().any(|&x| x != 0))
    );
}

fn bytes(c: &mut Card, bank: u32, addr: u32, n: u32) -> Vec<u8> {
    let mut data = vec![0; n as usize];
    unsafe {
        c.device
            .read_memory(Memory::Gddr(bank as usize), addr as usize, &mut data)
            .unwrap();
    }
    data
}
fn history(c: &mut Card, pos: usize, n: usize) -> Vec<u8> {
    let mut data = vec![];
    for layer in 0..52 {
        if !c.million && pos < crossover() {
            for token in pos..(pos + n).min(crossover()) {
                let (b, a) = ondevice_attn::address(layer, token as u32);
                data.extend(bytes(c, b, a, 2048));
            }
        }
        if c.million || pos + n > crossover() {
            for block in pos as u32 / 64..((pos + n) as u32).div_ceil(64) {
                for group in 0..2 {
                    data.extend(bytes(
                        c,
                        packed_bank(layer, group, block),
                        kv_address(c.million, layer, block),
                        kv_bytes(c.million, layer),
                    ));
                }
            }
        }
    }
    data
}

// Packed 128- and 256-row batches also retain FP32 records when a
// wave starts below 1024. Compare both copies before decoding further.
fn dual_history(c: &mut Card, pos: usize, n: usize) -> Vec<u8> {
    assert!(!c.million && matches!(n, 128 | 256) && pos.is_multiple_of(64));
    let mut data = vec![];
    for l in 0..52 {
        for start in (pos..pos + n).step_by(128) {
            if start < 1024 {
                for p in (start..start + 128).step_by(32) {
                    let (bank, addr) = ondevice_attn::address(l, p as u32);
                    data.extend(bytes(c, bank, addr, 32 * 2048));
                }
            }
        }
        for block in pos as u32 / 64..(pos + n) as u32 / 64 {
            for group in 0..2 {
                data.extend(bytes(
                    c,
                    packed_bank(l, group, block),
                    kv_address(false, l, block),
                    kv_bytes(false, l),
                ));
            }
        }
    }
    data
}

/// The last packed panel can include a shared exponent or an old SWA
/// lane. Compare the entire touched panel separately in history(). These
/// guards are outside all candidate rows and the next packed panel.
fn guards(c: &mut Card, pos: usize, n: usize) -> Vec<u8> {
    assert!(n < 512);
    let mut v = vec![];
    for tap in 0..5 {
        v.extend(bytes(c, 0, TRACE + (tap * 512 + n as u32) * HIDDEN, HIDDEN));
    }
    let end = pos + n;
    let next = (end as u32).div_ceil(64);
    for layer in 0..52 {
        if !c.million && end < crossover() {
            let (b, a) = ondevice_attn::address(layer, end as u32);
            v.extend(bytes(c, b, a, 2048));
        }
        if (c.million || end > crossover()) && next * 64 < c.limit() as u32 {
            for group in 0..2 {
                v.extend(bytes(
                    c,
                    packed_bank(layer, group, next),
                    kv_address(c.million, layer, next),
                    kv_bytes(c.million, layer),
                ));
            }
        }
    }
    v
}

#[test]
#[ignore = "exclusive P150a, MUSE_TAIL_CASES=512:7,2047:15"]
fn tail_silicon() {
    compare_silicon(false, false);
}

#[test]
#[ignore = "exclusive P150a, MUSE_TAIL_CASES=0:64,128:128"]
fn tail_short_silicon() {
    compare_silicon(true, false);
}

#[test]
#[ignore = "exclusive P150a, MUSE_TAIL_CASES=256:128,2048:256"]
fn tail_resident_silicon() {
    compare_silicon(false, true);
}

fn compare_silicon(fresh: bool, resident: bool) {
    let capture = if resident { dual_history } else { history };
    let million = std::env::var("MUSE_KV").as_deref() == Ok("bfp4");
    let store = Store::open(&default_model_dir());
    let model = store.model();
    let mut c = Card::load_with_kv(&model, million);
    let cases = if resident {
        "256:128,2048:256"
    } else if fresh {
        "0:64,128:128"
    } else {
        "512:7,2047:15"
    };
    for case in std::env::var("MUSE_TAIL_CASES")
        .unwrap_or_else(|_| cases.into())
        .split(',')
    {
        let (pos, n) = case.split_once(':').unwrap();
        let pos: usize = pos.parse().unwrap();
        let n: usize = n.parse().unwrap();
        let mut ids: Vec<_> = (0..pos + n)
            .map(|i| 20 + (i * 513 + i * i % 37) % 50000)
            .collect();
        ids[pos + n / 2] = crate::vision::PATCH;
        let patch: Vec<_> = (0..H).map(|i| (i as f32 / 199.).sin()).collect();
        let rows = [(pos + n / 2, &patch[..])];
        c.reset();
        let seed = std::env::var("MUSE_TAIL_SEEDED");
        if matches!(seed.as_deref(), Ok("1" | "packed")) {
            // Exercise the last legal packed panels without timing a
            // full synthetic prompt or storing any second copy of weights.
            assert!(pos >= 2048 && pos + n <= c.limit());
            if seed.as_deref() == Ok("packed") {
                c.seed_panels(&history_seed(million));
                eprintln!("tail_seeded nonzero_kv=true case={case}");
            } else {
                c.seed_panels(&vec![0; c.seed_bytes()]);
                eprintln!("tail_seeded zero_kv=true case={case}");
            }
            c.pos = pos;
            c.packed_prefix = pos;
        } else if pos != 0 {
            c.prefill_prompt(&model, &ids[..pos], false);
        }
        c.greedy = false;
        c.configure_taps_range(true, pos, pos + n);
        let prefix = c.snapshot();
        let start = Instant::now();
        let mut control = vec![];
        if fresh || resident {
            // Existing matrix batches must retain their own projection
            // and attention reduction in each fidelity mode.
            if resident {
                assert!(!million && matches!(n, 128 | 256) && pos.is_multiple_of(64));
            } else {
                assert!(!million && pos < 256.min(crossover()) && (2..=128).contains(&n));
            }
            c.tail_kernel = TailKernel::Reference;
            control = c.prefill_with_vision_embeddings(&model, &ids[pos..], true, &rows);
            c.tail_kernel = TailKernel::Sfpu;
        } else {
            for i in pos..pos + n {
                control = c.prefill_with_vision_embeddings(
                    &model,
                    &ids[i..i + 1],
                    i + 1 == pos + n,
                    &rows,
                );
            }
        }
        let baseline = start.elapsed();
        let expected = capture(&mut c, pos, n);
        let taps = c.pending_taps.clone();
        assert_eq!(taps.len(), n * 5 * H);
        let can_decode = pos + n < c.limit();
        let next = if can_decode {
            c.decode_step(&model, 934, true)
        } else {
            vec![]
        };
        c.restore(&prefix);
        let old = guards(&mut c, pos, n);
        begin_tiles();
        let start = Instant::now();
        let calls = c.calls;
        let before = c.times;
        let logits = c.prefill_with_vision_embeddings(&model, &ids[pos..], true, &rows);
        let elapsed = start.elapsed();
        let calls = c.calls - calls;
        let counters: [u64; 5] = std::array::from_fn(|i| c.times[i] - before[i]);
        eprintln!("tail_cycles case={case} counters={counters:?}");
        let launches = end_tiles(case, 0);
        let legacy = !fresh
            && !resident
            && !million
            && pos < crossover()
            && std::env::var_os("MUSE_BF16_KV").is_some();
        if fresh || resident {
            assert_eq!(launches, 1, "private matrix path not selected");
        } else if c.tail_kernel == TailKernel::Reference || legacy {
            assert_eq!(launches, 0, "expected original singleton path");
            assert_eq!(calls, n);
        } else {
            let mut expected = 0;
            let mut tokens = 0;
            let mut batches = 0;
            while tokens < n {
                let width = crate::prefill_tail::sfpu_tail_width(
                    pos + tokens,
                    n - tokens,
                    if million { 0 } else { crossover() },
                );
                expected += usize::from(width > 1);
                tokens += width;
                batches += 1;
            }
            assert_eq!(launches, expected, "unexpected suffix launch count");
            assert_eq!(calls, batches, "unexpected suffix batch count");
        }
        let after = guards(&mut c, pos, n);
        assert_eq!(old.len(), after.len());
        assert_eq!(
            old.iter().zip(after).position(|(a, b)| *a != b),
            None,
            "out of range KV or tap write"
        );
        assert_eq!(c.pos, pos + n);
        assert_eq!(c.pending_taps.len(), n * 5 * H);
        let actual = capture(&mut c, pos, n);
        assert_eq!(control.len(), V);
        assert_eq!(logits.len(), V);
        assert_eq!(actual.len(), expected.len());
        assert!(logits.iter().chain(&c.pending_taps).all(|x| x.is_finite()));
        let tapped = taps
            .iter()
            .zip(&c.pending_taps)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let updated = expected.iter().zip(&actual).filter(|(a, b)| a != b).count();
        let sequel = if can_decode {
            c.decode_step(&model, 934, true)
        } else {
            vec![]
        };
        assert_eq!(next.len(), if can_decode { V } else { 0 });
        assert_eq!(sequel.len(), next.len());
        assert!(sequel.iter().all(|x| x.is_finite()));
        let mismatch = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let diff = mismatch(&control, &logits);
        let after = mismatch(&next, &sequel);
        let next_metrics = if can_decode {
            format!("{:?}", cpu_ref::compare(&next, &sequel))
        } else {
            "end-of-context".into()
        };
        eprintln!(
            "tail_silicon million={million} case={case} calls={calls} control_ms={:.3} tail_ms={:.3} mismatch={diff} logits={:?} changed_kv={updated} changed_taps={tapped} next_changed={after} next={next_metrics}",
            baseline.as_secs_f64() * 1e3,
            elapsed.as_secs_f64() * 1e3,
            cpu_ref::compare(&control, &logits)
        );
        assert_eq!((diff, updated, tapped, after), (0, 0, 0, 0));
    }
}

/// Compare a reference and a candidate on a single resident checkpoint.
/// Do not time checkpoint restore, model load or the subsequent Decode.
/// MUSE_TAIL_BENCH=0:575 measures all 575 rows. A nonzero start measures
/// only the continuation and explicitly reports the reused prefix.
#[test]
#[ignore = "exclusive P150a, serial versus batched SFPU"]
fn tail_abba() {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let exe = std::env::current_exe().unwrap();
    let digest = std::process::Command::new("sha256sum")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(digest.status.success());
    let checksum = String::from_utf8(digest.stdout).unwrap();
    let build = checksum.split_whitespace().next().unwrap();
    let million = std::env::var("MUSE_KV").as_deref() == Ok("bfp4");
    let mode = std::env::var("MUSE_WIDE").unwrap_or_else(|_| "baseline".into());
    let settings = format!(
        "mlp{}-cross{}-bf16{}-v2{}-wide128{}",
        std::env::var("MUSE_MLP").unwrap_or_else(|_| "H".into()),
        crossover(),
        u8::from(std::env::var_os("MUSE_BF16_KV").is_some()),
        u8::from(v2_enabled()),
        u8::from(std::env::var_os("MUSE_WIDE128").is_some())
    );

    let repetitions: usize = std::env::var("MUSE_TAIL_REPS")
        .ok()
        .map_or(1, |s| s.parse().unwrap());
    let warm = std::env::var("MUSE_TAIL_WARMUP").as_deref() != Ok("0");
    let steps: usize = std::env::var("MUSE_TAIL_GENERATE")
        .ok()
        .map_or(0, |s| s.parse().unwrap());
    let store = Store::open(&default_model_dir());
    let model = store.model();
    let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
    let mut c = Card::load_with_kv(&model, million);
    for case in std::env::var("MUSE_TAIL_BENCH")
        .unwrap_or_else(|_| "0:575".into())
        .split(',')
    {
        let (pos, n) = case.split_once(':').unwrap();
        let pos: usize = pos.parse().unwrap();
        let n: usize = n.parse().unwrap();
        let words = [
            " the", " world", " is", " a", " new", " place", " to", " be", " in", " this", " time",
            " and", " we", " can", " see", " it",
        ];
        let ids = if let Ok(text) = std::env::var("MUSE_TAIL_INPUT") {
            tok.encode(&text)
                .into_iter()
                .cycle()
                .take(pos + n)
                .collect()
        } else {
            let prompt = (0..pos + n)
                .map(|i| words[(i * i / 17 + i) % 16])
                .collect::<String>();
            tok.encode(&prompt)
        };
        assert_eq!(ids.len(), pos + n);
        let mut hash = DefaultHasher::new();
        ids.hash(&mut hash);
        let input = hash.finish();
        eprintln!(
            "tail_input case={case} mode={mode} million={million} build={build} input={input:016x} ids={ids:?}"
        );
        c.reset();
        c.tail_kernel = TailKernel::Reference;
        if pos > 0 {
            c.prefill_prompt(&model, &ids[..pos], false);
        }
        let prefix = c.snapshot();
        let mut reference = vec![];
        let mut generated = vec![];
        let schedule = if warm { "AB" } else { "" }.to_string() + &"ABBA".repeat(repetitions);
        for (run, letter) in schedule.chars().enumerate() {
            c.restore(&prefix);
            c.tail_kernel = if letter == 'A' {
                TailKernel::Reference
            } else {
                TailKernel::Sfpu
            };
            c.greedy = false;
            let calls = c.calls;
            let ts = c.times;
            let heads = c.times[4];
            begin_tiles();
            let start = Instant::now();
            let (offset, mut logits) = if pos == 0 {
                c.long_prefix(&model, &ids)
            } else {
                (pos, vec![])
            };
            if offset < ids.len() {
                logits = c.prefill_prompt(&model, &ids[offset..], true);
            }
            let us = start.elapsed().as_secs_f64() * 1e6;
            let calls = c.calls - calls;
            let mut cycles = [0u64; 5];
            for i in 0..5 {
                cycles[i] = c.times[i] - ts[i];
            }
            assert_eq!(c.pos, pos + n);
            assert!(heads < c.times[4]);
            assert_eq!(logits.len(), V);
            assert!(logits.iter().all(|x| x.is_finite()));
            let tele = c.device.telemetry().unwrap();
            let launches = end_tiles(case, run);
            assert_eq!(
                launches > 0,
                letter == 'B',
                "case has no eligible suffix or wrong dispatch"
            );
            let mut digest = DefaultHasher::new();
            for x in &logits {
                digest.write_u32(x.to_bits());
            }
            let output = digest.finish();
            if let Ok(dir) = std::env::var("MUSE_TAIL_DUMP") {
                let path =
                    Path::new(&dir).join(format!("{pos}-{n}-{mode}-{million}-{output:016x}.bin"));
                if !path.exists() {
                    std::fs::write(
                        path,
                        logits
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                }
            }
            let mut predicted = vec![];
            let first = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            if steps != 0 {
                let mut next = first;
                for i in 0..steps {
                    predicted.push(next);
                    if i + 1 != steps {
                        c.decode_step(&model, next, false);
                        next = c.token.unwrap();
                    }
                }
            }
            if reference.is_empty() {
                reference = logits.clone();
                generated = predicted.clone();
            }
            let changed = reference
                .iter()
                .zip(&logits)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            let matched = generated
                .iter()
                .zip(&predicted)
                .filter(|(x, y)| x == y)
                .count();
            let (max_abs, cos) = cpu_ref::compare(&reference, &logits);
            eprintln!(
                "tail_sample case={case} run={run} warm={} variant={letter} selected={:?} mode={mode} million={million} settings={settings} output={output:016x} launches={launches} calls={calls} us={us:.3} tok_s={:.4} ai_mhz={} asic_c={:.2} gddr_c={} input_w={} build={build} input={input:016x} head_cycles={} first={first} steps={steps} cycles={cycles:?} changed={changed} max_abs={max_abs:.8} cosine={cos:.9} id_match={matched}/{steps} generated={predicted:?}",
                warm && run < 2,
                c.tail_kernel,
                n as f64 * 1e6 / us,
                tele.ai_mhz,
                tele.asic_c,
                tele.gddr_c,
                tele.input_w,
                cycles[4]
            );
            assert_eq!(changed, 0);
            assert_eq!(predicted, generated);
        }
    }
}

/// Future rows sharing a K exponent must leave all prior taps unchanged.
/// Compare a prefix to the same prefix followed by a longer partial face.
#[test]
#[ignore = "exclusive P150a, verify partial-face causality"]
fn tail_causal() {
    let million = std::env::var("MUSE_KV").as_deref() == Ok("bfp4");
    let store = Store::open(&default_model_dir());
    let model = store.model();
    let mut c = Card::load_with_kv(&model, million);
    c.tail_kernel = TailKernel::Sfpu;
    let cases = if million {
        [
            (0, 7, 15),
            (15, 1, 8),
            (63, 2, 9),
            (2047, 1, 8),
            (2049, 7, 16),
        ]
    } else {
        [
            (512, 7, 15),
            (767, 1, 8),
            (768, 7, 15),
            (2047, 1, 8),
            (2049, 7, 16),
        ]
    };
    for (pos, n, m) in cases {
        c.reset();
        let ids: Vec<_> = (0..pos + m)
            .map(|i| 20 + (i * 513 + i * i % 37) % 50000)
            .collect();
        if pos != 0 {
            c.prefill_prompt(&model, &ids[..pos], false);
        }
        let snap = c.snapshot();
        let mut run = |len| {
            c.restore(&snap);
            c.configure_taps_range(true, pos, pos + len);
            c.batch(&model, &ids[pos..pos + len], true, false, false);
            assert_eq!(c.pending_taps.len(), len * 5 * H);
            c.pending_taps[..n * 5 * H].to_vec()
        };
        let a = run(n);
        let b = run(m);
        let diff = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        eprintln!("tail_causal pos={pos} n={n} extended={m} mismatch={diff}");
        assert_eq!(diff, 0);
    }
}

#[test]
fn packed_continuation_cancellation_granularity() {
    for pos in [2047, 2048, 2049] {
        for n in 1..=128 {
            let width = Card::prefill_width_for(pos, n, TailKernel::Sfpu);
            if pos % 64 == 0 && n == 128 {
                assert_eq!(width, 128);
            } else {
                assert!(
                    width <= 8 && (width > 1 || n == 1),
                    "{pos}+{n} width={width}"
                );
            }
        }
    }
    for n in [128, 256, 512] {
        assert_eq!(Card::prefill_width_for(2047, n + 1, TailKernel::Sfpu), 1);
        assert_eq!(Card::prefill_width_for(2048, n, TailKernel::Sfpu), n);
    }
}

#[test]
#[ignore = "exclusive P150a, TRISC2 edge masks and guards"]
fn tail_mask_probe() {
    let mut device = Device::open().unwrap();
    let status = kernels::tail_mask_probe(&mut device, &[1; 120]).unwrap();
    for (t, row) in status.iter().enumerate() {
        assert_eq!(row[4], 0, "mask mismatch tile={t} code={:08x}", row[4]);
    }
}
