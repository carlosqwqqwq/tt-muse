//! Independent million-pool launch comparison. Seed every historical
//! panel from deterministic nonzero FP32 rows via the host appenders.
//! This can exercise the final legal 512 tokens without processing a
//! full synthetic prompt. Timings are for the new chunk alone.
use super::*;
use crate::safetensors::{Store, default_model_dir};

fn read_panels(c: &mut Card, pos: usize, n: usize, guards: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let head = pos as u32 / 64;
    let blocks = ((pos % 64 + n) as u32).div_ceil(64);
    for l in 0..52 {
        let n = kv_bytes(true, l);
        for i in 0..blocks + 2 {
            let guard = i == 0 || i == blocks + 1;
            if guards != guard || i == 0 && head == 0 || head + i > CTX_1M / 64 {
                continue;
            }
            let b = head + i - 1;
            for g in 0..2 {
                let old = out.len();
                out.resize(old + n as usize, 0);
                unsafe {
                    c.device
                        .read_memory(
                            Memory::Gddr(packed_bank(l, g, b) as usize),
                            kv_address(true, l, b) as usize,
                            &mut out[old..],
                        )
                        .unwrap();
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "exclusive P150a, MUSE_1M_CASES=0,2048,16384,1048064"]
fn million_512_silicon() {
    million_width(512);
}

#[test]
#[ignore = "exclusive P150a, MUSE_1M_CASES=0,1984,65536,1048448"]
fn million_128_silicon() {
    million_width(128);
}

#[test]
#[ignore = "exclusive P150a, MUSE_1M_CASES=65535:129,1048447:129,1048568:8"]
fn million_suffix_silicon() {
    million_width(0);
}

#[test]
#[ignore = "exclusive P150a, MUSE_1M_CASES=0,1984,65536,1048320"]
fn million_256_silicon() {
    million_width(256);
}

fn million_width(width: usize) {
    use std::hash::{DefaultHasher, Hasher};
    let store = Store::open(&default_model_dir());
    let model = store.model();
    let mut card = Card::load_with_kv(&model, true);
    let seed = super::tail_tests::history_seed(true);
    let mut hasher = DefaultHasher::new();
    hasher.write(&seed);
    let seed_id = hasher.finish();
    let taps = std::env::var("MUSE_1M_TAPS").as_deref() != Ok("0");
    let compare_next = std::env::var("MUSE_1M_NEXT").as_deref() != Ok("0");
    for part in std::env::var("MUSE_1M_CASES")
        .unwrap_or_else(|_| {
            if width == 0 {
                "65535:129,1048568:8"
            } else {
                "0,2048"
            }
            .to_string()
        })
        .split(',')
    {
        let (pos, n) = if width == 0 {
            let (p, b) = part.split_once(':').unwrap();
            (p.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())
        } else {
            (part.parse::<usize>().unwrap(), width)
        };
        assert!((2..=512).contains(&n) && pos + n <= card.limit());
        assert!(width == 0 || pos.is_multiple_of(64));
        let index = (n / 2 + 1).min(n - 1);
        let mut ids: Vec<_> = (pos..pos + n)
            .map(|i| 20 + (i * 513 + i * i % 37) % 50000)
            .collect();
        ids[index] = crate::vision::PATCH;
        let patch: Vec<_> = (0..H).map(|i| (i as f32 / 199.).sin()).collect();
        eprintln!(
            "million_input pos={pos} n={n} seed={seed_id:016x} mlp={} taps={taps} ids={ids:?}",
            std::env::var("MUSE_MLP").unwrap_or_else(|_| "H".to_string())
        );
        let mut run = |peak| {
            card.reset();
            card.peak_million = peak;
            card.tail_kernel = if peak {
                TailKernel::Sfpu
            } else {
                TailKernel::Reference
            };
            card.seed_panels(&seed);
            card.pos = pos;
            card.packed_prefix = pos;
            card.greedy = false;
            card.configure_taps_range(taps, pos, pos + n);
            let old = read_panels(&mut card, pos, n, true);
            let before = card.times;
            let calls = card.calls;
            let now = Instant::now();
            let rows = [(pos + index, &patch[..])];
            let z = if width == 0 {
                card.prefill_rows(&model, &ids, true, &rows)
            } else {
                card.prefill_with_vision_embeddings(&model, &ids, true, &rows)
            };
            let us = now.elapsed().as_secs_f64() * 1e6;
            let cycles: [u64; 5] = std::array::from_fn(|i| card.times[i] - before[i]);
            assert_eq!(card.pos, pos + n);
            assert_eq!(card.packed_prefix, pos + n);
            let jobs = card.calls - calls;
            if width != 0 {
                assert_eq!(jobs, if width == 256 && !peak { 2 } else { 1 });
            }
            assert!(cycles[4] > 0);
            assert_eq!(z.len(), V);
            let tele = card.device.telemetry().unwrap();
            eprintln!(
                "million_run pos={pos} n={n} jobs={jobs} candidate={peak} us={us:.3} tok_s={:.3} cycles={cycles:?} ai_mhz={} asic_c={:.2} gddr_c={} input_w={}",
                n as f64 * 1e6 / us,
                tele.ai_mhz,
                tele.asic_c,
                tele.gddr_c,
                tele.input_w
            );
            assert_eq!(
                old.iter()
                    .zip(read_panels(&mut card, pos, n, true))
                    .position(|(x, y)| *x != y),
                None,
                "guard panel change"
            );
            let history = read_panels(&mut card, pos, n, false);
            let taps = card.pending_taps.clone();
            let next = if compare_next && pos + n < card.limit() {
                card.decode_step(&model, 934, true)
            } else {
                vec![]
            };
            assert!(z.iter().chain(&taps).chain(&next).all(|x| x.is_finite()));
            (z, history, taps, next)
        };
        let (a, b, c, d) = run(false);
        let (x, y, z, w) = run(true);
        assert_eq!(c.len(), if taps { n * 5 * H } else { 0 });
        let changed = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        assert_eq!(b.len(), y.len());
        let diff = (
            changed(&a, &x),
            b.iter().zip(&y).filter(|(x, y)| x != y).count(),
            changed(&c, &z),
            changed(&d, &w),
        );
        eprintln!(
            "million_match pos={pos} n={n} logits={}/{} kv={}/{} taps={}/{} next={}/{} metrics={:?}",
            diff.0,
            a.len(),
            diff.1,
            b.len(),
            diff.2,
            c.len(),
            diff.3,
            d.len(),
            crate::cpu_ref::compare(&a, &x)
        );
        assert_eq!(diff, (0, 0, 0, 0));
    }
}
