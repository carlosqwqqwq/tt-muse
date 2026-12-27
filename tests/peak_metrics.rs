//! The CPU trace decoder must count physical owners using the device schedule.
#[path = "../src/peak_metrics.rs"]
mod metrics;
use metrics::{Work, duration};

#[test]
fn long_global_attention_uses_the_next_exact_boundary() {
    let limit = ((1u32 << 20) - 1) * 16;
    assert_eq!(duration(100, 48, Some(159)), Some(59));
    assert_eq!(duration(600, limit, Some(88_000_600)), Some(88_000_000));
    assert_eq!(duration(50, limit, None), None);
    assert_eq!(duration(50, 32, Some(49)), None);
    assert_eq!(duration(50, 32, Some(98)), None);
    assert_eq!(duration(50, 32, None), Some(32));
}

#[test]
fn panel_reads_and_flops_conserve_all_four_projections() {
    for (ring, seed, assist) in [
        (false, false, true),
        (false, false, false),
        (false, true, false),
        (true, false, false),
    ] {
        for (tag, cols, k) in [
            (3, 8704u64, 6656u64),
            (4, 6656, 4096),
            (5, 39936, 6656),
            (6, 6656, 19968),
        ] {
            let mut total = [0u64; 8];
            let mut flops = 0;
            let mut workers = 0;
            for t in 0..120 {
                let job = Work::projection(t, tag, ring, seed, assist);
                for (dst, n) in total.iter_mut().zip(job.bytes) {
                    *dst += n;
                }
                flops += job.flops;
                workers += u32::from(job.flops != 0);
                if tag == 3 {
                    let rows = if t < 64 { 640 } else { 512 };
                    assert_eq!(job.flops, 2 * rows * 64 * k);
                }
            }
            let panel = if seed {
                18432 + 34816
            } else if ring {
                34816
            } else {
                18432
            };
            assert_eq!(total, [cols * k / 32768 / 8 * panel; 8]);
            assert_eq!(workers, if tag == 3 { 120 } else { 104 });
            assert_eq!(flops, 2 * 512 * cols * k);
        }
    }
}

#[test]
fn expansion_payload_follows_the_real_ports() {
    for streamed in [false, true] {
        let mut total = [0u64; 8];
        let mut count = 0;
        for t in 0..120 {
            let job = Work::expansion(t, streamed);
            count += usize::from(job.bytes.iter().sum::<u64>() > 0);
            for (dst, n) in total.iter_mut().zip(job.bytes) {
                *dst += n;
            }
        }
        assert_eq!(count, if streamed { 96 } else { 120 });
        assert_eq!(total, [1846 * (18432 + 34816); 8]);
    }
}

#[test]
fn three_waves_count_each_query_and_visible_pair_once() {
    for global in [false, true] {
        for pos in [0, 512, 1536, 2048, 4096, 65536, 262144 - 512] {
            let visible = |k: u64| if global { k } else { k.min(2048) };
            let mut flops = 0;
            let mut issued = 0;
            let mut bytes = 0;
            for t in 0..120 {
                let job = Work::attention(t, if global { 3 } else { 2 }, pos, false);
                assert!(job.flops > 0 && job.issued >= job.flops);
                flops += job.flops;
                issued += job.issued;
                bytes += job.bytes.iter().sum::<u64>();
            }
            let start = pos as u64;
            let pairs = (1..=512).map(|i| visible(start + i)).sum::<u64>();
            let panels = (0..8)
                .map(|i| (start / 64 + i + 1).min(if global { 4096 } else { 33 }))
                .sum::<u64>();
            assert_eq!(flops, pairs * 32 * 4 * 128);
            assert_eq!(issued, panels * 64 * 64 * 32 * 4 * 128);
            assert!(bytes >= 16 * 17408);
            if pos == 0 {
                assert_eq!(bytes, 16 * 17408);
            }
            if global {
                assert_eq!(bytes, (16 + 6 * start / 64) * 17408);
            }
        }
    }
}

#[test]
fn intermediate_final_layer_only_appends_kv() {
    for (layer, next, expected) in [
        (51, Some(0), true),
        (51, Some(12), true),
        (51, Some(2), false),
        (50, Some(12), false),
        (3, Some(0), false),
        (51, None, false),
    ] {
        assert_eq!(metrics::only_kv(layer, next), expected);
    }
    for pos in [0, 512, 16384, 65536] {
        let mut banks = [0; 8];
        for t in 0..120 {
            let j = Work::attention(t, 51, pos, true);
            assert_eq!((j.flops, j.issued), (0, 0));
            assert_eq!(j.role, "KV append");
            for (dst, n) in banks.iter_mut().zip(j.bytes) {
                *dst += n;
            }
        }
        assert_eq!(banks, [2 * 17408; 8]);
    }
}

#[test]
fn post_norm_metadata_is_read_only_by_the_multicast_sender() {
    for early in [false, true] {
        for (tag, previous) in [
            (1, 0),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 5),
            (9, 3),
            (9, 4),
            (9, 6),
        ] {
            let traffic = (0..120)
                .filter_map(|t| Work::norm_input(t, tag, previous, early))
                .fold(0u64, |sum, j| sum + j.bytes.iter().sum::<u64>());
            let count = match tag {
                1 => 120,
                4 | 6 if early => 1,
                9 if !early && previous != 3 => 120,
                _ => 0,
            };
            assert_eq!(traffic, count * 26624);
        }
    }
}
