include!("../src/draft_geometry.rs.in");

#[test]
fn noncausal_rows_cover_visible_history_once() {
    for end in [
        1u32, 63, 64, 65, 511, 512, 513, 2032, 2047, 2048, 2049, 4096, 4103, 1048575,
    ] {
        for width in [8, 16] {
            let begin = end.saturating_sub(2047) / 64;
            let stop = end.div_ceil(64);
            let shards = if end < 512 { 1 } else { 3 };
            for row in 0..width {
                let mut actual = Vec::new();
                for shard in 0..shards {
                    for n in 0..(stop + 1 - begin - shard).div_ceil(shards) {
                        let b = begin + shard + n * shards;
                        let (lo, hi) = draft_bounds(end, width, row, b, stop);
                        let base = if b == stop { end } else { b * 64 };
                        actual.extend(base + lo..base + hi);
                    }
                }
                actual.sort_unstable();
                assert!(
                    actual
                        .into_iter()
                        .eq((end + row).saturating_sub(2047)..end + width)
                );
            }
        }
    }
}

#[test]
fn partial_writes_preserve_visible_ring_tail() {
    for added in [1, 7, 16, 47, 48, 49, 62, 63] {
        let mut ring = [u32::MAX; 2048];
        for pos in (0u32..6200).step_by(added as usize) {
            for block in pos / 64..(pos + added).div_ceil(64) {
                let first = (block * 64).saturating_sub(pos);
                let slot = (block % 32 * 64) as usize;
                if !draft_preserve(block, first, pos) {
                    ring[slot..slot + 64].fill(u32::MAX);
                }
                for i in first..added.min(block * 64 + 64 - pos) {
                    ring[((pos + i) % 2048) as usize] = pos + i;
                }
            }
            for i in (pos + added).saturating_sub(2047)..pos + added {
                assert_eq!(ring[(i % 2048) as usize], i);
            }
        }
    }
}

#[test]
fn paired_gate_feed_matches_live_accumulators() {
    let mut seen = [false; 78 * 13];
    for lane in 0..13 {
        for i in 0..13 {
            for j in (lane..78).step_by(13) {
                let n = i * 6 + j / 13;
                let panel = (lane + 13 * (n / 13)) * 13 + n % 13;
                let accumulator = (lane + 15 * (n / 13)) / 15;
                assert_eq!(panel / 13, lane + 13 * accumulator);
                assert_eq!(panel % 13, n % 13);
                assert!(!seen[panel]);
                seen[panel] = true;
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn tiled_coefficients_cover_both_taps() {
    for post in 0..2 {
        for t in 0..112 {
            let row = t % 16;
            let band = t / 16;
            for tap in 0..2 {
                for i in 0..if band == 6 { 32 } else { 64 } {
                    let col = i + tap * 32;
                    let tile = tap + col / 64;
                    let owner = post * 13 + band + if tile == 0 { 0 } else { 5 + tile };
                    let element = row / 8 * 512 + col % 64 / 16 * 128 + row % 8 * 16 + col % 16;
                    assert!(owner < 26);
                    let logical = owner * 64 + element % 512 / 128 * 16 + element % 16;
                    assert_eq!(logical, (2 * post + tap) * 416 + band * 64 + i);
                    assert_eq!(element / 512 * 8 + element / 16 % 8, row);
                }
            }
        }
    }
}

#[test]
fn paired_prefix_filter_keeps_ties_and_larger_keys() {
    let high = 0x80008000u32;
    for a in 0..=0xffffu32 {
        for b in [0, 0x8000, 0xffff, a ^ 0xffff] {
            let lanes = a | b << 16;
            for cut in [0, 1, 0x3f80, 0x7fff, a & 0x7fff, b & 0x7fff] {
                let keep = ((lanes | high) - cut * 0x10001) & !lanes & high != 0;
                assert_eq!(keep, (a < 0x8000 && a >= cut) || (b < 0x8000 && b >= cut));
            }
        }
    }
}
