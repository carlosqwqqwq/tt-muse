use tt_muse::{pc_decode::*, schedule::*};

// The packed cache and weights must survive import. The layer-outer
// workspace and trace have no live data during independent-stream decode.
const _: () = {
    assert!(KV_1M + BANK_1M <= PACKED);
    assert!(PACKED + PACKED_BANK_BYTES <= STREAM_BASE);
    assert!(STREAM_BASE + 13 * (1024 + 32 * 24) * BLOCK <= COMPACT);
    assert!(STAGE + 32 * 1024 <= 0xc0000);
};

#[test]
fn compact_x_unpack_addresses() {
    for b in [4u32, 8, 16, 32] {
        let size = b.max(16) * 1024;
        for k in 0..39 {
            let (base, _) = cache(k, size);
            for row in 0..b {
                for face in 0..32 {
                    let offset = face * (size / 32) + (row / 16) * 512 + row % 16 * 32;
                    assert_eq!(offset, (face * b.max(16) + row) * 32);
                    assert!(offset + 32 <= size);
                    assert!(base + size <= STAGE || base >= STAGE + size);
                }
            }
        }
    }
}

#[test]
fn long_panel_lookahead_covers_every_bank_once() {
    for layer in [0, 1, 51] {
        let mut seen = vec![false; (RING_BYTES / PANEL8 * 8) as usize];
        for p in 0..4 {
            let (rows, cols) = shape(p << 26);
            let k = cols / 512;
            for window in 0..if p == 2 { 3 } else { 1 } {
                let w = weights(layer, p) + window * 13 * k * 18432;
                for t in 0..120 {
                    let groups = if p == 2 {
                        if t < 104 { 28 } else { 0 }
                    } else {
                        rows / 512
                    };
                    let mut next = (t / 8, 0);
                    for i in 0..k {
                        for j in (t / 8..groups).step_by(15) {
                            assert_eq!(next, (j, i));
                            let group = if p == 2 { paired_group(j) } else { j };
                            let offset = (w - BASE) % LAYER_BYTES / 18432 + group * k + i;
                            assert!(RING + (offset + 1) * PANEL8 <= X_LONG);
                            assert!(!std::mem::replace(
                                &mut seen[(offset * 8 + t % 8) as usize],
                                true
                            ));
                            next = if j + 15 < groups {
                                (j + 15, i)
                            } else {
                                (t / 8, i + 1)
                            };
                        }
                    }
                    if t / 8 < groups {
                        assert_eq!(next.1, k);
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }
}
