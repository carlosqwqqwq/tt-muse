use tt_muse::schedule::*;
#[path = "../src/peak_million.rs"]
mod km;
#[test]
fn packed_workers_preserve_right_operand_layout() {
    for (format, bytes) in [(6, 17408), (7, 9216)] {
        let mut mask = vec![0u8; bytes as usize];
        for strip in 0..6 {
            if strip < 4 {
                mask[strip as usize * 128..][..128].fill(1);
            }
        }
        for strip in 0..6 {
            let (offset, len) = km::payload(bytes, strip);
            assert_eq!((offset | len) & 63, 0);
            assert!(len > 0 && len < 16384);
            if strip < 4 {
                let n = if format == 6 { 2048 } else { 1024 };
                assert_eq!((offset, len), (512 + strip * n, n));
            } else {
                let n = km::value_stride(format);
                assert_eq!((offset, len), (bytes / 2 + (strip - 4) * n, n));
            }
            for x in &mut mask[offset as usize..][..len as usize] {
                *x += 1;
            }
        }
        assert!(mask.iter().all(|&b| b == 1));
    }
}

#[test]
fn panel_sizes_match_layout_and_fidelity_through_last_position() {
    let mut last = 0;
    for layer in 0..52 {
        let bytes = kv_bytes(true, layer);
        let (fmt, phases) = kv_matrix(bytes, ATTENTION_PHASES);
        assert_eq!(km::value_stride(fmt), bytes / 4);
        assert_eq!(
            (fmt, phases),
            if layer % 4 == 3 {
                (7, 1)
            } else {
                (6, ATTENTION_PHASES)
            }
        );
        for b in 0..CTX_1M / 64 {
            let addr = kv_address(true, layer, b);
            assert_eq!(addr % 64, 0);
            assert!(addr >= KV_1M);
            let end = addr + bytes;
            last = last.max(end);
            assert!(end <= KV_1M + BANK_1M);
            if layer % 4 == 3 {
                assert!(addr >= GLOBAL_BASE);
                assert_eq!(addr, GLOBAL_BASE + (layer / 4 * 4096 + b / 4) * BLOCK_BFP4);
            } else {
                assert!(end <= GLOBAL_BASE);
                assert_eq!(addr, kv_address(true, layer, b % 32));
            }
            for head in 0..2 {
                assert_eq!(packed_bank(layer, head, b), (layer + head + 2 * b) % 8);
            }
        }
    }
    assert_eq!(last, KV_1M + BANK_1M);
    for pos in (0..CTX_1M).step_by(512) {
        let arg = resident_arg_1m(pos);
        assert_ne!(arg, 0);
        assert_eq!(unpack_1m(arg).0, pos);
        for mlp in 0..4 {
            for layer in [0, 31, 32, 51] {
                for p in 0..4 {
                    assert_eq!(
                        projection_phases(arg | (mlp << 29), layer, p),
                        projection_phases(mlp << 29, layer, p)
                    );
                }
            }
        }
    }
}

#[test]
fn helper_bf16_pages_do_not_alias_raw_inputs_or_control() {
    let n = km::BF16_PANEL;
    assert_eq!(n, 65536);
    let mut next = 0x20000;
    for slot in 0..8 {
        let base = 0x20000 + slot * 65536;
        assert_eq!(base, next);
        for i in 0..4 {
            let packet = base + i * 16384;
            assert!(packet >= 0x20000 && packet + 16384 <= base + n);
            assert_eq!(packet % 64, 0);
        }
        next = base + n;
    }
    assert!(next <= 0xd0000);
    assert_eq!(0x30000 + n, 0x40000);
    assert_eq!(0x40000 + n, 0x50000);
}

#[path = "../src/prefill_tail.rs"]
#[allow(dead_code)]
mod tail;
#[test]
fn merged_quad_reuses_the_pairs_gate_schedule() {
    for rows in [128u32, 256] {
        let slots = 42 + km::up_offset(rows) / 2048;
        assert_eq!(slots, rows * 42 / 128);
        assert!(0xc0000 + 2 * slots * 2048 <= 0x158000);
        let mut live = vec![vec![0u8; (slots * 16) as usize]; 120];
        for row in 0..rows {
            for strip in 0..624 {
                let (tile, off) = tail::fresh_glu(row, strip, rows);
                let off = off + if strip >= 312 { km::up_offset(rows) } else { 0 };
                assert_eq!(off % 256, 0);
                assert!(off < 2 * slots * 2048);
                let i = off / 2048;
                assert_eq!(i / slots, strip / 312);
                assert!(i % slots < tail::fresh_glu_jobs(tile, rows));
                live[tile as usize][(off / 256) as usize] += 1;
            }
        }
        let mut owners = vec![vec![false; 128]; 78];
        for tile in 0..120 {
            let n = tail::fresh_glu_jobs(tile, rows);
            for i in 0..slots * 16 {
                let count = u8::from(i / 8 % slots < n);
                assert_eq!(live[tile as usize][i as usize], count);
            }
            for j in 0..n {
                let (owner, row) = km::down_target(j * 120 + tile, rows);
                assert!(owner < 78 && row < 128);
                assert!(!std::mem::replace(
                    &mut owners[owner as usize][row as usize],
                    true
                ));
            }
            for page in 0..n.div_ceil(8) {
                let (tmp, g, u, count) = tail::fresh_glu_page(page, n);
                assert!(tmp >= 0x30000 && tmp + 16384 <= 0x60000);
                assert!(g >= 0xc0000 && g + count * 2048 <= 0xc0000 + slots * 2048);
                assert_eq!(g + slots * 2048, u + km::up_offset(rows));
            }
        }
        for (owner, pages) in owners.into_iter().enumerate() {
            assert!(
                pages
                    .iter()
                    .all(|&p| p == (owner < 39 * rows as usize / 128))
            );
        }
    }
}

#[test]
fn quad_down_uses_two_64_row_pages_per_producer() {
    let mut seen=vec![vec![false;256];39];
    for owner in 0..120 {
        for row in 0..km::down_live(owner) {
            let dest=owner%39;
            let absolute=row+owner/39*128;
            assert_eq!(km::down_target(dest*256+absolute,256),(owner,row));
            assert!(0x30000+(row+1)*2048<=0x70000);
            let page=km::tilized_row(row);
            assert!(page>=0xb0000 && page+31*2048+32<=0xd0000);
            let offset=page+owner/39*131072;
            assert_eq!(offset,0xb0000+(absolute/64)*65536+(absolute%64)*32);
            assert!(offset+31*2048+32<=0xf0000);
            assert!(!std::mem::replace(&mut seen[dest as usize][absolute as usize],true));
        }
    }
    assert!(seen.into_iter().flatten().all(|v|v));
}

#[allow(dead_code)]
#[path = "../src/peak_attn_layout.rs.in"]
mod wide;

mod small {
    use super::wide::query_buffers;
    include!("../src/peak_million_layout.rs.in");
}

#[test]
fn both_128_row_waves_use_every_tile_without_overwriting_a_query() {
    for width in [128u32, 256] {
        let mut seen = std::collections::HashSet::new();
        let mut lanes = vec![0u32; (width / 128 * 120) as usize];
        for token in 0..width {
            let wave = token / 128;
            for head in 0..32 {
                let (tile, q, g) = small::query(token, head);
                assert!(tile < 120);
                assert_eq!(tile % 12 / 6, head / 16);
                let rank = tile / 12 * 6 + tile % 6;
                let (block, slot, partial, rows) = small::assignment(wave, rank);
                let (q0, g0) = wide::query_buffers(wave);
                let row = (q - q0) / 512;
                assert!(row < rows);
                assert_eq!(q, q0 + row * 512);
                assert_eq!(g, g0 + row * 512);
                assert_eq!(block * 64 + (partial + row) % 64, token);
                assert_eq!(
                    small::strip_head(slot + (partial + row) / 64, token),
                    head % 16
                );
                assert!((small::first_block(wave)..small::end_block(wave)).contains(&block));
                assert!(matches!(rows, 32 | 48));
                for addr in [q, g] {
                    assert_eq!(addr % 512, 0);
                    assert!(
                        (0x21000..0x31000).contains(&addr) || (0x75000..0x85000).contains(&addr)
                    );
                    assert!(seen.insert((tile, addr)), "tile {tile}, address {addr:x}");
                }
                lanes[(wave * 120 + tile) as usize] += 1;
            }
        }
        assert_eq!(seen.len(), (2 * width * 32) as usize);
        for (w, count) in lanes.chunks_exact(120).enumerate() {
            let wave = w as u32;
            assert_eq!(small::first_block(wave), 2 * wave);
            assert_eq!(small::end_block(wave), 2 * wave + 2);
            assert_eq!(count.iter().filter(|&&n| n == 48).count(), 16);
            assert_eq!(count.iter().filter(|&&n| n == 32).count(), 104);
            for (t, &n) in count.iter().enumerate() {
                let rank = (t / 12 * 6 + t % 6) as u32;
                assert_eq!(small::assignment(wave, rank).3, n);
            }
        }
    }
}

#[test]
fn global_denominator_covers_one_fp32_tile_before_finish() {
    for wave in 0..3 {
        for rank in 0..60 {
            let rows = wide::assignment(wave, rank).3;
            // SFPU grants high PV at group four, including on short jobs.
            assert!(rows / 4 > 4);
            assert!(rows * 64 * 4 <= 0x3d000 - 0x31000);
            let mut tile = vec![0u32; (rows * 64) as usize];
            // Fill in PACR face order. The first panel overwrites OUT.
            for panel in 0..3 {
                for face in 0..4 {
                    for row in 0..rows {
                        let start = wide::pack_row(face, row) * 16;
                        for col in 0..16 {
                            tile[(start + col) as usize] += panel + row * 64 + face * 16 + col;
                        }
                    }
                }
            }
            // The final RVV loads visit four contiguous 16-lane vectors
            // separated by 512 bytes. Compare with direct panel sums.
            for row in 0..rows {
                let start = (row / 8 * 2048 + row % 8 * 64) / 4;
                let mut sum = 0;
                for face in 0..4 {
                    let i = (start + face * 128) as usize;
                    sum += tile[i..i + 16].iter().sum::<u32>();
                }
                assert_eq!(sum, 3 * (row * 64 * 64 + 63 * 32) + 3 * 64);
                assert_eq!(wide::stat_offset(row, 1), 256 + row * 4);
            }
        }
    }
}
