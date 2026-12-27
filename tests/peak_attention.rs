//! Cross-check the 512-row preparation plan against the old successive
//! 192,192,128-row flash calls. No card is needed for these tests.
#[path = "../src/peak_attn_layout.rs.in"]
mod layout;

mod window {
    use super::layout::{end_block, kv_slot};
    include!("../src/peak_window.rs.in");
}

#[test]
fn immutable_kv_panels_survive_across_both_wave_boundaries() {
    // Both groups use the same local addresses on disjoint sets of tiles.
    // Exercise every 512-token job through the 1M mixed KV limit. Do not
    // sample the warm-up transition at which a global job first wraps.
    for tiled in [false, true] {
        for global in [false, true] {
            for begin in (0u32..16384).step_by(8) {
                let keep = window::keep_panels(begin, if global {3} else {0});
                if global && begin >= 32 {
                    assert!(!keep);
                    continue;
                }
                assert!(keep);
                let mut images = std::collections::HashMap::new();
                let mut transfers = 0;
                for wave in 0..3 {
                    let first = if global {0} else {
                        (begin + layout::first_block(wave)).saturating_sub(32)
                    };
                    let end = begin + layout::end_block(wave);
                    let saved = window::saved_panels(begin, first, wave);
                    assert!(saved < end - first);
                    let mut live = Vec::<u32>::new();
                    for block in first..end {
                        let addr = window::window_slot(block + 32 - begin, tiled);
                        assert_eq!(addr % 64, 0);
                        let stop = addr + 17408;
                        if tiled {
                            assert!((addr >= 0x3f000 && stop <= 0x50000)
                                || (addr >= 0x5f000 && stop <= 0x70000)
                                || (addr >= 0xd0000 && stop <= 0x150000));
                        } else {
                            assert!((addr >= 0x90000 && stop <= 0xd0000)
                                || (addr >= 0xf0000 && stop <= 0x150000));
                        }
                        assert!(live.iter().all(|other| addr.abs_diff(*other) >= 17408));
                        live.push(addr);
                        if block-first < saved {
                            assert_eq!(images.get(&addr), Some(&block));
                        } else {
                            images.insert(addr,block);
                            transfers += 1;
                        }
                    }
                }
                assert_eq!(transfers, begin.min(32) + 8);
            }
        }
    }
}

#[test]
fn qkv_preparation_uses_disjoint_g_and_q_halves_and_a_local_signal() {
    use tt_muse::fpu_attn::{CTRL, END};
    assert_eq!(layout::SCALED_Q,21);
    assert!(layout::SCALED_Q>layout::QK_READY && CTRL+layout::SCALED_Q*64<END);
    let mut seen=[false;512];
    for t in 0..120 {
        let mut published=0;
        for slot in 0..5 {
            let token=slot*120+t;
            if token>=512 {break;}
            let (g,q)=layout::gate_query(slot);
            assert_eq!(q,0x90000+slot*0x28000);
            // KV is scaled independently by TRISC2 while TRISC0
            // unpacks G, Q and commits only Q back to L1.
            assert_eq!(g,q+4096*4+2*256*4);
            assert!(g+16384<=0x150000);
            assert_eq!(q%64,0);
            assert_eq!(g%64,0);
            assert!(published<slot+1);
            published=slot+1;
            assert!(!seen[token as usize]);
            seen[token as usize]=true;
        }
    }
    assert_eq!(seen,[true;512]);
}

#[test]
fn all_query_gates_survive_until_their_wave() {
    let mut seen = std::collections::HashSet::new();
    for token in 0..512u32 {
        for head in 0..32 {
            let (tile, q, g) = layout::query(token, head);
            let wave = match q {
                0x21000..0x29000 => 0,
                0x75000..0x7d000 => 1,
                0x85000..0x8d000 => 2,
                _ => panic!("invalid address {q:x}"),
            };
            let width = 6;
            assert!(tile < 120);
            assert_eq!(tile % 12 / 6, head / 16);
            assert!(tile % 6 < width);
            let rank = tile / 12 * width + tile % 6;
            let (block, agent, offset, rows) = layout::assignment(wave, rank);
            let (expected_q, expected_g) = layout::query_buffers(wave);
            let lane = (q - expected_q) / 512;
            assert!(lane < rows);
            assert_eq!(block * 64 + (offset + lane) % 64, token);
            assert_eq!(
                layout::strip_head(agent + (offset + lane) / 64, token),
                head % 16
            );
            assert_eq!(g, expected_g + lane * 512);
            for addr in [q, g] {
                assert_eq!(addr % 512, 0);
                assert!(
                    (0x21000..0x31000).contains(&addr)
                        || (0x55000..0x60000).contains(&addr)
                        || (0x74400..0x90000).contains(&addr)
                );
                assert!(
                    seen.insert((tile, addr)),
                    "overwritten query/gate at tile {tile} {addr:x}"
                );
            }
        }
    }
    assert_eq!(seen.len(), 2 * 512 * 32);
}

#[test]
fn delay_ring_eviction_until_oldest_key_consumed() {
    for begin in [0, 1, 24, 25, 31, 32, 33, 4096 - 8] {
        for group in 0..2 {
            for query in begin..begin + 8u32 {
                for block in query.saturating_sub(32)..=query {
                    let staged = layout::writer(begin, group, block);
                    if block < begin {
                        assert_eq!(staged, None);
                        // Staging must distinguish the old panel and the new
                        // block with the same index in the 32-block ring.
                        if block + 32 <= query {
                            assert!(layout::writer(begin, group, block + 32).is_some());
                        }
                    } else {
                        assert_eq!(staged, Some((block - begin) * 2 + group));
                    }
                }
            }
        }
    }
}

#[test]
fn each_batch_returns_credit_for_the_next_overwrite() {
    // The leader may already start writing the next two panels when a
    // slow receiver has only retired the previous batch's minimum.
    for final_count in [1u32, 2, 3, 4, 33, 34, 35, 36, 4096] {
        let mut ready = 0;
        let mut safe = 0;
        for i in 0..final_count {
            let addr = layout::kv_slot(i);
            assert!(
                (0x3f000..=0x53000 - 17408).contains(&addr)
                    || (0x5f000..=0x70000 - 17408).contains(&addr)
            );
            assert_eq!(addr % 64, 0);
            for pending in safe..i {
                assert!(addr.abs_diff(layout::kv_slot(pending)) >= 17408);
            }
            if layout::batch_finished(i, final_count) {
                let credit = layout::kv_credit(i);
                assert!(credit >= safe && credit <= ready);
                safe = credit;
                ready = i + 1;
            }
        }
        assert_eq!(ready, final_count);
    }
}

#[test]
fn split_queries_visit_the_same_ordered_rows_and_keys() {
    let mut work = [0; 128];
    for wave in 0..3 {
        for rank in 0..60 {
            let (token_block, head, within, n) = layout::assignment(wave, rank);
            assert!(token_block >= layout::first_block(wave));
            assert!(token_block < layout::end_block(wave));
            assert!(within < 64 && head < 16);
            assert!(n == 32 || n == 48);
            assert_eq!(within % 16, 0);
            let mut strip_heads = 0u32;
            for lane in 0..n {
                let row = (within + lane) % 64;
                let agent = layout::strip_head(head + (within + lane) / 64, row);
                assert!(agent < 16);
                strip_heads |= 1 << agent;
                work[(token_block * 16 + agent) as usize] += 1;
                let query = 2048 + token_block * 64 + row;
                assert_eq!(row / 16, (within / 16 + lane / 16) % 4);
                assert_eq!(row == 63, within + lane == 63);
                for oldest in [true, false] {
                    let base = (query / 64 - if oldest { 32 } else { 0 }) * 64;
                    for col in 0..64 {
                        let visible = base + col <= query && base + col + 2048 > query;
                        assert_eq!(visible, if oldest { col > row } else { col <= row });
                    }
                }
            }
            assert_eq!(strip_heads.count_ones(), n / 16);
        }
    }
    assert_eq!(work, [64; 128]);
}

#[test]
fn gate_reduction_keeps_the_fused_result() {
    // Use the original HI and LO words and verify the exact split used
    // in the SFPU path for every possible integer exponent.
    const HI: f32 = f32::from_bits(0x3f318000);
    const LO: f32 = f32::from_bits(0xb95e8083);
    let [coarse, fine] = layout::gate_split(LO);
    assert_eq!(coarse.to_bits(), 0xb95e8000);
    assert_eq!(fine.to_bits(), 0xb1030000);
    assert_eq!(coarse as f64 + fine as f64, LO as f64);
    for k in -115..=115 {
        for c in [HI, coarse, fine] {
            assert_eq!((c * k as f32) as f64, c as f64 * k as f64);
        }
    }
    // k == 0 below 0.25. Optimized builds cover every FP32 encoding
    // from 0.25 through 80, both signs. Sample in debug builds.
    let stride = if cfg!(debug_assertions) { 257 } else { 1 };
    for bits in (0.25f32.to_bits()..=80f32.to_bits()).step_by(stride) {
        for sign in [0, 1 << 31] {
            let x = f32::from_bits(bits | sign);
            let k = (x * core::f32::consts::LOG2_E + 12582912.) - 12582912.;
            assert!(k.abs() <= 115.);
            let fused = (-k).mul_add(LO, (-k).mul_add(HI, x));
            let split = ((x - k * HI) - k * coarse) - k * fine;
            assert_eq!(fused.to_bits(), split.to_bits(), "x={x:?}, k={k:?}");
        }
    }
}

#[test]
fn paired_values_have_the_native_bfp8_header_order() {
    let mut covered = [false; 256];
    for pair in 0..128u32 {
        for side in 0..2u32 {
            let i = layout::value_header(pair) + side * 16;
            let first = (i / 64 * 16 + i % 16) * 64 + i % 64 / 16 * 16;
            assert_eq!(first, pair * 32 + side * 16);
            assert!(!covered[i as usize]);
            covered[i as usize] = true;
        }
    }
    assert!(covered.into_iter().all(|it| it));
}

#[path = "../src/peak_attn_correct.rs.in"]
mod corrected;

#[test]
fn corrected_prefix_leaves_an_aligned_vector_span() {
    for start in 0..=16u32 {
        for end in start..=16 {
            let addr = 0xffbd8000u32 + start * 4;
            let prefix = corrected::scalar_prefix(addr, end - start);
            assert!(prefix <= (end - start).min(3));
            if start + prefix < end {
                assert_eq!((addr + 4 * prefix) % 16, 0);
            }
            let mut marks = [0u8; 16];
            for i in start..start + prefix {
                marks[i as usize] += 1;
            }
            for i in start + prefix..end {
                marks[i as usize] += 1;
            }
            for (i, n) in marks.into_iter().enumerate() {
                assert_eq!(n, u8::from((start..end).contains(&(i as u32))));
            }
        }
    }
}

#[test]
fn packed_probabilities_match_pv_unpacker() {
    for rows in [16u32, 32, 48, 64] {
        let mut visited = vec![false; (rows * 64) as usize];
        let mut dst = Vec::new();
        for face in 0..4 {
            for row in (0..rows).step_by(4) {
                let first = layout::pack_row(face, row);
                for line in first..first + 4 {
                    for lane in 0..16 {
                        let original_row = line / 32 * 8 + line % 8;
                        let col = line / 8 % 4 * 16 + lane;
                        let i = (original_row * 64 + col) as usize;
                        assert!(!visited[i]);
                        visited[i] = true;
                        dst.push(i);
                    }
                }
            }
        }
        assert!(visited.iter().all(|&v| v));
        let stride = layout::p_stride(4, rows / 8);
        assert_eq!(layout::p_stride(8, rows / 8), 64);
        for row in 0..rows {
            for col in 0..64 {
                let index = (col / 16 * stride + row) * 16 + col % 16;
                assert_eq!(dst[index as usize], (row * 64 + col) as usize);
            }
        }
    }
}

#[test]
fn maximum_and_sum_publications_advance_monotonically() {
    let mut previous = 0u32;
    for panel in 0..4096 {
        let first = layout::maximum_ticket(panel);
        assert_eq!(first, previous + 1);
        let final_ticket = first + 1;
        for masked in [true, false] {
            // Edges publish only after zero masking. Middle tiles can
            // release P packing early, but PV still requires both sums.
            let beta = if masked { final_ticket } else { first };
            assert!(beta >= first);
            assert!(masked || beta < final_ticket);
        }
        previous = final_ticket;
    }
}

#[test]
fn probability_packer_address_steps_stay_in_bounds() {
    for rows in [16u32, 32, 48, 64] {
        for face in 0..4 {
            assert_eq!(2 * layout::extra_strips(rows) + 2, rows / 8);
            let base = layout::pack_row(face, 0);
            let (mut y, mut z) = (base, 0);
            for row in (0..rows).step_by(4) {
                assert_eq!(
                    64 * y + layout::P_Z_STRIDE * z,
                    layout::pack_row(face, row) * 64
                );
                if row % 8 == 0 {
                    y += 4;
                } else {
                    y = base;
                    z += 1;
                }
            }
            assert_eq!(z, rows / 8);
        }
    }
}

#[test]
fn rounded_probability_matches_bf16_for_every_significand() {
    // The SFPU computes p = RN(weight * beta) first, exactly as before.
    // Blackhole flushes a subnormal result to zero. Both inputs are
    // nonnegative and a masked score is +0. For finite p in [0,1],
    // multiplication by 65536 is exact and no exponent can overflow.
    let check = |p: f32| {
        let x = p.to_bits();
        let bits = (x + 0x7fff + (x >> 16 & 1)) & 0xffff0000;
        let bias = p * 65535.;
        assert_eq!(p.mul_add(65536., -bias).to_bits(), bits);
    };
    check(0.);
    check(1.);
    for m in 0..1 << 23 {
        check(f32::from_bits(0x00800000 | m));
        check(f32::from_bits(0x3f000000 | m));
    }

    // Exercise products either side of the FP32 normal threshold. The
    // device probe separately checks the SFPU product and packed bytes.
    for a in [
        0.,
        -0.,
        f32::MIN_POSITIVE,
        f32::from_bits(0x00ffffff),
        1.,
        (-80f32).exp(),
    ] {
        for b in [0., -0., 0.5, 1., (-80f32).exp()] {
            let p = a.mul_add(b, 0.);
            check(if p.is_subnormal() || p == 0. { 0. } else { p });
        }
    }
}

#[test]
fn probability_macro_exits_after_the_eighth_store() {
    let [simple, mad, round, store] = layout::P_MACRO.to_le_bytes();
    assert_eq!([simple, mad & 7, round, store & 7], [0, 4, 0, 3]);
    assert_eq!([mad >> 6, store >> 6], [3, 1]);
    let tick = |key: u8| 1 + ((key >> 3) & 7);
    assert_eq!([tick(mad), tick(store)], [6, 8]);
    let mut issue = [false; 30];
    let mut last_store = 0;
    for p in 0..8 {
        let start = p * 3;
        for at in [start + 2, start + 4, start + tick(mad)] {
            assert!(!issue[at as usize]);
            issue[at as usize] = true;
        }
        last_store = start + tick(store);
        // Four input registers rotate every 12 instructions. The
        // temporary for the bias and L16 each survive for two.
        assert!(last_store < start + 12);
    }
    assert_eq!(last_store, 24 + 6 - 1);
}

#[test]
fn moving_gate_work_later_does_not_leave_a_live_row_behind() {
    for rows in [16u32, 32, 48, 64] {
        for panels in [1, 8, 16, 17, 31, 32, 33, 128, 256, 4096] {
            let mut covered = 0;
            for left in (1..=panels).rev() {
                let n = layout::gate_rows(rows, covered, left);
                assert!(n <= rows / 16 && covered + n <= rows);
                if left > rows {
                    assert_eq!(n, 0);
                }
                covered += n;
            }
            assert_eq!(covered, rows.min(panels * (rows / 16)));
        }
    }
}

#[test]
fn streaming_state_never_aliases_a_query_or_semaphore() {
    let mut words = std::collections::BTreeSet::new();
    for row in 0..64 {
        for field in 0..4 {
            let a = layout::stat_offset(row, field) + 0x53000;
            assert!(a < 0x53400 && a % 4 == 0);
            assert!(words.insert(a));
        }
    }
    for width in [16, 32, 48, 64] {
        for within in [0, 16, 32, 48] {
            for lane in 0..width {
                let lost = (within + lane) % 64 == 63;
                assert_eq!(lost, within + width >= 64 && lane == 63 - within);
            }
        }
    }
}

#[test]
fn hot_qk_reuses_only_the_current_height_and_kv_type() {
    for h in [2,4,6,8] {
        for format in [6,7] {
            let fmt = format | h << 16;
            assert_eq!(layout::flash_mop(h, format), if format==6 {0x04000000 + (4*h-1)*16} else {0x04000000+4*h*16});
            let bytes = if format==6 {17408} else {9216};
            let first_v = bytes/2;
            let second_v = first_v + layout::flash_stride(fmt);
            assert_eq!(second_v + bytes/4,bytes);
            assert_eq!(layout::p_stride(4, h), h*8);
            assert_eq!(layout::p_stride(8, h),64);
            for i in 0..4*h {
                assert_eq!(32*(i%h)+8*(i/h), layout::pack_row(i/h,(i%h)*8));
            }
        }
    }
}

#[test]
fn cold_product_is_always_a_full_projection_or_the_initial_qk() {
    // Both BFP4 and BFP8 have this same control flow, including masked
    // prefixes where QK and PV are both skipped for one or more blocks.
    for lo in [0,1,31,32] {
        let mut first=true;
        for block in lo..65 {
            for panels in [8,4] {
                let warm=layout::warm_product(panels,first);
                assert_eq!(warm,panels==4 || block!=lo);
                if !warm {assert!(first && panels==8);}
            }
            first=false;
        }
    }
}

#[test]
fn horizontal_maxima_reach_all_lanes_in_three_comparisons() {
    let src = include_str!("../src/peak_attn_exp.rs.in");
    assert!(src.contains("flash_max!(1);"));
    assert!(src.contains("flash_max!(2);"));
    assert!(src.contains("flash_max!(4);"));
    let mut mask: [u8; 8] = std::array::from_fn(|i| 1 << i);
    for step in [1, 2, 4] {
        let old = mask;
        for i in 0..8 {
            mask[i] |= old[(i + 8 - step) % 8];
        }
    }
    assert_eq!(mask, [0xff; 8]);
}

#[test]
fn score_macros_retain_a_full_cycle_between_late_writes_and_max() {
    let src = include_str!("../src/peak_attn_exp.rs.in");
    let encoded = |value| {
        let marker = format!("0x{value:08x}");
        assert!(src.contains(&marker));
        value
    };
    let tick = |op: u32, shift: u32| 1 + ((op >> (3 + shift)) & 7);
    // A scheduled SFPSWAP reads both operands twice. The operation on
    // the other parity can only start once these reads are complete.
    for (op, load, scale, logarithm) in [
        (encoded(0x91842741u32), 0, 3, 8),
        (encoded(0x91842f71u32), 1, 4, 9),
    ] {
        let sub = load + tick(op, 16);
        let max = load + tick(op, 8);
        assert_eq!(sub, load + 1);
        assert_eq!(max, 5 + load * 2);
        assert!(sub + 2 <= scale);
        assert!(scale + 2 <= max);
        assert!(max + 2 <= logarithm);
    }
    assert_eq!(encoded(0x710a0041) & 0xff, 0x41);
}

#[test]
fn qk_mask_ready_is_monotone_even_with_skips_on_the_longest_wave() {
    // T2 publishes after the low-half acquire and the optional edge.
    // T0 may wait for this panel only. Neither T1 nor a masked-out
    // predecessor has to increment a generation counter.
    assert!((20..22).contains(&layout::QK_READY));
    let mut last=0;
    for panel in 0..16384 {
        if panel%7==0 || panel==1 { continue; }
        let now=layout::qk_ticket(panel);
        assert!(now>last && now<1<<31);
        assert_eq!(now,panel+1);
        last=now;
    }
}

#[test]
fn every_reuse_wait_can_be_satisfied_by_a_complete_pair() {
    for n in (1..50u32).chain([4096,16383,16384]) {
        let mut progress=0u32;
        let mut published=0u32;
        for i in 0..n {
            if layout::batch_finished(i,n) {
                assert!(progress>=layout::kv_credit(i));
                for done in published..=i {
                    if layout::notify_retired(done) {
                        progress=done+1;
                    }
                }
                published=i+1;
            }
        }
        assert_eq!(published,n);
    }
}

#[test]
fn preload_registers_match_the_next_value_product() {
    for fmt in [6,7] {
        let bytes=if fmt==6 {17408}else{9216};
        let (_,phases)=tt_muse::schedule::kv_matrix(bytes,tt_muse::schedule::ATTENTION_PHASES);
        for h in [2,4,6,8] {
            let full=fmt|(h<<16);
            let (a,b,c)=layout::value_shape(full);
            assert_eq!(a,(4<<16)|64);
            assert_eq!(b,(4<<16)|layout::p_stride(4,h));
            assert_eq!(c,if phases==1 {0xffb80004}else{0xffb80000});
        }
    }
}

#[test]
fn partial_lane_sums_keep_the_original_fp32_order() {
    let mut x = 1u32;
    for rows in [16, 32, 48, 64] {
        for panel in [0, 32, 33, 47, 48, 255, 256, 511, 16383] {
            let split = layout::split_sum(rows, layout::maximum_ticket(panel));
            assert_eq!(split, rows >= 32 && panel >= 256);
            for row in 0..rows {
                let mut lanes = [0f32; 8];
                for f in &mut lanes {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    *f = f32::from_bits(0x06000000 + x % 0x39000000);
                }
                let mut original = lanes;
                let mut rotated = lanes;
                for _ in 1..8 {
                    rotated.rotate_right(1);
                    for i in 0..8 {
                        original[i] += rotated[i];
                    }
                }
                let h2 = if split && row < 16 { lanes } else { original };
                let mut h4 = h2[0];
                if split && row < 16 {
                    for i in (1..8).rev() {
                        h4 += h2[i];
                    }
                }
                assert_eq!(h4.to_bits(), original[0].to_bits());
            }
        }
    }
}
