//! Every live query and KV row has one owner, even across the 2048-token ring.
use tt_muse::{
    p150a::Card,
    prefill_tail::*,
    schedule::{kv_address, packed_bank},
};

const STARTS: [usize; 7] = [0, 1, 63, 64, 127, 2047, 2048];
const LENGTHS: [usize; 12] = [1, 15, 16, 63, 64, 95, 127, 128, 129, 255, 256, 511];

#[test]
fn chunk_count_and_singletons() {
    for pos in STARTS {
        for n in LENGTHS {
            let mut at = pos;
            let mut singles = 0;
            while at < pos + n {
                let width = Card::prefill_width(at, pos + n - at);
                assert!(width > 0 && width <= pos + n - at);
                let end = at + width;
                while at < end {
                    // Model the packed pool from token zero. Aligned
                    // images retain their established launch widths.
                    let w = if width >= 128 {
                        width
                    } else {
                        sfpu_tail_width(at, end - at, 0)
                    };
                    singles += usize::from(w == 1);
                    at += w;
                }
            }
            assert_eq!(at, pos + n);
            assert!(singles <= 2, "{pos}+{n} issued {singles} singles");
        }
    }
}

#[test]
fn tail_rows_cover_only_real_kv_taps_and_head() {
    for pos in STARTS.into_iter().chain([262016, 1048448]) {
        for n in LENGTHS {
            for layer in [0, 3] {
                let mut writes = vec![0; n + 128];
                let mut heads = vec![];
                let mut taps = [0; 5];
                let mut at = pos;
                while at < pos + n {
                    let width = sfpu_tail_width(at, pos + n - at, 768);
                    let mut begin = 0;
                    while begin < width as u32 {
                        let first = at as u32 + begin;
                        let parallel = packed_parallel(layer, first);
                        let end = packed_end(first, begin, width as u32, parallel);
                        assert!(begin < end && end <= width as u32);
                        assert_eq!(first / 64, (at as u32 + end - 1) / 64);
                        if !parallel {
                            assert_eq!(end, begin + 1);
                        }
                        for row in begin..end {
                            let token = at + row as usize;
                            writes[64 + token - pos] += 1;
                            taps.iter_mut().for_each(|value| *value += 1);
                        }
                        begin = end;
                    }
                    at += width;
                    if at == pos + n {
                        heads.push(at - 1);
                    }
                }
                assert_eq!(heads, [pos + n - 1]);
                assert_eq!(taps, [n; 5]);
                assert!(
                    writes[..64]
                        .iter()
                        .chain(&writes[64 + n..])
                        .all(|&v| v == 0)
                );
                assert!(writes[64..64 + n].iter().all(|&v| v == 1));
            }
        }
    }
}

#[test]
fn snapshots_preserve_still_live_wrapped_slots() {
    for million in [false, true] {
        for pos in [1921, 2047, 2048, 2049, 2111, 4095, 65535] {
            for r in 0..8 {
                let token = pos + r;
                let block = token / 64;
                for layer in 0..52 {
                    if layer % 4 != 3 && block >= 32 {
                        assert!(!packed_fresh(layer, token));
                        assert_eq!(
                            kv_address(million, layer, block),
                            kv_address(million, layer, block - 32)
                        );
                        for group in 0..2 {
                            assert_eq!(
                                packed_bank(layer, group, block),
                                packed_bank(layer, group, block - 32)
                            );
                        }
                        if token % 64 != 63 {
                            assert_eq!(packed_worker(layer, token, r, 44 + r), Some(0));
                        }
                        assert_eq!(
                            packed_worker(layer, token, r, 52 + r),
                            Some(packed_active(layer, token) - 1)
                        );
                    } else {
                        assert_eq!(packed_fresh(layer, token), token % 64 == 0);
                    }
                }
            }
        }
    }
}

fn append_strips(
    rows: std::ops::Range<u32>,
    actual: &mut [u8],
    values: &[f32],
    append: fn(&mut [u8], usize, &[f32], &[f32]),
) {
    let bytes = actual.len() as u32;
    let mut writes = vec![0; bytes as usize];
    for lane in 0..10 {
        let mut dst = vec![0xa5; bytes as usize];
        let spans = strip_spans(lane, bytes);
        for (buf, off, len) in spans {
            assert_eq!((buf | off | len) & 63, 0);
            dst[buf as usize..][..len as usize]
                .copy_from_slice(&actual[off as usize..][..len as usize]);
        }
        let (channel, width) = strip_channels(lane);
        for row in rows.clone() {
            let start = (row * 256 + channel) as usize;
            let input = &values[start..][..width as usize];
            if lane < 8 {
                append(&mut dst, row as usize, input, &[]);
            } else {
                append(&mut dst, row as usize, &[], input);
            }
        }
        for (buf, off, len) in spans {
            actual[off as usize..][..len as usize]
                .copy_from_slice(&dst[buf as usize..][..len as usize]);
            writes[off as usize..][..len as usize]
                .iter_mut()
                .for_each(|x| *x += 1);
        }
    }
    assert!(writes.iter().all(|&w| w == 1));
}

#[test]
fn shared_k_faces_preserve_the_prior_partial_and_still_live_evictions() {
    use tt_muse::{fpu_attn::append8, kv_bfp4::append4, schedule::kv_bytes};
    for million in [false, true] {
        for layer in [0, 3] {
            for (pos, n) in [
                (512u32, 15),
                (513, 14),
                (575, 2),
                (2047, 16),
                (2048, 1),
                (2111, 127),
            ] {
                let bytes = kv_bytes(million, layer) as usize;
                let append = if million && layer == 3 {
                    append4
                } else {
                    append8
                };
                for absolute in pos / 64..(pos + n).div_ceil(64) {
                    let range =
                        pos.saturating_sub(absolute * 64)..(pos + n - absolute * 64).min(64);
                    let mut actual = vec![0u8; bytes];
                    // At wrap the end of the block still holds positions
                    // visible to early rows in the next wave.
                    let live = if layer == 0 && absolute >= 32 {
                        64
                    } else {
                        pos.saturating_sub(absolute * 64)
                    };
                    for r in 0..live {
                        append(&mut actual, r as usize, &[1.25; 128], &[-0.5; 128]);
                    }
                    let mut expected = actual.clone();
                    let mut staged = vec![f32::NAN; 64 * 256];
                    for t in pos..pos + n {
                        if t / 64 != absolute {
                            continue;
                        }
                        let row = (t % 64) as usize;
                        let k = [((t + 3) % 13) as f32 - 4.; 128];
                        let v = [(t % 127) as f32; 128];
                        staged[row * 256..][..128].copy_from_slice(&k);
                        staged[row * 256 + 128..][..128].copy_from_slice(&v);
                        append(&mut expected, row, &k, &v);
                    }
                    if packed_fresh(layer, absolute * 64 + range.start) {
                        actual.fill(0);
                    }
                    append_strips(range, &mut actual, &staged, append);
                    assert_eq!(
                        actual, expected,
                        "million={million} layer={layer} pos={pos} n={n}"
                    );
                }
            }
        }
    }
}

#[test]
fn sfpu_batches_never_mix_kv_formats_or_leave_an_avoidable_single_token() {
    for pos in [0, 1, 63, 64, 127, 2047, 2048, 255, 256, 763, 766, 767, 768] {
        for n in LENGTHS {
            let mut i = pos;
            let mut singles = 0;
            while i < pos + n {
                let rows = sfpu_tail_width(i, pos + n - i, 768);
                assert!((1..=8).contains(&rows));
                assert!(i >= 768 || i + rows <= 768);
                assert!(i + rows <= pos + n);
                singles += usize::from(rows == 1);
                i += rows;
            }
            let want = usize::from(n == 1 || pos == 767 || pos < 768 && pos + n == 769 && n > 1);
            assert!(singles <= want, "{pos} + {n} produced {singles} singletons");
        }
    }
}

#[test]
fn serial_dot_partials_arrive_once_and_merge_in_decode_lane_order() {
    use tt_muse::schedule::{boundary, shape};
    for p in 0..4 {
        let (outputs, k) = shape(p << 26);
        let (groups, k) = (outputs / 512, k / 512);
        let mut received = vec![[0u8; 8]; 120 * 3 * 8];
        let mut count = vec![0u32; (groups * 8) as usize];
        for lane in 0..15 {
            let start = boundary(lane, groups, k, false);
            let end = boundary(lane + 1, groups, k, false);
            for group in start / k..end.div_ceil(k) {
                for bank in 0..8 {
                    let stripe = group * 8 + bank;
                    let (owner, slot, part) = sfpu_destination(p, stripe, lane, groups, k);
                    assert_eq!(part, count[stripe as usize]);
                    assert!(part < 3);
                    count[stripe as usize] += 1;
                    match p {
                        0 => assert_eq!(owner * 8 + slot, stripe),
                        2 => assert_eq!(slot * 104 + owner, stripe),
                        _ => assert_eq!(owner * 4 + slot, stripe),
                    }
                    for row in 0..8 {
                        let index = ((owner * 8 + row) * 3 + part) as usize;
                        received[index][slot as usize] += 1;
                    }
                }
            }
        }
        assert!(count.iter().all(|n| *n > 0));
        assert!(received.iter().flatten().all(|v| *v <= 1));
    }
}

#[test]
fn one_fp32_dma_range_per_shard_covers_exact_decode_rows() {
    for pos in 256u32..1024 {
        for n in 1u32..=(1024 - pos).min(8) {
            for id in 0..3 {
                let common = short_history(pos, n, id);
                assert!(common.end - common.start <= 320 + 64);
                for r in 0..n {
                    let visible = short_history(pos + r, 1, id);
                    assert!(common.start <= visible.start && common.end >= visible.end);
                    assert_eq!(visible.start, pos + r + 1 - (pos + r + 1) * (id + 1) / 3);
                    assert_eq!(visible.end, pos + r + 1 - (pos + r + 1) * id / 3);
                }
            }
        }
    }
}

#[test]
fn disjoint_aligned_strip_writes_match_ordered_whole_panel_appends() {
    use tt_muse::{fpu_attn::append8, kv_bfp4::append4, schedule::kv_bytes};
    for million in [false, true] {
        let bytes = kv_bytes(million, 3);
        let append = if million { append4 } else { append8 };
        let values: Vec<_> = (0..64 * 256)
            .map(|i| ((i * 39 % 121) as f32 - 60.) * (1 + i / 256) as f32)
            .collect();
        let mut expected = vec![0u8; bytes as usize];
        let mut actual = expected.clone();
        for (pos, n) in [(0, 5), (5, 16), (21, 43), (0, 17), (17, 47)] {
            for r in pos..pos + n {
                let values = &values[r as usize * 256..];
                append(&mut expected, r as usize, &values[..128], &values[128..256]);
            }
            append_strips(pos..pos + n, &mut actual, &values, append);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn packed_row_roots_preserve_decode_merge_order_for_every_partial_rectangle() {
    use tt_muse::schedule::{MERGE_STEPS, decode_range};
    for l in [0, 3] {
        for pos in (0..8192).chain([262143, 1048575]) {
            let n = (0..60)
                .filter(|&rank| {
                    let (a, b) = decode_range(l, pos, rank);
                    a != b
                })
                .count();
            assert_eq!(packed_active(l, pos), n as u32);
        }
    }
    for n in 1..=60u32 {
        for r in 0..8u32 {
            let mut reference: Vec<_> = (0..n).map(|i| Some(i.to_string())).collect();
            let mut actual = reference.clone();
            for step in MERGE_STEPS {
                for t in 0..n {
                    let i = if step < 12 { t % 12 } else { t };
                    let end = if step < 12 { 12 } else { 60 };
                    if i % (2 * step) == 0 && i + step < end && t + step < n {
                        let right = reference[(t + step) as usize].take().unwrap();
                        let left = reference[t as usize].take().unwrap();
                        reference[t as usize] = Some(format!("({left} {right})"));
                    }
                }
                for t in 0..60 {
                    if let Some((from, to)) = packed_route(t, n, r, step) {
                        assert!(from < n && to < n && from != to);
                        assert_eq!(packed_route(from, n, r, step), Some((from, to)));
                        assert_eq!(packed_route(to, n, r, step), Some((from, to)));
                        if t == from {
                            let left = actual[from.min(to) as usize].take().unwrap();
                            let right = actual[from.max(to) as usize].take().unwrap();
                            actual[to as usize] = Some(format!("({left} {right})"));
                        }
                    }
                }
            }
            assert_eq!(actual.iter().flatten().count(), 1);
            assert_eq!(actual[packed_root(n, r) as usize], reference[0]);
        }
    }
}

#[test]
fn each_row_reads_its_own_edge_and_shares_only_immutable_middle_blocks() {
    use tt_muse::schedule::decode_range;
    for layer in [0, 3] {
        for pos in (0..4096).chain([65535, 262130, 1048567]) {
            let end = (pos + 8).min(pos / 64 * 64 + 64);
            if !packed_parallel(layer, pos) {
                assert_eq!(layer, 3);
                assert!(packed_active(layer, pos) > 52);
                continue;
            }
            let mut seen: [Option<(u32, bool)>; 60] = [None; 60];
            for token in pos..end {
                let n = packed_active(layer, token);
                let mut visits = [0; 60];
                for phys in 0..60 {
                    let Some(rank) = packed_worker(layer, token, token - pos, phys) else {
                        continue;
                    };
                    assert!(rank < n);
                    visits[rank as usize] += 1;
                    let (block, stop) = decode_range(layer, token, rank);
                    assert_eq!(stop, block + 1);
                    let edge = if block == pos / 64 {
                        assert_eq!(phys, 52 + token - pos);
                        true
                    } else if layer != 3 && block + 32 == pos / 64 {
                        assert_eq!(phys, 44 + token - pos);
                        true
                    } else {
                        false
                    };
                    if let Some((prev, was_edge)) = seen[phys as usize] {
                        assert!(
                            prev.abs_diff(block) <= 1,
                            "layer={layer} token={token} rank={rank}"
                        );
                        assert!(!edge && !was_edge);
                    }
                    seen[phys as usize] = Some((block, edge));
                }
                assert!(visits[..n as usize].iter().all(|&x| x == 1));
                assert!(visits[n as usize..].iter().all(|&x| x == 0));
            }
        }
    }
}

#[test]
fn swa_middle_jobs_balance_across_all_available_workers() {
    for pos in 2048..2105 {
        for phys in 0..44 {
            let jobs = (0..8)
                .filter(|&r| packed_worker(0, pos + r, r, phys).is_some())
                .count();
            assert!(jobs <= 6, "pos={pos} phys={phys} jobs={jobs}");
        }
    }
}

#[test]
fn fp32_mesh_covers_every_head_and_owner_once() {
    let mut jobs = [0; 120];
    for row in 0..8u32 {
        let mut covered = [0; 120];
        for id in 0..3 {
            for head in 0..32 {
                let rank = short_owner(head, row);
                assert!(rank < 40);
                assert_eq!(short_head(rank, row), Some(head));
                let t = short_tile(id, rank);
                assert!(t < 120);
                assert_eq!(t % 12 / 4, id);
                assert_eq!(t / 12 * 4 + t % 4, rank);
                jobs[t as usize] += 1;
                covered[t as usize] += 1;
            }
            for rank in 0..40 {
                let t = short_tile(id, rank);
                assert_eq!(
                    covered[t as usize],
                    u32::from(short_head(rank, row).is_some())
                );
            }
        }
        assert_eq!(covered.iter().sum::<u32>(), 96);
    }
    assert!(jobs.iter().all(|&n| n == 6 || n == 7));
}

#[test]
fn fresh_fp32_jobs_are_dense_per_tile_and_exactly_cover_all_heads() {
    for n in 1..=64 {
        let mut occupied = [[false; 18]; 120];
        for row in 0..n {
            for head in 0..32 {
                let (tile, slot) = fresh_owner(row, head);
                let value = &mut occupied[tile as usize][slot as usize];
                assert!(!*value);
                *value = true;
                assert_eq!(fresh_job(tile, slot), (row, head));
            }
        }
        for tile in 0..120 {
            let count = fresh_jobs(tile, n);
            assert!(count <= 18);
            for slot in 0..18 {
                assert_eq!(occupied[tile as usize][slot as usize], slot < count);
            }
        }
    }
}

#[test]
fn fresh_history_pages_do_not_overlap_two_projection_rows() {
    for start in (0..384).step_by(32) {
        let page = fresh_history(start);
        assert_eq!(page % 2048, 0);
        for row in start..start + 32 {
            assert_eq!(fresh_history(row), page + (row - start) * 2048);
        }
        let end = page + 32 * 2048;
        assert!(0x30000 <= page && end <= 0xc0000 || 0x110000 <= page && end <= 0x140000);
        for earlier in (0..start).step_by(32) {
            assert_ne!(fresh_history(earlier), page);
        }
    }
}

#[test]
fn fresh_stage_pages_fit_live_rows_and_respect_64_owner_layout() {
    for n in 1..=128 {
        for k in [8, 13, 39] {
            let mut receives = vec![[0; 64]; 120];
            for row in 0..n {
                for panel in 0..k {
                    let (owner, slot) = fresh_stage(row, panel, k);
                    assert_eq!(owner % k, panel);
                    receives[owner as usize][slot as usize] += 1;
                }
            }
            for t in 0..120 {
                let valid = fresh_live(t, k, n);
                assert_eq!(
                    valid,
                    (0..64).filter(|&r| t / k * 64 + r < n).count() as u32
                );
                for i in 0..64 {
                    assert_eq!(receives[t as usize][i as usize], u8::from(i < valid));
                }
            }
        }
    }
}

#[test]
fn fp32_key_pages_preserve_ordered_lane_accumulation() {
    let mut assigned = [false; 16384];
    for group in 0..2 {
        for row in 0..32 {
            for d in 0..128 {
                let k = fresh_key(group, d) + row * 4;
                let v = fresh_value(group, row) + d * 4;
                assert_eq!(k, group * 16384 + (d % 32 * 4 + d / 32) * 128 + row * 4);
                assert_eq!(v, 32768 + group * 16384 + row * 512 + d * 4);
                for addr in [k, v] {
                    assert_eq!(addr % 4, 0);
                    let seen = &mut assigned[addr as usize / 4];
                    assert!(!*seen);
                    *seen = true;
                }
            }
        }
    }
    assert!(assigned.into_iter().all(|x| x));
}

#[test]
fn fresh_glu_pairs_cover_every_panel_and_stay_inside_y() {
    for n in 2..=128 {
        let mut occupied = vec![vec![false; 2 * 42 * 8]; 120];
        for row in 0..n {
            for strip in 0..312 {
                let (t, g) = fresh_glu(row, strip, n);
                let (u, v) = fresh_glu(row, strip + 312, n);
                assert_eq!(t, u);
                assert_eq!(g + 42 * 2048, v);
                assert!(v < 2 * 42 * 2048);
                let job = t + g / 2048 * 120;
                assert_eq!(
                    (job % n, job / n, g % 2048 / 256),
                    (row, strip / 8, strip % 8)
                );
                for offset in [g, v] {
                    let cell = &mut occupied[t as usize][offset as usize / 256];
                    assert!(!*cell);
                    *cell = true;
                }
            }
        }
        for t in 0..120 {
            let jobs = fresh_glu_jobs(t, n);
            assert!(jobs <= 42);
            for (i, v) in occupied[t as usize].iter().enumerate() {
                assert_eq!(*v, (i % (42 * 8)) < jobs as usize * 8);
            }
        }
    }
}

#[test]
fn resident_waves_are_inverse_scatter_maps_and_preserve_ring_reads() {
    for width in [128, 256] {
        let mut jobs = vec![vec![vec![false; 64]; 120]; width / 128];
        for token in 0..width as u32 {
            for head in 0..32 {
                let (wave, tile, row) = resident_query(token, head);
                assert!(tile < 96 && tile % 6 < 4);
                let occupied = &mut jobs[wave as usize][tile as usize][row as usize];
                assert!(!*occupied);
                *occupied = true;
                assert_eq!(resident_token(wave, tile, row), (token, head));
            }
        }
        for wave in 0..width as u32 / 128 {
            for tile in 0..120 {
                let active = tile < 96 && tile % 6 < 4;
                assert!(
                    jobs[wave as usize][tile as usize]
                        .iter()
                        .all(|&ok| ok == active)
                );
            }
            for start in [0, 1, 4, 15, 30, 31, 32, 33, 63, 4089] {
                for layer in [0, 3] {
                    let (first, end) = resident_window(layer, start, wave);
                    assert_eq!(end, start + (wave + 1) * 2);
                    for blk in first..end {
                        let old = blk < start;
                        if !old {
                            assert!((blk - start) * 2 + 1 < width as u32 / 32);
                        } else if layer % 4 != 3 {
                            assert!(blk + 32 >= start + wave * 2);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn fp32_suffix_pages_clip_the_exact_visible_shard_without_aliasing_raw() {
    for pos in 256u32..1024 {
        for n in 2u32..=(1024 - pos).min(8) {
            for id in 0..3 {
                let common = short_history(pos, n, id);
                let pages = common.len().div_ceil(32) as u32;
                assert!(pages <= 11);
                for page in 0..pages {
                    let addr = short_page(page);
                    if page < 10 {
                        assert_eq!(addr, 0x28000 + page * 65536);
                        assert!(addr + 65536 <= 0xc9000);
                    } else {
                        assert_eq!(addr, 0x15c000);
                        assert!(addr + 65536 <= SHORT_RAW);
                    }
                }
                for r in 0..n {
                    let visible = short_history(pos + r, 1, id);
                    let mut cursor = visible.start;
                    for page in 0..pages {
                        let first = common.start + page * 32;
                        let (lo, hi) = short_clip(visible.start, visible.end, first);
                        if lo < hi {
                            assert_eq!(first + lo, cursor);
                            assert!(hi <= 32 && first + hi <= common.end);
                            cursor = first + hi;
                        }
                    }
                    assert_eq!(cursor, visible.end);
                }
            }
        }
    }
}

#[test]
fn fp32_suffix_partitions_preserve_bank_and_page_boundaries() {
    for start in 0..32u32 {
        for rows in 1..=346u32 {
            let middle = start + 320;
            let end = start + rows;
            let mut dst = 0;
            for (mut i, stop) in [(start, end.min(middle)), (middle, end)] {
                while i < stop {
                    let n = (32 - i % 32).min(stop - i);
                    assert_eq!(i / 32, (i + n - 1) / 32);
                    let mut j = 0;
                    while j < n {
                        let (worker, offset, count) = short_transfer(i - start + j, n - j);
                        assert!((1..=11).contains(&worker));
                        assert!(count > 0 && offset + count <= 32);
                        assert_eq!((worker - 1) * 32 + offset, dst);
                        dst += count;
                        j += count;
                    }
                    i += n;
                }
            }
            assert_eq!(rows, dst);
        }
    }
}

#[test]
fn suffix_norm_wire_preserves_token_order_and_division_rounding() {
    let width = 6656.0f32;
    let mut inv = f32::from_bits(0x7ef311c3 - width.to_bits());
    for _ in 0..4 {
        inv = inv.mul_add((-width).mul_add(inv, 1.), inv);
    }
    assert_eq!(inv.to_bits(), SUFFIX_RECIP_WIDTH.to_bits());
    for b in 1..=8 {
        let mut partial = [f32::NAN; 26 * 16];
        let mut expected = [0.0f32; 8];
        for tile in 0..26 {
            let off = suffix_sum_offset(tile);
            assert_eq!(off, tile * 64);
            for r in 0..b {
                let v = (tile * 17 + 1 + r * 73) as f32 / (1u32 << (tile + r) % 24) as f32;
                partial[(off / 4 + r) as usize] = v;
                expected[r as usize] += v;
            }
        }
        for r in 0..b {
            let y = (0..26).fold(0.0f32, |acc, t| acc + partial[t * 16 + r as usize]);
            assert_eq!(expected[r as usize].to_bits(), y.to_bits());
        }
    }
}

#[test]
fn glu_pipeline_never_overwrites_active_gate_or_up_pages() {
    for n in 2..=128u32 {
        for tile in 0..120 {
            let jobs = fresh_glu_jobs(tile, n);
            let mut seen = 0;
            for page in 0..jobs.div_ceil(8) {
                let (tmp, gate, up, count) = fresh_glu_page(page, jobs);
                assert_eq!(gate, 0xc0000 + seen * 2048);
                assert_eq!(up, 0xc0000 + (42 + seen) * 2048);
                assert!(tmp >= 0x30000 && tmp + 16384 <= 0x50000);
                assert!((1..=8).contains(&count));
                assert!(gate + count * 2048 <= 0xc0000 + 42 * 2048);
                assert!(up + count * 2048 <= 0xf0000);
                if page > 0 {
                    let previous = fresh_glu_page(page - 1, jobs);
                    assert!(previous.0 + 16384 <= tmp);
                }
                seen += count;
            }
            assert_eq!(seen, jobs);
        }
    }
}

#[test]
fn staged_x_gathers_each_complete_page_without_touching_multicast_input() {
    for rows in (2..=128u32).chain([256]) {
        for count in [8, 13, 39] {
            if rows == 256 && count == 39 {
                continue;
            }
            for tile in 0..120 {
                let live = fresh_live(tile, count, rows);
                let gather = stage_gather(tile, count, rows);
                assert_eq!(gather.is_some(), tile >= count && live != 0);
                if let Some((peer, dst)) = gather {
                    assert_eq!(peer, tile % count);
                    assert_eq!(dst, 0xb0000 + tile / count * 65536);
                    assert!(dst >= 0xc0000 && dst + 65536 <= 0xf0000);
                }
            }
        }
    }
}

#[test]
fn partial_x_zero_padding_covers_only_the_internal_bf16_rows() {
    for live in 1u32..=64 {
        let (bulk, missing, inactive) = stage_padding(live);
        assert!(bulk >= live && bulk <= 64 && bulk % 16 == 0);
        assert!(missing % 128 == 0 && inactive % 128 == 0);
        assert_eq!(live * 2048 + missing, bulk * 2048);
        assert_eq!(bulk * 32 + inactive, 2048);
        for face in 0..32 {
            let end = face * 2048 + bulk * 32 + inactive;
            assert_eq!(end, (face + 1) * 2048);
            assert!(end <= 65536);
        }
    }
}
