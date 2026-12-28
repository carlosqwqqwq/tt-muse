pub fn shape(arg: u32) -> (u32, u32) {
    match (arg >> 26) & 31 {
        0 => (8704, 6656),
        1 => (6656, 4096),
        2 => (39936, 6656),
        3 => (6656, 19968),
        _ => (202048, 6656),
    }
}
// 32 tokens per block, 2048 bytes per token. A repeating group of
// three ring buffers and one full layer occupies 67,108,864+1,572,864 B/bank.
pub const fn cache_base(layer: u32) -> u32 {
    0x80000000 + (layer / 4) * (67_108_864 + 3 * 524_288) + (layer % 4) * 524_288
}

// All layer projections have an integral number of eight-panel stripes.
pub const BASE: u32 = 0x6000000;
pub const META: u32 = 0x4000000;
pub const INPUT: u32 = 0x4800000;
pub const LOGITS: u32 = 0x4f00000;
pub const TRACE: u32 = 0xd0000000;
pub const HIDDEN: u32 = 26624;
pub const LAYER_BYTES: u32 = (17 * 13 + 13 * 8 + 78 * 13 + 13 * 39) * 18432;
pub fn weights(l: u32, p: u32) -> u32 {
    BASE + l * LAYER_BYTES
        + match p {
            1 => 17 * 13,
            2 => 17 * 13 + 13 * 8,
            3 => 17 * 13 + 13 * 8 + 78 * 13,
            _ => 0,
        } * 18432
}

/// Layer matrices split in panel units. Keep complete vocabulary groups
/// together so each 64-logit vector has exactly one GDDR writer.
pub fn boundary(lane: u32, groups: u32, k: u32, head: bool) -> u32 {
    if head {
        lane * groups / 15 * k
    } else {
        lane * groups * k / 15
    }
}

#[test]
fn balanced_decode() {
    for (groups, k, max) in [(17, 13, 15), (13, 8, 7), (78, 13, 68), (13, 39, 34)] {
        let mut panels = 0;
        let mut parts = vec![0; groups as usize];
        for lane in 0..15 {
            let start = boundary(lane, groups, k, false);
            let end = boundary(lane + 1, groups, k, false);
            assert_eq!(start, panels);
            assert!((max - 1..=max).contains(&(end - start)));
            for j in start / k..end.div_ceil(k) {
                parts[j as usize] += 1;
            }
            panels = end;
        }
        assert_eq!(panels, groups * k);
        assert!(parts.iter().all(|n| (1..=3).contains(n)));
    }
}

/// Successive 64-token K/V blocks use adjacent pairs of banks.
pub fn packed_bank(layer: u32, group: u32, block: u32) -> u32 {
    (layer + group + 2 * block) % 8
}

pub const ATTENTION_PHASES: u32 = 2;
pub const BLOCK: u32 = 17408;
pub const PACKED: u32 = 0xb5400000;
pub const PACKED_BANK_BYTES: u32 = 13 * 1048 * BLOCK;
pub const WAVE: u32 = 0x5000000;

/// Each four-block stripe fills one slot per bank. Three local rings
/// and a global stream repeat every four layers.
pub fn packed_kv(layer: u32, block: u32) -> u32 {
    let b = if layer % 4 == 3 { block } else { block % 32 };
    PACKED + (layer / 4 * 1048 + layer % 4 * 8 + b / 4) * BLOCK
}

#[test]
fn full_cache_stripes() {
    assert_eq!(cache_base(51) + 67108864, 0xb5380000);
    const {
        assert!(PACKED + PACKED_BANK_BYTES <= TRACE && WAVE + BLOCK <= BASE);
    }
    let mut seen = std::collections::HashSet::new();
    for l in 0..52 {
        for stripe in 0..1024 {
            let mut mask = 0;
            for block in stripe * 4..stripe * 4 + 4 {
                for group in 0..2 {
                    let bank = packed_bank(l, group, block);
                    mask |= 1 << bank;
                    let addr = packed_kv(l, block);
                    assert!(addr >= PACKED && addr + BLOCK <= PACKED + PACKED_BANK_BYTES);
                    if l % 4 == 3 || block < 32 {
                        assert!(seen.insert((bank, addr)));
                    } else {
                        assert_eq!(addr, packed_kv(l, block - 32));
                        assert_eq!(bank, packed_bank(l, group, block - 32));
                    }
                }
            }
            assert_eq!(mask, 255);
        }
    }
    assert_eq!(seen.len() * BLOCK as usize, 1_897_332_736);
}

#[test]
fn greedy_rows_cover_vocab_once() {
    let mut rows = vec![0u8; 202048];
    for t in 0..120 {
        let bank = t % 8;
        let n = (3157 + 7 - bank) / 8;
        let lane = t / 8;
        for g in boundary(lane, n, 13, true) / 13..boundary(lane + 1, n, 13, true) / 13 {
            let start = ((8 * g + bank) * 64) as usize;
            for x in &mut rows[start..start + 64] {
                *x += 1
            }
        }
    }
    assert!(rows.iter().all(|&x| x == 1));
}

// The output head always runs on the SFPU. Only the four Prefill products
// below consult the two mode bits. Bits 29 and 30 select MLP fidelity.
pub fn projection_phases(arg: u32, layer: u32, projection: u32) -> u32 {
    if projection < 2 {
        return 3;
    }
    match (arg >> 29) & 3 {
        3 => {
            if layer >= 32 {
                2
            } else {
                3
            }
        }
        mode => 3 - mode,
    }
}

pub const TRACE_ROWS: u32 = 256;
pub const COMPACT: u32 = 0xe6000000;
pub const WIDE_INPUT: u32 = 0xe7000000;
pub const ACTIVATIONS: u32 = 0xe8000000;

// Same bank as address(layer, pos), with space for 2048 positions per layer.
pub const fn compact_addr(layer: u32, pos: u32) -> u32 {
    COMPACT + layer * 262144 + (pos / 256 * 32 + pos % 32) * 1024
}

#[test]
fn fidelity_preserves_attention_and_launch_flags() {
    for mode in 0..4 {
        for layer in 0..52 {
            let arg = (mode << 29) | (1 << 31) | (layer << 12) | (1 << 26);
            for p in 0..4 {
                let expected = match (p, mode) {
                    (0 | 1, _) | (_, 0) => 3,
                    (_, 2) => 1,
                    (_, 3) if layer < 32 => 3,
                    _ => 2,
                };
                assert_eq!(projection_phases(arg, layer, p), expected);
            }
        }
    }
}

#[test]
fn wide_scratch_and_weight_accounting() {
    assert_eq!(crate::fast_loader::BYTES, 14_911_064_064);
    const {
        assert!(WIDE_INPUT + 512 * HIDDEN <= ACTIVATIONS);
        assert!(TRACE + 53 * TRACE_ROWS * HIDDEN <= COMPACT);
        assert!(compact_addr(51, 2047) + 1024 <= WIDE_INPUT);
        assert!(ACTIVATIONS + 26 * 65536 <= 4_000_000_000);
    }
    for tokens in [256, 512] {
        let windows = if tokens == 512 { 3 } else { 1 };
        let mut visits = [0; 78 * 8];
        for window in 0..windows {
            for t in 0..104 {
                for j in (t / 8..if tokens == 512 { 28 } else { 88 }).step_by(15) {
                    let group = 13 * window + paired_group(j);
                    assert_eq!(group, 13 * (window + j / 30) + t / 8 + 39 * (j / 15 % 2));
                    assert!(
                        0x50000 + (j / 15 + 1) * tokens * 256
                            <= if tokens == 512 { 0x90000 } else { 0xb0000 }
                    );
                    visits[(group * 8 + t % 8) as usize] += 1;
                }
            }
        }
        assert!(visits.iter().all(|&n| n == 1));
        for token in 0..tokens {
            for channel in 0..64 {
                let word = token / 64 * 4096
                    + tt_bare::matrix::Tile::output_index(token % 64, channel) as u32;
                let offset = paired_offset(word / 128) + 2 * (word % 128);
                let expected =
                    token / 64 * 8192 + channel / 16 * 2048 + token % 64 * 32 + channel % 16 * 2;
                assert_eq!(offset, expected);
            }
        }
    }
}

#[inline(always)]
pub fn paired_group(j: u32) -> u32 {
    j % 15 + j / 30 * 13 + j / 15 % 2 * 39
}

#[inline(always)]
pub fn paired_offset(i: u32) -> u32 {
    i / 32 * 8192 + i % 4 * 2048 + i / 4 % 8 * 256
}

pub const MERGE_STEPS: [u32; 7] = [1, 2, 4, 8, 12, 24, 48];

pub fn decode_range(l: u32, pos: u32, rank: u32) -> (u32, u32) {
    let first = if l % 4 == 3 {
        0
    } else {
        pos.saturating_sub(2047) / 64
    };
    let n = pos / 64 + 1 - first;
    if n < 60 {
        (first + rank.min(n), first + (rank + 1).min(n))
    } else {
        (first + n * rank / 60, first + n * (rank + 1) / 60)
    }
}

// Batch sessions reuse the trace workspace (tracing is disabled during a session).
pub const STREAM_BASE: u32 = 0xc4000000;
pub fn seed_arg(b: u32, s: u32, n: u32) -> u32 {
    3 << 30 | s << 24 | b << 18 | n
}
pub fn stream_kv(b: u32, s: u32, l: u32, block: u32) -> u32 {
    let stride = 24 + 1024 / b;
    let index = (s * 13 + l / 4) * stride
        + l % 4 * 8
        + if l % 4 == 3 {
            block / 4
        } else {
            block % 32 / 4
        };
    STREAM_BASE + index * BLOCK
}
pub fn batch_best(bits: u32, id: u32) -> (u32, u32) {
    (
        if bits >> 31 == 0 {
            bits ^ (1 << 31)
        } else {
            !bits
        },
        id,
    )
}

#[test]
fn independent_stream_windows() {
    const {
        assert!(PACKED + PACKED_BANK_BYTES <= STREAM_BASE && LOGITS + 16 * 808192 <= BASE);
    }
    for b in [2, 4, 8, 16, 32] {
        let mut live = std::collections::HashSet::new();
        let end = STREAM_BASE + 13 * (1024 + b * 24) * BLOCK;
        assert!(end <= COMPACT);
        for s in 0..b {
            for l in 0..52 {
                for i in 0..if l % 4 == 3 { 4096 / b } else { 32 } {
                    let addr = stream_kv(b, s, l, i);
                    assert!((STREAM_BASE..end).contains(&addr));
                    for g in 0..2 {
                        assert!(live.insert((packed_bank(l, g, i), addr)));
                    }
                    if l % 4 != 3 {
                        assert_eq!(addr, stream_kv(b, s, l, i + 32))
                    }
                }
            }
        }
        assert_eq!(live.len() as u32 * BLOCK, (end - STREAM_BASE) * 8);
    }
}

#[test]
fn striped_batch_head() {
    let mut seen = vec![0; 3157];
    for stripe in (0..395).step_by(90) {
        let groups = (395 - stripe).min(90);
        for t in 0..120 {
            for j in (t / 8..groups - usize::from(groups == 35 && t % 8 >= 5)).step_by(15) {
                seen[(stripe + j) * 8 + t % 8] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
}
#[test]
fn greedy_streams() {
    for b in [2, 4, 8, 16, 32] {
        for s in 0..b {
            let mut logits = vec![-12.0_f32; 202048];
            logits[64 * s] = s as f32 - 7.;
            logits[202047 - s] = s as f32 - 7.;
            let best = logits
                .iter()
                .enumerate()
                .map(|(i, v)| batch_best(v.to_bits(), i as u32))
                .max()
                .unwrap();
            assert_eq!(best.1 as usize, 202047 - s);
        }
    }
}

// Output strips have 64 channels. Gate and up share the same worker.
// 24 workers at B=4/8, 48 at B=16 and one whole vector per stream at B=32.
pub fn pc_chunk(b: u32) -> u32 {
    match b {
        4 => 18,
        8 | 16 => 35,
        _ => 104,
    }
}
pub fn batch_chunk(b: u32) -> u32 {
    if b == 64 {
        104
    } else if b == 32 {
        36
    } else {
        b.max(4)
    }
}
pub fn batch_owner(stream: u32, b: u32, strip: u32, strips: u32) -> u32 {
    stream + b * ((strip % (104 * strips)) / (batch_chunk(b) * strips))
}
pub fn batch_parts(b: u32, blocks: u32) -> u32 {
    (60 / b).min(8).min(blocks)
}
pub fn batch_range(rank: u32, parts: u32, blocks: u32) -> (u32, u32) {
    (blocks * rank / parts, blocks * (rank + 1) / parts)
}

#[test]
fn batch_strip_routing() {
    for b in [2, 4, 8, 16, 32, 64] {
        let mut used = [false; 120];
        for c in 0..b {
            for channel in 0..104 {
                let owner = batch_owner(c, b, channel, 1);
                assert_eq!(owner % b, c);
                used[owner as usize] = true;
                for strip in channel * 3..channel * 3 + 3 {
                    assert_eq!(batch_owner(c, b, strip, 3), owner);
                    assert_eq!(batch_owner(c, b, strip + 312, 3), owner);
                }
            }
        }
        assert_eq!(
            used.into_iter().filter(|v| *v).count(),
            match b {
                2 => 52,
                16 => 112,
                32 => 96,
                64 => 64,
                _ => 104,
            }
        );
    }
}

#[test]
fn independent_attention_coverage() {
    for b in [2, 4, 8, 16, 32] {
        for blocks in 1..=4096 / b {
            let parts = batch_parts(b, blocks);
            assert!(2 * b * parts <= 120 && parts <= 8);
            let mut next = 0;
            for rank in 0..parts {
                let (start, end) = batch_range(rank, parts, blocks);
                assert_eq!(start, next);
                assert!(end > start);
                next = end;
            }
            assert_eq!(next, blocks);
        }
    }
}

// Alternative to the FP32 short-history workspace. Never use both in one session.
// One slot per bank per four blocks (two KV groups). Keep all local rings first.
pub const CTX_1M: u32 = 1 << 20;
// Bank zero holds all 53 short-prompt trace planes. Place its
// draft vocabulary shard after bank one's ordinary shard instead.
pub const DRAFT_HIGH: u32 = 0xd7a00000;
pub const DRAFT_BASE: u32 = 0x7519f800;
pub const DRAFT_SHARD: u32 = 395 * 13 * 18432;
pub const fn draft_head(bank: u32) -> (u32, u32) {
    if bank == 0 {
        (1, 0xda000000 + DRAFT_SHARD)
    } else {
        (bank, 0xda000000)
    }
}
pub const KV_1M: u32 = 0x80000000;
pub const BLOCK_BFP4: u32 = 9216;
pub const LOCAL_SLOTS: u32 = 39 * 8;
pub const GLOBAL_SLOTS: u32 = 13 * (CTX_1M / 256);
pub const GLOBAL_BASE: u32 = KV_1M + LOCAL_SLOTS * BLOCK;
pub const BANK_1M: u32 = LOCAL_SLOTS * BLOCK + GLOBAL_SLOTS * BLOCK_BFP4;
const _: () = {
    assert!(BASE + 52 * LAYER_BYTES + 395 * 13 * 18432 <= KV_1M);
    assert!(KV_1M + BANK_1M <= PACKED);
    assert!(PACKED + PACKED_BANK_BYTES <= STREAM_BASE && STREAM_BASE < TRACE);
    assert!(TRACE < COMPACT && COMPACT < WIDE_INPUT && WIDE_INPUT < ACTIVATIONS);
};

#[inline(always)]
pub fn kv_address(million: bool, l: u32, b: u32) -> u32 {
    if !million {
        packed_kv(l, b)
    } else if l % 4 == 3 {
        GLOBAL_BASE + (l / 4 * 4096 + b / 4) * BLOCK_BFP4
    } else {
        KV_1M + ((l - l / 4) * 8 + b % 32 / 4) * BLOCK
    }
}
// Free after QKV projection, before the next projection overwrites
// weights and activations. Keep the two 15-panel windows disjoint.
pub const TREE_WINDOW: u32 = 15;
pub const fn tree_window(group: u32) -> u32 {
    if group == 0 { 0x80000 } else { 0xe8000 }
}
const _: () = {
    assert!(tree_window(0) + TREE_WINDOW * BLOCK <= 0xc0000);
    assert!(tree_window(1) + TREE_WINDOW * BLOCK <= 0x140000);
};
pub fn kv_bytes(million: bool, l: u32) -> u32 {
    if million && l % 4 == 3 {
        BLOCK_BFP4
    } else {
        BLOCK
    }
}
/// Format::Bfp4 supports LoFi only. The BFP8 SWA phase count stays selectable.
pub fn kv_matrix(bytes: u32, phases: u32) -> (u32, u32) {
    if bytes == BLOCK_BFP4 {
        (7, 1)
    } else {
        (6, phases)
    }
}
pub fn decode_range_1m(l: u32, pos: u32, rank: u32) -> (u32, u32) {
    decode_range(l, pos, rank)
}
/// Fixed-width resident images have no batch field. Bit 24 distinguishes
/// token zero from the barrier initialization launch. Flags start at bit 25.
pub fn resident_arg_1m(pos: u32) -> u32 {
    assert!(pos < CTX_1M);
    pos | 1 << 24
}
/// The standalone attention image instead uses bits 20..25 for layer,
/// bit 28 for a nonzero launch and bit 29 for phase selection.
pub fn check_arg_1m(pos: u32, l: u32, phases: u32) -> u32 {
    assert!(pos < CTX_1M && l < 52 && (1..=2).contains(&phases));
    pos | l << 20 | 1 << 28 | (phases - 1) << 29
}
pub fn unpack_1m(a: u32) -> (u32, u32) {
    (a & (CTX_1M - 1), a >> 20 & 63)
}

#[test]
fn full_cache_stripes_bfp4_1m() {
    let mut next = [KV_1M; 8];
    for global in [false, true] {
        for l in (0..52).filter(|l| (l % 4 == 3) == global) {
            for stripe in 0..if global { 4096 } else { 8 } {
                let mut mask = 0;
                for b in stripe * 4..stripe * 4 + 4 {
                    for g in 0..2 {
                        let bank = packed_bank(l, g, b) as usize;
                        mask |= 1 << bank;
                        assert_eq!(next[bank], kv_address(true, l, b));
                        next[bank] += kv_bytes(true, l);
                        if !global {
                            assert_eq!(kv_address(true, l, b + 16352), kv_address(true, l, b));
                        }
                    }
                }
                assert_eq!(mask, 255);
            }
        }
    }
    assert_eq!(next, [KV_1M + BANK_1M; 8]);
    assert_eq!(BANK_1M * 8, 3_969_318_912);
}
#[test]
fn positions_and_ranges_1m() {
    for l in 0..52 {
        for p in [0, 1, 262143, 262144, 524288, 786432, 1048572, 1048575] {
            for flags in 0..128 {
                let a = resident_arg_1m(p) | flags << 25;
                assert_ne!(a, 0);
                assert_eq!(unpack_1m(a).0, p);
                assert_eq!(a >> 25, flags);
            }
            for phase in [1, 2] {
                let arg = check_arg_1m(p, l, phase);
                assert_eq!(unpack_1m(arg), (p, l));
                assert_eq!(arg >> 29, phase - 1);
            }
            let mut next = if l % 4 == 3 {
                0
            } else {
                p.saturating_sub(2047) / 64
            };
            for rank in 0..60 {
                let (lo, hi) = decode_range_1m(l, p, rank);
                assert_eq!(lo, next);
                assert!(hi >= lo);
                next = hi;
            }
            assert_eq!(next, p / 64 + 1);
        }
    }
}

// Single-stream scratch aliases independent-stream KV only while no streams
// are live. One expanded layer and eight chunks per bank, below TRACE.
pub const PANEL8: u32 = 34816;
pub const RING: u32 = STREAM_BASE;
pub const RING_BYTES: u32 = LAYER_BYTES / 18432 * PANEL8;
pub const X_LONG: u32 = 0xc8000000;
pub const LONG_CHUNKS: u32 = 64;
pub const fn long_x(chunk: u32) -> (u32, u32) {
    (chunk % 8, X_LONG + chunk / 8 * 512 * HIDDEN)
}
const _: () = {
    assert!(META < INPUT && INPUT < WAVE && WAVE + BLOCK <= BASE);
    assert!(BASE + 52 * LAYER_BYTES + 395 * 13 * 18432 <= 0x80000000);
    assert!(0xa0000000 <= PACKED && PACKED + PACKED_BANK_BYTES <= RING);
    assert!(RING + RING_BYTES <= X_LONG && RING_BYTES * 8 == 514_162_688);
    assert!(X_LONG + LONG_CHUNKS / 8 * 512 * HIDDEN <= TRACE);
    assert!(TRACE < COMPACT && COMPACT + 52 * 262144 <= WIDE_INPUT);
    assert!(WIDE_INPUT + 512 * HIDDEN <= ACTIVATIONS);
};

#[test]
fn long_workspace_is_bounded() {
    let end = X_LONG + LONG_CHUNKS / 8 * 512 * HIDDEN;
    for (a, b) in [
        (META, META + 65536 + 209 * HIDDEN),
        (INPUT, INPUT + 256 * HIDDEN),
        (LOGITS, LOGITS + 808192),
        (WAVE, WAVE + BLOCK),
        (BASE, weights(52, 0) + 395 * 13 * 18432),
        (0x80000000, 0xa0000000),
        (0x80000000, cache_base(51) + 67_108_864),
        (PACKED, PACKED + PACKED_BANK_BYTES),
        (TRACE, TRACE + 53 * TRACE_ROWS * HIDDEN),
        (COMPACT, COMPACT + 52 * 262144),
        (WIDE_INPUT, WIDE_INPUT + 512 * HIDDEN),
        (ACTIVATIONS, ACTIVATIONS + 26 * 65536),
    ] {
        assert!(b <= RING || end <= a);
    }
    let mut next = [X_LONG; 8];
    for i in 0..LONG_CHUNKS {
        let (bank, addr) = long_x(i);
        assert_eq!(next[bank as usize], addr);
        next[bank as usize] += 512 * HIDDEN;
    }
    assert_eq!(next, [end; 8]);
    let mut visits = vec![0u8; (8 * RING_BYTES / PANEL8) as usize];
    for t in 0..120 {
        for panel in (t / 8..LAYER_BYTES / 18432).step_by(15) {
            visits[(panel * 8 + t % 8) as usize] += 1;
            assert!(RING + (panel + 1) * PANEL8 <= X_LONG);
        }
    }
    assert!(visits.iter().all(|&v| v == 1));
}

#[test]
fn seed_fields_and_logit_bounds() {
    const {
        assert!(LOGITS + 16 * 808192 <= BASE && LOGITS + 32 * 808192 > BASE);
        assert!(INPUT + 32 * (HIDDEN + 512) <= LOGITS);
        assert!(COMPACT < 4_000_000_000);
    }
    for b in [2, 4, 8, 16, 32] {
        for s in 0..b {
            let n = 262144 / b;
            let a = seed_arg(b, s, n);
            assert_eq!(
                (a >> 30, a >> 24 & 31, a >> 18 & 63, a & 0x3ffff),
                (3, s, b, n)
            );
            for g in 0..104 {
                if b == 2 {
                    continue;
                }
                let tile = s + b * (g / pc_chunk(b));
                assert!(tile < 48 && tile % b == s);
            }
        }
    }
}

/// Fixed-width 512 only. Decode uses this bit for greedy selection.
pub const BFP_PROJ_1M: u32 = 1 << 31;

/// Count occupies 0..5, absolute chunk 9..19, layer 20..25, capture 26,
/// last 27, compressed 28 (reserved), fidelity 29..30 and BFP projection 31.
pub fn layer_arg_1m(pos: u32, count: u32, layer: u32, capture: bool, last: bool, mode: u32) -> u32 {
    assert!(pos.is_multiple_of(512) && (1..=64).contains(&count));
    assert!(pos <= CTX_1M - count * 512 && layer < 52);
    assert_eq!(mode & !(7 << 29), 0);
    mode | pos | (count - 1) | ((layer + 1) << 20)
        | ((capture as u32) << 26) | ((last as u32) << 27)
}

#[inline(always)]
pub const fn layer_flags_1m(arg: u32) -> u32 {
    (arg & !(3 << 25)) | ((arg >> 1) & (1 << 25))
}
