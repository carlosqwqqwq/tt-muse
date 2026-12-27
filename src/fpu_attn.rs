//! One job per tile. Stage Job at JOB, raw FP32 queries and gates at Q/G
//! (head-major, then token, then channel), and ondevice_attn::divisors at DIV.
//! Q is destructively normalized. Read FP32 results in the same order at OUT.
//! A rectangle of tiles shares a KV stream and must agree on mesh, bank,
//! address, first and blocks. Launch the whole rectangle. Clear CTRL..END
//! before launch. Standalone BF16 jobs use 32 KiB blocks, resident BFP8 uses 17 KiB and BFP4 uses 9 KiB.
//! Only live keys need be supplied in the last block (zero pad the rest).
//! Stream an immutable snapshot, including the oldest still visible local
//! keys before overwriting ring slots. No Phase 3 cache writes here.
#[cfg(target_arch = "riscv32")]
use super::tt::{Local, matrix::*};
use super::{ondevice_attn::head, ondevice_ops as op};
#[cfg(not(target_arch = "riscv32"))]
use tt_bare::{dataflow::Local, matrix::*};

pub const JOB: u32 = 0x20000;
pub const DIV: u32 = 0x20040;
pub const Q: u32 = 0x21000;
pub const G: u32 = 0x29000;
pub const OUT: u32 = 0x31000;
pub const LEFT: u32 = 0x39000;
pub const P: u32 = 0x3d000;
pub const RESULT: u32 = 0x3f000;
pub const KV: u32 = 0x43000;
pub const STATE: u32 = 0x53000;
const _: () = assert!(KV + 3 * 17408 <= STATE);
// Receive independently of the peer's KV reads and query packing.
pub const MERGE: u32 = 0x80000;
pub const MERGE_STATS: u32 = 0x8e000;
pub const CTRL: u32 = 0x53400;
pub const END: u32 = CTRL + 22 * 64;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Job {
    pub layer: u32,
    pub start: u32,
    /// Power of two in 4..=64. Pack 64/tokens consecutive heads in one group.
    pub tokens: u32,
    pub first: u32,
    pub blocks: u32,
    pub bank: u32,
    pub address: u32,
    pub leader: u32,
    pub rows: u32,
    pub cols: u32,
    /// Set to one to retain unnormalized OUT and STATE for KV sharding.
    pub partial: u32,
    /// One for independent tiles, three for plan's 8x2 sibling stripes.
    pub shards: u32,
}

/// Placement for one full 64-row tile. Gather heads starting at head
/// from the token interval in job. Only shard zero owns the final output.
#[cfg(not(target_arch = "riscv32"))]
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub tile: u32,
    pub head: u32,
    pub shard: u32,
    pub job: Job,
}

/// Each stream (bank, address) starts at absolute token first, typically
/// zero for global and start.saturating_sub(2047) for local attention.
/// Launch each wave on exactly its listed tiles, staging identical Q/G
/// on sibling shards. Independent column stripes use NoC 1 Y multicast.
#[cfg(not(target_arch = "riscv32"))]
pub fn plan(
    layer: u32,
    start: u32,
    batch: u32,
    first: u32,
    streams: [(u32, u32); 2],
) -> Vec<Vec<Placement>> {
    assert!(batch >= 4 && (batch.is_power_of_two() || batch.is_multiple_of(64)));
    assert!(
        first
            <= if layer % 4 == 3 {
                0
            } else {
                start.saturating_sub(2047)
            }
    );
    let tokens = batch.min(64);
    let heads = 64 / tokens;
    let mut waves = Vec::new();
    for begin in (0..batch).step_by(192) {
        let count = (batch - begin).min(192);
        let jobs = count / 4;
        let blocks = (start + begin + count - first).div_ceil(64);
        let shards = if jobs == 16 && blocks >= 3 { 3 } else { 1 };
        let rows = jobs.min(8);
        let cols = jobs / rows;
        let mut wave = Vec::new();
        for (group, (bank, address)) in streams.into_iter().enumerate() {
            for shard in 0..shards {
                let lo = blocks * shard / shards;
                let hi = blocks * (shard + 1) / shards;
                let leader = group as u32 * 6 + shard * cols;
                for rank in 0..jobs {
                    let tile = leader + rank % cols + rank / cols * 12;
                    let head = group as u32 * 16 + (rank * heads) % 16;
                    let job = Job {
                        layer,
                        start: start + begin + (rank * heads / 16) * tokens,
                        tokens,
                        first: first + lo * 64,
                        blocks: hi - lo,
                        bank,
                        address: address + lo * 32768,
                        leader,
                        rows,
                        cols,
                        partial: 0,
                        shards,
                    };
                    wave.push(Placement {
                        tile,
                        head,
                        shard,
                        job,
                    });
                }
            }
        }
        waves.push(wave);
    }
    waves
}

impl Job {
    fn overlaps(self, base: u32) -> bool {
        base < self.start + self.tokens
            && (self.layer % 4 == 3 || base + 63 >= self.start.saturating_sub(2047))
    }
    /// Mask selector on a live aligned 64x64 block. The oldest SWA block
    /// excludes the diagonal while the current block includes it.
    #[cfg(any(test, target_arch = "riscv32"))]
    fn prefill_mask(self, base: u32) -> u32 {
        if base == self.start {
            16
        } else if self.layer % 4 != 3 && base + 2048 == self.start {
            32
        } else {
            0
        }
    }
    fn position(self, r: usize) -> u32 {
        self.start + (r as u32 & (self.tokens - 1))
    }
    fn visible(self, r: usize, base: u32) -> core::ops::Range<usize> {
        let p = self.position(r);
        let lo = if self.layer % 4 == 3 {
            0
        } else {
            p.saturating_sub(2047)
        };
        let clip = |x: u32| x.saturating_sub(base).min(64) as usize;
        clip(lo)..clip(p + 1)
    }
}
fn local(a: u32, n: u32) -> Local {
    Local::new(a, n).ok().unwrap()
}
pub(crate) fn product(slot: u32, part: u32) -> Tile {
    let (k, a, b) = if part == 0 {
        (128, LEFT, slot)
    } else {
        (64, P, slot + 16384 + (part - 1) * 8192)
    };
    let n = Format::Bf16.bytes(k);
    Tile::new(
        Format::Bf16,
        Fidelity::HiFi3,
        k,
        Left::new(local(a, n)),
        Right::new(local(b, n)),
        Output::new(local(RESULT, Tile::OUTPUT_BYTES)),
    )
    .ok()
    .unwrap()
}

fn left_row(t: Tile, dst: &mut [u16], r: usize, x: &[f32]) {
    for (j, src) in x.as_chunks::<16>().0.iter().enumerate() {
        let i = t.left_index(r as u32, j as u32 * 16);
        op::pack_bf16(src, &mut dst[i..i + 16]);
    }
}
pub fn pack_queries(j: Job, q: &mut [f32], div: &[f32], dst: &mut [u16]) {
    assert!(q.len() == 8192 && j.tokens.is_power_of_two() && (4..=64).contains(&j.tokens));
    let t = product(KV, 0);
    for (r, row) in q.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        head(row, j.layer, j.position(r), 3.87, div);
        left_row(t, dst, r, row);
    }
}

/// One KV head, token-major raw K and V. Normalizes K in place.
pub fn pack_kv(layer: u32, base: u32, k: &mut [f32], v: &[f32], div: &[f32], dst: &mut [u16]) {
    assert!(
        k.len() == v.len() && k.len().is_multiple_of(128) && k.len() <= 8192 && dst.len() == 16384
    );
    if k.len() < 8192 {
        dst[8192..].fill(0)
    }

    let vt = product(KV, 1);
    for (r, (key, value)) in k
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(v.as_chunks::<128>().0.iter())
        .enumerate()
    {
        head(key, layer, base + r as u32, 1., div);
        for (d, face) in value.as_chunks::<16>().0.iter().enumerate() {
            let i = 8192 + d / 4 * 4096 + vt.right_index(r as u32, (d % 4 * 16) as u32);
            op::pack_bf16(face, &mut dst[i..i + 16]);
        }
    }
    op::pack_bf16_token_panel(k, 128, &mut dst[..8192]);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Row {
    pub max: f32,
    pub sum: f32,
    pub alpha: f32,
}
impl Row {
    pub const EMPTY: Self = Self {
        max: f32::NEG_INFINITY,
        sum: 0.,
        alpha: 1.,
    };
}
const SCALE: f32 = 0.088388346;
#[cfg(not(target_arch = "riscv32"))]
fn weights(x: &mut [f32], old: f32) -> (f32, f32) {
    let m = x.iter().fold(old, |a, &b| a.max(b * SCALE));
    let mut sum = 0.;
    for s in x {
        *s = op::attention_exp::<true>((*s * SCALE - m).max(-80.));
        sum += *s
    }
    (m, sum)
}

#[cfg(target_arch = "riscv32")]
fn weights(x: &mut [f32], old: f32) -> (f32, f32) {
    let c = [SCALE, core::f32::consts::LOG2_E, op::HI, op::LO, -80.];
    let p = op::POLY.as_ptr();
    unsafe { crate::user::ondevice_ops::rvv::softmax_weights(x, &c, p, old) }
}

// Cubic approximation to 2^x on [-0.5,0.5]. Folding the
// leading Chebyshev terms of x^4 and x^5 into lower powers keeps
// the error well below the rounding error of BF16 probabilities.
#[cfg(any(test, target_arch = "riscv32"))]
const EXP2: [f32; 4] = [0.055921, 0.24264, 0.693121, 0.999925];

#[test]
fn decode_exp2_accuracy() {
    for i in -65536..=65536 {
        let x = i as f32 / 131072.;
        let y = EXP2.into_iter().fold(0f32, |v, c| v.mul_add(x, c));
        assert!((y / x.exp2() - 1.).abs() < 0.00013);
    }
}

// Four complete faces, no causal/SWA edge. Read the score layout and
// write the transposed BF16 probability layout without a scratch round trip.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
unsafe fn full_row<const DECODE: bool>(scores: *const f32, dst: *mut u16, old: f32) -> (f32, f32) {
    let c = [
        SCALE,
        core::f32::consts::LOG2_E,
        if DECODE { 12582912. } else { op::HI },
        op::LO,
        -80.,
    ];
    let p = if DECODE {
        EXP2.as_ptr()
    } else {
        op::POLY.as_ptr()
    };
    unsafe { crate::user::ondevice_ops::rvv::softmax_full_row::<DECODE>(scores, dst, &c, p, old) }
}

#[cfg(target_arch = "riscv32")]
#[inline(never)]
// SFPU subtracts the maximum within this block. Convert the numerator
// and denominator to the running maximum before BF16 rounding. Dst
// statistics are replicated across columns, so read column zero only.
unsafe fn block_state(n: usize) {
    unsafe {
        // Only one of alpha and beta is non-unit. Evaluate exp(-|m-t|)
        // once, with the same split-ln2 reduction as op::exp.
        let constants = [
            SCALE,
            core::f32::consts::LOG2_E,
            12582912.,
            op::HI,
            op::LO,
            -80.,
            1.,
        ];
        crate::user::ondevice_ops::rvv::softmax_block(&constants, op::POLY.as_ptr(), STATE, n);
        crate::tt_bare::fence();
        super::hw_nvfp4::pack_p(n as u32);
    }
}

// Even parity of each four-row SFPU group, eight lanes per row.
#[cfg(target_arch = "riscv32")]
unsafe fn broadcast(base: usize, r: usize, x: f32) {
    unsafe {
        crate::tt_bare::tensix::broadcast(base, r, x);
    }
}

fn softmax<const DECODE: bool>(
    j: Job,
    base: u32,
    scores: &[f32],
    states: &mut [Row],
    #[cfg(not(target_arch = "riscv32"))] p: &mut [u16],
    scratch: &mut [f32],
) {
    let t = product(KV, 1);
    for (r, state) in states.iter_mut().enumerate() {
        let valid = j.visible(r, base);
        #[cfg(target_arch = "riscv32")]
        if valid.len() == 64 {
            let (m, s) = unsafe {
                full_row::<DECODE>(
                    scores.as_ptr().add(Tile::output_index(r as u32, 0)),
                    (P as *mut u16).add(r * 16),
                    state.max,
                )
            };
            state.alpha = op::attention_exp::<true>(op::sub(state.max, m));
            state.sum = op::madd(state.sum, state.alpha, s);
            state.max = m;
            continue;
        }
        for c in (0..64).step_by(16) {
            let i = Tile::output_index(r as u32, c as u32);
            scratch[c..c + 16].copy_from_slice(&scores[i..i + 16]);
        }
        scratch[..valid.start].fill(0.);
        scratch[valid.end..].fill(0.);
        state.alpha = 1.;
        if !valid.is_empty() {
            let (m, s) = weights(&mut scratch[valid], state.max);
            state.alpha = op::attention_exp::<true>(op::sub(state.max, m));
            state.sum = op::madd(state.sum, state.alpha, s);
            state.max = m;
        }
        #[cfg(not(target_arch = "riscv32"))]
        left_row(t, p, r, scratch);
        #[cfg(target_arch = "riscv32")]
        for (k, face) in scratch.chunks_exact(16).enumerate() {
            let i = t.left_index(r as u32, k as u32 * 16);
            unsafe {
                op::pack_bf16(face, region(P + i as u32 * 2, 16));
            }
        }
    }
}

fn combine(dst: &mut [f32], a: f32, src: &[f32], b: f32) {
    #[cfg(not(target_arch = "riscv32"))]
    for (x, &y) in dst.iter_mut().zip(src) {
        *x = x.mul_add(a, y * b)
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        crate::tt_bare::trisc2::rvv::combine(dst, src, a, b);
    }
}

/// Update full Prefill blocks in groups of 16. Dst statistics have a
/// 64-byte row stride. Row state in L1 has a 12-byte stride. Preserve the
/// scalar split-ln2 FMA order and replicate beta to the eight even lanes.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
unsafe fn prefill_state() {
    let constants = [
        SCALE,
        core::f32::consts::LOG2_E,
        12582912.,
        op::HI,
        op::LO,
        -80.,
        1.,
    ];
    unsafe {
        crate::user::ondevice_ops::rvv::softmax_prefill(&constants, op::POLY.as_ptr(), STATE);
        super::hw_nvfp4::pack_p(64);
    }
}

// For normalized Prefill the QK destination also selects the Dst mask.
// Decode still packs raw edge scores at SCORES+16.
#[cfg(target_arch = "riscv32")]
const SCORES: u32 = 0x54000;

// Q is dead after left packing. Keep the two PV halves there in native
// face order. PACR adds the new delta directly, so only rows whose max
// increased need an explicit pass over the previous numerator.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
unsafe fn rescale_pv() {
    unsafe {
        crate::user::ondevice_ops::rvv::rescale_pv(STATE, Q);
    }
}

fn accumulate(states: &[Row], out: &mut [f32], delta: &[f32], half: usize) {
    for (r, s) in states.iter().enumerate() {
        #[cfg(target_arch = "riscv32")]
        unsafe {
            crate::user::ondevice_ops::rvv::accumulate_4x16(
                out.as_mut_ptr().add(r * 128 + half * 64),
                delta.as_ptr().add(Tile::output_index(r as u32, 0)),
                s.alpha,
            );
        }
        #[cfg(not(target_arch = "riscv32"))]
        for c in (0..64).step_by(16) {
            let i = Tile::output_index(r as u32, c as u32);
            let d = r * 128 + half * 64 + c;
            combine(&mut out[d..d + 16], s.alpha, &delta[i..i + 16], 1.);
        }
    }
}

/// Merge unnormalized partials before calling finish once.
pub fn merge(states: &mut [Row], out: &mut [f32], other: &[Row], values: &[f32]) {
    assert!(
        states.len() == other.len() && values.len() == out.len() && out.len() == states.len() * 128
    );
    for (r, (x, y)) in states.iter_mut().zip(other).enumerate() {
        if y.sum.to_bits() == 0 {
            continue;
        }
        let m = if op::less(x.max, y.max) { y.max } else { x.max };
        let a = op::attention_exp::<true>(op::sub(x.max, m));
        let b = op::attention_exp::<true>(op::sub(y.max, m));
        let range = r * 128..r * 128 + 128;
        combine(&mut out[range.clone()], a, &values[range], b);
        x.max = m;
        x.sum = op::madd(x.sum, a, op::mul(y.sum, b));
    }
}
pub fn finish(states: &[Row], out: &mut [f32], gate: &[f32]) {
    for (r, s) in states.iter().enumerate() {
        assert!(s.sum.to_bits() != 0);
        let range = r * 128..r * 128 + 128;
        op::gate_output(&mut out[range.clone()], &gate[range], s.sum);
    }
}

#[cfg(target_arch = "riscv32")]
use super::tt;
#[cfg(target_arch = "riscv32")]
unsafe fn region<'a, T>(addr: u32, n: usize) -> &'a mut [T] {
    unsafe { core::slice::from_raw_parts_mut(addr as *mut T, n) }
}

/// # Safety
/// Call on BRISC and all three TRISCs with their physical hart ids.
/// Reserve the memory and multicast rectangle described in the module ABI.
/// Rectangles must have disjoint columns for concurrent Y-axis multicast.
#[cfg(target_arch = "riscv32")]
pub unsafe fn run_prefill_tile<const HART: u32>(tile: u32) -> u32 {
    unsafe { run_core::<HART, false>(tile, false) }
}
/// NORMALIZED means Q has already been scaled and rotated by the token owner.
#[cfg(target_arch = "riscv32")]
pub unsafe fn run_core<const HART: u32, const NORMALIZED: bool>(tile: u32, million: bool) -> u32 {
    let hart = HART;
    use tt::{Barrier, Dram, Group, Mesh, Noc, Semaphore};
    unsafe {
        let j = (JOB as *const Job).read();
        let sem = |i: u32| Semaphore::new(local(CTRL + i * 64, 64)).ok().unwrap();
        let io = Barrier::new(sem(0), sem(1), if NORMALIZED { 5 } else { 4 })
            .ok()
            .unwrap();
        let math = Barrier::new(sem(2), sem(3), if NORMALIZED { 4 } else { 3 })
            .ok()
            .unwrap();
        let bytes = if NORMALIZED {
            super::schedule::kv_bytes(million, j.layer)
        } else {
            32768
        };
        let (fmt, phases) = super::schedule::kv_matrix(bytes, super::schedule::ATTENTION_PHASES);
        let slot = |i: u32| KV + (i & 1) * 32768;
        let root = NORMALIZED || j.shards == 1 || tile % 6 < 2;
        assert!(
            j.shards == 1
                || (!NORMALIZED && j.shards == 3 && j.cols == 2 && j.rows == 8 && j.partial == 0)
        );
        if hart == 0 {
            let mesh = Mesh::new(j.leader, j.rows, j.cols).ok().unwrap();
            let mut group = Group::new(tile, mesh, local(CTRL + 256, tt::GROUP_BYTES))
                .ok()
                .unwrap();
            tt::transfers(tile, |q| {
                for i in 0..j.blocks {
                    let dst = local(slot(i), bytes);
                    if tile == j.leader {
                        // The engine passes the bank of the first block of this shard.
                        let bank = if NORMALIZED {
                            (j.bank + 2 * i) % 8
                        } else {
                            j.bank
                        };
                        // Normalized jobs encode the first staged block in address.
                        let addr = if NORMALIZED {
                            let block = j.first / 64 + i;
                            if block >= j.address {
                                super::schedule::WAVE
                            } else {
                                super::schedule::kv_address(million, j.layer, block)
                            }
                        } else {
                            j.address + i * 32768
                        };
                        let src = Dram::new(bank, addr, bytes).ok().unwrap();
                        let e = q.read(Noc::Zero, src, dst).ok().unwrap();
                        q.wait(e).ok().unwrap();
                    }
                    // At round i all local TRISCs have released i-2.
                    group.barrier(q, Noc::One).ok().unwrap();
                    group
                        .broadcast(q, Noc::One, 0, dst, tt::Broadcast::Multicast(tt::Axis::Y))
                        .ok()
                        .unwrap();
                    io.wait();
                }
                if !NORMALIZED && j.shards == 3 {
                    // Wait for every producer, then reuse the two KV slots
                    // and the spent Q buffer as incoming O and row state.
                    io.wait();
                    let mesh = Mesh::new(tile % 12 / 6 * 6, 8, 6).ok().unwrap();
                    let mut all = Group::new(tile, mesh, local(CTRL + 13 * 64, tt::GROUP_BYTES))
                        .ok()
                        .unwrap();
                    all.barrier(q, Noc::One).ok().unwrap();
                    if root {
                        for i in 0..2 {
                            let peer = tile + 2 * (i + 1);
                            for (src, dst, len) in
                                [(OUT, slot(i), 32768), (STATE, Q + 768 * i, 768)]
                            {
                                let from = tt::Peer::new(peer, local(src, len)).ok().unwrap();
                                let e = q.read(Noc::Zero, from, local(dst, len)).ok().unwrap();
                                q.wait(e).ok().unwrap();
                            }
                        }
                    }
                    all.barrier(q, Noc::One).ok().unwrap();
                    io.wait();
                }
            });
        } else if NORMALIZED && hart == 1 {
            for i in 0..j.blocks {
                io.wait();
                if j.overlaps(j.first + i * 64) {
                    // QK entry and both PV entry/exit barriers.
                    for _ in 0..5 {
                        math.wait();
                    }
                }
            }
        } else {
            if hart == 4 {
                if NORMALIZED {
                    for (r, row) in region::<f32>(Q, 8192).chunks_exact(128).enumerate() {
                        left_row(product(KV, 0), region(LEFT, 8192), r, row);
                    }
                } else {
                    pack_queries(j, region(Q, 8192), region(DIV, 64), region(LEFT, 8192));
                }
                region::<Row>(STATE, 64).fill(Row::EMPTY);
                region::<f32>(OUT, 8192).fill(0.);
            }
            let mut first = true;
            for i in 0..j.blocks {
                io.wait();
                let base = j.first + i * 64;
                if !j.overlaps(base) {
                    continue;
                }
                if NORMALIZED {
                    super::hw_nvfp4::matrix_run::<HART, true, false>(
                        math,
                        LEFT,
                        if base == j.start {
                            SCORES + 16
                        } else if j.layer % 4 != 3 && base + 2048 == j.start {
                            SCORES + 32
                        } else {
                            SCORES
                        },
                        phases,
                        false,
                        1,
                        true,
                        slot(i),
                        8,
                        first,
                        fmt,
                    );
                } else {
                    product(slot(i), 0).pipeline(hart, math, 1);
                }
                if hart == 4 && NORMALIZED {
                    prefill_state();
                    if j.layer % 4 != 3 && base + 2048 == j.start {
                        // Row 63 sees no keys at this edge.
                        region::<Row>(STATE, 64)[63] = Row::EMPTY;
                    }
                } else if hart == 4 {
                    softmax::<false>(
                        j,
                        j.first + i * 64,
                        core::slice::from_raw_parts(RESULT as *const f32, 4096),
                        region(STATE, 64),
                        region(STATE + 768, 64),
                    );
                }
                if !NORMALIZED {
                    math.wait();
                }
                if NORMALIZED && !first && hart == 4 {
                    rescale_pv();
                }
                for part in 1..=2 {
                    if NORMALIZED {
                        super::hw_nvfp4::matrix_run::<HART, true, false>(
                            math,
                            P,
                            Q + (part - 1) * 16384,
                            phases,
                            !first,
                            1,
                            true,
                            slot(i) + (part + 1) * (bytes / 4),
                            4,
                            false,
                            fmt,
                        );
                    } else {
                        product(slot(i), part).pipeline(hart, math, 1);
                    }
                    if !NORMALIZED && hart == 4 {
                        accumulate(
                            region(STATE, 64),
                            region(OUT, 8192),
                            region(RESULT, 4096),
                            part as usize - 1,
                        );
                    }
                    if !NORMALIZED {
                        math.wait();
                    }
                }
                first = false;
            }
            if NORMALIZED && !first && hart == 4 {
                // OUT was cleared on entry. Convert to row order only once.
                for half in 0..2 {
                    accumulate(
                        region(STATE, 64),
                        region(OUT, 8192),
                        region(Q + half * 16384, 4096),
                        half as usize,
                    );
                }
            }
            if !NORMALIZED && j.shards == 3 {
                io.wait();
                io.wait();
                if hart == 4 && root {
                    for i in 0..2 {
                        merge(
                            region(STATE, 64),
                            region(OUT, 8192),
                            region(Q + 768 * i, 64),
                            region(slot(i), 8192),
                        );
                    }
                }
            }
            if hart == 4 && root && j.partial == 0 {
                finish(region(STATE, 64), region(OUT, 8192), region(G, 8192));
            }
        }
        io.wait();
        tile
    }
}

#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/schedule.rs"
)]
pub mod prefill {
    #[brisc]
    fn dma(t: u32, _a: u32) -> u32 {
        unsafe { fpu_attn::run_prefill_tile::<0>(t) }
    }
    #[trisc0]
    fn unpack(t: u32, _a: u32) -> u32 {
        unsafe { fpu_attn::run_prefill_tile::<2>(t) }
    }
    #[trisc1]
    fn math(t: u32, _a: u32) -> u32 {
        unsafe { fpu_attn::run_prefill_tile::<3>(t) }
    }
    #[trisc2]
    fn pack(t: u32, _a: u32) -> u32 {
        unsafe { fpu_attn::run_prefill_tile::<4>(t) }
    }
}

// BF16 specialization of tt_bare/examples/support/matrix_ref.rs for finite
// normal operands and zero. SrcB (Left) contributes its high seven bits;
// SrcA contributes the high five, then the low three padded with two zeros.
// Each octet aligns magnitudes before signed summation. The two octets
// and the previous FP32 destination are realigned after *each* phase.
#[cfg(not(target_arch = "riscv32"))]
mod model {
    use super::*;
    #[inline]
    fn round(x: i64, n: i32) -> i64 {
        if n == 0 {
            x
        } else {
            (x + (1i64 << (n - 1))) >> n
        }
    }
    fn octet(a: &[u16], b: &[u16]) -> ([i64; 2], i32) {
        let mut lanes = [(0, 0, 0, 0); 8];
        let mut top = -127;
        for i in 0..8 {
            let l = a[i] as i32;
            let r = b[i * 16] as i32;
            let le = (l >> 7) & 255;
            let re = (r >> 7) & 255;
            if le == 0 || re == 0 {
                continue;
            }
            let e = le + re - 254;
            top = top.max(e);
            let m = ((l & 127) | 128) >> 1;
            lanes[i] = (
                m * (((r & 127) | 128) >> 3),
                m * ((r & 7) << 2),
                e,
                1 - ((l ^ r) >> 15) * 2,
            );
        }
        let mut sums = [0; 2];
        for (a, b, e, s) in lanes {
            let n = (top - e).clamp(0, 16);
            sums[0] += i64::from(s) * round(a.into(), n);
            sums[1] += i64::from(s) * round(b.into(), n);
        }
        ([sums[0] << 13, sums[1] << 13], top)
    }
    fn step(a: i64, e: i32, b: i64, f: i32, dst: u32) -> u32 {
        let g = ((dst >> 23) & 255) as i32 - 127;
        let top = e.max(f).max(g);
        let prev = if dst == 0 {
            0
        } else {
            i64::from(0x800000 | (dst & 0x7fffff))
        };
        let fixed = round(a, (top - e).min(31))
            + round(b, (top - f).min(31))
            + (1 - 2 * i64::from(dst >> 31)) * round(prev, (top - g).min(31));
        if fixed == 0 {
            return 0;
        }
        let shift = fixed.unsigned_abs().ilog2() as i32 - 23;
        let sig = if shift >= 0 {
            round(fixed.abs(), shift)
        } else {
            fixed.abs() << -shift
        };
        let biased = 127 + top + shift;
        if biased <= 0 {
            return 0;
        }
        assert!(biased < 255);
        (u32::from(fixed < 0) << 31) | (((biased as u32 - 1) << 23) + sig as u32)
    }
    pub(super) fn matmul(tile: Tile, l: &[u16], r: &[u16], out: &mut [f32]) {
        for row in 0..64 {
            for col in 0..64 {
                let mut dst = 0;
                for k in (0..tile.depth()).step_by(16) {
                    let a = &l[tile.left_index(row, k)..];
                    let b = &r[tile.right_index(k, col)..];
                    let (x, e) = octet(a, b);
                    let (y, f) = octet(&a[8..], &b[128..]);
                    dst = step(x[0], e, y[0], f, dst);
                    dst = step(x[1], e - 5, y[1], f - 5, dst);
                }
                out[Tile::output_index(row, col)] = f32::from_bits(dst);
            }
        }
    }
}

/// Execute the same packed products, masks and online recurrence on CPU.
/// As on device, partial jobs return ungated accumulators.
#[cfg(not(target_arch = "riscv32"))]
pub fn simulate(j: Job, q: &mut [f32], gate: &[f32], kv: &[u16]) -> (Vec<Row>, Vec<f32>) {
    let mut left = vec![0; 8192];
    pack_queries(j, q, &super::ondevice_attn::divisors(), &mut left);
    let mut p = vec![0; 4096];
    let mut tmp = vec![0.; 4096];
    let mut out = vec![0.; 8192];
    let mut state = vec![Row::EMPTY; 64];
    assert_eq!(kv.len(), j.blocks as usize * 16384);
    for (i, block) in kv.as_chunks::<16384>().0.iter().enumerate() {
        if !j.overlaps(j.first + i as u32 * 64) {
            continue;
        }
        model::matmul(product(KV, 0), &left, block, &mut tmp);
        softmax::<false>(
            j,
            j.first + i as u32 * 64,
            &tmp,
            &mut state,
            &mut p,
            &mut [0.; 64],
        );
        for half in 0..2 {
            model::matmul(
                product(KV, 1 + half as u32),
                &p,
                &block[8192 + half * 4096..],
                &mut tmp,
            );
            accumulate(&state, &mut out, &tmp, half);
        }
    }
    if j.partial == 0 {
        finish(&state, &mut out, gate)
    }
    (state, out)
}

#[cfg(target_arch = "riscv32")]
pub use super::engine::stream_io as batch_io;
/// One independent 16-head GQA shard. BRISC prefetches i+1 while
/// the three TRISCs consume i. Only 16 query rows are live.
#[cfg(target_arch = "riscv32")]
pub unsafe fn decode<const H: u32, const BATCH: bool, C: super::engine::Cache>(
    tile: u32,
    j: Job,
    group: u32,
    phases: u32,
) {
    unsafe {
        decode_inner::<H, BATCH, false, C>(tile, j, group, phases);
    }
}

#[cfg(target_arch = "riscv32")]
pub unsafe fn decode_inner<
    const H: u32,
    const BATCH: bool,
    const TREE: bool,
    C: super::engine::Cache,
>(
    tile: u32,
    j: Job,
    group: u32,
    phases: u32,
) {
    use super::schedule::*;
    use tt::{Barrier, Dram, Noc, Semaphore};
    unsafe {
        let sem = |i| Semaphore::new(local(CTRL + i * 64u32, 64)).ok().unwrap();
        let io = Barrier::new(sem(0u32), sem(1u32), 4).ok().unwrap();
        let math = Barrier::new(sem(2u32), sem(3u32), 3).ok().unwrap();
        let bytes = kv_bytes(C::MILLION, j.layer);
        let (fmt, phases) = kv_matrix(bytes, phases);
        let local_blocks = j.blocks.saturating_sub(TREE_WINDOW);
        let slot = |i: u32| {
            if TREE && i >= local_blocks {
                tree_window(group) + (i - local_blocks) * bytes
            } else {
                KV + (i % if BATCH { 3 } else { 2 }) * BLOCK
            }
        };
        if BATCH && H == 0 {
            // Two reads in flight plus the slot consumed by the math harts.
            // The next rendezvous releases the previous compute slot.
            tt::transfers_on(tile, Noc::Zero, |q| {
                let mut pending = None;
                for i in 0..j.blocks {
                    let block = j.first / 64 + i;
                    let src = Dram::new(
                        packed_bank(j.layer, group, block),
                        stream_kv(j.bank, j.address, j.layer, block),
                        17408,
                    )
                    .ok()
                    .unwrap();
                    let next = q.read(Noc::Zero, src, local(slot(i), 17408)).ok().unwrap();
                    if let Some(e) = pending.replace(next) {
                        q.wait(e).ok().unwrap();
                        io.wait();
                    }
                }
                if let Some(e) = pending {
                    q.wait(e).ok().unwrap();
                    io.wait();
                }
            });
        } else if H == 0 {
            tt::transfers_on(tile, if TREE { Noc::Zero } else { Noc::One }, |q| {
                for i in 0..j.blocks {
                    if TREE && i >= local_blocks {
                        io.wait();
                        continue;
                    }
                    let block = j.first / 64 + i;
                    let src = Dram::new(
                        packed_bank(j.layer, group, block),
                        kv_address(C::MILLION, j.layer, block),
                        bytes,
                    )
                    .ok()
                    .unwrap();
                    let e = q
                        .read(
                            if TREE { Noc::Zero } else { Noc::One },
                            src,
                            local(slot(i), if C::MILLION { bytes } else { BLOCK }),
                        )
                        .ok()
                        .unwrap();
                    q.wait(e).ok().unwrap();
                    io.wait();
                }
            });
        } else {
            if H == 4 {
                for (r, row) in region::<f32>(Q + group * 8192, 2048)
                    .chunks_exact(128)
                    .enumerate()
                {
                    left_row(product(KV, 0), region(LEFT, 8192), r, row);
                }
                region::<Row>(STATE, 16).fill(Row::EMPTY);
                region::<f32>(OUT, 2048).fill(0.);
            }
            for i in 0..j.blocks {
                io.wait();
                // For a tree query only the lower sliding-window bound
                // moves with depth. The final prefix panel stops at pos.
                let mut bounds = j;
                if TREE && j.first + i * 64 + 64 <= j.start + 1 {
                    bounds.start += j.address;
                }
                let full = H == 4
                    && bounds.visible(0, j.first + i * 64).len() == 64
                    && bounds.visible(15, j.first + i * 64).len() == 64;
                super::hw_nvfp4::matrix_run::<H, BATCH, true>(
                    math,
                    LEFT,
                    if full { SCORES } else { SCORES + 16 },
                    phases,
                    false,
                    1,
                    true,
                    slot(i),
                    8,
                    i == 0,
                    fmt,
                );
                if H == 4 && full {
                    block_state(16);
                } else if H == 4 {
                    softmax::<true>(
                        bounds,
                        j.first + i * 64,
                        core::slice::from_raw_parts((SCORES + 16) as *const f32, 4096),
                        region(STATE, 16),
                        region(STATE + 768, 64),
                    );
                }
                if H == 4 && i > 0 {
                    for r in 0..16 {
                        broadcast(320, r, (*(STATE as *const Row).add(r)).alpha);
                    }
                    crate::tt_bare::fence();
                }
                for part in 1..=2 {
                    super::hw_nvfp4::matrix_run::<H, BATCH, true>(
                        math,
                        P,
                        RESULT + (part - 1) * 8192,
                        phases,
                        i == 0,
                        1,
                        true,
                        slot(i) + (part + 1) * (bytes / 4),
                        4,
                        false,
                        fmt,
                    );
                }
            }
            if H == 4 && j.blocks > 0 {
                super::hw_nvfp4::spill::<BATCH>();
                for half in 0..if BATCH { core::hint::black_box(2) } else { 2 } {
                    for r in 0..16 {
                        for c in (0..64).step_by(16) {
                            let src = RESULT + half * 8192 + 4 * Tile::output_index(r, c) as u32;
                            core::ptr::copy_nonoverlapping(
                                src as *const u32,
                                (OUT + r * 512 + half * 256 + c * 4) as *mut u32,
                                16,
                            );
                        }
                    }
                }
            }
        }
        io.wait();
    }
}

#[cfg(target_arch = "riscv32")]
pub unsafe fn reduce_decode(group: u32, last: bool, slot: u32) {
    unsafe {
        if last {
            for r in 0..16 {
                let sum = (*(STATE as *const Row).add(r)).sum;
                assert!(sum.to_bits() != 0);
                crate::user::ondevice_ops::rvv::scale_gate_128(
                    op::div(1., sum),
                    OUT + r as u32 * 512,
                    G + group * 8192 + r as u32 * 512,
                );
            }
        } else {
            merge(
                region(STATE, 16),
                region(OUT, 2048),
                region(MERGE_STATS + slot * 192, 16),
                region(MERGE + slot * 8192, 2048),
            );
        }
    }
}

/// Update one row in the native K-transposed / V-right panel.
pub fn append_row(dst: &mut [u16], row: usize, k: &[f32], v: &[f32]) {
    let mut tmp = [0u16; 128];
    op::pack_bf16(k, &mut tmp);
    for (i, x) in tmp.into_iter().enumerate() {
        dst[i / 16 * 1024 + row / 16 * 256 + i % 16 * 16 + row % 16] = x;
    }
    let t = product(KV, 1);
    for d in 0..8 {
        let i = 8192 + d / 4 * 4096 + t.right_index(row as u32, (d % 4 * 16) as u32);
        op::pack_bf16(&v[d * 16..d * 16 + 16], &mut dst[i..i + 16]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_ref::*;
    fn input(mut seed: u32, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * (scale / 2147483648.)
            })
            .collect()
    }
    #[test]
    fn decode_panels_and_tree() {
        use crate::schedule::decode_range;
        let k = input(123, 8192, 1.);
        let v = input(456, 8192, 1.);
        let mut expected = vec![0; 16384];
        let mut normalized = k.clone();
        pack_kv(
            3,
            0,
            &mut normalized,
            &v,
            &crate::ondevice_attn::divisors(),
            &mut expected,
        );
        let mut panel = vec![0; 16384];
        for r in 0..64 {
            let row = r * 128..r * 128 + 128;
            append_row(&mut panel, r, &normalized[row.clone()], &v[row]);
        }
        assert_eq!(panel, expected);
        for pos in [512u32, 4096, 32768, 262140, 262143] {
            for l in [2, 3] {
                let start = if l == 3 { 0 } else { pos.saturating_sub(2047) };
                let mut next = start / 64;
                let mut states = vec![Row::EMPTY; 60];
                let mut out = vec![[0f32; 128]; 60];
                let mut reference = [0f32; 128];
                let mut denom = 0.;
                for rank in 0..60 {
                    let (lo, hi) = decode_range(l, pos, rank as u32);
                    assert_eq!(lo, next);
                    next = hi;
                    for b in lo..hi {
                        let count = ((b * 64 + 64).min(pos + 1) - (b * 64).max(start)) as f32;
                        let m = (b % 17) as f32 / 4.;
                        let val = &v[(b % 64) as usize * 128..][..128];
                        let w = (m - 4.).exp() * count;
                        denom += w;
                        for (x, y) in reference.iter_mut().zip(val) {
                            *x += y * w;
                        }
                        merge(
                            &mut states[rank..rank + 1],
                            &mut out[rank],
                            &[Row {
                                max: m,
                                sum: count,
                                alpha: 1.,
                            }],
                            &val.iter().map(|x| x * count).collect::<Vec<_>>(),
                        );
                    }
                }
                assert_eq!(next, pos / 64 + 1);
                for step in crate::schedule::MERGE_STEPS {
                    let step = step as usize;
                    for r in 0..60 - step {
                        let index = if step < 12 { r % 12 } else { r };
                        if index % (step * 2) != 0 || (step < 12 && index + step >= 12) {
                            continue;
                        }
                        let other = states[r + step];
                        let values = out[r + step];
                        merge(&mut states[r..r + 1], &mut out[r], &[other], &values);
                    }
                }
                finish(&states[..1], &mut out[0], &[0.; 128]);
                for x in &mut reference {
                    *x /= 2. * denom;
                }
                let (diff, cos) = compare(&reference, &out[0]);
                assert!(cos >= 0.9999 && diff < 0.0001);
            }
        }
    }
    fn case(layer: u32, start: usize, b: usize) {
        let n = start + b;
        let local = layer % 4 != 3;
        let div = crate::ondevice_attn::divisors();
        let keys = input(81, n * 256, 1.);
        let values = input(79, n * 256, 0.0625);
        let queries = input(29, b * 4096, 1.);
        let gates = input(37, b * 4096, 2.);
        let mut cache = Cache::new();
        let mut expected = Vec::new();
        for pos in 0..n {
            let row = pos * 256..pos * 256 + 256;
            let mut key = keys[row.clone()].to_vec();
            reference_heads(&mut key, pos, local, 1.);
            cache.push_back((key, values[row].to_vec()));
            if local && cache.len() > 2048 {
                cache.pop_front();
            }
            if pos >= start {
                let i = (pos - start) * 4096;
                let mut q = queries[i..i + 4096].to_vec();
                reference_heads(&mut q, pos, local, 3.87);
                expected.extend(reference_attention(&cache, &q, &gates[i..i + 4096]));
            }
        }
        let mut got = vec![0.; b * 4096];
        let tokens = b.min(64);
        let waves = plan(
            layer,
            start as u32,
            b as u32,
            0,
            [(0, 0x4000000), (1, 0x4000000)],
        );
        for group in 0..2 {
            let mut packed = vec![0; n.div_ceil(64) * 16384];
            for (i, dst) in packed.as_chunks_mut::<16384>().0.iter_mut().enumerate() {
                let gather = |x: &[f32]| {
                    (i * 64..n.min(i * 64 + 64))
                        .flat_map(|p| {
                            let a = p * 256 + group * 128;
                            x[a..a + 128].iter().copied()
                        })
                        .collect::<Vec<_>>()
                };
                pack_kv(
                    layer,
                    i as u32 * 64,
                    &mut gather(&keys),
                    &gather(&values),
                    &div,
                    dst,
                );
            }
            for wave in &waves {
                for root in wave
                    .iter()
                    .filter(|p| p.shard == 0 && p.head / 16 == group as u32)
                {
                    let t = root.job.start as usize - start;
                    let h = root.head as usize;
                    let at = |r: usize| (t + r % tokens) * 4096 + (h + r / tokens) * 128;
                    let gather = |x: &[f32]| {
                        (0..64)
                            .flat_map(|r| x[at(r)..at(r) + 128].iter().copied())
                            .collect::<Vec<_>>()
                    };
                    let gate = gather(&gates);
                    let run = |p: &Placement| {
                        let j = p.job;
                        let i = (j.address as usize - 0x4000000) / 2;
                        simulate(
                            Job { partial: 1, ..j },
                            &mut gather(&queries),
                            &gate,
                            &packed[i..i + j.blocks as usize * 16384],
                        )
                    };
                    let (mut states, mut out) = run(root);
                    for shard in 1..root.job.shards {
                        let peer = wave
                            .iter()
                            .find(|p| p.tile == root.tile + 2 * shard)
                            .unwrap();
                        assert_eq!((peer.head, peer.job.start), (root.head, root.job.start));
                        let (rhs, values) = run(peer);
                        merge(&mut states, &mut out, &rhs, &values);
                    }
                    finish(&states, &mut out, &gate);
                    for (r, v) in out.as_chunks::<128>().0.iter().enumerate() {
                        got[at(r)..at(r) + 128].copy_from_slice(v);
                    }
                }
            }
        }
        let (err, cos) = compare(&got, &expected);
        eprintln!("layer {layer} start {start} B {b} max {err} cosine {cos}");
        assert!(cos >= 0.9999 && err < 0.002);
    }
    #[test]
    fn layout_and_phases() {
        assert_eq!(Format::Bf16.bytes(128), 16384);
        assert_eq!(Format::Bf16.bytes(64), 8192);
        assert_eq!(Tile::OUTPUT_BYTES, 16384);
        for part in 0..3 {
            let tile = product(KV, part);
            assert_eq!(tile.left().region().bytes(), tile.depth() * 128);
            assert_eq!(tile.right().region().bytes(), tile.depth() * 128);
            let mut l = vec![0; tile.depth() as usize * 64];
            let mut r = l.clone();
            let mut dst = vec![0.; 4096];
            // The least BF16 bit survives on SrcA but drops on SrcB.
            l[tile.left_index(17, tile.depth() - 1)] = 0x3f81;
            r[tile.right_index(tile.depth() - 1, 37)] = 0xbf81;
            model::matmul(tile, &l, &r, &mut dst);
            assert_eq!(dst[Tile::output_index(17, 37)], -1.0078125);
            assert_eq!(dst.iter().filter(|v| **v != 0.).count(), 1);
        }
    }
    #[test]
    fn coverage() {
        for b in [4, 8, 16, 32, 64, 128, 192, 256, 512] {
            let mut seen = vec![0; b as usize * 32];
            for wave in plan(2, 2040, b, 0, [(0, 0x4000000), (1, 0x4000000)]) {
                let mut used = [false; 120];
                assert!(wave.len() <= 96);
                for p in wave {
                    assert!(!core::mem::replace(&mut used[p.tile as usize], true));
                    if p.shard != 0 {
                        continue;
                    }
                    for r in 0..64 {
                        let h = p.head + r as u32 / p.job.tokens;
                        let t = p.job.position(r) - 2040;
                        seen[(t * 32 + h) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|n| *n == 1));
        }
    }
    #[test]
    fn local() {
        for b in [16, 32, 64, 128, 256] {
            case(0, 0, b)
        }
    }
    #[test]
    fn window() {
        for b in [16, 32, 64, 128, 256] {
            case(2, 2040, b)
        }
    }
    #[test]
    fn global() {
        for b in [16, 32, 64, 128, 256] {
            case(3, 2040, b)
        }
    }
}

// Native BFP8 tiles have one exponent per contiguous 16 payload bytes.
// K shares its exponent across tokens, V across channels.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
unsafe fn face(src: *const f32, stride: usize, header: *mut u8, payload: *mut u8) {
    unsafe {
        crate::tt_bare::trisc2::rvv::pack_bfp8_face(src, stride, header, payload);
    }
}

#[cfg(target_arch = "riscv32")]
pub unsafe fn pack_kv_bfp8(d: u32) {
    let key = d < 4;
    let n = if key { 128 } else { 256 };
    let src = 0x60000 as *const f32;
    let dst = 0x68000 as *mut u8;
    unsafe {
        for i in 0..n {
            let x = if key {
                (i / 64 * 16 + i % 16) + i % 64 / 16 * 512
            } else {
                (i / 64 * 16 + i % 16) * 64 + i % 64 / 16 * 16
            };
            face(
                src.add(x),
                if key { 128 } else { 4 },
                dst.add(i),
                dst.add(n + i * 16),
            );
        }
    }
}

fn quant(x: f32, e: u32) -> u8 {
    let bits = x.to_bits();
    if bits & 0x7f800000 == 0 {
        return 0;
    }
    let shift = 17 + e - ((bits >> 23) & 255);
    if shift > 24 {
        return 0;
    }
    let m = (bits & 0x7fffff) | 0x800000;
    let q = ((m + ((1 << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift).min(127);
    if q == 0 {
        0
    } else {
        (q | ((bits >> 24) & 128)) as u8
    }
}
pub fn append8(dst: &mut [u8], row: usize, k: &[f32], v: &[f32]) {
    for (d, &x) in k.iter().enumerate() {
        let i = d / 16 * 64 + row / 16 * 16 + d % 16;
        let old = dst[i] as u32;
        let e = old.max((x.to_bits() >> 23) & 255);
        dst[i] = e as u8;
        let a = &mut dst[512 + i * 16..528 + i * 16];
        if old != 0 && e >= old + 8 {
            a.fill(0)
        } else if old != 0 && e > old {
            let n = (e - old).min(8);
            #[cfg(target_arch = "riscv32")]
            unsafe {
                // RNE right shift of a sign-magnitude face. The largest
                // biased value is 254, so byte lanes cannot overflow.
                crate::tt_bare::trisc2::rvv::rebase_bfp8(a, n);
            }
            #[cfg(not(target_arch = "riscv32"))]
            for y in a.iter_mut() {
                let m = (*y & 127) as u32;
                let q = (m + ((1 << (n - 1)) - 1) + ((m >> n) & 1)) >> n;
                *y = if q == 0 { 0 } else { (*y & 128) | q as u8 };
            }
        }
        a[row % 16] = quant(x, e);
    }
    for (d, x) in v.as_chunks::<16>().0.iter().enumerate() {
        let i = row / 16 * 64 + d % 4 * 16 + row % 16;
        let a = &mut dst[8704 + d / 4 * 4352..];
        #[cfg(target_arch = "riscv32")]
        unsafe {
            face(
                x.as_ptr(),
                4,
                a.as_mut_ptr().add(i),
                a.as_mut_ptr().add(256 + i * 16),
            )
        }
        #[cfg(not(target_arch = "riscv32"))]
        {
            let e = x.iter().map(|f| (f.to_bits() >> 23) & 255).max().unwrap();
            a[i] = e as u8;
            for (j, &f) in x.iter().enumerate() {
                a[256 + i * 16 + j] = quant(f, e)
            }
        }
    }
}

#[test]
fn native_bfp8_rounding() {
    let x = [0., -0., -1., 0.390625, 0.0078125, 1.5, 1.9921875];
    assert_eq!(x.map(|v| quant(v, 127)), [0, 0, 192, 25, 0, 96, 127]);
    assert_eq!(quant(0., 0), 0);
}

#[test]
fn bfp8_panel_layout() {
    let mut dst = vec![0; super::schedule::BLOCK as usize];
    let mut k = [0.; 128];
    let mut v = [0.; 128];
    let mut saved = Vec::new();
    for row in 0..64 {
        for d in 0..128 {
            k[d] = ((row + 3 * d) % 31) as f32 - 15.;
            v[d] = ((row * 5 + d) % 31) as f32 - 15.;
        }
        saved.push((k, v));
        append8(&mut dst, row, &k, &v);
    }
    let read = |offset: usize, depth: u32, index: usize| {
        let e = dst[offset + index / 16];
        let m = dst[offset + Format::Bfp8.header_bytes(depth) as usize + index];
        if m == 0 {
            0.
        } else {
            f32::from(m & 127)
                * f32::from_bits((u32::from(e) - 6) << 23)
                * if m & 128 == 0 { 1. } else { -1. }
        }
    };
    for (row, (k, v)) in saved.iter().enumerate() {
        for d in 0..128 {
            assert_eq!(
                read(0, 128, product(KV, 0).right_index(d as u32, row as u32)),
                k[d]
            );
            assert_eq!(
                read(
                    8704 + d / 64 * 4352,
                    64,
                    product(KV, 1).right_index(row as u32, d as u32 % 64)
                ),
                v[d]
            );
        }
    }
}

#[test]
fn bfp8_append_rebases_only_one_token_face() {
    let mut dst = vec![0; 17408];
    for (r, v) in [(0, -1.), (16, 1.), (1, 4.)] {
        append8(&mut dst, r, &[v; 128], &[0.; 128]);
    }
    assert_eq!([dst[0], dst[16]], [129, 127]);
    assert_eq!([dst[512], dst[513], dst[768]], [144, 64, 64]);
    assert!(dst[8704..].iter().all(|&x| x == 0));
}

#[cfg(test)]
mod prefill_edges {
    use super::*;

    #[test]
    fn causal_and_window_boundaries() {
        for end in [63, 64, 65, 2047, 2048, 2049, 2112, 4096, 16384] {
            for layer in [2, 3] {
                let j = Job {
                    layer,
                    start: (end - 1) / 64 * 64,
                    tokens: 64,
                    first: 0,
                    blocks: 0,
                    bank: 0,
                    address: 0,
                    leader: 0,
                    rows: 8,
                    cols: 6,
                    partial: 0,
                    shards: 1,
                };
                let r = (end - 1 - j.start) as usize;
                let mut visible = Vec::new();
                for base in (0..j.start + 128).step_by(64) {
                    if !j.overlaps(base) {
                        assert!(j.visible(r, base).is_empty());
                        continue;
                    }
                    let mask = j.prefill_mask(base);
                    for c in 0..64usize {
                        let (lo, hi) =
                            crate::hw_nvfp4::masked_face(r as u32, c as u32 / 16, mask == 32);
                        let keep = mask == 0 || !(lo..hi).contains(&(c as u32 % 16));
                        assert_eq!(keep, j.visible(r, base).contains(&c));
                        if keep {
                            visible.push(base + c as u32)
                        }
                    }
                }
                let lo = if layer == 3 {
                    0
                } else {
                    end.saturating_sub(2048)
                };
                assert_eq!(visible, (lo..end).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn oldest_all_masked_row_preserves_empty_state() {
        let j = Job {
            layer: 2,
            start: 2048,
            tokens: 64,
            first: 0,
            blocks: 33,
            bank: 0,
            address: 0,
            leader: 0,
            rows: 8,
            cols: 6,
            partial: 0,
            shards: 1,
        };
        let mut states = [Row::EMPTY; 64];
        let mut p = [0xffff; 4096];
        let mut scores = [1e10; 4096];
        for c in 0..64 {
            scores[Tile::output_index(63, c)] = f32::NAN;
        }
        softmax::<false>(j, 0, &scores, &mut states, &mut p, &mut [0.; 64]);
        assert_eq!(states[0].sum, 63.);
        assert_eq!(states[62].sum, 1.);
        assert_eq!(
            (states[63].max, states[63].sum, states[63].alpha),
            (f32::NEG_INFINITY, 0., 1.)
        );
        assert!((0..64).all(|c| p[product(KV, 1).left_index(63, c)] == 0));
        scores.fill(-1e10);
        softmax::<false>(j, 64, &scores, &mut states, &mut p, &mut [0.; 64]);
        assert_eq!(states[63].sum, 64.);
        assert!(
            states
                .iter()
                .all(|s| s.sum.is_finite() && s.max.is_finite())
        );
    }
}
