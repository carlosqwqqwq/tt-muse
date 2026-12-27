//! Five vertically adjacent tiles form one team. Each bank gets three teams.
//! Full rounds interleave the three stripes, so every twelfth panel stays
//! with the same four producers. A short final round borrows idle producers.
use super::schedule::*;

pub const DEPTH: u32 = 8;
pub const PANEL: u32 = 34816;
pub const RAW: u32 = 0xd4000;
pub const READY: u32 = 0x10000;
pub const CREDIT: u32 = 0x10200;
pub const OUT: u32 = 0x42000;
pub const ROWS: u32 = 0x46000;
pub const STAGE: u32 = 0xb4000;

// The bank columns are at x=0 and x=9. Split the twelve worker
// columns six/six so five of the six right-side teams are east of x=9.
// Swapping the row and bank-column bits is its own inverse.
fn bank_position(i: u32) -> u32 {
    (i & 1) | ((i & 2) << 1) | ((i & 4) >> 1)
}

pub fn tile(bank: u32, rank: u32, role: u32) -> u32 {
    let team = bank_position(bank) * 3 + rank;
    team % 12 + (team / 12 * 5 + role) * 12
}
pub fn ring(seq: u32) -> u32 {
    let i = seq % DEPTH;
    (if i < 4 { 0x20000 } else { 0x91000 }) + i % 4 * PANEL
}
pub fn raw(seq: u32) -> u32 {
    RAW + seq % 26 * 20480
}

#[derive(Clone, Copy)]
pub struct Plan {
    pub bank: u32,
    pub p: u32,
    pub layer: u32,
    pub groups: u32,
    pub k: u32,
}
impl Plan {
    #[inline(never)]
    pub fn new(bank: u32, step: u32) -> Self {
        let p = if step == 208 { 4 } else { step % 4 };
        let (rows, k) = shape(p << 26);
        Self {
            bank,
            p,
            layer: step / 4,
            groups: (rows / 64 + 7 - bank) / 8,
            k: k / 512,
        }
    }
    pub fn count(self, lane: u32) -> u32 {
        (self.groups * self.k + 11 - lane) / 12
    }
    // Return the owning team and its monotonically increasing ring sequence.
    pub fn route(self, i: u32) -> (u32, u32) {
        let round = i / (3 * self.k);
        let active = (self.groups - round * 3).min(3);
        let j = i % (3 * self.k);
        (j % active, round * self.k + j / active)
    }
    pub fn index(self, r: u32, n: u32) -> u32 {
        let base = n / self.k * 3;
        base * self.k + n % self.k * (self.groups - base).min(3) + r
    }
    pub fn address(self, i: u32) -> u32 {
        let (r, n) = self.route(i);
        weights(self.layer, self.p) + ((n / self.k * 3 + r) * self.k + n % self.k) * 18432
    }
}
pub fn producer(bank: u32, lane: u32) -> u32 {
    let slot = lane / 3;
    tile(bank, lane % 3, slot + u32::from(slot >= 2))
}
// Keep compact X in two unused consumer regions. The long B=32 down
// projection streams its remaining faces through one temporary slot.
pub fn cache(k: u32, bytes: u32) -> (u32, bool) {
    let off = k * bytes;
    if off < 0x40000 {
        (0x50000 + off, true)
    } else if off - 0x40000 + bytes <= 0x84000 {
        (RAW + off - 0x40000, true)
    } else {
        (0x48000, false)
    }
}

// Transform two IEEE-754 lanes to unsigned sort keys in parallel, retaining
// all mantissa bits. An equal key chooses the larger vocabulary index.
pub fn pair_best(best: (u32, u32), bits: u64, id: u32) -> (u32, u32) {
    let signs = 0x8000000080000000;
    let negative = (bits & signs) >> 31;
    let keys = bits ^ (signs | negative.wrapping_mul(0x7fffffff));
    best.max((keys as u32, id))
        .max(((keys >> 32) as u32, id + 1))
}

#[cfg(target_arch = "riscv32")]
pub use device::run;
#[cfg(target_arch = "riscv32")]
mod device {
    use super::super::{engine::device::*, hw_nvfp4, ondevice_ops::Norm, tt};
    use super::*;
    use tt::Noc::{One, Zero};

    fn signal(t: u32, dst: u32, a: u32, n: u32) {
        unsafe { (0x11000 as *mut u32).write_volatile(n) }
        send(t, 0x11000, dst, a, 64)
    }
    fn credit(rank: u32, n: u32) -> u32 {
        CREDIT + (rank * DEPTH + n % DEPTH) * 64
    }
    fn ready(n: u32) -> u32 {
        READY + n % DEPTH * 64
    }

    // Share scheduling code but preserve the const hart parameter of
    // existing instruction sequences. The ISA auditor follows every call
    // reachable from each hart, so IO and vector entry points stay distinct.
    macro_rules! dispatch {
        ($h:expr, $f:ident, $($g:expr),+; $($arg:expr),*) => {
            match $h {
                0 => $f::<0, $($g),+>($($arg),*),
                1 => $f::<1, $($g),+>($($arg),*),
                2 => $f::<2, $($g),+>($($arg),*),
                3 => $f::<3, $($g),+>($($arg),*),
                _ => $f::<4, $($g),+>($($arg),*),
            }
        }
    }
    use hw_nvfp4::{expand, matrix_run};
    // BRISC may be 26 panels ahead of TRISC0. Only the compressed
    // queue survives attention and norm. The expanded queue drains at
    // each projection boundary before its credit epochs are reset.
    struct Cursor {
        step: u32,
        j: u32,
        issued: u32,
        retired: u32,
    }
    impl Cursor {
        fn fill(&mut self, t: u32, bank: u32, lane: u32) {
            let plan = Plan::new(bank, self.step);
            let dst = raw(self.issued);
            stream_io(
                t,
                bank,
                plan.address(self.j * 12 + lane),
                dst + 2048,
                18432,
                false,
            );
            self.issued += 1;
            counter(0x11100).swap(self.issued);
            self.j += 1;
            if self.j == plan.count(lane) {
                self.j = 0;
                self.step += 1;
            }
        }
    }
    #[inline(never)]
    fn produce<const IO: bool>(hart: u32, t: u32, lane: u32, plan: Plan, c: &mut Cursor, end: u32) {
        let h = if IO { hart & 1 } else { hart.max(2) };
        let workers = tt::Barrier::new(counter(0x1d080), counter(0x1d0c0), 4).unwrap();
        let count = plan.count(lane);
        if h == 0 {
            let target = c.retired + count + 25;
            while c.issued < target && c.step < end {
                if c.issued >= 26 {
                    counter(0x11140).wait(c.issued - 25)
                }
                c.fill(t, plan.bank, lane);
            }
        } else {
            for j in 0..count {
                let n = c.retired + j;
                if h == 2 {
                    counter(0x11100).wait(n + 1)
                }
                if h == 1 {
                    workers.wait();
                    workers.wait();
                } else {
                    dispatch!(h, expand, true, 24; workers, raw(n), false, true, true, j == 0);
                }
                if h == 2 {
                    counter(0x11140).swap(n + 1);
                }
                if h == 1 {
                    let (r, s) = plan.route(j * 12 + lane);
                    let dest = tile(plan.bank, r, 2);
                    if s >= DEPTH {
                        counter(credit(r, s)).wait(s + 1)
                    }
                    send(t, 0x40000, dest, ring(s), PANEL);
                    signal(t, dest, ready(s), s + 1);
                }
            }
        }
        c.retired += count;
    }

    #[inline(never)]
    fn output<const HEAD: bool>(t: u32, b: u32, p: u32, g: u32, dump: bool) {
        let base = if HEAD || p == 0 {
            0
        } else {
            b * (g / pc_chunk(b))
        };
        for c in 0..b {
            let src = ROWS + c * 256;
            if HEAD {
                unsafe {
                    let ptr = (0x90000 + c * 8) as *mut u32;
                    let mut best = (ptr.read(), ptr.add(1).read());
                    for i in 0..32 {
                        let bits = ((src + i * 8) as *const u64).read();
                        best = pair_best(best, bits, g * 64 + i * 2);
                    }
                    ptr.write(best.0);
                    ptr.add(1).write(best.1);
                }
                if dump {
                    io(t, src, LOGITS + c * 808192 + g * 256, 256, true)
                }
            } else {
                let dest = base + c;
                send(t, src, dest, Y + g * 256, 256)
            }
        }
    }

    #[inline(never)]
    fn consume<const HEAD: bool, const IO: bool, const VECTOR: bool>(
        hart: u32,
        t: u32,
        rank: u32,
        plan: Plan,
        b: u32,
        a: u32,
    ) {
        let h = if IO { hart & 1 } else { hart.max(2) };
        let len = (plan.groups + 2 - rank) / 3 * plan.k;
        let bytes = b.max(16) * 1024;
        let phases = if HEAD {
            3
        } else {
            3 - (plan.p >= 2) as u32 - (a >> 28 & 1)
        };
        // Gather compact panels on both NoCs. Rotate the first owner
        // across the 24 consumers so they do not all read tile zero first.
        let cached = plan.k.min(if b == 32 { 24 } else { 39 });
        if IO {
            for i in (h..cached).step_by(2) {
                let k = (i + t % 12 + t / 60 * 12) % cached;
                transfer(
                    t,
                    cache(k, bytes).0,
                    k,
                    STAGE,
                    bytes,
                    false,
                    if h == 0 { Zero } else { One },
                )
            }
        }
        for n in 0..len {
            let k = n % plan.k;
            let (x, resident) = cache(k, bytes);
            if h == 0 && !resident {
                transfer(t, x, k, STAGE, bytes, false, Zero)
            }
            if h == 1 {
                counter(ready(n)).wait(n + 1)
            }
            rendezvous();
            // Pass the compact face height in the upper format bits.
            for half in 0..b.div_ceil(16) {
                if h < 2 {
                    rendezvous();
                    rendezvous();
                } else {
                    dispatch!(h, matrix_run, true, true; gate(), x + half * 512,
                        OUT + half * 4096, phases, k != 0, 1, true, ring(n), 32,
                        n == 0 && half == 0, 6 | (b.max(16) << 8));
                }
            }
            // Send the released slot to its next writer. The writer can
            // change at a short final round, even within a single stripe.
            if h == 1 && n + DEPTH < len {
                let next = n + DEPTH;
                signal(
                    t,
                    producer(plan.bank, plan.index(rank, next) % 12),
                    credit(rank, next),
                    next + 1,
                )
            }
            if k + 1 == plan.k {
                let g = (n / plan.k * 3 + rank) * 8 + plan.bank;
                if !HEAD && plan.p == 2 {
                    rendezvous();
                    if h == 0 {
                        send(t, OUT, g % 104, Y + g / 104 * 8192, b.max(8) * 256)
                    }
                    rendezvous();
                    continue;
                }
                if VECTOR {
                    // Four 16-float faces per token, 8 rows per face.
                    for c in 0..b {
                        unsafe {
                            crate::user::ondevice_ops::rvv::gather_faces(
                                OUT + c / 8 * 2048 + c % 8 * 64,
                                ROWS + c * 256,
                            );
                        }
                    }
                }
                rendezvous();
                if h == 0 {
                    output::<HEAD>(t, b, plan.p, g, b <= 16 && a >> 27 & 1 != 0)
                }
                rendezvous();
            }
        }
    }

    // Gate and up land in native 8x16 face order on the same worker.
    // SFPU rounds once to BF16, then each strip contributes four adjacent
    // faces to the down-projection X owner.
    #[inline(never)]
    fn glu<const IO: bool, const VECTOR: bool>(t: u32, hart: u32, b: u32) {
        let h = if IO { hart & 1 } else { hart.max(2) };
        let size = b.max(16) * 32;
        for pair in 0..3 {
            let a = Y + pair * 8192;
            if h == 2 {
                hw_nvfp4::load_pair(a, a + 3 * 8192)
            }
            rendezvous();
            if VECTOR {
                // Restore FP32 Dst pack geometry after the BFP8 producer.
                for (i, v) in [
                    (12, 64 << 16),
                    (18, 1),
                    (68, 0),
                    (40, 0),
                    (13, 16384),
                    (71, 0),
                ] {
                    unsafe { ((0xffef0000u32 + 4 * i) as *mut u32).write_volatile(v) }
                }
                let s = data(S, 8);
                hw_nvfp4::silu_rows(0x50000, s[5], s[6], b.max(16));
                for f in 0..4 {
                    unsafe {
                        crate::tt_bare::trisc2::rvv::copy_words(
                            0x50000 + f * 2048,
                            0x52000 + f * size,
                            size / 4,
                        );
                    }
                }
            }
            rendezvous();
            if h == 0 {
                send(
                    t,
                    0x52000,
                    pair * 13 + t / 8,
                    STAGE + t % 8 * 4 * size,
                    4 * size,
                )
            }
        }
    }
    pub fn run<const H: u32, const HEAD: bool>(t: u32, a: u32) -> u32 {
        if H == 4 {
            shared::<HEAD, 4>(t, a, H)
        } else if H < 2 {
            shared::<HEAD, 0>(t, a, H)
        } else {
            shared::<HEAD, 2>(t, a, H)
        }
    }
    #[inline(never)]
    fn shared<const HEAD: bool, const GROUP: u32>(t: u32, a: u32, hart: u32) -> u32 {
        let h = if GROUP == 4 { 4 } else { GROUP + (hart & 1) };
        let b = a >> 18 & 63;
        let mut team = Team::<24> { t, h, epoch: 0 };
        let id = t / 60 * 12 + t % 12;
        let bank = bank_position(id / 3);
        let r = id % 3;
        let role = t / 12 % 5;
        let lane = r + 3 * (role - u32::from(role > 2));
        let start = if HEAD { 208 } else { 0 };
        let end = if HEAD { 209 } else { 208 };
        let mut c = Cursor {
            step: start,
            j: 0,
            issued: 0,
            retired: 0,
        };
        if h == 0 {
            if role != 2 {
                for n in 0..26 {
                    for i in 0..512 {
                        unsafe { ((raw(n) + 4 * i) as *mut u32).write_volatile(0x80808080) }
                    }
                }
                counter(0x11100).swap(0);
                counter(0x11140).swap(0);
            }
            if !HEAD && t < b {
                io(t, R, INPUT + t * HIDDEN, HIDDEN, false);
                io(t, 0x1c800, INPUT + b * HIDDEN + t * 512, 512, false)
            }
            if HEAD {
                data(0x90000, b * 2).fill(0.)
            }
        }
        rendezvous();
        if !HEAD && h == 4 && t < b {
            small_norm(R, 6656)
        }
        team.sync();
        let begin = clock();
        let mut cycles = 0u32;
        for step in start..end {
            let norm_start = clock();
            let plan = Plan::new(bank, step);
            let p = plan.p;
            if h == 0 {
                for j in 0..(CREDIT - READY) / 64 + 3 * DEPTH {
                    counter(READY + j * 64).swap(0);
                }
                if p == 0 {
                    io(t, S, META + 512 + plan.layer * 64, 64, false)
                }
            }
            if HEAD {
                if t < b {
                    dispatch!(h, norm, 24; t, 208, Norm::Direct, Y, R)
                }
            } else if p % 2 == 0 {
                dispatch!(h, batch_element, 24, false; &mut team, b, step, false)
            }
            team.sync();
            let x_start = clock();
            if h == 2 {
                cycles += x_start.wrapping_sub(norm_start);
            }
            if p != 3 {
                dispatch!(h, stage_x, false, 24; &mut team, b, plan.k);
            }
            let proj_start = clock();
            if h == 3 {
                cycles += proj_start.wrapping_sub(x_start);
            }
            if role == 2 {
                if GROUP == 2 {
                    consume::<HEAD, false, false>(h, t, r, plan, b, a)
                } else if GROUP == 0 {
                    consume::<HEAD, true, false>(h, t, r, plan, b, a)
                } else {
                    consume::<HEAD, false, true>(h, t, r, plan, b, a)
                }
            } else {
                if GROUP == 0 {
                    produce::<true>(h, t, lane, plan, &mut c, end)
                } else {
                    produce::<false>(h, t, lane, plan, &mut c, end)
                }
            }
            team.sync();
            let post = clock();
            if h == 0 {
                cycles += post.wrapping_sub(proj_start);
            }
            if !HEAD {
                if p == 0 {
                    if h == 4 && t < b {
                        let s = data(S, 8);
                        scale(Y, 4096, s[0]);
                        scale(Y + 16384, 256, s[1]);
                        scale(Y + 17408, 256, s[2]);
                        scale(Y + 18432, 4096, s[3]);
                    }
                    team.sync();
                    dispatch!(h, independent, 24; &mut team, b, plan.layer, a & 0x3ffff)
                } else {
                    if p == 2 {
                        if t < 104 {
                            if GROUP == 2 {
                                glu::<false, false>(t, h, b)
                            } else if GROUP == 0 {
                                glu::<true, false>(t, h, b)
                            } else {
                                glu::<false, true>(t, h, b)
                            }
                        }
                    } else {
                        dispatch!(h, batch_element, 24, false; &mut team, b, step, false);
                    }
                    team.sync();
                }
            }
            if h == (if p == 0 { 1 } else { 2 }) {
                cycles += clock().wrapping_sub(post);
            }
        }
        if HEAD && h == 0 && role == 2 {
            for s in 0..b {
                let dst = 0x20000 + id * 64;
                data(0x11000, 2).copy_from_slice(data(0x90000 + s * 8, 2));
                send(t, 0x11000, s + 1, dst, 64)
            }
        }
        team.sync();
        if h == 0 {
            for i in 0..9 {
                counter(0x1c000 + i * 64).swap(0);
            }
        }
        if HEAD && h == 1 && t > 0 && t <= b {
            reduce(0x20000, 24).1
        } else if !HEAD {
            cycles
        } else if h == 4 {
            clock().wrapping_sub(begin)
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_ordered_panel_streams() {
        let mut tiles = [false; 120];
        let mut total = 0;
        for bank in 0..8 {
            for rank in 0..3 {
                let owner = tile(bank, rank, 2);
                assert_eq!(owner % 12 >= 6, bank >= 4);
                assert_eq!(bank_position((owner / 60 * 12 + owner % 12) / 3), bank);
                for role in 0..5 {
                    let t = tile(bank, rank, role);
                    assert!(!core::mem::replace(&mut tiles[t as usize], true));
                    assert_eq!(t % 12, owner % 12);
                    assert!(t.abs_diff(owner) <= 24);
                    if role != 2 {
                        assert_eq!(producer(bank, rank + 3 * (role - u32::from(role > 2))), t);
                    }
                }
            }
            let mut addr = BASE;
            for step in 0..=208 {
                let p = Plan::new(bank, step);
                let mut seen = vec![None; (p.k * p.groups) as usize];
                assert_eq!(weights(p.layer, p.p), addr);
                for lane in 0..12 {
                    assert!(p.count(0) - p.count(lane) <= 1);
                    let mut prev = None;
                    for j in 0..p.count(lane) {
                        let i = lane + 12 * j;
                        let (r, n) = p.route(i);
                        assert!(prev.is_none_or(|last| last < n));
                        prev = Some(n);
                        assert_eq!(p.index(r, n), i);
                        let offset = (p.address(i) - addr) / 18432;
                        assert!(seen[offset as usize].replace((r, n, lane)).is_none());
                    }
                }
                for rank in 0..3 {
                    let mut n = 0;
                    let mut slots = [None; DEPTH as usize];
                    for g in (rank..p.groups).step_by(3) {
                        assert!(g * 8 + bank < shape(p.p << 26).0 / 64);
                        for k in 0..p.k {
                            let lane = p.index(rank, n) % 12;
                            assert_eq!(seen[(g * p.k + k) as usize].take(), Some((rank, n, lane)));
                            let old = slots[(n % DEPTH) as usize].replace(n);
                            assert_eq!(old, n.checked_sub(DEPTH));
                            assert_eq!(ring(n), ring(n + DEPTH));
                            n += 1;
                        }
                    }
                }
                assert!(seen.iter().all(Option::is_none));
                let bytes = p.groups * p.k * 18432;
                addr += bytes;
                total += u64::from(bytes);
            }
            assert!(addr <= 0x80000000);
        }
        assert!(tiles.into_iter().all(|v| v));
        assert_eq!(total, 14_911_064_064);
    }

    #[test]
    fn compact_gather_and_glu() {
        for b in [4u32, 8, 16, 32] {
            let size = b.max(16) * 1024;
            for count in [8, 13, 39] {
                let cached = count.min(if b == 32 { 24 } else { 39 });
                for id in 0..24 {
                    let mut seen = [false; 39];
                    for hart in 0..2 {
                        for i in (hart..cached).step_by(2) {
                            let k = (i + id) % cached;
                            assert!(!core::mem::replace(&mut seen[k as usize], true));
                        }
                    }
                    for k in 0..count {
                        assert_eq!(seen[k as usize], cache(k, size).1);
                    }
                }
            }
            for g in 0..312 {
                let t = g % 104;
                assert_eq!((g + 312) % 104, t);
                assert_eq!((g + 312) / 104, g / 104 + 3);
                assert_eq!((g / 104 * 13 + t / 8, t % 8), (g / 8, g % 8));
            }
        }
    }

    #[test]
    fn role_local_l1() {
        for b in [4, 8, 16, 32] {
            for consumer in [true, false] {
                // All five private stacks are in local data RAM. The first
                // 64 KiB of shared L1 includes text, mailbox and reserved space.
                let mut ranges = vec![
                    (0, 65536),
                    (READY, DEPTH * 64),
                    (CREDIT, 3 * DEPTH * 64),
                    (0x11000, 0x200),
                    (0x1b000, 0x3000),
                    (STAGE, b.max(16) * 1024),
                    (0xc0000, 6 * 8192 + 8192),
                    (0x158000, HIDDEN),
                ];
                if consumer {
                    ranges.extend([(OUT, 16384), (ROWS, b * 256), (0x90000, b * 8)]);
                    for i in 0..DEPTH {
                        ranges.push((ring(i), PANEL));
                    }
                    let size = b.max(16) * 1024;
                    let mut spill = false;
                    for k in 0..39 {
                        let (x, keep) = cache(k, size);
                        if keep || !spill {
                            ranges.push((x, size));
                        }
                        spill |= !keep;
                    }
                } else {
                    ranges.push((0x40000, PANEL));
                    for i in 0..26 {
                        assert_eq!(raw(i), raw(i + 26));
                        ranges.push((raw(i), 20480));
                    }
                }
                ranges.sort_unstable();
                let mut end = 0;
                for (a, n) in ranges {
                    assert!(end <= a && a % 64 == 0);
                    end = a + n;
                }
                assert!(end <= 0x180000);
            }
        }
    }

    #[test]
    fn numerical_projection_glu_and_greedy() {
        use crate::{
            cpu_ref::{Backend, Cpu},
            hw_nvfp4::{pack_hw_nvfp4, transpose_decode},
            nvfp4::{Matrix, fp4, fp8},
        };
        // Four K panels per consumer exercise all 96 producers. Power-of-two scales keep all
        // expanded weights exactly representable in BFP8.
        let bytes: Vec<_> = (0..1536 * 1024u32)
            .map(|i| i.wrapping_mul(2654435761).rotate_left(9) as u8)
            .collect();
        let scales: Vec<_> = (0..1536 * 128)
            .map(|i| if i % 3 == 0 { 184 } else { 48 })
            .collect();
        let m = Matrix {
            cols: 2048,
            data: &bytes,
            scales: &scales,
            global: 1. / 256.,
        };
        let inputs: Vec<Vec<_>> = (0..32)
            .map(|s| {
                (0..2048)
                    .map(|k| ((k * 13 + s * 7) % 37) as f32 / 16. - 1.)
                    .collect()
            })
            .collect();
        let reference = Cpu::new(true).project(2, &[m], &inputs);
        let mut y = vec![vec![0f32; 1536]; 32];
        for bank in 0..8 {
            let plan = Plan {
                p: 2,
                bank,
                layer: 0,
                k: 4,
                groups: 3,
            };
            let mut ring = vec![vec![vec![0u8; 18432]; 4]; 3];
            for lane in 0..12 {
                for i in 0..plan.count(lane) {
                    let j = i * 12 + lane;
                    let (rank, n) = plan.route(j);
                    let k = (plan.address(j) - weights(0, 2)) / 18432;
                    let panel = &mut ring[rank as usize][n as usize];
                    pack_hw_nvfp4(
                        m,
                        (bank + k / 4 * 8) as usize * 64,
                        (k % 4) as usize * 512,
                        panel,
                    );
                    transpose_decode(panel);
                }
            }
            for (rank, panels) in ring.iter().enumerate() {
                for (n, panel) in panels.iter().enumerate() {
                    for row in 0..64 {
                        for j in 0..512 {
                            let v = panel[j / 16 * 512 + j % 16 / 2 * 64 + j % 2 * 32 + row / 2];
                            let w = fp4(v >> (row % 2 * 4) & 15)
                                * fp8(panel[16384 + j / 16 * 64 + row]);
                            for (out, x) in y.iter_mut().zip(&inputs) {
                                out[rank * 512 + bank as usize * 64 + row] +=
                                    w * x[n * 512 + j] * m.global;
                            }
                        }
                    }
                }
            }
        }
        for (out, r) in y.iter_mut().zip(reference) {
            assert_eq!(*out, r[0]);
            let (g, u) = out.split_at_mut(768);
            crate::ondevice_ops::swiglu(g, u);
            let expected: Vec<_> = r[0][..768]
                .iter()
                .zip(&r[0][768..])
                .map(|(&x, &v)| x * (1. / (1. + (-x).exp())) * v)
                .collect();
            assert!(
                expected
                    .iter()
                    .zip(g.iter())
                    .all(|(x, y)| (x - y).abs() < 1e-5)
            );
            let mut best = (0, 0);
            for (i, pair) in g.as_chunks::<2>().0.iter().enumerate() {
                best = pair_best(
                    best,
                    u64::from(pair[0].to_bits()) | u64::from(pair[1].to_bits()) << 32,
                    i as u32 * 2,
                );
            }
            assert_eq!(
                best.1 as usize,
                expected
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            );
        }
    }
}

#[test]
fn packed_keys_preserve_sign_and_ties() {
    for a in [-9f32, -0., 0., 7., 1e10] {
        for b in [-9f32, -0., 0., 7., 1e10] {
            let bits = u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32;
            assert_eq!(
                pair_best((0, 0), bits, 202046),
                batch_best(a.to_bits(), 202046).max(batch_best(b.to_bits(), 202047))
            );
        }
    }
}
