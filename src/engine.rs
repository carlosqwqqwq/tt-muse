#[cfg(target_arch = "riscv32")]
use super::{hw_nvfp4, ondevice_attn as att, ondevice_ops as ops, schedule::*, tt};
#[cfg(target_arch = "riscv32")]
pub use device::{Cache, compact, run, seed, specialize, stream_io};
#[cfg(target_arch = "riscv32")]
pub(crate) mod device {
    use super::super::prefill_v2 as v2;
    use super::*;
    use ops::Norm;
    use tt::{
        Dram, Local, Mesh,
        Noc::{One, Zero},
        Peer,
    };
    // Eight slices use five token slots from 0x90000 to R. Narrower
    // products keep Y at 0xc0000. W reuses released accumulator space.
    // Local lists use sortable FP32 keys, preferring the smaller ID on ties.
    #[cfg(target_arch = "riscv32")]
    #[inline(never)]
    pub(crate) fn top_candidate(dst: u32, key: u32, id: u32) {
        let list = unsafe { core::slice::from_raw_parts_mut(dst as *mut u32, 32) };
        if key < list[30] || (key == list[30] && id >= list[31]) {
            return;
        }
        let mut i = 30;
        while i > 0 && (key > list[i - 2] || key == list[i - 2] && id < list[i - 1]) {
            list[i] = list[i - 2];
            list[i + 1] = list[i - 1];
            i -= 2;
        }
        list[i] = key;
        list[i + 1] = id;
    }
    pub(crate) const Y: u32 = 0xc0000;
    pub(crate) const R: u32 = 0x158000;
    const W: u32 = 0x80000;
    pub(crate) const S: u32 = 0x1c400;
    pub fn loc(a: u32, n: u32) -> Local {
        Local::new(a, n).ok().unwrap()
    }
    pub fn data(a: u32, n: u32) -> &'static mut [f32] {
        unsafe { ops::buf(a as usize, n as usize) }
    }
    pub(crate) fn clock() -> u32 {
        crate::tt_bare::rdcycle()
    }
    pub(crate) fn io(t: u32, a: u32, d: u32, n: u32, write: bool) {
        transfer(t, a, 120, d, n, write, if write { One } else { Zero })
    }
    fn access<const WIDTH: u32>(t: u32, a: u32, d: u32, n: u32, write: bool) {
        if WIDTH == 1 {
            transfer(t, a, 120, d, n, write, One)
        } else {
            io(t, a, d, n, write)
        }
    }
    pub fn send(t: u32, a: u32, p: u32, d: u32, n: u32) {
        transfer(t, a, p, d, n, true, One)
    }
    // 0..119 select peers, 120 uses the normal tensor bank mapping,
    // and 121..128 name an explicit KV bank. Share one transfer routine.
    pub fn stream_io(t: u32, bank: u32, d: u32, a: u32, n: u32, write: bool) {
        transfer(
            t,
            a,
            121 + bank,
            d,
            n,
            write,
            if write { One } else { Zero },
        )
    }
    #[inline(never)]
    pub(crate) fn transfer(t: u32, a: u32, p: u32, d: u32, n: u32, write: bool, noc: tt::Noc) {
        unsafe {
            tt::transfers_on(t, noc, |q| {
                let b = loc(a, n);
                let m: tt::Remote = if p >= 120 {
                    Dram::new(
                        if p > 120 {
                            p - 121
                        } else if (META..INPUT).contains(&d) || d >= ACTIVATIONS {
                            t % 8
                        } else {
                            0
                        },
                        d,
                        n,
                    )
                    .ok()
                    .unwrap()
                    .into()
                } else {
                    Peer::new(p, loc(d, n)).ok().unwrap().into()
                };
                let e = if write {
                    q.write(One, b, m)
                } else {
                    q.read(noc, m, b)
                }
                .ok()
                .unwrap();
                q.wait(e).ok().unwrap()
            })
        }
    }
    #[inline(never)]
    pub(crate) fn broadcast(a: u32, n: u32) {
        unsafe {
            tt::transfers_on(0, One, |q| {
                let mut i = 0;
                while i < n {
                    let b = loc(a + i, (n - i).min(131072));
                    q.multicast(One, b, Mesh::ALL, b, false, tt::Axis::X)
                        .ok()
                        .unwrap();
                    i += 131072;
                }
            })
        }
    }
    unsafe fn network<const WIDTH: u32, F: for<'a> FnOnce(&mut tt::Transfers<'a>)>(t: u32, f: F) {
        unsafe {
            if WIDTH == 1 {
                tt::transfers_on(t, One, f)
            } else {
                tt::transfers(t, f)
            }
        }
    }
    pub struct Team<const WIDTH: u32> {
        pub t: u32,
        pub h: u32,
        pub epoch: u32,
    }
    impl<const WIDTH: u32> Team<WIDTH> {
        #[inline(never)]
        pub fn sync(&mut self) {
            self.publish(0, 0)
        }
        #[inline(never)]
        fn publish(&mut self, a: u32, n: u32) {
            local_gate::<WIDTH>().wait();
            if self.h == 0 {
                // Decode keeps both activation and release multicasts on NoC 1.
                self.epoch += 1;
                let t = self.t;
                unsafe {
                    network::<WIDTH, _>(t, |q| {
                        let slot = |i: u32| loc(0x1c000 + i * 64, 64);
                        let wait = |i, n| tt::Semaphore::new(slot(i)).ok().unwrap().wait(n);
                        q.notify(One, Peer::new(t / 12 * 12, slot(0)).ok().unwrap(), slot(3))
                            .ok()
                            .unwrap();
                        if t % 12 == 0 {
                            wait(0, 12 * self.epoch);
                            q.notify(One, Peer::new(0, slot(1)).ok().unwrap(), slot(3))
                                .ok()
                                .unwrap();
                        }
                        if t == 0 {
                            wait(1, 10 * self.epoch);
                            if n != 0 {
                                let b = loc(a, n);
                                q.multicast(One, b, Mesh::ALL, b, false, tt::Axis::X)
                                    .ok()
                                    .unwrap();
                            }
                            (0x1c080 as *mut u32).write_volatile(self.epoch);
                            q.multicast(
                                if WIDTH == 1 || matches!(WIDTH, 24 | 513) {
                                    One
                                } else {
                                    Zero
                                },
                                slot(2),
                                Mesh::ALL,
                                slot(2),
                                false,
                                tt::Axis::X,
                            )
                            .ok()
                            .unwrap();
                        } else {
                            wait(2, self.epoch)
                        }
                    })
                }
            }
            local_gate::<WIDTH>().wait();
        }
    }
    #[inline(never)]
    pub(crate) fn scale(a: u32, n: u32, v: f32) {
        unsafe {
            crate::tt_bare::trisc2::rvv::scale(a, n, v);
        }
    }
    // Form BF16 SFPLOADI words once before fanout, rounding to nearest even.
    #[inline(never)]
    fn encode(a: u32, n: u32) {
        unsafe {
            crate::user::ondevice_ops::rvv::encode_sfploadi_bf16(a, n);
        }
    }
    // Share barrier code across hart specializations to fit the mailbox.
    #[inline(never)]
    pub fn rendezvous() {
        gate().wait();
    }
    pub(crate) fn gate() -> tt::Barrier {
        local_gate::<0>()
    }
    fn join() {
        unsafe {
            let sem = |a| tt::Semaphore::new(loc(a, 64)).unwrap();
            tt::Barrier::new(sem(0x1d080), sem(0x1d0c0), 5)
                .unwrap()
                .wait();
        }
    }
    fn local_gate<const WIDTH: u32>() -> tt::Barrier {
        let sem = |a| unsafe { tt::Semaphore::new(loc(a, 64)).ok().unwrap() };
        tt::Barrier::new(sem(0x1d000), sem(0x1d040), if WIDTH == 1 { 4 } else { 5 })
            .ok()
            .unwrap()
    }
    #[inline(never)]
    fn distribute_head<const H: u32, const WIDTH: u32>(team: &mut Team<WIDTH>) {
        let k = 6656;
        if team.t == 0 && H == 4 {
            encode(Y, k)
        }
        local_gate::<WIDTH>().wait();
        if team.t == 0 && H == 0 {
            send(0, Y, 0, 0x90000, k * 4);
            broadcast(0x90000, k * 4);
        }
        team.sync();
    }
    fn pack_records(src: u32, dst: u32, n: u32) {
        unsafe {
            ops::pack_bf16(
                data(src, n * 512),
                core::slice::from_raw_parts_mut(dst as *mut u16, n as usize * 512),
            );
        }
    }
    pub fn compact<const H: u32>(t: u32, pos: u32) -> u32 {
        let blocks = pos.div_ceil(32);
        for job in (t..52 * blocks).step_by(120) {
            let l = job / blocks;
            let p = job % blocks * 32;
            let n = (pos - p).min(32);
            let (bank, a) = att::address(l, p);
            if H == 0 {
                unsafe {
                    tt::transfers(t, |q| {
                        let e = q
                            .read(
                                Zero,
                                Dram::new(bank, a, n * 2048).unwrap(),
                                loc(0x40000, n * 2048),
                            )
                            .unwrap();
                        q.wait(e).unwrap();
                    })
                }
            }
            rendezvous();
            if H == 4 {
                pack_records(0x40000, 0x50000, n);
            }
            rendezvous();
            if H == 0 {
                unsafe {
                    tt::transfers(t, |q| {
                        let e = q
                            .write(
                                One,
                                loc(0x50000, n * 1024),
                                Dram::new(bank, compact_addr(l, p), n * 1024).unwrap(),
                            )
                            .unwrap();
                        q.wait(e).unwrap();
                    })
                }
            }
        }
        t
    }
    // Each 3x12 mesh owns one contiguous third of the visible history.
    // Shard zero receives the newest range, including the current KV.
    #[inline(never)]
    fn decode_attention<const H: u32, const WIDTH: u32, const LONG: bool>(
        team: &mut Team<WIDTH>,
        pos: u32,
        layer: u32,
    ) {
        let t = team.t;
        let first = if LONG || layer % 4 == 3 {
            0
        } else {
            (pos + 1).saturating_sub(2048)
        };
        let count = pos + 1 - first;
        // Avoid the merge and preserve serial reduction for short histories.
        let shards = if LONG || count > 128 { 3 } else { 1 };
        let id = t / 36;
        let active = t % 36 < 32 && id < shards;
        let rank = t % 36;
        let out = att::OUT as u32;
        let q = att::Q as u32;
        let g = att::G as u32;
        let bytes = if LONG { 1024 } else { 2048 };
        let kv = att::KV as u32;
        if H == 0 && t < 17 {
            if t == 8 {
                send(t, Y + 16384, 0, kv, 2048)
            } else {
                for j in 0..4 {
                    let head = if t < 8 { t } else { t - 9 };
                    for s in 0..if t < 8 { shards } else { 1 } {
                        send(
                            t,
                            Y + t * 2048 + j * 512,
                            head * 4 + s * 36 + j,
                            if t < 8 { q } else { g },
                            512,
                        )
                    }
                }
            }
        }
        team.sync();

        if H == 4 && active {
            if t == 0 {
                for k in [kv, kv + 512] {
                    prepare_head(k, layer % 4 != 3, false);
                }
                if LONG {
                    pack_records(kv, 0x28000, 1);
                }
            }
        }
        local_gate::<WIDTH>().wait();
        // Only the new keys must be ready before DMA. Normalize Q
        // concurrently with the KV write and prefix reads.
        if H == 4 && active {
            prepare_head(q, layer % 4 != 3, true);
        }
        let end = pos + 1 - count * id.min(shards) / shards;
        let begin = pos + 1 - count * (id + 1).min(shards) / shards;
        let mut state = (H == 4 && active).then(|| att::Online::new(data(out, 128)));
        // Keep RVV scratch below Y. BF16 needs at most 384 KiB per shard.
        for off in (0..if LONG { 1 } else { count.div_ceil(shards) }).step_by(256) {
            let base = begin + off;
            let stop = end.min(base + if LONG { 384 } else { 256 });
            if H == 0 && active && rank == 0 {
                unsafe {
                    tt::transfers_on(t, One, |channel| {
                        if t == 0 && stop == pos + 1 {
                            let (bank, a) = att::address(layer, pos);
                            let e = channel
                                .write(One, loc(kv, 2048), Dram::new(bank, a, 2048).ok().unwrap())
                                .ok()
                                .unwrap();
                            // A disjoint first read can overlap the append.
                            // Its multicast drains the queue before
                            // any later read can reach the new token.
                            if LONG || base / 32 == pos / 32 {
                                channel.wait(e).ok().unwrap();
                            }
                            if LONG {
                                let e = channel
                                    .write(
                                        One,
                                        loc(0x28000, 1024),
                                        Dram::new(bank, compact_addr(layer, pos), 1024).unwrap(),
                                    )
                                    .unwrap();
                                channel.wait(e).unwrap();
                            }
                        }
                        let mut i = base;
                        while i < stop {
                            let n = (32 - i % 32).min(stop - i);
                            let (bank, a) = att::address(layer, i);
                            let a = if LONG { compact_addr(layer, i) } else { a };
                            let dst = loc(0x40000 + (i - base) * bytes, n * bytes);
                            let e = channel
                                .read(One, Dram::new(bank, a, n * bytes).ok().unwrap(), dst)
                                .ok()
                                .unwrap();
                            channel.wait(e).ok().unwrap();
                            channel
                                .multicast(
                                    One,
                                    dst,
                                    Mesh::new(t, 3, 12).ok().unwrap(),
                                    dst,
                                    false,
                                    tt::Axis::X,
                                )
                                .ok()
                                .unwrap();
                            i += n;
                        }
                    })
                }
            }
            team.sync();
            if H == 4 && active && base < stop {
                if LONG {
                    let state = state.as_mut().unwrap();
                    for i in 0..stop - base {
                        let src = 0x40000 + i * 1024 + rank / 16 * 256;
                        unsafe {
                            crate::user::ondevice_ops::rvv::unpack_bf16_pair_to_f32(src, kv);
                        }
                        state.push(data(q, 128), data(kv, 128), data(kv + 512, 128));
                    }
                } else {
                    state.as_mut().unwrap().push_block(
                        data(q, 128),
                        layer,
                        pos,
                        rank,
                        base,
                        data(0x40000, (stop - base) * 512),
                    );
                }
            }
            if !LONG && off + 256 < count.div_ceil(shards) {
                team.sync();
            }
        }
        if shards > 1 {
            if H == 4 && active && id != 0 {
                let state = state.as_ref().unwrap();
                data(out + 512, 2).copy_from_slice(&[state.m, state.l]);
            }
            local_gate::<WIDTH>().wait();
            if H == 0 && active && id != 0 {
                send(t, out, t - id * 36, out + id * 576, 576)
            }
            team.sync();
        }
        if active && id == 0 {
            if H == 4 {
                let mut state = state.unwrap();
                for s in 1..shards {
                    let v = out + s * 576;
                    state.merge(data(v, 128), data(v + 512, 2));
                }
                state.finish(data(g, 128));
                encode(out, 128);
            }
            local_gate::<WIDTH>().wait();
            if H == 0 {
                send(t, out, 0, 0x90000 + rank * 512, 512)
            }
        }
    }
    #[inline(never)]
    fn attention<const H: u32, const WIDTH: u32>(
        team: &mut Team<WIDTH>,
        b: u32,
        arg: u32,
        ybase: u32,
    ) {
        let h = H;
        let t = team.t;

        let wide = b >= 12;
        let arg = arg | ((wide as u32) << 31);
        if wide {
            if h == 4 && t < b {
                for key in data(ybase + 4096 * 4, 256).chunks_exact_mut(128) {
                    att::head(
                        key,
                        (arg >> 18) & 63,
                        (arg & 0x3ffff) + t,
                        1.,
                        data(att::DIV as u32, 64),
                    );
                }
            }
            rendezvous();
        }
        let mesh = if wide {
            Mesh::new(0, 8, 12)
        } else {
            Mesh::new(0, 4, 8)
        }
        .ok()
        .unwrap();
        if h == 0 {
            unsafe {
                for i in 0..9 {
                    ((att::CTRL + i * 64) as *mut u32).write_volatile(0);
                }
            }
            if t < b {
                for j in 0..32 {
                    let p = mesh
                        .at(j + if wide { 32 * (t % 3) } else { 0 })
                        .ok()
                        .unwrap();
                    send(t, ybase + j * 512, p, att::PREFILL_Q as u32 + t * 512, 512);
                    send(
                        t,
                        ybase + 4608 * 4 + j * 512,
                        p,
                        att::PREFILL_G as u32 + t * 512,
                        512,
                    );
                }
                send(
                    t,
                    ybase + 4096 * 4,
                    0,
                    att::PREFILL_KV as u32 + t * 2048,
                    2048,
                );
            }
        }
        team.sync();
        unsafe {
            if h == 0 {
                att::dma(t, arg);
            }
            if h == 4 {
                att::compute(t, arg);
            }
        }
        rendezvous();
        if h == 0 {
            if let Ok(j) = mesh.rank(t) {
                for c in 0..b {
                    if !wide || c % 3 == j / 32 {
                        send(
                            t,
                            att::PREFILL_OUT as u32 + c * 512,
                            c,
                            ybase + (j % 32) * 512,
                            512,
                        );
                    }
                }
            }
        }
        team.sync();
    }
    #[inline(never)]
    pub(crate) fn norm<const H: u32, const WIDTH: u32>(
        t: u32,
        i: u32,
        kind: Norm,
        ybase: u32,
        rbase: u32,
    ) {
        let h = H;

        if h == 0 && !matches!(kind, Norm::Post) && rbase == R {
            access::<WIDTH>(t, W, META + 0x10000 + i * HIDDEN, HIDDEN, false);
        }
        local_gate::<WIDTH>().wait();
        if h == 4 {
            let y = data(ybase, 6656);
            if matches!(kind, Norm::Post) {
                let inv = ops::inverse_rms(ops::sum_sq_slice(y), 6656, kind);
                ops::apply_post_norm_residual_slice(data(rbase, 6656), y, data(W, 6656), inv);
            } else if WIDTH >= 256 {
                let r = data(rbase, 6656);
                let inv = ops::inverse_rms(ops::sum_sq_slice(r), 6656, kind);
                ops::centered_into(r, data(W, 6656), y, inv);
            } else {
                unsafe {
                    crate::tt_bare::trisc2::rvv::copy_f32(rbase, y, HIDDEN);
                }
                ops::norm(y, data(W, 6656), kind);
            }
        }
        local_gate::<WIDTH>().wait();
    }
    fn panel(i: u32) -> u32 {
        0x10000 + (i & 1) * 0x5000
    }
    fn source(t: u32, w: u32, i: u32) -> Dram {
        Dram::via(t % 8, t / 8 % 3, w + i * 18432, 18432)
            .ok()
            .unwrap()
    }
    // Ring ends below R. Each slot owns its unpack exponent prefix.
    const SLOTS: u32 = 26;
    // One outstanding read per tile saturates this mapping. Keep ticket order
    // independent of slot order for depth sweeps.

    const DEPTH: usize = 1;
    const _: () = assert!(DEPTH > 0 && DEPTH <= SLOTS as usize && 0xd1000 + SLOTS * 0x5000 <= R);
    fn ring(n: u32) -> u32 {
        0xd1000 + n % SLOTS * 0x5000
    }
    pub fn counter(a: u32) -> tt::Semaphore {
        unsafe { tt::Semaphore::new(loc(a, 64)).unwrap() }
    }
    fn stream<const MATRIX: bool>(t: u32, layers: u32, logits: bool) {
        let loaded = counter(0x1b500);
        let consumed = counter(0x1b540);
        let lane = t / 8;
        unsafe {
            tt::transfers_on(t, Zero, |q| {
                let mut pending = [const { None }; DEPTH];
                let mut n = 0u32;
                for stage in 0..layers * 4 + logits as u32 {
                    let head = stage == layers * 4;
                    let p = if head { 4 } else { stage % 4 };
                    let (rows, k) = shape(p << 26);
                    let groups = if head {
                        (3157 + 7 - t % 8) / 8
                    } else {
                        rows / 512
                    };
                    let bound = |j| boundary(j, groups, k / 512, head);
                    let w = weights(if head { 52 } else { stage / 4 }, p);
                    for i in bound(lane)..bound(lane + 1) {
                        if n >= SLOTS {
                            consumed.wait(n + 1 - SLOTS);
                        }
                        let slot = ring(n);
                        if n < SLOTS {
                            for j in 0..512 {
                                ((slot + j * 4) as *mut u32).write_volatile(0x80808080)
                            }
                        }
                        let index = n as usize % DEPTH;
                        // Rotate ports by physical mesh row and bank only for the
                        // streaming nonresident path. Packed Decode favors lane order.
                        pending[index] = Some(
                            q.read(
                                Zero,
                                if MATRIX {
                                    source(t, w, i)
                                } else {
                                    Dram::via(t % 8, (t / 12 + t % 8) % 3, w + i * 18432, 18432)
                                        .unwrap()
                                },
                                loc(slot + 2048, 18432),
                            )
                            .unwrap(),
                        );
                        n += 1;
                        if n >= DEPTH as u32 {
                            let first = n - DEPTH as u32;
                            q.wait(pending[first as usize % DEPTH].take().unwrap())
                                .unwrap();
                            loaded.swap(first + 1);
                        }
                    }
                }
                q.barrier();
                loaded.swap(n);
            })
        }
    }
    #[inline(never)]
    pub(crate) fn reduce(base: u32, n: u32) -> (u32, u32) {
        let mut best = (0, 0);
        for j in 0..n {
            unsafe {
                let a = (base + j * 64) as *const u32;
                best = best.max((a.read_volatile(), a.add(1).read_volatile()));
            }
        }
        best
    }
    fn candidate(t: u32, root: u32, index: u32, best: (u32, u32)) {
        let a = 0xd0000 + index * 64;
        unsafe {
            (a as *mut u32).write_volatile(best.0);
            ((a + 4) as *mut u32).write_volatile(best.1);
        }
        if t != root {
            send(t, a, root, a, 64)
        }
    }
    #[inline(never)]
    fn direct<const H: u32>(t: u32, arg: u32, serial: &mut u32) {
        let k = arg & 63;
        let groups = arg >> 6 & 511;
        let p = arg >> 22 & 7;
        let lane = t / 8;
        let bank = t % 8;
        let start = boundary(lane, groups, k, p == 4);
        let stop = boundary(lane + 1, groups, k, p == 4);
        let mut best = (0, 0);
        unsafe {
            for i in start..stop {
                let base = ring(*serial);
                *serial += 1;
                if H == 2 {
                    counter(0x1b500).wait(*serial)
                }
                let last = i + 1 == stop || i % k == k - 1;
                hw_nvfp4::direct_dot::<H>(
                    base,
                    0x90000 + i % k * 2048,
                    i == start,
                    i == start || i % k == 0,
                    last,
                    local_gate::<1>(),
                );
                if H == 2 {
                    counter(0x1b540).swap(*serial);
                }
                if last {
                    if H == 0 {
                        let g = i / k * 8 + bank;
                        let partial = i / k == start / k && start % k != 0;
                        let owner = if p == 0 {
                            g / 8
                        } else if p == 2 {
                            g % 104
                        } else if p == 1 || p == 3 {
                            g / 4
                        } else {
                            0
                        };
                        let addr = if partial {
                            0xb0000 + lane * 2048 + bank * 256
                        } else if p == 2 {
                            Y + g / 104 * 256
                        } else {
                            Y + g * 256
                        };
                        if p == 4 && arg >> 31 != 0 {
                            // NCRISC has no FPU. Map finite IEEE values to unsigned sort keys.
                            for j in 0..64 {
                                let bits = ((0x70000 + j * 4) as *const u32).read_volatile()
                                    ^ (arg & (1 << 30)) << 1;
                                let key = if bits >> 31 == 0 {
                                    bits ^ (1 << 31)
                                } else {
                                    !bits
                                };
                                best = best.max((key, g * 64 + j));
                            }
                        } else if p == 4 {
                            io(t, 0x70000, LOGITS + g * 256, 256, true)
                        } else {
                            send(t, 0x70000, owner, addr, 256)
                        }
                    }
                }
            }
            if H == 0 && arg >> 31 != 0 {
                candidate(t, t / 12 * 12 + 11, t % 12, best)
            }
        }
    }
    #[inline(never)]
    fn merge(t: u32, p: u32, k: u32, groups: u32) {
        for i in 1..15 {
            let panel = boundary(i, groups, k, false);
            if panel % k == 0 {
                continue;
            }
            let group = panel / k;
            let src = 0xb0000 + i * 2048;
            if p == 2 {
                if t / 8 == group % 13 {
                    ops::residual_add(data(Y + group / 13 * 256, 64), data(src + t % 8 * 256, 64))
                }
            } else if p == 1 || p == 3 {
                if t / 2 == group {
                    ops::residual_add(data(Y + t * 1024, 256), data(src + t % 2 * 1024, 256))
                }
            } else if t == group {
                ops::residual_add(data(Y + group * 2048, 512), data(src, 512))
            }
        }
    }
    // K panel i owns all its token rows. X is SrcA, hence the 16 contiguous
    // channels in each face (the token-panel helper packs the other orientation).
    #[inline(never)]
    pub(crate) fn stage_x<const H: u32, const WIDE: bool, const WIDTH: u32>(
        team: &mut Team<WIDTH>,
        b: u32,
        count: u32,
    ) {
        let t = team.t;
        let big = WIDTH >= 512;
        let width = if WIDTH == 513 {
            64
        } else if big {
            if count <= 13 { 64 } else { 256 }
        } else if WIDE && count <= 30 {
            64
        } else {
            128
        };
        let span = if WIDE {
            width.min(b)
        } else {
            b.div_ceil(64) * 64
        };
        let staging = |c: u32| {
            if WIDTH == 513 {
                0x20000 + c * 2048
            } else if !big {
                (if WIDTH == 24 { 0x50000 } else { 0x30000 }) + c * 2048
            } else if c < 224 {
                0x20000 + c * 2048
            } else {
                0x148000 + (c - 224) * 2048
            }
        };
        let part = if WIDE { t / count } else { 0 };
        let owners = if WIDE { 120 } else { 64 };
        if matches!(WIDTH, 2 | 3 | 24) {
            if H == 0 && t < b {
                for i in 0..count {
                    send(t, Y + i * 2048, i, staging(t), 2048)
                }
            }
        } else if H == 0 && t < owners {
            unsafe {
                tt::transfers_on(t, One, |q| {
                    for c in (t..b).step_by(owners as usize) {
                        for i in 0..count {
                            if i % 8 == 0 {
                                q.barrier()
                            }
                            let src = loc(
                                (if big { 0x90000 } else { Y }) + c / owners * 0x28000 + i * 2048,
                                2048,
                            );
                            let dst = Peer::new(
                                if WIDTH == 513 {
                                    v2::owner(c, i)
                                } else {
                                    i + c / span * count
                                },
                                loc(
                                    staging(if WIDTH == 513 {
                                        c % 64 + i / 12 * 64
                                    } else {
                                        c % span
                                    }),
                                    2048,
                                ),
                            )
                            .ok()
                            .unwrap();
                            let _ = q.write(One, src, dst).ok().unwrap();
                        }
                    }
                })
            }
        }
        team.sync();
        let span = if matches!(WIDTH, 2 | 3 | 24) { b } else { span };
        // Both fixed widths stage full 16-token groups. No group
        // crosses the 224-row split in the wide staging buffer.
        if WIDTH >= 256
            && (if WIDTH == 513 {
                t < 96
            } else {
                part * span < b
            })
        {
            let pages = if WIDTH == 513 {
                (count + 11 - t % 12) / 12
            } else {
                1
            };
            for page in 0..pages {
                let base = if WIDTH == 513 {
                    v2::staged(page * 12)
                } else if big {
                    0x90000
                } else {
                    0xb0000
                };
                for c in (0..span).step_by(16) {
                    let src = c + 64 * page;
                    if H == 2 {
                        hw_nvfp4::load_pair(staging(src), staging(src + 8));
                    }
                    rendezvous();
                    if H == 4 {
                        hw_nvfp4::tile_x(base + c / 64 * 65536 + c % 64 * 32);
                    }
                    rendezvous();
                }
            }
        } else if WIDTH < 256 && H == 4 && (WIDE || t < count) && part * span < b {
            for c in 0..span {
                // A token contributes one row to each of 32 faces.
                let src = staging(c);
                let dst = (if big {
                    0x90000
                } else if WIDTH == 24 {
                    0xb4000
                } else {
                    0xb0000
                }) + c / 64 * 65536
                    + c % 64 * 32;
                unsafe {
                    crate::user::ondevice_ops::rvv::pack_bf16_faces(
                        c < b,
                        src,
                        dst,
                        if WIDTH == 24 { b.max(16) * 32 } else { 2048 },
                    );
                }
            }
        }
        if WIDTH == 512 && span == 64 {
            rendezvous();
            if H == 0 && part < 8 && part % 4 != 0 {
                send(
                    t,
                    0x90000,
                    t % count + part / 4 * 4 * count,
                    0x90000 + part % 4 * 65536,
                    65536,
                )
            }
        } else if WIDE && !big {
            rendezvous();
            if H == 0 && part > 0 && part * span < b {
                send(
                    t,
                    0xb0000,
                    t % count,
                    0xb0000 + part * span * 1024,
                    span * 1024,
                )
            }
        }
        team.sync();
    }
    #[inline(never)]
    pub(crate) fn prefill<
        const H: u32,
        const FAST: bool,
        const WIDTH: u32,
        const RING_READ: bool,
    >(
        team: &mut Team<WIDTH>,
        b: u32,
        k: u32,
        groups: u32,
        w: u32,
        hi: u32,
        bfp: bool,
    ) -> u32 {
        let owners = if FAST { 120 } else { 64 };
        let mut mc = 0;
        let t = team.t;
        let big = WIDTH >= 512;
        let slices = if matches!(WIDTH, 2 | 3) {
            1
        } else {
            b.div_ceil(64)
        };
        // big has one 512 KiB receive buffer. Two owners multicast the
        // halves on opposite NoCs between K steps. For smaller products
        // NCRISC multicasts the next K panel while the other four harts
        // consume the current buffer. Odd panels straddle two free L1 ranges.
        let xbase = |i: u32| {
            if big {
                0xd0000
            } else if i % 2 == 0 {
                0xf0000
            } else if FAST {
                0x20000
            } else {
                0x130000
            }
        };
        let multicast = |i: u32| {
            let second = big && t == i + if k <= 13 { 4 * k } else { k };
            if t == i || second {
                unsafe {
                    let noc = if second { Zero } else { One };
                    tt::transfers_on(t, noc, |q| {
                        let from = if second { 4 } else { 0 };
                        for page in (from..if big { from + 4 } else { slices }).step_by(2) {
                            let len = (slices - page).min(2) * 65536;
                            let dst = if !big && i % 2 == 1 && page == 2 {
                                0x130000
                            } else {
                                xbase(i) + page * 65536
                            };
                            q.multicast(
                                noc,
                                loc(
                                    (if big { 0x90000 } else { 0xb0000 }) + (page - from) * 65536,
                                    len,
                                ),
                                Mesh::ALL,
                                loc(dst, len),
                                true,
                                tt::Axis::X,
                            )
                            .ok()
                            .unwrap();
                        }
                    })
                }
            }
        };
        // 512 tokens leave room for two 128 KiB accumulators per tile.
        // Map gate and up to the same 104 tiles. Logical groups 13 and
        // 14 stay idle so that the second accumulator starts at group 15.
        let tree_pair = WIDTH == 2 && RING_READ;
        let paired = (tree_pair || FAST && b >= 256) && groups == 78;
        let windows = if big && paired { 3 } else { 1 };
        let groups = if paired {
            if t < 104 {
                if big { 28 } else { 88 }
            } else {
                0
            }
        } else {
            groups
        };
        for window in 0..windows {
            let w = w + window * 13 * k * 18432;
            let begin = clock();
            if H == 1 {
                multicast(0)
            }
            team.sync();

            mc += clock().wrapping_sub(begin);
            let sem = |a| unsafe { tt::Semaphore::new(loc(a, 64)).ok().unwrap() };
            let workers = tt::Barrier::new(sem(0x1d080), sem(0x1d0c0), 4)
                .ok()
                .unwrap();
            for i in 0..k {
                if H == 1 {
                    if !big && i + 1 < k {
                        multicast(i + 1)
                    }
                } else {
                    let groups = if WIDTH == 3 && t % 8 >= 5 && groups == 35 {
                        34
                    } else {
                        groups
                    };
                    for j in (t / 8..groups).step_by(15) {
                        // The next compressed panel uses the idle Decode slot.
                        // BRISC overlaps its NoC 0 read with the current expansion.
                        let index = i * ((groups + 14 - t / 8) / 15) + j / 15;
                        if RING_READ && WIDTH == 512 {
                            // Both slots fit below the first accumulator. BRISC
                            // drains the lookahead before entering the next panel.
                            let slot = |n: u32| 0x30000 + (n & 1) * 65536;
                            let compute = || {
                                hw_nvfp4::matrix_run::<H, true, false>(
                                    workers,
                                    xbase(i),
                                    0x50000 + j / 15 * slices * 16384,
                                    hi,
                                    i != 0,
                                    slices,
                                    true,
                                    slot(index),
                                    32,
                                    index == 0,
                                    6,
                                )
                            };
                            if H == 0 {
                                let source8 = |g: u32, col: u32| {
                                    let group = if paired { paired_group(g) } else { g };
                                    let offset = (w - BASE) % LAYER_BYTES / 18432 + group * k + col;
                                    Dram::via(t % 8, t / 8 % 3, RING + offset * PANEL8, PANEL8)
                                        .ok()
                                        .unwrap()
                                };
                                unsafe {
                                    tt::transfers_on(t, Zero, |q| {
                                        if index == 0 {
                                            let e = q
                                                .read(Zero, source8(j, i), loc(slot(0), PANEL8))
                                                .ok()
                                                .unwrap();
                                            q.wait(e).ok().unwrap();
                                        }
                                        let (next, col) = if j + 15 < groups {
                                            (j + 15, i)
                                        } else {
                                            (t / 8, i + 1)
                                        };
                                        if col < k {
                                            let _ = q
                                                .read(
                                                    Zero,
                                                    source8(next, col),
                                                    loc(slot(index + 1), PANEL8),
                                                )
                                                .ok()
                                                .unwrap();
                                        }
                                        compute();
                                    })
                                }
                            } else {
                                compute()
                            }
                            continue;
                        }
                        let base = panel(index);
                        // Only assistant images use tags 0 (BFP4) and 4 (BFP8). Their
                        // RHS is native and can be consumed straight from DMA.
                        if (WIDTH == 0 || WIDTH == 3) && RING_READ && matches!(hi, 0 | 4) {
                            let bytes = if hi == 4 { PANEL8 } else { 18432 };
                            let slot = |i: u32| 0x30000 + (i & 1) * 0x10000;
                            let start = if WIDTH == 3 {
                                weights(52, 0)
                            } else {
                                DRAFT_BASE
                            };
                            let high_offset = (w - start) / 18432;
                            let (bank, w) = if WIDTH == 3 {
                                let (bank, base) = draft_head(t % 8);
                                (bank, base + (w - weights(52, 0)))
                            } else {
                                (t % 8, w)
                            };
                            let rhs = |panel: u32| {
                                if hi == 4 {
                                    let i = (high_offset + panel) * 8 + t % 8;
                                    Dram::via(
                                        1 + i % 7,
                                        t / 8 % 3,
                                        DRAFT_HIGH + (i / 7) * PANEL8,
                                        PANEL8,
                                    )
                                    .unwrap()
                                } else {
                                    Dram::via(bank, t / 8 % 3, w + panel * 18432, 18432).unwrap()
                                }
                            };
                            let compute = || {
                                workers.wait();
                                hw_nvfp4::matrix_panels::<H, true, false, false, true>(
                                    workers,
                                    xbase(i),
                                    0x50000 + j / 15 * 16384,
                                    1,
                                    i != 0,
                                    1,
                                    true,
                                    slot(index),
                                    32,
                                    index == 0,
                                    (if hi == 4 { 6 } else { 7 })
                                        | (if b <= 16 {
                                            2
                                        } else if b <= 32 {
                                            4
                                        } else {
                                            8
                                        }) << 16,
                                );
                            };
                            if H == 0 {
                                unsafe {
                                    tt::transfers_on(t, Zero, |q| {
                                        if index == 0 {
                                            let e = q
                                                .read(Zero, rhs(j * k), loc(slot(0), bytes))
                                                .unwrap();
                                            q.wait(e).unwrap();
                                        }
                                        let (next, col) = if j + 15 < groups {
                                            (j + 15, i)
                                        } else {
                                            (t / 8, i + 1)
                                        };
                                        if col < k {
                                            let _ = q
                                                .read(
                                                    Zero,
                                                    rhs(next * k + col),
                                                    loc(slot(index + 1), bytes),
                                                )
                                                .unwrap();
                                        }
                                        compute();
                                    })
                                }
                            } else {
                                compute()
                            }
                            continue;
                        }
                        if H == 0 {
                            unsafe {
                                tt::transfers_on(t, Zero, |q| {
                                    if index == 0 {
                                        let e = q
                                            .read(
                                                Zero,
                                                source(t, w, j * k),
                                                loc(base + 2048, 18432),
                                            )
                                            .ok()
                                            .unwrap();
                                        q.wait(e).ok().unwrap();
                                    }
                                    let (next, col) = if j + 15 < groups {
                                        (j + 15, i)
                                    } else {
                                        (t / 8, i + 1)
                                    };
                                    if col < k {
                                        let _ = q
                                            .read(
                                                Zero,
                                                source(
                                                    t,
                                                    w,
                                                    (if paired {
                                                        paired_group(next)
                                                    } else {
                                                        next
                                                    }) * k
                                                        + col,
                                                ),
                                                loc(panel(index + 1) + 2048, 18432),
                                            )
                                            .ok()
                                            .unwrap();
                                    }
                                    workers.wait();
                                    hw_nvfp4::expand::<H, FAST, WIDTH>(
                                        workers,
                                        base,
                                        true,
                                        true,
                                        bfp,
                                        index == 0,
                                    );
                                })
                            }
                        } else {
                            workers.wait();
                            hw_nvfp4::expand::<H, FAST, WIDTH>(
                                workers,
                                base,
                                !matches!(WIDTH, 2 | 3),
                                true,
                                bfp,
                                index == 0,
                            );
                        }
                        if matches!(WIDTH, 2 | 3) && (!RING_READ && WIDTH == 2 || b <= 16) {
                            hw_nvfp4::matrix_run::<H, true, true>(
                                workers,
                                xbase(i),
                                0x50000 + j / 15 * 16384,
                                hi,
                                i != 0,
                                1,
                                true,
                                0x40000,
                                32,
                                true,
                                6,
                            );
                        } else if matches!(WIDTH, 2 | 3) {
                            hw_nvfp4::matrix_panels::<H, true, false, false, true>(
                                workers,
                                xbase(i),
                                0x50000 + j / 15 * 16384,
                                hi,
                                i != 0,
                                1,
                                true,
                                0x40000,
                                32,
                                true,
                                6 | (if b <= 32 { 4 } else { 8 }) << 16,
                            );
                        } else {
                            hw_nvfp4::matrix::<H, FAST>(
                                workers,
                                xbase(i),
                                0x50000 + j / 15 * slices * 16384,
                                hi,
                                i != 0,
                                slices,
                                true,
                                bfp,
                            );
                        }
                    }
                }
                team.sync();
                if big && i + 1 < k {
                    if H == 1 {
                        multicast(i + 1);
                    }
                    team.sync();
                }
            }
            if tree_pair && paired {
                // Map three gate/up pairs to each worker. Keep the native
                // matrix layout until the SFPU packs the down operand.
                if t < 104 {
                    for pair in 0..3 {
                        let g = 0x50000 + pair * 32768;
                        if H == 2 {
                            hw_nvfp4::load_pair(g, g + 16384);
                        }
                        rendezvous();
                        if H == 4 {
                            for (i, v) in [
                                (12, 64 << 16),
                                (18, 1),
                                (68, 0),
                                (40, 0),
                                (13, 16384),
                                (71, 0),
                            ] {
                                unsafe { crate::tt_bare::tensix::cfg(i, v) }
                            }
                            let s = data(S, 8);
                            hw_nvfp4::silu_rows(0x30000, s[5], s[6], b.max(16));
                        }
                        rendezvous();
                        if H == 0 {
                            send(t, 0x30000, pair * 13 + t / 8, 0xb0000 + t % 8 * 8192, 8192);
                        }
                        rendezvous();
                    }
                }
                team.sync();
                continue;
            }
            if paired {
                // Both products have identical native matrix layout. Fuse
                // before moving any data. Transpose 8-row face strips into
                // the 64-row BF16 left operand expected by down projection.
                if t < 104 {
                    for i in 0..if big { 8 } else { 12 } {
                        let slices = if big { 8 } else { 4 };
                        let g = 0x50000 + (i + i / slices * slices) * 16384;
                        if H == 2 {
                            hw_nvfp4::load_pair(g, g + slices * 16384);
                        }
                        rendezvous();
                        if H == 4 {
                            let s = data(S, 8);
                            hw_nvfp4::silu(0x30000 + i * 8192, s[5], s[6]);
                        }
                        rendezvous();
                    }
                    if H == 0 {
                        if !big {
                            for pair in 0..3 {
                                for page in 0..4 {
                                    send(
                                        t,
                                        0x30000 + pair * 32768 + page * 8192,
                                        pair * 13 + t / 8,
                                        0xb0000 + page * 65536 + t % 8 * 8192,
                                        8192,
                                    );
                                }
                            }
                        } else if window < 2 {
                            io(
                                t,
                                0x30000,
                                ACTIVATIONS + (window * 13 + t / 8) * 65536,
                                65536,
                                true,
                            );
                        } else {
                            // X is now dead. Route each bank's four faces to
                            // the owners of tokens 0..255 and 256..511.
                            for j in [2, 0, 1] {
                                let group = j * 13 + t / 8;
                                if j != 2 {
                                    io(t, 0x30000, ACTIVATIONS + group * 65536, 65536, false);
                                }
                                for page in 0..8 {
                                    send(
                                        t,
                                        0x30000 + page * 8192,
                                        group + page / 4 * 39,
                                        0x90000 + page % 4 * 65536 + t % 8 * 8192,
                                        8192,
                                    );
                                }
                            }
                        }
                    }
                }
                team.sync();
                continue;
            }
            // Untilize two groups at a time in the released expansion workspace.
            let step = if big { 15 } else { 30 };
            for pair in 0..groups.div_ceil(step) {
                if H == 4 {
                    for j in (t / 8 + pair * step..groups.min((pair + 1) * step)).step_by(15) {
                        for c in 0..b {
                            let base = 0x50000
                                + (j / 15 * slices + c / 64) * 16384
                                + c % 64 / 8 * 2048
                                + c % 8 * 64;
                            let dst = 0x30000 + (if big { 0 } else { j / 15 % 2 * 256 } + c) * 256;
                            unsafe {
                                crate::user::ondevice_ops::rvv::untilize_4x16_f32(base, dst);
                            }
                        }
                    }
                }
                rendezvous();
                if WIDTH == 3 && H == 0 {
                    let stripe = (w - weights(52, 0)) / (13 * 18432);
                    for j in (t / 8 + pair * step..groups.min((pair + 1) * step)).step_by(15) {
                        let g = (stripe + j) * 8 + t % 8;
                        if g >= 3157 {
                            continue;
                        }
                        for c in 0..b {
                            let src = 0x30000 + (j / 15 % 2 * 256 + c) * 256;
                            if RING_READ {
                                for i in 0..64 {
                                    let bits =
                                        unsafe { ((src + i * 4) as *const u32).read_volatile() };
                                    let key = if bits >> 31 != 0 {
                                        !bits
                                    } else {
                                        bits ^ 0x80000000
                                    };
                                    top_candidate(0xe9000 + c * 128, key, g * 64 + i);
                                }
                                continue;
                            }
                            unsafe {
                                let q = (0xe9000 + c * 8) as *mut u32;
                                let mut best = (q.read_volatile(), q.add(1).read_volatile());
                                for i in 0..64 {
                                    let bits = ((src + i * 4) as *const u32).read_volatile();
                                    best = best.max(batch_best(bits, g * 64 + i));
                                }
                                q.write_volatile(best.0);
                                q.add(1).write_volatile(best.1);
                            }
                            if unsafe { (0x1c900 as *const u32).read_volatile() } != 0 {
                                io(t, src, LOGITS + c * 808192 + g * 256, 256, true)
                            }
                        }
                    }
                } else if (H == 0 && (FAST || matches!(WIDTH, 2 | 3))) || (big && H == 1) {
                    for j in (t / 8 + pair * step..groups.min((pair + 1) * step)).step_by(15) {
                        scatter_rows::<WIDTH>(
                            t,
                            if WIDTH == 2 { groups } else { H },
                            j * 8 + t % 8,
                            b,
                            0x30000 + if big { 0 } else { j / 15 % 2 * 65536 },
                            if big { 0x90000 } else { Y },
                        );
                    }
                } else if H == 0 {
                    unsafe {
                        tt::transfers_on(t, One, |q| {
                            for j in
                                (t / 8 + pair * step..groups.min((pair + 1) * step)).step_by(15)
                            {
                                let g = j * 8 + t % 8;
                                for c in 0..b {
                                    if c % 8 == 0 {
                                        q.barrier()
                                    }
                                    let src = loc(
                                        0x30000
                                            + (if big { 0 } else { j / 15 % 2 * 256 } + c) * 256,
                                        256,
                                    );
                                    let owner = c % owners;
                                    let dest =
                                        (if big { 0x90000 } else { Y }) + c / owners * 0x28000;
                                    let dst = loc(dest + g * 256, 256);
                                    let _ = q
                                        .write(One, src, Peer::new(owner, dst).ok().unwrap())
                                        .ok()
                                        .unwrap();
                                }
                            }
                        })
                    }
                }
                rendezvous();
            }
        }
        mc
    }
    // Between untilize barriers BRISC owns NoC 1 and (at 512 tokens)
    // NCRISC owns NoC 0. Each handles one contiguous half of the rows.
    // One acknowledged 256-byte write per token. Each producer owns a
    // disjoint channel range. Reuse lane 1 and transaction ID 1, bounding
    // outstanding writes well below the 8-bit counter wrap.
    #[inline(never)]
    pub fn scatter_rows<const WIDTH: u32>(
        t: u32,
        part: u32,
        group: u32,
        rows: u32,
        src: u32,
        dst: u32,
    ) {
        let xy =
            |tile: u32| (tile % 12 + if tile % 12 < 7 { 1 } else { 3 }) | ((tile / 12 + 2) << 6);
        let cmd = if WIDTH == 512 && part == 1 {
            0xffb20800u32
        } else {
            0xffb30800u32
        };
        let set = |off: u32, v: u32| unsafe { crate::tt_bare::dataflow::write_command(cmd, off, v) };
        let fence = crate::tt_bare::fence;
        let drain = || unsafe { while ((cmd - 0x5bc) as *const u32).read_volatile() & 255 != 0 {} };
        fence();
        drain();
        set(4, 0);
        set(8, xy(t));
        set(16, 0);
        set(24, 1 << 10);
        set(28, 0x12);
        set(32, 256);
        set(36, 0);
        // The folded mesh scatters one 64-token slice per BRISC on
        // NoC 1. Source offsets are slice-local, destinations are global.
        let (begin, end) = if WIDTH == 513 {
            (part * 64, part * 64 + 64)
        } else if WIDTH == 512 {
            (part * 256, part * 256 + 256)
        } else {
            (0, rows)
        };
        for c in begin..end {
            if c % 32 == 0 {
                drain()
            }
            set(0, src + (if WIDTH == 513 { c - begin } else { c }) * 256);
            set(12, dst + c / 120 * 0x28000 + group * 256);
            let dest = if WIDTH == 2 && part != 17 {
                let strips = if part == 78 { 3 } else { 1 };
                batch_owner(c, rows, group, strips)
            } else {
                c % 120
            };
            set(20, xy(dest));
            fence();
            set(64, 1);
            unsafe { while ((cmd + 64) as *const u32).read_volatile() != 0 {} }
        }
        drain();
        fence();
    }
    // Contiguous partitions of 104 output strips per hidden vector.
    #[inline(never)]
    pub(crate) fn batch_element<const H: u32, const WIDTH: u32, const FUSED: bool>(
        team: &mut Team<WIDTH>,
        b: u32,
        i: u32,
        gate: bool,
    ) {
        let t = team.t;
        let h = H;
        let owner = t % b;
        let chunk = if WIDTH == 24 {
            pc_chunk(b)
        } else {
            batch_chunk(b)
        };
        let start = t / b * chunk;
        let n = chunk.min(104u32.saturating_sub(start)) * 64;
        let off = start * 256;
        let r = R + off;
        let post = i % 2 != 0;
        let y = Y + off;
        let sums = 0x90000;
        if gate {
            if n != 0 {
                let a = Y + off * 3;
                if h == 4 {
                    scale(a, n * 3, data(S, 8)[5]);
                    scale(
                        if FUSED { Y - 16384 } else { a + 79872 },
                        n * 3,
                        data(S, 8)[6],
                    );
                    ops::swiglu(
                        data(a, n * 3),
                        data(if FUSED { Y - 16384 } else { a + 79872 }, n * 3),
                    );
                }
                rendezvous();
                if h == 0 && t != owner {
                    send(t, a, owner, a, n * 12)
                }
            }
            return;
        }
        if n != 0 {
            if h == 0 {
                if i == 0 && t != owner {
                    transfer(t, r, owner, r, n * 4, false, One)
                }
                io(t, W, META + 0x10000 + i * HIDDEN + off, n * 4, false);
            }
            rendezvous();
            if h == 4 {
                if post {
                    scale(y, n, data(S, 8)[if i % 4 == 1 { 4 } else { 7 }])
                }
                data(sums + t * 64, 1)[0] = ops::sum_sq_slice(data(if post { y } else { r }, n));
            }
            rendezvous();
            if h == 0 && t != 0 {
                send(t, sums + t * 64, 0, sums + t * 64, 64)
            }
        }
        let workers = 104u32.div_ceil(chunk) * b;
        team.publish(sums, workers * 64);
        if n != 0 {
            if h == 4 {
                let mut sum = 0.;
                for j in (owner..workers).step_by(b as usize) {
                    sum = ops::add(sum, data(sums + j * 64, 1)[0]);
                }
                let kind = if post { Norm::Post } else { Norm::Centered };
                let inv = ops::small_inverse(sum, 6656, kind);
                if post {
                    ops::apply_post_norm_residual_slice(data(r, n), data(y, n), data(W, n), inv);
                } else {
                    ops::centered_into(data(r, n), data(W, n), data(y, n), inv);
                }
            }
            rendezvous();
            if h == 0 && t != owner && (!post || i == 207) {
                let a = if post { r } else { y };
                send(t, a, owner, a, n * 4);
            }
        }
    }
    // 26 workers keep a 256-channel slice resident throughout Decode.
    // Cache-line spacing gives each sender exclusive ownership of a sum.
    #[inline(never)]
    fn parallel_norm<const H: u32, const WIDTH: u32>(
        team: &mut Team<WIDTH>,
        i: u32,
        post: bool,
        gather: bool,
    ) {
        let t = team.t;
        let r = R + t * 1024;
        let y = Y + t * 1024;
        // Alternate slots so early pre-norm sends cannot overwrite post-norm sums.
        let sums = 0xd0000 + (post as u32) * 2048;
        if t < 26 {
            if H == 0 {
                access::<WIDTH>(t, W, META + 0x10000 + i * HIDDEN + t * 1024, 1024, false)
            }
            if H == 4 {
                if post {
                    scale(y, 256, data(S, 8)[if i % 4 == 1 { 4 } else { 7 }])
                }
                data(sums + t * 64, 1)[0] = ops::sum_sq_slice(data(if post { y } else { r }, 256));
            }
            local_gate::<WIDTH>().wait();
            if H == 0 && t != 0 {
                send(t, sums + t * 64, 0, sums + t * 64, 64)
            }
        }
        team.publish(sums, 26 * 64);
        if t < 26 {
            if H == 4 {
                let kind = if post { Norm::Post } else { Norm::Centered };
                let sum = unsafe { crate::user::ondevice_ops::rvv::sum_26_strided(sums) };
                let inv = ops::inverse_rms(sum, 6656, kind);
                if post {
                    ops::apply_post_norm_residual_slice(
                        data(r, 256),
                        data(y, 256),
                        data(W, 256),
                        inv,
                    );
                } else {
                    // Normalize and encode in registers, preserving the two FP32 multiplies.
                    unsafe {
                        crate::user::ondevice_ops::rvv::norm_sfploadi_bf16(r, W, y, inv);
                    }
                }
            }
            local_gate::<WIDTH>().wait();
            if H == 0 {
                if !post {
                    send(t, y, 0, 0x90000 + t * 1024, 1024)
                } else if gather && t != 0 {
                    send(t, r, 0, r, 1024)
                }
            }
        }
    }
    // All 32 queries and both keys for a token use the same rotary angles.
    #[inline(never)]
    pub(crate) fn prepare_qk(a: u32, l: u32, pos: u32, div: u32) {
        let rot = l % 4 != 3;
        if rot {
            angles(pos, div);
        }
        for i in 0..34 {
            prepare_head(a + i * 512, rot, i < 32)
        }
    }
    fn angles(pos: u32, div: u32) {
        // Between Flash DIV and Q, outside the Decode KV staging window.
        let table = data(0x20400, 128);
        for j in 0..64 {
            let (s, c) = att::sincos(ops::div(pos as f32, data(div, 64)[j]));
            table[j] = s;
            table[j + 64] = c;
        }
    }
    #[inline(never)]
    fn prepare_head(addr: u32, rot: bool, query: bool) {
        rotate_head(addr, rot, query, 0x20400)
    }
    #[inline(never)]
    pub(crate) fn small_norm(a: u32, n: u32) {
        let sum = ops::sum_sq_slice(data(a, n));
        scale(a, n, ops::small_inverse(sum, n as usize, Norm::Scaleless))
    }
    #[inline(never)]
    fn rotate_head(addr: u32, rot: bool, query: bool, table: u32) {
        if table == 0x1c800 {
            small_norm(addr, 128)
        } else {
            ops::norm(data(addr, 128), &[], Norm::Scaleless);
        }
        if query {
            scale(addr, 128, 3.87)
        }
        if rot {
            // Preserve the scalar multiply/subtract rounding sequence.
            unsafe {
                crate::user::ondevice_ops::rvv::rope_rotate(addr, table);
            }
        }
    }
    // Gather and append new native KV panels directly to the striped cache.
    #[inline(never)]
    fn flash<const H: u32, const WIDTH: u32, C: Cache>(
        team: &mut Team<WIDTH>,
        b: u32,
        pos: u32,
        l: u32,
        offset: u32,
        big: bool,
    ) {
        let pos = pos + offset * 64;
        use super::super::fpu_attn as f;
        let t = team.t;
        let cols = if b == 128 { 4 } else { 6 };
        let blocks = (pos + b) / 64;
        if H == 0 {
            io(t, f::DIV, META + 64, 256, false);
            for i in (f::CTRL..f::END).step_by(64) {
                unsafe { (i as *mut u32).write_volatile(0) }
            }
        }
        rendezvous();
        for slot in 0..5 {
            let token = slot * 120 + t;
            if token < offset * 64 || token >= offset * 64 + b {
                continue;
            }
            let s = token / 64 - offset;
            let base = (if big { 0x90000 } else { Y }) + slot * 0x28000;
            let kv = base + 16384;
            if H == 4 {
                prepare_qk(base, l, pos + token - offset * 64, f::DIV);
            }
            rendezvous();
            if H == 0 {
                // Experimental 128-wide mode may still return to short Decode.
                if !C::MILLION && pos < 1024 {
                    let (bank, addr) = att::address(l, pos + token - offset * 64);
                    unsafe {
                        tt::transfers(t, |q| {
                            let e = q
                                .write(
                                    One,
                                    loc(kv, 2048),
                                    Dram::new(bank, addr, 2048).ok().unwrap(),
                                )
                                .ok()
                                .unwrap();
                            q.wait(e).ok().unwrap()
                        })
                    }
                }
                // Four 32-channel K strips and two V halves per head.
                for group in 0..2 {
                    let peer = s * 2 + group;
                    for d in 0..6 {
                        let key = d < 4;
                        let bytes = if key { 128 } else { 256 };
                        let offset = if key { d * 128 } else { 1024 + (d - 4) * 256 };
                        send(
                            t,
                            kv + group * 512 + offset,
                            peer + d * 6,
                            0x60000 + token % 64 * bytes,
                            bytes,
                        );
                    }
                }
                unsafe {
                    tt::transfers_on(t, One, |q| {
                        for j in 0..32 {
                            let r = s * 16 + j % 16;
                            let peer = j / 16 * 6 + r / cols * 12 + r % cols;
                            if j % 4 == 0 {
                                q.barrier()
                            }
                            {
                                let dst = Peer::new(peer, loc(f::Q + token % 64 * 512, 512))
                                    .ok()
                                    .unwrap();
                                let _ = q.write(One, loc(base + j * 512, 512), dst).ok().unwrap();
                            }
                            let dst = Peer::new(peer, loc(f::G + token % 64 * 512, 512))
                                .ok()
                                .unwrap();
                            let _ = q
                                .write(One, loc(base + 18432 + j * 512, 512), dst)
                                .ok()
                                .unwrap();
                        }
                    })
                }
            }
        }
        team.sync();
        let begin = pos / 64;
        let oldest = if l % 4 == 3 {
            0
        } else {
            begin.saturating_sub(32)
        };
        // A wave of up to three new blocks still needs the oldest ring
        // slots. Stage the new blocks until all queries finish reading.
        let staged = l % 4 != 3 && blocks > 32;
        let bytes = kv_bytes(C::MILLION, l);
        let writer = t < b / 32;
        let block = begin + t / 2;
        if t < 36 && t % 6 < b / 32 {
            let d = t / 6;
            if H == 4 {
                C::pack(l, d);
            }
            rendezvous();
            if H == 0 {
                if d < 4 {
                    send(t, 0x68000, t % 6, 0x70000 + d * 128, 128);
                    send(
                        t,
                        0x68080,
                        t % 6,
                        0x70200 + d * (bytes / 8 - 128),
                        bytes / 8 - 128,
                    );
                } else {
                    send(
                        t,
                        0x68000,
                        t % 6,
                        0x70000 + (d - 2) * (bytes / 4),
                        bytes / 4,
                    );
                }
            }
        }
        team.sync();
        if writer {
            if H == 0 {
                unsafe {
                    tt::transfers_on(t, One, |q| {
                        let dst = Dram::new(
                            packed_bank(l, t % 2, block),
                            if staged {
                                WAVE
                            } else {
                                kv_address(C::MILLION, l, block)
                            },
                            bytes,
                        )
                        .ok()
                        .unwrap();
                        let _ = q.write(One, loc(0x70000, bytes), dst).ok().unwrap();
                    })
                }
            }
        }
        team.sync();
        if t < 96 && t % 6 < cols {
            let rank = t / 12 * cols + t % 6;
            let group = t % 12 / 6;
            if H == 0 {
                let lo = oldest;
                let hi = blocks;
                let job = f::Job {
                    layer: l,
                    start: pos + rank / 16 * 64,
                    tokens: 64,
                    first: lo * 64,
                    blocks: hi - lo,
                    bank: packed_bank(l, group, lo),
                    address: if staged {
                        begin
                    } else if C::MILLION {
                        CTX_1M / 64
                    } else {
                        4096
                    },
                    leader: group * 6,
                    rows: 8,
                    cols,
                    partial: 0,
                    shards: 1,
                };
                unsafe { (f::JOB as *mut f::Job).write_volatile(job) }
            }
            rendezvous();
            unsafe {
                f::run_core::<H, true>(t, C::MILLION);
            }
            rendezvous();
            if H == 0 {
                for i in 0..64 {
                    let token = (rank / 16 + offset) * 64 + i;
                    send(
                        t,
                        f::OUT + i * 512,
                        token % 120,
                        (if big { 0x90000 } else { Y })
                            + token / 120 * 0x28000
                            + (group * 16 + rank % 16) * 512,
                        512,
                    )
                }
            }
        }
        team.sync();
        if staged {
            if writer && H == 0 {
                unsafe {
                    tt::transfers_on(t, One, |q| {
                        let dst = Dram::new(
                            packed_bank(l, t % 2, block),
                            kv_address(C::MILLION, l, block),
                            bytes,
                        )
                        .ok()
                        .unwrap();
                        let _ = q.write(One, loc(0x70000, bytes), dst).ok().unwrap();
                    })
                }
            }
            team.sync();
        }
    }
    // Each bank receives a repeating 17 KiB test panel from INPUT.
    // For real short histories convert the initialized FP32 rows once.
    pub fn seed<const H: u32>(t: u32, a: u32) -> u32 {
        use super::super::fpu_attn as f;
        if a == 0 {
            return t;
        }
        if a >> 30 == 3 {
            if H == 0 {
                import(t, a)
            }
            return t;
        }
        if a >> 30 == 1 {
            if H == 0 {
                data(0x40000, 16384).fill(0.);
                let blocks = (a & 0x3ffff).div_ceil(32);
                for j in (t..52 * blocks).step_by(120) {
                    let (bank, addr) = att::address(j / blocks, j % blocks * 32);
                    unsafe {
                        tt::transfers_on(t, One, |q| {
                            let _ = q
                                .write(
                                    One,
                                    loc(0x40000, 65536),
                                    Dram::new(bank, addr, 65536).unwrap(),
                                )
                                .unwrap();
                        })
                    }
                }
            }
        } else if a >> 31 != 0 {
            if H == 0 {
                io(t, 0x70000, INPUT + (t % 8) * BLOCK, BLOCK, false);
                for i in (t / 8..PACKED_BANK_BYTES / BLOCK).step_by(15) {
                    block_io(t, t % 8, PACKED + i * BLOCK, true);
                }
            }
        } else {
            let blocks = a.div_ceil(64);
            for j in (t..52 * blocks * 2).step_by(120) {
                let l = j / 2 / blocks;
                let b = j / 2 % blocks;
                let group = j % 2;
                if H == 0 {
                    for half in 0..2 {
                        let (bank, addr) = att::address(l, b * 64 + half * 32);
                        unsafe {
                            tt::transfers_on(t, Zero, |q| {
                                let _ = q
                                    .read(
                                        Zero,
                                        Dram::new(bank, addr, 65536).unwrap(),
                                        loc(0x40000 + half * 65536, 65536),
                                    )
                                    .unwrap();
                            })
                        }
                    }
                }
                rendezvous();
                if H == 4 {
                    let buf = unsafe {
                        core::slice::from_raw_parts_mut(0x70000 as *mut u8, BLOCK as usize)
                    };
                    buf.fill(0);
                    for r in 0..(a - b * 64).min(64) {
                        let key = 0x40000 + r * 2048 + group * 512;
                        f::append8(buf, r as usize, data(key, 128), data(key + 1024, 128));
                    }
                }
                rendezvous();
                if H == 0 {
                    block_io(t, packed_bank(l, group, b), packed_kv(l, b), true);
                }
                rendezvous();
            }
        }
        t
    }
    #[inline(never)]
    fn block_io(t: u32, bank: u32, addr: u32, write: bool) {
        unsafe {
            tt::transfers_on(t, One, |q| {
                let dram = Dram::new(bank, addr, BLOCK).ok().unwrap();
                let buf = loc(0x70000, BLOCK);
                let e = if write {
                    q.write(One, buf, dram)
                } else {
                    q.read(One, dram, buf)
                }
                .ok()
                .unwrap();
                q.wait(e).ok().unwrap()
            })
        }
    }

    fn flash_decode<const H: u32, const WIDTH: u32, C: Cache>(
        team: &mut Team<WIDTH>,
        l: u32,
        pos: u32,
        check: bool,
        phases: u32,
    ) {
        use super::super::fpu_attn as f;
        let t = team.t;
        let group = t / 60;
        let rank = t % 60;
        let block = pos / 64;
        let bank = packed_bank(l, group, block);
        let addr = kv_address(C::MILLION, l, block);
        let bytes = kv_bytes(C::MILLION, l);
        if H == 0 {
            unsafe {
                for i in 0..7 {
                    ((0x1e000 + i * 64) as *mut u32).write_volatile(0);
                }
                for i in 0..4 {
                    ((f::CTRL + i * 64) as *mut u32).write_volatile(0);
                }
            }
        }
        // Each gate producer computes 512 sigmoids alongside Q normalization.
        // The standalone check has the same raw gates on every tile.
        let sigmoid = |src| {
            let tmp = data(f::LEFT, 512);
            tmp.fill(1.);
            ops::gate_output(tmp, data(src, 512), 1.);
            data(src, 512).copy_from_slice(tmp);
        };
        if check {
            if H == 0 {
                access::<WIDTH>(t, f::Q, INPUT, 16384, false);
                access::<WIDTH>(t, f::G, INPUT + 16384, 16384, false);
            }
            team.sync();
            if H == 4 && rank == 0 {
                for part in 0..4 {
                    sigmoid(f::G + group * 8192 + part * 2048);
                }
            }
        } else {
            if H == 4 && (9..17).contains(&t) {
                sigmoid(Y + t * 2048);
            }
            if H == 4 && t < 8 {
                for j in 0..4 {
                    prepare_head(Y + t * 2048 + j * 512, l % 4 != 3, true);
                }
            }
            local_gate::<WIDTH>().wait();
            if H == 0 {
                if t < 17 {
                    let dst = if t < 8 {
                        f::Q + t * 2048
                    } else if t == 8 {
                        0x60000
                    } else {
                        f::G + (t - 9) * 2048
                    };
                    let owner = if t >= 13 { 60 } else { 0 };
                    send(t, Y + t * 2048, owner, dst, 2048);
                    if t == 8 {
                        send(t, Y + t * 2048, 60, dst, 2048);
                    }
                }
                if rank == 0 && pos != 0 && (pos % 64 != 0 || (l % 4 != 3 && pos >= 2048)) {
                    if C::MILLION {
                        transfer(t, 0x70000, 121 + bank, addr, bytes, false, One);
                    } else {
                        block_io(t, bank, addr, false);
                    }
                }
            }
            team.publish(f::Q, 16384);

            if H == 4 {
                if rank == 0 {
                    let key = 0x60000 + group * 512;
                    prepare_head(key, l % 4 != 3, false);
                    let buf = unsafe {
                        core::slice::from_raw_parts_mut(0x70000 as *mut u8, bytes as usize)
                    };
                    if pos % 64 == 0 && (pos < 2048 || l % 4 == 3) {
                        buf.fill(0);
                    }
                    C::append(
                        l,
                        buf,
                        (pos % 64) as usize,
                        data(key, 128),
                        data(key + 1024, 128),
                    );
                }
            }
            local_gate::<WIDTH>().wait();
            if H == 0 && rank == 0 {
                if C::MILLION {
                    transfer(t, 0x70000, 121 + bank, addr, bytes, true, One);
                } else {
                    block_io(t, bank, addr, true);
                }
            }
            team.sync();
        }
        let (lo, hi) = if C::MILLION {
            decode_range_1m(l, pos, rank)
        } else {
            decode_range(l, pos, rank)
        };
        if H != 1 {
            let j = f::Job {
                layer: l,
                start: pos,
                tokens: 1,
                first: lo * 64,
                blocks: hi - lo,
                bank: 0,
                address: 0,
                leader: 0,
                rows: 1,
                cols: 1,
                partial: 1,
                shards: 1,
            };
            unsafe {
                f::decode::<H, false, C>(t, j, group, phases);
            }
        }
        local_gate::<WIDTH>().wait();
        // Reduce columns within each row, then the five row leaders.
        // Each stage has a private receive slot and completion semaphore.
        // The sender drains both NoC 1 writes before publishing the flag.
        let active = block + 1
            - if l % 4 == 3 {
                0
            } else {
                pos.saturating_sub(2047) / 64
            };
        for (slot, step) in MERGE_STEPS.into_iter().enumerate() {
            if rank >= active {
                break;
            }
            let slot = slot as u32;
            let row = step >= 12;
            let index = if row { rank } else { rank % 12 };
            let bound = if row { 60 } else { 12 };
            let flag = 0x1e000 + slot * 64;
            if index % (2 * step) == step {
                if H == 0 {
                    send(t, f::OUT, t - step, f::MERGE + slot * 8192, 8192);
                    send(t, f::STATE, t - step, f::MERGE_STATS + slot * 192, 192);
                    unsafe {
                        tt::transfers_on(t, One, |q| {
                            q.notify(
                                One,
                                Peer::new(t - step, loc(flag, 64)).unwrap(),
                                loc(0x1c0c0, 64),
                            )
                            .unwrap();
                        })
                    };
                }
                break;
            }
            if index + step < bound && rank + step < active {
                if H == 4 {
                    unsafe {
                        tt::Semaphore::new(loc(flag, 64)).unwrap().wait(1);
                        f::reduce_decode(group, false, slot);
                    }
                }
                local_gate::<WIDTH>().wait();
            }
        }
        if rank == 0 {
            if H == 4 {
                unsafe { f::reduce_decode(group, true, 0) }
                if !check {
                    encode(f::OUT, 2048);
                }
            }
            local_gate::<WIDTH>().wait();
            if H == 0 {
                if check {
                    access::<WIDTH>(t, f::OUT, LOGITS + group * 8192, 8192, true);
                } else {
                    send(t, f::OUT, 0, 0x90000 + group * 8192, 8192);
                }
            }
        }
        team.sync();
    }
    // Copy only live blocks, once, after each independent Prefill.
    fn import(t: u32, a: u32) {
        let b = a >> 18 & 63;
        let s = a >> 24 & 31;
        let n = (a & 0x3ffff).div_ceil(64);
        for j in (t..104 * n).step_by(120) {
            let l = j / 2 / n;
            let i = j / 2 % n;
            if l % 4 != 3 && i + 32 < n {
                continue;
            }
            let bank = packed_bank(l, j % 2, i);
            stream_io(t, bank, packed_kv(l, i), 0x70000, BLOCK, false);
            stream_io(t, bank, stream_kv(b, s, l, i), 0x70000, BLOCK, true);
        }
    }

    #[inline(never)]
    // Stream s owns Y and R on tile s. Tiles s and s+b consume the two
    // GQA groups using the same position, each with its own cache bank.
    pub(crate) fn independent<const H: u32, const WIDTH: u32>(
        team: &mut Team<WIDTH>,
        b: u32,
        l: u32,
        pos: u32,
    ) {
        use super::super::fpu_attn as f;
        let t = team.t;
        let g = t / b % 2;
        let rank = t / (2 * b);
        let root = t % (2 * b);
        let s = t % b;
        let block = pos / 64;
        let bank = packed_bank(l, g, block);
        let addr = stream_kv(b, s, l, block);
        let lo = if l % 4 == 3 {
            0
        } else {
            pos.saturating_sub(2047) / 64
        };
        let blocks = block + 1 - lo;
        let parts = batch_parts(b, blocks);
        // Split RoPE and sigmoid across 64 contiguous query ranges.
        // Head groups are routed to the two stream-local KV leaders.
        if t < 64 {
            let n = b / 2;
            let off = t / b * n * 512;
            if H == 0 && t >= b {
                for a in [Y + off, Y + 18432 + off] {
                    transfer(t, a, s, a, n * 512, false, One)
                }
                transfer(t, 0x1c800, s, 0x1c800, 512, false, One)
            }
            rendezvous();
            if H == 4 {
                for i in 0..n {
                    rotate_head(Y + off + i * 512, l % 4 != 3, true, 0x1c800)
                }
                let tmp = data(f::LEFT, n * 128);
                tmp.fill(1.);
                ops::gate_output(tmp, data(Y + 18432 + off, n * 128), 1.);
                if t < b {
                    for i in 32..core::hint::black_box(34) {
                        rotate_head(Y + i * 512, l % 4 != 3, false, 0x1c800)
                    }
                }
            }
            rendezvous();
            if H == 0 {
                let dst = s + off / 8192 * b;
                send(t, Y + off, dst, f::Q + off, n * 512);
                send(t, f::LEFT, dst, f::G + off, n * 512);
                if t < b {
                    for k in 0..core::hint::black_box(2) {
                        send(t, Y + 16384, t + k * b, 0x60000, 2048)
                    }
                }
            }
        }
        if H == 0 && rank < parts {
            for i in 0..4 {
                unsafe { ((f::CTRL + i * 64) as *mut u32).write_volatile(0) }
            }
            if rank == 0 && (pos % 64 != 0 || (l % 4 != 3 && pos >= 2048)) {
                f::batch_io(t, bank, addr, 0x70000, BLOCK, false)
            }
        }
        team.sync();
        if t < 2 * b {
            if H == 4 {
                let buf =
                    unsafe { core::slice::from_raw_parts_mut(0x70000 as *mut u8, BLOCK as usize) };
                if pos % 64 == 0 && (l % 4 == 3 || pos < 2048) {
                    buf.fill(0)
                }
                let key = 0x60000 + g * 512;
                f::append8(
                    buf,
                    (pos % 64) as usize,
                    data(key, 128),
                    data(key + 1024, 128),
                );
            }
            rendezvous();
            if H == 0 {
                f::batch_io(t, bank, addr, 0x70000, BLOCK, true)
            }
        } else if H == 0 && rank < parts {
            let q = f::Q + g * 8192;
            transfer(t, q, root, q, 8192, false, One);
        }
        team.sync();
        if rank < parts {
            let (begin, end) = batch_range(rank, parts, blocks);
            if H != 1 {
                let job = f::Job {
                    layer: l,
                    start: pos,
                    tokens: 1,
                    first: (lo + begin) * 64,
                    blocks: end - begin,
                    bank: b,
                    address: s,
                    leader: 0,
                    rows: 1,
                    cols: 1,
                    partial: 1,
                    shards: 1,
                };
                unsafe { f::decode::<H, true, DefaultCache>(t, job, g, ATTENTION_PHASES) }
            }
            rendezvous();
            if H == 0 && rank != 0 {
                send(t, f::STATE, root, f::MERGE_STATS + (rank - 1) * 192, 192);
                send(t, f::OUT, root, f::MERGE + (rank - 1) * 8192, 8192);
            }
        }
        team.sync();
        if rank == 0 {
            if H == 4 {
                unsafe {
                    for slot in 0..parts - 1 {
                        f::reduce_decode(g, false, slot)
                    }
                    f::reduce_decode(g, true, 0)
                }
            }
            rendezvous();
            if H == 0 {
                send(t, f::OUT, s, Y + g * 8192, 8192)
            }
        }
        team.sync();
    }

    // Only a lane starting mid-stripe creates a partial. Adjacent
    // lanes can split the same stripe, so index scratch by sender.
    #[inline(never)]
    fn merge_fused(t: u32, b: u32, p: u32, k: u32, groups: u32) {
        let width = if p == 2 { 12 } else { 4 };
        let start = t / b * width;
        if t >= 26 * b {
            return;
        }
        for lane in 1..15 {
            let panel = boundary(lane, groups, k, false);
            if panel % k == 0 {
                continue;
            }
            let g = panel / k * 8;
            let first = if p == 0 {
                0
            } else {
                start + if g >= 312 { 312 } else { 0 }
            };
            let lo = first.max(g);
            let hi = (g + 8).min(first + if p == 0 { 136 } else { width });
            if lo < hi && (p != 0 || t < b) {
                let dst = if g >= 312 {
                    Y - 16384 + (lo - first) * 256
                } else {
                    Y + lo * 256
                };
                let n = (hi - lo) * 64;
                ops::residual_add(
                    data(dst, n),
                    data(0x70000 + lane * 2048 + (lo - g) * 256, n),
                );
            }
        }
    }
    // Serialized multicasts avoid contention between overlapping
    // full-mesh writes. Each stream reserves the maximum K stride.
    fn fused_x<const H: u32, const WIDTH: u32>(team: &mut Team<WIDTH>, b: u32, n: u32) {
        let t = team.t;
        if H == 4 && t < b {
            encode(Y, n)
        }
        rendezvous();
        for sender in 0..b {
            if H == 0 && t == sender {
                unsafe {
                    tt::transfers_on(t, One, |q| {
                        q.multicast(
                            One,
                            loc(Y, n * 4),
                            Mesh::ALL,
                            loc(0x20000 + t * 79872, n * 4),
                            true,
                            tt::Axis::X,
                        )
                        .unwrap();
                    })
                }
            }
            team.sync()
        }
    }
    #[inline(never)]
    fn fused<const H: u32, const WIDTH: u32>(
        team: &mut Team<WIDTH>,
        b: u32,
        l: u32,
        p: u32,
        dump: bool,
    ) {
        let t = team.t;
        let (rows, k) = shape(p << 26);
        let k = k / 512;
        let bank = t % 8;
        let groups = if p == 4 {
            (3157 + 7 - bank) / 8
        } else {
            rows / 512
        };
        let lane = t / 8;
        let start = boundary(lane, groups, k, WIDTH == 3);
        let end = boundary(lane + 1, groups, k, WIDTH == 3);
        let loaded = counter(0x1b500);
        let consumed = counter(0x1b540);
        if H == 1 {
            loaded.swap(0);
            consumed.swap(0);
        }
        rendezvous();
        // Gate strips end at 0xd3800. Keep the matching up slice
        // below Y so the 26-slot ring fits between gate and R.
        let slot = |i: u32| 0xd4000 + i % 26 * 0x5000;
        if H == 1 {
            unsafe {
                tt::transfers_on(t, Zero, |q| {
                    for i in start..end {
                        let n = i - start;
                        if n >= 26 {
                            consumed.wait(n - 25);
                        }
                        let e = q
                            .read(
                                Zero,
                                source(t, weights(l, p), i),
                                loc(slot(n) + 2048, 18432),
                            )
                            .unwrap();
                        q.wait(e).unwrap();
                        loaded.swap(n + 1);
                    }
                })
            }
        } else {
            let workers = tt::Barrier::new(counter(0x1d080), counter(0x1d0c0), 4).unwrap();
            for i in start..end {
                let n = i - start;
                if H == 2 {
                    loaded.wait(n + 1)
                }
                let last = i % k == k - 1 || i + 1 == end;
                hw_nvfp4::direct_dot_batch::<H>(
                    b,
                    slot(n),
                    0x20000 + i % k * 2048,
                    i == start,
                    i == start || i % k == 0,
                    last,
                    workers,
                );
                if H == 2 {
                    consumed.swap(n + 1);
                }
                if H == 0 && last {
                    let g = i / k * 8 + bank;
                    for c in 0..b {
                        let src = 0x10000 + c * 256;
                        if WIDTH == 3 {
                            unsafe {
                                let q = (0x90000 + c * 8) as *mut u32;
                                let mut best = (q.read_volatile(), q.add(1).read_volatile());
                                for j in 0..64 {
                                    best = best.max(batch_best(
                                        ((src + j * 4) as *const u32).read_volatile(),
                                        g * 64 + j,
                                    ));
                                }
                                q.write_volatile(best.0);
                                q.add(1).write_volatile(best.1);
                            }
                            if dump {
                                io(t, src, LOGITS + c * 808192 + g * 256, 256, true)
                            }
                        } else {
                            let strips = if p == 2 { 3 } else { 1 };
                            let span = batch_chunk(b) * strips;
                            let dest = if p == 0 {
                                c
                            } else {
                                batch_owner(c, b, g, strips)
                            };
                            let dst = if p == 2 && g >= 312 {
                                Y - 16384 + (g - 312) % span * 256
                            } else {
                                Y + g * 256
                            };
                            let dst = if i / k == start / k && start % k != 0 {
                                0x70000 + lane * 2048 + bank * 256
                            } else {
                                dst
                            };
                            send(t, src, dest, dst, 256);
                        }
                    }
                }
            }
        }
        rendezvous();
    }
    #[inline(never)]
    fn batch_head<const H: u32, const WIDTH: u32, const FUSED: bool>(
        team: &mut Team<WIDTH>,
        b: u32,
        a: u32,
    ) -> u32 {
        let t = team.t;
        if t < b {
            norm::<H, 2>(t, 208, Norm::Direct, Y, R)
        }
        team.sync();
        if FUSED {
            fused_x::<H, WIDTH>(team, b, 6656);
            if H == 0 {
                data(0x90000, b * 2).fill(0.)
            }
            fused::<H, WIDTH>(team, b, 52, 4, a >> 27 & 1 != 0);
        } else {
            stage_x::<H, false, WIDTH>(team, b, 13);
            if H == 0 {
                unsafe { (0x1c900 as *mut u32).write_volatile(a >> 27 & 1) }
                data(0xe9000, 2 * b).fill(0.)
            }
            // Six output groups fit per worker. The last stripe has 35
            // groups on banks 0..4 and 34 on 5..7. Retire the previous
            // scatter before reusing its activation multicast buffer.
            for stripe in (0..395).step_by(90) {
                team.sync();
                prefill::<H, false, WIDTH, false>(
                    team,
                    b,
                    13,
                    (395 - stripe).min(90),
                    weights(52, 0) + stripe * 13 * 18432,
                    if b == 16 { 2 } else { 3 },
                    true,
                );
            }
        }
        if H == 0 {
            for c in 0..b {
                let p = (if FUSED { 0x90000 } else { 0xe9000 }) + c * 8;
                unsafe {
                    let dst = 0xf0000 + t * 64;
                    let q = p as *const u32;
                    (dst as *mut u32).write_volatile(q.read_volatile());
                    ((dst + 4) as *mut u32).write_volatile(q.add(1).read_volatile());
                    if c + 1 != t {
                        send(t, dst, c + 1, 0xe0000 + t * 64, 64)
                    } else {
                        let dest = (0xe0000 + t * 64) as *mut u32;
                        dest.write_volatile(q.read_volatile());
                        dest.add(1).write_volatile(q.add(1).read_volatile())
                    }
                }
            }
        }
        team.sync();
        if H == 1 && t > 0 && t <= b {
            reduce(0xe0000, 120).1
        } else {
            0
        }
    }

    // Width tag 513 selects the 512-token 2D layout. SPECIAL selects its
    // layer-outer image with a one-based layer in argument bits 19..24.
    // SPECIAL selects the single-row flash checker at WIDTH=1 and
    // the small-batch fused kernels at WIDTH=2/3. The host launches
    // those only at B=2/4. Matrix images are specialized for B=8/16.
    // WIDTH=2 processes independent rows through all layers, WIDTH=3
    // consumes their final residuals in one shared vocabulary pass.
    // WIDTH=1 is Decode. WIDTH=0 takes its narrow Prefill length
    // from the launch word. The other widths have static L1 layouts.
    // Decode assigns the normal I/O role (logical hart 0) to NCRISC.
    // Static dispatch keeps the original images independent of kv_bfp4.rs.
    pub trait Cache {
        const MILLION: bool;
        fn append(l: u32, dst: &mut [u8], r: usize, k: &[f32], v: &[f32]);
        fn pack(l: u32, d: u32);
    }
    pub(crate) struct DefaultCache;
    impl Cache for DefaultCache {
        const MILLION: bool = false;
        fn append(_: u32, dst: &mut [u8], r: usize, k: &[f32], v: &[f32]) {
            super::super::fpu_attn::append8(dst, r, k, v)
        }
        fn pack(_: u32, d: u32) {
            unsafe { super::super::fpu_attn::pack_kv_bfp8(d) }
        }
    }
    // Inline the default adapter so the existing Decode hot loop stays unchanged.
    #[inline(always)]
    pub fn run<
        const H: u32,
        const WIDTH: u32,
        const MATRIX: bool,
        const LONG: bool,
        const SPECIAL: bool,
    >(
        t: u32,
        a: u32,
    ) -> u32 {
        specialize::<H, WIDTH, MATRIX, LONG, SPECIAL, DefaultCache>(t, a)
    }
    pub fn specialize<
        const H: u32,
        const WIDTH: u32,
        const MATRIX: bool,
        const LONG: bool,
        const SPECIAL: bool,
        C: Cache,
    >(
        t: u32,
        a: u32,
    ) -> u32 {
        if WIDTH != 1 {
            return core_run::<H, WIDTH, MATRIX, LONG, SPECIAL, C>(t, a);
        }
        if H == 0 && a != 0 {
            counter(0x1b500).swap(0);
            counter(0x1b540).swap(0);
            join();
            if !SPECIAL {
                let layers = if !LONG && a >> 30 & 1 != 0 {
                    0
                } else if !matches!(WIDTH, 2 | 3)
                    && !LONG
                    && a >> 25 & 1 != 0
                    && (matches!(WIDTH, 0 | 513) || a >> 26 & 1 != 0)
                {
                    1
                } else {
                    52
                };
                stream::<MATRIX>(t, layers, a >> 27 & 1 != 0);
            }
            join();
            return counter(0x1b580).load();
        }
        if H == 1 && a == 0 {
            return t;
        }
        if H == 1 {
            core_run::<0, WIDTH, MATRIX, LONG, SPECIAL, C>(t, a)
        } else {
            core_run::<H, WIDTH, MATRIX, LONG, SPECIAL, C>(t, a)
        }
    }
    fn core_run<
        const H: u32,
        const WIDTH: u32,
        const MATRIX: bool,
        const LONG: bool,
        const SPECIAL: bool,
        C: Cache,
    >(
        t: u32,
        a: u32,
    ) -> u32 {
        let h = H;
        // Initialize all workers on Card load. On a wide launch the first
        // pack may belong to RMSNorm or X, before GEMM configures PACR.
        if H == 2 && (WIDTH == 512 || (WIDTH == 1 && a == 0)) {
            hw_nvfp4::init_packer();
        }
        // The startup launch reserves the image and clears the persistent
        // mesh and in-tile barriers before any worker can enter them.
        if a == 0 {
            if h == 0 {
                unsafe {
                    for i in 0..9 {
                        ((0x1c000 + i * 64) as *mut u32).write_volatile(0);
                    }
                    for i in 0..4 {
                        ((0x1d000 + i * 64) as *mut u32).write_volatile(0);
                    }
                }
            }
            return t;
        }
        let mut serial = 0;
        // Return the same timing slots as Prefill. NCRISC hands off projection
        // cycles to BRISC and returns attention cycles (or tile 119's token).
        let mut attention_time = 0;
        if WIDTH == 1 {
            join()
        }
        let mut team = Team::<WIDTH> { t, h, epoch: 0 };
        let is_prefill = WIDTH != 1;
        let big = WIDTH >= 512;

        let layer = if WIDTH == 512 && SPECIAL {
            (a >> 19) & 63
        } else {
            0
        };
        let (bank, addr) = long_x((a >> 9) & 63);
        let b = if WIDTH == 513 {
            512
        } else if matches!(WIDTH, 2 | 3) {
            if SPECIAL {
                a >> 18 & 31
            } else {
                if WIDTH == 3 && a >> 31 != 0 {
                    a >> 18 & 127
                } else if a & (16 << 18) != 0 {
                    16
                } else {
                    8
                }
            }
        } else if WIDTH == 0 {
            ((a >> 18) & 127) + ((a >> 28 & 1) << 7)
        } else {
            WIDTH
        };
        let head_only = WIDTH == 3 || !LONG && !is_prefill && a >> 30 & 1 != 0;
        let pos = if C::MILLION {
            unpack_1m(a).0
        } else {
            a & 0x3ffff
        };
        let layers = if layer != 0 {
            layer
        } else if head_only {
            0
        } else if !matches!(WIDTH, 2 | 3)
            && !LONG
            && a >> 25 & 1 != 0
            && (matches!(WIDTH, 0 | 513) || a >> 26 & 1 != 0)
        {
            1
        } else {
            52
        };
        let trace = !matches!(WIDTH, 2 | 3) && !big && !LONG && a >> 26 & 1 != 0;
        let logits = a >> 27 & 1 != 0;
        let mut total = 0u32;
        // At 1M one layer fits u32 but all 52 attention times may
        // exceed it. Count only those carries that can reach the host.
        let extended = C::MILLION && matches!(WIDTH, 128 | 512);
        let mut total_hi = 0u32;
        if SPECIAL && WIDTH == 1 {
            flash_decode::<H, WIDTH, C>(
                &mut team,
                if C::MILLION {
                    unpack_1m(a).1
                } else {
                    a >> 18 & 63
                },
                pos,
                true,
                1 + (a >> 29 & 1),
            );
        } else {
            if h == 0 {
                if WIDTH == 2 {
                    if t < b {
                        io(t, 0x1c800, INPUT + b * HIDDEN + t * 512, 512, false)
                    }
                } else if WIDTH != 3 {
                    access::<WIDTH>(t, att::DIV as u32, META + 64, 256, false);
                }
                unsafe {
                    if SPECIAL && matches!(WIDTH, 2 | 3) {
                        for j in 0..26 * 512 {
                            ((0xd4000 + j / 512 * 0x5000 + j % 512 * 4) as *mut u32)
                                .write_volatile(0x80808080)
                        }
                    } else if is_prefill {
                        for base in [0x10000, 0x15000] {
                            for j in 0..512 {
                                ((base + j * 4) as *mut u32).write_volatile(0x80808080)
                            }
                        }
                    }
                }
            }
            let width = if is_prefill && MATRIX { 120 } else { 64 };
            let owners = if t < width {
                (b + width - 1 - t) / width
            } else {
                0
            };
            for slot in 0..owners {
                let r = R + slot * 0x8000;
                if h == 0 && layer != 0 {
                    stream_io(
                        t,
                        bank,
                        addr + (t + slot * width) * HIDDEN,
                        r,
                        HIDDEN,
                        false,
                    )
                } else if h == 0 {
                    access::<WIDTH>(
                        t,
                        r,
                        (if big { WIDE_INPUT } else { INPUT })
                            + (t + slot * width
                                + if WIDTH == 3 && !SPECIAL && a >> 31 != 0 {
                                    a & 63
                                } else {
                                    0
                                })
                                * HIDDEN,
                        HIDDEN,
                        false,
                    );
                }
                local_gate::<WIDTH>().wait();
                if h == 4 && !head_only && layer <= 1 {
                    if WIDTH == 2 {
                        small_norm(r, 6656)
                    } else {
                        ops::norm(data(r, 6656), &[], Norm::Scaleless);
                    }
                }
            }
            team.sync();
            if !is_prefill && !head_only {
                if h == 4 {
                    angles(pos, att::DIV as u32);
                }
                if h == 0 && t == 0 {
                    broadcast(R, HIDDEN)
                }
                team.sync();
            }
            for l in layer.saturating_sub(1)..layers {
                // Bit 25 alone requests the five post-residual DFlash taps.
                let tap = !matches!(WIDTH, 0 | 2 | 3 | 513)
                    && a >> 25 & 3 == 1
                    && matches!(l, 1 | 13 | 25 | 37 | 49);
                let mut start = if h == 2 { clock() } else { 0 };
                if h == 0 {
                    access::<WIDTH>(t, S, META + 512 + l * 64, 64, false);
                }
                local_gate::<WIDTH>().wait();
                for p in 0..4 {
                    let (rows, k) = shape(p << 26);
                    if WIDTH == 2 && p % 2 == 0 {
                        batch_element::<H, WIDTH, SPECIAL>(&mut team, b, l * 4 + p, false)
                    } else if !is_prefill && (p == 0 || p == 2) {
                        parallel_norm::<H, WIDTH>(&mut team, l * 4 + p, false, false)
                    } else if p == 0 || p == 2 {
                        for slot in 0..owners {
                            norm::<H, WIDTH>(
                                t,
                                l * 4 + p,
                                Norm::Centered,
                                (if big { 0x90000 } else { Y }) + slot * 0x28000,
                                R + slot * 0x8000,
                            );
                        }
                    }
                    if b > 1 {
                        team.sync();
                    }
                    if h == 2 {
                        total += clock().wrapping_sub(start);
                    }
                    start = if h == 3 { clock() } else { 0 };
                    if SPECIAL && WIDTH == 2 {
                        fused_x::<H, WIDTH>(&mut team, b, k)
                    } else if !is_prefill {
                        team.publish(0x90000, k * 4)
                    } else if !(MATRIX && b >= 256) || p != 3 {
                        stage_x::<H, MATRIX, WIDTH>(&mut team, b, k / 512)
                    }
                    if h == 3 {
                        total += clock().wrapping_sub(start);
                    }
                    start = if h == 0 { clock() } else { 0 };
                    let arg = k / 512 | (rows / 512) << 6 | p << 22;
                    if SPECIAL && WIDTH == 2 {
                        fused::<H, WIDTH>(&mut team, b, l, p, false)
                    } else if !is_prefill {
                        direct::<H>(t, arg, &mut serial)
                    } else {
                        let mc = if WIDTH == 513 {
                            v2::project::<H, WIDTH, SPECIAL>(
                                &mut team,
                                l,
                                p,
                                if a & (1 << 18) != 0 && p < 2 {
                                    2
                                } else {
                                    projection_phases(a, l, p)
                                },
                            );
                            0
                        } else {
                            prefill::<H, MATRIX, WIDTH, SPECIAL>(
                                &mut team,
                                b,
                                k / 512,
                                rows / 512,
                                weights(l, p),
                                if WIDTH == 2 {
                                    if b == 16 { 2 } else { 3 }
                                } else if MATRIX && !C::MILLION && a & (1 << 18) != 0 && p < 2 {
                                    2
                                } else {
                                    projection_phases(a, l, p)
                                },
                                WIDTH == 2 || MATRIX && !C::MILLION && a & (1 << 18) != 0,
                            )
                        };
                        if H == 3 {
                            total += mc
                        } else if H == 0 {
                            start += mc
                        }
                    }
                    team.sync();
                    if h == 0 {
                        total += clock().wrapping_sub(start);
                    }
                    start = if h == 2 { clock() } else { 0 };
                    if WIDTH == 2 && SPECIAL && h == 4 {
                        merge_fused(t, b, p, k / 512, rows / 512)
                    }
                    if WIDTH != 2 && is_prefill && h == 0 && owners > 0 && (p == 1 || p == 3) {
                        access::<WIDTH>(t, W, META + 0x10000 + (l * 4 + p) * HIDDEN, HIDDEN, false);
                    }
                    if !is_prefill
                        && h == 4
                        && ((p == 0 && t < 17) || (p % 2 == 1 && t < 26) || (p == 2 && t < 104))
                    {
                        merge(t, p, k / 512, rows / 512)
                    }
                    if WIDTH == 2 && p != 0 {
                        batch_element::<H, WIDTH, SPECIAL>(&mut team, b, l * 4 + p, p == 2)
                    } else if !is_prefill && p == 0 {
                        if h == 4 && t < 17 {
                            let s = data(S, 8);
                            let a = Y + t * 2048;
                            if t == 8 {
                                scale(a, 256, s[1]);
                                scale(a + 1024, 256, s[2]);
                            } else {
                                scale(a, 512, s[if t < 8 { 0 } else { 3 }]);
                            }
                        }
                    } else if !is_prefill && p % 2 == 1 {
                        parallel_norm::<H, WIDTH>(
                            &mut team,
                            l * 4 + p,
                            true,
                            (trace && (l == 28 || l == 35))
                                || p == 3 && (trace || tap || l + 1 == layers),
                        )
                    } else if !is_prefill && p == 2 {
                        // Each owner receives three gate and three matching up strips.
                        if t < 104 {
                            if h == 4 {
                                let s = data(S, 8);
                                scale(Y, 192, s[5]);
                                scale(Y + 768, 192, s[6]);
                                ops::swiglu(data(Y, 192), data(Y + 768, 192));
                                encode(Y, 192);
                            }
                            local_gate::<WIDTH>().wait();
                            if h == 0 {
                                for j in 0..3 {
                                    send(t, Y + j * 256, 0, 0x90000 + (t + j * 104) * 256, 256);
                                }
                            }
                        }
                    } else if !(MATRIX && b >= 256) || p != 2 {
                        for slot in 0..owners {
                            let ybase = (if big { 0x90000 } else { Y }) + slot * 0x28000;
                            if h == 4 {
                                let s = data(S, 8);
                                if p == 0 {
                                    let mut off = ybase;
                                    for i in 0..4 {
                                        let n = if i == 0 || i == 3 { 4096 } else { 256 };
                                        scale(off, n, s[i]);
                                        off += n * 4;
                                    }
                                } else if p == 2 {
                                    let n = 19968;
                                    scale(ybase, n, s[5]);
                                    scale(ybase + 79872, n, s[6]);
                                    ops::swiglu(data(ybase, n), data(ybase + 79872, n));
                                } else {
                                    scale(ybase, 6656, s[if p == 1 { 4 } else { 7 }]);
                                }
                            }
                            local_gate::<WIDTH>().wait();
                            if p == 1 || p == 3 {
                                norm::<H, WIDTH>(
                                    t,
                                    l * 4 + p,
                                    Norm::Post,
                                    ybase,
                                    R + slot * 0x8000,
                                );
                            }
                        }
                    }
                    // Post-norm residuals remain local until trace or head gather.
                    if is_prefill || (p == 3 && (trace || tap || l + 1 == layers)) {
                        team.sync()
                    } else {
                        local_gate::<WIDTH>().wait();
                    }
                    if trace && (l == 28 || l == 35) && p == 1 {
                        if h == 0 {
                            for slot in 0..owners {
                                access::<WIDTH>(
                                    t,
                                    R + slot * 0x8000,
                                    TRACE
                                        + ((52 + (l == 35) as u32) * TRACE_ROWS + t + slot * width)
                                            * HIDDEN,
                                    HIDDEN,
                                    true,
                                );
                            }
                        }
                        team.sync();
                    }
                    if p == 0 {
                        if h == 2 {
                            total += clock().wrapping_sub(start);
                        }
                        start = if h == is_prefill as u32 { clock() } else { 0 };
                        if matches!(WIDTH, 2 | 3) {
                            independent::<H, WIDTH>(&mut team, b, l, pos)
                        } else if MATRIX && !is_prefill {
                            flash_decode::<H, WIDTH, C>(&mut team, l, pos, false, ATTENTION_PHASES)
                        } else if MATRIX {
                            // Avoid a final 64-token wave and its three-way KV merge.
                            let wave = if WIDTH == 256 { 128 } else { 192 };
                            for offset in (0..b).step_by(wave) {
                                flash::<H, WIDTH, C>(
                                    &mut team,
                                    (b - offset).min(wave as u32),
                                    pos,
                                    l,
                                    offset / 64,
                                    big,
                                );
                            }
                        } else if !is_prefill {
                            decode_attention::<H, WIDTH, LONG>(&mut team, pos, l)
                        } else {
                            for slot in 0..b.div_ceil(64) {
                                let n = (b - slot * 64).min(64);
                                attention::<H, WIDTH>(
                                    &mut team,
                                    n,
                                    (pos + slot * 64) | l << 18 | n << 24,
                                    (if big { 0x90000 } else { Y }) + slot * 0x28000,
                                );
                            }
                        }
                        if h == is_prefill as u32 {
                            let dt = clock().wrapping_sub(start);
                            if extended {
                                let (sum, carry) = total.overflowing_add(dt);
                                total = sum;
                                total_hi += u32::from(carry);
                            } else if is_prefill {
                                total += dt
                            } else {
                                attention_time += dt
                            }
                        }
                        start = if h == 2 { clock() } else { 0 };
                    }
                }
                if (trace || tap) && h == 0 {
                    for slot in 0..owners {
                        access::<WIDTH>(
                            t,
                            R + slot * 0x8000,
                            TRACE
                                + ((if tap { l / 12 * 512 } else { l * TRACE_ROWS })
                                    + t
                                    + slot * width)
                                    * HIDDEN,
                            HIDDEN,
                            true,
                        );
                    }
                }
                if trace || tap {
                    team.sync();
                }
                if h == 2 {
                    total += clock().wrapping_sub(start);
                }
            }
            if layer != 0 && layer < 52 && H == 0 {
                for slot in 0..owners {
                    stream_io(
                        t,
                        bank,
                        addr + (t + slot * width) * HIDDEN,
                        R + slot * 0x8000,
                        HIDDEN,
                        true,
                    )
                }
            }
            if WIDTH == 2 && H == 0 && t < b {
                io(t, R, INPUT + t * HIDDEN, HIDDEN, true)
            }
            if WIDTH == 3 {
                let start = clock();
                let token = batch_head::<H, WIDTH, SPECIAL>(&mut team, b, a);
                if H == 4 {
                    total += clock().wrapping_sub(start)
                }
                if H == 1 && t > 0 {
                    total = token
                }
            }
            if !matches!(WIDTH, 2 | 3) && is_prefill && logits && h == 0 && t == (b - 1) % width {
                access::<WIDTH>(t, R + (b - 1) / width * 0x8000, INPUT, HIDDEN, true)
            }
            // Decode owns 0x1b580 only at WIDTH=1. On resident million
            // prefill the final barrier passes the high word from NCRISC
            // to TRISC2. The separate head launch has its own timing.
            if extended && h == 1 {
                counter(0x1b580).swap(total_hi);
            }
            if !is_prefill && logits {
                let start = if h == 4 { clock() } else { 0 };
                if t == (b - 1) % 64 {
                    norm::<H, WIDTH>(t, 208, Norm::Direct, Y, R + (b - 1) / 64 * 0x8000);
                    if h == 0 && t != 0 {
                        send(t, Y, 0, Y, HIDDEN);
                    }
                }
                team.sync();
                distribute_head::<H, WIDTH>(&mut team);
                let arg = 13 | ((3157 + 7 - t % 8) / 8) << 6 | 4 << 22;
                let greedy = a >> 31 != 0;
                direct::<H>(
                    t,
                    arg | (a & (1 << 31)) | ((a & (1 << 29)) << 1),
                    &mut serial,
                );
                team.sync();
                if greedy {
                    // Row leaders, then the last column. Keep tile zero's timing slots.
                    if h == 0 && t % 12 == 11 {
                        candidate(t, 119, 12 + t / 12, reduce(0xd0000, 12))
                    }
                    team.sync();
                    if h == 0 && t == 119 {
                        attention_time = reduce(0xd0000 + 12 * 64, 10).1;
                    }
                } else {
                    // Split the contiguous logits across 120 workers.
                    let first = t * 27 * 64;
                    if first < 202048 {
                        let n = (202048 - first).min(27 * 64);
                        if h == 0 {
                            access::<WIDTH>(t, S, META, 64, false);
                            access::<WIDTH>(t, Y, LOGITS + first * 4, n * 4, false);
                        }
                        local_gate::<WIDTH>().wait();
                        if h == 4 {
                            scale(Y, n, data(S, 1)[0]);
                            ops::softcap_logits(data(Y, n));
                        }
                        local_gate::<WIDTH>().wait();
                        if h == 0 {
                            access::<WIDTH>(t, Y, LOGITS + first * 4, n * 4, true);
                        }
                    }
                }
                if h == 4 {
                    total += clock().wrapping_sub(start);
                }
            }
        }
        team.sync();
        if h == 0 {
            unsafe {
                for i in 0..9 {
                    ((0x1c000 + i * 64) as *mut u32).write_volatile(0);
                }
            }
        }
        if extended && h == 4 {
            return counter(0x1b580).load();
        }
        if WIDTH == 1 {
            if H == 0 {
                counter(0x1b580).swap(total);
            }
            join();
            if H == 0 {
                return attention_time;
            }
        }
        total
    }
}
