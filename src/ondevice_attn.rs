use super::{
    ondevice_ops::{Norm, add, div, dot, exp, gate_output, less, madd, mul, norm, sub},
    schedule::cache_base,
};
// 4x8 mesh. Each rank owns one Q and gate. Rank zero also owns K0,K1,V0,V1.
// Load the position-independent 64 RoPE divisors once per tile. Zero CTRL
// (576 B) before each standalone launch. Argument = layer<<18 | position.
pub const Q: usize = 0x20000;
pub const G: usize = 0x21000;
pub const KV: usize = 0x22000;
pub const DIV: usize = 0x26500;
pub const OUT: usize = 0x24000;
pub const BLOCK: usize = 0x70000;
pub const CTRL: u32 = 0x145000;
#[cfg(not(target_arch = "riscv32"))]
pub fn divisors() -> [f32; 64] {
    std::array::from_fn(|i| 500000f32.powf(i as f32 / 64.))
}
pub fn address(layer: u32, p: u32) -> (u32, u32) {
    let s = if layer % 4 == 3 { p } else { p % 2048 };
    (
        s / 32 % 8,
        cache_base(layer) + (s / 256 * 32 + s % 32) * 2048,
    )
}
// Cody-Waite reduction for nonnegative angles up to 262143. The
// fused subtraction preserves the low bits even near a quadrant.
pub(crate) fn sincos(x: f32) -> (f32, f32) {
    let rounded = add(mul(x, core::f32::consts::FRAC_2_PI), 12582912.);
    let k = sub(rounded, 12582912.);
    let r = madd(k, 4.371139e-8, madd(-k, core::f32::consts::FRAC_PI_2, x));
    let z = mul(-r, r);
    let mut s = 1. / 362880.;
    let mut c = 1. / 40320.;
    for (a, b) in [
        (1. / 5040., 1. / 720.),
        (1. / 120., 1. / 24.),
        (1. / 6., 0.5),
        (1., 1.),
    ] {
        s = madd(z, s, a);
        c = madd(z, c, b);
    }
    let s = mul(s, r);
    match rounded.to_bits() & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}
pub fn head(x: &mut [f32], layer: u32, p: u32, scale: f32, divisors: &[f32]) {
    norm(x, &[], Norm::Scaleless);
    for a in x.iter_mut() {
        *a = mul(*a, scale)
    }
    if layer % 4 != 3 {
        for j in 0..64 {
            let (s, c) = sincos(div(p as f32, divisors[j]));
            let (a, b) = (x[j], x[j + 64]);
            x[j] = sub(mul(a, c), mul(b, s));
            x[j + 64] = add(mul(b, c), mul(a, s));
        }
    }
}
fn update(acc: &mut [f32], v: &[f32], a: f32, b: f32) {
    assert!(acc.len() == 128);
    assert!(v.len() == 128);
    #[cfg(not(target_arch = "riscv32"))]
    for (x, y) in acc.iter_mut().zip(v) {
        *x = y.mul_add(b, *x * a)
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        crate::user::ondevice_ops::rvv::update_128(acc, v, a, b);
    }
}
pub struct Online<'a> {
    pub(crate) m: f32,
    pub(crate) l: f32,
    acc: &'a mut [f32],
}
impl<'a> Online<'a> {
    pub fn new(acc: &'a mut [f32]) -> Self {
        acc.fill(0.);
        Self {
            m: f32::NEG_INFINITY,
            l: 0.,
            acc,
        }
    }
    #[cfg(target_arch = "riscv32")]
    pub fn push_draft(&mut self, q: &[f32], k: &[f32], v: &[f32]) {
        let score = mul(dot(q, k), core::f32::consts::FRAC_1_SQRT_2 / 8.);
        let exp = super::ondevice_ops::attention_exp::<true>;
        let (a, b) = if less(self.m, score) {
            let a = exp(sub(self.m, score));
            self.m = score;
            (a, 1.)
        } else {
            (1., exp(sub(score, self.m)))
        };
        self.l = madd(self.l, a, b);
        update(self.acc, v, a, b)
    }
    pub fn push(&mut self, q: &[f32], k: &[f32], v: &[f32]) {
        let score = {
            // One correction recovers the division rounding for sqrt(128).
            let d = dot(q, k);
            let inv = core::f32::consts::FRAC_1_SQRT_2 / 8.;
            let approx = mul(d, inv);
            madd(
                inv,
                madd(-approx, 8. * core::f32::consts::SQRT_2, d),
                approx,
            )
        };
        let (a, b) = if less(self.m, score) {
            let a = exp(sub(self.m, score));
            self.m = score;
            (a, 1.)
        } else {
            (1., exp(sub(score, self.m)))
        };
        self.l = madd(self.l, a, b);
        update(self.acc, v, a, b)
    }
    pub fn merge(&mut self, values: &[f32], stats: &[f32]) {
        let m = if less(self.m, stats[0]) {
            stats[0]
        } else {
            self.m
        };
        let a = exp(sub(self.m, m));
        let b = exp(sub(stats[0], m));
        self.l = madd(self.l, a, mul(stats[1], b));
        self.m = m;
        update(self.acc, values, a, b);
    }
    pub fn finish(self, g: &[f32]) {
        gate_output(self.acc, g, self.l)
    }
}
// Prefill uses token-major arrays per tile. KV has [K0,K1,V0,V1]
// per token on tile 0. DIV, CTRL and the two 16 KiB blocks are shared
// with the decode ABI. Bits 24..30 hold batch (zero selects decode).
pub const PREFILL_Q: usize = 0x30000;
pub const PREFILL_G: usize = 0x38000;
pub const PREFILL_OUT: usize = 0x40000;
pub const PREFILL_KV: usize = 0x48000;
pub const STATS: usize = 0x68000;
/// Launch gqa_image() with this argument on the same mesh as decode.
/// Use PREFILL_Q/G/OUT on each tile and PREFILL_KV on the root. Reserve
/// 512 bytes at STATS per tile and clear 576 bytes at CTRL before launch.
pub fn prefill_arg(layer: u32, start: u32, batch: u32) -> u32 {
    assert!(layer < 52 && (1..=64).contains(&batch) && start <= 262144 - batch);
    batch << 24 | layer << 18 | start
}
fn first(layer: u32, p: u32) -> u32 {
    if layer % 4 == 3 {
        0
    } else {
        (p + 1).saturating_sub(2048)
    }
}
// Never cross a bank stripe, ring wrap, or the old/new boundary.
#[cfg(any(target_arch = "riscv32", test))]
fn blocks(start: u32, end: u32) -> impl Iterator<Item = (u32, u32)> {
    let mut i = start;
    core::iter::from_fn(move || {
        if i >= end {
            return None;
        }
        let n = (8 - i % 8).min(end - i);
        i += n;
        Some((i - n, n))
    })
}
#[cfg(any(target_arch = "riscv32", test))]
fn history(layer: u32, start: u32, end: u32) -> impl Iterator<Item = (u32, u32)> {
    blocks(first(layer, start), start).chain(blocks(start, end))
}
impl Online<'_> {
    pub fn push_block(&mut self, q: &[f32], layer: u32, p: u32, h: u32, base: u32, data: &[f32]) {
        let off = (h / 16 * 128) as usize;
        let lo = first(layer, p).saturating_sub(base) as usize;
        let hi = (p + 1).saturating_sub(base) as usize;
        for token in data.as_chunks::<512>().0.iter().take(hi).skip(lo) {
            self.push(q, &token[off..off + 128], &token[256 + off..384 + off])
        }
    }
}

#[cfg(target_arch = "riscv32")]
mod stream {
    use super::super::{ondevice_ops::buf, tt};
    use super::*;
    use tt::{
        Dram, Local, Mesh,
        Noc::{One, Zero},
        Peer, Semaphore,
    };
    fn slot(i: u32) -> Local {
        Local::new(CTRL + 64 * i, 64).ok().unwrap()
    }
    fn sem(i: u32) -> Semaphore {
        unsafe { Semaphore::new(slot(i)).ok().unwrap() }
    }
    fn sync() -> tt::Barrier {
        tt::Barrier::new(sem(5), sem(6), 2).ok().unwrap()
    }
    fn dram(p: u32, layer: u32, n: u32) -> Dram {
        let (bank, addr) = address(layer, p);
        Dram::new(bank, addr, n * 2048).ok().unwrap()
    }
    struct Job {
        layer: u32,
        start: u32,
        end: u32,
        h: u32,
        q: usize,
        g: usize,
        out: usize,
        kv: usize,
    }
    impl Job {
        fn new(t: u32, arg: u32) -> Option<Self> {
            let h = if arg >> 31 != 0 {
                Mesh::new(0, 8, 12)
            } else {
                Mesh::new(0, 4, 8)
            }
            .ok()
            .unwrap()
            .rank(t)
            .ok()?;
            let start = arg & 0x3ffff;
            let layer = (arg >> 18) & 63;
            let batch = (arg >> 24) & 127;
            let end = start + batch.max(1);
            assert!(layer < 52 && batch <= 64 && end <= 262144);
            let (q, g, out, kv) = if batch == 0 {
                (Q, G, OUT, KV)
            } else {
                (PREFILL_Q, PREFILL_G, PREFILL_OUT, PREFILL_KV)
            };
            Some(Self {
                layer,
                start,
                end,
                h,
                q,
                g,
                out,
                kv,
            })
        }
        fn history(&self) -> impl Iterator<Item = (u32, u32)> {
            history(self.layer, self.start, self.end)
        }
    }
    fn block(epoch: usize) -> usize {
        BLOCK + (epoch & 1) * 16384
    }

    // CTRL slots 0 and 1 count released buffers and leader rendezvous.
    // Slot 2 receives atomic replies. Slots 7 and 8 carry the ready epoch.
    pub unsafe fn dma(t: u32, arg: u32) -> u32 {
        let Some(j) = Job::new(t, arg) else { return 0 };
        // Three groups share one sender and one KV stream on the first eight rows.
        let wide = arg >> 31 != 0;
        let mesh = if wide {
            Mesh::new(0, 8, 12)
        } else {
            Mesh::new(j.h / 16 * 24, 2, 8)
        }
        .ok()
        .unwrap();
        let leader = mesh.first() == t;
        let b = sync();
        b.wait();
        unsafe {
            tt::transfers(t, |q| {
                for (epoch, (i, n)) in j.history().enumerate() {
                    if i == j.start && leader {
                        // Both leaders must have fetched the old SWA prefix before
                        // rank zero overwrites ring slots. Publish only completed writes.
                        let other = 24 - mesh.first();
                        let rendezvous = |q: &mut tt::Transfers<'_>, round| {
                            if wide {
                                return;
                            }
                            q.notify(One, Peer::new(other, slot(1)).ok().unwrap(), slot(2))
                                .ok()
                                .unwrap();
                            sem(1).wait(round);
                        };
                        rendezvous(q, 1);
                        if j.h == 0 {
                            for (p, count) in blocks(j.start, j.end) {
                                let src =
                                    Local::new(j.kv as u32 + (p - j.start) * 2048, count * 2048)
                                        .ok()
                                        .unwrap();
                                let w = q.write(One, src, dram(p, j.layer, count)).ok().unwrap();
                                q.wait(w).ok().unwrap();
                            }
                        }
                        rendezvous(q, 2);
                    }
                    let seq = epoch as u32 + 1;
                    if leader {
                        let dst = Local::new(block(epoch) as u32, n * 2048).ok().unwrap();
                        let r = q.read(Zero, dram(i, j.layer, n), dst).ok().unwrap();
                        q.wait(r).ok().unwrap();
                        // Each follower acknowledges after its local consumer has
                        // released this parity. A fast leader cannot lap a slow tile.
                        sem(0).wait(seq * (mesh.size() - 1));
                        q.multicast(One, dst, mesh, dst, false, tt::Axis::X)
                            .ok()
                            .unwrap();
                        q.local(slot(7)).ok().unwrap().words()[0] = seq;
                        q.multicast(One, slot(7), mesh, slot(8), false, tt::Axis::X)
                            .ok()
                            .unwrap();
                    } else {
                        q.notify(One, Peer::new(mesh.first(), slot(0)).ok().unwrap(), slot(2))
                            .ok()
                            .unwrap();
                        while ((CTRL + 8 * 64) as *const u32).read_volatile() != seq {
                            core::hint::spin_loop()
                        }
                        crate::tt_bare::fence();
                    }
                    b.wait();
                }
                b.wait();
            });
        }
        j.h
    }
    pub unsafe fn compute(t: u32, arg: u32) -> u32 {
        let Some(j) = Job::new(t, arg) else { return 0 };
        let b = sync();
        unsafe {
            let owns = |i: usize| arg >> 31 == 0 || i as u32 % 3 == j.h / 32;
            let d = buf(DIV, 64);
            let len = (j.end - j.start) as usize * 128;
            let queries = buf(j.q, len);
            for (p, q) in (j.start..j.end).zip(queries.chunks_exact_mut(128)) {
                if owns((p - j.start) as usize) {
                    head(q, j.layer, p, 3.87, d);
                }
                if j.h == 0 && arg >> 31 == 0 {
                    for k in buf(j.kv + (p - j.start) as usize * 2048, 256).chunks_exact_mut(128) {
                        head(k, j.layer, p, 1., d)
                    }
                }
            }
            // Store per-query maxima and denominators in L1, off the hart stack.
            let stats = buf(STATS, len / 64);
            let out = buf(j.out, len);
            out.fill(0.);
            for pair in stats.chunks_exact_mut(2) {
                pair.copy_from_slice(&[f32::NEG_INFINITY, 0.])
            }
            b.wait();
            for (epoch, (base, n)) in j.history().enumerate() {
                b.wait();
                let data = buf(block(epoch), n as usize * 512);
                for (i, (q, acc)) in queries
                    .chunks_exact(128)
                    .zip(out.chunks_exact_mut(128))
                    .enumerate()
                {
                    if !owns(i) {
                        continue;
                    }
                    let mut s = Online {
                        m: stats[2 * i],
                        l: stats[2 * i + 1],
                        acc,
                    };
                    s.push_block(q, j.layer, j.start + i as u32, j.h % 32, base, data);
                    stats[2 * i] = s.m;
                    stats[2 * i + 1] = s.l;
                }
            }
            for (i, (acc, g)) in out
                .chunks_exact_mut(128)
                .zip(buf(j.g, len).chunks_exact(128))
                .enumerate()
            {
                if owns(i) {
                    gate_output(acc, g, stats[2 * i + 1])
                }
            }
            b.wait();
        }
        j.h
    }
}
#[cfg(target_arch = "riscv32")]
pub use stream::{compute, dma};

#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(
    module = "src/ondevice_attn.rs",
    module = "src/ondevice_ops.rs",
    module = "src/schedule.rs"
)]
pub mod gqa {
    #[brisc]
    fn decode(t: u32, arg: u32) -> u32 {
        unsafe { ondevice_attn::dma(t, arg) }
    }
    #[trisc2]
    fn prefill(t: u32, arg: u32) -> u32 {
        unsafe { ondevice_attn::compute(t, arg) }
    }
}
#[test]
fn full_gqa() {
    use crate::cpu_ref::*;
    let wave = |i: usize| ((i * 43 % 157) as f32 - 78.) / 64.;
    let vec_at = |n: usize, start: usize| (start..start + n).map(wave).collect::<Vec<_>>();
    for layer in [0, 2, 3, 48] {
        for p in [0usize, 2055, 262143] {
            let len = if layer == 3 { p + 1 } else { (p + 1).min(2048) };
            let mut q = vec_at(4096, 3);
            let g = vec_at(4096, 7);
            let mut rq = q.clone();
            reference_heads(&mut rq, p, layer % 4 != 3, 3.87);
            for a in q.as_chunks_mut::<128>().0 {
                head(a, layer, p as u32, 3.87, &divisors())
            }
            assert!(compare(&q, &rq).0 < 1e-5);
            let mut cache = Cache::new();
            let mut actual = Cache::new();
            let div = divisors();
            let mut used = std::collections::HashSet::new();
            for i in p + 1 - len..=p {
                let mut k = vec_at(256, i * 256);
                let mut keys = k.clone();
                for h in keys.as_chunks_mut::<128>().0 {
                    head(h, layer, i as u32, 1., &div)
                }
                // Decouple values from the short-period key wave over long histories.
                let v: Vec<_> = (0..256)
                    .map(|j| {
                        let a = ((i * 256 + j) as u32).wrapping_mul(0x9e3779b9);
                        let b = (a ^ (a >> 16)).wrapping_mul(0x85ebca6b);
                        (b as i32 as f32) / 2147483648.
                    })
                    .collect();
                reference_heads(&mut k, i, layer % 4 != 3, 1.);
                if layer % 4 == 3 {
                    // NoPE heads agree bitwise. Share the 512 MiB cache.
                    assert_eq!(keys, k);
                } else {
                    actual.push_back((keys, v.clone()));
                }
                cache.push_back((k, v));
                assert!(used.insert(address(layer, i as u32)));
            }
            let expected = reference_attention(&cache, &rq, &g);
            let mut y = vec![0.; 4096];
            for (h, out) in y.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                let mut online = Online::new(out);
                let j = h / 16 * 128;
                for (k, v) in if layer % 4 == 3 { &cache } else { &actual } {
                    online.push(&q[h * 128..][..128], &k[j..][..128], &v[j..][..128])
                }
                online.finish(&g[h * 128..][..128]);
            }
            let err = compare(&y, &expected).0;
            assert!(
                y.iter().all(|a| a.is_finite()) && err < 1e-5,
                "{layer} {p}: {err}"
            );
        }
    }
}

#[test]
fn rope_angles() {
    let d = divisors();
    for p in 0..=262143 {
        for &v in &d {
            let angle = p as f32 / v;
            let (s, c) = sincos(div(p as f32, v));
            let (sr, cr) = angle.sin_cos();
            assert!((s - sr).abs().max((c - cr).abs()) < 1e-5, "{p} / {v}");
        }
    }
}

#[test]
fn prefill_gqa() {
    use crate::cpu_ref::*;
    let wave = |seed: usize, n: usize| {
        (seed..seed + n)
            .map(|i| ((i * 43 % 157) as f32 - 78.) / 64.)
            .collect::<Vec<_>>()
    };
    let d = divisors();
    for layer in [2, 3] {
        for start in [0, 2040] {
            let local = layer == 2;
            let mut cache = Cache::new();
            let mut data = Vec::new();
            for p in 0..start + 64 {
                let mut k = wave(p * 256, 256);
                let v = wave(p * 331, 256);
                let mut actual = k.clone();
                for key in actual.as_chunks_mut::<128>().0 {
                    head(key, layer, p as u32, 1., &d)
                }
                data.extend(actual);
                data.extend_from_slice(&v);
                reference_heads(&mut k, p, local, 1.);
                cache.push_back((k, v));
            }
            let mut expected = Vec::new();
            let mut queries = Vec::new();
            let mut gates = Vec::new();
            for p in start..start + 64 {
                let mut q = wave(p * 101 + 3, 4096);
                let g = wave(p * 83 + 7, 4096);
                let mut actual = q.clone();
                for h in actual.as_chunks_mut::<128>().0 {
                    head(h, layer, p as u32, 3.87, &d)
                }
                reference_heads(&mut q, p, local, 3.87);
                let visible = cache
                    .range(first(layer, p as u32) as usize..=p)
                    .cloned()
                    .collect();
                expected.push(reference_attention(&visible, &q, &g));
                queries.push(actual);
                gates.push(g);
            }
            for batch in [1, 5, 32, 64] {
                let start = start as u32;
                let arg = prefill_arg(layer, start, batch);
                assert_eq!(arg >> 24, batch);
                for h in 0..32 {
                    let range = h * 128..h * 128 + 128;
                    let mut output = vec![0.; batch as usize * 128];
                    let mut states: Vec<_> = output
                        .as_chunks_mut::<128>()
                        .0
                        .iter_mut()
                        .map(|out| Online::new(out))
                        .collect();
                    for (base, n) in history(layer, start, start + batch) {
                        let block = &data[base as usize * 512..(base + n) as usize * 512];
                        for (i, s) in states.iter_mut().enumerate() {
                            s.push_block(
                                &queries[i][range.clone()],
                                layer,
                                start + i as u32,
                                h as u32,
                                base,
                                block,
                            );
                        }
                    }
                    for (i, s) in states.into_iter().enumerate() {
                        s.finish(&gates[i][range.clone()])
                    }
                    for (i, out) in output.as_chunks::<128>().0.iter().enumerate() {
                        let err = compare(out, &expected[i][range.clone()]).0;
                        assert!(
                            out.iter().all(|x| x.is_finite()) && err < 1e-5,
                            "layer {layer} start {start} batch {batch} head {h} token {i} error {err}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ring_schedule() {
    use std::collections::HashMap;
    for start in [0, 31, 2040, 2055, 262080] {
        let end = start + 64;
        let mut ring = HashMap::new();
        for p in first(2, start)..start {
            ring.insert(address(2, p), p);
        }
        let mut cursor = first(2, start);
        for (i, n) in history(2, start, end) {
            assert_eq!(i, cursor);
            if i == start {
                for p in start..end {
                    ring.insert(address(2, p), p);
                }
            }
            let (bank, addr) = address(2, i);
            for j in 0..n {
                assert_eq!(ring[&(bank, addr + 2048 * j)], i + j);
            }
            cursor += n;
        }
        assert_eq!(cursor, end);
        for p in first(2, end - 1)..end {
            assert_eq!(ring[&address(2, p)], p);
        }
    }
}

#[test]
fn merge_attention_shards() {
    let q = [0.25; 128];
    let mut all = [0.; 128];
    let mut combined = [0.; 128];
    let mut serial = Online::new(&mut all);
    let mut merged = Online::new(&mut combined);
    for i in 0..3 {
        let mut buf = [0.; 128];
        let mut part = Online::new(&mut buf);
        for j in 0..(43 + i) {
            let key = [(j % 7 + i * 2) as f32 * 0.125; 128];
            let v = [(j % 5) as f32 - 1.; 128];
            serial.push(&q, &key, &v);
            part.push(&q, &key, &v);
        }
        merged.merge(part.acc, &[part.m, part.l]);
    }
    serial.finish(&[1.; 128]);
    merged.finish(&[1.; 128]);
    for (x, y) in all.into_iter().zip(combined) {
        assert!((x - y).abs() < 1e-5);
    }
}
