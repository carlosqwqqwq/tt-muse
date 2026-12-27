//! Shared FP32 and packed prefix tree verification. KV scratch is never addressed as
//! live cache. Four u32 per node carry depth, low/high visibility and padding.
pub const META_TREE: u32 = 0xd6100000;
pub const TREE_KV: u32 = 0xd6200000;
pub const TREE_TAPS: u32 = 0xd6900000;
pub const TREE_OUT: u32 = 0xe5900000;
#[cfg(target_arch = "riscv32")]
use super::{engine::device::*, ondevice_attn as att, ondevice_ops as ops, schedule::*};

#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn tree_head(addr: u32, layer: u32, query: bool) {
    ops::norm(data(addr, 128), &[], ops::Norm::Scaleless);
    if query {
        scale(addr, 128, 3.87);
    }
    if layer % 4 != 3 {
        unsafe { crate::user::ondevice_ops::rvv::rope_rotate(addr, 0x1e500) }
    }
}

#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn attention<const H: u32, const WIDTH: u32>(team: &mut Team<WIDTH>, pos: u32, n: u32, l: u32) {
    let t = team.t;
    let tree = 0x1e000;
    let kv = 0x20000;
    // Split each query across disjoint ranges of heads, keeping the
    // prefix multicast and the order of every online reduction unchanged.
    let parts = 120 / n;
    let part = t / n;
    let first = 32 * part / parts;
    let end = 32 * (part + 1) / parts;
    let owner = t % n;
    // Each worker normalizes the same heads it will consume. The tree
    // depth and hence its RoPE coefficients stay fixed across all layers.
    if H == 0 && t < n {
        for rank in 1..parts {
            let start = 32 * rank / parts;
            let bytes = (32 * (rank + 1) / parts - start) * 512;
            for base in [Y, Y + 18432] {
                let a = base + start * 512;
                send(t, a, t + rank * n, a, bytes);
            }
        }
    }
    team.sync();
    if H == 4 && part < parts {
        for h in first..end {
            tree_head(Y + h * 512, l, true);
        }
        if part == 0 {
            tree_head(Y + 16384, l, false);
            tree_head(Y + 16896, l, false);
        }
    }
    rendezvous();
    if H == 0 && t < n {
        let row = Y + 16384;
        send(t, row, 0, kv + (pos + t) * 2048, 2048);
        io(t, row, TREE_KV + (l * 64 + t) * 2048, 2048, true);
    }
    team.sync();
    if H == 0 && t == 0 {
        let mut p = 0;
        while p < pos {
            let (bank, a) = att::address(l, p);
            let count = (pos - p).min(32);
            stream_io(t, bank, a, kv + p * 2048, count * 2048, false);
            p += count;
        }
        broadcast(kv, (pos + n) * 2048);
    }
    team.sync();
    if H == 4 && part < parts {
        for h in first..end {
            let q = data(Y + h * 512, 128);
            let mut state = att::Online::new(data(0x140000, 128));
            for j in 0..pos + n {
                if j >= pos {
                    let col = j - pos;
                    let mask = unsafe {
                        ((tree + owner * 16 + 4 + col / 32 * 4) as *const u32).read_volatile()
                    };
                    if mask & (1 << (col % 32)) == 0 {
                        continue;
                    }
                }
                let a = kv + j * 2048 + h / 16 * 512;
                state.push(q, data(a, 128), data(a + 1024, 128));
            }
            state.finish(data(Y + 18432 + h * 512, 128));
            q.copy_from_slice(data(0x140000, 128));
        }
    }
    rendezvous();
    if H == 0 && part > 0 && part < parts {
        send(
            t,
            Y + first * 512,
            owner,
            Y + first * 512,
            (end - first) * 512,
        );
    }
    team.sync();
}

#[cfg(target_arch = "riscv32")]
pub fn run<const H: u32, const WIDTH: u32, const FAST: bool, const FORMAT: u32>(
    t: u32,
    a: u32,
) -> u32 {
    use ops::Norm;
    let pos = a & 0xfffff;
    let n = a >> 20 & 127;
    let mut team = Team::<WIDTH> { t, h: H, epoch: 0 };
    if H == 0 {
        io(t, 0x1e000, META_TREE, 1024, false);
    }
    if H == 0 && (FORMAT == 0 || t < n) {
        io(t, 0x1e400, META + 64, 256, false);
    }
    if H == 0 && t < n {
        io(t, R, INPUT + t * HIDDEN, HIDDEN, false);
    }
    if H == 0 {
        for base in [0x10000, 0x15000] {
            for j in 0..512 {
                unsafe {
                    ((base + j * 4) as *mut u32).write_volatile(0x80808080);
                }
            }
        }
    }
    rendezvous();
    if FORMAT == 0 && H == 4 {
        let depth = unsafe { ((0x1e000 + t % n * 16) as *const u32).read_volatile() };
        let table = data(0x1e500, 128);
        for j in 0..64 {
            let (sin, cos) = att::sincos(ops::div((pos + depth) as f32, data(0x1e400, 64)[j]));
            table[j] = sin;
            table[j + 64] = cos;
        }
    }
    if H == 4 && t < n {
        ops::norm(data(R, 6656), &[], Norm::Scaleless);
    }
    team.sync();
    for l in 0..52 {
        if H == 0 {
            io(t, S, META + 512 + l * 64, 64, false);
        }
        rendezvous();
        for p in 0..4 {
            let (rows, k) = shape(p << 26);
            if WIDTH == 2 && p % 2 == 0 {
                batch_element::<H, WIDTH, false>(&mut team, n, l * 4 + p, false);
            } else if p % 2 == 0 && t < n {
                norm::<H, 0>(t, l * 4 + p, Norm::Centered, Y, R);
            }
            team.sync();
            if WIDTH == 2 {
                if p != 3 {
                    stage_x::<H, false, WIDTH>(&mut team, n, k / 512);
                }
            } else {
                stage_x::<H, true, WIDTH>(&mut team, n, k / 512);
            }
            prefill::<H, FAST, WIDTH, true>(
                &mut team,
                n,
                k / 512,
                rows / 512,
                weights(l, p),
                if a >> 29 & 1 != 0 {
                    if p >= 2 { 1 } else { 2 }
                } else if WIDTH == 2 {
                    2
                } else {
                    3
                },
                WIDTH == 2 || a >> 29 & 1 != 0,
            );
            team.sync();
            if WIDTH == 2 && p != 0 {
                if p != 2 {
                    batch_element::<H, WIDTH, false>(&mut team, n, l * 4 + p, false);
                }
                // Post-norm residuals stay distributed until a tap or final output.
                if p == 3 && matches!(l, 1 | 13 | 25 | 37 | 49) {
                    rendezvous();
                    let start = t / n * batch_chunk(n);
                    if H == 0 && t >= n && start < 104 {
                        send(
                            t,
                            R + start * 256,
                            t % n,
                            R + start * 256,
                            (104 - start).min(batch_chunk(n)) * 256,
                        );
                    }
                }
            } else if t < n {
                if H == 0 && p % 2 == 1 {
                    io(
                        t,
                        0x80000,
                        META + 0x10000 + (l * 4 + p) * HIDDEN,
                        HIDDEN,
                        false,
                    );
                }
                if H == 4 {
                    let s = data(S, 8);
                    match p {
                        0 => {
                            scale(Y, 4096, s[0]);
                            scale(Y + 16384, 256, s[1]);
                            scale(Y + 17408, 256, s[2]);
                            scale(Y + 18432, 4096, s[3]);
                        }
                        2 => {
                            scale(Y, 19968, s[5]);
                            scale(Y + 79872, 19968, s[6]);
                            ops::swiglu(data(Y, 19968), data(Y + 79872, 19968));
                        }
                        _ => scale(Y, 6656, s[if p == 1 { 4 } else { 7 }]),
                    }
                }
                rendezvous();
                if p % 2 == 1 {
                    norm::<H, 0>(t, l * 4 + p, Norm::Post, Y, R);
                }
            }
            team.sync();
            if p == 0 {
                if FORMAT == 0 {
                    attention::<H, WIDTH>(&mut team, pos, n, l);
                } else if FORMAT == 1 {
                    packed::<H, WIDTH, DefaultCache>(&mut team, pos, n, l);
                } else {
                    packed::<H, WIDTH, super::kv_bfp4::Million>(&mut team, pos, n, l);
                }
            }
        }
        if H == 0 && t < n && matches!(l, 1 | 13 | 25 | 37 | 49) {
            io(t, R, TREE_TAPS + (l / 12 * 64 + t) * HIDDEN, HIDDEN, true);
        }
    }
    if H == 0 && t < n {
        io(t, R, INPUT + t * HIDDEN, HIDDEN, true);
    }
    team.sync();
    if H == 0 {
        for i in 0..9 {
            unsafe {
                ((0x1c000 + i * 64) as *mut u32).write_volatile(0);
            }
        }
    }
    t
}

// One tile per FC input page and one per target layer. The path contains
// inputs (including the anchor), never the unconsumed bonus prediction.
#[cfg(target_arch = "riscv32")]
pub fn commit<const H: u32>(t: u32, a: u32) -> u32 {
    let pos = a & 0xfffff;
    let count = a >> 20 & 31;
    let format = a >> 28;
    if H == 0 && t < 117 {
        io(t, 0x20000, META_TREE, 64, false);
        for i in 0..count {
            let node = unsafe { ((0x20000 + i * 4) as *const u32).read_volatile() };
            if t < 65 {
                io(
                    t,
                    0x30000 + i * 2048,
                    TREE_TAPS + (t / 13 * 64 + node) * HIDDEN + t % 13 * 2048,
                    2048,
                    false,
                );
            } else if format == 0 || format == 1 && pos + i < 1152 {
                let l = t - 65;
                io(t, 0x30000, TREE_KV + (l * 64 + node) * 2048, 2048, false);
                let (bank, dst) = att::address(l, pos + i);
                stream_io(t, bank, dst, 0x30000, 2048, true);
            }
        }
    }
    if format != 0 && t < 104 {
        append::<H>(t, pos, count, format == 2);
    }
    if t < 65 {
        rendezvous();
        if H == 4 {
            for i in 0..64 {
                unsafe {
                    crate::user::ondevice_ops::rvv::pack_bf16_faces(
                        i < count,
                        0x30000 + i * 2048,
                        0x60000 + i * 32,
                        2048,
                    );
                }
            }
        }
        rendezvous();
        if H == 0 {
            stream_io(t, t % 13 % 8, TREE_OUT + t * 65536, 0x60000, 65536, true);
        }
    }
    t
}
// Packed prefix reduction uses the production 16-query matrix path. Keep
// the tree outside packed panels until the host has selected a path.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn packed<const H: u32, const WIDTH: u32, C: super::engine::Cache>(
    team: &mut Team<WIDTH>,
    pos: u32,
    n: u32,
    l: u32,
) {
    use super::fpu_attn as f;
    let t = team.t;
    let node = t % n;
    let meta = 0x1e000 + node * 16;
    let depth = unsafe { (meta as *const u32).read_volatile() };
    if H == 4 && t < n {
        prepare_qk(Y, l, pos + depth, 0x1e400);
    }
    team.sync();
    if H == 0 {
        for i in 0..4 {
            unsafe {
                ((f::CTRL + i * 64) as *mut u32).write_volatile(0);
            }
        }
        if t < n {
            send(t, Y + 16384, 0, 0x60000 + t * 2048, 2048);
            io(t, Y + 16384, TREE_KV + (l * 64 + t) * 2048, 2048, true);
            if n < 64 {
                send(t, Y + 8192, t + n, Y + 8192, 8192);
                send(t, Y + 18432 + 8192, t + n, Y + 18432 + 8192, 8192);
            }
        }
    }
    team.sync();
    if H == 0 && t == 0 {
        broadcast(0x60000, n * 2048);
    }
    team.sync();
    // Share the newest immutable prefix panels. This suffix is live
    // for every node, including at a sliding-window wrap. Older panels
    // retain the pipelined per-query reader.
    let end = pos.div_ceil(64);
    let count = end.min(TREE_WINDOW);
    let bytes = kv_bytes(C::MILLION, l);
    if H == 0 && t < 2 * count {
        let g = t / count;
        let i = t % count;
        let block = end - count + i;
        let dst = tree_window(g) + i * bytes;
        stream_io(
            t,
            packed_bank(l, g, block),
            kv_address(C::MILLION, l, block),
            dst,
            bytes,
            false,
        );
        if t != 0 {
            send(t, dst, 0, dst, bytes);
        }
    }
    team.sync();
    if H == 0 && t == 0 {
        for g in 0..2 {
            broadcast(tree_window(g), count * bytes);
        }
    }
    team.sync();
    let groups = if n == 64 { 1 } else { 2 };
    if t < n * groups {
        for g in (t / n..2).step_by(groups as usize) {
            let off = g * 8192;
            if H == 0 {
                send(t, Y + off, t, f::Q + off, 8192);
            }
            rendezvous();
            let lo = if l % 4 == 3 {
                0
            } else {
                (pos + depth).saturating_sub(2047) / 64
            };
            let j = f::Job {
                layer: l,
                start: pos - 1,
                tokens: 1,
                first: lo * 64,
                blocks: pos.div_ceil(64) - lo,
                bank: 0,
                address: depth + 1,
                leader: 0,
                rows: 1,
                cols: 1,
                partial: 1,
                shards: 1,
            };
            if H != 1 {
                unsafe {
                    f::decode_inner::<H, false, true, C>(t, j, g, ATTENTION_PHASES);
                }
            }
            if H == 4 {
                for h in 0..16 {
                    let q = data(Y + off + h * 512, 128);
                    let stats = data(f::STATE + h * 12, 3);
                    let mut state = att::Online::new(data(0x140000, 128));
                    state.merge(data(f::OUT + h * 512, 128), stats);
                    for col in 0..n {
                        let mask =
                            unsafe { ((meta + 4 + col / 32 * 4) as *const u32).read_volatile() };
                        if mask & (1 << (col % 32)) != 0 {
                            let a = 0x60000 + col * 2048 + g * 512;
                            state.push(q, data(a, 128), data(a + 1024, 128));
                        }
                    }
                    state.finish(data(Y + 18432 + off + h * 512, 128));
                    q.copy_from_slice(data(0x140000, 128));
                }
            }
            rendezvous();
            if H == 0 && t >= n {
                send(t, Y + off, node, Y + off, 8192);
            }
        }
    }
    team.sync();
}

#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn append<const H: u32>(t: u32, pos: u32, count: u32, million: bool) {
    use super::{fpu_attn as f, kv_bfp4};
    let l = t / 2;
    let g = t % 2;
    let bytes = kv_bytes(million, l);
    // An accepted path can cross one panel boundary. One worker owns
    // every read-modify-write of a layer/head, preserving exponent rebasing.
    for b in pos / 64..=(pos + count - 1) / 64 {
        let bank = packed_bank(l, g, b);
        let addr = kv_address(million, l, b);
        let begin = pos.max(b * 64);
        let end = (pos + count).min(b * 64 + 64);
        let fresh = begin % 64 == 0 && (l % 4 == 3 || begin < 2048);
        if H == 0 {
            if !fresh {
                stream_io(t, bank, addr, 0x70000, bytes, false);
            }
            for p in begin..end {
                let node = unsafe { ((0x20000 + (p - pos) * 4) as *const u32).read_volatile() };
                io(
                    t,
                    0x80000 + (p - begin) * 2048,
                    TREE_KV + (l * 64 + node) * 2048,
                    2048,
                    false,
                );
            }
        }
        rendezvous();
        if H == 4 {
            let buf =
                unsafe { core::slice::from_raw_parts_mut(0x70000 as *mut u8, bytes as usize) };
            if fresh {
                buf.fill(0);
            }
            for p in begin..end {
                let src = 0x80000 + (p - begin) * 2048 + g * 512;
                let k = data(src, 128);
                let v = data(src + 1024, 128);
                if bytes == BLOCK_BFP4 {
                    kv_bfp4::append4(buf, (p % 64) as usize, k, v);
                } else {
                    f::append8(buf, (p % 64) as usize, k, v);
                }
            }
        }
        rendezvous();
        if H == 0 {
            stream_io(t, bank, addr, 0x70000, bytes, true);
        }
    }
}
