//! Resident assistant. All addresses below are per bank. History is striped
//! by KV head, with a separate temporary block for the noncausal queries.
pub const CACHE: u32 = 0xcee00000;
pub const PARAM: u32 = 0xcf900000;
pub const TEMP: u32 = 0xcf800000;
pub const ROW: u32 = 26624;
pub const LAYER: u32 = 10 * ROW + 1024;
pub const MASK: u32 = PARAM + 512 + 2 * ROW + 5 * LAYER;
pub const OUT: u32 = MASK + 2 * ROW;
pub const PENDING: u32 = 0xe5900000;
#[cfg(target_arch = "riscv32")]
use super::{
    dflash_projection as dp, engine::device::*, hw_nvfp4, ondevice_attn as att,
    ondevice_ops as ops, tt,
};
#[cfg(target_arch = "riscv32")]
const TARGET: u32 = 0x80000;
#[cfg(target_arch = "riscv32")]
const Q: u32 = 0x87000;
#[cfg(target_arch = "riscv32")]
const K: u32 = 0x8b000;
#[cfg(target_arch = "riscv32")]
const DYN: u32 = 0x8e000;
#[cfg(target_arch = "riscv32")]
const G: u32 = 0x98000;
#[cfg(target_arch = "riscv32")]
const SUM: u32 = 0x100000;
#[cfg(target_arch = "riscv32")]
const WEIGHT: u32 = 0x108000;
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn copy(dst: u32, src: u32, n: u32) {
    unsafe { crate::tt_bare::trisc2::rvv::copy_f32(src, data(dst, n / 4), n) }
}
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn proj<const H: u32>(
    team: &mut Team<0>,
    rows: u32,
    index: u32,
    part: u32,
    staged: bool,
    native: u32,
) {
    let t = team.t;
    let (panel, k, g) = if index == 0 {
        (part * 169, 13, 13)
    } else {
        let off = 845 + (index - 1) / 7 * 1781;
        let (start, k, g) = match (index - 1) % 7 {
            0 => (0, 13, 8),
            1 => (104, 13, 4), // K and V share the staged rows.
            3 => (156, 8, 13),
            4 => (260, 13, 78), // Up then gate in checkpoint order.
            _ => (1274 + part * 169, 13, 13),
        };
        (off + start, k, g)
    };
    if native != 0 && rows == 16 && index != 0 && index % 7 == 0 {
        // Each of the 13 owners already holds a complete Down slice.
        if H == 0 && t < 13 {
            send(t, G + part * 16384, 0, 0x110000 + t * 16384, 16384);
        }
        team.sync();
    } else if staged {
        if H == 0 && t < 13 {
            stream_io(
                t,
                t % 8,
                PENDING + (part * 13 + t) * 65536,
                0xb0000,
                65536,
                false,
            );
        }
        team.sync();
    } else if native != 0 && index != 0 && rows <= 16 {
        // Compact only the resident matrix inputs. Dynamic convolution
        // and the external FC staging buffer still use 64-row faces.
        stage_x::<H, false, 0>(team, rows, k);
    } else {
        stage_x::<H, true, 0>(team, rows, k);
    }
    // The FC commit buffer and the combined history + draft KV input
    // use 64-row faces. Gather the live halves once, then multicast a
    // single compact X window for all K panels.
    if native != 0 && (rows < 16 || (index == 0 && rows == 16) || (g == 4 && rows > 16 && rows <= 32)) {
        if t < k {
            let bytes = if rows <= 16 { 512 } else { 1024 };
            if H == 4 {
                for face in 0..32 {
                    copy(0x70000 + face * bytes, 0xb0000 + face * 2048, bytes);
                }
            }
            rendezvous();
            if H == 0 {
                let root = if rows <= 16 { 0x110000 } else { 0xd0000 };
                send(t, 0x70000, 0, root + t * bytes * 32, bytes * 32);
            }
        }
        team.sync();
    }
    prefill::<H, true, 0, true>(
        team,
        rows,
        k,
        g,
        dp::BASE + panel * 18432,
        if native == 0 {
            3
        } else if index == 0 && native == 3 {
            4
        } else {
            0
        },
        false,
    );
    if native != 0 && g == 78 && rows == 16 {
        paired_down::<H>(t, index);
        team.sync();
        return;
    }
    team.sync();
    if H == 4 && t < rows {
        let count = if matches!(g, 4 | 78) { 2 } else { 1 };
        let width = g * 512 / count;
        for i in 0..count {
            scale(Y + i * width * 4, width, data(S, 36)[(index + i) as usize]);
        }
        if index == 0 || index % 7 == 0 {
            if part == 0 {
                copy(SUM, Y, ROW)
            } else {
                ops::residual_add(data(SUM, 6656), data(Y, 6656));
            }
        }
    }
    rendezvous();
}
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn paired_down<const H: u32>(t: u32, index: u32) {
    // Thirteen lanes per bank. Keep the three Up/Gate pairs together
    // and emit only their compact product, with no token-owner round trip.
    if t >= 104 { return; }
    if H == 4 {
        let scales = data(S, 36);
        for part in 0..3 {
            for half in 0..2 {
                let src = 0x50000 + (part + 3 * half) * 16384;
                let tmp = 0x30000 + half * 4096;
                for row in 0..16 {
                    unsafe { crate::user::ondevice_ops::rvv::untilize_4x16_f32(
                        src + row / 8 * 2048 + row % 8 * 64, tmp + row * 256) };
                }
                scale(tmp, 1024, scales[(index + half) as usize]);
            }
            ops::swiglu(data(0x31000, 1024), data(0x30000, 1024));
            for row in 0..16 {
                for face in 0..4 {
                    let dst = 0x32000 + part * 2048 + face * 512 + row * 32;
                    unsafe {
                        crate::tt_bare::trisc2::rvv::pack_bf16_rne(
                            data(0x31000 + row * 256 + face * 64, 16),
                            core::slice::from_raw_parts_mut(dst as *mut u16, 16));
                    }
                }
            }
        }
    }
    rendezvous();
    if H == 0 {
        for part in 0..3 {
            send(t, 0x32000 + part * 2048, t/8, G + part * 16384 + t%8 * 2048, 2048);
        }
    }
}
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn dynamic<const H: u32, const NATIVE_CONV: bool>(team: &mut Team<0>, id: u32) {
    let t = team.t;
    if NATIVE_CONV {
        stage_x::<H, false, 0>(team, 16, 13);
        // Dynamic convolution has 26 columns of 64 outputs. Four K
        // partitions per column share the staged X directly over NoC 1.
        // Only the final four-column head still needs a GDDR result.
        if t < 104 {
            let part = t / 26;
            let high = id & 32 != 0;
            let bytes = if high { 34816 } else { 18432 };
            let g = (id & 15) * 26 + t % 26;
            let first = part * 13 / 4;
            let (bank, group) = dp::conv_strip(g, true);
            // Four 16-row inputs and four native weights fit below the
            // output. Each producer can run ahead without recycling a slot.
            let rhs = counter(0x1b900);
            let lhs = counter(0x1b940);
            if H == 0 {
                rhs.swap(0);
                lhs.swap(0);
                counter(0x1b980).swap(0);
                counter(0x1b9c0).swap(0);
            }
            rendezvous();
            let math = tt::Barrier::new(counter(0x1b980), counter(0x1b9c0), 3).unwrap();
            for i in first..(part + 1) * 13 / 4 {
                let slot = i - first;
                let x = 0x30000 + slot * 16384;
                let w = 0x40000 + slot * 34816;
                if H == 0 {
                    let base = if high { dp::CONV8 } else { dp::conv_base(bank) };
                    stream_io(t, bank, base + (group * 13 + i) * bytes, w, bytes, false);
                    rhs.swap(slot + 1);
                } else if H == 1 {
                    transfer(t, x, i, 0xb0000, 16384, false, tt::Noc::One);
                    lhs.swap(slot + 1);
                } else {
                    if H == 2 {
                        lhs.wait(slot + 1);
                        rhs.wait(slot + 1);
                    }
                    hw_nvfp4::matrix_panels::<H, true, false, false, true>(
                        math, x, 0x70000, 1, i != first, 1, true, w, 32,
                        i == first, (if high { 6 } else { 7 }) | 16 << 8 | 2 << 16,
                    );
                }
            }
            rendezvous();
            if H == 0 && part != 0 {
                send(t, 0x70000, t % 26, 0x70000 + part * 4096, 4096);
            }
        }
        team.sync();
        if H == 4 && t < 26 {
            for part in 1..4 {
                ops::residual_add(data(0x70000, 1024), data(0x70000 + part * 4096, 1024));
            }
        }
    } else {
        stage_x::<H, true, 0>(team, 16, 13);
        if H == 0 && t < 13 {
            stream_io(t, t % 8, dp::X + t * 65536, 0xb0000, 65536, true);
        }
        team.sync();
        if t < 26 {
            dp::convolution::<H>(t, id);
        }
    }
    if t < 26 {
        rendezvous();
        if H == 4 {
            for row in 0..16 {
                unsafe {
                    crate::user::ondevice_ops::rvv::untilize_4x16_f32(
                        0x70000 + row / 8 * 2048 + row % 8 * 64,
                        0x30000 + row * 256,
                    );
                }
            }
        }
        rendezvous();
        if H == 0 {
            for row in 0..16 {
                send(t, 0x30000 + row * 256, row, DYN + t * 256, 256);
            }
        }
    }
    team.sync();
}
// Small parameters are widened once at attach. Only the active rows
// are fetched, leaving scratch available to the matrix pipeline.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn weight<const H: u32>(t: u32, addr: u32, count: u32) {
    if H == 0 {
        io(t, WEIGHT, addr, count * 4, false);
    }
    rendezvous();
}
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn conv<const H: u32>(team: &mut Team<0>, base: u32, post: bool) {
    let t = team.t;
    let owner = t % 16;
    let offset = t / 16 * 4096;
    let size = 4096.min(ROW.saturating_sub(offset));
    let dyn_addr = DYN + post as u32 * 3328;
    // The pre-convolution input is published by dynamic. Post-conv
    // must wait for the last projection's scaling before any peer reads.
    if post { team.sync(); }
    if H == 0 && size != 0 {
        if t >= 16 {
            transfer(t, Y + offset, owner, Y + offset, size, false, tt::Noc::One);
            for plane in [0, 1664] {
                let a = dyn_addr + plane + offset / 16;
                transfer(t, a, owner, a, size / 16, false, tt::Noc::One);
            }
        }
        if owner != 0 {
            transfer(t, 0x118000, owner - 1, Y + offset, size, false, tt::Noc::One);
        }
        for r in 0..2 {
            stream_io(t, t / 16, base + r * ROW + offset, WEIGHT + r * 4096, size, false);
        }
    }
    team.sync();
    if H == 4 && size != 0 {
        let dy = data(dyn_addr, 832);
        let w = data(WEIGHT, 2048);
        let x = data(Y + offset, size / 4);
        let prev = data(0x118000, size / 4);
        // One dynamic bias per 16 channels. The RVV normalization
        // primitive computes x * (w + bias) with a unit scale.
        for j in (0..x.len()).step_by(16) {
            let i = offset as usize / 64 + j / 16;
            unsafe {
                crate::user::ondevice_ops::rvv::apply_norm(
                    &mut x[j..j+16], &w[j..j+16], true, 1., dy[i]);
            }
            // Preserve the checkpoint's fused final rounding. Splitting
            // this FMA into two RVV operations changed accepted paths.
            if owner != 0 {
                let bias = dy[416 + i];
                for k in j..j+16 {
                    x[k] = ops::madd(prev[k], ops::add(w[1024+k], bias), x[k]);
                }
            }
        }
    }
    rendezvous();
    if H == 0 && t >= 16 && size != 0 {
        send(t, Y + offset, owner, Y + offset, size);
    }
    team.sync();
    if H == 4 && t < 16 && post {
        ops::residual_add(data(R, 6656), data(Y, 6656));
    }
    // R and Y next feed only this same TRISC2 before the next sync.
}
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn draft_norm(x: &mut [f32], w: &[f32]) {
    let inv_width = if x.len() == 128 {
        1. / 128.
    } else {
        1. / 6656.
    };
    let mean = ops::madd(ops::sum_sq_slice(x), inv_width, 1e-5);
    let mut inv = f32::from_bits(0x5f375a86 - (mean.to_bits() >> 1));
    for _ in 0..2 {
        inv = ops::mul(
            inv,
            ops::madd(ops::mul(-0.5, mean), ops::mul(inv, inv), 1.5),
        );
    }
    ops::apply_norm_slice(x, w, inv, ops::Norm::Direct);
}
#[cfg(target_arch = "riscv32")]
fn angles(pos: u32, table: u32) {
    for j in 0..64 {
        let (s, c) = att::sincos(ops::div(pos as f32, data(0x1e400, 64)[j]));
        data(table, 128)[j] = s;
        data(table, 128)[64 + j] = c;
    }
}
#[cfg(target_arch = "riscv32")]
fn rotate(a: u32, n: u32, pos: u32, native: u32) {
    let table = if n == 32 { 0x20600 } else { 0x20400 };
    if native == 0 {
        angles(pos, table);
    }
    for i in 0..n {
        let dst = a + i * 512;
        draft_norm(data(dst, 128), data(WEIGHT, 128));
        unsafe {
            crate::user::ondevice_ops::rvv::rope_rotate(dst, table);
        }
    }
}
#[cfg(target_arch = "riscv32")]
#[inline(never)]
fn gqa<const H: u32>(team: &mut Team<0>, layer: u32, pos: u32, added: u32, seed: bool, width: u32) {
    let t = team.t;
    let cache = CACHE + layer * 2048 * 512;
    if H == 4 && (t < added || !seed && t < added + width) {
        for (base, dst) in [(K, 0x30000), (Y + 4096, 0x30800)] {
            unsafe {
                crate::tt_bare::trisc2::rvv::pack_bf16_rne(
                    data(base, 1024),
                    core::slice::from_raw_parts_mut(dst as *mut u16, 1024),
                );
            }
        }
    }
    rendezvous();
    if H == 0 {
        if !seed && t < width {
            for g in 0..8 {
                if t == 15 && pos + added <= 2032 {
                    // Rows 0..14 each own a group of four queries. Share
                    // the final row among the first four group workers.
                    for h in 0..4 {
                        send(t, Q + g * 2048 + h * 512, h * 8 + g, 0x120800, 512);
                    }
                } else {
                    send(
                        t,
                        Q + g * 2048,
                        t % 15 * 8 + g,
                        0x120000 + t / 15 * 2048,
                        2048,
                    );
                }
            }
        }
        if t < added || !seed && t < added + width {
            // Store adjacent tokens as K0,K1,V0,V1 so the RVV
            // pair unpacker can read K and V at its fixed 512-byte stride.
            let (base, token) = if t < added {
                (cache, (pos + t) % 2048)
            } else {
                (TEMP, t - added)
            };
            let dst = base + token / 2 * 1024 + token % 2 * 256;
            for g in 0..8 {
                stream_io(t, g, dst, 0x30000 + g * 256, 256, true);
                stream_io(t, g, dst + 512, 0x30800 + g * 256, 256, true);
            }
        }
    }
    team.sync();
    if seed {
        return;
    }
    let end = pos + added;
    // Every query has the same visible keys before sliding begins.
    let split = width == 16 && end <= 2032;
    let extra = split && t < 32;
    for row in (t / 8..if split { 15 } else { width }).step_by(15) {
        let query = 0x120000 + row / 15 * 2048;
        let heads = 4 + extra as u32;
        let mut maxima = [f32::NEG_INFINITY; 5];
        let mut sums = [0.; 5];
        if H == 4 {
            data(0x126000, heads * 128).fill(0.);
        }
        let mut start = (end + row).saturating_sub(2047);
        // The next read runs while TRISC2 consumes the previous slot.
        // A single local barrier publishes the new slot and retires the old.
        let mut slot = 0x30000;
        let mut live = 0..0;
        loop {
            let more = start < end + width;
            let (base, skip, count) = if start < end {
                let p = start % 2048;
                (cache + p / 2 * 1024, p % 2,
                    (end - start).min(2048 - p).min(128 - p % 2))
            } else {
                (TEMP, 0, width)
            };
            if H == 0 && more {
                stream_io(t, t % 8, base, slot, (skip + count).div_ceil(2) * 1024, false);
            }
            if H == 4 && live.start < live.end {
                let count = live.end - live.start;
                for (j, i) in live.enumerate() {
                    let src = 0x70000 - slot + i / 2 * 1024 + i % 2 * 256;
                    let a = 0x50000 + j as u32 * 1024;
                    unsafe { crate::user::ondevice_ops::rvv::unpack_bf16_pair_to_f32(src, a); }
                    for h in 0..heads {
                        let scores = data(0x70000 + h * 512, count);
                        scores[j] = ops::dot(data(query + h * 512, 128), data(a, 128));
                    }
                }
                let constants = [0.088388346, core::f32::consts::LOG2_E, ops::HI, ops::LO, -80.];
                for h in 0..heads {
                    let i = h as usize;
                    let scores = data(0x70000 + h * 512, count);
                    let (m, sum) = unsafe { crate::user::ondevice_ops::rvv::softmax_weights(
                        scores, &constants, ops::POLY.as_ptr(), maxima[i]) };
                    let mut alpha = ops::exp(ops::sub(maxima[i], m));
                    maxima[i] = m;
                    sums[i] = ops::madd(sums[i], alpha, sum);
                    let out = data(0x126000 + h * 512, 128);
                    for (j, &weight) in scores.iter().enumerate() {
                        let v = data(0x50200 + j as u32 * 1024, 128);
                        unsafe { crate::user::ondevice_ops::rvv::update_128(out, v, alpha, weight) };
                        alpha = 1.;
                    }
                }
            }
            if !more {
                break;
            }
            rendezvous();
            live = skip..skip + count;
            slot = 0x70000 - slot;
            start += count;
        }
        if H == 4 {
            for i in 0..heads {
                scale(0x126000 + i * 512, 128, ops::div(1., sums[i as usize]));
            }
        }
        rendezvous();
        if H == 0 {
            send(t, 0x126000, row, Y + t % 8 * 2048, 2048);
            if extra {
                send(t, 0x126800, 15, Y + t % 8 * 2048 + t / 8 * 512, 512);
            }
        }
        rendezvous();
    }
    team.sync();
}
#[cfg(target_arch = "riscv32")]
pub fn run<const H: u32>(t: u32, a: u32) -> u32 {
    // Logical worker 0 samples phases on neighboring tiles. No extra device barriers.
    let begin = if H == 0 { clock() } else { 0 };
    let mut ticks = 0;
    let native = a >> 28 & 3;
    let added = a >> 20 & 63;
    let pos = a & 0xfffff;
    let width = if a & (1 << 26) != 0 { 8 } else { 16 };
    let staged = a >> 31 != 0;
    let seed = a >> 30 & 1 != 0;
    let mut team = Team::<0> { t, h: H, epoch: 0 };
    if H == 0 {
        for base in [0x10000, 0x15000] {
            for j in 0..512 {
                unsafe {
                    ((base + j * 4) as *mut u32).write_volatile(0x80808080);
                }
            }
        }
        io(t, S, PARAM, 512, false);
        io(t, 0x1e400, super::schedule::META + 64, 256, false);
        if t < 16 {
            io(t, R, MASK + if t == 0 { ROW } else { 0 }, ROW, false);
        }
    }
    team.sync();
    for part in 0..5 {
        if !staged {
            if H == 0 && t < added {
                io(t, Y, 0xd6900000 + (t * 5 + part) * ROW, ROW, false);
            }
            team.sync();
        }
        proj::<H>(&mut team, added, 0, part, staged, native);
    }
    if t < added {
        weight::<H>(t, PARAM + 512, 6656);
        if H == 4 {
            copy(TARGET, SUM, ROW);
            draft_norm(data(TARGET, 6656), data(WEIGHT, 6656));
        }
    }
    team.sync();
    // All five layers rotate the same queries and new keys. Native
    // panels leave the old expansion scratch free for both tables.
    if native != 0 && H == 4 {
        if t < added + width {
            angles(pos + t, 0x20400);
        }
        if !seed && t < width {
            angles(pos + added + t, 0x20600);
        }
    }
    let layers_start = if H == 0 { clock() } else { 0 };
    for l in 0..5 {
        let w = PARAM + 512 + 2 * ROW + l * LAYER;
        let index = l * 7 + 1;
        if seed {
            if H == 4 && t < added {
                copy(Y, TARGET, ROW);
            }
            team.sync();
            proj::<H>(&mut team, added, index + 1, 0, false, native);
            if t < added {
                weight::<H>(t, w + 10 * ROW + 512, 128);
                if H == 4 {
                    copy(K, Y, 4096);
                    rotate(K, 8, pos + t, native);
                }
            }
            team.sync();
            gqa::<H>(&mut team, l, pos, added, true, width);
            continue;
        }
        for pass in 0..2 {
            if t < width {
                weight::<H>(t, w + pass * ROW, 6656);
                if H == 4 {
                    copy(Y, R, ROW);
                    draft_norm(data(Y, 6656), data(WEIGHT, 6656));
                }
            }
            team.sync();
            let pre = if H == 0 { clock() } else { 0 };
            dynamic::<H, true>(&mut team, l * 2 + pass + 16 * (native != 0) as u32 + 32 * (native >= 4) as u32);
            let base = w + (2 + 4 * pass) * ROW;
            conv::<H>(&mut team, base, false);
            let body = if H == 0 { clock() } else { 0 };
            if H == 0 && t == 2 { ticks += body.wrapping_sub(pre); }
            if pass == 0 {
                if H == 4 && t < width {
                    copy(G, Y, ROW);
                }
                team.sync();
                proj::<H>(&mut team, width, index, 0, false, native);
                if t < width {
                    weight::<H>(t, w + 10 * ROW, 128);
                    if H == 4 {
                        copy(Q, Y, 16384);
                        rotate(Q, 32, pos + added + t, native);
                    }
                    rendezvous();
                    if H == 0 {
                        send(t, G, t + added, 0x130000, ROW);
                    }
                }
                team.sync();
                if H == 4 && t < added + width {
                    copy(Y, if t < added { TARGET } else { 0x130000 }, ROW);
                }
                team.sync();
                proj::<H>(&mut team, added + width, index + 1, 0, false, native);
                if t < added + width {
                    weight::<H>(t, w + 10 * ROW + 512, 128);
                    if H == 4 {
                        copy(K, Y, 4096);
                        rotate(K, 8, pos + t, native);
                    }
                }
                team.sync();
                let attention = if H == 0 && t == 3 { clock() } else { 0 };
                gqa::<H>(&mut team, l, pos, added, false, width);
                if H == 0 && t == 3 { ticks += clock().wrapping_sub(attention); }
                proj::<H>(&mut team, width, index + 3, 0, false, native);
            } else {
                team.sync();
                proj::<H>(&mut team, width, index + 4, 0, false, native);
                if (native == 0 || width != 16) && H == 4 && t < width {
                    ops::swiglu(data(Y + 79872, 19968), data(Y, 19968));
                    copy(G, Y + 79872, 79872);
                }
                for part in 0..3 {
                    if native == 0 || width != 16 {
                        if H == 4 && t < width { copy(Y, G + part * ROW, ROW); }
                        team.sync();
                    }
                    proj::<H>(&mut team, width, index + 6, part, false, native);
                }
                if H == 4 && t < width {
                    copy(Y, SUM, ROW);
                }
                rendezvous();
            }
            let post = if H == 0 { clock() } else { 0 };
            if H == 0 && t == 4 + pass { ticks += post.wrapping_sub(body); }
            conv::<H>(&mut team, base + 2 * ROW, true);
            if H == 0 && t == 2 { ticks += clock().wrapping_sub(post); }
        }
    }
    if H == 0 && t == 1 { ticks = clock().wrapping_sub(layers_start); }
    if !seed {
        if t < 16 {
            weight::<H>(t, PARAM + 512 + ROW, 6656);
            if H == 4 {
                draft_norm(data(R, 6656), data(WEIGHT, 6656));
            }
            rendezvous();
            if H == 0 {
                io(t, R, OUT + t * ROW, ROW, true);
                if t > 0 {
                    send(t, R, t - 1, Y, ROW);
                }
            }
        }
        team.sync();
        stage_x::<H, true, 0>(&mut team, 15, 13);
        if H == 0 && t < 13 {
            stream_io(t, t % 8, dp::X + t * 65536, 0xb0000, 65536, true);
        }
        team.sync();
        if t < 4 {
            dp::convolution::<H>(t, 10 + 16 * (native != 0) as u32);
        }
    }
    team.sync();
    if H == 0 {
        for i in 0..9 {
            unsafe {
                ((0x1c000 + i * 64) as *mut u32).write_volatile(0);
            }
        }
    }
    if H == 0 {
        match t {
            0 => layers_start.wrapping_sub(begin),
            6 => clock().wrapping_sub(begin),
            _ => ticks,
        }
    } else { t }
}

#[cfg(not(target_arch = "riscv32"))]
const _: () = {
    use crate::schedule::*;
    assert!(X_LONG + LONG_CHUNKS / 8 * 512 * HIDDEN <= CACHE);
    assert!(CACHE + 5 * 2048 * 512 <= TEMP && TEMP + 16 * 512 <= PARAM);
    assert!(OUT + 16 * ROW <= TRACE);
    assert!(PENDING == crate::verify_tree::TREE_OUT);
};

#[cfg(target_arch = "riscv32")]
pub fn head<const H: u32>(t: u32, mode: u32) -> u32 {
    let rows = if mode & 8 != 0 { 7 } else { 15 };
    let mode = mode & 7;
    let mut team = Team::<3> { t, h: H, epoch: 0 };
    if H == 0 {
        for base in [0x10000, 0x15000] {
            for j in 0..512 {
                unsafe {
                    ((base + j * 4) as *mut u32).write_volatile(0x80808080);
                }
            }
        }
        data(0xe9000, 15 * 32).fill(0.);
        if t < 13 {
            stream_io(t, t % 8, dp::X + t * 65536, 0xb0000, 65536, false);
        }
    }
    // The selector still consumes the original 64-row faces. Pack the
    // live 16 rows once here and reuse one X multicast across all stripes.
    if matches!(mode, 0 | 4) && t < 13 {
        rendezvous();
        if H == 4 {
            for face in 0..32 {
                copy(0x70000 + face * 512, 0xb0000 + face * 2048, 512);
            }
        }
        rendezvous();
        if H == 0 {
            send(t, 0x70000, 0, 0xf0000 + t * 16384, 16384);
        }
    }
    // The compact X leaves [0x50000,0xbc000) free for all 27
    // per-tile accumulators, including the old staging buffer.
    let span = if matches!(mode, 0 | 4) {395} else {90};
    for stripe in (0..395).step_by(span) {
        team.sync();
        prefill::<H, false, 3, true>(
            &mut team,
            rows,
            13,
            (395 - stripe).min(span as u32),
            dp::HEAD + stripe * 13 * 18432,
            mode,
            true,
        );
    }
    team.sync();
    if H == 0 {
        for row in 0..rows {
            send(t, 0xe9000 + row * 128, row, 0x30000 + t * 128, 128);
        }
    }
    team.sync();
    if H == 0 && t < rows {
        data(0xe9000, 32).fill(0.);
        // Each input list is already sorted. The global cutoff can
        // only increase, so the remainder of a losing list is dead.
        for lane in 0..120 {
            for i in 0..16 {
                let p = (0x30000 + lane * 128 + i * 8) as *const u32;
                unsafe {
                    let key = p.read_volatile();
                    if key < (0xe9078 as *const u32).read_volatile() { break; }
                    top_candidate(0xe9000, key, p.add(1).read_volatile());
                }
            }
        }
        io(t, 0xe9000, 0xd6008000 + t * 128, 128, true);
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
