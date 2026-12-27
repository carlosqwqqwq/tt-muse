//! Post-softcap reduction. Keep LOGITS intact for a host retry. INPUT is
//! dead after the decode head and is overwritten by the next embedding.
#[cfg(target_arch = "riscv32")]
use super::{engine::device::*, ondevice_ops as ops, schedule::*};

#[cfg(target_arch = "riscv32")]
pub fn run<const H: u32>(t: u32) -> u32 {
    const MAXIMA: u32 = 0x40000;
    const PEAK: u32 = 0x42000;
    const LOCAL: u32 = 0x50000;
    const LISTS: u32 = 0x60000;
    const RESULT: u32 = 0x80000;
    const STRIDE: u32 = 576; // one header and 64 pairs
    let mut team = Team::<0> { t, h: H, epoch: 0 };
    let start = t * 1728;
    let n = 202048u32.saturating_sub(start).min(1728);
    if H == 0 && n != 0 {
        io(t, Y, LOGITS + start * 4, n * 4, false);
    }
    gate().wait();
    if H == 4 {
        let mut peak = f32::NEG_INFINITY;
        for &x in data(Y, n).iter() {
            if ops::less(peak, x) {
                peak = x;
            }
        }
        data(LOCAL, 1)[0] = peak;
    }
    gate().wait();
    if H == 0 {
        send(t, LOCAL, 0, MAXIMA + t * 64, 64);
    }
    team.sync();
    if H == 4 && t == 0 {
        let mut peak = f32::NEG_INFINITY;
        for i in 0..120 {
            let x = data(MAXIMA + i * 64, 1)[0];
            if ops::less(peak, x) {
                peak = x;
            }
        }
        data(PEAK, 1)[0] = peak;
    }
    gate().wait();
    if H == 0 && t == 0 {
        broadcast(PEAK, 64);
    }
    team.sync();
    if H == 4 {
        let peak = data(PEAK, 1)[0];
        let mut count = 0usize;
        let mut sum = 0.;
        let local = data(LOCAL, STRIDE / 4);
        for (i, &x) in data(Y, n).iter().enumerate() {
            let delta = ops::sub(x, peak);
            sum = ops::add(sum, ops::exp(delta));
            // Roundoff can retain an extra boundary candidate, which is safe.
            if !ops::less(delta, -7.) {
                if count < 64 {
                    local[16 + count * 2] = f32::from_bits(start + i as u32);
                    local[17 + count * 2] = x;
                }
                count += 1;
            }
            if !x.is_finite() {
                count = 1024;
            }
        }
        local[0] = f32::from_bits(count as u32);
        local[1] = sum;
    }
    gate().wait();
    if H == 0 {
        let pairs = data(LOCAL, 1)[0].to_bits().min(64);
        send(t, LOCAL, 0, LISTS + t * STRIDE, 64 + pairs.div_ceil(8) * 64);
    }
    team.sync();
    if t == 0 && H == 4 {
        let mut count = 0u32;
        let mut sum = 0.;
        for i in 0..120 {
            let src = LISTS + i * STRIDE;
            let n = data(src, 1)[0].to_bits();
            sum = ops::add(sum, data(src + 4, 1)[0]);
            if n > 64 || n + count > 888 {
                count = 1024;
            } else {
                data(RESULT + 64 + count * 8, n * 2).copy_from_slice(data(src + 64, n * 2));
                count += n;
            }
        }
        let header = data(RESULT, 16);
        header[0] = f32::from_bits(count);
        header[1] = sum;
        header[2] = data(PEAK, 1)[0];
    }
    gate().wait();
    if H == 0 && t == 0 {
        io(t, RESULT, INPUT, 7168, true);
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
