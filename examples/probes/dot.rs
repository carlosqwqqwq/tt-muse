// Reuse a zero NVFP4 panel. K panels are a complete output group.
use super::{hw_nvfp4, tt};
pub fn run<const H: u32>(k: u32) -> u32 {
    if H == 0 && k == 0 {
        unsafe {
            for i in 0..2 {
                ((0x1d000 + i * 64) as *mut u32).write_volatile(0)
            }
            for i in 0..5120 {
                ((0x170000 + i * 4) as *mut u32).write_volatile(if i < 512 {
                    0x80808080
                } else {
                    0
                })
            }
            for i in 0..8 * 39 * 512 {
                ((0x90000 + i * 4) as *mut u32).write_volatile(0x71400000)
            }
        }
        return 0;
    }
    if k == 0 || H == 0 {
        return 0;
    }
    let sem = |a| unsafe { tt::Semaphore::new(tt::Local::new(a, 64).unwrap()).unwrap() };
    let gate = tt::Barrier::new(sem(0x1d000), sem(0x1d040), 4).unwrap();
    let clock = || {
        let c: u32;
        unsafe { core::arch::asm!("rdcycle {}",out(reg)c) }
        c
    };
    gate.wait();
    let streams = (k >> 8).max(1);
    let k = k & 255;
    let start = clock();
    for g in 0..128 {
        for s in 0..streams {
            for i in 0..k {
                hw_nvfp4::direct_dot::<H>(
                    0x170000,
                    0x90000 + (s * k + i) * 2048,
                    g == 0 && s == 0 && i == 0,
                    i == 0,
                    i + 1 == k,
                    gate,
                );
            }
        }
    }
    clock().wrapping_sub(start)
}
