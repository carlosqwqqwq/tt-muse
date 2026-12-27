//! Compressed DFlash projections. Each address is per bank. Split fc along
//! K into five equal projections to fit the matrix kernel's K counter.
pub const BASE: u32 = 0x7519f800;
pub const X: u32 = 0xd5000000;
pub const Y: u32 = 0xd5400000;
pub const PANELS: u32 = 9750;
pub const HEAD: u32 = 0x6000000 + 52 * (17 * 13 + 13 * 8 + 78 * 13 + 13 * 39) * 18432;
#[cfg(target_arch = "riscv32")]
pub fn run<const H: u32>(t: u32, a: u32) -> u32 {
    let base = if a >> 31 != 0 {
        HEAD
    } else {
        BASE + (a & 16383) * 18432
    };
    let k = (a >> 14) & 63;
    let groups = ((a >> 20) & 511) - ((a >> 31 != 0 && t % 8 >= 5) as u32);
    let arg = k | (groups << 6) | (1 << 15) | (1 << 16) | (1 << 31) | ((a >> 29 & 1) << 24);
    let input = if a >> 30 & 1 != 0 {
        0xe5900000 + (a & 16383) / 169 * 13 * 65536
    } else {
        X
    };
    super::hw_nvfp4::run_at::<H>(t, arg, [base, input, Y, 0])
}
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/hw_nvfp4.rs", module = "src/dflash_projection.rs")]
pub mod dflash_draft {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        dflash_projection::run::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        dflash_projection::run::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        dflash_projection::run::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        dflash_projection::run::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        dflash_projection::run::<4>(t, a)
    }
}

// The short prefill trace uses bank zero. Banks 1..7 in that range are
// available to single-stream inference. Each projection has 26 output groups.
pub const CONV: u32 = 0xd7000000;
// Above the entire packed million-token cache and inside the unused
// tail of layer 31's FP32 allocation in short-history mode.
pub const FC8: u32 = 0x9da00000;
pub const CONV8: u32 = FC8 + 845 * 34816;
// Bank zero's trace plane spans CONV. The BFP4 shard fits below the ring.
pub const CONV_ZERO: u32 = 0xc3700000;
pub fn conv_base(bank: u32) -> u32 {
    if bank == 0 { CONV_ZERO } else { CONV }
}
pub fn conv_strip(g: u32, native: bool) -> (u32, u32) {
    if native { (g % 8, g / 8) } else { (g % 7 + 1, g / 7) }
}
#[cfg(target_arch = "riscv32")]
pub fn convolution<const H: u32>(t: u32, layer: u32) -> u32 {
    if t >= 26 {
        return 0;
    }
    use super::tt::{self, Dram, Local, Noc};
    let loc = |a, n| Local::new(a, n).unwrap();
    let sem = |a| unsafe { tt::Semaphore::new(loc(a, 64)).unwrap() };
    let gate = tt::Barrier::new(sem(0x1b000), sem(0x1b040), 5).unwrap();
    let native = layer & 16 != 0;
    let g = (layer & 15) * 26 + t;
    let high = layer & 32 != 0;
    let bytes = if high { 34816 } else if native { 18432 } else { 65536 };
    for i in 0..13 {
        if H == 0 {
            unsafe {
                tt::transfers_on(t, Noc::Zero, |q| {
                    let (bank, group) = conv_strip(g, native);
                    let src = Dram::new(bank, (if high { CONV8 } else { conv_base(bank) }) + (group * 13 + i) * bytes, bytes).unwrap();
                    let w = q.read(Noc::Zero, src, loc(0x40000, bytes)).unwrap();
                    let x = q
                        .read(
                            Noc::Zero,
                            Dram::new(i % 8, X + i * 65536, 65536).unwrap(),
                            loc(0x90000, 65536),
                        )
                        .unwrap();
                    q.wait(w).unwrap();
                    q.wait(x).unwrap();
                });
            }
        }
        gate.wait();
        super::hw_nvfp4::matrix_run::<H, false, false>(
            gate,
            0x90000,
            0x70000,
            if native { 1 } else { 3 },
            i != 0,
            1,
            true,
            0x40000,
            32,
            i == 0,
            if high { 6 } else if native { 7 } else { 5 },
        );
        gate.wait();
    }
    if H == 1 {
        unsafe {
            tt::transfers_on(t, Noc::One, |q| {
                let e = q
                    .write(
                        Noc::One,
                        loc(0x70000, 4096),
                        Dram::new(0, Y + t * 4096, 4096).unwrap(),
                    )
                    .unwrap();
                q.wait(e).unwrap();
            });
        }
    }
    t
}
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/hw_nvfp4.rs", module = "src/dflash_projection.rs")]
pub mod dflash_conv {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        dflash_projection::convolution::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        dflash_projection::convolution::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        dflash_projection::convolution::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        dflash_projection::convolution::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        dflash_projection::convolution::<4>(t, a)
    }
}
