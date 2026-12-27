#[cfg(target_arch = "riscv32")]
pub fn run<const H: u32, const LONG: bool, const LOCAL_GLU: bool>(tile: u32, arg: u32) -> u32 {
    if H==2 { super::hw_nvfp4::init_packer(); }
    use super::{engine::device::*, schedule::*};
    // Match the reset launch and expansion prefix used by the full image.
    if arg == 0 {
        if H == 0 {
            unsafe {
                for j in 0..9 {
                    ((0x1c000 + j * 64) as *mut u32).write_volatile(0);
                }
                for j in 0..4 {
                    ((0x1d000 + j * 64) as *mut u32).write_volatile(0);
                }
                for b in [0x10000, 0x15000] {
                    for i in 0..512 {
                        ((b + i * 4) as *mut u32).write_volatile(0x80808080);
                    }
                }
                for j in [5, 6] {
                    ((0x1c400 + j * 4) as *mut u32).write_volatile(0.015625f32.to_bits());
                }
            }
        }
        return tile;
    }
    let mut team = Team::<512> {
        t: tile,
        h: H,
        epoch: 0,
    };
    let p = arg & 3;
    let (rows, k) = shape(p << 26);
    if H == 0 {
        // Generate X by logical owner, so a physical relocation of the
        // Down input produces the same operand for the comparison.
        let shape_t = if p == 3 && LOCAL_GLU {
            if (13..52).contains(&tile) {
                tile - 13
            } else if (65..104).contains(&tile) {
                tile - 26
            } else {
                tile
            }
        } else {
            tile
        };
        let mut seed = (shape_t + 113) * 773;
        unsafe {
            for i in 0..65536 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((0x90000 + i * 4) as *mut u32).write_volatile(0x3d003d00 | seed & 0x80ff80ff)
            }
        }
    }
    if arg & 12 != 0 {
        // Preload both operands outside the timed interval. Case 7
        // measures just expansion. Cases 4..6 also accumulate in L1.
        let loops = 16;
        let phase = arg >> 4 & 3;
        let gate = super::tt::Barrier::new(counter(0x1d080), counter(0x1d0c0), 4).unwrap();
        if H == 0 {
            stream_io(
                tile,
                tile % 8,
                if LONG { RING } else { BASE },
                if LONG { 0x40000 } else { 0x10800 },
                if LONG { PANEL8 } else { 18432 },
                false,
            );
            let mut seed = (tile + 7) * 4711;
            unsafe {
                for i in 0..131072 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((0xd0000 + i * 4) as *mut u32).write_volatile(0x3c003c00 | seed & 0x80ff80ff);
                }
            }
        }
        team.sync();
        let start = clock();
        if H != 1 {
            for n in 0..loops {
                if !LONG {
                    super::hw_nvfp4::expand::<H, true, 512>(
                        gate,
                        0x10000,
                        true,
                        true,
                        arg & 64 != 0,
                        n == 0,
                    );
                }
                if arg & 4 != 0 {
                    super::hw_nvfp4::matrix_run::<H, true, false>(
                        gate,
                        0xd0000,
                        0x50000,
                        phase,
                        n != 0,
                        8,
                        true,
                        0x40000,
                        32,
                        n == 0 || !LONG,
                        if LONG || arg & 64 != 0 { 6 } else { 5 },
                    );
                }
            }
        }
        let elapsed = clock().wrapping_sub(start);
        team.sync();
        return elapsed;
    }
    team.sync();
    let start = clock();
    let mc = prefill::<H, true, 512, LONG>(
        &mut team,
        512,
        k / 512,
        rows / 512,
        weights(0, p),
        (arg >> 4) & 3,
        arg & 64 != 0,
    );
    let stop = clock();
    team.sync();
    let total = clock().wrapping_sub(start);
    if H == 0 {
        total
    } else if H == 1 {
        mc
    } else {
        stop.wrapping_sub(start)
    }
}
