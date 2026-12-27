// Argument bits 0..6 K panels, 6..16 groups/bank, 16 HiFi2, 17/18 two/four
// expanders, 19 native payload, 20 BFP4, 21 decode, 22..24 log2(K splits).
// L1 ping/pong starts at 0x10000. Packed mode reserves 0x19000 for W.
// X occupies at most 39 * 34816 bytes from 0x34000 through 0x17f7ff.
use super::tt;
fn clock() -> u32 {
    crate::tt_bare::rdcycle()
}
#[inline(never)]
pub fn run<const H: u32>(tile: u32, arg: u32) -> u32 {
    use tt::{Dram, Local, Noc::*, matrix::*};
    let loc = |a, n| Local::new(a, n).unwrap();
    let sem = |a| unsafe { tt::Semaphore::new(loc(a, 64)).unwrap() };
    let all = tt::Barrier::new(sem(0x29000), sem(0x29040), 5).unwrap();
    let math = tt::Barrier::new(sem(0x29080), sem(0x290c0), 3).unwrap();
    let direct = arg & 524288 != 0;
    let four = arg & 1048576 != 0;
    let bytes = if direct && !four { 34816 } else { 18432 };
    let decode = arg & (1 << 21) != 0;
    let bank = tile % 8;
    let count = arg & 63;
    let end = (arg >> 6) & 1023;
    let fidelity = if arg & 65536 == 0 {
        Fidelity::LoFi
    } else {
        Fidelity::HiFi2
    };
    let lanes = if arg & 131072 != 0 {
        2
    } else if arg & 262144 != 0 {
        4
    } else {
        5
    };
    let out = loc(0x22000, 16384);
    let mut expand = 0u32;
    let mut compute = 0u32;
    let start = clock();
    let perf = if H == 3 {
        Some(unsafe { tt::perf::Bank::FPU.start() })
    } else {
        None
    };
    // Optional K split. Consecutive jobs partition a single output group.
    let parts = 1 << ((arg >> 22) & 3);
    let mut job = tile / 8;
    let mut idx = job * count / parts;
    let mut ping = 0;
    unsafe {
        let mut work = |mut channel: Option<&mut tt::Transfers<'_>>| {
            let buf = |p| loc(0x10000 + p * bytes, bytes);
            let src = |i| Dram::new(bank, 0x6000000 + i * bytes, bytes).unwrap();
            if H == 0 && idx < end * count {
                let q = channel.as_mut().unwrap();
                let _ = q.read(Zero, src(idx), buf(0)).unwrap();
            }
            while idx < end * count {
                let block = idx % count;
                let first = idx == job * count / parts;
                let last = idx + 1 == (job + 1) * count / parts;
                let next = if last {
                    (job + 15) * count / parts
                } else {
                    idx + 1
                };
                if H == 0 {
                    let q = channel.as_mut().unwrap();
                    q.barrier();
                    if next < end * count {
                        let _ = q.read(Zero, src(next), buf(1 - ping)).unwrap();
                    }
                }
                all.wait();
                let t = clock();
                if !direct && H < lanes {
                    let mut i = H;
                    while i < 2048 {
                        let r = i;
                        let base = 0x10000 + ping * 18432;
                        let s = ((base + r) as *const u8).read();
                        let meta = ((0x28200 + s as u32 * 4) as *const u32).read();
                        ((0x19000 + r) as *mut u8).write(meta as u8);
                        let lut = (meta >> 8) as *const u16;
                        let ptr = (base + 2048 + r * 8) as *const u8;
                        let dst = (0x19800 + r * 16) as *mut u32;
                        for z in 0..4 {
                            let a = lut.add(ptr.add(z * 2).read() as usize).read();
                            let b = lut.add(ptr.add(z * 2 + 1).read() as usize).read();
                            dst.add(z).write(a as u32 | (b as u32) << 16);
                        }
                        i += lanes;
                    }
                }
                all.wait();
                let u = clock();
                expand = expand.wrapping_add(u.wrapping_sub(t));
                if H >= 2 {
                    let desc = Tile::new(
                        if four { Format::Bfp4 } else { Format::Bfp8 },
                        fidelity,
                        512,
                        Left::new(if direct {
                            buf(ping)
                        } else {
                            loc(0x19000, 34816)
                        }),
                        Right::new(loc(0x34000 + block * 34816, 34816)),
                        Output::new(out),
                    )
                    .unwrap();
                    desc.pipeline(H, math, 1);
                    if H == 4 {
                        // First product is the initial accumulator. Later products add in place.
                        let n = if decode { 64 } else { 4096 };
                        let src = if decode {
                            for i in 0..64 {
                                ((0x2e000 + i * 4) as *mut u32).write(
                                    (0x22000 as *const u32).add(Tile::output_index(i, 0)).read(),
                                );
                            }
                            0x2e000u32
                        } else {
                            0x22000
                        };
                        if first {
                            core::ptr::copy_nonoverlapping(
                                src as *const u32,
                                0x2a000 as *mut u32,
                                n,
                            );
                        } else {
                            crate::tt_bare::trisc2::rvv::add_blocks(src, n as u32 * 4, 0x2a000);
                        }
                    }
                }
                all.wait();
                compute = compute.wrapping_add(clock().wrapping_sub(u));
                if H == 1 && last {
                    let q = channel.as_mut().unwrap();
                    let size = if decode { 256 } else { 16384 };
                    let w = q
                        .write(
                            One,
                            loc(0x2a000, size),
                            Dram::new(bank, 0x20000000 + job * size, size).unwrap(),
                        )
                        .unwrap();
                    q.wait(w).unwrap();
                }
                if last {
                    job += 15;
                }
                idx = next;
                ping = 1 - ping;
            }
        };
        if H < 2 {
            tt::transfers_on(tile, if H == 1 { One } else { Zero }, |q| work(Some(q)))
        } else {
            work(None)
        }
    }
    let elapsed = clock().wrapping_sub(start);
    if let Some(p) = perf {
        return p.stop().read_many([tt::perf::Event::MATRIX]).unwrap().1[0];
    }
    match H {
        0 => elapsed,
        1 => expand,
        2 => compute,
        _ => idx,
    }
}
