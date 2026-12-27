use super::{schedule, tt};
// Prefill W[64,512] X[512,64]. A group consists of 64 adjacent
// bank-local rows. The 64 full packed rows stay resident across K slices.
#[inline(never)]
pub fn run<const H: u32>(tile: u32, arg: u32) -> u32 {
    let hart = H;
    use tt::{
        Dram, Local,
        Noc::{One, Zero},
        matrix::*,
    };
    let (rows, k) = schedule::shape(arg & 0x0fffffff);
    // High nibble encodes the number of four-column groups minus one.
    let width = ((arg >> 28) + 1) * 4;
    let size = width * 256;
    let stride = (k / 16 * 9 + 63) & !63;
    let base = (arg & 0x3ffffff) << 6;
    let bank = tile % 8;
    let local = |a, n| Local::new(a, n).unwrap();
    let sem = |a| unsafe { tt::Semaphore::new(local(a, 64)).unwrap() };
    let all = tt::Barrier::new(sem(0x120000), sem(0x120040), 5).unwrap();
    let math = tt::Barrier::new(sem(0x120080), sem(0x1200c0), 3).unwrap();
    let left = local(0x20000, 65536);
    let right = local(0x30000, 65536);
    let out = local(0x40000, 16384);
    let desc = Tile::new(
        Format::Bf16,
        Fidelity::HiFi4,
        512,
        Left::new(left),
        Right::new(right),
        Output::new(out),
    )
    .unwrap();
    let mut group = tile / 8;
    while group < rows / 512 {
        if hart == 0 {
            unsafe {
                tt::transfers(tile, |q| {
                    for z in 0..8 {
                        let off = z * 8 * stride;
                        let _read = q
                            .read(
                                Zero,
                                Dram::new(bank, base + group * 64 * stride + off, 8 * stride)
                                    .unwrap(),
                                local(0x50000 + off, 8 * stride),
                            )
                            .unwrap();
                    }
                    q.barrier()
                })
            }
        }
        all.wait();
        for block in 0..k / 512 {
            if hart < 2 {
                let unpack = || unsafe {
                    for i in 0..32 {
                        let r = 2 * i + hart;
                        let ptr = (0x50000 + r * stride + block * 288) as *const u8;
                        for j in 0..32 {
                            let src = ptr.add((j * 9) as usize);
                            let lut = (0x130000 as *const u32)
                                .add(src.add(8).read_volatile() as usize * 256);
                            let dst = (0x20000 as *mut u32).add(desc.left_index(r, j * 16) / 2);
                            for l in 0..8usize {
                                dst.add(l).write_volatile(
                                    lut.add(src.add(l).read_volatile() as usize).read_volatile(),
                                );
                            }
                        }
                    }
                };
                if hart == 0 {
                    unsafe {
                        tt::transfers(tile, |q| {
                            let read = q
                                .read(
                                    Zero,
                                    Dram::new(0, 0x4010000 + block * 65536, 65536).unwrap(),
                                    right,
                                )
                                .unwrap();
                            unpack();
                            q.wait(read).unwrap();
                        })
                    }
                } else {
                    unpack()
                }
            }
            all.wait();
            if hart >= 2 {
                unsafe {
                    desc.pipeline(hart, math, 1);
                }
            }
            all.wait();
            if hart == 0 {
                unsafe {
                    tt::transfers(tile, |q| {
                        let offset = (group * (k / 512) + block) * size;
                        let packed = if width == 64 {
                            out
                        } else {
                            for i in 0..64 {
                                for j in 0..width {
                                    let v = (0x40000 as *const u32)
                                        .add(Tile::output_index(i, j))
                                        .read_volatile();
                                    (0x44000 as *mut u32)
                                        .add((i * width + j) as usize)
                                        .write_volatile(v);
                                }
                            }
                            local(0x44000, size)
                        };
                        let write = q
                            .write(
                                One,
                                packed,
                                Dram::new(bank, 0x4400000 + offset, size).unwrap(),
                            )
                            .unwrap();
                        q.wait(write).unwrap();
                    })
                }
            }
            all.wait();
        }
        group += 15;
    }
    rows
}
