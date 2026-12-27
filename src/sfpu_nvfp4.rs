// Shared host/device source. Only the RV32 compilation sees device code.
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/sfpu_nvfp4.rs")]
pub mod product {
    #[brisc]
    fn role0(t: u32, a: u32) -> u32 {
        sfpu_nvfp4::run::<0>(t, a)
    }
    #[ncrisc]
    fn role1(t: u32, a: u32) -> u32 {
        sfpu_nvfp4::run::<1>(t, a)
    }
    #[trisc0]
    fn role2(t: u32, a: u32) -> u32 {
        sfpu_nvfp4::run::<2>(t, a)
    }
    #[trisc1]
    fn role3(t: u32, a: u32) -> u32 {
        sfpu_nvfp4::run::<3>(t, a)
    }
    #[trisc2]
    fn role4(t: u32, a: u32) -> u32 {
        sfpu_nvfp4::run::<4>(t, a)
    }
}

#[cfg(target_arch = "riscv32")]
use super::tt;
#[cfg(target_arch = "riscv32")]
pub use device::{project, run, wait};
#[cfg(target_arch = "riscv32")]
mod device {
    use super::tt;
    #[inline(never)]
    pub fn wait() {
        let sem = |a| unsafe {
            tt::Semaphore::new(tt::Local::new(a, 64).ok().unwrap())
                .ok()
                .unwrap()
        };
        tt::Barrier::new(sem(0x29000), sem(0x29040), 5)
            .ok()
            .unwrap()
            .wait();
    }
    fn clock() -> u32 {
        crate::tt_bare::rdcycle()
    }
    #[inline(never)]
    pub fn run<const H: u32>(tile: u32, arg: u32) -> u32 {
        project::<false, H>(tile, arg, 0x6000000, 0)
    }
    #[inline(never)]

    pub fn project<const LIVE: bool, const H: u32>(
        tile: u32,
        arg: u32,
        weight: u32,
        batch: u32,
    ) -> u32 {
        if H < 2 {
            worker::<LIVE, 0>(tile, arg, weight, batch, H)
        } else if H < 4 {
            worker::<LIVE, 2>(tile, arg, weight, batch, H)
        } else {
            worker::<LIVE, 4>(tile, arg, weight, batch, H)
        }
    }
    #[inline(never)]
    #[allow(non_snake_case)]
    fn worker<const LIVE: bool, const ROLE: u32>(
        tile: u32,
        arg: u32,
        weight: u32,
        batch: u32,
        H: u32,
    ) -> u32 {
        use tt::{Dram, Local, Noc::*, matrix::*};
        let loc = |a, n| Local::new(a, n).ok().unwrap();
        let sem = |a| unsafe { tt::Semaphore::new(loc(a, 64)).ok().unwrap() };
        let math = tt::Barrier::new(sem(0x29080), sem(0x290c0), 3)
            .ok()
            .unwrap();
        let bytes = 18432;
        let decode = arg & (1 << 21) != 0;
        let bank = tile % 8;
        let count = arg & 63;
        let end = (arg >> 6) & 1023;
        let fidelity = Fidelity::HiFi2;
        let vector_rows = (arg >> 16 & 31) * 64;
        let acc = loc(0x2a000, 16384);
        let out = loc(0x22000, 16384);
        let mut expand = 0u32;
        let mut compute = 0u32;
        let mut reads = 0u32;
        let start = clock();
        let perf = if !LIVE && H == 3 {
            Some(unsafe { tt::perf::Bank::FPU.start() })
        } else {
            None
        };
        let sf = if LIVE { decode } else { arg >> 31 != 0 };
        let dst = if ROLE == 2 && sf && H == 3 {
            Some(unsafe { tt::Dst::acquire() })
        } else {
            None
        };
        let width = if LIVE || decode { 1 } else { 16 };
        let mut job = tile / 8;
        let mut idx = job * count;
        // Partition 221 QKVG panels per bank into contiguous runs of 15.
        let split_q = LIVE && end == 17;
        if split_q {
            idx = job * 15;
            job = idx / count;
        }
        let begin = idx;
        let limit = if split_q {
            (begin + 15).min(end * count)
        } else {
            end * count
        };
        let slices = if LIVE { batch.div_ceil(32) } else { 1 };
        let mut ping = 0;
        unsafe {
            let mut work = |mut channel: Option<&mut tt::Transfers<'_>>| {
                let buf = |p| loc(0x10000 + p * bytes, bytes);
                let src = |i| {
                    Dram::via(bank, (tile / 8) % 3, weight + i * bytes, bytes)
                        .ok()
                        .unwrap()
                };
                if ROLE == 0 && H == 0 && idx < limit {
                    let q = channel.as_mut().unwrap();
                    let _ = q.read(Zero, src(idx), buf(0)).ok().unwrap();
                }
                while idx < limit {
                    let block = idx % count;
                    let first = idx == begin || block == 0;
                    let last = idx + 1 == limit || block + 1 == count;
                    let next = if last && !split_q {
                        (job + 15) * count
                    } else {
                        idx + 1
                    };
                    if ROLE == 0 && H == 0 {
                        let q = channel.as_mut().unwrap();
                        let before = clock();
                        q.barrier();
                        reads = reads.wrapping_add(clock().wrapping_sub(before));
                        if next < limit {
                            let _ = q.read(Zero, src(next), buf(1 - ping)).ok().unwrap();
                        }
                    }
                    if !LIVE || !sf || idx == begin {
                        wait();
                    }
                    let t = clock();
                    let base = 0x10000 + ping * bytes;
                    if sf {
                        if !LIVE || idx == begin {
                            if ROLE == 2 && H == 2 {
                                unpack(base, 0);
                            }
                            wait();
                        }
                        let u = clock();
                        expand = expand.wrapping_add(u.wrapping_sub(t));
                        if ROLE == 2 && H == 2 {
                            unpack(base + 9216, 256);
                        }
                        if ROLE == 2 && H == 3 {
                            for col in 0..width {
                                dot::<LIVE>(
                                    dst.as_ref().unwrap(),
                                    block * width + col,
                                    first,
                                    last,
                                    0,
                                    col,
                                );
                            }
                        }
                        if LIVE && ROLE == 0 && H == 0 {
                            channel.as_mut().unwrap().barrier();
                        }
                        wait();
                        if LIVE && ROLE == 2 && H == 2 && next < limit {
                            unpack(0x10000 + (1 - ping) * bytes, 0);
                        }
                        if ROLE == 2 && H == 3 {
                            for col in 0..width {
                                dot::<LIVE>(
                                    dst.as_ref().unwrap(),
                                    block * width + col,
                                    first,
                                    last,
                                    256,
                                    col,
                                );
                            }
                        }
                        wait();
                        compute = compute.wrapping_add(clock().wrapping_sub(u));
                    } else {
                        if LIVE && ROLE == 0 && H == 1 {
                            let q = channel.as_mut().unwrap();
                            let rep = if batch > 64 { 6 } else { 12 };
                            let groups = 120 / rep;
                            for i in 0..slices.div_ceil(2) {
                                let n = (slices - 2 * i).min(2) * 34816;
                                let peer = tt::Peer::new(
                                    block % groups * rep + tile % rep,
                                    loc(0x30000 + (block / groups * slices + i * 2) * 34816, n),
                                )
                                .ok()
                                .unwrap();
                                let _ =
                                    q.read(One, peer, loc(0xb8000 + i * 69632, n)).ok().unwrap();
                            }
                        }
                        let split = vector_rows;
                        // Each group of 32 lanes shares one SFPU word-pair layout.
                        let mut start = if ROLE == 4 { 0 } else { split };
                        let stop = if ROLE == 4 { split } else { 2048 };
                        while start < stop {
                            let half = base + (start & 32) * 288;
                            let col = start / 64;
                            let scale = half + (col / 8) * 256 + col % 8;
                            let packed = half + 1024 + col * 256;
                            if ROLE == 4 {
                                gather(scale, packed, start);
                            } else {
                                for lane in 0..8 {
                                    let i = lane * 4 + H;
                                    scalar(scale + 8 * i, packed + 8 * i, start + i);
                                }
                            }
                            start += 32;
                        }
                        if LIVE && ROLE == 0 && H == 1 {
                            channel.as_mut().unwrap().barrier();
                        }
                        wait();
                        let u = clock();
                        expand = expand.wrapping_add(u.wrapping_sub(t));
                        if ROLE >= 2 {
                            for slice in 0..slices {
                                let accum = if slice == 0 {
                                    acc
                                } else {
                                    loc(0x7c000 + slice * 16384, 16384)
                                };
                                let desc = Tile::new(
                                    Format::Bfp8,
                                    fidelity,
                                    512,
                                    Left::new(loc(0x19000, 34816)),
                                    Right::new(loc(
                                        if !LIVE {
                                            0x34000 + block * 34816
                                        } else {
                                            0xb8000 + slice * 34816
                                        },
                                        34816,
                                    )),
                                    Output::new(if first && !decode { accum } else { out }),
                                )
                                .ok()
                                .unwrap();
                                desc.pipeline(H, math, 1);
                                if ROLE == 4 && (decode || !first) {
                                    // First product is the initial accumulator. Later products add in place.
                                    let n = if decode { 64 } else { 4096 };
                                    let src = if decode {
                                        for i in 0..64 {
                                            ((0x2e000 + i * 4) as *mut u32).write(
                                                (0x22000 as *const u32)
                                                    .add(Tile::output_index(i, 0))
                                                    .read(),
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
                                        add(
                                            src,
                                            n as u32 * 4,
                                            if slice == 0 {
                                                0x2a000
                                            } else {
                                                0x7c000 + slice * 16384
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        wait();
                        compute = compute.wrapping_add(clock().wrapping_sub(u));
                    }

                    if LIVE && last {
                        let kind = arg >> 22 & 7;
                        if ROLE == 4 && !decode {
                            for c in 0..batch {
                                // Eight rows per face, residual columns are 256 words away.
                                let base = if c < 32 {
                                    0x2a000
                                } else {
                                    0x7c000 + c / 32 * 16384
                                };
                                let x = base + 4 * Tile::output_index(0, c % 32) as u32;
                                add_strided_halves(
                                    x,
                                    0x90000 + c * 256,
                                );
                            }
                        }
                        wait();
                        if ROLE == 0 && H == 1 {
                            let q = channel.as_mut().unwrap();
                            let row = job * 8 + bank;
                            for c in 0..batch {
                                let src =
                                    loc(if decode { 0x2a000 } else { 0x90000 + c * 256 }, 256);
                                let w = if kind == 4 {
                                    q.write(
                                        One,
                                        src,
                                        Dram::new(0, 0x4c00000 + row * 256, 256).ok().unwrap(),
                                    )
                                } else {
                                    q.write(
                                        One,
                                        src,
                                        tt::Peer::new(
                                            if decode && kind == 2 {
                                                row % 104
                                            } else {
                                                c % 64
                                            },
                                            loc(
                                                0x100000
                                                    + c / 64 * 0x28000
                                                    + (if decode && kind == 2 {
                                                        row / 104
                                                    } else {
                                                        row
                                                    }) * 256
                                                    + if split_q && block + 1 < count {
                                                        0x10000
                                                    } else {
                                                        0
                                                    },
                                                256,
                                            ),
                                        )
                                        .ok()
                                        .unwrap(),
                                    )
                                }
                                .ok()
                                .unwrap();
                                q.wait(w).ok().unwrap();
                            }
                        }
                        wait();
                    } else if ROLE == 0 && H == 1 && last {
                        let q = channel.as_mut().unwrap();
                        let size = if sf {
                            width * 256
                        } else if decode {
                            256
                        } else {
                            16384
                        };
                        let w = q
                            .write(
                                One,
                                loc(0x2a000, size),
                                Dram::new(bank, 0x20000000 + job * size, size).ok().unwrap(),
                            )
                            .ok()
                            .unwrap();
                        q.wait(w).ok().unwrap();
                    }
                    if last {
                        job += if split_q { 1 } else { 15 };
                    }
                    idx = next;
                    ping = 1 - ping;
                }
            };
            if ROLE < 2 {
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
            0 => reads,
            1 => expand,
            2 => compute,
            _ => elapsed,
        }
    }

    unsafe fn add(src: u32, bytes: u32, dst: u32) {
        unsafe {
            crate::tt_bare::trisc2::rvv::add_blocks(src, bytes, dst);
        }
    }
    // Logical opcodes through the Tensix instruction buffer.
    #[inline(always)]
    fn op(word: u32) {
        unsafe { crate::tt_bare::tensix::op(word) }
    }
    fn drain() {
        unsafe {
            crate::tt_bare::tensix::drain();
        }
    }
    #[inline(never)]
    fn unpack(base: u32, half: u32) {
        let cfg = |i: u32, v| unsafe { crate::tt_bare::tensix::cfg(i, v) };
        // Unpacker A, context 0, 32-bit passthrough, no source bank flip.
        for (i, v) in [
            (49, 0),
            (71, 0),
            (64, 0x100018),
            (65, 0x10048),
            (72, 0x808),
            (73, 0x13),
            (86, 0x100010),
        ] {
            cfg(i, v);
        }
        op(0xb2010000);
        op(0xb2050000);
        op(0xb20c0000);
        op(0xb21c0000);
        op(0x5e200000 | (767 << 10));
        op(0x5160000b);
        op(0x5460000f);
        for chunk in 0..3 {
            cfg(76, base / 16 - 1 + chunk * 192);
            cfg(84, 64 + half * 16 + chunk * 768);
            crate::tt_bare::fence();
            op(0x42000081);
            op(0xa2400006);
            drain();
        }
    }
    // Immediate shifts are signed 12-bit values.
    fn shift(r: u32, n: u32) {
        op(0x7a000001 | (r << 4) | ((n & 4095) << 12))
    }
    fn dot<const LIVE: bool>(
        dst: &tt::Dst,
        block: u32,
        first: bool,
        last: bool,
        half: u32,
        col: u32,
    ) {
        // SFPLUT coefficients (slope, intercept) in LUT8 format.
        op(0x71020090);
        op(0x711210ff);
        op(0x712210ff);
        op(0x714001c0);
        op(0x71503f00);
        let a = 160 + half / 128 + col * 4;
        if first {
            op(0x71700000);
            op(0x7274e000 + a);
        }
        // Replay six ops. r4/r5 remain live, r6 holds X, r7 the subtotal.
        op(0x04000063);
        op(0x7c000360);
        shift(6, 4090);
        op(0x7e006460);
        op(0x79000564);
        op(0x89000630);
        op(0x73340000);
        for j in 0..32 {
            op(0x71700000);
            for h in 0..2 {
                let ptr = 0x34000 + block * 2048 + j * 64 + h * 32;
                let load = 0x7033e000 + half + 16 + j * 4 + h * 2;
                unsafe { dot_nibbles::<LIVE>(ptr, load) }
            }
            // LUT maps 0x3f000000 + (s<<20) to 32*fp8(s), including subnormals.
            op(0x7033e000 + half + j / 4 * 2);
            shift(3, 24 - j % 4 * 8);
            shift(3, 4092);
            op(0x716007f0);
            op(0x7e003630);
            op(0x79000534);
            op(0x73340000);
            op(0x7063e000 + a);
            op(0x84073660);
            op(0x8f000000);
            op(0x7264e000 + a);
        }
        dst.wait();
        if last {
            for i in 0..32 {
                unsafe {
                    ((0x2a000 + col * 256 + half / 2 + i * 4) as *mut u32).write(dst.read(a, i));
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn add_strided_halves(x: u32, out: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "vsetivli zero,8,e32,m2,ta,ma","2:",
                "vlse32.v v8,({hi}),{stride}","vlse32.v v10,({lo}),{stride}",
                "vfadd.vv v8,v8,v10","vse32.v v8,({out})",
                "add {hi},{hi},{step}","add {lo},{lo},{step}",
                "addi {out},{out},32","bne {hi},{end},2b",".option pop",
                hi=inout(reg)x=>_,lo=inout(reg)x+1024=>_,
                out=inout(reg)out=>_,stride=in(reg)64u32,
                step=in(reg)2048u32,end=in(reg)x+16384
            );
        }
    }
    #[inline(always)]
    unsafe fn dot_nibbles<const LIVE: bool>(ptr: u32, load: u32) {
        use crate::tt_bare::tensix::isa::*;
        unsafe {
            core::arch::asm!(
                ".set nib,0",".rept 8",
                "lw {x},nib*4({ptr})","sw {load},0({fifo})",
                ".4byte {shift} + ((28 - nib*4)<<14)",
                ".4byte {play}",
                ".if {raw}","add {x},{x},{round}",
                "srli {x},{x},16","or {x},{x},{high}",".endif",
                "sw {x},0({fifo})",
                ".4byte {mad}",".set nib,nib+1",".endr",
                raw=const (!LIVE) as u32,x=out(reg) _,ptr=in(reg)ptr,load=in(reg)load,
                fifo=in(reg)0xffe40000u32,round=in(reg)32768u32,high=in(reg)load_imm(6,0,0x0),
                shift=const 0x7a000031u32.rotate_left(2),play=const replay(6,false).rotate_left(2),
                mad=const mad(3,6,7,7).rotate_left(2)
            )
        }
    }
    // Schedule independent loads before consuming L1 results.
    #[inline(never)]
    unsafe fn scalar(scale: u32, p: u32, r: u32) {
        unsafe {
            core::arch::asm!(
                "lbu {s},0({scale})",
                "lbu {a},0({p})","lbu {b},1({p})","lbu {c},2({p})","lbu {d},3({p})",
                "sh2add {s},{s},{meta}","lw {s},0({s})",
                "lbu {f},4({p})","lbu {g},5({p})","lbu {h},6({p})","lbu {i},7({p})",
                "sb {s},0({e})","srli {s},{s},8",
                "sh1add {a},{a},{s}","sh1add {b},{b},{s}","sh1add {c},{c},{s}","sh1add {d},{d},{s}",
                "lhu {a},0({a})","lhu {b},0({b})","lhu {c},0({c})","lhu {d},0({d})",
                "sh1add {f},{f},{s}","sh1add {g},{g},{s}","sh1add {h},{h},{s}","sh1add {i},{i},{s}",
                "lhu {f},0({f})","lhu {g},0({g})","lhu {h},0({h})","lhu {i},0({i})",
                "slli {b},{b},16","or {a},{a},{b}","sw {a},0({o})",
                "slli {d},{d},16","or {c},{c},{d}","sw {c},4({o})",
                "slli {g},{g},16","or {f},{f},{g}","sw {f},8({o})",
                "slli {i},{i},16","or {h},{h},{i}","sw {h},12({o})",
                s=out(reg) _,a=out(reg) _,b=out(reg) _,c=out(reg) _,d=out(reg) _,f=out(reg) _,g=out(reg) _,h=out(reg) _,i=out(reg) _,
                scale=in(reg)scale,meta=in(reg)0x28200u32,p=in(reg)p,e=in(reg)0x19000u32+r,o=in(reg)0x19800u32+16*r
            );
        }
    }
    // v0..v7 hold the eight normalized mantissa tables, v12 is zero.
    // The metadata contains (0x27000 + m*512)<<8 | exponent. Shift by 14
    // and subtract the bias to select an 8-byte gather/jump pair (no RVC).
    unsafe fn gather(scale: u32, p: u32, start: u32) {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "vsetivli zero,16,e8,m1,ta,ma",
                ".option norvc","lla {table},3f","sub {table},{table},{bias}",
                "vsetvli {s},zero,e8,m8,ta,ma","vle8.v v0,({lut})",
                "vsetivli zero,16,e8,m1,ta,ma","vmv.v.i v12,0",
                "vid.v v8","vsrl.vi v9,v8,1","vand.vi v10,v8,1","vsll.vi v10,v10,2",
                "2:",
                "lbu {s},0({scale})","slli {s},{s},2","add {s},{s},{meta}","lw {s},0({s})",
                "vle8.v v11,({p})",
                "sb {s},0({e})","srli {s},{s},14","add {s},{s},{table}",
                "vrgather.vv v13,v11,v9","vsrl.vv v14,v13,v10","vand.vi v14,v14,15",
                "jr {s}","3:",
                "vrgather.vv v15,v0,v14","j 4f",
                "vrgather.vv v15,v1,v14","j 4f",
                "vrgather.vv v15,v2,v14","j 4f",
                "vrgather.vv v15,v3,v14","j 4f",
                "vrgather.vv v15,v4,v14","j 4f",
                "vrgather.vv v15,v5,v14","j 4f",
                "vrgather.vv v15,v6,v14","j 4f",
                "vrgather.vv v15,v7,v14","j 4f",
                "vrgather.vv v15,v12,v14",
                "4:","vse8.v v15,({o})",
                "addi {scale},{scale},8","addi {e},{e},1","addi {p},{p},8","addi {o},{o},16",
                "bne {scale},{end},2b",".option pop",
                table=out(reg) _,bias=in(reg)(0x27000u32/64),lut=in(reg)0x28400u32,s=out(reg) _,
                scale=inout(reg)scale=>_,end=in(reg)scale+256,meta=in(reg)0x28200u32,
                p=inout(reg)p=>_,e=inout(reg)0x19000u32+start=>_,o=inout(reg)0x19800u32+start*16=>_
            );
        }
    }
}

#[cfg(not(target_arch = "riscv32"))]
// Broadcast one X slice at a time. Launch completion fences all receivers.
#[tt_bare::kernel]
pub fn distribute(tile: u32, hart: u32, count: u32) -> u32 {
    let sf = count >> 31 != 0;
    let decode = count & (1 << 21) != 0;
    let count = count & 63;
    let size = if sf {
        if decode { 2048 } else { 32768 }
    } else {
        34816
    };
    if tile == 0 && hart == 0 {
        unsafe {
            tt::transfers(tile, |q| {
                for i in 0..=count {
                    let (src, dst, len) = if i == count {
                        (0x4000000, 0x27000, 5312)
                    } else {
                        (0x4010000 + i * size, 0x34000 + i * size, size)
                    };
                    let buf = tt::Local::new(0x10000, len).unwrap();
                    let r = q
                        .read(
                            tt::Noc::Zero,
                            tt::Dram::new(if i == count { 0 } else { i % 8 }, src, len).unwrap(),
                            buf,
                        )
                        .unwrap();
                    q.wait(r).unwrap();
                    q.multicast(
                        tt::Noc::One,
                        buf,
                        tt::Mesh::ALL,
                        tt::Local::new(dst, len).unwrap(),
                        true,
                        tt::Axis::X,
                    )
                    .unwrap();
                }
            })
        }
    }
    if hart == 0 {
        unsafe {
            for i in 0..4 {
                ((0x29000 + i * 64) as *mut u32).write_volatile(0)
            }
        }
    }
    tile
}
#[cfg(not(target_arch = "riscv32"))]
pub fn tables() -> Vec<u8> {
    let mut t = crate::bfp8_nvfp4::tables();
    for m in 0..9 {
        for n in 0..16 {
            t.push(t[m * 512 + n * 2]);
        }
    }
    t.resize(5312, 0);
    t
}
#[cfg(not(target_arch = "riscv32"))]
/// M1 comparison layout only. Same block numbering as pack_sfpu.
pub fn pack_block(panel: &mut [u8], index: usize, b: &[u8; 8], s: u8) {
    assert_eq!(panel.len(), 18432);
    assert!(index < 2048 && s & 127 != 127);
    panel[index] = s & 127;
    let p = 2048 + index * 8;
    panel[p..p + 8].copy_from_slice(&b.map(|v| v ^ ((s & 128) | (s & 128) >> 4)));
}
#[cfg(not(target_arch = "riscv32"))]
/// Common SFPU and RVV 64×512 panel. Index = (K block)*64 + output row.
/// Each half has 1024 scale bytes followed by 8192 packed nibble bytes.
/// Move a negative scale sign into each nibble, preserving signed zero.
pub fn pack_sfpu(panel: &mut [u8], index: usize, b: &[u8; 8], s: u8) {
    assert_eq!(panel.len(), 18432);
    assert!(index < 2048 && s & 127 != 127);
    let j = index / 64;
    let panel = &mut panel[index % 64 / 32 * 9216..];
    let lane = index % 32;
    panel[j / 8 * 256 + lane * 8 + j % 8] = s & 127;
    let pos = 1024 + j * 256 + lane * 8;
    panel[pos..pos + 8].copy_from_slice(&b.map(|v| v ^ ((s & 128) | (s & 128) >> 4)));
}

/// Build per-tile arguments for the common packed layout. The same argument
/// for tile 0 can be passed to distribute (group count is ignored there).
/// Direct SFPU supports one or sixteen columns per launch. The matrix
/// pipeline uses a zero-padded 64-column right operand for prefill.
#[cfg(not(target_arch = "riscv32"))]
pub fn arguments(rows: usize, k: usize, batch: usize, direct: bool) -> [u32; 120] {
    assert!(rows.is_multiple_of(64) && rows > 0 && rows <= 1023 * 512);
    assert!(k.is_multiple_of(512) && (512..=19968).contains(&k));
    assert!(matches!(batch, 1 | 16 | 32 | 64) && (!direct || batch <= 16));
    std::array::from_fn(|t| {
        let groups = (rows / 64 + 7 - t % 8) / 8;
        (groups as u32) << 6
            | (k / 512) as u32
            | (5 << 16)
            | (u32::from(batch == 1) << 21)
            | (u32::from(direct) << 31)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvfp4::{fp4, fp8};

    fn lut3(bits: u32) -> f32 {
        let x = f32::from_bits(bits);
        let a = x.abs();
        (if a < 1. { a - 0.5 } else { a * 0.5 }).copysign(x)
    }

    #[test]
    fn exhaustive_fp4_fp8() {
        let t = tables();
        for s in 0..=255u8 {
            if s & 127 == 127 {
                assert!(fp8(s).is_nan());
                continue;
            }
            let scale = lut3(0x3f000000 + (u32::from(s & 127) << 20)) / 32.;
            assert_eq!(scale.to_bits(), fp8(s).abs().to_bits());
            let p = 4608 + usize::from(s & 127) * 4;
            let meta = u32::from_le_bytes(t[p..p + 4].try_into().unwrap());
            let table = ((meta >> 14) - 0x27000 / 64) / 8;
            assert!(table <= 8);
            for n in 0..16u8 {
                let b = n ^ ((s >> 4) & 8);
                let bits = (u32::from(b & 8) << 28) | (0x3f000000 + (u32::from(b & 7) << 22));
                let reference = fp4(n) * fp8(s);
                assert_eq!((2. * lut3(bits) * scale).to_bits(), reference.to_bits());
                // Matrix rounding is inherently lossy. Check every emitted
                // bit against the independently rounded fixed-exponent value.
                let e = if scale == 0. {
                    0
                } else {
                    ((scale * 6.).to_bits() >> 23) as u8
                };
                assert_eq!(meta as u8, e);
                let mag = (reference.abs() / 2f32.powi(i32::from(e) - 133)).round_ties_even() as u8;
                let byte = mag | if reference < 0. { 128 } else { 0 };
                assert_eq!(t[5120 + table as usize * 16 + usize::from(b)], byte);
            }
        }
    }

    #[test]
    fn panel_roundtrip() {
        let mut panel = [0; 64 * 512 * 9 / 16];
        for i in 0..2048 {
            pack_sfpu(
                &mut panel,
                i,
                &(i as u64).to_le_bytes(),
                (i % 127) as u8 | 128,
            );
        }
        for i in 0..2048 {
            let offset = |vector: usize| {
                (i / 32 % 2) * 9216 + vector / 2 * 256 + (i % 32) * 8 + vector % 2 * 4
            };
            let j = i / 64;
            assert_eq!(panel[offset(j / 4) + j % 4], (i % 127) as u8);
            let p = offset(8 + j * 2);
            assert_eq!(panel[p..p + 8], (i as u64).to_le_bytes().map(|b| b ^ 0x88));
        }
        let args = arguments(202048, 6656, 1, true);
        assert_eq!(
            args[..8].iter().map(|v| (v >> 6) & 1023).sum::<u32>() * 64,
            202048
        );
    }

    #[test]
    #[should_panic]
    fn reject_nan() {
        pack_sfpu(&mut [0; 18432], 0, &[0; 8], 255);
    }
}
