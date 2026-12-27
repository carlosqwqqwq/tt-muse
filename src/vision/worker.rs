//! RV32 worker. The only external memory interface is io(). L1 below
//! 0x20000 (including the decoder's persistent mesh gates) is reserved
//! except for our explicitly initialized barrier at 0x1b000.
use super::{hw_nvfp4, layout::*, ondevice_ops as fp, tt};
use tt::Noc::{One, Zero};
use tt::trisc2::rvv;

#[inline(never)]
fn io(t: u32, index: u32, addr: u32, local: u32, len: u32, write: bool) {
    // Direction separation is essential with 120 concurrent initiators.
    let noc = if write { One } else { Zero };
    assert!(addr >= R && addr <= END - len);
    unsafe {
        tt::transfers_on(t, noc, |q| {
            let mut offset = 0;
            while offset < len {
                let count = (len - offset).min(131072);
                let src = tt::Dram::via(bank(index), t / 7 % 3, addr + offset, count).unwrap();
                let dst = tt::Local::new(local + offset, count).unwrap();
                let _ = if write {
                    q.write(noc, dst, src)
                } else {
                    q.read(noc, src, dst)
                }
                .unwrap();
                offset += count;
            }
            q.barrier()
        });
    }
}
fn read(t: u32, i: u32, addr: u32, local: u32, len: u32) {
    io(t, i, addr, local, len, false)
}
fn write(t: u32, i: u32, addr: u32, local: u32, len: u32) {
    io(t, i, addr, local, len, true)
}
fn data(a: u32, n: u32) -> &'static mut [f32] {
    unsafe { core::slice::from_raw_parts_mut(a as *mut f32, n as usize) }
}
#[inline(never)]
fn pack_strided(src: u32, dst: u32, n: u32, stride: u32) {
    let end = src + n * 4;
    unsafe {
        core::arch::asm!(
            ".option push",".option arch,+f,+zve32f",
            "2:","vsetivli zero,16,e32,m4,ta,ma","vle32.v v4,({p})",
            "vfabs.v v8,v4","vsrl.vi v4,v4,31","vsll.vi v4,v4,28",
            "vadd.vx v8,v8,{bias}","vmax.vx v8,v8,zero","vor.vv v8,v8,v4",
            "vsetivli zero,16,e16,m2,ta,ma","vnsrl.wi v12,v8,13",
            "vsse16.v v12,({d}),{stride}","addi {p},{p},64","addi {d},{d},32",
            "bne {p},{end},2b",".option pop",
            p=inout(reg)src=>_,d=inout(reg)dst=>_,stride=in(reg)stride,end=in(reg)end,
            bias=in(reg)4096i32-(112<<23)
        );
    }
}
fn pack(a: u32, b: u32, n: u32) {
    pack_strided(a, b, n, 2)
}
// GEMM is a cartesian product of up to four resident left and four
// resident right panels per K step. The NoCs operate independently.
// PACR accumulates partial products in FP32 L1. Fusing GELU and FP16
// conversion here avoids storing a 560 MiB fc1 output at maximum M.
#[inline(never)]
fn gemm<const H: u32>(t: u32, op: u32, blocks: u32, gate: tt::Barrier) {
    let (x, y, k, n, step, act) = shape_of(op);
    let bm = if blocks * n >= 1440 {
        4
    } else if blocks * n >= 480 {
        2
    } else {
        1
    };
    let bn = if blocks * n >= 1920 {
        4
    } else if blocks * n >= 240 {
        2
    } else {
        1
    };
    let mut first = true;
    if H == 0 && op == UP {
        read(t, t, PARAM + 49152, 0x160000, 8960 * 4 + 64);
    }
    let bytes = step * 128;
    for job in (t..blocks.div_ceil(bm) * (n / bn)).step_by(120) {
        let m = job / (n / bn) * bm;
        let c = job % (n / bn) * bn;
        let rows = bm.min(blocks - m);
        for depth in (0..k).step_by(step as usize) {
            if H == 0 {
                for i in 0..rows {
                    read(
                        t,
                        m + i,
                        slab(x, m + i, k * 128) + depth * 128,
                        0x20000 + i * bytes,
                        bytes,
                    );
                }
                for j in 0..bn {
                    read(
                        t,
                        c + j,
                        slab(W, c + j, k * 128) + depth * 128,
                        0xa0000 + j * bytes,
                        bytes,
                    );
                }
            }
            for i in 0..rows {
                for j in 0..bn {
                    let dst = 0x120000 + (i * bn + j) * 16384;
                    hw_nvfp4::matrix_run::<H, true, false>(
                        gate,
                        0x20000 + i * bytes,
                        dst,
                        3,
                        depth != 0,
                        1,
                        true,
                        0xa0000 + j * bytes,
                        step / 16,
                        first,
                        1,
                    );
                    first = false;
                    if depth + step == k {
                        let len = if act { 8192 } else { 16384 };
                        let addr = slab(y, m + i, n * len) + (c + j) * len;
                        if act && H == 4 {
                            gelu(
                                dst,
                                0x170000,
                                if op == UP {
                                    0x160000 + (c + j) * 256
                                } else {
                                    0
                                },
                            );
                        }
                        if act {
                            gate.wait();
                            if H == 1 {
                                write(t, m + i, addr, 0x170000, len);
                            }
                        }
                        if !act && H == 1 {
                            write(t, m + i, addr, dst, len);
                        }
                    }
                }
            }
        }
    }
}

// GELU(x) = max(x,0) - |x| Phi(-|x|). Chebyshev interpolation
// at 13 nodes on [0,5], centered at 2.5. Fuse the face permutation.
#[inline(never)]
fn gelu(src: u32, dst: u32, bias: u32) {
    const COEF: [f32; 13] = [
        0.0155241633,
        -0.0375749195,
        0.0372406108,
        -0.0165959483,
        -0.000469938301,
        0.00448041303,
        -0.00199367665,
        2.32441288e-05,
        0.000221238249,
        -3.8530893e-05,
        -8.99538982e-06,
        2.03471722e-06,
        8.42094251e-08,
    ];
    let scale = if bias == 0 {
        1.0
    } else {
        data(0x160000 + 8960 * 4, 1)[0]
    };
    for f in 0..4 {
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "fmv.w.x ft0,{scale}","fmv.w.x ft1,{mid}","fmv.w.x ft2,zero",
                "vsetivli zero,16,e32,m4,ta,ma","vmv.v.i v0,0",
                "beqz {b},2f","vle32.v v0,({b})","2:",
                "vle32.v v4,({p})","vfmul.vf v4,v4,ft0","vfadd.vv v4,v4,v0",
                "vfabs.v v8,v4","vfsub.vf v8,v8,ft1","vfmin.vf v8,v8,ft1",
                "vfmax.vf v4,v4,ft2",
                "flw ft3,48({a})","vfmv.v.f v12,ft3",
                ".set ci,44",".rept 12","flw ft3,ci({a})","vfmv.v.f v16,ft3",
                "vfmadd.vv v12,v8,v16",".set ci,ci-4",".endr",
                "vfsub.vv v4,v4,v12",
                "vfabs.v v8,v4","vsrl.vi v4,v4,31","vsll.vi v4,v4,28",
                "vadd.vx v8,v8,{rnd}","vmax.vx v8,v8,zero","vor.vv v4,v8,v4",
                "vsetvli zero,zero,e16,m2,ta,ma","vnsrl.wi v20,v4,13","vse16.v v20,({d})",
                "vsetivli zero,16,e32,m4,ta,ma","addi {p},{p},64","addi {d},{d},32",
                "andi t0,{p},511","bnez t0,3f","addi {p},{p},1536","3:","bne {d},{end},2b",".option pop",
                scale=in(reg)scale.to_bits(),mid=in(reg)2.5f32.to_bits(),rnd=in(reg)4096i32-(112<<23),
                b=in(reg)if bias==0{0}else{bias+f*64},a=in(reg)COEF.as_ptr(),
                p=inout(reg)src+f*512=>_,d=inout(reg)dst+f*2048=>_,end=in(reg)dst+(f+1)*2048,out("t0") _
            );
        }
    }
}

pub fn run<const H: u32>(t: u32, a: u32) -> u32 {
    let sem = |i: u32| unsafe {
        tt::Semaphore::new(tt::Local::new(0x1b000 + i * 64, 64).unwrap()).unwrap()
    };
    let op = a & 255;
    let count = a >> 8;
    let gate = tt::Barrier::new(sem(0), sem(1), 5).unwrap();
    if op == 0 {
        if H == 0 {
            sem(0).swap(0);
            sem(1).swap(0);
        }
        if H == 2 {
            hw_nvfp4::init_packer();
        }
    } else if op >= EXPAND {
        expand(t, H, op - EXPAND, gate);
    } else if op <= PROJECT {
        gemm::<H>(t, op, count, gate);
    } else if op == LOCAL || op == FULL {
        attention::<H>(t, count, op == FULL, gate);
    } else if H == 4 {
        match op {
            ROTATE => rotate(t, count),
            RMS => rms(t, count),
            NORM | RESIDUAL | POST => norm(t, count, op),
            _ => unreachable!(),
        }
    }
    0
}

// Undo PACR's 8-row by 16-channel faces into one contiguous row.
fn gather(src: u32, row: u32, c: u32, dst: u32, width: u32) {
    for j in (0..width).step_by(16) {
        unsafe {
            rvv::copy_words(src + face(row, c + j) * 4, dst + j * 4, 16);
        }
    }
}

fn norm(t: u32, count: u32, op: u32) {
    const A: u32 = 0x20000;
    const B: u32 = 0x80000;
    const C: u32 = 0xe0000;
    const P: u32 = 0x120000;
    let parts = if op == POST { 1 } else { 8 };
    let rows = 64 / parts;
    if t >= count * parts {
        return;
    }
    read(t, t, PARAM, P, 3 * 6144);
    data(P + 18432, 1536).fill(1.);
    for job in (t..count * parts).step_by(120) {
        let m = job / parts;
        let start = job % parts * rows;
        let addr = slab(R, m, ROWS * 4) + start * 6144;
        read(t, m, addr, A, rows * 6144);
        if op != NORM {
            for c in 0..24 {
                read(
                    t,
                    m,
                    slab(Z, m, ROWS * 4) + c * 16384 + start * 256,
                    B + c * 16384,
                    rows * 256,
                );
            }
            for r in 0..rows {
                gather(B, r, 0, C, 1536);
                fp::residual_add(data(C, 1536), data(P + 12288, 1536));
                fp::residual_add(data(A + r * 6144, 1536), data(C, 1536));
            }
            if op != POST {
                write(t, m, addr, A, rows * 6144);
            }
        }
        for r in 0..rows {
            let x = data(A + r * 6144, 1536);
            let mean = fp::div(fp::dot(x, data(P + 18432, 1536)), 1536.);
            unsafe {
                core::arch::asm!(
                    ".option push",".option arch,+f,+zve32f","fmv.w.x ft0,{mean}",
                    "vsetvli t0,zero,e32,m8,ta,ma","2:","vle32.v v0,({p})",
                    "vfsub.vf v0,v0,ft0","vse32.v v0,({p})","addi {p},{p},128",
                    "bne {p},{end},2b",".option pop",
                    p=inout(reg)x.as_mut_ptr()=>_,end=in(reg)A+(r+1)*6144,mean=in(reg)mean.to_bits(),out("t0") _
                );
            }
            let inv = fp::inverse_rms(fp::sum_sq_slice(x), 1536, fp::Norm::Direct);
            fp::apply_norm_slice(x, data(P, 1536), inv, fp::Norm::Direct);
            fp::residual_add(x, data(P + 6144, 1536));
        }
        if op == POST {
            // Channel-major 2x2 merge. Each slab owns 16 of the
            // 64 output rows, hence one disjoint quarter per face.
            for r in 0..16 {
                for c in 0..1536 {
                    for p in 0..4 {
                        let v = data(A + ((r * 4 + p) * 1536 + c) * 4, 1)[0];
                        data(B + ((c / 4 * 16 + r) * 16 + c % 4 * 4 + p) * 4, 1)[0] = v;
                    }
                }
            }
            pack(B, C, ROWS);
            for f in 0..384 {
                let base = slab(Y, m / 4, 64 * 6144 * 2) + f * 2048;
                write(t, m / 4, base + m % 4 * 512, C + f * 512, 512);
                if m + 1 == count && m % 4 < 3 {
                    data(A, 384).fill(0.);
                    write(t, m / 4, base + (m % 4 + 1) * 512, A, (3 - m % 4) * 512);
                }
            }
        } else {
            for f in 0..96 {
                for r in 0..rows {
                    pack(A + r * 6144 + f * 64, C + r * 32, 16);
                }
                write(
                    t,
                    m,
                    slab(X, m, ROWS * 2) + f * 2048 + start * 32,
                    C,
                    rows * 32,
                );
            }
        }
    }
}

fn rms(t: u32, count: u32) {
    for job in (t..count * 8).step_by(120) {
        let m = job / 8;
        let group = job % 8;
        for c in 0..104 {
            read(
                t,
                m,
                slab(Z, m, 64 * 6656 * 4) + c * 16384 + group * 2048,
                0x20000 + c * 2048,
                2048,
            );
        }
        for r in 0..8 {
            let y = 0x60000 + r * 26624;
            for c in 0..416 {
                unsafe {
                    rvv::copy_words(0x20000 + c * 512 + r * 64, y + c * 64, 16);
                }
            }
            let x = data(y, 6656);
            let inv = fp::inverse_rms(fp::sum_sq_slice(x), 6656, fp::Norm::Scaleless);
            fp::apply_norm_slice(x, &[], inv, fp::Norm::Scaleless);
        }
        write(
            t,
            m,
            slab(R, m, 64 * 6656 * 4) + group * 8 * 26624,
            0x60000,
            8 * 26624,
        );
    }
}

fn rotate(t: u32, count: u32) {
    const A: u32 = 0x20000;
    const B: u32 = 0x30000;
    const C: u32 = 0x40000;
    const P: u32 = 0x50000;
    const TRIG: u32 = 0x60000;
    read(t, t, PARAM + 24576, P, 3 * 6144);
    for job in (t..count * 16).step_by(120) {
        let m = job / 16;
        let h = job % 16;
        read(t, m, slab(ANGLES, m, 64 * 384), TRIG, 64 * 384);
        data(C, HEAD_BYTES / 4).fill(0.);
        for part in 0..3 {
            let col = h * 96;
            let addr = slab(Y, m, ROWS * 12) + part * ROWS * 4 + col / 64 * 16384;
            read(t, m, addr, A, 32768);
            for r in 0..64 {
                gather(A, r, col % 64, B, 96);
                fp::residual_add(data(B, 96), data(P + part * 6144 + col * 4, 96));
                if part < 2 {
                    unsafe {
                        core::arch::asm!(
                            ".option push",".option arch,+f,+zve32f","vsetivli zero,16,e32,m4,ta,ma",
                            "2:","vle32.v v0,({u})","vle32.v v4,({v})",
                            "vle32.v v8,({s})","vle32.v v12,({c})",
                            "vfmul.vv v16,v0,v12","vfmul.vv v20,v4,v12",
                            "vfnmsac.vv v16,v4,v8","vfmacc.vv v20,v0,v8",
                            "vse32.v v16,({u})","vse32.v v20,({v})",
                            "addi {u},{u},64","addi {v},{v},64","addi {s},{s},64","addi {c},{c},64",
                            "bne {u},{end},2b",".option pop",
                            u=inout(reg)B=>_,v=inout(reg)B+192=>_,end=in(reg)B+192,
                            s=inout(reg)TRIG+r*384=>_,c=inout(reg)TRIG+r*384+192=>_
                        );
                    }
                }
                for f in 0..6 {
                    let src = B + 64 * f;
                    if part == 0 {
                        pack(src, C + f * 2048 + r * 32, 16);
                    } else if part == 1 {
                        let dst = C + 12288 + f * 2048 + r / 16 * 512;
                        pack_strided(src, dst + r % 16 * 2, 16, 32);
                    } else {
                        pack(
                            src,
                            C + 24576 + f / 4 * 8192 + r / 16 * 2048 + f % 4 * 512 + r % 16 * 32,
                            16,
                        );
                    }
                }
            }
        }
        write(
            t,
            m,
            slab(Z, m, 16 * HEAD_BYTES) + h * HEAD_BYTES,
            C,
            HEAD_BYTES,
        );
    }
}

// One tile owns 64 queries of one head. Stream up to 16 key blocks
// per step and rescale the running numerator and denominator together.
// Score memory is constant in image size, including full attention.
const Q: u32 = 0x20000;
const K: u32 = 0x24000;
const V: u32 = 0x60000;
const SCORES: u32 = 0xa0000;
const PROB: u32 = 0xe0000;
const PV: u32 = 0x100000;
const STATE: u32 = 0x110000;
const TMP: u32 = 0x120000;
const ACC: u32 = 0x130000;

// Walk PACR's four faces directly. Rows start at 64-byte intervals,
// faces at 512 and blocks at 16384. Compute max and sum in FP32.
// 2^10 headroom on P keeps small probabilities out of the FP16
// subnormal range. The final reciprocal undoes this exact scale.
#[inline(never)]
fn probabilities(valid: u32, depth: u32, first: bool) {
    const C: [f32; 10] = [
        0.102062076,
        core::f32::consts::LOG2_E,
        12582912.,
        -80.,
        0.001339529,
        0.00967076,
        0.05550341,
        0.24022212,
        core::f32::consts::LN_2,
        1.,
    ];
    for r in 0..64 {
        let state = data(STATE + r * 16, 4);
        for c in valid..depth {
            data(SCORES + face(r, c) * 4, 1)[0] = -1e30;
        }
        let old = if first { f32::NEG_INFINITY } else { state[0] };
        let (peak, sum): (u32, u32);
        let src = SCORES + face(r, 0) * 4;
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f",
                "flw ft0,0({c})","flw ft1,4({c})","flw ft2,8({c})","flw ft3,12({c})",
                "flw ft4,16({c})","flw ft5,20({c})","flw ft6,24({c})",
                "flw ft7,28({c})","flw fa0,32({c})","flw fa1,36({c})",
                "vsetivli zero,16,e32,m4,ta,ma","vmv.s.x v0,{old}",
                "mv {p},{src}","vmv.v.x v4,{min}",
                "2:",".rept 4","vle32.v v8,({p})","vfmax.vv v4,v4,v8","addi {p},{p},512",".endr",
                "add {p},{p},{gap}","bne {p},{end},2b",
                "vfmul.vf v4,v4,ft0","vfredmax.vs v0,v4,v0","vmv.x.s {peak},v0",
                "fmv.w.x fa2,{peak}","vmv.v.i v24,0","mv {p},{src}",
                "3:","li t0,4","4:",
                "vle32.v v4,({p})","vfmul.vf v4,v4,ft0","vfsub.vf v4,v4,fa2",
                "vfmax.vf v4,v4,ft3","vfmul.vf v4,v4,ft1",
                "vfadd.vf v8,v4,ft2","vfsub.vf v12,v8,ft2","vfsub.vv v4,v4,v12",
                "vsll.vi v8,v8,23",
                "vfmv.v.f v16,ft4","vfmv.v.f v20,ft5","vfmadd.vv v16,v4,v20",
                "vfmv.v.f v20,ft6","vfmadd.vv v16,v4,v20",
                "vfmv.v.f v20,ft7","vfmadd.vv v16,v4,v20",
                "vfmv.v.f v20,fa0","vfmadd.vv v16,v4,v20",
                "vfmv.v.f v20,fa1","vfmadd.vv v16,v4,v20",
                "vadd.vv v16,v16,v8","vfadd.vv v24,v24,v16",
                "vadd.vx v16,v16,{bias}","vmax.vx v16,v16,zero",
                "vsetivli zero,16,e16,m2,ta,ma","vnsrl.wi v28,v16,13","vse16.v v28,({dst})",
                "vsetivli zero,16,e32,m4,ta,ma","addi {p},{p},512","add {dst},{dst},{stride}",
                "addi t0,t0,-1","bnez t0,4b","add {p},{p},{gap}","bne {p},{end},3b",
                "vmv.s.x v0,zero","vfredosum.vs v0,v24,v0","vmv.x.s {sum},v0",".option pop",
                old=in(reg)old.to_bits(),min=in(reg)f32::NEG_INFINITY.to_bits(),
                c=in(reg)C.as_ptr(),src=in(reg)src,end=in(reg)src+depth*256,
                dst=inout(reg)PROB+r*32=>_,bias=in(reg)4096i32-(102<<23),
                stride=in(reg)2048u32,gap=in(reg)14336u32,p=out(reg)_,out("t0") _,
                peak=out(reg)peak,sum=lateout(reg)sum,
            );
        }
        let (max, sum) = (f32::from_bits(peak), f32::from_bits(sum));
        let alpha = if first {
            0.
        } else {
            fp::exp(fp::sub(old, max))
        };
        state[0] = max;
        state[1] = if first {
            sum
        } else {
            fp::madd(state[1], alpha, sum)
        };
        state[2] = alpha;
    }
}
#[inline(never)]
fn update(first: bool, last: bool) {
    for r in 0..64 {
        let state = data(STATE + r * 16, 4);
        let a = ACC + r * 384;
        gather(PV, r, 0, TMP, 96);
        unsafe {
            if first {
                rvv::copy_words(TMP, a, 96);
            } else {
                rvv::combine(data(a, 96), data(TMP, 96), state[2], 1.);
            }
            if last {
                rvv::scale(a, 96, fp::div(1. / 1024., state[1]));
                for f in 0..6 {
                    pack(a + f * 64, PROB + f * 2048 + r * 32, 16);
                }
            }
        }
    }
}
#[inline(never)]
fn attention<const H: u32>(t: u32, n: u32, full: bool, gate: tt::Barrier) {
    let mut first = true;
    if H == 0 && !full {
        read(t, t, PARAM + 90112, 0x150000, 1024);
    }
    gate.wait();
    for job in (t..n.div_ceil(64) * 16).step_by(120) {
        let m = job / 16;
        let h = job % 16;
        let addr = |b| slab(Z, b, 16 * HEAD_BYTES) + h * HEAD_BYTES;
        if H == 0 {
            read(t, m, addr(m), Q, 12288);
        }
        let range = if full {
            n
        } else {
            unsafe { ((0x150000 + m * 4) as *const u32).read_volatile() }
        };
        let len = range & 65535;
        for start in (0..len).step_by(1024) {
            let valid = (len - start).min(1024);
            let blocks = valid.div_ceil(64);
            // Eight panels select the decoder's special QK path.
            let padded = if blocks == 2 { 3 } else { blocks };
            if H == 0 {
                for i in 0..blocks {
                    let b = (range >> 16) + start / 64 + i;
                    read(t, b, addr(b) + 12288, K + i * 12288, 12288);
                    for half in 0..2 {
                        read(
                            t,
                            b,
                            addr(b) + 24576 + half * 8192,
                            V + half * 131072 + i * 8192,
                            8192,
                        );
                    }
                }
                if padded > blocks {
                    for half in 0..2 {
                        data(V + half * 131072 + blocks * 8192, 2048).fill(0.);
                    }
                }
            }
            for i in 0..blocks {
                hw_nvfp4::matrix_run::<H, true, false>(
                    gate,
                    Q,
                    SCORES + i * 16384,
                    3,
                    false,
                    1,
                    true,
                    K + i * 12288,
                    6,
                    first,
                    1,
                );
                first = false;
            }
            if H == 4 {
                probabilities(valid, padded * 64, start == 0);
            }
            for half in 0..2 {
                hw_nvfp4::matrix_run::<H, true, false>(
                    gate,
                    PROB,
                    PV + half * 16384,
                    3,
                    false,
                    1,
                    true,
                    V + half * 131072,
                    padded * 4,
                    false,
                    1,
                );
            }
            if H == 4 {
                let last = start + valid == len;
                update(start == 0, last);
                if last {
                    write(t, m, slab(X, m, ROWS * 2) + h * 12288, PROB, 12288);
                }
            }
            gate.wait();
        }
    }
}

// BRISC fetches a checkpoint page. Three TRISCs convert disjoint
// 16-channel faces. NCRISC writes the complete 32 KiB panel.
#[inline(never)]
fn expand(t: u32, h: u32, op: u32, gate: tt::Barrier) {
    const LUT: u32 = 0x20000;
    const RAW: u32 = 0x40000;
    const PANEL: u32 = 0x50000;
    let (_, _, k, n, _, _) = shape_of(op);
    let nv = op == UP;
    if h == 0 {
        if nv {
            read(t, t, TABLE + 131072, LUT, 8192);
        } else {
            read(t, t, TABLE, LUT, 131072);
        }
    }
    let pages = k / 256;
    let bytes = page(op);
    for job in (t..n * pages).step_by(120) {
        let group = job % n;
        let i = job / n;
        if h == 0 {
            read(
                t,
                group,
                slab(COMPRESSED, group, pages * bytes) + i * bytes,
                RAW,
                bytes,
            );
        }
        gate.wait();
        if h >= 2 {
            let byte = |i: u32| unsafe { ((RAW + i) as *const u8).read() as u32 };
            for f in (h - 2..64).step_by(3) {
                for r in 0..16 {
                    let ix = (f % 4 * 16 + r) * 16 + f / 4;
                    let dst = PANEL + f * 512 + r * 2;
                    let emit = |p: u32, x: u32| unsafe {
                        let v = ((LUT + x * 2) as *const u16).read();
                        ((dst + p * 32) as *mut u16).write(v);
                    };
                    if nv {
                        let a = byte(ix) * 16;
                        for p in 0..8 {
                            let v = byte(1024 + ix * 8 + p);
                            emit(p * 2, a + (v & 15));
                            emit(p * 2 + 1, a + (v >> 4));
                        }
                    } else {
                        let a = byte(ix / 2) * 256;
                        for p in 0..16 {
                            emit(p, a + byte(512 + ix * 16 + p));
                        }
                    }
                }
            }
        }
        gate.wait();
        if h == 1 {
            write(t, group, slab(W, group, k * 128) + i * 32768, PANEL, 32768);
        }
    }
}
