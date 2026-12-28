//! RV32 worker. The only external memory interface is io(). L1 below
//! 0x20000 (including the decoder's persistent mesh gates) is reserved
//! except for our explicitly initialized barriers at 0x1b000..0x1b100.
use super::{layout::*, ondevice_ops as fp, sfpu, tt};
use tt::Noc::{One, Zero};
use tt::trisc2::rvv;

#[inline(never)]
fn enqueue(
    q: &mut tt::Transfers,
    noc: tt::Noc,
    t: u32,
    index: u32,
    addr: u32,
    local: u32,
    len: u32,
    write: bool,
) {
    if write {
        assert!(addr >= R && addr <= END - len);
    } else {
        assert!((addr >= R && addr <= END - len) || res_slot_contains(addr, len));
    }
    let mut offset = 0;
    while offset < len {
        let count = (len - offset).min(131072);
        let src = tt::Dram::via(bank(index), t / 7 % 3, addr + offset, count).unwrap();
        let dst = tt::Local::new(local + offset, count).unwrap();
        let res = if write {
            q.write(noc, dst, src)
        } else {
            q.read(noc, src, dst)
        };
        if res.is_err() {
            q.barrier();
            let _ = if write {
                q.write(noc, dst, src)
            } else {
                q.read(noc, src, dst)
            }
            .unwrap();
        }
        offset += count;
    }
}

#[inline(never)]
fn with_noc(t: u32, noc: tt::Noc, f: &mut dyn FnMut(&mut tt::Transfers)) {
    unsafe {
        tt::transfers_on(t, noc, |q| {
            f(q);
            q.barrier()
        });
    }
}

#[inline(never)]
fn io(t: u32, index: u32, addr: u32, local: u32, len: u32, write: bool) {
    // Direction separation is essential with 120 concurrent initiators.
    let noc = if write { One } else { Zero };
    with_noc(t, noc, &mut |q| enqueue(q, noc, t, index, addr, local, len, write));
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

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gemm_read_step(
    t: u32,
    w_base: u32,
    x: u32,
    k: u32,
    bytes: u32,
    slot: u32,
    m: u32,
    c: u32,
    rows: u32,
    bm: u32,
    bn: u32,
    depth: u32,
) {
    with_noc(t, Zero, &mut |q| {
        for i in 0..rows {
            enqueue(
                q,
                Zero,
                t,
                m + i,
                slab(x, m + i, k * 128) + depth * 128,
                slot + i * bytes,
                bytes,
                false,
            );
        }
        for j in 0..bn {
            enqueue(
                q,
                Zero,
                t,
                c + j,
                slab(w_base, c + j, k * 128) + depth * 128,
                slot + (bm + j) * bytes,
                bytes,
                false,
            );
        }
    });
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gemm_read_w(t: u32, k: u32, bytes: u32, dst: u32, c: u32, bn: u32, depth: u32) {
    with_noc(t, Zero, &mut |q| {
        for j in 0..bn {
            enqueue(
                q,
                Zero,
                t,
                c + j,
                slab(W, c + j, k * 128) + depth * 128,
                dst + j * bytes,
                bytes,
                false,
            );
        }
    });
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gemm_write_out(
    t: u32,
    y: u32,
    n: u32,
    len: u32,
    base: u32,
    pm: u32,
    pc: u32,
    prows: u32,
    bn: u32,
) {
    with_noc(t, One, &mut |q| {
        for i in 0..prows {
            for j in 0..bn {
                let addr = slab(y, pm + i, n * len) + (pc + j) * len;
                enqueue(
                    q,
                    One,
                    t,
                    pm + i,
                    addr,
                    base + (i * bn + j) * len,
                    len,
                    true,
                );
            }
        }
    });
}

fn gemm_tile(op: u32, blocks: u32, n: u32) -> (u32, u32) {
    if op == DOWN && blocks >= 96 {
        return (8, 4);
    }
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
    (bm, bn)
}

fn use_resx(op: u32, blocks: u32) -> bool {
    (op == UP || op == QKV) && blocks >= 32
}

fn resx_chunk(op: u32) -> u32 {
    if op == UP { 20 } else { 12 }
}

// Resident-X GEMM for K=1536 (UP/QKV): keeps 4 full X blocks (768 KiB) in L1
// across 12..20 weight columns, slashing X DRAM traffic by 3..5x.
const RX_X: u32 = 0x20000;        // 4 * 192 KiB = 768 KiB -> 0xe0000
const RX_W0: u32 = 0xe0000;       // 2 * 48 KiB = 96 KiB -> 0xf8000
const RX_W1: u32 = 0xf8000;       // 2 * 48 KiB = 96 KiB -> 0x110000
const RX_DST0: u32 = 0x110000;    // 8 * 16 KiB = 128 KiB -> 0x130000
const RX_DST1: u32 = 0x130000;    // 8 * 16 KiB = 128 KiB -> 0x150000 (QKV pong; UP uses GELU+BIAS)
const RX_GELU: u32 = 0x130000;    // 8 * 8 KiB = 64 KiB -> 0x140000
const RX_BIAS: u32 = 0x140000;    // 36 KiB -> 0x149000

#[inline(never)]
fn gemm_resx_fe(t: u32, h: u32, op: u32, blocks: u32, gate5: tt::Barrier, gate3: tt::Barrier) {
    let (x, y, k, n, step, act) = shape_of(op);
    let chunk = resx_chunk(op);
    let n_chunks = n / chunk;
    let sub_steps = chunk / 2;
    let steps = k / step; // 4
    let bytes = step * 128; // 48 KiB
    let len = if act { 8192 } else { 16384 };

    if h == 0 && op == UP {
        read(t, t, PARAM + 49152, RX_BIAS, 8960 * 4 + 64);
    }

    let mut first = true;
    let mut prev: Option<(u32, u32, u32, u32)> = None;
    for job in (t..blocks.div_ceil(4) * n_chunks).step_by(120) {
        let m = job / n_chunks * 4;
        let c0 = job % n_chunks * chunk;
        let rows = 4u32.min(blocks - m);
        if h == 0 {
            with_noc(t, Zero, &mut |q| {
                for i in 0..rows {
                    enqueue(q, Zero, t, m + i, slab(x, m + i, k * 128), RX_X + i * (k * 128), k * 128, false);
                }
                for j in 0..2 {
                    enqueue(q, Zero, t, c0 + j, slab(W, c0 + j, k * 128), RX_W0 + j * bytes, bytes, false);
                }
            });
        }
        if h == 1
            && let Some((pm, pc, prows, pbuf)) = prev
        {
            gemm_write_out(t, y, n, len, pbuf, pm, pc, prows, 2);
        }
        prev = None;
        gate5.wait();

        for sub in 0..sub_steps {
            let c = c0 + sub * 2;
            let out_buf = if act {
                RX_GELU
            } else if sub & 1 == 0 {
                RX_DST0
            } else {
                RX_DST1
            };
            for s in 0..steps {
                let w_cur = if (sub * steps + s) & 1 == 0 { RX_W0 } else { RX_W1 };
                let w_nxt = if (sub * steps + s) & 1 == 0 { RX_W1 } else { RX_W0 };
                if h == 0 {
                    if s + 1 < steps {
                        gemm_read_w(t, k, bytes, w_nxt, c, 2, (s + 1) * step);
                    } else if sub + 1 < sub_steps {
                        gemm_read_w(t, k, bytes, w_nxt, c + 2, 2, 0);
                    }
                }
                if h == 1
                    && s == 0
                    && let Some((pm, pc, prows, pbuf)) = prev
                {
                    gemm_write_out(t, y, n, len, pbuf, pm, pc, prows, 2);
                }
                if h >= 2 {
                    for i in 0..rows {
                        for j in 0..2 {
                            sfpu::vision_matrix_fe(
                                h,
                                gate3,
                                RX_X + i * (k * 128) + s * bytes,
                                3,
                                w_cur + j * bytes,
                                step / 16,
                                first,
                            );
                            first = false;
                        }
                    }
                }
                gate5.wait();
            }
            prev = Some((m, c, rows, out_buf));
        }
    }
    if h == 1
        && let Some((pm, pc, prows, pbuf)) = prev
    {
        gemm_write_out(t, y, n, len, pbuf, pm, pc, prows, 2);
    }
    gate5.wait();
}

#[inline(never)]
fn gemm_resx_pack(t: u32, op: u32, blocks: u32, gate5: tt::Barrier, gate3: tt::Barrier) {
    let (_, _, k, n, step, act) = shape_of(op);
    let chunk = resx_chunk(op);
    let n_chunks = n / chunk;
    let sub_steps = chunk / 2;
    let steps = k / step;

    for job in (t..blocks.div_ceil(4) * n_chunks).step_by(120) {
        let m = job / n_chunks * 4;
        let c0 = job % n_chunks * chunk;
        let rows = 4u32.min(blocks - m);
        gate5.wait();
        let scale = if op == UP {
            data(RX_BIAS + 8960 * 4, 1)[0]
        } else {
            1.0
        };
        for sub in 0..sub_steps {
            let c = c0 + sub * 2;
            let dst_base = if act || (sub & 1 == 0) {
                RX_DST0
            } else {
                RX_DST1
            };
            for s in 0..steps {
                let last_act = s + 1 == steps && act;
                for i in 0..rows {
                    for j in 0..2 {
                        let dst = dst_base + (i * 2 + j) * 16384;
                        let gelu_dst = RX_GELU + (i * 2 + j) * 8192;
                        let bias_addr = if op == UP { RX_BIAS + (c + j) * 256 } else { 0 };
                        sfpu::vision_matrix_pack(
                            gate3,
                            dst,
                            s != 0,
                            if last_act { 2 } else { 0 },
                            bias_addr,
                            gelu_dst,
                            scale,
                        );
                    }
                }
                gate5.wait();
            }
        }
    }
    gate5.wait();
}

// Double-buffered GEMM frontend (harts 0..3): NoC reads/writes + Unpack + FPU.
#[inline(never)]
fn gemm_fe(t: u32, h: u32, op: u32, blocks: u32, resident: bool, gate5: tt::Barrier, gate3: tt::Barrier) {
    if use_resx(op, blocks) {
        gemm_resx_fe(t, h, op, blocks, gate5, gate3);
        return;
    }
    let w_base = if resident && op >= ADAPT { res_adapter_addr(op) } else { W };
    let (x, y, k, n, step, act) = shape_of(op);
    let (bm, bn) = gemm_tile(op, blocks, n);
    let bytes = step * 128;
    let slot_stride = (bm + bn) * bytes;
    const SLOT0: u32 = 0x20000;
    let slot1 = SLOT0 + slot_stride;
    let dst_base = if bm > 4 { SLOT0 + 2 * slot_stride } else { 0x100000 };
    const BIAS: u32 = 0x140000;
    const GELU_OUT: u32 = 0x149000;
    let steps = k / step;
    let len = if act { 8192 } else { 16384 };
    let out_base = if act { GELU_OUT } else { dst_base };
    let phases = 3;

    if h == 0 && op == UP {
        read(t, t, PARAM + 49152, BIAS, 8960 * 4 + 64);
    }

    let mut first = true;
    let mut prev: Option<(u32, u32, u32)> = None;
    for job in (t..blocks.div_ceil(bm) * (n / bn)).step_by(120) {
        let m = job / (n / bn) * bm;
        let c = job % (n / bn) * bn;
        let rows = bm.min(blocks - m);
        if h == 0 {
            gemm_read_step(t, w_base, x, k, bytes, SLOT0, m, c, rows, bm, bn, 0);
        }
        if h == 1
            && let Some((pm, pc, prows)) = prev
        {
            gemm_write_out(t, y, n, len, out_base, pm, pc, prows, bn);
        }
        gate5.wait();

        for s in 0..steps {
            let cur = if s & 1 == 0 { SLOT0 } else { slot1 };
            let nxt = if s & 1 == 0 { slot1 } else { SLOT0 };
            if h == 0 && s + 1 < steps {
                gemm_read_step(t, w_base, x, k, bytes, nxt, m, c, rows, bm, bn, (s + 1) * step);
            }
            if h >= 2 {
                for i in 0..rows {
                    for j in 0..bn {
                        sfpu::vision_matrix_fe(
                            h,
                            gate3,
                            cur + i * bytes,
                            phases,
                            cur + (bm + j) * bytes,
                            step / 16,
                            first,
                        );
                        first = false;
                    }
                }
            }
            gate5.wait();
        }
        prev = Some((m, c, rows));
    }
    if h == 1
        && let Some((pm, pc, prows)) = prev
    {
        gemm_write_out(t, y, n, len, out_base, pm, pc, prows, bn);
    }
    gate5.wait();
}

// Double-buffered GEMM packer (TRISC2 / hart 4): PACR + fused SFPU GELU.
#[inline(never)]
fn gemm_pack(t: u32, op: u32, blocks: u32, gate5: tt::Barrier, gate3: tt::Barrier) {
    if use_resx(op, blocks) {
        gemm_resx_pack(t, op, blocks, gate5, gate3);
        return;
    }
    let (_, _, k, n, step, act) = shape_of(op);
    let (bm, bn) = gemm_tile(op, blocks, n);
    let bytes = step * 128;
    let dst_base = if bm > 4 { 0x20000 + 2 * (bm + bn) * bytes } else { 0x100000 };
    const BIAS: u32 = 0x140000;
    const GELU_OUT: u32 = 0x149000;
    let steps = k / step;

    for job in (t..blocks.div_ceil(bm) * (n / bn)).step_by(120) {
        let m = job / (n / bn) * bm;
        let c = job % (n / bn) * bn;
        let rows = bm.min(blocks - m);
        gate5.wait();
        let scale = if op == UP {
            data(BIAS + 8960 * 4, 1)[0]
        } else {
            1.0
        };
        for s in 0..steps {
            let last_act = s + 1 == steps && act;
            for i in 0..rows {
                for j in 0..bn {
                    let dst = dst_base + (i * bn + j) * 16384;
                    let gelu_dst = GELU_OUT + (i * bn + j) * 8192;
                    let bias_addr = if op == UP { BIAS + (c + j) * 256 } else { 0 };
                    sfpu::vision_matrix_pack(
                        gate3,
                        dst,
                        s != 0,
                        if last_act { 2 } else { 0 },
                        bias_addr,
                        gelu_dst,
                        scale,
                    );
                }
            }
            gate5.wait();
        }
    }
    gate5.wait();
}

fn gates() -> (tt::Barrier, tt::Barrier) {
    let sem = |i: u32| unsafe {
        tt::Semaphore::new(tt::Local::new(0x1b000 + i * 64, 64).unwrap()).unwrap()
    };
    (
        tt::Barrier::new(sem(0), sem(1), 5).unwrap(),
        tt::Barrier::new(sem(2), sem(3), 3).unwrap(),
    )
}

pub fn run_fe(t: u32, h: u32, a: u32) -> u32 {
    let op = a & 255;
    let count = a >> 8;
    let (gate5, gate3) = gates();
    if op == 0 {
        if h == 0 {
            for i in 0..4 {
                unsafe {
                    tt::Semaphore::new(tt::Local::new(0x1b000 + i * 64, 64).unwrap())
                        .unwrap()
                        .swap(0);
                }
            }
        }
        if h == 2 {
            sfpu::init_packer();
        }
    } else if op >= EXPAND {
        expand(t, h, op - EXPAND, count << 8, gate5);
    } else if op <= PROJECT {
        let resident = count & RES_FLAG != 0;
        let blocks = count & !RES_FLAG;
        gemm_fe(t, h, op, blocks, resident, gate5, gate3);
    } else if op == NORM || op == RESIDUAL {
        norm_pipe_fe(t, h, count, op, gate5);
    } else if op == ROTATE {
        rotate_pipe_fe(t, h, count, gate5);
    }
    0
}

pub fn run_pack(t: u32, a: u32) -> u32 {
    let op = a & 255;
    let count = a >> 8;
    let (gate5, gate3) = gates();
    if op == 0 {
        return 0;
    } else if op >= EXPAND {
        expand(t, 4, op - EXPAND, count << 8, gate5);
    } else if op <= PROJECT {
        gemm_pack(t, op, count & !RES_FLAG, gate5, gate3);
    } else if op == NORM || op == RESIDUAL {
        norm_pipe_pack(t, count, op, gate5);
    } else if op == ROTATE {
        rotate_pipe_pack(t, count, gate5);
    }
    0
}

pub fn run_attn_fe(t: u32, h: u32, a: u32) -> u32 {
    let op = a & 255;
    let count = a >> 8;
    let (gate5, gate3) = gates();
    attention_fe(t, h, count, op == FULL, gate5, gate3);
    0
}

pub fn run_attn_pack(t: u32, a: u32) -> u32 {
    let op = a & 255;
    let count = a >> 8;
    let (gate5, gate3) = gates();
    attention_pack(t, count, op == FULL, gate5, gate3);
    0
}

pub fn run_tail(t: u32, a: u32) -> u32 {
    let op = a & 255;
    let count = a >> 8;
    match op {
        RMS => rms(t, count),
        POST => norm_post(t, count),
        _ => unreachable!(),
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

#[inline(never)]
fn norm_read(t: u32, job: u32, parts: u32, rows: u32, op: u32, a: u32, b: u32) {
    let m = job / parts;
    let start = job % parts * rows;
    let addr = slab(R, m, ROWS * 4) + start * 6144;
    with_noc(t, Zero, &mut |q| {
        enqueue(q, Zero, t, m, addr, a, rows * 6144, false);
        if op != NORM {
            let z_len = rows * 256;
            for c in 0..24 {
                enqueue(
                    q,
                    Zero,
                    t,
                    m,
                    slab(Z, m, ROWS * 4) + c * 16384 + start * 256,
                    b + c * z_len,
                    z_len,
                    false,
                );
            }
        }
    });
}

#[inline(never)]
fn layer_norm_rows(a: u32, p: u32, rows: u32) {
    for r in 0..rows {
        let x = data(a + r * 6144, 1536);
        let mean = fp::div(fp::dot(x, data(p + 18432, 1536)), 1536.);
        unsafe {
            core::arch::asm!(
                ".option push",".option arch,+f,+zve32f","fmv.w.x ft0,{mean}",
                "vsetvli t0,zero,e32,m8,ta,ma","2:","vle32.v v0,({p})",
                "vfsub.vf v0,v0,ft0","vse32.v v0,({p})","addi {p},{p},128",
                "bne {p},{end},2b",".option pop",
                p=inout(reg)x.as_mut_ptr()=>_,end=in(reg)a+(r+1)*6144,mean=in(reg)mean.to_bits(),out("t0") _
            );
        }
        let inv = fp::inverse_rms(fp::sum_sq_slice(x), 1536, fp::Norm::Direct);
        fp::apply_norm_slice(x, data(p, 1536), inv, fp::Norm::Direct);
        fp::residual_add(x, data(p + 6144, 1536));
    }
}

// 3-pass fused RVV residual-add + LayerNorm + FP16 face-pack.
// Updates `a` in-place with the residual so NCRISC writes `a` directly without copying.
#[inline(never)]
fn norm_compute(op: u32, rows: u32, a: u32, b: u32, c_out: u32, p: u32, row_buf: u32) {
    let z_stride = rows * 256;
    let c_stride = rows * 32;
    for r in 0..rows {
        let a_row = a + r * 6144;
        let sum_bits: u32;
        if op != NORM {
            let z0 = b + (r / 8) * 2048 + (r % 8) * 64;
            unsafe {
                core::arch::asm!(
                    ".option push", ".option arch,+f,+zve32f",
                    "vsetivli zero,16,e32,m4,ta,ma",
                    "vmv.v.i v24,0",
                    "li t0,24",
                    "2:",
                    "mv t1,{z}",
                    "li t2,4",
                    "3:",
                    "vle32.v v4,(t1)",
                    "vle32.v v8,({db})",
                    "vle32.v v12,({a})",
                    "vfadd.vv v4,v4,v8",
                    "vfadd.vv v12,v12,v4",
                    "vse32.v v12,({a})",
                    "vfadd.vv v24,v24,v12",
                    "addi t1,t1,512",
                    "addi {db},{db},64",
                    "addi {a},{a},64",
                    "addi t2,t2,-1",
                    "bnez t2,3b",
                    "add {z},{z},{zs}",
                    "addi t0,t0,-1",
                    "bnez t0,2b",
                    "vmv.s.x v0,zero",
                    "vfredosum.vs v0,v24,v0",
                    "vmv.x.s {sum},v0",
                    ".option pop",
                    z=inout(reg)z0=>_, zs=in(reg)z_stride,
                    db=inout(reg)p+12288=>_, a=inout(reg)a_row=>_,
                    sum=lateout(reg)sum_bits, out("t0") _, out("t1") _, out("t2") _,
                );
            }
        } else {
            unsafe {
                core::arch::asm!(
                    ".option push", ".option arch,+f,+zve32f",
                    "vsetivli zero,16,e32,m4,ta,ma",
                    "vmv.v.i v24,0",
                    "2:",
                    "vle32.v v4,({a})",
                    "vfadd.vv v24,v24,v4",
                    "addi {a},{a},64",
                    "bne {a},{end},2b",
                    "vmv.s.x v0,zero",
                    "vfredosum.vs v0,v24,v0",
                    "vmv.x.s {sum},v0",
                    ".option pop",
                    a=inout(reg)a_row=>_, end=in(reg)a_row+6144,
                    sum=lateout(reg)sum_bits,
                );
            }
        }
        let mean = fp::div(f32::from_bits(sum_bits), 1536.);
        let ss_bits: u32;
        unsafe {
            core::arch::asm!(
                ".option push", ".option arch,+f,+zve32f",
                "fmv.w.x ft0,{mean}",
                "vsetivli zero,16,e32,m4,ta,ma",
                "vmv.v.i v24,0",
                "2:",
                "vle32.v v4,({a})",
                "vfsub.vf v4,v4,ft0",
                "vse32.v v4,({rb})",
                "vfmacc.vv v24,v4,v4",
                "addi {a},{a},64",
                "addi {rb},{rb},64",
                "bne {a},{end},2b",
                "vmv.s.x v0,zero",
                "vfredosum.vs v0,v24,v0",
                "vmv.x.s {ss},v0",
                ".option pop",
                a=inout(reg)a_row=>_, end=in(reg)a_row+6144,
                rb=inout(reg)row_buf=>_, mean=in(reg)mean.to_bits(),
                ss=lateout(reg)ss_bits,
            );
        }
        let inv = fp::inverse_rms(f32::from_bits(ss_bits), 1536, fp::Norm::Direct);
        unsafe {
            core::arch::asm!(
                ".option push", ".option arch,+f,+zve32f",
                "fmv.w.x ft0,{inv}",
                "li t0,96",
                "2:",
                "vsetivli zero,16,e32,m4,ta,ma",
                "vle32.v v4,({rb})",
                "vle32.v v8,({w})",
                "vle32.v v12,({b})",
                "vfmul.vf v4,v4,ft0",
                "vfmadd.vv v4,v8,v12",
                "vfabs.v v16,v4",
                "vsrl.vi v4,v4,31",
                "vsll.vi v4,v4,28",
                "vadd.vx v16,v16,{rnd}",
                "vmax.vx v16,v16,zero",
                "vor.vv v16,v16,v4",
                "vsetivli zero,16,e16,m2,ta,ma",
                "vnsrl.wi v20,v16,13",
                "vse16.v v20,({c})",
                "addi {rb},{rb},64",
                "addi {w},{w},64",
                "addi {b},{b},64",
                "add {c},{c},{cs}",
                "addi t0,t0,-1",
                "bnez t0,2b",
                ".option pop",
                rb=inout(reg)row_buf=>_, w=inout(reg)p=>_, b=inout(reg)p+6144=>_,
                c=inout(reg)c_out+r*32=>_, cs=in(reg)c_stride,
                inv=in(reg)inv.to_bits(), rnd=in(reg)4096i32-(112<<23),
                out("t0") _,
            );
        }
    }
}

#[inline(never)]
fn norm_write(t: u32, job: u32, parts: u32, rows: u32, op: u32, c_out: u32, r_out: u32) {
    let m = job / parts;
    let start = job % parts * rows;
    let addr = slab(R, m, ROWS * 4) + start * 6144;
    let c_len = rows * 32;
    with_noc(t, One, &mut |q| {
        if op != NORM {
            enqueue(q, One, t, m, addr, r_out, rows * 6144, true);
        }
        for f in 0..96 {
            enqueue(
                q,
                One,
                t,
                m,
                slab(X, m, ROWS * 2) + f * 2048 + start * 32,
                c_out + f * c_len,
                c_len,
                true,
            );
        }
    });
}

// 3-stage pipelined NORM / RESIDUAL with 3-slot A ring (zero copy_words).
const N_A: [u32; 3] = [0x20000, 0x38000, 0x50000];
const N_B0: u32 = 0x68000;
const N_B1: u32 = 0x80000;
const N_C0: u32 = 0x98000;
const N_C1: u32 = 0xa4000;
const N_ROW: u32 = 0xb0000;
const N_P: u32 = 0xb2000;

fn norm_parts(blocks: u32) -> (u32, u32) {
    if blocks >= 32 { (4, 16) } else { (8, 8) }
}

#[inline(never)]
fn norm_pipe_fe(t: u32, h: u32, blocks: u32, op: u32, gate5: tt::Barrier) {
    let (parts, rows) = norm_parts(blocks);
    let total = blocks * parts;
    if h == 0 {
        read(t, t, PARAM, N_P, 3 * 6144);
    }
    gate5.wait();
    let count = if t < total {
        (total - 1 - t) / 120 + 1
    } else {
        0
    };
    let max_count = total.div_ceil(120);
    for s in 0..max_count + 2 {
        if h == 0 && s < count {
            let a = N_A[(s % 3) as usize];
            let b = if s & 1 == 0 { N_B0 } else { N_B1 };
            norm_read(t, t + s * 120, parts, rows, op, a, b);
        }
        if h == 1 && s >= 2 && s - 2 < count {
            let r_out = N_A[((s - 2) % 3) as usize];
            let c_out = if (s - 2) & 1 == 0 { N_C0 } else { N_C1 };
            norm_write(t, t + (s - 2) * 120, parts, rows, op, c_out, r_out);
        }
        gate5.wait();
    }
}

#[inline(never)]
fn norm_pipe_pack(t: u32, blocks: u32, op: u32, gate5: tt::Barrier) {
    let (parts, rows) = norm_parts(blocks);
    let total = blocks * parts;
    gate5.wait();
    let count = if t < total {
        (total - 1 - t) / 120 + 1
    } else {
        0
    };
    let max_count = total.div_ceil(120);
    for s in 0..max_count + 2 {
        if s >= 1 && s <= count {
            let idx = s - 1;
            let a = N_A[(idx % 3) as usize];
            let b = if idx & 1 == 0 { N_B0 } else { N_B1 };
            let c_out = if idx & 1 == 0 { N_C0 } else { N_C1 };
            norm_compute(op, rows, a, b, c_out, N_P, N_ROW);
        }
        gate5.wait();
    }
}

#[inline(never)]
fn norm_post(t: u32, count: u32) {
    const A: u32 = 0x20000;
    const B: u32 = 0x80000;
    const C: u32 = 0xe0000;
    const P: u32 = 0x120000;
    if t >= count {
        return;
    }
    read(t, t, PARAM, P, 3 * 6144);
    data(P + 18432, 1536).fill(1.);
    for m in (t..count).step_by(120) {
        let addr = slab(R, m, ROWS * 4);
        read(t, m, addr, A, 64 * 6144);
        for c in 0..24 {
            read(t, m, slab(Z, m, ROWS * 4) + c * 16384, B + c * 16384, 64 * 256);
        }
        for r in 0..64 {
            gather(B, r, 0, C, 1536);
            fp::residual_add(data(C, 1536), data(P + 12288, 1536));
            fp::residual_add(data(A + r * 6144, 1536), data(C, 1536));
        }
        layer_norm_rows(A, P, 64);
        for r in 0..16 {
            for c in 0..1536 {
                for p in 0..4 {
                    let v = data(A + ((r * 4 + p) * 1536 + c) * 4, 1)[0];
                    data(B + ((c / 4 * 16 + r) * 16 + c % 4 * 4 + p) * 4, 1)[0] = v;
                }
            }
        }
        pack(B, C, ROWS);
        let pad_zero = m + 1 == count && m % 4 < 3;
        if pad_zero {
            data(A, 384).fill(0.);
        }
        for f in 0..384 {
            let base = slab(Y, m / 4, 64 * 6144 * 2) + f * 2048;
            write(t, m / 4, base + m % 4 * 512, C + f * 512, 512);
            if pad_zero {
                write(t, m / 4, base + (m % 4 + 1) * 512, A, (3 - m % 4) * 512);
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

// 3-stage pipelined ROTATE: H==0 reads TRIG+QKV, TRISC2 rotates+packs, H==1 writes HEAD_BYTES.
const R_A0: u32 = 0x20000;    // 3 * 32 KiB = 96 KiB -> 0x38000
const R_A1: u32 = 0x38000;    // 96 KiB -> 0x50000
const R_TRIG0: u32 = 0x50000; // 24 KiB -> 0x56000
const R_TRIG1: u32 = 0x56000; // 24 KiB -> 0x5c000
const R_C0: u32 = 0x5c000;    // 40 KiB -> 0x66000
const R_C1: u32 = 0x66000;    // 40 KiB -> 0x70000
const R_P: u32 = 0x71000;     // 18 KiB -> 0x75800

#[inline(never)]
fn rotate_pipe_fe(t: u32, h: u32, blocks: u32, gate5: tt::Barrier) {
    let total = blocks * 16;
    if h == 0 {
        read(t, t, PARAM + 24576, R_P, 3 * 6144);
    }
    gate5.wait();
    let count = if t < total {
        (total - 1 - t) / 120 + 1
    } else {
        0
    };
    let max_count = total.div_ceil(120);
    for s in 0..max_count + 2 {
        if h == 0 && s < count {
            let job = t + s * 120;
            let m = job / 16;
            let col = job % 16 * 96;
            let (a, trig) = if s & 1 == 0 { (R_A0, R_TRIG0) } else { (R_A1, R_TRIG1) };
            with_noc(t, Zero, &mut |q| {
                enqueue(q, Zero, t, m, slab(ANGLES, m, 64 * 384), trig, 64 * 384, false);
                for part in 0..3 {
                    let addr = slab(Y, m, ROWS * 12) + part * ROWS * 4 + col / 64 * 16384;
                    enqueue(q, Zero, t, m, addr, a + part * 32768, 32768, false);
                }
            });
        }
        if h == 1 && s >= 2 && s - 2 < count {
            let job = t + (s - 2) * 120;
            let m = job / 16;
            let head = job % 16;
            let c = if (s - 2) & 1 == 0 { R_C0 } else { R_C1 };
            write(t, m, slab(Z, m, 16 * HEAD_BYTES) + head * HEAD_BYTES, c, HEAD_BYTES);
        }
        gate5.wait();
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rotate_pair_qk(
    u_src: u32,
    v_src: u32,
    u_bias: u32,
    v_bias: u32,
    sin_p: u32,
    cos_p: u32,
    u_dst: u32,
    v_dst: u32,
    stride: u32,
) {
    unsafe {
        core::arch::asm!(
            ".option push", ".option arch,+f,+zve32f",
            "vsetivli zero,16,e32,m4,ta,ma",
            "vle32.v v0,({us})", "vle32.v v4,({ub})", "vfadd.vv v0,v0,v4",
            "vle32.v v4,({vs})", "vle32.v v8,({vb})", "vfadd.vv v4,v4,v8",
            "vle32.v v8,({s})", "vle32.v v12,({c})",
            "vfmul.vv v16,v0,v12", "vfmul.vv v20,v4,v12",
            "vfnmsac.vv v16,v4,v8", "vfmacc.vv v20,v0,v8",
            "vfabs.v v24,v16", "vsrl.vi v16,v16,31", "vsll.vi v16,v16,28",
            "vadd.vx v24,v24,{rnd}", "vmax.vx v24,v24,zero", "vor.vv v24,v24,v16",
            "vfabs.v v28,v20", "vsrl.vi v20,v20,31", "vsll.vi v20,v20,28",
            "vadd.vx v28,v28,{rnd}", "vmax.vx v28,v28,zero", "vor.vv v28,v28,v20",
            "vsetivli zero,16,e16,m2,ta,ma",
            "vnsrl.wi v0,v24,13", "vsse16.v v0,({ud}),{st}",
            "vnsrl.wi v4,v28,13", "vsse16.v v4,({vd}),{st}",
            ".option pop",
            us=in(reg)u_src, ub=in(reg)u_bias,
            vs=in(reg)v_src, vb=in(reg)v_bias,
            s=in(reg)sin_p, c=in(reg)cos_p,
            ud=in(reg)u_dst, vd=in(reg)v_dst,
            st=in(reg)stride, rnd=in(reg)4096i32-(112<<23),
        );
    }
}

#[inline(never)]
fn rotate_face_v(src: u32, bias: u32, dst: u32) {
    unsafe {
        core::arch::asm!(
            ".option push", ".option arch,+f,+zve32f",
            "vsetivli zero,16,e32,m4,ta,ma",
            "vle32.v v4,({s})", "vle32.v v8,({b})", "vfadd.vv v4,v4,v8",
            "vfabs.v v8,v4", "vsrl.vi v4,v4,31", "vsll.vi v4,v4,28",
            "vadd.vx v8,v8,{rnd}", "vmax.vx v8,v8,zero", "vor.vv v8,v8,v4",
            "vsetivli zero,16,e16,m2,ta,ma",
            "vnsrl.wi v12,v8,13", "vse16.v v12,({d})",
            ".option pop",
            s=in(reg)src, b=in(reg)bias, d=in(reg)dst,
            rnd=in(reg)4096i32-(112<<23),
        );
    }
}

#[inline(never)]
fn rotate_pipe_pack(t: u32, blocks: u32, gate5: tt::Barrier) {
    static OFF_EVEN: [u32; 6] = [0, 512, 1024, 1536, 16384, 16896];
    static OFF_ODD: [u32; 6] = [1024, 1536, 16384, 16896, 17408, 17920];
    let total = blocks * 16;
    // Zero the V padding half (cols 96..128) once for both ping/pong buffers.
    data(R_C0 + 24576 + 8192, 2048).fill(0.);
    data(R_C1 + 24576 + 8192, 2048).fill(0.);
    gate5.wait();
    let count = if t < total {
        (total - 1 - t) / 120 + 1
    } else {
        0
    };
    let max_count = total.div_ceil(120);
    for s in 0..max_count + 2 {
        if s >= 1 && s <= count {
            let idx = s - 1;
            let job = t + idx * 120;
            let col = job % 16 * 96;
            let offs = if col % 64 == 0 { &OFF_EVEN } else { &OFF_ODD };
            let (a, trig, c_dst) = if idx & 1 == 0 {
                (R_A0, R_TRIG0, R_C0)
            } else {
                (R_A1, R_TRIG1, R_C1)
            };
            for r in 0..core::hint::black_box(64u32) {
                let row_off = (r / 8) * 2048 + (r % 8) * 64;
                let tr = trig + r * 384;
                // Q (part 0) and K (part 1): fused gather + bias + RoPE + FP16 pack.
                for f in 0..core::hint::black_box(3u32) {
                    let o0 = row_off + offs[f as usize];
                    let o1 = row_off + offs[(f + 3) as usize];
                    let b0 = R_P + col * 4 + f * 64;
                    rotate_pair_qk(
                        a + o0,
                        a + o1,
                        b0,
                        b0 + 192,
                        tr + f * 64,
                        tr + 192 + f * 64,
                        c_dst + f * 2048 + r * 32,
                        c_dst + (f + 3) * 2048 + r * 32,
                        2,
                    );
                    let kb0 = b0 + 6144;
                    let k_base = c_dst + 12288 + (r / 16) * 512 + (r % 16) * 2;
                    rotate_pair_qk(
                        a + 32768 + o0,
                        a + 32768 + o1,
                        kb0,
                        kb0 + 192,
                        tr + f * 64,
                        tr + 192 + f * 64,
                        k_base + f * 2048,
                        k_base + (f + 3) * 2048,
                        32,
                    );
                }
                // V (part 2): fused gather + bias + FP16 pack.
                let v_row = c_dst + 24576 + (r / 16) * 2048 + (r % 16) * 32;
                let vb = R_P + 12288 + col * 4;
                for f in 0..core::hint::black_box(6u32) {
                    rotate_face_v(
                        a + 65536 + row_off + offs[f as usize],
                        vb + f * 64,
                        v_row + (f / 4) * 8192 + (f % 4) * 512,
                    );
                }
            }
        }
        gate5.wait();
    }
}

// Double-buffered Multi-Q 512-key FlashAttention with 1-pass in-Dst SFPU deg5 exp2_256
// + FP16 PACR (zero SCORES L1 round-trip on 99.9%+ of blocks) and HiFi3 FPU.
const Q: u32 = 0x20000;      // 4 * 12288 = 48 KiB -> 0x2c000
const K0: u32 = 0x2c000;     // 8 * 12288 = 96 KiB -> 0x44000
const K1: u32 = 0x44000;     // 96 KiB -> 0x5c000
const V0: u32 = 0x5c000;     // 2 * 64 KiB = 128 KiB -> 0x7c000
const V1: u32 = 0x7c000;     // 128 KiB -> 0x9c000
const V_HALF: u32 = 0x10000;
const SPILL: u32 = 0x9c000;  // 16 KiB rare-overflow spill buffer -> 0xa0000
const PROB: u32 = 0xa0000;   // 8 * 8192 = 64 KiB -> 0xb0000
const PV: u32 = 0xb0000;     // 2 * 16384 = 32 KiB -> 0xb8000
const M_REF: u32 = 0xb8000;  // 4 * 256 = 1 KiB (per-Q running reference max)
const C_MAX: u32 = 0xb8400;  // 256 B (current chunk max)
const R_SUM: u32 = 0xb8800;  // 4 * 256 = 1 KiB (per-Q running 256*sum)
const CSUM: u32 = 0xb8c00;   // 256 B (current run 256*sum)
const OVF_FLAG: u32 = 0xb8fc0; // 64 B (shared overflow flag between TRISC2 and TRISC0/1)
const TMP: u32 = 0xb9000;
const ACC: u32 = 0xba000;    // 4 * 24 KiB = 96 KiB -> 0xd2000
const OUT_BUF: u32 = 0xd2000;// 4 * 12 KiB = 48 KiB -> 0xde000
const RANGES: u32 = 0xde000; // 1 KiB -> 0xde400

fn attn_qg_max(n: u32) -> u32 {
    let blocks = n.div_ceil(64);
    if blocks >= 200 {
        4
    } else if blocks >= 30 {
        2
    } else {
        1
    }
}

#[inline(never)]
fn accumulate_pv(qi: u32, first_pv: bool) {
    static PV_OFF: [u32; 6] = [0, 512, 1024, 1536, 16384, 16896];
    let acc_base = ACC + qi * 24576;
    let sum_ptr = data(R_SUM + qi * 256, 64);
    let csum = data(CSUM, 64);
    for r in 0..core::hint::black_box(64u32) {
        let a_row = acc_base + r * 384;
        let pv_row = PV + (r / 8) * 2048 + (r % 8) * 64;
        if first_pv {
            for f in 0..6u32 {
                unsafe {
                    rvv::copy_words(pv_row + PV_OFF[f as usize], a_row + f * 64, 16);
                }
            }
            sum_ptr[r as usize] = csum[r as usize];
        } else {
            unsafe {
                core::arch::asm!(
                    ".option push", ".option arch,+f,+zve32f",
                    "vsetivli zero,16,e32,m4,ta,ma",
                    "li t0,4",
                    "2:",
                    "vle32.v v4,({p})", "vle32.v v8,({a})",
                    "vfadd.vv v8,v8,v4", "vse32.v v8,({a})",
                    "addi {p},{p},512", "addi {a},{a},64",
                    "addi t0,t0,-1", "bnez t0,2b",
                    "li t0,14336", "add {p},{p},t0",
                    "vle32.v v4,({p})", "vle32.v v8,({a})",
                    "vfadd.vv v8,v8,v4", "vse32.v v8,({a})",
                    "addi {p},{p},512", "addi {a},{a},64",
                    "vle32.v v4,({p})", "vle32.v v8,({a})",
                    "vfadd.vv v8,v8,v4", "vse32.v v8,({a})",
                    ".option pop",
                    p=inout(reg)pv_row=>_, a=inout(reg)a_row=>_, out("t0") _,
                );
            }
            sum_ptr[r as usize] = fp::add(sum_ptr[r as usize], csum[r as usize]);
        }
    }
}

#[inline(never)]
fn advance_m_ref(qi: u32, has_acc: bool) {
    let acc_base = ACC + qi * 24576;
    let m_ref = data(M_REF + qi * 256, 64);
    let c_max = data(C_MAX, 64);
    let sum_ptr = data(R_SUM + qi * 256, 64);
    for r in 0..core::hint::black_box(64usize) {
        let old = m_ref[r];
        let new = c_max[r];
        if fp::less(old, new) {
            m_ref[r] = new;
            if has_acc {
                let alpha = fp::exp(fp::mul(fp::sub(old, new), 0.102062076));
                sum_ptr[r] = fp::mul(sum_ptr[r], alpha);
                unsafe {
                    rvv::scale(acc_base + r as u32 * 384, 96, alpha);
                }
            }
        }
    }
}

#[inline(never)]
fn finalize_q_out(qi: u32) {
    let acc_base = ACC + qi * 24576;
    let out_base = OUT_BUF + qi * 12288;
    let sum_ptr = data(R_SUM + qi * 256, 64);
    for r in 0..core::hint::black_box(64usize) {
        let a = acc_base + r as u32 * 384;
        unsafe {
            rvv::scale(a, 96, fp::div(1.0, sum_ptr[r]));
            for f in 0..core::hint::black_box(6u32) {
                pack(a + f * 64, out_base + f * 2048 + r as u32 * 32, 16);
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn attn_read_kv(
    t: u32,
    base_b: u32,
    blocks: u32,
    h: u32,
    k_dst: u32,
    v_dst: u32,
    q_m0: u32,
    q_cnt: u32,
) {
    with_noc(t, Zero, &mut |q| {
        for qi in 0..q_cnt {
            let qm = q_m0 + qi;
            enqueue(
                q,
                Zero,
                t,
                qm,
                slab(Z, qm, 16 * HEAD_BYTES) + h * HEAD_BYTES,
                Q + qi * 12288,
                12288,
                false,
            );
        }
        for i in 0..blocks {
            let b = base_b + i;
            let a = slab(Z, b, 16 * HEAD_BYTES) + h * HEAD_BYTES;
            enqueue(q, Zero, t, b, a + 12288, k_dst + i * 12288, 12288, false);
            for half in 0..2 {
                enqueue(
                    q,
                    Zero,
                    t,
                    b,
                    a + 24576 + half * 8192,
                    v_dst + half * V_HALF + i * 8192,
                    8192,
                    false,
                );
            }
        }
    });
}

#[inline(never)]
fn attn_write_out(t: u32, pm0: u32, ph: u32, pcnt: u32) {
    with_noc(t, One, &mut |q| {
        for qi in 0..pcnt {
            let pm = pm0 + qi;
            enqueue(
                q,
                One,
                t,
                pm,
                slab(X, pm, ROWS * 2) + ph * 12288,
                OUT_BUF + qi * 12288,
                12288,
                true,
            );
        }
    });
}

fn attn_range(full: bool, n: u32, m: u32) -> u32 {
    if full {
        n
    } else {
        unsafe { ((RANGES + m * 4) as *const u32).read_volatile() }
    }
}

#[inline(never)]
fn attn_pv_fe(hart: u32, gate3: tt::Barrier, v_cur: u32, run_start: u32, count: u32) {
    for half in 0..core::hint::black_box(2u32) {
        sfpu::vision_matrix_fe(
            hart,
            gate3,
            PROB,
            3,
            v_cur + half * V_HALF + run_start * 8192,
            count * 4,
            false,
        );
    }
}

#[inline(never)]
fn attn_pv_pack(gate3: tt::Barrier) {
    for half in 0..core::hint::black_box(2u32) {
        sfpu::vision_matrix_pack(gate3, PV + half * 16384, false, 0, 0, 0, 1.0);
    }
}

#[inline(never)]
fn attention_fe(
    t: u32,
    hart: u32,
    n: u32,
    full: bool,
    gate5: tt::Barrier,
    gate3: tt::Barrier,
) {
    let mut first = true;
    if hart == 0 && !full {
        read(t, t, PARAM + 90112, RANGES, 1024);
    }
    gate5.wait();

    let total_blocks = n.div_ceil(64);
    let qg_max = attn_qg_max(n);
    let groups = total_blocks.div_ceil(qg_max);
    let mut prev_out: Option<(u32, u32, u32)> = None;
    for job in (t..groups * 16).step_by(120) {
        let m_base = (job / 16) * qg_max;
        let h = job % 16;
        let m_cnt = qg_max.min(total_blocks - m_base);
        let mut q_off = 0;
        while q_off < m_cnt {
            let m0 = m_base + q_off;
            let range = attn_range(full, n, m0);
            let mut sub = 1;
            while q_off + sub < m_cnt && attn_range(full, n, m0 + sub) == range {
                sub += 1;
            }
            let len = range & 65535;
            let base_window = range >> 16;
            let chunks = len.div_ceil(512);
            if hart == 0 {
                let blocks0 = len.min(512).div_ceil(64);
                attn_read_kv(t, base_window, blocks0, h, K0, V0, m0, sub);
            }
            if hart == 1
                && let Some((pm0, ph, pcnt)) = prev_out
            {
                attn_write_out(t, pm0, ph, pcnt);
            }
            gate5.wait();

            for ci in 0..chunks {
                let start = ci * 512;
                let valid = (len - start).min(512);
                let blocks = valid.div_ceil(64);
                let (k_cur, v_cur, k_nxt, v_nxt) = if ci & 1 == 0 {
                    (K0, V0, K1, V1)
                } else {
                    (K1, V1, K0, V0)
                };
                if hart == 0 && ci + 1 < chunks {
                    let nstart = (ci + 1) * 512;
                    let nblocks = (len - nstart).min(512).div_ceil(64);
                    attn_read_kv(
                        t,
                        base_window + nstart / 64,
                        nblocks,
                        h,
                        k_nxt,
                        v_nxt,
                        0,
                        0,
                    );
                }
                if hart >= 2 {
                    for qi in 0..sub {
                        let mut run_start = 0u32;
                        for i in 0..blocks {
                            sfpu::vision_matrix_fe(
                                hart,
                                gate3,
                                Q + qi * 12288,
                                3,
                                k_cur + i * 12288,
                                6,
                                first,
                            );
                            first = false;
                            let ovf = unsafe { (OVF_FLAG as *const u32).read_volatile() };
                            if ovf != 0 {
                                if i > run_start {
                                    attn_pv_fe(hart, gate3, v_cur, run_start, i - run_start);
                                }
                                run_start = i;
                                gate3.wait();
                            }
                        }
                        attn_pv_fe(hart, gate3, v_cur, run_start, blocks - run_start);
                    }
                }
                gate5.wait();
            }
            prev_out = Some((m0, h, sub));
            q_off += sub;
        }
    }
    if hart == 1
        && let Some((pm0, ph, pcnt)) = prev_out
    {
        attn_write_out(t, pm0, ph, pcnt);
    }
    gate5.wait();
}

#[inline(never)]
fn attention_pack(
    t: u32,
    n: u32,
    full: bool,
    gate5: tt::Barrier,
    gate3: tt::Barrier,
) {
    let mut need_record = true;
    gate5.wait();
    let total_blocks = n.div_ceil(64);
    let qg_max = attn_qg_max(n);
    let groups = total_blocks.div_ceil(qg_max);
    for job in (t..groups * 16).step_by(120) {
        let m_base = (job / 16) * qg_max;
        let m_cnt = qg_max.min(total_blocks - m_base);
        let mut q_off = 0;
        while q_off < m_cnt {
            let m0 = m_base + q_off;
            let range = attn_range(full, n, m0);
            let mut sub = 1;
            while q_off + sub < m_cnt && attn_range(full, n, m0 + sub) == range {
                sub += 1;
            }
            let len = range & 65535;
            let chunks = len.div_ceil(512);
            let mut has_acc = [false; 4];
            gate5.wait();
            for ci in 0..chunks {
                let start = ci * 512;
                let valid = (len - start).min(512);
                let blocks = valid.div_ceil(64);
                for qi in 0..sub {
                    let m_ref_l1 = M_REF + qi * 256;
                    if ci > 0 {
                        unsafe {
                            rvv::copy_words(m_ref_l1, C_MAX, 64);
                        }
                        sfpu::stage_m_ref(m_ref_l1);
                    }
                    let mut run_start = 0u32;
                    for i in 0..blocks {
                        let valid_cols = (valid - i * 64).min(64);
                        let ovf = sfpu::vision_matrix_pack_qk(
                            gate3,
                            valid_cols,
                            PROB + (i - run_start) * 8192,
                            SPILL,
                            m_ref_l1,
                            C_MAX,
                            CSUM,
                            OVF_FLAG,
                            ci == 0 && i == 0,
                            i == run_start,
                            i + 1 == blocks,
                            need_record,
                        );
                        if !ovf {
                            need_record = false;
                        }
                        if ovf {
                            if i > run_start {
                                sfpu::vision_reduce_dst_sum(CSUM);
                                attn_pv_pack(gate3);
                                accumulate_pv(qi, !has_acc[qi as usize]);
                                has_acc[qi as usize] = true;
                            }
                            advance_m_ref(qi, has_acc[qi as usize]);
                            sfpu::vision_reload_exp_pack(
                                SPILL,
                                PROB,
                                m_ref_l1,
                                i + 1 == blocks,
                                CSUM,
                            );
                            need_record = false;
                            run_start = i;
                            gate3.wait();
                        }
                    }
                    attn_pv_pack(gate3);
                    accumulate_pv(qi, !has_acc[qi as usize]);
                    has_acc[qi as usize] = true;
                    if ci + 1 == chunks {
                        finalize_q_out(qi);
                    } else {
                        advance_m_ref(qi, true);
                    }
                }
                gate5.wait();
            }
            q_off += sub;
        }
    }
    gate5.wait();
}

// 3-stage pipelined weight expander:
// BRISC reads compressed page s, TRISC0/1/2 expand s-1, NCRISC writes s-2.
#[inline(never)]
fn expand(t: u32, h: u32, op: u32, src_base: u32, gate5: tt::Barrier) {
    const LUT: u32 = 0x20000;
    const RAW0: u32 = 0x40000;
    const RAW1: u32 = 0x45000;
    const PANEL0: u32 = 0x50000;
    const PANEL1: u32 = 0x58000;
    let (_, _, k, n, _, _) = shape_of(op);
    let nv = op == UP;
    if h == 0 {
        let table = if src_base < R { RES_TABLE } else { TABLE };
        if nv {
            read(t, t, table + 131072, LUT, 8192);
        } else {
            read(t, t, table, LUT, 131072);
        }
    }
    gate5.wait();
    let pages = k / 256;
    let bytes = page(op);
    let total = n * pages;
    let count = if t < total {
        (total - 1 - t) / 120 + 1
    } else {
        0
    };
    let max_count = total.div_ceil(120);
    for s in 0..max_count + 2 {
        if h == 0 && s < count {
            let job = t + s * 120;
            let group = job % n;
            let i = job / n;
            let raw = if s & 1 == 0 { RAW0 } else { RAW1 };
            read(t, group, slab(src_base, group, pages * bytes) + i * bytes, raw, bytes);
        }
        if h >= 2 && s >= 1 && s <= count {
            let raw = if (s - 1) & 1 == 0 { RAW0 } else { RAW1 };
            let panel = if (s - 1) & 1 == 0 { PANEL0 } else { PANEL1 };
            let byte = |i: u32| unsafe { ((raw + i) as *const u8).read() as u32 };
            for f in (h - 2..64).step_by(3) {
                for r in 0..16 {
                    let ix = (f % 4 * 16 + r) * 16 + f / 4;
                    let dst = panel + f * 512 + r * 2;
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
        if h == 1 && s >= 2 && s - 2 < count {
            let job = t + (s - 2) * 120;
            let group = job % n;
            let i = job / n;
            let panel = if (s - 2) & 1 == 0 { PANEL0 } else { PANEL1 };
            write(t, group, slab(W, group, k * 128) + i * 32768, panel, 32768);
        }
        gate5.wait();
    }
}
