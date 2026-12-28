//! Dedicated Blackhole FPU + SFPU kernels for Vision tower:
//! - LoFi (phases=1) or HiFi2 (phases=2) FP16 matmul
//! - Fused SFPU QK row-max capture (post=1)
//! - 512-key chunked SFPU deg3 exp2 + FP16 PACR (`vision_chunk_exp`)
//! - Fused SFPU deg8 Chebyshev GELU + FP16 PACR (post=2)
use super::tt;

#[inline(always)]
fn op(w: u32) {
    unsafe { tt::tensix::op(w) }
}
#[inline(always)]
fn cfg(i: u32, v: u32) {
    unsafe { tt::tensix::cfg(i, v) }
}
#[inline(always)]
fn drain() {
    unsafe { tt::tensix::drain() }
}
#[inline(always)]
fn fence() {
    tt::fence()
}

macro_rules! issue {
    ($word:literal) => {
        unsafe { crate::tt_bare::tensix_seq!($word as u32) }
    };
}

#[inline(never)]
fn imm(r: u32, x: f32) {
    op(0x71020000 | r << 20 | (x.to_bits() & 65535));
    op(0x71080000 | r << 20 | x.to_bits() >> 16);
}

#[inline(never)]
fn reduce_max8() {
    for _ in 0..core::hint::black_box(7u32) {
        op(0x94000033);
        op(0x92000031);
        op(0x8f000000);
    }
}

#[inline(never)]
fn reduce_sum8() {
    op(0x7c000030);
    for _ in 0..core::hint::black_box(7u32) {
        op(0x94000333);
        op(0x850a0300);
        op(0x8f000000);
    }
}

#[inline(never)]
fn cfgs(list: &[(u32, u32)]) {
    for &(i, v) in list {
        cfg(i, v);
    }
}

#[inline(never)]
fn ops(list: &[u32]) {
    for &w in list {
        op(w);
    }
}

#[inline(never)]
pub fn init_packer() {
    cfgs(&[(24, 0xffff), (28, 1 << 8), (86, 0x100010), (220, 0)]);
    fence();
}

#[inline(never)]
fn pack_rows_fp32() {
    cfg(13, 16384);
    fence();
    op(0x5480000f);
    for i in 0..core::hint::black_box(64u32) {
        op(0x50840000 + i * 4);
        op(0x41000000 + u32::from(i == 63));
    }
}

#[inline(never)]
fn pack_faces_fp16(dst: u32) {
    cfg(13, 16384);
    cfg(70, 0x19);
    for face in 0..core::hint::black_box(4u32) {
        cfg(69, (dst + face * 2048) / 16 - 1);
        fence();
        issue!(0x5e803c00);
        issue!(0x5480000f);
        let foff = face * 8;
        for r in (0..64u32).step_by(4) {
            op(0x50840000 + (r & 56) * 4 + (r & 4) + foff);
            op(0x41000000 + u32::from(r + 4 == 64));
        }
        drain();
    }
    cfg(70, 1);
    fence();
}

#[inline(never)]
fn record_sub_scale_exp2_64() {
    // 30-instruction replay: L0 = m_ref, L2 = 12582912.0, L3 = raw score.
    // L6 receives 64 * 2^((score - m_ref) / sqrt(96) * log2(e)).
    issue!(0x040001e3);
    issue!(0x850a3032);
    issue!(0x8f000000);
    imm(5, 0.102062076 * core::f32::consts::LOG2_E);
    issue!(0x86035932);
    issue!(0x8f000000);
    issue!(0x7150c2e0); // L5 = -112.0 (BF16)
    issue!(0x92000351);
    issue!(0x8f000000);
    issue!(0x850a3240);
    issue!(0x8f000000);
    issue!(0x850a4252);
    issue!(0x8f000000);
    issue!(0x850a3532);
    issue!(0x7a017041);
    issue!(0x71500300); // L5 = 6 << 23
    issue!(0x79000544);
    imm(6, 0.055838283);
    imm(7, 0.242639479);
    issue!(0x84063760);
    imm(7, 0.693136734);
    issue!(0x84063760);
    imm(7, 0.999924557);
    issue!(0x84063760);
    issue!(0x8f000000);
    issue!(0x79000464);
}

// Stage 64 per-row floats from `m_ref_l1` into Dst rows 384..448 (8 even lanes each) via RVV.
#[inline(never)]
pub fn stage_m_ref(m_ref_l1: u32) {
    unsafe {
        core::arch::asm!(
            ".option push", ".option arch,+zve32x",
            "vsetivli zero,16,e32,m4,ta,ma",
            "2:",
            "vle32.v v4,({src})",
            "mv t0,{dst}",
            ".rept 8",
            "vsse32.v v4,(t0),{ds}",
            "addi t0,t0,8",
            ".endr",
            "addi {src},{src},64",
            "addi {dst},{dst},1024",
            "bne {src},{end},2b",
            "fence rw,rw",
            ".option pop",
            src=inout(reg)m_ref_l1=>_,
            end=in(reg)m_ref_l1+256,
            dst=inout(reg)(0xffbd8000u32 + 384 * 64)=>_,
            ds=in(reg)64u32,
            out("t0") _,
        );
    }
}

// Compute 64 * 2^((Dst[0..256] - Dst[384..448]) / sqrt(96) * log2(e)) in-place in Dst,
// accumulate per-row sums into Dst[320..384], and hardware-PACR FP16 directly to `prob_dst`.
#[inline(never)]
pub fn vision_dst_exp_pack(
    prob_dst: u32,
    first_in_run: bool,
    reduce_sum: bool,
    sum_out_l1: u32,
    record: bool,
) {
    op(0xb2010000);
    op(0x3700000f);
    op(0x8a00300a);
    imm(2, 12582912.);
    for r in (0..core::hint::black_box(64u32)).step_by(4) {
        let base = (r & 56) * 4 + (r & 4);
        op(0x7003e000 + 384 + r); // L0 = staged m_ref[r..r+4]
        for (j, off) in [0u32, 2, 8, 10, 16, 18, 24, 26].into_iter().enumerate() {
            let a = base + off;
            op(0x7033e000 + a);
            if record && r == 0 && j == 0 {
                record_sub_scale_exp2_64();
            } else {
                op(0x040001e0);
            }
            if j == 0 {
                op(0x7c000610);
            } else {
                op(0x850a1610);
            }
            op(0x71521000);
            op(0x79000564);
            op(0x7264e000 + a);
        }
        op(0x8f000000);
        if first_in_run {
            op(0x7214e000 + 320 + r);
        } else {
            op(0x7003e000 + 320 + r);
            op(0x850a0100);
            op(0x8f000000);
            op(0x7204e000 + 320 + r);
        }
    }
    op(0xa28e0800);
    drain();
    if reduce_sum {
        vision_reduce_dst_sum(sum_out_l1);
    }
    pack_faces_fp16(prob_dst);
}

#[inline(never)]
pub fn vision_reduce_dst_sum(sum_out_l1: u32) {
    op(0xb2010000);
    op(0x3700000f);
    op(0x8a00300a);
    for r in (0..core::hint::black_box(64u32)).step_by(4) {
        op(0x7003e000 + 320 + r);
        reduce_sum8();
        op(0x7204e000 + 320 + r);
    }
    op(0xa28e0800);
    drain();
    unsafe {
        for r in 0..core::hint::black_box(64u32) {
            let s = ((0xffbd8000u32 + (320 + r) * 64) as *const u32).read_volatile();
            ((sum_out_l1 + r * 4) as *mut u32).write(s);
        }
    }
}

#[inline(never)]
pub fn vision_reload_exp_pack(scores_l1: u32, prob_dst: u32, m_ref_l1: u32, reduce_sum: bool, sum_out_l1: u32) {
    cfgs(&[(12, 64 << 16), (18, 1), (68, 0), (70, 1), (40, 0), (71, 0)]);
    fence();
    stage_m_ref(m_ref_l1);
    unsafe {
        tt::trisc2::rvv::copy_words(scores_l1, 0xffbd8000, 4096);
    }
    fence();
    vision_dst_exp_pack(prob_dst, true, reduce_sum, sum_out_l1, true);
}

// 1-pass QK pack: computes block row maxima in Dst. If no row exceeds `m_ref + 64.0`
// (99.9%+ of blocks), immediately runs SFPU exp2_64 + FP16 PACR directly from Dst
// into `prob_dst` with zero L1 score round-trip, returning false.
// On a rare spike (> +64.0 raw score), spills Dst to `spill_l1` and returns true.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn vision_matrix_pack_qk(
    gate: tt::Barrier,
    valid_cols: u32,
    prob_dst: u32,
    spill_l1: u32,
    m_ref_l1: u32,
    cmax_l1: u32,
    sum_out_l1: u32,
    ovf_flag_l1: u32,
    init_m: bool,
    first_in_run: bool,
    last_in_chunk: bool,
    record: bool,
) -> bool {
    gate.wait();
    op(0xa6010005);
    op(0xa5000004);
    drain();
    static PACK_CFG: [(u32, u32); 5] = [
        (12, 64 << 16),
        (18, 1),
        (68, 0),
        (70, 1),
        (40, 0),
    ];
    cfgs(&PACK_CFG);
    cfg(71, 0);
    fence();
    if valid_cols < 64 {
        let neg = (-1e30f32).to_bits();
        for r in 0..core::hint::black_box(64u32) {
            for face in 0..core::hint::black_box(4u32) {
                let f0 = face * 16;
                if f0 + 16 > valid_cols {
                    let a = valid_cols.saturating_sub(f0);
                    let base = 0xffbd8000u32 + r / 8 * 2048 + face * 512 + r % 8 * 64;
                    unsafe {
                        tt::trisc2::rvv::fill_face(base + a * 4, neg, 16 - a);
                    }
                }
            }
        }
        fence();
    }
    op(0xb2010000);
    op(0x3700000f);
    op(0x8a00300a);
    for r in (0..core::hint::black_box(64u32)).step_by(4) {
        let base = (r & 56) * 4 + (r & 4);
        op(0x7003e000 + base);
        for off in [2u32, 8, 10, 16, 18, 24, 26] {
            op(0x7033e000 + base + off);
            op(0x92000031);
        }
        op(0x8f000000);
        reduce_max8();
        op(0x7204e000 + 256 + r);
    }
    op(0xa28e0800);
    drain();
    let overflow = if init_m {
        unsafe {
            core::arch::asm!(
                ".option push", ".option arch,+zve32x",
                "vsetivli zero,16,e32,m4,ta,ma",
                "2:",
                "vlse32.v v4,({d}),{ds}",
                "vse32.v v4,({m})",
                "vse32.v v4,({c})",
                "addi {d},{d},1024",
                "addi {m},{m},64",
                "addi {c},{c},64",
                "bne {m},{end},2b",
                ".option pop",
                d=inout(reg)(0xffbd8000u32 + 256 * 64)=>_,
                ds=in(reg)64u32,
                m=inout(reg)m_ref_l1=>_,
                c=inout(reg)cmax_l1=>_,
                end=in(reg)m_ref_l1+256,
            );
        }
        stage_m_ref(m_ref_l1);
        false
    } else {
        let mut ovf_mask: u32 = 0;
        let limit = 64.0f32.to_bits();
        unsafe {
            core::arch::asm!(
                ".option push", ".option arch,+f,+zve32f",
                "fmv.w.x ft0,{lim}",
                "vsetivli zero,16,e32,m4,ta,ma",
                "2:",
                "vlse32.v v4,({d}),{ds}",
                "vle32.v v8,({m})",
                "vle32.v v12,({c})",
                "vfmax.vv v12,v12,v4",
                "vse32.v v12,({c})",
                "vfsub.vv v4,v4,v8",
                "vmfgt.vf v0,v4,ft0",
                "vmv.x.s t0,v0",
                "slli t0,t0,16",
                "or {ovf},{ovf},t0",
                "addi {d},{d},1024",
                "addi {m},{m},64",
                "addi {c},{c},64",
                "bne {m},{end},2b",
                ".option pop",
                d=inout(reg)(0xffbd8000u32 + 256 * 64)=>_,
                ds=in(reg)64u32,
                m=inout(reg)m_ref_l1=>_,
                c=inout(reg)cmax_l1=>_,
                end=in(reg)m_ref_l1+256,
                lim=in(reg)limit,
                ovf=inout(reg)ovf_mask,
                out("t0") _,
            );
        }
        ovf_mask != 0
    };
    if overflow {
        cfg(69, spill_l1 / 16 - 1);
        fence();
        op(0x5e803c00);
        pack_rows_fp32();
    } else {
        vision_dst_exp_pack(prob_dst, first_in_run, last_in_chunk, sum_out_l1, record);
    }
    drain();
    op(0xa4000008);
    cfg(71, 0);
    unsafe {
        (ovf_flag_l1 as *mut u32).write_volatile(u32::from(overflow));
    }
    fence();
    drain();
    gate.wait();
    overflow
}

#[inline(never)]
fn record_gelu_tail() {
    static C: [f32; 9] = [
        0.0001029871,
        -0.0006910597,
        -0.0006694922,
        0.0079110419,
        -0.0110639399,
        -0.0110531638,
        0.0512698222,
        -0.0641285572,
        0.0305013389,
    ];
    issue!(0x040001f3);
    imm(6, 1.94211e-5);
    for &c in core::hint::black_box(&C[..]) {
        imm(7, c);
        issue!(0x84063760);
    }
    issue!(0x8f000000);
    issue!(0x850a0602);
}

#[inline(never)]
fn vision_gelu_pack(dst_l1: u32, bias_l1: u32, scale: f32) {
    if bias_l1 != 0 {
        unsafe {
            for j in 0..core::hint::black_box(8u32) {
                let face = j / 2;
                let par = j % 2;
                for lane in 0..core::hint::black_box(8u32) {
                    let b = ((bias_l1 + (face * 16 + lane * 2 + par) * 4) as *const u32).read();
                    for dr in 0..core::hint::black_box(4u32) {
                        ((0xffbd8000u32 + (256 + j * 4 + dr) * 64 + lane * 8) as *mut u32)
                            .write_volatile(b);
                    }
                }
            }
        }
        fence();
    }
    op(0xb2010000);
    op(0x3700000f);
    op(0x8a00300a);
    let offset = |r: u32, j: u32| r / 8 * 32 + r % 8 + j / 2 * 8 + j % 2 * 2;
    imm(2, scale);
    imm(4, 2.2);
    for r in (0..core::hint::black_box(64u32)).step_by(4) {
        for j in 0..core::hint::black_box(8u32) {
            let a = offset(r, j);
            op(0x7003e000 + a);
            if bias_l1 != 0 {
                op(0x7013e000 + 256 + j * 4);
                op(0x84002100);
                op(0x8f000000);
            }
            op(0x7d000031);
            op(0x850a3432);
            op(0x8f000000);
            op(0x7c000450);
            op(0x92000531);
            op(0x7c000950);
            op(0x92000051);
            if r == 0 && j == 0 {
                record_gelu_tail();
            } else {
                op(0x040001f0);
            }
            op(0x71521000);
            op(0x79000504);
            op(0x7204e000 + a);
        }
    }
    op(0xa28e0800);
    drain();
    pack_faces_fp16(dst_l1);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn vision_matrix_fe(
    h: u32,
    gate: tt::Barrier,
    x: u32,
    phases: u32,
    right: u32,
    panels: u32,
    first: bool,
) {
    let shape = panels << 16 | 64;
    let last = 248u32;
    let replay = 0x04000000 + (31 << 4);
    if first {
        if h == 2 {
            static INIT_CFG: [(u32, u32); 18] = [
                (1, (1 << 29) | (1 << 17) | (1 << 21)),
                (71, 0),
                (119, 0),
                (24, 65535),
                (28, 256),
                (50, 256),
                (57, 0),
                (56, 1 << 20),
                (59, 256),
                (84, 0x400040),
                (64, 0x100011),
                (66, 0),
                (72, 1),
                (73, 3),
                (86, 0x100010),
                (112, 0x100011),
                (124, 0x4000 - 1),
                (120, 1),
            ];
            cfgs(&INIT_CFG);
            cfg(65, shape);
            cfg(76, right / 16 - 1);
            cfg(113, shape);
            cfg(121, 3);
            fence();
            static INIT_OPS: [u32; 6] = [
                0xb2010000, 0xb2050004, 0xb20c0000, 0xb21c0000, 0x5e2ffc00, 0x5e4ffc00,
            ];
            ops(&INIT_OPS);
            drain();
            unsafe { tt::configure_mop(0x04000020, panels - 1) }
        } else if h == 3 {
            static M_OPS0: [u32; 6] = [
                0xb2010000, 0xb20b0000, 0xb21d0000, 0xb21e0000, 0xb20c8080, 0xb21c8000,
            ];
            static M_OPS1: [u32; 5] = [
                0xb20d0800, 0xb20e8010, 0xb20f8080, 0xa3200004, 0xa3220008,
            ];
            ops(&M_OPS0);
            op(0xb21f2000);
            ops(&M_OPS1);
            drain();
            let nop = 0x02000000;
            let words = [
                panels - 1,
                phases,
                nop,
                nop,
                nop,
                replay,
                0x2600c000 + last,
                0x26c00000 + last,
                0x26c00000 + last,
            ];
            for (i, v) in words.into_iter().enumerate() {
                unsafe { ((0xffb80000 + 4 * i) as *mut u32).write_volatile(v) }
            }
            fence();
        }
    } else if h == 2 {
        cfg(76, right / 16 - 1);
        cfg(65, shape);
        cfg(113, shape);
        unsafe { (0xffb80004 as *mut u32).write_volatile(panels - 1) }
        fence();
    } else if h == 3 {
        unsafe {
            (0xffb80000u32 as *mut u32).write_volatile(panels - 1);
            (0xffb80004u32 as *mut u32).write_volatile(phases);
        }
        fence();
    }
    gate.wait();
    if h == 2 {
        cfg(124, x / 16 - 1);
        fence();
        op(0x5160000b);
        op(0x5460000f);
        if first {
            op(0x04000023);
            op(0x420080c1);
            op(0x428080c1);
        } else {
            op(0x04000020);
        }
        op(0x01800000);
        op(0xa2400006);
        drain();
    } else if h == 3 {
        op(0xa6010009);
        op(0xa5000008);
        op(0xb2010000);
        op(0x10140000);
        if first {
            op(replay + 3);
            for ci in 0..core::hint::black_box(4u32) {
                let col = ci * 8;
                for r in 0..core::hint::black_box(7u32) {
                    op(0x26004000 + col + 32 * r);
                }
                if col != 24 {
                    op(0x26008000 + 32 * 7 + col);
                }
            }
        } else {
            op(replay);
        }
        if phases == 3 {
            op(0x2600c000 + last);
            op(replay);
        }
        op(0x2600c000 + last);
        op(replay);
        op(0x26c00000 + last);
        op(0x01800000);
        op(0xa2010010);
        op(0xa4000004);
        drain();
    }
    gate.wait();
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn vision_matrix_pack(
    gate: tt::Barrier,
    y: u32,
    accumulate: bool,
    post: u32,
    aux: u32,
    gelu_out: u32,
    scale: f32,
) {
    gate.wait();
    op(0xa6010005);
    op(0xa5000004);
    drain();
    static PACK_CFG: [(u32, u32); 5] = [
        (12, 64 << 16),
        (18, 1),
        (68, 0),
        (70, 1),
        (40, 0),
    ];
    cfgs(&PACK_CFG);
    cfg(69, y / 16 - 1);
    cfg(71, (accumulate as u32) << 19);
    fence();
    op(0x5e803c00);
    pack_rows_fp32();
    if post == 2 {
        drain();
        cfg(71, 0);
        fence();
        unsafe {
            tt::trisc2::rvv::copy_words(y, 0xffbd8000, 4096);
        }
        fence();
        vision_gelu_pack(gelu_out, aux, scale);
    }
    drain();
    op(0xa4000008);
    cfg(71, 0);
    fence();
    drain();
    gate.wait();
}
