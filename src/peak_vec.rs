// The two kernels below operate on a complete 6656-element FP32 row.
// L1 buffers have room for a final partial block of 2560 elements.
// The input retains its operand unless 'scale' is explicitly requested.
#[cfg(test)]
pub fn apply(x:f32,w:f32,inv:f32)->f32 { (x*inv)*(w+1.) }
#[cfg(test)]
pub fn last(n:usize)->(usize,usize) { ((n-1)%120,(n-1)/120) }

#[cfg(any(test,target_arch="riscv32"))]
pub const QK_OFFSETS:[usize;4]=[0,128,256,384];

// Specialize tt_bare::rvv::sum_sq for the 34 consecutive Q/K heads.
// Keep the same ordered four vfmacc instructions and vfredosum seed.
// A later input replaces v8 or v16 after the previous read has issued.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub unsafe fn head_sums(x:u32,dst:u32) {
    unsafe {
        core::arch::asm!(
            ".option push", ".option arch,+f,+zve32f",
            "vsetvli t0,zero,e32,m8,ta,ma","vmv.s.x v0,zero",
            "2:", "vle32.v v8,({x})","addi t0,{x},{second}",
            "vle32.v v16,(t0)","vmv.v.i v24,0","addi t0,{x},{third}",
            "vfmacc.vv v24,v8,v8","vle32.v v8,(t0)","addi t0,{x},{fourth}",
            "vfmacc.vv v24,v16,v16","vle32.v v16,(t0)",
            "vfmacc.vv v24,v8,v8","addi {x},{x},512",
            "vfmacc.vv v24,v16,v16","vfredosum.vs v8,v24,v0",
            "vmv.x.s t0,v8","sw t0,0({dst})","addi {dst},{dst},4",
            "bne {x},{end},2b",".option pop",
            x=inout(reg)x=>_,dst=inout(reg)dst=>_,end=in(reg)x+34*512,
            second=const QK_OFFSETS[1],third=const QK_OFFSETS[2],fourth=const QK_OFFSETS[3],
            out("t0") _,options(nostack)
        );
    }
}

// One vfmacc chain per lane, in increasing channel order, followed by
// the same ordered reduction as tt_bare::trisc2::rvv::sum_sq. vfmul is
// separately rounded before vfmacc and before publishing post-norm input.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub unsafe fn squares<const SCALE:bool>(x:u32,factor:f32)->f32 {
    // The 32 accumulators are logically unchanged. At LMUL=4 each
    // load feeds half of the chains. Keep six vectors in flight.
    // This avoids the bank conflicts of the two-vector schedule
    // when the other harts are polling the local row semaphore.
    if !SCALE {
        let sum:u32;
        unsafe {
            core::arch::asm!(
                ".option push", ".option arch,+f,+zve32f",
                "vsetvli t0,zero,e32,m8,tu,ma","vmv.v.i v16,0",
                "vsetvli t0,zero,e32,m4,tu,ma","2:",
                "vle32.v v0,({p})", "addi {p},{p},64",
                "vle32.v v4,({p})", "addi {p},{p},64",
                "vle32.v v8,({p})", "addi {p},{p},64",
                "vle32.v v12,({p})","addi {p},{p},64",
                "vle32.v v24,({p})","addi {p},{p},64",
                "vle32.v v28,({p})","addi {p},{p},64",
                "vfmacc.vv v16,v0,v0", "vle32.v v0,({p})","addi {p},{p},64",
                "vfmacc.vv v20,v4,v4", "vle32.v v4,({p})","addi {p},{p},64",
                "vfmacc.vv v16,v8,v8", "vfmacc.vv v20,v12,v12",
                "vfmacc.vv v16,v24,v24", "vfmacc.vv v20,v28,v28",
                "vfmacc.vv v16,v0,v0", "vfmacc.vv v20,v4,v4",
                "bne {p},{end},2b",
                "vsetvli t0,zero,e32,m8,ta,ma","vmv.s.x v0,zero",
                "vfredosum.vs v0,v16,v0","vmv.x.s {sum},v0",
                ".option pop", p=inout(reg)x=>_, end=in(reg)x+26624,
                sum=lateout(reg)sum, out("t0") _, options(nostack)
            )
        }
        return f32::from_bits(sum)
    }
    let sum:u32;
    unsafe {
        core::arch::asm!(
            ".option push", ".option arch,+f,+zve32f",
            "fmv.w.x ft0,{factor}", "vsetvli t0,zero,e32,m8,tu,ma",
            "vmv.v.i v16,0","vmv.s.x v0,zero",
            "2:",
            "vle32.v v8,({a})","vle32.v v24,({b})",
            "vfmul.vf v8,v8,ft0","vfmul.vf v24,v24,ft0",
            "vfmacc.vv v16,v8,v8",
            "vse32.v v8,({a})",
            "vfmacc.vv v16,v24,v24",
            "vse32.v v24,({b})",
            "addi {a},{a},256","addi {b},{b},256","bne {a},{end},2b",
            "vfredosum.vs v0,v16,v0","vmv.x.s {sum},v0",
            ".option pop",
            factor=in(reg)factor.to_bits(), a=inout(reg)x=>_,b=inout(reg)x+128=>_,
            end=in(reg)x+26624,sum=lateout(reg)sum,
            out("t0") _, options(nostack)
        )
    }
    f32::from_bits(sum)
}

// L0 and L2 still contain the rounded FP32 products for the two
// parities. Biasing in place saves a second load and store per vector.
// L4 and L6 are scratch, L5 holds 0x7fff. The shift extracts bit 16.
#[cfg(any(test,target_arch="riscv32"))]
pub const NORM_BIAS:[u32;8]=[
    0x7a00f045,0x7a00f265,0x7afe1445,0x7afe1665,
    0x79000504,0x79000524,0x79000404,0x79000624,
];

#[cfg(any(test,target_arch="riscv32"))]
pub const fn norm_replay(bias:bool)->(u32,u32) {
    if bias {(4,20)} else {(8,24)}
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn apply_dst(dst:u32, n:u32, inv:f32, add:bool, early:bool) {
    // Two halves of Dst, each 4096 floats, produced by load_pair.
    // L0 = x, L1 = w, L3 = inverse RMS, C10 = 1. The two multiplies and
    // the add are separate. PACR accumulates R only after both roundings.
    unsafe {
        use crate::tt_bare::tensix::{drain,op};
        crate::tt_bare::tensix_seq!(0xb2010000u32,0x3700000fu32,0x8a00300au32);
        op(0x71320000 | (inv.to_bits() & 65535));
        op(0x71380000 | (inv.to_bits() >> 16));
        // Interleave even and odd columns. The two products and
        // centered weight are still separately rounded. Dst[0..256]
        // contains X, Dst[256..512] contains W. The final short half
        // is an exact multiple of eight Dst rows. Only pre-norm owns a
        // private X scratch row. The residual must stay in full FP32.
        let bias=early && !add;
        if bias { crate::tt_bare::tensix_seq!(0x71527fffu32); }
        let (stride,words)=norm_replay(bias);
        let replay=0x04000000 | words<<4;
        op(replay|3);
        macro_rules! product {
            ($addr:literal) => {
                crate::tt_bare::tensix_seq!(
                    0x7003e000u32+$addr,0x7023e002u32+$addr,
                    0x7013e100u32+$addr,0x7043e102u32+$addr,
                    0x850a1a10u32,0x850a4a40u32,0x86003902u32,0x86023922u32,
                    0x86001902u32,0x86024922u32
                )
            };
        }
        product!(0);
        if bias {
            crate::tt_bare::tensix_seq!(
                NORM_BIAS[0],NORM_BIAS[1],NORM_BIAS[2],NORM_BIAS[3],
                NORM_BIAS[4],NORM_BIAS[5],NORM_BIAS[6],NORM_BIAS[7]
            );
        }
        crate::tt_bare::tensix_seq!(0x7204e000u32,0x7224e002u32);
        if !bias {
            product!(4);
            crate::tt_bare::tensix_seq!(0x7204e004u32,0x7224e006u32);
        }
        let mut a=stride;
        while a<n/16 {
            op(0xb2010000+a);
            op(replay);
            a+=stride;
        }
        crate::tt_bare::tensix_seq!(0xb2010000u32,0xa28e0800u32);
        drain();
        pack_fp32(dst, 0, n/64, add);
    }
}

// Two 4096-element projections in Dst. K and V between them in L1
// are owned by the RVV unit. PACR must leave those 512 floats intact.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn scale_dst(dst:u32, q:f32, g:f32) {
    scale_values(dst,q,g,false)
}

// post=true loads a single contiguous 6656-value projection into
// Dst. The second half has 1536 padding words. Do not write them back.
#[cfg(target_arch="riscv32")]
#[inline(always)]
pub fn scale_values(dst:u32,q:f32,g:f32,post:bool) {
    scale_pair(dst,q,g,post,false)
}

// The gate can remain in the low half of Dst until gate_horner.
// In that case the high half is Q and is the only row PACR emits.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn scale_pair(dst:u32,q:f32,g:f32,post:bool,only_high:bool) {
    unsafe {
        use crate::tt_bare::tensix::{drain,op};
        crate::tt_bare::tensix_seq!(0xb2010000u32,0x3700000fu32,0x8a00300au32);
        for half in 0..2 {
            let scale=if half==0 {q}else{g};
            op(0x71120000|(scale.to_bits()&65535));
            op(0x71180000|(scale.to_bits()>>16));
            let end=if post && half!=0 {416} else {(half+1)*256};
            if half==0 {
                op(0x04000183);
                for a in (0..16).step_by(4) {
                    op(0x7003e000+a); op(0x7023e002+a);
                    op(0x86001902); op(0x86021922);
                    op(0x7204e000+a); op(0x7224e002+a);
                }
            }
            for a in (if half==0 {16} else {256}..end).step_by(16) {
                op(0xb2010000+a);
                op(0x04000180);
            }
        }
        op(0xb2010000);
        op(0xa28e0800);
        drain();
        if post {
            pack_fp32(dst,0,104,false);
        } else if only_high {
            pack_fp32(dst,256,64,false);
        } else {
            pack_fp32(dst, 0, 64, false);
            pack_fp32(dst+18432, 256, 64, false);
        }
    }
}

// All wide row operations share this contiguous FP32 PACR. Retire
// before restoring accumulation and increment for the next operator.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub(crate) fn pack_fp32(dst:u32, base:u32, rows:u32, add:bool) {
    unsafe {
        use crate::tt_bare::tensix::{cfg,drain,op};
        cfg(12,64<<16); cfg(13,16384); cfg(18,1);
        cfg(68,0); cfg(70,1); cfg(40,0);
        cfg(69,dst/16-1); cfg(71,(add as u32)<<19);
        crate::tt_bare::fence();
        crate::tt_bare::tensix_seq!(0xb2260004u32,0x5e803c00u32,0x5480000fu32);
        op(0x50840000+base);
        for _ in 1..rows {op(0x41008000);}
        op(0x41008001);
        drain();
        op(0xb2260000);
        cfg(71,0);
        crate::tt_bare::fence();
    }
}

// Four rounded reciprocal updates on the invariant 6656.0f32 operand.
// The quotient correction below is still required for exact parity.
pub const WIDTH_RECIP:u32 = (1.0_f32 / 6656.).to_bits();

/// Fixed-width ops::inverse_rms on TRISC2. The scalar ABI is soft float.
/// Keep intermediate values in F registers, without moving them through
/// integer registers between each individual multiply and FMA.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn inverse(sum:f32,post:bool)->f32 {
    let bits:u32;
    let eps=if post {1e-8f32} else {1e-5f32};
    unsafe {
        core::arch::asm!(
            ".option push", ".option arch,+f",
            "fmv.w.x ft0,{sum}", "fmv.w.x ft1,{inv}",
            "fmul.s ft2,ft0,ft1", "fmv.w.x ft3,{width}",
            "fnmsub.s ft0,ft2,ft3,ft0", "fmv.w.x ft4,{eps}",
            "fmadd.s ft0,ft1,ft0,ft2", "fadd.s ft0,ft0,ft4",
            // r = rsqrt estimate. Four Newton updates r*(1.5-x/2*r²).
            "fmv.x.w t0,ft0", "li t1,0x5f375a86", "srli t0,t0,1",
            "sub t0,t1,t0", "fmv.w.x ft1,t0", "li t0,0x3f000000",
            "fmv.w.x ft2,t0", "fmul.s ft3,ft0,ft2",
            "li t0,0x3fc00000", "fmv.w.x ft4,t0",
            "li t1,4", "2:", "fmul.s ft5,ft1,ft1",
            "fnmsub.s ft5,ft3,ft5,ft4", "addi t1,t1,-1",
            "fmul.s ft1,ft1,ft5", "bnez t1,2b",
            // Refine sqrt and divide 1 by the result. The final correction
            // of the quotient 1*r has exactly the same form as step four.
            "fmul.s ft3,ft0,ft1", "fmul.s ft2,ft2,ft1",
            "fnmsub.s ft5,ft3,ft3,ft0", "fmadd.s ft0,ft2,ft5,ft3",
            "fmv.x.w t0,ft0", "li t1,0x7ef311c3", "sub t0,t1,t0",
            "fmv.w.x ft1,t0", "li t0,0x3f800000", "fmv.w.x ft2,t0",
            "li t1,5", "3:", "fnmsub.s ft3,ft0,ft1,ft2",
            "addi t1,t1,-1", "fmadd.s ft1,ft1,ft3,ft1", "bnez t1,3b",
            "fmv.x.w {bits},ft1", ".option pop",
            sum=in(reg)sum.to_bits(), inv=in(reg)WIDTH_RECIP,
            width=in(reg)6656.0f32.to_bits(), eps=in(reg)eps.to_bits(),
            bits=lateout(reg)bits, out("t0") _, out("t1") _,
            options(nostack,nomem)
        )
    }
    f32::from_bits(bits)
}
