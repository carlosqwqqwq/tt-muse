// One 32-lane vector every three clocks, exactly one multiply or add
// issued on each clock of the MAD pipeline. No stochastic rounding.
pub const NORM_X:u32=0x3300_8400; // X * inverse at +1, store X at +7
pub const NORM_W:u32=0x0000_8d00; // W + 1 at +2
pub const SCALE_X:u32=0x1300_8400; // X * scale at +1, store at +3

const fn load(seq:u32,reg:u32,d:u32)->u32 {
    0x9303_e000 | seq<<22 | (reg&3)<<20 | (reg>>2) | d
}

const fn regs(i:u32)->(u32,u32) {
    ([0,2,5,6][(i&3) as usize],if i&1==0 {1} else {4})
}

pub const fn centered(i:u32)->[u32;3] {
    let (x,w)=regs(i);
    let (a,b)=regs(i+3);
    [load(0,x,i*2),load(1,w,256+i*2),0x8600_0902 | a<<16 | b<<12 | a<<4]
}

pub const fn scale(i:u32)->u32 {
    load(0,regs(i).0,i*2)
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn apply(dst:u32,n:u32,inv:f32,add:bool) {
    use crate::tt_bare::tensix::{drain,op};
    unsafe {
        // Template 0 multiplies by L3. Template 1 centers the weight.
        // The macro VD replaces VB. Count instructions for all delays.
        crate::tt_bare::tensix_seq!(
            0xb2010000u32,0x3700000fu32,0x8a00300au32,
            0x710a0902u32,0x71088603u32,0x91000000u32,0x8f000000u32,
            0x710a0a00u32,0x7108850au32,0x91000010u32,0x8f000000u32,
            0x710a0000u32|(NORM_X&65535),0x71080000u32|(NORM_X>>16),
            0x91000040u32,0x8f000000u32,
            0x710a0000u32|(NORM_W&65535),0x71080000u32|(NORM_W>>16),
            0x91000050u32,0x8f000000u32,0x910f0481u32,0x8f000000u32,
            0x71600000u32,0x71400000u32
        );
        op(0x71320000|(inv.to_bits()&65535));
        op(0x71380000|(inv.to_bits()>>16));
        // Slots 0/1 start X/W. Slot 2 combines the preceding vector,
        // with both roundings complete. The first product uses zeros.
        macro_rules! group {
            ($i:literal) => {
                crate::tt_bare::tensix_seq!(centered($i)[0],centered($i)[1],centered($i)[2])
            };
        }
        op(0x04000183);
        group!(0); group!(1); group!(2); group!(3);
        group!(4); group!(5); group!(6); group!(7);
        for a in (16..n/16).step_by(16) {
            op(0xb2010000+a);
            op(0x04000180);
        }
        // The last scheduled store uses the address of the last X load.
        crate::tt_bare::tensix_seq!(
            0x8f000000u32,0x8f000000u32,centered(0)[2],
            0x8f000000u32,0x8f000000u32,0x91000081u32,
            0x8f000000u32,0xb2010000u32,0xa28e0800u32
        );
        drain();
        super::peak_vec::pack_fp32(dst,0,n/64,add);
    }
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn scale_values(dst:u32,q:f32,g:f32,post:bool) {
    use crate::tt_bare::tensix::{drain,op};
    unsafe {
        crate::tt_bare::tensix_seq!(
            0xb2010000u32,0x3700000fu32,0x8a00300au32,
            0x710a0902u32,0x71088601u32,0x91000000u32,0x8f000000u32,
            0x710a0000u32|(SCALE_X&65535),0x71080000u32|(SCALE_X>>16),
            0x91000040u32,0x8f000000u32,0x910f0481u32,0x8f000000u32
        );
        for half in 0..2 {
            let value=if half==0 {q}else{g};
            op(0x71120000|(value.to_bits()&65535));
            op(0x71180000|(value.to_bits()>>16));
            let end=if post && half!=0 {416}else{(half+1)*256};
            if half==0 {
                crate::tt_bare::tensix_seq!(
                    0x04000103u32,scale(0),scale(1),scale(2),scale(3),
                    scale(4),scale(5),scale(6),scale(7),
                    scale(8),scale(9),scale(10),scale(11),
                    scale(12),scale(13),scale(14),scale(15)
                );
            }
            for a in (if half==0 {32}else{256}..end).step_by(32) {
                op(0xb2010000+a);
                op(0x04000100);
            }
            crate::tt_bare::tensix_seq!(repeat 3; 0x8f000000u32);
        }
        crate::tt_bare::tensix_seq!(0x91000081u32,0x8f000000u32,0xb2010000u32,0xa28e0800u32);
        drain();
        if post {
            super::peak_vec::pack_fp32(dst,0,104,false);
        } else {
            super::peak_vec::pack_fp32(dst,0,64,false);
            super::peak_vec::pack_fp32(dst+18432,256,64,false);
        }
    }
}
