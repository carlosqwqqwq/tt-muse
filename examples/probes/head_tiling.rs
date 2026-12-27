// One scratch word per 32-way product chain. A padded pitch rotates
// matching columns through all 32 L1 banks. At the consumer, each RVV
// lane is one head, and the 32 addends are visited from 0 to 31.
#[inline(always)]
pub const fn layout(mode:u32)->(usize,bool) {
    (128+(mode as usize&1)*16,mode&2!=0)
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub unsafe fn sums<const WRITE_STRIDE:bool>(x:u32,dst:u32,tmp:u32,stride:u32) {
    let pitch=if WRITE_STRIDE {4}else{stride};
    let advance=if WRITE_STRIDE {stride}else{4};
    unsafe {
        // No Dst or unpacker access. The two K heads at the end use
        // the existing reduction. The scratch is dead before rotation.
        macro_rules! kernel {
            ($put:literal,$get8:literal,$get16:literal,$get24:literal) => {
                core::arch::asm!(
                    ".option push",".option arch,+f,+zve32f",
                    "vsetvli t0,zero,e32,m8,ta,ma","mv {write},{read}",
                    "2:","vle32.v v8,({src})","addi t0,{src},128",
                    "vle32.v v16,(t0)","vmv.v.i v24,0","addi t0,{src},256",
                    "vfmacc.vv v24,v8,v8","vle32.v v8,(t0)","addi t0,{src},384",
                    "vfmacc.vv v24,v16,v16","vle32.v v16,(t0)",
                    "vfmacc.vv v24,v8,v8","addi {src},{src},512",
                    "vfmacc.vv v24,v16,v16",$put,
                    "add {write},{write},{pitch}","bne {src},{end},2b",
                    "fence rw,rw","vmv.v.i v0,0","li t0,8","3:",
                    $get8,"add {read},{read},{advance}",
                    $get16,"add {read},{read},{advance}",
                    $get24,"add {read},{read},{advance}",
                    "vfadd.vv v0,v0,v8",$get8,"add {read},{read},{advance}",
                    "vfadd.vv v0,v0,v16","vfadd.vv v0,v0,v24","vfadd.vv v0,v0,v8",
                    "addi t0,t0,-1","bnez t0,3b","vse32.v v0,({dst})",
                    ".option pop",
                    read=inout(reg)tmp=>_,write=out(reg)_,stride=in(reg)stride,
                    pitch=in(reg)pitch,advance=in(reg)advance,src=inout(reg)x=>_,
                    end=in(reg)x+16384,dst=in(reg)dst,out("t0") _,options(nostack)
                )
            };
        }
        if WRITE_STRIDE {
            kernel!("vsse32.v v24,({write}),{stride}",
                    "vle32.v v8,({read})","vle32.v v16,({read})","vle32.v v24,({read})");
        } else {
            kernel!("vse32.v v24,({write})",
                    "vlse32.v v8,({read}),{stride}","vlse32.v v16,({read}),{stride}",
                    "vlse32.v v24,({read}),{stride}");
        }
        for h in 32..34 {
            let row=core::slice::from_raw_parts((x+h*512) as *const f32,128);
            ((dst+h*4) as *mut f32).write(crate::tt_bare::trisc2::rvv::sum_sq(row));
        }
    }
}
