// Compare the existing 16-row PACR and an 8-face RVV traversal. Both
// produce the same tiled L1 image. Notify the NoC harts after each of
// four disjoint 16 KiB subsets. A PACR subset contains 32 short spans.
#[inline(always)]
pub const fn packet(linear:bool,page:u32,piece:u32)->(u32,u32) {
    if linear {(page*16384,16384)} else {(page*512+piece*2048,512)}
}

#[inline(always)]
pub const fn input(packed:bool,page:u32,face:u32,row:u32)->u32 {
    (row*512+(page*8+face)*16)*if packed {2}else{4}
}

#[inline(always)]
pub const fn link(t:u32,peer:u32,count:u32,block:u32)->u32 {
    super::peak_x::gather_noc(t,peer,t/count,block,if count==8 {6}else{9})
}

#[cfg(target_arch="riscv32")]
use super::{hw_nvfp4,peak_x,peak_wire,tt};

// Each RVV operation works on one face row. With e16,m2 a 16-lane
// vle32 occupies four registers, vnclipu two. No source/destination
// overlap. Save the fixed-point rounding mode under the soft-float ABI.
// Eight destinations are spaced by 64 tokens x 16 channels x 2 B.
#[cfg(target_arch="riscv32")]
#[inline(never)]
unsafe fn rows<const PACKED:bool>(x:u32,y:u32) {
    unsafe {
        macro_rules! pack {
            ($($step:literal),*) => {
                core::arch::asm!(
                    ".option push",".option arch,+zicsr,+zve32x",
                    "csrrwi {save},vxrm,1",
                    "vsetivli zero,16,e16,m2,ta,ma",
                    "2:",$($step,)*
                    "addi {d0},{d0},32", "addi {d1},{d1},32",
                    "addi {d2},{d2},32", "addi {d3},{d3},32",
                    "addi {d4},{d4},32", "addi {d5},{d5},32",
                    "addi {d6},{d6},32", "addi {d7},{d7},32",
                    "add {x},{x},{jump}", "bne {x},{end},2b",
                    "csrw vxrm,{save}", ".option pop",
                    x=inout(reg)x=>_,jump=in(reg)if PACKED {1024u32}else{2048},
                    end=in(reg)x+if PACKED {65536u32}else{131072},
                    d0=inout(reg)y=>_,d1=inout(reg)y+2048=>_,
                    d2=inout(reg)y+4096=>_,d3=inout(reg)y+6144=>_,
                    d4=inout(reg)y+8192=>_,d5=inout(reg)y+10240=>_,
                    d6=inout(reg)y+12288=>_,d7=inout(reg)y+14336=>_,
                    save=out(reg)_, a=out(reg)_, b=out(reg)_, c=out(reg)_,
                    options(nostack)
                )
            }
        }
        if PACKED {
            pack!(
                "vle16.v v0,({x})","addi {a},{x},32","vle16.v v2,({a})",
                "addi {b},{x},64","vle16.v v4,({b})","addi {c},{x},96",
                "vle16.v v6,({c})","addi {a},{x},128","vle16.v v8,({a})",
                "addi {b},{x},160","vle16.v v10,({b})","addi {c},{x},192",
                "vle16.v v12,({c})","addi {a},{x},224","vle16.v v14,({a})",
                "vse16.v v0,({d0})","vse16.v v2,({d1})",
                "vse16.v v4,({d2})","vse16.v v6,({d3})",
                "vse16.v v8,({d4})","vse16.v v10,({d5})",
                "vse16.v v12,({d6})","vse16.v v14,({d7})"
            )
        } else {
            pack!(
                "vle32.v v0,({x})","addi {a},{x},64","vle32.v v4,({a})",
                "addi {b},{x},128","vle32.v v8,({b})","addi {c},{x},192",
                "vle32.v v12,({c})","vnclipu.wi v16,v0,16","addi {a},{x},256",
                "vle32.v v0,({a})","vnclipu.wi v18,v4,16","addi {b},{x},320",
                "vle32.v v4,({b})","vnclipu.wi v20,v8,16","addi {c},{x},384",
                "vle32.v v8,({c})","vnclipu.wi v22,v12,16","addi {a},{x},448",
                "vle32.v v12,({a})","vnclipu.wi v24,v0,16","vse16.v v16,({d0})",
                "vnclipu.wi v26,v4,16","vse16.v v18,({d1})",
                "vnclipu.wi v28,v8,16","vse16.v v20,({d2})",
                "vnclipu.wi v30,v12,16","vse16.v v22,({d3})",
                "vse16.v v24,({d4})","vse16.v v26,({d5})",
                "vse16.v v28,({d6})","vse16.v v30,({d7})"
            )
        }
    }
}

#[cfg(target_arch="riscv32")]
fn sem(a:u32)->tt::Semaphore {
    unsafe {tt::Semaphore::new(tt::Local::new(a,64).unwrap()).unwrap()}
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
fn push(t:u32,h:u32,count:u32,linear:bool) {
    let part=t/count;
    if part%4==0 {return;}
    let peer=part/4*4*count+t%count;
    let out=peak_wire::Writes::new(t,h,packet(linear,0,0).1);
    for page in 0..4 {
        sem(0x1b340).wait(page+1);
        for piece in 0..if linear {1}else{32} {
            let (off,_)=packet(linear,page,piece);
            if link(t,peer,count,off/16384)==h {
                out.send(0x90000+off,peer,0x90000+part%4*65536+off);
            }
        }
        if !linear {out.drain();}
    }
    out.drain();
}

#[cfg(target_arch="riscv32")]
pub fn run<const H:u32>(t:u32,arg:u32)->u32 {
    if H==2 { hw_nvfp4::init_packer(); }
    let count=arg&255;
    let mode=arg>>8;
    if count==0 {
        if H==0 {
            for offset in [0x1d000,0x1d040,0x1d080,0x1d0c0,0x1b340] { sem(offset).swap(0); }
            for i in 0..65536u32 { unsafe { ((0x90000+i*4) as *mut u32).write_volatile(0); } }
            for i in 0..32768u32 {
                let id=(t*32768+i).wrapping_mul(1664525).wrapping_add(1013904223);
                let u=(id&0x807f0000)|((112+((id>>23)%30))<<23)|[0,0x7fff,0x8000,0x8001][i as usize%4];
                let b=u.wrapping_add(32767+((u>>16)&1));
                unsafe {
                    ((0x20000+i*4) as *mut u32).write_volatile(u);
                    ((0x40000+i*2) as *mut u16).write_volatile((b>>16) as u16);
                    ((0x50000+i*4) as *mut u32).write_volatile(b);
                }
            }
        }
        return 0;
    }
    if t>=8*count {return 0;}
    let gate=tt::Barrier::new(sem(0x1d000),sem(0x1d040),5).unwrap();
    let pair=tt::Barrier::new(sem(0x1d080),sem(0x1d0c0),2).unwrap();
    if H==4 { sem(0x1b340).swap(0); }
    gate.wait();
    let start=crate::tt_bare::rdcycle();
    let early=mode==1 || mode==3;
    let linear=matches!(mode,4|5);
    if mode<=1 {
        for p in 0..4 {
            let x=if early {0x50000}else{0x20000}+p*32768;
            if H==2 {hw_nvfp4::load_pair(x,x+16384);}
            gate.wait();
            if H==4 {
                peak_x::pack_tile(0x90000+p*512,!early);
            }
            gate.wait();
        }
        if H<2 {peak_x::gather(t,H,count,if count==8 {6}else{9});}
    } else if H<2 {
        push(t,H,count,linear);
    } else if (H==2 && !linear) || H==4 {
        for p in 0..4 {
            if linear {
                let packed=mode==5;
                let x=if packed {0x40000}else{0x20000}+input(packed,p,0,0);
                let y=0x90000+packet(true,p,0).0;
                unsafe { if packed {rows::<true>(x,y);} else {rows::<false>(x,y);} }
                crate::tt_bare::fence();
            } else {
                let x=if early {0x50000}else{0x20000}+p*32768;
                if H==2 {hw_nvfp4::load_pair(x,x+16384);}
                pair.wait();
                if H==4 {
                    peak_x::pack_tile(0x90000+p*512,!early);
                }
                pair.wait();
            }
            if H==4 {sem(0x1b340).swap(p+1);}
        }
    }
    gate.wait();
    crate::tt_bare::rdcycle().wrapping_sub(start)
}
