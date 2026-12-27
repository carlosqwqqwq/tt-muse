//! Independent extreme gates and non-dyadic scales. Both images reconstruct
//! the same inputs and poison the output before processing a full window.
pub fn run<const H:u32>(tile:u32, arg:u32)->u32 {
    if H==2 { super::hw_nvfp4::init_packer(); }
    use super::{engine::device::*,hw_nvfp4};
    if arg==0 {
        if H==0 {
            for b in [0x1d000,0x1d040] {counter(b).swap(0);}
            let mut seed=(tile + 1) * 300_989;
            for k in 0..65536 {
                seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let exponent=if k<32768 {115+seed%26} else {120+seed%13};
                let bits=(seed & 0x807f_ffff)|(exponent<<23);
                unsafe { ((0x50000+k*4) as *mut u32).write_volatile(bits); }
            }
            // Include signed zeros and immediate neighbors of ±80.
            for k in 0..32 {
                let m=if k%16<4 {0} else {0x42a00000-10+k%16};
                unsafe { ((0x50000+k*4) as *mut u32).write_volatile((k/16<<31)|m); }
            }
            for k in 0..16384+32 {
                unsafe { ((0x2ffc0+k*4) as *mut u32).write_volatile(0x7fc07fc0); }
            }
        }
        return 0;
    }
    if H==4 {
        for (i,v) in [(12,64<<16),(13,16384),(15,0),(18,1),(68,0),(40,0)] {
            unsafe {crate::tt_bare::tensix::cfg(i,v)}
        }
        crate::tt_bare::fence();
    }
    let gate=super::tt::Barrier::new(counter(0x1d000),counter(0x1d040),5).unwrap();
    let scale=if arg==1 {1.} else {0.16991374};
    gate.wait();
    let start=clock();
    for i in 0..8 {
        if H==2 { hw_nvfp4::load_pair(0x50000+i*16384,0x70000+i*16384); }
        gate.wait();
        if H==4 { hw_nvfp4::silu(0x30000+i*8192,scale,0.3851127); }
        gate.wait();
    }
    clock().wrapping_sub(start)
}
