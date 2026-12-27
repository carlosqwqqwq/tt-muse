use super::{hw_nvfp4, ondevice_ops as ops, peak_vec, tt};
unsafe fn data(address:u32)->&'static mut [f32] {
    unsafe { core::slice::from_raw_parts_mut(address as *mut f32,6656) }
}
pub fn run<const H:u32>(kind:u32)->u32 {
    if H==2 { super::hw_nvfp4::init_packer(); }
    let sem=|a| unsafe { tt::Semaphore::new(tt::Local::new(a,64).unwrap()).unwrap() };
    let gate=tt::Barrier::new(sem(0x1d000),sem(0x1d040),5).unwrap();
    let post=kind%2==1;
    let sf=kind>=2;
    let x=0x20000;
    let w=0x30000;
    let y=0x40000;
    let r=0x50000;
    gate.wait();
    let start=crate::tt_bare::rdcycle();
    if (10..16).contains(&kind) {
        if H!=4 { return 0; }
        unsafe {
            if kind==10 {
                for h in 0..34 {
                    let row=core::slice::from_raw_parts((x+h*512) as *const f32,128);
                    ((y+h*4) as *mut f32).write(ops::sum_sq_slice(row));
                }
            } else if kind==11 {
                peak_vec::head_sums(x,y);
            } else {
                let (pitch,transpose)=super::head_tiling::layout(kind-12);
                if transpose {super::head_tiling::sums::<true>(x,y,0x70000,pitch as u32);}
                else {super::head_tiling::sums::<false>(x,y,0x70000,pitch as u32);}
            }
        }
        return crate::tt_bare::rdcycle().wrapping_sub(start)
    }
    if kind==8 {
        // Check the entire normal exponent range and the all-zero row.
        if H!=4 { return 0; }
        let mut errors=0u32;
        for i in 0..16384_u32 {
            let bits=if i==0 {0} else {
                ((1+i%254)<<23) | (i.wrapping_mul(1664525)&0x7fffff)
            };
            let sum=f32::from_bits(bits);
            for post in [true,false] {
                let reference=ops::inverse_rms(sum,6656,if post {ops::Norm::Post}else{ops::Norm::Centered});
                errors+=(peak_vec::inverse(sum,post).to_bits()!=reference.to_bits()) as u32;
            }
        }
        return errors
    }
    if matches!(kind,4|5|21) {
        let values = [0.148732f32, 0.9123, -2.4716, 1.72001];
        if kind == 4 && H == 4 {
            let mut ptr = x;
            for (i,n) in [4096,256,256,4096].into_iter().enumerate() {
                unsafe { crate::tt_bare::trisc2::rvv::scale(ptr,n,values[i]); }
                ptr+=4*n;
            }
        } else if matches!(kind,5|21) {
            if H==2 { hw_nvfp4::load_pair(x,x+18432); }
            gate.wait();
            if H==3 {
                if kind==21 {super::norm_macros::scale_values(x,values[0],values[3],false);}
                else {peak_vec::scale_dst(x,values[0],values[3]);}
            }
            if H==4 {
                unsafe { crate::tt_bare::trisc2::rvv::scale(x+16384,256,values[1]); }
                unsafe { crate::tt_bare::trisc2::rvv::scale(x+17408,256,values[2]); }
            }
        }
        gate.wait();
        return crate::tt_bare::rdcycle().wrapping_sub(start)
    }
    if matches!(kind,7|19) {
        if H==2 { hw_nvfp4::load_pair(x,x+16384); }
        gate.wait();
        if H==3 {
            if kind==19 {super::norm_macros::scale_values(x,0.17585936,0.17585936,true);}
            else {peak_vec::scale_values(x,0.17585936,0.17585936,true);}
        }
        gate.wait();
    }
    let mut inv=0.;
    if H==4 {
        unsafe {
            let val=if sf {
                if post && !matches!(kind,7|19) { peak_vec::squares::<true>(x,0.17585936) }
                else { peak_vec::squares::<false>(x,1.) }
            } else {
                if post { crate::tt_bare::trisc2::rvv::scale(x,6656,0.17585936); }
                ops::sum_sq_slice(data(x))
            };
            inv=if sf { peak_vec::inverse(val,post) } else {
                ops::inverse_rms(val,6656,if post {ops::Norm::Post}else{ops::Norm::Centered})
            };
            (0x60000 as *mut f32).write_volatile(val);
            (0x60004 as *mut f32).write_volatile(inv);
            (0x60008 as *mut u32).write_volatile(crate::tt_bare::rdcycle().wrapping_sub(start));
        }
    }
    if sf {
        gate.wait();
        for block in 0..2 {
            let off=block*16384;
            if H==2 {hw_nvfp4::load_pair(x+off,w+off);}
            gate.wait();
            if H==4 {
                let dst=if post {r}else{y}+off;
                let n=if block==0 {4096}else{2560};
                if kind>=16 {super::norm_macros::apply(dst,n,inv,post);}
                else {peak_vec::apply_dst(dst,n,inv,post,false);}
            }
            gate.wait();
        }
    } else if H==4 {
        unsafe {
            if post { ops::apply_post_norm_residual_slice(data(r),data(x),data(w),inv); }
            else { ops::centered_into(data(x),data(w),data(y),inv); }
        }
    }
    gate.wait();
    crate::tt_bare::rdcycle().wrapping_sub(start)
}
