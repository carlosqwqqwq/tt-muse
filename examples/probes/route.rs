use super::{peak_x,tt,hw_nvfp4};
pub fn run<const H:u32>(t:u32,arg:u32)->u32 {
    if H==2 { super::hw_nvfp4::init_packer(); }
    let sem=|a| unsafe {tt::Semaphore::new(tt::Local::new(a,64).unwrap()).unwrap()};
    let count=arg&255;
    let mode=arg>>8;
    if count==0 {
        if H==0 {
            sem(0x1d000).swap(0);
            sem(0x1d040).swap(0);
            for c in (t..512).step_by(120) {
                for k in 0..6656 {
                    let u=0x34000000+ ((c*6656+k)*13%2048<<16) + ((k+c)%3+1)*16384;
                    unsafe{ ((0x90000+c/120*0x28000+k*4) as *mut u32).write_volatile(u); }
                }
            }
        }
        return 0;
    }
    let gate=tt::Barrier::new(sem(0x1d000),sem(0x1d040),5).unwrap();
    gate.wait();
    let start=crate::tt_bare::rdcycle();
    if mode<8 {
        if H<2 { peak_x::route(t,H,count,mode,0); }
    } else if t<8*count {
        if mode==8 {
            for i in 0..4 {
                let addr=0x20000+i*32768;
                if H==2 { hw_nvfp4::load_pair(addr,addr+16384); }
                gate.wait();
                if H==4 { peak_x::tile_x(0x90000+i*512); }
                gate.wait();
            }
        } else if H<2 {peak_x::gather(t,H,count,mode-9);}
    }
    gate.wait();
    crate::tt_bare::rdcycle().wrapping_sub(start)
}
