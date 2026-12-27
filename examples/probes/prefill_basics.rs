// These are 120-tile synchronization, L1 and transport probes, with data
// initialized outside the timed region. Addresses match the wide kernel.
use super::{hw_nvfp4, ondevice_ops as ops, tt};
use tt::{Dram, Local, Noc::{One, Zero}, Peer};

fn buf(a:u32,n:usize) -> &'static mut [f32] {
    unsafe { core::slice::from_raw_parts_mut(a as *mut f32,n) }
}

fn local(a:u32,n:u32) -> Local { Local::new(a,n).unwrap() }
fn sem(a:u32) -> tt::Semaphore { unsafe { tt::Semaphore::new(local(a,64)).unwrap() } }
fn wait_all(t:u32, epoch:u32) {
    unsafe {
        tt::transfers(t,|q| {
            let slot=|n:u32| local(0x1c000+n*64,64);
            q.notify(One,Peer::new(t/12*12,slot(0)).unwrap(),slot(3)).unwrap();
            if t%12==0 {
                sem(0x1c000).wait(12*epoch);
                q.notify(One,Peer::new(0,slot(1)).unwrap(),slot(3)).unwrap();
            }
            if t==0 {
                sem(0x1c040).wait(10*epoch);
                (0x1c080 as *mut u32).write_volatile(epoch);
                q.multicast(Zero,slot(2),tt::Mesh::ALL,slot(2),false,tt::Axis::X).unwrap();
            } else {sem(0x1c080).wait(epoch);}
        })
    }
}

pub fn run<const H:u32>(t:u32, arg:u32) -> u32 {
    const X:u32 = 0x20000;
    const W:u32 = 0x80000;
    const Y:u32 = 0x90000;
    const R:u32 = 0x158000;
    const N:usize=6656;
    if arg==0 {
        if H==0 {
            unsafe {
                for i in 0..4 { ((0x1c000+i*64) as *mut u32).write_volatile(0) }
                for i in 0..2 { ((0x1d000+i*64) as *mut u32).write_volatile(0) }
                for i in 0..16*1024 {
                    ((X + i*4) as *mut u32).write_volatile(0x3f800000);
                    ((Y + i*4) as *mut u32).write_volatile(0);
                }
                for i in 0..6656 {
                    ((W+i*4) as *mut u32).write_volatile(0x3f000000);
                    ((R+i*4) as *mut u32).write_volatile(0x3f000000);
                }
            }
        }
        return 0;
    }
    let gate=tt::Barrier::new(sem(0x1d000),sem(0x1d040),5).unwrap();
    gate.wait();
    if H==0 {wait_all(t,1)}
    gate.wait();
    let start=crate::tt_bare::rdcycle();
    let rounds = arg >> 8;
    let kind=arg&255;
    match kind {
        1 => for _ in 0..rounds { gate.wait(); },
        2 => for r in 0..rounds {
            gate.wait();
            if H==0 {wait_all(t,2+r)}
            gate.wait();
        },
        3..=5 if H==4 => for _ in 0..rounds {
            if kind==3 {
                let inv=ops::inverse_rms(ops::sum_sq_slice(buf(X,N)), N, ops::Norm::Centered);
                ops::centered_into(buf(X,N),buf(W,N),buf(Y,N),inv);
            } else if kind==4 {
                unsafe { crate::tt_bare::trisc2::rvv::scale(X,N as u32,1.) }
                let inv=ops::inverse_rms(ops::sum_sq_slice(buf(X,N)),N,ops::Norm::Post);
                ops::apply_post_norm_residual_slice(buf(R,N),buf(X,N),buf(W,N),inv);
            } else {
                unsafe { (Y as *mut f32).write_volatile(ops::sum_sq_slice(buf(X,N))) }
            }
        },
        6|7 => for _ in 0..rounds {
            if H==2 { hw_nvfp4::load_pair(X,X+16384); }
            gate.wait();
            if H==4 {
                if kind==6 { hw_nvfp4::tile_x(Y); } else { hw_nvfp4::silu(Y,1.,1.); }
            }
            gate.wait();
        },
        8..=11 => unsafe {
            if H==0 && kind!=9 {
                tt::transfers_on(t,Zero,|q| {
                    let n=if kind==11 {34816} else {18432};
                    for i in 0..rounds {
                        let src=Dram::via(t%8,t/8%3,0xc8000000+(t/8*16+i%16)*n,n).unwrap();
                        let e=q.read(Zero,src,local(Y,n)).unwrap();
                        q.wait(e).unwrap();
                    }
                })
            }
            if H==1 && (kind==9 || kind==10) {
                tt::transfers_on(t,One,|q| {
                    for _ in 0..rounds {
                        let d=Peer::new((t+1)%120,local(0xd0000,65536)).unwrap();
                        let e=q.write(One,local(X,65536),d).unwrap();
                        q.wait(e).unwrap();
                    }
                })
            }
        },
        _=>()
    }
    gate.wait();
    crate::tt_bare::rdcycle().wrapping_sub(start)
}
