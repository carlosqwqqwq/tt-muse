// One NVFP4 panel expands to a BFP8 panel of 34816 bytes. The small
// 2 KiB prefix contains the implicit exponent for the nibble unpacker.
// Neither input nor output scratch overlaps the saved residual rows.
pub const SLOTS: u32 = 8;

pub const fn input(n:u32) -> u32 { 0x20000+(n%SLOTS)*20480 }
pub const fn output(n:u32) -> u32 { 0x80000+(n%SLOTS)*65536 }
pub const fn credit(n:u32) -> u32 { (n+1).saturating_sub(SLOTS) }
pub const fn column(lane:u32,n:u32,block:u32,width:u32) -> u32 {
    (n/block*width+lane)*block+n%block
}
pub const fn steps(lane:u32,count:u32,block:u32,width:u32) -> u32 {
    let chunk=block*width;
    let last=(count%chunk).saturating_sub(lane*block);
    count/chunk*block+if last>block {block}else{last}
}

// Bank, lane in bank, workers per bank, port. NoC 0 responses move
// east then south, NoC 1 writes retrace them. Workers x=1..6 service
// GDDR x=0. Workers x=11..16 service GDDR x=9. Numbering here is for
// the measured, translated Blackhole P150a map in audit/peak/ports.log.
pub const fn route(t:u32,r:u32)->(u32,u32,u32,u32) {
    let x=t%6;
    let y=t/12+2;
    let group=(t%12/6)*4;
    if r==0 { return (t%8,t/8,15,t/8%3); }
    if r==1 {
        let (b,i,p)=match y {
            2=>(0,6+x,1), 3 if x<3=>(0,12+x,0),
            3=>(1,9+x,0), 4=>(1,6+x,2),
            5 if x<3=>(2,12+x,1), 5=>(3,9+x,0),
            6=>(3,6+x,2), 7=>(3,x,1), 8=>(2,6+x,2),
            9=>(2,x,0),10=>(1,x,1),_=>(0,x,2),
        };
        return (group+b,i,15,p);
    }
    let (b,i,p)=match y {
        2=>(0,1,1), 3=>(1,1,2), 4=>(2,1,1),
        5=>(3,1,0), 7=>(3,0,1),
        9=>(2,0,0),10=>(1,0,1),11=>(0,0,2),_=>(0,3,0),
    };
    let width=match r {2=>12,3=>6,4=>8,5=>10,_=>7};
    (group+b,i*6+x,width,p)
}

#[cfg(target_arch="riscv32")]
use super::{tt,hw_nvfp4,schedule::*};

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn run<const H:u32>(t:u32,arg:u32)->u32 {
    use tt::{Dram,Local,Noc::{Zero,One}};
    let begin=crate::tt_bare::rdcycle();
    let l=arg&63;
    let block=1<<(arg>>8&3);
    let (bank,lane,width,best)=route(t,arg>>14);
    if lane>=width {return 0;}
    let count=steps(lane,LAYER_BYTES/18432,block,width);
    let port=match arg>>10&3 { 0=>best, 1=>lane%3, 2=>(lane+H)%3,_=>0 };
    let loc=|a,n| Local::new(a,n).unwrap();
    let sem=|a| unsafe { tt::Semaphore::new(loc(a,64)).unwrap() };
    let start=tt::Barrier::new(sem(0x1d000), sem(0x1d040),5).unwrap();
    let gate=tt::Barrier::new(sem(0x1d080),sem(0x1d0c0),3).unwrap();
    let fetched=sem(0x1b400);
    let consumed=sem(0x1b440);
    let ready=sem(0x1b480);
    let written=sem(0x1b4c0);
    if H==0 {
        for flag in [fetched,consumed,ready,written] { flag.swap(0); }
        for n in 0..SLOTS {
            for a in (input(n)..input(n)+2048).step_by(4) {
                unsafe { (a as *mut u32).write_volatile(0x80808080); }
            }
        }
    }
    if H==2 { hw_nvfp4::init_packer(); }
    start.wait();
    if H<2 {
        let noc=if H==0 {Zero}else{One};
        let depth=1u32<<(arg>>12&3);
        unsafe {
            tt::transfers_on(t,noc,|q| {
                let mut busy=[const {None};SLOTS as usize];
                for n in 0..count+depth {
                    let event=&mut busy[(n%depth)as usize];
                    if n>=depth {
                        q.wait(event.take().unwrap()).unwrap();
                        let complete=n-depth+1;
                        if H==0 {fetched.swap(complete);} else {written.swap(complete);}
                    }
                    if n>=count {continue;}
                    let col=column(lane,n,block,width);
                    if H==0 {
                        consumed.wait(credit(n));
                        let dram=Dram::via(bank,port,weights(l,0)+col*18432,18432).unwrap();
                        *event=Some(q.read(noc,dram,loc(input(n)+2048,18432)).unwrap());
                    } else {
                        ready.wait(n+1);
                        let dram=Dram::via(bank,port,RING+col*PANEL8,PANEL8).unwrap();
                        *event=Some(q.write(noc,loc(output(n),PANEL8),dram).unwrap());
                    }
                }
            });
        }
    } else {
        for n in 0..count {
            if H==2 { fetched.wait(n+1); }
            if H==4 { written.wait(credit(n)); }
            hw_nvfp4::expand::<H,true,512>(
                gate,input(n)+(n%SLOTS),true,true,true,n==0,
            );
            if H==2 { consumed.swap(n+1); }
            if H==4 { ready.swap(n+1); }
        }
    }
    start.wait();
    crate::tt_bare::rdcycle().wrapping_sub(begin)
}
