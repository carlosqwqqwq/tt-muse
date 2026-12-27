// Fixed-K vertical W rotation and horizontal X distribution. All NoC
// writes are acknowledged. A marker is sent only after its data commits.
// Neither the owner nor a neighbor can reuse a wave before retirement.
use super::{engine::device::*,hw_nvfp4,peak_wire,prefill_v2::*,schedule::*,torus_plan::*,tt};
use tt::{Dram,Peer,Noc::{One,Zero}};

const W_MAIL:u32=0x1b800; // raw DMA from previous row
const W_FROM:u32=0x1b840;
const W_READY:u32=0x1b880; // BRISC to local TRISC0
const W_USED:u32=0x1b8c0;
const W_FREE:u32=0x1b900; // next row has finished last wave
const X_READY:u32=0x1b940; // raw horizontal marker
const X_FROM:u32=0x1b980;
const X_USED:u32=0x1b9c0;
const X_ARRIVE:u32=0x1ba00;
const X_REPLY:u32=0x1ba40;

#[inline(always)]
fn stamp(addr:u32,value:u32) {
    unsafe {
        (addr as *mut u32).write_volatile(value);
        // Publish to L1 before initiating a NoC command in MMIO.
        let _ = (addr as *const u32).read_volatile();
    }
    crate::tt_bare::fence();
}
#[inline(always)]
fn wait(addr:u32,value:u32) {
    super::projection_schedule::wait_marker(addr,value);
}
#[inline(always)]
fn pos(i:u32)->u32 { X+(i&1)*65536 }
#[inline(always)]
fn src(k:u32)->u32 { OWNER+k/12*65536 }

#[inline(never)]
fn fill(t:u32) {
    for i in 0..65536 { unsafe { ((OUTPUT+i*4) as *mut u32).write_volatile(0xffff_ffff); } }
    for addr in (W_MAIL..X_REPLY+64).step_by(64) { stamp(addr,0); }
    for j in 0..4 { stamp(0x1d000+j*64,0); }
    for j in 0..9 { stamp(0x1c000+j*64,0); }
    for a in (SUM..OWNER).step_by(4) {unsafe{ (a as *mut u32).write_volatile(0); }}
    for a in (X..X+131072).step_by(4) {unsafe{ (a as *mut u32).write_volatile(0x3d013d02); }}
    for a in (w(0,0)..ACT).step_by(4) {unsafe{ (a as *mut u32).write_volatile(0x74747474); }}
    let (r,c)=logical_coords(t);
    if c<12 {
        for k in (c..13).step_by(12) {
            // Same sequence as projection.rs. Only generate one 64-row
            // strip per owner, skipping the earlier page(s) of that stream.
            let mut seed=(k+52*(r/4)+113)*773;
            for j in 0..(r%4+1)*16384 {
                seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if j>=r%4*16384 {
                    unsafe { ((src(k)+j%16384*4) as *mut u32).write_volatile(0x3d003d00|seed&0x80ff80ff); }
                }
            }
        }
    }
}

// Each of eight physical rows has an independent multicast tree on NoC1.
// The three folded columns receive explicit writes. Credits are accumulated
// by the unique sender per K. Column 0 sends both K=0 and K=12.
#[inline(never)]
fn distribute(t:u32,win:u32) {
    let (row,_)=logical_coords(t);
    unsafe {
        tt::transfers_on(t,One,|q| {
            for k in 0..13 {
                let i=13*win+k;
                let home=logical_tile(row,k%12);
                counter(X_USED).wait(i.saturating_sub(1));
                q.notify(One,Peer::new(home,loc(X_ARRIVE,64)).unwrap(),loc(X_REPLY,64)).unwrap();
                if t==home {
                    let visit=if k%12==0 {2*win+k/12+1} else {win+1};
                    counter(X_ARRIVE).wait(15*visit);
                    for (from,dst,n) in [(src(k),pos(i),65536),(X_FROM,X_READY,64)] {
                        if n==64 {stamp(from,i+1);}
                        if row<7 {
                            q.multicast(One,loc(from,n),tt::Mesh::row(t).unwrap(),loc(dst,n),true,tt::Axis::X).unwrap();
                        } else {
                            for j in 0..3 {
                                let mesh=tt::Mesh::new(logical_tile(row,j*4),1,4).unwrap();
                                q.multicast(One,loc(from,n),mesh,loc(dst,n),true,tt::Axis::X).unwrap();
                            }
                        }
                        for col in 12..15 {
                            let peer=Peer::new(logical_tile(row,col),loc(dst,n)).unwrap();
                            let _=q.write(One,loc(from,n),peer).unwrap();
                        }
                        q.barrier();
                    }
                }
                wait(X_READY,i+1);
            }
        })
    }
}

// BRISC owns NoC0 throughout rotation. Read tickets use command
// buffer 0 and the IDs allocated by Transfers (1..=12). All outgoing
// writes use buffer 1, a disjoint ticket 13, and nonposted ACKs.
#[inline(always)]
fn reg(off:u32,v:u32) {
    unsafe {crate::tt_bare::dataflow::write_command(0xffb20800,off,v);}
}
#[inline(always)]
fn drain() {
    crate::tt_bare::fence();
    unsafe { while (0xffb20274u32 as *const u32).read_volatile()&255!=0 {} }
    crate::tt_bare::fence();
}
#[inline(always)]
fn emit(from:u32,to:u32,bytes:u32) {
    reg(0,from); reg(12,to); reg(32,bytes); crate::tt_bare::fence();
    reg(64,1);
    unsafe {while (0xffb20840u32 as *const u32).read_volatile()!=0 {} }
}

#[inline(never)]
fn rotate(t:u32,win:u32) {
    let (r,c)=logical_coords(t);
    let next=logical_tile((r+1)%8,c);
    let prev=logical_tile((r+7)%8,c);
    drain();
    reg(4,0); reg(8,peak_wire::xy(t)); reg(16,0);
    reg(20,peak_wire::xy(next));reg(24,13<<10); reg(28,0x12);reg(36,0);
    let g=(win*8+r)*15+c;
    let source=|step| {
        let (bank,panel)=panel_at(g,13,2,step);
        let addr=RING+((weights(0,2)-BASE)/18432+panel)*PANEL8;
        Dram::via(bank,(g/8)%3,addr,PANEL8).unwrap()
    };
    unsafe {
        tt::transfers_on(t,Zero,|q| {
            let mut pending=None;
            if g<312 {pending=Some(q.read(Zero,source(0),loc(w(0,0),PANEL8)).unwrap());}
            for step in 0..26 {
                let seq=win*26+step;
                if let Some(e)=pending.take() { q.wait(e).unwrap(); }
                if g<312 && step<25 {
                    pending=Some(q.read(Zero,source(step+1),loc(w(step+1,0),PANEL8)).unwrap());
                }
                for hop in 0..8 {
                    let epoch=seq*8+hop+1;
                    if hop>0 { wait(W_MAIL,epoch); }
                    counter(W_READY).swap(epoch);
                    if hop==7 {break;}
                    if hop==0 {wait(W_FREE,seq);}
                    let (_,id)=weight(win,r,c,hop);
                    if id<312 {
                        let from=w(step,hop);
                        let to=w(step,hop+1);
                        emit(from,to,16384);
                        emit(from+16384,to+16384,16384);
                        emit(from+32768,to+32768,2048);
                    }
                    // Also retire the previous marker, if any, before
                    // its source word is reused. Empty hops send markers.
                    drain();
                    stamp(W_FROM,epoch+1);
                    emit(W_FROM,W_MAIL,64);
                }
                counter(W_USED).wait(seq+1);
                drain();
                stamp(W_FROM,seq+1);
                reg(20,peak_wire::xy(prev));
                emit(W_FROM,W_FREE,64);
                drain();
                reg(20,peak_wire::xy(next));
            }
        })
    }
}

pub fn await_panel(seq:u32,hop:u32) {
    counter(W_READY).wait(seq*8+hop+1);
}
#[inline(never)]
fn multiply<const H:u32>(t:u32,win:u32,arg:u32) {
    let (r,c)=logical_coords(t);
    let gate=tt::Barrier::new(counter(0x1d080),counter(0x1d0c0),3).unwrap();
    let mut first=true;
    for step in 0..26 {
        let seq=win*26+step;
        let i=seq/2;
        if H==2 && step%2==0 {wait(X_READY,i+1);}
        let live=if win<2 {8}else if c<12 {5}else{4};
        if arg&512==0 {
            hw_nvfp4::matrix_panels::<H,true,false,true,false>(
                gate,pos(i),SUM+((step%2)*8)*16384,arg>>4&3,step>=2,live,true,
                w(step,0),32,first,6|(seq<<16)|(r<<24),
            );
            first=false;
        }
        if H==2 {
            await_panel(seq,7);
            counter(W_USED).swap(seq+1);
            if step%2==1 {counter(X_USED).swap(i+1);}
        }
    }
}

#[inline(never)]
fn activate<const H:u32>(t:u32,win:u32) {
    let (r,c)=logical_coords(t);
    let sends=if H<2 {Some(peak_wire::Writes::new(t,H,8192))} else {None};
    for p in 0..8 {
        let g=(win*8+p)*15+c;
        if g>=312 {break;}
        let src=SUM+p*16384;
        if H==2 {hw_nvfp4::load_pair(src,src+131072);}
        rendezvous();
        if H==4 {hw_nvfp4::silu(ACT+p*8192,0.015625,0.015625);}
        rendezvous();
        let peer=13+g/8+r/4*52;
        if let Some(ref tx)=sends {
            if peak_wire::direction(t,peer)==H {
                tx.send(ACT+p*8192,peer,OUTPUT+r%4*65536+g%8*8192);
            }
        }
    }
    if let Some(tx)=sends {tx.drain();}
}

pub fn run<const H:u32>(t:u32,arg:u32)->u32 {
    if H==2 {hw_nvfp4::init_packer();}
    if arg==0 {if H==0 {fill(t);} return t;}
    let mut team=Team::<512>{t,h:H,epoch:0};
    team.sync();
    let start=clock();
    let mut raw=0;
    for win in 0..3 {
        let before=clock();
        if H==0 {
            if arg&256==0 {rotate(t,win);}
            else {counter(W_READY).swap((win+1)*26*8);}
        }
        else if H==1 {
            if arg&128==0 { distribute(t,win); }
            else {stamp(X_READY,(win+1)*13);}
        }
        else {multiply::<H>(t,win,arg);}
        raw+=clock().wrapping_sub(before);
        rendezvous();
        activate::<H>(t,win);
        team.sync();
    }
    if H==0 {clock().wrapping_sub(start)}else{raw}
}
