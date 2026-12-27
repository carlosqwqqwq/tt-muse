// QKV and Gate/Up receive normalized rows. O receives the result of
// attention and must always do the ties-to-even adjustment locally.
#[inline(always)]
pub const fn bias_on_pack(early: bool, count: u32) -> bool {
    !early || count != 13
}

#[cfg(target_arch="riscv32")]
#[inline(always)]
pub fn tile_x(dst:u32) {
    pack_tile(dst,true)
}

// Integer ties-to-even correction when the input was not biased by
// apply_dst. Only a private scratch row is adjusted.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn bias_dst(rows:u32) {
    use crate::tt_bare::tensix::{drain,op};
    unsafe {
        crate::tt_bare::tensix_seq!(0xb2010000u32,0x3700000fu32,0x8a00300au32,0x71227fffu32);
        // Record four adjacent parity vectors. Changing the Dst base
        // between replays saves 252 dynamic RISC-V address pairs.
        crate::tt_bare::tensix_seq!(0x04000183u32);
        for a in (0..8).step_by(2) {
            op(0x7003e000 + a);
            crate::tt_bare::tensix_seq!(0x7a00f045u32,0x7afe1445u32,0x79000204u32,0x79000404u32);
            op(0x7204e000 + a);
        }
        for a in (8..rows).step_by(8) {
            op(0xb2010000+a);
            crate::tt_bare::tensix_seq!(0x04000180u32);
        }
        crate::tt_bare::tensix_seq!(0xb2010000u32,0xa28e0800u32);
        drain();
    }
}

// One tile contributes 16 tokens × 512 channels per call. Dst is FP32
// row-major. In L1, each face covers 64 tokens by 16 BF16 channels.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn pack_tile(dst:u32,bias:bool) {
    use crate::tt_bare::tensix::{cfg,drain};
    unsafe {
        for (i,v) in [
            (12,2048<<16), (13,64), (15,2048), (18,1),
            (68,0), (40,0), (70,0x59), (69,dst/16-1),
        ] {
            cfg(i,v);
        }
        if bias { bias_dst(512); } else { crate::tt_bare::fence(); }
        // Pack AddrMod 1 advances the input token by 2048 B. After
        // 16 tokens, AddrMod 2 clears Y, advances the source face
        // 64 B and the output face 2048 B. Last closes each face.
        crate::tt_bare::tensix_seq!(
            0xb2260001u32,0xb2275020u32,0x5e803c00u32,
            0x5480000fu32,0x50840000u32,0x04000103u32,
        );
        crate::tt_bare::tensix_seq!(repeat 15; 0x41008100u32);
        crate::tt_bare::tensix_seq!(0x41010101u32);
        for _ in 1..32 {
            crate::tt_bare::tensix_seq!(0x04000100u32);
        }
        drain();
        crate::tt_bare::tensix_seq!(0xb2260000u32,0xb2270000u32);
        cfg(15,0);
        crate::tt_bare::fence();
    }
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn route(t:u32,h:u32,count:u32,mode:u32,ready:u32) {
    use super::peak_wire::{Writes,direction};
    let noc=1-h;
    let sends=Writes::new(t,noc,2048);
    let mut inflight=0;
    for c in (t..512).step_by(120) {
        if ready!=0 {
            let sem=unsafe { crate::tt_bare::Semaphore::new(crate::tt_bare::Local::new(ready,64).unwrap()).unwrap() };
            sem.wait(rms_ticket(c));
        }
        for j in 0..count {
            let i=if mode>=4 {(j+t)%count}else{j};
            let peer=c/64*count+i;
            let select=match mode&3 {
                0=>1,
                1=>i&1,
                2=>c&1,
                _=>direction(t,peer)
            };
            if select!=noc {continue;}
            sends.send(0x90000+c/120*0x28000+i*2048,peer,0x20000+c%64*2048);
            inflight+=1;
            if inflight%32==0 {sends.drain();}
        }
    }
    sends.drain();
}

#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn gather(t:u32,h:u32,count:u32,mode:u32) {
    use super::peak_wire::Writes;
    let part=t/count;
    let peer=part/4*4*count+t%count;
    if part%4!=0 {
        let sends=Writes::new(t,h,16384);
        for i in 0..4 {
            if gather_noc(t,peer,part,i,mode)!=h {continue}
            sends.send(0x90000+i*16384,peer,0x90000+part%4*65536+i*16384);
        }
        sends.drain();
    }
}

#[inline(always)]
pub const fn rms_ticket(row:u32)->u32 { row/120+1 }

#[inline(always)]
pub const fn gather_noc(t:u32,peer:u32,part:u32,i:u32,mode:u32)->u32 {
    use super::peak_wire::direction;
    match mode {
        0=>direction(t,peer),
        1=>i&1,
        2=>i/2,
        3=>(part+i)&1,
        4=>(t+i)&1,
        5=>part&1,
        6=>t&1,
        7=>(part+t)&1,
        8=>1-direction(t,peer),
        9=>if i==3 {1-direction(t,peer)} else {direction(t,peer)},
        10=>if part%4==2 {i&1} else {(part%4)/2},
        11=>if part%4==2 {i&1} else {1-(part%4)/2},
        _=>(part+i/2+t/12)&1,
    }
}

// QKV scatter has consumed every source slot before the first flash
// wave can write these 128 KiB. All KV/softmax pages end below 0x90000.
// The O tilizer writes [0x90000,0xd0000) before X multicast can reuse
// this scratch. The five residual slots start at 0x158000.
pub const O_SCRATCH:u32=0xd0000;
#[inline(always)]
pub const fn o_input(token:u32,head:u32)->(u32,u32) {
    (token/64*8+head/4, O_SCRATCH + token%64*2048 + head%4*512)
}

// Every group of 16 queries in a Flash job has a single logical head.
// Its 8 faces of 16 BF16 values occupy 8 contiguous 512-byte packets.
// The destination is the O multicast source after the old gather.
#[inline(always)]
pub const fn o_strip(token:u32,head:u32)->(u32,u32) {
    let peer=token/256*32+head/4;
    let first=0x90000+token%256/64*65536+head%4*16384+token%64*32;
    (peer,first)
}

#[inline(always)]
pub const fn o_local(i:u32,face:u32)->u32 {
    i/16*4096+face*512+i%16*32
}
