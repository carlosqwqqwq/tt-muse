//! Verify the complete X gather and time the tilizer-to-NoC handoff.
use tt_bare::{Device,Memory};

#[tt_bare::tile(module="src/peak_wire.rs",module="src/hw_nvfp4.rs",module="src/peak_x.rs",module="examples/probes/x_overlap.rs")]
mod tile_and_gather {
    #[brisc] fn r0(t:u32,a:u32)->u32{x_overlap::run::<0>(t,a)}
    #[ncrisc] fn r1(t:u32,a:u32)->u32{x_overlap::run::<1>(t,a)}
    #[trisc0] fn r2(t:u32,a:u32)->u32{x_overlap::run::<2>(t,a)}
    #[trisc1] fn r3(t:u32,a:u32)->u32{x_overlap::run::<3>(t,a)}
    #[trisc2] fn r4(t:u32,a:u32)->u32{x_overlap::run::<4>(t,a)}
}

fn check(d:&mut Device,count:u32)->tt_bare::Result<()> {
    let mut data=vec![0;262144];
    for half in 0..2 {
        for k in 0..count {
            let owner=(k+half*count*4) as usize;
            unsafe {d.read_memory(Memory::L1(owner),0x90000,&mut data)?;}
            let words=data.as_chunks::<2>().0;
            for c in 0..256 {
                let t=(half*4+c/64)*count+k;
                for col in 0..512 {
                    let i=c%64*512+col;
                    let id=(t*32768+i).wrapping_mul(1664525).wrapping_add(1013904223);
                    let u=(id&0x807f0000)|((112+((id>>23)%30))<<23)|[0,0x7fff,0x8000,0x8001][i as usize%4];
                    // Independent RNE including adjacent and exact midpoint cases.
                    let lo=u&65535;
                    let hi=(u>>16) as u16;
                    let want=hi+u16::from(lo>32768 || lo==32768 && hi&1==1);
                    let j=c/64*32768+col/16*1024+c%64*16+col%16;
                    assert_eq!(u16::from_le_bytes(words[j as usize]),want,"tile={t} row={c} col={col}");
                }
            }
        }
    }
    Ok(())
}

fn main()->tt_bare::Result<()> {
    let mut d=Device::open()?;
    for count in [8,13] {
        for mode in 0..6u32 {
            // Clear all receivers before each comparison, so a missing packet
            // cannot match data left in L1 by an earlier mode.
            tile_and_gather(&mut d,&[0;120])?;
            let mut timing=vec![];
            for trial in 0..12 {
                let samples=tile_and_gather(&mut d,&[count|mode<<8;120])?;
                let mut cycles=samples.map(|r|*r.iter().max().unwrap());
                cycles.sort_unstable();
                if trial==0 || trial==11 {check(&mut d,count)?;}
                if trial>0 {timing.push((cycles[119],cycles[60],cycles[0]));}
            }
            let raw=timing.iter().map(|x|x.0).collect::<Vec<_>>();
            timing.sort_unstable();
            let (hi,med,lo)=timing[5];
            println!("count={count} mode={mode} min={lo} median={med} max={hi} us={:.3} checked={} raw={raw:?}",
                f64::from(hi)/1350.,count*512*512);
        }
    }
    Ok(())
}
