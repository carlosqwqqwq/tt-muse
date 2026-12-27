//! Validate every RNE element from the full 512x6656 X route. Separate
//! launches make it possible to measure routing, packing and fan-in.
use tt_bare::{Device, Memory};
#[tt_bare::tile(module="src/peak_wire.rs", module="src/hw_nvfp4.rs", module="src/peak_x.rs",module="examples/probes/route.rs")]
mod route_x {
    #[brisc] fn r0(t:u32,a:u32)->u32{route::run::<0>(t,a)}
    #[ncrisc] fn r1(t:u32,a:u32)->u32{route::run::<1>(t,a)}
    #[trisc0] fn r2(t:u32,a:u32)->u32{route::run::<2>(t,a)}
    #[trisc1] fn r3(t:u32,a:u32)->u32{route::run::<3>(t,a)}
    #[trisc2] fn r4(t:u32,a:u32)->u32{route::run::<4>(t,a)}
}
fn main()->tt_bare::Result<()> {
    let mut d=Device::open()?;
    for count in [8,13] {
        route_x(&mut d,&[0;120])?;
        for mode in 0..22 {
            let mut timing=vec![];
            for _ in 0..10 {
                let samples=route_x(&mut d,&[count | mode<<8;120])?;
                let mut cycles=samples.map(|r| *r.iter().max().unwrap());
                cycles.sort_unstable();
                timing.push((cycles[119],cycles[60],cycles[0]));
            }
            timing[1..].sort_unstable();
            let (hi,med,lo)=timing[5];
            println!("count={count} mode={mode} min={lo} median={med} max={hi} us={:.3}",f64::from(hi)/1350.);
        }
        let mut data=vec![0;262144];
        for half in 0..2 {
            for k in 0..count {
                let owner=(k+half*count*4) as usize;
                unsafe{ d.read_memory(Memory::L1(owner),0x90000,&mut data)?; }
                let words=data.as_chunks::<2>().0;
                for c in 0..256 {
                    for i in 0..512 {
                        let (row,col)=(c+half*256,k*512+i);
                        let u=0x34000000u32+((row*6656+col)*13%2048<<16)+((col+row)%3+1)*16384;
                        let idx=c/64*32768+i/16*1024+c%64*16+i%16;
                        assert_eq!(u16::from_le_bytes(words[idx as usize]),((u+32767+((u>>16)&1))>>16) as u16,"row={row} col={col}");
                    }
                }
            }
        }
        println!("verified {} BF16 values",count*512*512);
    }
    Ok(())
}
