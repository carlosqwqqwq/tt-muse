//! Compare the two SiLU programs over all 120 tiles, exercising both
//! sides of the clamp. Guard 64 bytes before and after each output.
use tt_bare::{Device,Memory};
include!(concat!(env!("OUT_DIR"),"/silu_roof.rs"));

fn main() -> tt_bare::Result<()> {
    let mut d=Device::open()?;
    let mut reference=vec![vec![0u8;65536+128];120];
    for k in 1..=2 {
        for (i,run) in [silu_reference,silu_selected].into_iter().enumerate() {
            run(&mut d,&[0;120])?;
            let mut times=vec![];
            for _ in 0..9 {
                let times_all=run(&mut d,&[k;120])?;
                times.push(times_all.iter().map(|arr|arr[4]).max().unwrap());
            }
            times.sort_unstable();
            let mut current=vec![0;65536+128];
            for (t,r) in reference.iter_mut().enumerate() {
                unsafe {d.read_memory(Memory::L1(t),0x2ffc0,&mut current)?;}
                for guard in [0,65536+64] {
                    assert!(current[guard..guard+64].chunks_exact(2).all(|v|v==[0xc0,0x7f]));
                }
                assert!(current[64..65536+64].chunks_exact(2).all(|v|v!=[0xc0,0x7f]));
                if i==0 {r.copy_from_slice(&current);}
                else if let Some(p)=r.iter().zip(&current).position(|(a,b)|a!=b) {
                    panic!("tile {t} index {p} expected {} got {}",r[p],current[p]);
                }
            }
            println!("scale={k} selected={} min={} med={} max={} checked={}",i==1,times[0],times[4],times[8],120*32768);
        }
    }
    Ok(())
}
