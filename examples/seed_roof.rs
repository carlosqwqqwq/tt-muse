//! Verify direct first-chunk expansion against both reference paths.
//! Run exclusively. Overwrites layer zero and the temporary ring.
#[cfg(muse_seed_layer)]
use tt_muse::schedule::*;
#[cfg(muse_seed_layer)]
use tt_bare::{Device,Memory};
#[cfg(muse_seed_layer)]
include!(concat!(env!("OUT_DIR"),"/layer_example.rs"));
#[cfg(muse_seed_layer)]
include!(concat!(env!("OUT_DIR"),"/projection_roof.rs"));
#[cfg(muse_seed_layer)]
include!(concat!(env!("OUT_DIR"),"/seed_roof.rs"));
#[cfg(muse_seed_layer)]
include!("probes/weights.rs");
#[cfg(muse_seed_layer)]
include!("probes/project_output.rs");

#[cfg(muse_seed_layer)]
fn main()->tt_bare::Result<()> {
    let samples:usize=std::env::args().nth(1).map_or(7,|v|v.parse().unwrap());
    let mut d=Device::open()?;
    upload(&mut d,false)?;
    prefill_long_expand(&mut d,&[0;120])?;
    let bytes=RING_BYTES as usize;
    let mut reference=vec![0;8*bytes];
    let mut buf=vec![0xff;bytes];
    for (bank,part) in reference.chunks_exact_mut(bytes).enumerate() {
        unsafe {
            d.read_memory(Memory::Gddr(bank),RING as usize,part)?;
            d.write_memory(Memory::Gddr(bank),RING as usize,&buf)?;
        }
    }
    prefill_long_expand(&mut d,&[0;120])?; // Clear all local barrier phases.
    for bank in 0..8 {
        unsafe {d.write_memory(Memory::Gddr(bank),RING as usize,&buf)?;}
    }
    for p in 0..4 {
        let arg=p | (if p<2 {2} else {1})<<4 |64;
        short_selected(&mut d,&[0;120])?;
        short_selected(&mut d,&[arg;120])?;
        let y=read_output(&mut d,p,LOCAL_GLU)?;
        let mut times=Vec::new();
        for i in 0..=samples {
            seed_selected(&mut d,&[0;120])?;
            let t=seed_selected(&mut d,&[arg;120])?;
            if i>0 {times.push(t[0][0]);}
        }
        let actual=read_output(&mut d,p,LOCAL_GLU)?;
        assert!(actual==y,"stage {p} output mismatch");
        times.sort_unstable();
        println!("projection {p} matched {} bytes, n={samples}, P50 {:.2} us, cycles {times:?}", y.len(),f64::from(times[samples/2])/1350.);
    }
    for (bank,part) in reference.chunks_exact(bytes).enumerate() {
        unsafe {d.read_memory(Memory::Gddr(bank),RING as usize,&mut buf)?;}
        if part!=buf {
            let i=part.iter().zip(&buf).position(|(a,b)|a!=b).unwrap();
            panic!("bank {bank} byte {i} expected {} got {}",part[i],buf[i]);
        }
    }
    println!("matched {} B across all 8 banks",reference.len());
    Ok(())
}

#[cfg(not(muse_seed_layer))]
fn main() {
    eprintln!("Build with MUSE_BUILD_SEED=1 and the optimized long images");
}
