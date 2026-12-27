//! Test full-layer NVFP4-to-BFP8 conversion, including GDDR on 8 banks.
//! The supplied numbers are repeats, followed by optional configuration
//! codes. Overwrites GDDR at BASE and RING. Run on an exclusive card.
use tt_muse::schedule::*;
use std::time::Instant;
use tt_bare::{Device, Memory};

include!(concat!(env!("OUT_DIR"),"/layer_example.rs"));
include!("probes/weights.rs");

type Run = fn(&mut Device, &[u32;120])->tt_bare::Result<[[u32;5];120]>;

fn bench(d:&mut Device, run:Run, flags:u32, repeat:usize) -> tt_bare::Result<()> {
    let mut sample=Vec::new();
    let mut hw=Vec::new();
    let mut workers=Vec::new();
    for i in 0..=repeat {
        let start=Instant::now();
        let status=run(d,&[flags;120])?;
        let us=start.elapsed().as_secs_f64()*1e6;
        if i>0 {
            sample.push(us);
            let mut tiles=status.map(|x|x.into_iter().max().unwrap());
            tiles.sort();
            hw.push(tiles[119]);
            workers.push(tiles);
        }
    }
    sample.sort_by(f64::total_cmp);
    hw.sort();
    workers.sort_by_key(|w|w[119]);
    let time=sample[repeat/2];
    let tiles=workers[repeat/2];
    let bytes=LAYER_BYTES as u64/18432*8*(PANEL8+18432) as u64;
    println!("code={} block={} port={} depth={} n={repeat} us={time:.2} range={:.2}..{:.2} GB/s={:.2} cycles={} median_tile={} p95_tile={} spread={}",
        flags>>8,1<<(flags>>8&3),(flags>>10&3),1<<(flags>>12&3),sample[0],sample[repeat-1],
        bytes as f64 / time / 1000., hw[repeat/2],tiles[60],tiles[114],tiles[119]-tiles[0]);
    Ok(())
}
fn main()->tt_bare::Result<()> {
    let mut args=std::env::args().skip(1);
    let repeat:usize=args.next().map_or(5,|a|a.parse().unwrap());
    let mut codes:Vec<u32>=args.map(|a|a.parse().unwrap()).collect();
    if codes.is_empty(){codes=vec![0,16,32,48,33,34,35,36,40,44];}
    let mut d=Device::open()?;
    upload(&mut d,false)?;
    println!("reference");
    bench(&mut d,prefill_long_expand,0,repeat)?;
    let bytes=RING_BYTES as usize;
    let mut reference=vec![0;bytes*8];
    for (bank,v) in reference.chunks_exact_mut(bytes).enumerate(){
        unsafe{d.read_memory(Memory::Gddr(bank),RING as usize,v)?;}
        assert!(v.chunks_exact(PANEL8 as usize).all(|p| !p[..2048].contains(&255) && p[2048..].iter().any(|x|*x!=0)));
    }
    // A candidate must write the full range. Distinct poison before
    // each configuration catches a dropped first or last column.
    let mut probe=vec![0;bytes];
    for code in codes {
        assert!(code<448);
        if std::env::var_os("MUSE_LAYER_SWEEP").is_some(){bench(&mut d,prefill_stream_expand,code<<8,repeat)?; continue;}
        probe.fill(0xff);
        for bank in 0..8 {
            unsafe{ d.write_memory(Memory::Gddr(bank),RING as usize,&probe)?; }
        }
        bench(&mut d,prefill_stream_expand,code<<8,repeat)?;
        for (bank,v) in reference.chunks_exact(bytes).enumerate(){
            unsafe{ d.read_memory(Memory::Gddr(bank),RING as usize,&mut probe)?; }
            if v!=probe {
                let i=v.iter().zip(&probe).position(|(a,b)|a!=b).unwrap();
                panic!("bank {bank} first mismatch {i}, expected {} got {}",v[i],probe[i]);
            }
        }
        println!("matched {} B",reference.len());
    }
    Ok(())
}
