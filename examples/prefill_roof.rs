//! Hardware reference rates for the 512-row prefill. Run with the card idle.
//! Writes nonzero test inputs into the long residual scratch at 0xc8000000.
use tt_bare::{Device, Memory};
#[path = "probes/roof_layout.rs"]
mod layout;

#[tt_bare::tile(module = "src/hw_nvfp4.rs", module = "src/ondevice_ops.rs", module = "examples/probes/prefill_basics.rs")]
mod basic {
    #[brisc]
    fn r0(t:u32,a:u32)->u32 { prefill_basics::run::<0>(t,a) }
    #[ncrisc]
    fn r1(t:u32,a:u32)->u32 { prefill_basics::run::<1>(t,a) }
    #[trisc0]
    fn r2(t:u32,a:u32)->u32 { prefill_basics::run::<2>(t,a) }
    #[trisc1]
    fn r3(t:u32,a:u32)->u32 { prefill_basics::run::<3>(t,a) }
    #[trisc2]
    fn r4(t:u32,a:u32)->u32 { prefill_basics::run::<4>(t,a) }
}

fn check(d:&mut Device,kind:u32,n:u32)->tt_bare::Result<()> {
    let read=|d:&mut Device,t,base,len|->tt_bare::Result<Vec<u8>> {
        let mut bytes=vec![0;len];
        unsafe { d.read_memory(Memory::L1(t),base,&mut bytes)?; }
        Ok(bytes)
    };
    for t in 0..120 {
        if (3..=5).contains(&kind) {
            let expected=match kind {3=>1.4999925,4=>0.5+1.5*n as f32,_=>6656.};
            let data=read(d,t,if kind==4 {0x158000}else{0x90000},if kind==5 {4}else{26624})?;
            for &x in data.as_chunks::<4>().0 {
                let v=f32::from_le_bytes(x);
                assert!((v-expected).abs()<2e-5, "case={kind} tile={t} {v} vs {expected}");
            }
        }
        if kind==6 || kind==7 {
            let bytes=read(d,t,0x90000,if kind==6 {65536}else{8192})?;
            for (i,&pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let expected=if kind==6 { if i%1024<256 {0x3f80} else {0} }else{0x3f3b};
                assert_eq!(u16::from_le_bytes(pair),expected, "case={kind} tile={t} index={i}");
            }
        }
        if kind==8 || kind==10 || kind==11 {
            assert!(read(d,t,0x90000,if kind==11 {34816}else{18432})?.iter().all(|&x| x==1+(t%8) as u8));
        }
        if kind==9 || kind==10 {
            assert!(read(d,t,0xd0000,65536)?.as_chunks::<4>().0.iter().all(|&x| f32::from_le_bytes(x)==1.));
        }
    }
    Ok(())
}
fn main()->tt_bare::Result<()> {
    println!("projection_ops={} B_ideal_cycles={} useful/issued_pairs_512={}/{}",
        layout::projection_ops(512),layout::projection_cycles(512,[2,2,1,1]),layout::pairs(0,512,false),layout::executed_pairs(0,512,false));
    let mut d=Device::open()?;
    for bank in 0..8 {
        let data=vec![1+bank as u8; 15*16*34816];
        unsafe { d.write_memory(Memory::Gddr(bank),0xc8000000,&data)?; }
    }
    println!("case rounds min_cycles med_cycles max_cycles us_per_iter gddr_GBs noc_GBs");
    for (i,label) in ["local_gate","team_sync","pre_norm","post_scale_norm_res","sum_sq","pack_16x512","silu_4096","panel_GDDR","noc_peer","simultaneous","panel8_GDDR"].iter().enumerate() {
        let kind=i as u32+1;
        let n=if kind==1 {4096} else if kind==2 {512} else {64};
        let mut samples=Vec::new();
        for _ in 0..6 {
            basic(&mut d,&[0;120])?;
            let timing=basic(&mut d,&[kind | (n<<8);120])?;
            let mut times=timing.map(|r| *r.iter().max().unwrap());
            times.sort_unstable();
            samples.push((times[0],times[60],times[119]));
        }
        check(&mut d,kind,n)?;
        samples[1..].sort_by_key(|x| x.2);
        let (lo,med,hi)=samples[3];
        let us=f64::from(hi)/f64::from(n)/1350.;
        let dram=match kind {8|10=>18432.,11=>34816.,_=>0.};
        let noc=if kind==9 || kind==10 {65536.}else{0.};
        println!("{label} {n} {lo} {med} {hi} {us:.4} {:.3} {:.3}",120.*dram/us/1000.,120.*noc/us/1000.);
    }
    Ok(())
}
