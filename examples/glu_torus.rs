//! Competition for the complete expanded 512-row Gate/Up product and
//! SiLU. Times all data movement after X staging, including W reads,
//! folded rows, empty epochs, activation, BF16 rounding and redistribution.
//! Like projection_roof, overwrites the RING region of all GDDR banks.
#[allow(dead_code)]
#[path = "probes/torus_plan.rs"]
mod plan;
use tt_muse::schedule::*;
use tt_bare::{Device,Memory};
include!(concat!(env!("OUT_DIR"),"/glu_grid.rs"));
include!("probes/weights.rs");
include!("probes/project_output.rs");
type Run = fn(&mut Device,&[u32;120])->tt_bare::Result<[[u32;5];120]>;

fn main()->tt_bare::Result<()> {
    assert!(!cfg!(muse_phase_profile), "MUSE_BUILD_PHASES=1 disables the projection timer");
    let mut args=std::env::args().skip(1);
    let repeat:usize=args.next().map_or(5,|v|v.parse().unwrap());
    let phases:u32=args.next().map_or(1,|v|v.parse().unwrap());
    assert!(repeat>0 && (1..=3).contains(&phases));
    let mut dev=Device::open()?;
    let _map=dev.topology()?;
    upload(&mut dev,true)?;
    let mut reference=Vec::new();
    let mut paths=vec![("1d",long_selected as Run,LOCAL_GLU,0),("2d",glu_grid,true,0)];
    if args.next().as_deref()==Some("diagnose") {
        for (label,omitted) in [("math",384),("math+X",256),("math+W",128),("X+W",512),("X",768),("W",640)] {
            paths.push((label,glu_grid,true,omitted));
        }
    }
    for (name,image,local,omitted) in paths {
        let mut samples=Vec::new();
        println!("starting {name}");
        for j in 0..=repeat {
            image(&mut dev,&[0;120])?;
            let status=image(&mut dev,&[2|(phases<<4)|64|omitted;120])?;
            if j!=0 { samples.push(status); }
        }
        samples.sort_by_key(|s|s[0][0]);
        let mid=&samples[repeat/2];
        let max=|a:usize,b:usize,h:usize|mid[a..b].iter().map(|v|v[h]).max().unwrap();
        // Folded columns are distributed over three physical rows.
        let peak = |folded: bool| {
            mid.iter().enumerate().filter(|(t,_)| {
                let (_, c) = plan::logical_coords(*t as u32);
                (c >= 12) == folded
            }).map(|(_,row)| row[2]).max().unwrap()
        };
        println!("path={name} n={repeat} phases={phases} cycles={} range={}..{} regular={} folded={} x={} trisc0={} trisc1={} trisc2={}",
            mid[0][0],samples[0][0][0],samples[repeat-1][0][0],peak(false),peak(true),max(0,120,1),
            max(0,120,2),max(0,120,3),max(0,120,4));
        if omitted!=0 {continue;}
        let found=read_output(&mut dev,2,local)?;
        if reference.is_empty() { reference=found; }
        else if reference!=found {
            let i=found.iter().zip(&reference).position(|(a,b)|a!=b).unwrap();
            let count=found.iter().zip(&reference).filter(|(a,b)|a!=b).count();
            let end=(i+8).min(reference.len());
            panic!("{count} mismatches, first at byte {i}, expected {:?}, found {:?}", &reference[i..end],&found[i..end]);
        } else {
            println!("matched all {} bytes",reference.len());
        }
    }
    Ok(())
}
