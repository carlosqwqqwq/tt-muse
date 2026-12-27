//! Sample the running selected projection through the existing ARC client.
//! This includes the reset and nonzero input generator between calls.
//! Use projection_pairs for timing. Both programs require exclusive use.
use tt_muse::schedule::*;
use std::time::{Duration, Instant};
use tt_bare::{Device, Memory};

include!(concat!(env!("OUT_DIR"), "/projection_roof.rs"));
include!("probes/weights.rs");
include!("probes/project_output.rs");

fn main() -> tt_bare::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        6,
        "projection_power long|short H|A|B 0|1|2|3 iterations FILE.csv"
    );
    let path = std::path::Path::new(&args[5]);
    assert!(!path.exists());
    assert!(!cfg!(muse_phase_profile));
    let long = match args[1].as_str() {
        "long" => true,
        "short" => false,
        _ => panic!("unknown projection path"),
    };
    let p: u32 = args[3].parse().unwrap();
    let reps: usize = args[4].parse().unwrap();
    assert!(p < 4 && (1..=16384).contains(&reps));
    let phases = match args[2].as_str() {
        "H" => 3,
        "B" if p >= 2 => 1,
        "A" | "B" => 2,
        _ => panic!("unknown mode"),
    };
    let bfp = long || args[2] != "H";
    let arg = p | phases << 4 | (bfp as u32) << 6;
    let mut d = Device::open()?;
    d.topology()?;
    upload(&mut d, long)?;
    let reference = if long { long_baseline } else { short_baseline };
    let selected = if long { long_selected } else { short_selected };
    reference(&mut d, &[0; 120])?;
    reference(&mut d, &[arg; 120])?;
    let y = read_output(&mut d, p, false)?;
    selected(&mut d, &[0; 120])?;
    selected(&mut d, &[arg; 120])?;
    assert!(read_output(&mut d, p, LOCAL_GLU)? == y);
    let mut cycles = 0u64;
    d.start_update_trace(Duration::from_millis(10), 100_000)?;
    let start = Instant::now();
    for _ in 0..reps {
        selected(&mut d, &[0; 120])?;
        let times = selected(&mut d, &[arg; 120])?;
        cycles += u64::from(times[0][0]);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let trace = d.finish_trace().unwrap();
    assert_eq!(trace.dropped, 0);
    assert!(read_output(&mut d, p, LOCAL_GLU)? == y);
    std::fs::write(path, trace.csv()).unwrap();
    let busy = cycles as f64 / 1.35e9 / elapsed;
    println!(
        "mode={} path={} stage={p} reps={reps} total_s={elapsed} cycles={cycles} nominal_busy={busy:.4} bytes_verified={}",
        args[2],
        args[1],
        y.len()
    );
    Ok(())
}
