//! Projection timing, with the full prefill shape on 120 tiles. Requires
//! exclusive P150a access and overwrites one layer of application GDDR.
//! Optional arguments are repetitions, short|long|both, and case digits.
//! Case 0..3 runs whole products, 4..6 times L1 GEMM at each fidelity,
//! and 7 times local NVFP4 expansion. Repeat counts exclude a warmup.
use tt_muse::schedule::*;
use tt_bare::{Device, Memory};

include!(concat!(env!("OUT_DIR"), "/projection_roof.rs"));

type Run = fn(&mut Device, &[u32; 120]) -> tt_bare::Result<[[u32; 5]; 120]>;

include!("probes/weights.rs");

include!("probes/project_output.rs");

fn sample(
    dev: &mut Device,
    image: Run,
    case: u32,
    bits: u32,
    repeat: usize,
) -> tt_bare::Result<(u32, u32, u32, [u32; 3])> {
    let mut runs = Vec::with_capacity(repeat);
    for i in 0..=repeat {
        image(dev, &[0; 120])?;
        let status = image(dev, &[bits; 120])?;
        if i != 0 {
            runs.push(status);
        }
    }
    // BRISC includes the final all-tile fence. TRISC2 stops at the
    // end of its own work and exposes idle workers and scatter skew.
    runs.sort_by_key(|status| status[0][0]);
    let med = &runs[repeat / 2];
    let mut tiles = med.map(|row| row[4]);
    tiles.sort();
    let l1 = if case >= 4 { 16 } else { 1 };
    Ok((
        med[0][0] / l1,
        runs[0][0][0] / l1,
        runs[repeat - 1][0][0] / l1,
        [tiles[0] / l1, tiles[60] / l1, tiles[119] / l1],
    ))
}

fn main() -> tt_bare::Result<()> {
    assert!(!cfg!(muse_phase_profile), "MUSE_BUILD_PHASES=1 disables the projection timer");
    let args: Vec<String> = std::env::args().collect();
    let repeat = args
        .get(1)
        .map_or(5, |v| v.parse().expect("positive sample count"));
    let mode = args.get(2).map_or("both", String::as_str);
    let stages = args.get(3).map_or("01234567", String::as_str);
    assert!(repeat > 0 && matches!(mode, "short" | "long" | "both"));
    assert!(!stages.is_empty() && stages.bytes().all(|b| (b'0'..=b'7').contains(&b)));
    let mut dev = Device::open()?;
    for (long, base, candidate) in [
        (true, long_baseline as Run, long_selected as Run),
        (false, short_baseline, short_selected),
    ] {
        if mode == "short" && long || mode == "long" && !long {
            continue;
        }
        upload(&mut dev, long)?;
        for case in 0..8 {
            if !stages.contains(&case.to_string()) || case == 7 && long {
                continue;
            }
            let phase = match case {
                0 | 1 => 2,
                4..=6 => case - 3,
                _ => 1,
            };
            let bits = (if case < 4 {
                case
            } else if case == 7 {
                8
            } else {
                4
            }) | phase << 4
                | 64;
            let name = match case {
                0 => "qkv",
                1 => "o",
                2 => "glu",
                3 => "down",
                7 => "l1_expand",
                _ if long => "l1_matrix",
                _ => "l1_expand_matrix",
            };
            let mut reference = Vec::new();
            for (label, image, glu) in [("stock", base, false), ("selected", candidate, LOCAL_GLU)]
            {
                let (median, min, max, tiles) = sample(&mut dev, image, case, bits, repeat)?;
                let out = read_output(&mut dev, case, glu)?;
                if !reference.is_empty() && out != reference {
                    let i = out
                        .iter()
                        .zip(&reference)
                        .position(|(a, b)| a != b)
                        .unwrap();
                    panic!("case {case} long={long} differs at byte {i}");
                }
                println!(
                    "path={label} long={long} stage={name} phases={phase} samples={repeat} cycles={median} min={min} max={max} trisc2_min={} trisc2_med={} trisc2_max={} bytes_checked={}",
                    tiles[0],
                    tiles[1],
                    tiles[2],
                    out.len()
                );
                reference = out;
            }
        }
    }
    Ok(())
}
