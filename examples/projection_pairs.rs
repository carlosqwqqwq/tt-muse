//! Pair stock and selected projections, or compare the 1D and 2D GLU
//! schedules. Each block runs ABBA after an untimed warmup of each image.
//! Requires exclusive device access and overwrites one layer of GDDR.
//! Usage: projection_pairs long|short|torus H|A|B blocks [stage digits]
//! With MUSE_BUILD_ASSIST_RATE=1..5, use assist H 2 123 to compare
//! the original one-in-three schedule against the selected cadence.
use tt_muse::schedule::*;
use tt_bare::{Device, Memory};

include!(concat!(env!("OUT_DIR"), "/projection_roof.rs"));
#[cfg(muse_assist_rate)]
include!(concat!(env!("OUT_DIR"), "/assist_roof.rs"));
include!("probes/weights.rs");
include!("probes/project_output.rs");

#[allow(dead_code)]
mod torus {
    include!(concat!(env!("OUT_DIR"), "/glu_grid.rs"));
}

type Run = fn(&mut Device, &[u32; 120]) -> tt_bare::Result<[[u32; 5]; 120]>;

fn main() -> tt_bare::Result<()> {
    assert!(
        !cfg!(muse_phase_profile),
        "phase tracing replaces the projection timer"
    );
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("expected short, long or torus");
    let mode = args.next().expect("expected H, A or B");
    let blocks = args.next().map_or(5, |v| v.parse::<usize>().unwrap());
    let cases = args
        .next()
        .unwrap_or_else(|| if path == "torus" { "2" } else { "0123" }.to_string());
    assert!(args.next().is_none(), "unexpected trailing argument");
    assert!(matches!(mode.as_str(), "H" | "A" | "B") && blocks > 0);
    assert!(!cases.is_empty() && cases.bytes().all(|c| (b'0'..=b'3').contains(&c)));
    let images: [(&str, Run, bool); 2] = match path.as_str() {
        "long" => [
            ("stock", long_baseline, false),
            ("selected", long_selected, LOCAL_GLU),
        ],
        #[cfg(muse_assist_rate)]
        "assist" => [
            ("third", short_selected, LOCAL_GLU),
            ("rate", assist_selected, LOCAL_GLU),
        ],
        #[cfg(not(muse_assist_rate))]
        "assist" => panic!("build with MUSE_BUILD_ASSIST_RATE=1..5"),
        "short" => [
            ("stock", short_baseline, false),
            ("selected", short_selected, LOCAL_GLU),
        ],
        "torus" => {
            assert_eq!(cases, "2");
            [
                ("1d", long_selected, LOCAL_GLU),
                ("2d", torus::glu_grid, true),
            ]
        }
        _ => panic!("expected short, long or torus"),
    };
    let mut dev = Device::open()?;
    // The folded-row comparison requires a verified multicast mesh.
    let _topology = dev.topology()?;
    let regular = matches!(path.as_str(), "short" | "assist");
    upload(&mut dev, !regular)?;
    // H on layer-major still reads the one-layer BFP8 ring. The
    // regular wide path uses BF16 panels. Gate/Up and Down change
    // from three to two phases starting at zero-based layer 32.
    let bfp = if regular && mode == "H" {
        0
    } else {
        64
    };
    for (index, stage) in ["qkv", "o", "glu", "down", "glu2", "down2"]
        .iter()
        .enumerate()
    {
        if index >= 4 && mode != "H" {
            break;
        }
        let p = if index >= 4 { index - 2 } else { index };
        if !cases.contains(&p.to_string()) {
            continue;
        }
        let phases = match mode.as_str() {
            "H" if index < 4 => 3,
            "B" if p >= 2 => 1,
            _ => 2,
        };
        let arg = p as u32 | (phases << 4) | bfp;
        let mut reference = Vec::new();
        for (block, order) in
            std::iter::once((0, &[0, 1][..])).chain((1..=blocks).map(|b| (b, &[0, 1, 1, 0][..])))
        {
            for (slot, &choice) in order.iter().enumerate() {
                let (name, launch, local) = images[choice];
                launch(&mut dev, &[0; 120])?;
                let clocks = launch(&mut dev, &[arg; 120])?;
                let out = read_output(&mut dev, p as u32, local)?;
                let len = out.len();
                if reference.is_empty() {
                    reference = out;
                } else if out != reference {
                    assert_eq!(out.len(), reference.len());
                    let idx = out
                        .iter()
                        .zip(&reference)
                        .position(|(x, y)| x != y)
                        .unwrap();
                    panic!("{stage} {name} block {block} slot {slot} mismatch at byte {idx}");
                }
                if block == 0 {
                    continue;
                }
                let mut tiles = [0u32; 120];
                for (i, row) in clocks.iter().enumerate() {
                    tiles[i] = row[4];
                }
                let slow = tiles.iter().enumerate().max_by_key(|(_, c)| *c).unwrap().0;
                tiles.sort_unstable();
                println!(
                    "test={path} mode={mode} stage={stage} phase={phases} block={block} slot={slot} path={name} cycles={} t2_min={} t2_med={} t2_max={} t2_slow={slow} bytes={len}",
                    clocks[0][0], tiles[0], tiles[60], tiles[119],
                );
            }
        }
    }
    Ok(())
}
