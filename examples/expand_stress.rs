//! Compare every tile's L1 expansion and three fidelities against the
//! reference implementation. Exclusive device access is required. This
//! overwrites the first NVFP4 weight panel on all eight GDDR banks.
use tt_muse::schedule::{BASE, PANEL8};
use tt_bare::{Device, Memory};
// The shared roof also defines LOCAL_GLU for examples that read back outputs.
#[allow(dead_code)]
mod projection {
    include!(concat!(env!("OUT_DIR"), "/projection_roof.rs"));
}
use projection::{short_baseline, short_selected};

fn panel(bank: u32, seed: u32) -> Vec<u8> {
    let mut bytes = vec![0; 18432];
    let mut rng = seed.wrapping_add(1234 + bank);
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng >> 24) as u8
    };
    let nibble = |x: u8| if x & 7 == 0 { 0 } else { x & 15 };
    for (i, v) in bytes[..16384].iter_mut().enumerate() {
        *v = match bank {
            0 | 1 => 0,
            2 => 0x11,
            3 => 0xff,
            4 => 0x77,
            7 => [0x10, 0x32, 0x54, 0x76, 0x90, 0xba, 0xdc, 0xfe][i % 8],
            _ => nibble(next()) | nibble(next()) << 4,
        };
    }
    for (i, v) in bytes[16384..].iter_mut().enumerate() {
        // NVFP4 loader supplies zero or a positive, normal E4M3 value.
        *v = match bank {
            0 => 0,
            1 | 3 => 126,
            2 => 56,
            4 => 8,
            5 => 8 + next() % 119,
            6 => [0, 8, 126][next() as usize % 3],
            _ => 8 + ((i * 17 + seed as usize) % 119) as u8,
        };
    }
    bytes
}

fn main() -> tt_bare::Result<()> {
    let repeats = std::env::args().nth(1).map_or(1, |n| n.parse().unwrap());
    assert!(repeats > 0);
    let mut dev = Device::open()?;
    for seed in 0..repeats {
        for bank in 0..8 {
            unsafe {
                dev.write_memory(Memory::Gddr(bank), BASE as usize, &panel(bank as u32, seed))?
            };
        }
        for bfp in [false, true] {
            for phases in 0..=3 {
                let arg = if phases == 0 { 8 } else { 4 | phases << 4 } | u32::from(bfp) << 6;
                let (addr, n) = if phases == 0 {
                    (0x40000, if bfp { PANEL8 as usize } else { 65536 })
                } else {
                    (0x50000, 131072)
                };
                short_selected(&mut dev, &[0; 120])?;
                let cycles = short_selected(&mut dev, &[arg; 120])?[0][0] / 16;
                let mut got = vec![0; 120 * n];
                for (t, part) in got.chunks_exact_mut(n).enumerate() {
                    unsafe { dev.read_memory(Memory::L1(t), addr, part)? };
                }
                short_baseline(&mut dev, &[0; 120])?;
                short_baseline(&mut dev, &[arg; 120])?;
                let mut reference = vec![0; n];
                for (t, part) in got.chunks_exact(n).enumerate() {
                    unsafe { dev.read_memory(Memory::L1(t), addr, &mut reference)? };
                    if let Some(offset) = part.iter().zip(&reference).position(|(x, y)| x != y) {
                        panic!(
                            "seed={seed} bfp={bfp} phases={phases} tile={t} byte={offset} result={} reference={}",
                            part[offset], reference[offset]
                        );
                    }
                }
                assert!(got[n * 2..].iter().any(|v| *v != 0));
                println!(
                    "seed={seed} bfp={bfp} phases={phases} cycles={cycles} bytes_checked={}",
                    got.len()
                );
            }
        }
    }
    Ok(())
}
