//! Standalone Blackhole Dst probe. Exercise the unmasked softmax numerator,
//! row statistics, beta rescaling and round-to-even BF16 face layout.
use tt_bare::{Device, Memory, Tiles};

#[tt_bare::tile(module = "src/hw_nvfp4.rs")]
mod probe {
    #[trisc1]
    fn run(_: u32, rows: u32) -> u32 {
        let mut dst = unsafe { tt::Dst::acquire() };
        // A group contains four rows and eight vectors, in matrix result
        // order. Each vector selects one column parity from one face.
        let offset = |r: u32, j: u32| r / 8 * 32 + r % 8 + j / 2 * 8 + j % 2 * 2;
        for r in (0..rows).step_by(4) {
            for j in 0..8 {
                for l in 0..32 {
                    let i = (r + l / 8) * 64 + j / 2 * 16 + l % 8 * 2 + j % 2;
                    let x = unsafe { ((0x10000 + i * 4) as *const u32).read_volatile() };
                    dst.write(offset(r, j), l, x);
                }
            }
        }
        dst.publish();
        let clock = || {
            let n;
            unsafe { core::arch::asm!("rdcycle {}",out(reg)n) };
            n
        };
        let start: u32 = clock();
        hw_nvfp4::block_exp(rows);

        let end: u32 = clock();
        for r in (0..rows).step_by(4) {
            for l in 0..32 {
                for j in 0..10 {
                    let a = if j == 8 {
                        256 + r
                    } else if j == 9 {
                        320 + r
                    } else {
                        offset(r, j)
                    };
                    let i = (r + l / 8) * 80 + j / 2 * 16 + l % 8 * 2 + j % 2;
                    unsafe { ((0x20000 + i * 4) as *mut u32).write_volatile(dst.read(a, l)) };
                }
            }
        }
        // The raw results are saved. Inject exact halfway values with
        // opposite retained LSBs into row zero before rescaling by 1/2.
        dst.write(0, 0, 0x3f008000);
        dst.write(2, 0, 0x3f018000);
        for r in 0..rows {
            for k in 0..8 {
                dst.write(256 + r / 4 * 4, r % 4 * 8 + k, 0x3f000000 - ((r % 4) << 23));
            }
        }
        dst.publish();
        for (i, v) in [
            (12u32, 64u32 << 16),
            (18, 1),
            (68, 0),
            (40, 0),
            (71, 0),
            (13, 16384),
        ] {
            unsafe { ((0xffef0000 + 4 * i) as *mut u32).write_volatile(v) }
        }
        hw_nvfp4::pack_p(rows);
        end.wrapping_sub(start)
    }
}
fn main() -> tt_bare::Result<()> {
    let mut dev = Device::open()?;
    let mut seed = 35u32;
    for rows in [16usize, 64] {
        let x: Vec<f32> = (0..rows * 64)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 >> 16) as f32 / 1024.
            })
            .collect();
        let bytes: Vec<_> = x.iter().copied().flat_map(f32::to_le_bytes).collect();
        unsafe { dev.write_memory(Memory::L1(0), 0x10000, &bytes)? };
        let times = probe_on(&mut dev, Tiles::new(0..1)?, &[rows as u32; 120])?;
        let mut b = vec![0; rows * 80 * 4];
        unsafe { dev.read_memory(Memory::L1(0), 0x20000, &mut b)? };
        let mut packed = vec![0; 8192];
        unsafe { dev.read_memory(Memory::L1(0), 0x3d000, &mut packed)? };
        let mut bad = [0; 2];
        let mut err = 0f32;
        for (r, (row, data)) in x
            .as_chunks::<64>()
            .0
            .iter()
            .zip(b.as_chunks::<320>().0)
            .enumerate()
        {
            let y: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            for (c, x) in y[..64].iter().enumerate() {
                let i = (c / 16 * 1024 + r * 16 + c % 16) * 2;
                let got = u16::from_le_bytes([packed[i], packed[i + 1]]);
                let bits = match (r, c) {
                    (0, 0) => 0x3e808000,
                    (0, 1) => 0x3e818000,
                    _ => x.to_bits() - ((1 + r as u32 % 4) << 23),
                };
                let want = ((bits + 32767 + ((bits >> 16) & 1)) >> 16) as u16;
                if got != want {
                    if bad[0] < 4 {
                        println!("{r} {c} {got:x} {want:x} {bits:x}");
                    }
                    bad[0] += 1;
                }
                if got != (bits >> 16) as u16 {
                    bad[1] += 1;
                }
            }
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for (&v, &got) in row.iter().zip(&y) {
                let e = ((v - m) * 0.088388346).max(-80.).exp();
                assert!(got.is_finite());
                err = err.max((got / e - 1.).abs());
                sum += e;
            }
            for pair in y[64..].as_chunks::<2>().0 {
                assert_eq!(pair[0], m);
                assert!(
                    (pair[1] / sum - 1.).abs() < 0.00015,
                    "sum {} expected {sum}",
                    pair[1]
                );
            }
        }
        println!(
            "rows={rows} exp_cycles={} max_relative_error={err} rne_mismatches={} trunc_mismatches={}",
            times[0][3], bad[0], bad[1]
        );
        assert_eq!(bad[0], 0);
        assert!(err < 0.000001);
    }
    Ok(())
}
