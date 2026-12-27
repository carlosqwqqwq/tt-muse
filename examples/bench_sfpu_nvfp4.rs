use tt_muse::{
    bfp8_gemv, safetensors,
    sfpu_nvfp4::{self as gpu, tables},
};
use std::time::{Duration, Instant};
use tt_bare::{
    Device, Memory, Tiles,
    dataflow::{Dram, Noc},
    matrix::Tile,
};
fn main() {
    let store = safetensors::Store::open(&safetensors::default_model_dir());
    let smoke = std::env::var_os("SMOKE").is_some();
    let model = store.model();
    let mut d = Device::open().unwrap();
    for (name, range) in [
        ("gate", 7..8),
        ("down", 9..10),
        ("qkvg", 2..6),
        ("o", 6..7),
        ("lm", 1..2),
    ] {
        if std::env::var("CASE").is_ok_and(|n| n != name) {
            continue;
        }
        let ms = &model.m[range];
        let k = if smoke { 512 } else { ms[0].cols };
        let count = k / 512;
        let rows: usize = if smoke {
            64
        } else {
            ms.iter().map(|m| m.rows()).sum()
        };
        assert_eq!(rows % 64, 0);
        assert_eq!(k % 512, 0);
        let row = |mut r: usize| {
            for &m in ms {
                if r < m.rows() {
                    return (m, r);
                }
                r -= m.rows()
            }
            unreachable!()
        };
        let mut seed = 123u32;
        let x: Vec<f32> = (0..k * 64)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            })
            .collect();
        let mut refs = vec![([0f32; 64], 0f32); rows];
        std::thread::scope(|scope| {
            for (id, chunk) in refs.chunks_mut(rows.div_ceil(8)).enumerate() {
                let x = &x;
                scope.spawn(move || {
                    for (i, (y, scale)) in chunk.iter_mut().enumerate() {
                        let (m, r) = row(id * rows.div_ceil(8) + i);
                        *scale = m.global;
                        for (v, col) in m.values(r).zip(x.as_chunks::<64>().0) {
                            for (a, &u) in y.iter_mut().zip(col) {
                                *a += v * u;
                            }
                        }
                    }
                });
            }
        });
        for baseline in [true, false] {
            let bytes = 18432;
            let groups_at = |bank: usize| (rows / 64 + 7 - bank) / 8;
            let mut dma = d.prepare_host_dma(0, 4 << 20).unwrap();
            for bank in 0..8 {
                let groups = groups_at(bank);
                let mut w = vec![0; groups * count * bytes];
                for g in 0..groups {
                    for i in 0..64 {
                        let r = (g * 8 + bank) * 64 + i;
                        if r >= rows {
                            break;
                        }
                        let (m, l) = row(r);
                        for (j, (b, s)) in m.blocks(l).take(k / 16).enumerate() {
                            let p = (g * count + j / 32) * bytes;
                            let off = j % 32 * 64 + i;
                            (if baseline {
                                gpu::pack_block
                            } else {
                                gpu::pack_sfpu
                            })(&mut w[p..p + bytes], off, b, s);
                        }
                    }
                }
                for (i, chunk) in w.chunks(4 << 20).enumerate() {
                    unsafe {
                        dma.upload_from(
                            chunk,
                            Dram::new(
                                bank as u32,
                                0x6000000 + (i << 22) as u32,
                                chunk.len() as u32,
                            )
                            .unwrap(),
                            Noc::One,
                        )
                        .unwrap()
                    }
                }
            }
            drop(dma);
            for path in if baseline {
                &["M1"][..]
            } else {
                &["SFPU", "RVV"][..]
            } {
                for width in [1, 16, 32, 64] {
                    let sf = *path == "SFPU";
                    let mut err = 0f32;
                    let mut dot = 0.;
                    let mut aa = 0.;
                    let mut bb = 0.;
                    let mut sec = 0.;
                    let mut dist = 0.;
                    let mut cycles = [0u64; 5];
                    let cols = if sf { width.min(16) } else { width };
                    for begin in (0..width).step_by(cols) {
                        let mut right = vec![0; count * 34816];
                        if !sf {
                            for i in 0..k {
                                for j in 0..4 {
                                    let idx = i / 512 * 34816;
                                    let h = i % 512 / 16 * 64 + j * 16 + i % 16;
                                    let a = tt_muse::bfp8_nvfp4::encode(
                                        std::array::from_fn(|l| {
                                            if j * 16 + l < width {
                                                x[i * 64 + j * 16 + l]
                                            } else {
                                                0.
                                            }
                                        }),
                                        false,
                                    );
                                    right[idx + h] = a.exponent;
                                    let base = idx + 2048 + h * 16;
                                    right[base..base + 16].copy_from_slice(&a.values);
                                }
                            }
                        } else {
                            right.resize(count * 2048 * cols, 0);
                            for i in 0..k {
                                for j in 0..cols {
                                    let p = ((i / 512 * cols + j) * 512 + i % 512) * 4;
                                    right[p..p + 4].copy_from_slice(
                                        &(x[i * 64 + begin + j] / 16.).to_le_bytes(),
                                    );
                                }
                            }
                        }
                        unsafe {
                            d.write_memory(Memory::Gddr(0), 0x4000000, &tables())
                                .unwrap();
                            for (i, c) in right.chunks_exact(right.len() / count).enumerate() {
                                d.write_memory(Memory::Gddr(i % 8), 0x4010000 + i * c.len(), c)
                                    .unwrap();
                            }
                        }
                        let mut args = gpu::arguments(rows, k, cols, sf);
                        if baseline {
                            for a in &mut args {
                                *a &= !(4 << 16);
                            }
                        }
                        let t = Instant::now();
                        gpu::distribute(&mut d, &args).unwrap();
                        dist += t.elapsed().as_secs_f32() * 1e6;
                        let tiles = if smoke {
                            Tiles::new([0]).unwrap()
                        } else {
                            Tiles::ALL
                        };
                        let image = if baseline {
                            bfp8_gemv::product_image()
                        } else {
                            gpu::product_image()
                        };
                        let mut kernel = unsafe { d.prepare_kernel(tiles, image).unwrap() };
                        let mut runs = std::array::from_fn::<_, 5, _>(|_| {
                            let now = Instant::now();
                            let status = kernel
                                .run_with_timeout(&args, Duration::from_secs(10))
                                .unwrap();
                            (now.elapsed(), status[0])
                        });
                        runs.sort_unstable();
                        let (duration, mut counters) = runs[2];
                        // Standardize to elapsed, expansion, compute, MATRIX, read wait.
                        if baseline {
                            counters[4] = 0;
                        } else {
                            counters.swap(0, 4);
                        }
                        sec += duration.as_secs_f32();
                        for (c, x) in cycles.iter_mut().zip(counters) {
                            *c += x as u64;
                        }
                        for b in 0..8 {
                            let size = if sf {
                                cols * 256
                            } else if width == 1 {
                                256
                            } else {
                                16384
                            };
                            let mut p = vec![0; size * groups_at(b)];
                            if p.is_empty() {
                                continue;
                            }
                            unsafe { d.read_memory(Memory::Gddr(b), 0x20000000, &mut p).unwrap() }
                            for (g, page) in p.as_chunks::<4>().0.chunks_exact(size / 4).enumerate()
                            {
                                for i in 0..64 {
                                    let (y, s) = &refs[(g * 8 + b) * 64 + i];
                                    for (j, &v) in y[begin..begin + cols].iter().enumerate() {
                                        let a = v;
                                        let index = if sf {
                                            j * 64 + i
                                        } else if width == 1 {
                                            i
                                        } else {
                                            Tile::output_index(i as u32, j as u32)
                                        };
                                        let z = f32::from_le_bytes(page[index]) * s;
                                        assert!(z.is_finite());
                                        err = err.max((a - z).abs());
                                        dot += a * z;
                                        aa += a * a;
                                        bb += z * z;
                                    }
                                }
                            }
                        }
                    }
                    let cos = dot / (aa * bb).sqrt();
                    println!(
                        "{name} {width} {path} bytes={} max={err:.7} Xus={dist:.1} ms={:.3} GB/s={:.3} TF={:.4} cos={cos:.7} {:?}",
                        rows * k * 9 / 16,
                        sec * 1e3,
                        (rows * k) as f32 * 0.5625 / sec / 1e9,
                        (2 * width * rows * k) as f32 / sec / 1e12,
                        cycles
                    );
                    assert!(cos >= 0.9999);
                }
            }
        }
        if smoke {
            break;
        }
    }
}
