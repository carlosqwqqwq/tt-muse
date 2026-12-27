use tt_muse::{bfp8_gemv as gpu, bfp8_nvfp4::tables, safetensors};
use std::time::{Duration, Instant};
use tt_bare::{
    Device, Memory, Tiles,
    dataflow::{Dram, Noc},
    matrix::Tile,
};
fn bfp_scale(s: u8) -> (u8, usize) {
    tt_muse::bfp8_nvfp4::scale(s).unwrap()
}
fn narrow(x: u8) -> u8 {
    let m = (((x & 127) + 8) >> 4).min(7);
    if m == 0 { 0 } else { m | (x >> 7) << 3 }
}
fn main() {
    let store = safetensors::Store::open(&safetensors::default_model_dir());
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
        let k = ms[0].cols;
        let count = k / 512;
        let rows: usize = ms.iter().map(|m| m.rows()).sum();
        let groups = rows.div_ceil(512);
        let row = |mut r: usize| {
            for &m in ms {
                if r < m.rows() {
                    return (m, r);
                }
                r -= m.rows()
            }
            unreachable!()
        };
        for mode in [0, 8, 24] {
            if mode == 24 && name != "gate" {
                continue;
            }
            let four = mode == 24;
            let bytes = if mode == 8 { 34816 } else { 18432 };
            let lut = tables();
            let mut dma = d.prepare_host_dma(0, 4 << 20).unwrap();
            for bank in 0..8 {
                let mut w = vec![0; groups * count * bytes];
                for g in 0..groups {
                    for i in 0..64 {
                        let r = (g * 8 + bank) * 64 + i;
                        if r >= rows {
                            break;
                        }
                        let (m, l) = row(r);
                        for (j, (b, s)) in m.blocks(l).enumerate() {
                            let p = (g * count + j / 32) * bytes;
                            let off = j % 32 * 64 + i;
                            assert_ne!(s & 127, 127);
                            if mode != 0 {
                                let (e, mant) = bfp_scale(s);
                                w[p + off] = e;
                                for (z, &v) in b.iter().enumerate() {
                                    let n = (v ^ ((s & 128) | (s & 128) >> 4)) as usize;
                                    let a = mant * 512 + n * 2;
                                    if four {
                                        w[p + 2048 + off * 8 + z] =
                                            narrow(lut[a]) | (narrow(lut[a + 1]) << 4);
                                    } else {
                                        let pos = p + 2048 + off * 16 + z * 2;
                                        w[pos..pos + 2].copy_from_slice(&lut[a..a + 2]);
                                    }
                                }
                                continue;
                            }
                            w[p + off] = s & 127;
                            let dst = p + 2048 + off * 8;
                            w[dst..dst + 8]
                                .copy_from_slice(&b.map(|v| v ^ ((s & 128) | (s & 128) >> 4)));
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
            let mut seed = 123u32;
            let x: Vec<f32> = (0..k * 64)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / 2147483648.
                })
                .collect();
            // Include both narrow K and V projections in the concatenated QKVG.
            let sample = |b: usize| {
                if name == "qkvg" && (3..=4).contains(&b) {
                    8
                } else {
                    b * (groups - 2) / 7
                }
            };
            let mut refs = vec![];
            for b in 0..8 {
                let g = sample(b);
                for i in 0..64 {
                    let (m, r) = row((g * 8 + b) * 64 + i);
                    let mut y = [0f32; 64];
                    for (v, col) in m.values(r).zip(x.as_chunks::<64>().0) {
                        for (a, &u) in y.iter_mut().zip(col) {
                            *a += v * u
                        }
                    }
                    refs.push((y, m.global))
                }
            }
            for width in [1, 16, 32, 64] {
                let mut right = vec![0; count * 34816];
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
                            four,
                        );
                        right[idx + h] = a.exponent;
                        let base = idx + 2048 + h * 16;
                        if four {
                            for z in 0..8 {
                                right[idx + 2048 + h * 8 + z] =
                                    a.values[2 * z] | (a.values[2 * z + 1] << 4)
                            }
                        } else {
                            right[base..base + 16].copy_from_slice(&a.values);
                        }
                    }
                }
                unsafe {
                    d.write_memory(Memory::Gddr(0), 0x4000000, &tables())
                        .unwrap();
                    d.write_memory(Memory::Gddr(0), 0x4010000, &right).unwrap();
                }
                let t = Instant::now();
                gpu::distribute(&mut d, &[count as u32; 120]).unwrap();
                let dist = t.elapsed().as_secs_f32() * 1e6;
                for flags in [2, 4, 0, 1, 65, 129] {
                    if flags >= 64 && (name != "qkvg" || width != 1 || mode != 0) {
                        continue;
                    }
                    let parts = 1 << (flags / 64);
                    if (four && flags != 0) || (mode != 0 && flags > 1) {
                        continue;
                    }
                    if flags > 1 && flags < 64 && (width != 1 || name != "gate") {
                        continue;
                    }
                    let flags = flags + mode;
                    let arg =
                        (groups * 64 + count + flags * 65536 + usize::from(width == 1) * (1 << 21))
                            as u32;
                    let mut kernel =
                        unsafe { d.prepare_kernel(Tiles::ALL, gpu::product_image()).unwrap() };
                    let mut runs = std::array::from_fn::<_, 5, _>(|_| {
                        let now = Instant::now();
                        let status = kernel
                            .run_with_timeout(&[arg; 120], Duration::from_secs(10))
                            .unwrap();
                        (now.elapsed(), status[0])
                    });
                    runs.sort_unstable();
                    let (duration, cycles) = runs[2];
                    let sec = duration.as_secs_f32();
                    let mut dot = 0.;
                    let mut aa = 0.;
                    let mut bb = 0.;
                    for b in 0..8 {
                        let g = sample(b);
                        let size = if width == 1 { 256 } else { 16384 };
                        let mut p = vec![0; size * parts];
                        unsafe {
                            d.read_memory(Memory::Gddr(b), 0x20000000 + g * size * parts, &mut p)
                                .unwrap()
                        }
                        for i in 0..64 {
                            let (y, s) = refs[b * 64 + i];
                            for (j, &v) in y[..width].iter().enumerate() {
                                let a = v;
                                let z = p
                                    .chunks_exact(size)
                                    .map(|p| {
                                        f32::from_le_bytes(
                                            p.as_chunks::<4>().0[if width == 1 {
                                                i
                                            } else {
                                                Tile::output_index(i as u32, j as u32)
                                            }],
                                        )
                                    })
                                    .sum::<f32>()
                                    * s;
                                dot += a * z;
                                aa += a * a;
                                bb += z * z;
                            }
                        }
                    }
                    let cos = dot / (aa * bb).sqrt();
                    println!(
                        "{name} {width} {flags} Xus={dist:.1} ms={:.3} GB/s={:.3} TF={:.4} cos={cos:.7} {:?}",
                        sec * 1e3,
                        (rows * k) as f32 * 0.5625 / sec / 1e9,
                        (2 * width * rows * k) as f32 / sec / 1e12,
                        cycles
                    );
                    assert!(
                        cos >= if four {
                            0.97
                        } else if flags & 1 != 0 {
                            0.9999
                        } else {
                            0.999
                        }
                    );
                }
            }
        }
    }
}
