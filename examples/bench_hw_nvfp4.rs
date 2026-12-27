use tt_muse::{bfp8_nvfp4::encode, hw_nvfp4::*, nvfp4::*};
use tt_bare::{Device, Memory, Tiles};
fn main() {
    let mut d = Device::open().unwrap();
    let mut input = vec![128; 2048 + PANEL];
    let data: Vec<u8> = (0..16384)
        .map(|i| {
            let a = (i * 2 + i / 8 + i / 512) % 16;
            (a | (((a + 1) % 16) << 4)) as u8
        })
        .collect();
    let raw: Vec<u8> = (0..2048)
        .map(|i| (i % 127) as u8 | ((((i / 127) % 2) as u8) << 7))
        .collect();
    pack_hw_nvfp4(
        Matrix {
            data: &data,
            scales: &raw,
            cols: 512,
            global: 1.,
        },
        0,
        0,
        &mut input[2048..],
    );
    let mut scales = vec![0; 32768];
    for i in 0..2048 {
        let s = input[18432 + i];
        for j in 0..8 {
            let a = (i / 8 * 4 + i % 4) * 32 + j * 4 + i % 8 / 4 * 2;
            scales[a..a + 2].copy_from_slice(&((fp8(s).to_bits() >> 16) as u16).to_le_bytes())
        }
    }
    unsafe {
        d.write_memory(Memory::L1(0), 0x10000, &input).unwrap();
        d.write_memory(Memory::L1(0), 0x20000, &scales).unwrap()
    }
    let mut x = vec![0; 65536];
    for k in 0..64 {
        let a = (k / 16 * 1024 + k / 16 * 256 + k % 16 * 16 + k % 16) * 2;
        x[a..a + 2].copy_from_slice(&[128, 63])
    }
    unsafe {
        d.write_memory(Memory::L1(0), 0x1b000, &[0; 1152]).unwrap();
        d.write_memory(Memory::L1(0), 0x50000, &x).unwrap()
    }
    for mode in 0..5 {
        let status = unsafe {
            d.prepare_kernel(Tiles::new([0]).unwrap(), product_image())
                .unwrap()
        }
        .run_with_timeout(&[mode; 120], std::time::Duration::from_secs(3))
        .unwrap();
        if mode >= 3 {
            let mut y = vec![0; 16384];
            unsafe { d.read_memory(Memory::L1(0), 0x60000, &mut y).unwrap() }
            let mut bytes = vec![0; 34816];
            unsafe { d.read_memory(Memory::L1(0), 0x40000, &mut bytes).unwrap() }
            let mut max = 0f32;
            for r in 0..64 {
                for c in 0..64 {
                    let i = 4 * tt_bare::matrix::Tile::output_index(r, c);
                    let h = (c / 16 * 64 + r) as usize;
                    let v = bytes[2048 + h * 16 + c as usize % 16];
                    let w = (v & 127) as f32
                        * 2f32.powi(bytes[h] as i32 - 133)
                        * if v >= 128 { -1. } else { 1. };
                    let z = f32::from_le_bytes(y[i..i + 4].try_into().unwrap());
                    assert!(z.is_finite());
                    max = max.max((w - z).abs());
                }
            }
            assert_eq!(max, 0.);
            println!("identity {mode} {:?} max={max}", status[0]);
            continue;
        }
        let mut out = vec![0; 65536];
        unsafe { d.read_memory(Memory::L1(0), 0x40000, &mut out).unwrap() }
        let mut exp = vec![0; 65536];
        for i in 0..2048 {
            let x = std::array::from_fn(|j| {
                let n = (input[2048 + i * 8 + j / 2] >> (4 * (j % 2))) & 15;
                if mode == 0 {
                    fp4(n)
                } else {
                    fp4(n) * fp8(input[18432 + i])
                }
            });
            if mode == 2 {
                let mut b = encode(x, false);
                for (m, v) in b.values.iter_mut().zip(x) {
                    if b.exponent != 0 {
                        *m = (*m & 128)
                            | ((v.abs() * 2f32.powi(133 - b.exponent as i32)).round() as u8)
                                .min(127)
                    }
                }
                let p = i / 256 * 256;
                exp[p + i % 256] = b.exponent;
                let a = 2048 + i * 16;
                exp[a..a + 16].copy_from_slice(&b.values)
            } else {
                for (j, v) in x.into_iter().enumerate() {
                    let a = i * 32 + j * 2;
                    exp[a..a + 2].copy_from_slice(
                        &((if v == 0. { 0 } else { v.to_bits() >> 16 }) as u16).to_le_bytes(),
                    )
                }
            }
        }
        let diff: Vec<_> = (0..out.len())
            .filter(|&i| (mode != 2 || i < 34816) && out[i] != exp[i])
            .collect();
        println!("probe {mode} {:?} errors {}", status[0], diff.len());
        if let Some(&a) = diff.first() {
            println!(
                "{a} {:02x?} vs {:02x?}",
                &out[a..(a + 16).min(out.len())],
                &exp[a..(a + 16).min(exp.len())]
            );
            panic!("mismatch")
        }
    }
    sweep(&mut d)
}
use std::time::{Duration, Instant};
use tt_bare::{
    dataflow::{Dram, Noc},
    matrix::Tile,
};
fn sweep(d: &mut Device) {
    let smoke = std::env::var_os("SMOKE").is_some();
    let store = tt_muse::safetensors::Store::open(&tt_muse::safetensors::default_model_dir());
    let model = store.model();
    model.audit();
    println!("417 matrices {} bytes", tt_muse::fast_loader::BYTES);
    for t in 0..if smoke { 1 } else { 120 } {
        unsafe {
            d.write_memory(Memory::L1(t), 0x1b000, &[0; 1152]).unwrap();
            d.write_memory(Memory::L1(t), 0x1ea00, &scale_table())
                .unwrap();
        }
    }
    println!("shape B fidelity split ms GB/s TF/s cosine maxerr read deq math merge stage");
    for (name, range) in [
        ("qkvg", 2..6),
        ("o_proj", 6..7),
        ("gate_proj", 7..8),
        ("down_proj", 9..10),
        ("lm_head", 1..2),
    ] {
        if std::env::var("CASE").is_ok_and(|n| n != name) {
            continue;
        }
        let ms = &model.m[range];
        let rows = if smoke {
            64
        } else {
            ms.iter().map(|m| m.rows()).sum()
        };
        let k = if smoke { 512 } else { ms[0].cols };
        let count = k / 512;
        let row = |mut r: usize| {
            for &m in ms {
                if r < m.rows() {
                    return (m, r);
                }
                r -= m.rows()
            }
            unreachable!()
        };
        let groups = |bank: usize| (rows / 64 + 7 - bank) / 8;
        let mut seed = 123u32;
        let x: Vec<f32> = (0..k * 512)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            })
            .collect();
        let mut refs = vec![([0f32; 512], 0f32); rows];
        std::thread::scope(|scope| {
            let n = rows.div_ceil(16);
            for (id, chunk) in refs.chunks_mut(n).enumerate() {
                let x = &x;
                scope.spawn(move || {
                    for (i, (y, s)) in chunk.iter_mut().enumerate() {
                        let (m, r) = row(id * n + i);
                        *s = m.global;
                        for (v, col) in m.values(r).zip(x.as_chunks::<512>().0) {
                            for (a, &u) in y.iter_mut().zip(col) {
                                *a += v * u
                            }
                        }
                    }
                });
            }
        });
        let upload = |d: &mut Device, bank: usize, base: u32, w: &[u8]| {
            let mut dma = d.prepare_host_dma(0, 4 << 20).unwrap();
            for (i, chunk) in w.chunks(4 << 20).enumerate() {
                unsafe {
                    dma.upload_from(
                        chunk,
                        Dram::new(bank as u32, base + (i << 22) as u32, chunk.len() as u32)
                            .unwrap(),
                        Noc::One,
                    )
                    .unwrap()
                }
            }
        };
        let sub = ms
            .iter()
            .flat_map(|m| m.scales)
            .filter(|s| matches!(**s & 127, 1..=7))
            .count();
        eprintln!("{name} subnormal scales {sub}");
        let mut layout = None;
        let shared = std::env::var_os("K_MAJOR").is_none();
        for b in [1usize, 4, 8, 16, 32, 64, 128, 256, 512] {
            if std::env::var("B").is_ok_and(|n| n != b.to_string()) {
                continue;
            }
            let slices = b.div_ceil(64);
            let mut right = vec![0; k * slices * 128];
            for i in 0..k {
                for j in 0..b {
                    let p = if shared {
                        ((i / 512 * slices + j / 64) * 32768
                            + i % 512 / 16 * 1024
                            + j % 64 * 16
                            + i % 16)
                            * 2
                    } else {
                        ((i / 512 * slices + j / 64) * 32768
                            + i % 512 / 16 * 1024
                            + j % 64 / 16 * 256
                            + i % 16 * 16
                            + j % 16)
                            * 2
                    };
                    let v = x[i * 512 + j].to_bits();
                    right[p..p + 2].copy_from_slice(
                        &(((v + 32767 + ((v >> 16) & 1)) >> 16) as u16).to_le_bytes(),
                    )
                }
            }
            for direct in [false, true] {
                if direct && (!shared || b != 1) || !direct && std::env::var_os("DIRECT").is_some()
                {
                    continue;
                }
                if layout != Some(direct || shared) {
                    for bank in 0..8 {
                        let mut w = vec![0; groups(bank) * count * PANEL];
                        for (i, page) in w.as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
                            let (m, r) = row((i / count * 8 + bank) * 64);
                            pack_hw_nvfp4(m, r, i % count * 512, page);
                            if direct || shared {
                                transpose_decode(page)
                            }
                        }
                        if !w.is_empty() {
                            upload(d, bank, 0x6000000, &w)
                        }
                    }
                    layout = Some(direct || shared);
                }
                if direct {
                    right.clear();
                    for i in 0..k {
                        let v = x[i * 512].to_bits();
                        right.extend_from_slice(
                            &(0x71400000 | ((v + 32767 + ((v >> 16) & 1)) >> 16)).to_le_bytes(),
                        )
                    }
                }
                for bank in 0..8 {
                    if groups(bank) > 0 {
                        upload(d, bank, 0x4000000, &right)
                    }
                }
                for hi in [true, false] {
                    if direct && !hi {
                        continue;
                    }
                    for split in [1, 2, 4] {
                        if split > 1
                            && (smoke || b >= 64 || matches!(name, "gate_proj" | "lm_head"))
                        {
                            continue;
                        }
                        let mut args = arguments(rows, k, b, hi, split);

                        if shared && !direct {
                            for a in &mut args {
                                *a |= ROWS
                            }
                        }
                        if sub != 0 {
                            assert!(!direct && !shared);
                            for a in &mut args {
                                *a &= !(1 << 24)
                            }
                        }
                        if direct {
                            for a in &mut args {
                                *a |= DIRECT
                            }
                        }
                        let words = if direct { 64 } else { slices * 4096 };
                        let tiles = if smoke {
                            Tiles::new([0]).unwrap()
                        } else {
                            Tiles::ALL
                        };
                        let (sec, status, merge) = {
                            let mut kernel =
                                unsafe { d.prepare_kernel(tiles, product_image()).unwrap() };
                            let mut times = std::array::from_fn::<_, 3, _>(|_| {
                                let now = Instant::now();
                                let window = !direct && count * slices > 15 && split == 1;
                                let mut status = [0u32; 5];
                                let mut stage_cycles = 0;
                                for k in 0..if window { count } else { 1 } {
                                    let a = args
                                        .map(|v| if smoke { v } else { v | ((k as u32) << 25) });
                                    let stage =
                                        !smoke && (direct || window || count * slices <= 15);
                                    let a = if stage { a.map(|v| v | STAGE) } else { a };
                                    let counters = kernel
                                        .run_with_timeout(&a, Duration::from_secs(30))
                                        .unwrap();

                                    if stage {
                                        stage_cycles += counters[119][0]
                                    }
                                    for (v, c) in status.iter_mut().zip(counters[0]) {
                                        *v += c
                                    }
                                }
                                status[1] = stage_cycles;
                                let mut merge = 0;
                                if split > 1 {
                                    let cycles = kernel
                                        .run_with_timeout(
                                            &args.map(|a| a | MERGE),
                                            Duration::from_secs(30),
                                        )
                                        .unwrap();
                                    merge = cycles[0][0]
                                }
                                (now.elapsed().as_secs_f32(), status, merge)
                            });
                            times.sort_by(|a, b| a.0.total_cmp(&b.0));
                            times[1]
                        };
                        let mut sums = [0f32; 3];
                        let mut err = 0f32;
                        for bank in 0..8 {
                            let mut data = vec![0; groups(bank) * words * 4];
                            if data.is_empty() {
                                continue;
                            }
                            unsafe {
                                d.read_memory(
                                    Memory::Gddr(bank),
                                    if split > 1 { 0x30000000 } else { 0x20000000 },
                                    &mut data,
                                )
                                .unwrap()
                            }
                            for (g, page) in data.as_chunks::<4>().0.chunks_exact(words).enumerate()
                            {
                                let mut local = [0f32; 3];
                                for r in 0..64 {
                                    let (y, s) = &refs[(g * 8 + bank) * 64 + r];
                                    for (j, &a) in y[..b].iter().enumerate() {
                                        let index = if direct {
                                            r
                                        } else {
                                            j / 64 * 4096
                                                + if shared {
                                                    Tile::output_index((j % 64) as u32, r as u32)
                                                } else {
                                                    Tile::output_index(r as u32, (j % 64) as u32)
                                                }
                                        };
                                        let z = f32::from_le_bytes(page[index]) * s;
                                        assert!(z.is_finite());
                                        err = err.max((a - z).abs());
                                        for (l, v) in local.iter_mut().zip([a * z, a * a, z * z]) {
                                            *l += v
                                        }
                                    }
                                }
                                for (l, v) in sums.iter_mut().zip(local) {
                                    *l += v
                                }
                            }
                        }
                        let [ab, aa, bb] = sums;
                        let rate = (rows * k) as f32 / sec;
                        println!(
                            "{name} {b} {} {split} {:.4} {:.3} {:.3} {:.7} {:.6} {} {} {} {} {}",
                            if direct {
                                "MAD"
                            } else if hi {
                                if shared { "HiFi3" } else { "HiFi2" }
                            } else {
                                "LoFi"
                            },
                            sec * 1e3,
                            rate * 0.5625e-9,
                            rate * b as f32 * 2e-12,
                            ab / (aa * bb).sqrt(),
                            err,
                            status[0],
                            status[3],
                            status[2],
                            merge,
                            status[1]
                        );
                    }
                }
            }
        }
    }
}
