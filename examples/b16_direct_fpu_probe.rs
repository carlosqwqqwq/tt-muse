//! Run one tile first. ALL=1 streams 13 panels on each of 120 tiles.
//! FOUR=1 tests the face-major UNPACR broadcast. Default X is dense. SHIFT selects consecutive K coordinates. ROWS=32 probes the wider tree product.
use tt_bare::{Device, Memory, Tiles};
#[tt_bare::tile(module = "src/hw_nvfp4.rs")]
mod direct {
    #[trisc0]
    fn load(_: u32, _: u32) -> u32 {
        unsafe {
            hw_nvfp4::load_pair(0x10000, 0x14000);
            for (i, v) in [
                (1, (1 << 29) | (5 << 17) | (5 << 21)),
                (71, 0),
                (119, 0),
                (24, 65535),
                (28, 256),
                (50, 256),
                (57, 0),
                (56, 1 << 20),
                (59, 256),
                (84, 0x400040),
                (64, 0x100015),
                (65, 0x10040),
                (66, 0),
                (72, 5),
                (73, 3),
                (86, 0x100010),
                (112, 0x100015),
                (113, 0x10040),
                (120, 5),
                (121, 3),
                (76, 0x1fff),
                (124, 0x1fff),
            ] {
                crate::tt_bare::tensix::cfg(i, v)
            }
            crate::tt_bare::fence();
            for w in [
                0xb2010000, 0xb2050004, 0xb20c0000, 0xb21c0000, 0x5e2ffc00, 0x5e4ffc00, 0x5160000b,
                0x5460000f, 0x420080c1, 0x428080c1, 0xa2400006,
            ] {
                crate::tt_bare::tensix::op(w)
            }
            crate::tt_bare::tensix::drain();
            tt::Semaphore::new(tt::Local::new(0x21000, 64).unwrap())
                .unwrap()
                .swap(1);
        }
        0
    }
    #[trisc1]
    fn math(_: u32, hi: u32) -> u32 {
        unsafe {
            let sem = tt::Semaphore::new(tt::Local::new(0x21000, 64).unwrap()).unwrap();
            sem.wait(1);
            let op = |w| crate::tt_bare::tensix::op(w);
            for w in [
                0xb2010000, 0xb20b0000, 0xb21d0000, 0xb21e0000, 0xb20c8080, 0xb21c8000, 0xb21f2000,
                0xb20d0800, 0xb20e8010, 0xb20f8080, 0x10140000,
            ] {
                op(w)
            }
            crate::tt_bare::tensix::drain();
            let start = crate::tt_bare::rdcycle();
            for (code, base) in [(0x08002000, 256), (0x0a002000, 272)] {
                for i in 0..4 {
                    op(code + (i << 19) + base + i * 4)
                }
            }
            for p in 0..=hi {
                op(0x26004000);
                op(if p == hi { 0x26c00020 } else { 0x2600c020 });
            }
            op(0xa2010010);
            crate::tt_bare::tensix::drain();
            let cycles = crate::tt_bare::rdcycle() - start;
            sem.swap(2);
            cycles
        }
    }
    #[trisc2]
    fn pack(_: u32, _: u32) -> u32 {
        unsafe {
            tt::Semaphore::new(tt::Local::new(0x21000, 64).unwrap())
                .unwrap()
                .wait(2);
            for (i, v) in [
                (12, 64 << 16),
                (18, 1),
                (68, 0),
                (70, 1),
                (40, 0),
                (13, 16384),
                (69, 0x2fff),
            ] {
                crate::tt_bare::tensix::cfg(i, v)
            }
            crate::tt_bare::fence();
            for w in [0x5e803c00, 0x5480000f] {
                crate::tt_bare::tensix::op(w)
            }
            for i in 0..16 {
                crate::tt_bare::tensix::op(0x50840000 + i * 4);
                crate::tt_bare::tensix::op(0x41000000 + u32::from(i == 15))
            }
            crate::tt_bare::tensix::drain();
        }
        0
    }
}
fn main() -> tt_bare::Result<()> {
    let mut d = Device::open()?;
    let a = |k: usize, j: usize| ((k * 3 + j * 7) % 13) as f32 - 6.;
    let b = |i: usize, k: usize| ((i * 5 + k * 2) % 11) as f32 - 5.;
    let input: Vec<_> = (0..4096)
        .flat_map(|n| {
            if n < 256 {
                a(n / 16, n % 16)
            } else {
                b(n / 16 - 16, n % 16)
            }
            .to_le_bytes()
        })
        .collect();
    for hi in 0..=1 {
        unsafe {
            d.write_memory(Memory::L1(0), 0x10000, &[0; 16384])?;
            d.write_memory(Memory::L1(0), 0x14000, &input)?;
            d.write_memory(Memory::L1(0), 0x20000, &[0; 8192])?;
        }
        let result = unsafe { d.prepare_kernel(Tiles::new([0])?, direct_image())? }
            .run_with_timeout(&[hi; 120], std::time::Duration::from_secs(2))?;
        let mut bytes = [0; 4096];
        unsafe { d.read_memory(Memory::L1(0), 0x30000, &mut bytes)? }
        let mut bad = 0;
        for i in 0..16 {
            for j in 0..16 {
                let off = 4 * tt_bare::matrix::Tile::output_index(i, j);
                let got = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                let want: f32 = (0..16).map(|k| b(i as usize, k) * a(k, j as usize)).sum();
                if got != want {
                    if bad < 5 {
                        println!("{i},{j} {got} expected {want}")
                    }
                    bad += 1
                }
            }
        }
        assert_eq!(bad, 0);
        println!("phases={} {:?} bad={bad}", hi + 1, result[0]);
    }
    panel(&mut d)
}
#[tt_bare::tile(module = "src/direct_panel.rs", module = "examples/probes/feed.rs")]
mod compressed {
    #[brisc]
    fn read(t: u32, a: u32) -> u32 {
        feed::run::<0>(t, a)
    }
    #[trisc0]
    fn run(t: u32, hi: u32) -> u32 {
        feed::run::<2>(t, hi)
    }
    #[trisc1]
    fn sf(t: u32, hi: u32) -> u32 {
        feed::run::<3>(t, hi)
    }
    #[trisc2]
    fn fpu(t: u32, hi: u32) -> u32 {
        feed::run::<4>(t, hi)
    }
}
fn panel(d: &mut Device) -> tt_bare::Result<()> {
    use tt_muse::{hw_nvfp4::*, nvfp4::*};
    let data: Vec<_> = (0..16384u32)
        .map(|n| (n.wrapping_mul(2654435761) >> 24) as u8)
        .collect();
    let scales: Vec<_> = (0..2048)
        .map(|n| 48 + ((n + n / 32 + n / 512) % 16) as u8)
        .collect();
    let mut input = vec![128; 2048 + PANEL];
    pack_hw_nvfp4(
        Matrix {
            data: &data,
            scales: &scales,
            cols: 512,
            global: 1.,
        },
        0,
        0,
        &mut input[2048..],
    );
    transpose_decode(&mut input[2048..]);
    let four = std::env::var_os("FOUR").is_some();
    if four {
        for block in input[2048..2048 + 16384].as_chunks_mut::<512>().0 {
            let original = *block;
            for face in 0..4 {
                for k in 0..16 {
                    let src = k * 32 + face * 8;
                    let dst = face * 128 + k * 8;
                    block[dst..dst + 8].copy_from_slice(&original[src..src + 8]);
                }
            }
        }
    }
    let rows = if std::env::var("ROWS").as_deref() == Ok("32") {
        32usize
    } else {
        16
    };
    let shift: usize = std::env::var("SHIFT")
        .unwrap_or_default()
        .parse()
        .unwrap_or(0);
    assert!(shift <= 512 - rows);
    let dense = std::env::var_os("SHIFT").is_none();
    let val = |i: usize, k: usize| {
        if dense {
            ((k * 7 + i * 13 + k / 16) % 11) as f32 - 5.
        } else {
            (k == i + shift) as u32 as f32
        }
    };
    let mut x = vec![0; rows * 1024];
    for i in 0..rows {
        for k in 0..512 {
            let off = 2 * (k / 16 * rows * 16 + i * 16 + k % 16);
            x[off..off + 2].copy_from_slice(&((val(i, k).to_bits() >> 16) as u16).to_le_bytes());
        }
    }

    let tiles = if std::env::var_os("ALL").is_some() {
        120
    } else {
        1
    };
    let panels = if tiles == 1 { 1 } else { 13 };
    // Flip the sign on selected panels to expose stale ping-pong slots.
    let mut bank = input[2048..].repeat(panels * 15);
    for (i, panel) in bank.as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
        if i % panels % 3 == 1 {
            for byte in &mut panel[..16384] {
                // Preserve canonical zero in both nibbles, as pack_hw_nvfp4 does.
                let magnitude = *byte & 0x77;
                *byte ^= (magnitude + 0x77) & 0x88;
            }
        }
    }
    let signed_panels = (0..panels)
        .map(|i| if i % 3 == 1 { -1.0 } else { 1.0 })
        .sum::<f32>();
    for b in 0..if tiles == 1 { 1 } else { 8 } {
        unsafe {
            d.write_memory(Memory::Gddr(b), 0x6000000, &bank)?;
        }
    }
    for t in 0..tiles {
        unsafe {
            for a in [0x10000, 0x15000] {
                d.write_memory(Memory::L1(t), a, &input[..2048])?;
            }
            d.write_memory(Memory::L1(t), 0x60000, &x.repeat(panels))?;
            d.write_memory(Memory::L1(t), 0x20000, &[0; 2048])?;
        }
    }
    let expected: Vec<f32> = (0..rows * 64)
        .map(|m| {
            let i = m / 64;
            let j = m % 64;
            (0..512)
                .map(|k| {
                    let n = j * 512 + k;
                    val(i, k) * fp4(data[n / 2] >> (4 * (n % 2)) & 15) * fp8(scales[n / 16])
                })
                .sum::<f32>()
                * signed_panels
        })
        .collect();
    let sweep = std::env::var_os("SWEEP").is_some();
    // PIPE compares serialized, alternating-half and high-only weights.
    let pipe = std::env::var_os("PIPE").is_some();
    for &mode in if pipe {
        assert!(sweep && rows == 16 && !four);
        &[80, 592, 1616, 2640, 16, 528, 1552, 2576][..]
    } else if sweep {
        assert!(rows == 16 && !four);
        &[80, 8, 40, 12, 44, 16, 48][..]
    } else {
        &[0][..]
    } {
        if sweep {
            for t in 0..tiles {
                unsafe {
                    for i in 0..panels {
                        let a = 0xb0000 + i * 20480;
                        d.write_memory(Memory::L1(t), a, &input[..2048])?;
                        d.write_memory(Memory::L1(t), a + 2048, &bank[i * PANEL..(i + 1) * PANEL])?;
                    }
                }
            }
        }
        for hi in (sweep as u32)..3 {
            println!("mode={mode}");
            for t in 0..tiles {
                unsafe {
                    d.write_memory(Memory::L1(t), 0x21000, &[0; 384])?;
                }
            }
            let mut kernel =
                unsafe { d.prepare_kernel(Tiles::new(0..tiles)?, compressed_image())? };
            let start = std::time::Instant::now();
            let result = kernel.run_with_timeout(
                &[hi + 1
                    + 4 * panels as u32
                    + 1024 * rows as u32
                    + ((four as u32) << 16)
                    + (mode << 17); 120],
                std::time::Duration::from_secs(2),
            )?;
            let wall = start.elapsed().as_secs_f64();
            let mut bad = 0;
            let mut max = 0f32;
            let mut cycles = Vec::new();
            for (t, status) in result.iter().enumerate().take(tiles) {
                cycles.push(*status.iter().max().unwrap());
                let mut bytes = vec![0; rows * 256];
                unsafe { d.read_memory(Memory::L1(t), 0x30000, &mut bytes)? }
                for i in 0..rows as u32 {
                    for j in 0..64 {
                        let off = 4 * tt_bare::matrix::Tile::output_index(i, j);
                        let got = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                        let want = expected[(i * 64 + j) as usize];
                        if got != want {
                            if bad < 3 {
                                println!("{t} {i},{j} {got} expected {want}")
                            }
                            bad += 1;
                            max = max.max((got - want).abs());
                        }
                    }
                }
            }
            cycles.sort_unstable();
            let cpp = *cycles.last().unwrap() as f64 / panels as f64;
            let bytes = tiles as f64 * 18432.;
            println!(
                "{cpp:.2} cycles/panel, launch {:.2} us ({:.2} GB/s)",
                wall * 1e6,
                bytes * panels as f64 / wall / 1e9
            );
            println!(
                "rows={rows} tiles={tiles} panels={panels} phases={} {:?} cycles/group min={} median={} max={} bad={bad} max_err={max}",
                hi + 1,
                result[0],
                cycles[0],
                cycles[cycles.len() / 2],
                cycles.last().unwrap()
            );
            if hi >= 1 {
                assert_eq!(bad, 0);
            }
        }
    }
    Ok(())
}
