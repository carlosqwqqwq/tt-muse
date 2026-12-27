use tt_bare::{Device, Memory, Tiles};
#[tt_bare::tile]
mod axes {
    #[brisc]
    fn run(t: u32, a: u32) -> u32 {
        use tt::{Axis, Group, Local, Mesh, Noc::One};
        let n = a & !3;
        let mode = a & 3;
        unsafe {
            let mut row = Group::new(
                t,
                Mesh::row(t).unwrap(),
                Local::new(0x20000, tt::GROUP_BYTES).unwrap(),
            )
            .unwrap();
            let mut col = Group::new(
                t,
                Mesh::column(t).unwrap(),
                Local::new(0x21000, tt::GROUP_BYTES).unwrap(),
            )
            .unwrap();
            let mut elapsed = 0;
            tt::transfers_on(t, One, |q| {
                row.barrier(q, One).unwrap();
                col.barrier(q, One).unwrap();
                let start = crate::tt_bare::rdcycle();
                let send = |q: &mut tt::Transfers<'_>, mesh, axis, lo: u32, end: u32| {
                    let mut i = lo;
                    while i < end {
                        let b = Local::new(0x30000 + i, (end - i).min(131072)).unwrap();
                        q.multicast(One, b, mesh, b, false, axis).unwrap();
                        i += 131072;
                    }
                };
                let cut = |r: u32| n / 64 * r / 10 * 64;
                if mode == 0 {
                    if t == 0 {
                        send(q, Mesh::ALL, Axis::X, 0, n);
                    }
                } else {
                    let r = t / 12;
                    if t % 12 == 0 {
                        if mode == 1 {
                            send(q, Mesh::row(t).unwrap(), Axis::X, 0, n);
                        } else {
                            send(q, Mesh::row(t).unwrap(), Axis::X, cut(r), cut(r + 1));
                        }
                    }
                    row.barrier(q, One).unwrap();
                    col.barrier(q, One).unwrap();
                    if mode == 1 {
                        if r == 0 {
                            send(q, Mesh::column(t).unwrap(), Axis::Y, 0, n);
                        }
                    } else {
                        for j in 0..10 {
                            if r == j {
                                send(q, Mesh::column(t).unwrap(), Axis::Y, cut(r), cut(r + 1));
                            }
                            col.barrier(q, One).unwrap();
                        }
                    }
                }
                row.barrier(q, One).unwrap();
                col.barrier(q, One).unwrap();
                elapsed = crate::tt_bare::rdcycle().wrapping_sub(start);
            });
            elapsed
        }
    }
}
fn main() -> tt_bare::Result<()> {
    let mut d = Device::open()?;
    for n in [13 * 16384, 39 * 16384] {
        for mode in 0..3 {
            let mut times = vec![];
            for seed in 1..=5 {
                let want: Vec<_> = (0..n)
                    .map(|i| ((i * 73 + i / 256 + seed) % 251) as u8)
                    .collect();
                for t in 0..120 {
                    let mut buf = vec![255; n];
                    if t % 12 == 0 {
                        let cut = |r| n / 64 * r / 10 * 64;
                        let range = if mode == 2 {
                            cut(t / 12)..cut(t / 12 + 1)
                        } else {
                            0..if mode == 1 || t == 0 { n } else { 0 }
                        };
                        buf[range.clone()].copy_from_slice(&want[range]);
                    }
                    unsafe {
                        d.write_memory(Memory::L1(t), 0x20000, &[0; 8192])?;
                        d.write_memory(Memory::L1(t), 0x30000, &buf)?;
                    }
                }
                let mut k = unsafe { d.prepare_kernel(Tiles::ALL, axes_image())? };
                let result =
                    k.run_with_timeout(&[n as u32 + mode; 120], std::time::Duration::from_secs(2))?;
                times.push(*result.iter().flatten().max().unwrap());
                let mut buf = vec![0; n];
                for t in 0..120 {
                    unsafe {
                        d.read_memory(Memory::L1(t), 0x30000, &mut buf)?;
                    }
                    assert!(buf == want, "tile {t}");
                }
            }
            times.sort_unstable();
            println!(
                "bytes={n} mode={mode} cycles={times:?} median_us={:.3} bad=0",
                times[2] as f64 / 1350.
            );
        }
    }
    Ok(())
}
