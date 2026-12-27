use crate::{
    hw_nvfp4::{pack_hw_nvfp4, transpose_decode},
    ondevice_attn::divisors,
    safetensors::Model,
    schedule::*,
};
use std::{sync::mpsc::sync_channel, thread};
use tt_bare::{
    Device,
    dataflow::{Dram, Noc},
};
const CAP: usize = 1 << 20;
const WORKERS: usize = 16;
const PANEL: usize = 18432;
pub const BYTES: usize = LAYER_BYTES as usize * 52 * 8 + 3157 * 13 * PANEL;

// A fused matrix can change scale partway through a stripe. K occupies
// banks 0..4 and V occupies banks 4..8 of the same stripe.
fn stripe(group: usize, local: usize) -> (usize, usize) {
    ((group + local) % 8, (group + local) / 8)
}
/// # Safety
/// Requires exclusive ownership of the device and all model destinations.
pub unsafe fn load(device: &mut Device, model: &Model<'_>) -> tt_bare::Result<()> {
    model.audit();
    let mut meta = vec![0; 65536];
    meta[..4].copy_from_slice(&model.m[1].global.to_le_bytes());
    for (i, x) in divisors().iter().enumerate() {
        meta[64 + i * 4..68 + i * 4].copy_from_slice(&x.to_le_bytes());
    }

    for x in model.norms.iter().flatten() {
        meta.extend(x.to_le_bytes());
    }
    let mut jobs = vec![];
    for l in 0..=52 {
        for p in if l == 52 { 4..5 } else { 0..4 } {
            let (rows, k) = shape(p << 26);
            let stride = k as usize / 512 * PANEL;
            let batch = CAP / stride;
            let range = match p {
                0 => 0..4,
                1 => 4..5,
                2 => 5..7,
                3 => 7..8,
                _ => 0..1,
            };
            let mut group = 0;
            for i in range {
                let m = model.m[if l == 52 { 1 } else { 2 + l as usize * 8 + i }];
                if l < 52 {
                    let off = 512 + l as usize * 64 + i * 4;
                    meta[off..off + 4].copy_from_slice(&m.global.to_le_bytes());
                }
                assert_eq!(m.cols, k as usize);
                for bank in 0..8 {
                    let n = (m.rows() / 64 + 7 - bank) / 8;
                    let (physical, first) = stripe(group, bank);
                    for j in (0..n).step_by(batch) {
                        jobs.push((
                            m,
                            physical,
                            bank,
                            j,
                            batch.min(n - j),
                            weights(l, p) as usize + (first + j) * stride,
                        ));
                    }
                }
                group += m.rows() / 64;
            }
            assert_eq!(group * 64, rows as usize);
        }
    }
    let mut totals = [0usize; 8];
    let mut dma = device.prepare_host_dma(0, CAP)?;
    thread::scope(|scope| {
        let (tx, rx) = sync_channel(WORKERS);
        let mut recycle = vec![];
        for id in 0..WORKERS {
            let (free, take) = sync_channel(2);
            for _ in 0..2 {
                free.send(vec![0u8; CAP]).unwrap();
            }
            recycle.push(free);
            let tx = tx.clone();
            let jobs = &jobs;
            scope.spawn(move || {
                for &(m, bank, local, j, n, addr) in jobs.iter().skip(id).step_by(WORKERS) {
                    let Ok(mut buf) = take.recv() else { break };
                    let stride = m.cols / 512 * PANEL;
                    for (g, out) in buf[..n * stride].chunks_exact_mut(stride).enumerate() {
                        let row = ((g + j) * 8 + local) * 64;
                        for (i, page) in out.as_chunks_mut::<PANEL>().0.iter_mut().enumerate() {
                            pack_hw_nvfp4(m, row, i * 512, page);
                            transpose_decode(page);
                        }
                    }
                    if tx.send((id, bank, addr, n * stride, buf)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (id, bank, addr, n, buf) in rx {
            assert!(addr + n <= cache_base(0) as usize);
            unsafe {
                dma.upload_from(
                    &buf[..n],
                    Dram::new(bank as u32, addr as u32, n as u32).unwrap(),
                    Noc::One,
                )?;
            }
            totals[bank] += n;
            let _ = recycle[id].send(buf);
        }
        Ok::<_, tt_bare::Error>(())
    })?;
    assert!(META as usize + meta.len() <= INPUT as usize);
    for bank in 0..8 {
        for (i, chunk) in meta.chunks(CAP).enumerate() {
            unsafe {
                dma.upload_from(
                    chunk,
                    Dram::new(bank, META + (i * CAP) as u32, chunk.len() as u32).unwrap(),
                    Noc::One,
                )?;
            }
        }
    }
    assert_eq!(totals.iter().sum::<usize>(), BYTES);
    eprintln!(
        "NVFP4 bytes/bank {totals:?} total={BYTES} metadata_each_of_8={}",
        meta.len()
    );
    Ok(())
}

#[test]
fn bank_coverage() {
    let mut end = [BASE as usize; 8];
    for l in 0..=52 {
        for p in if l == 52 { 4..5 } else { 0..4 } {
            let (_, k) = shape(p << 26);
            let stride = k as usize / 512 * PANEL;
            let segments: &[usize] = match p {
                0 => &[64, 4, 4, 64],
                1 | 3 => &[104],
                2 => &[312, 312],
                _ => &[3157],
            };
            let mut start = 0;
            for &count in segments {
                for i in 0..count {
                    let (bank, index) = stripe(start, i % 8);
                    assert_eq!(end[bank], weights(l, p) as usize + (index + i / 8) * stride);
                    end[bank] += stride;
                }
                start += count;
            }
        }
    }
    assert_eq!(end.map(|v| v - BASE as usize).iter().sum::<usize>(), BYTES);
    assert!(end.iter().all(|&v| v <= cache_base(0) as usize));
}
