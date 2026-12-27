//! Readback for a completed prefill launch. Reuse the coherent 1 MiB
//! allocation from fast_loader. Unlike a BAR load per token and tap, each
//! launch copies up to 39 complete rows and retains the worker descriptor.
pub const CAP: usize = 1 << 20;

pub fn copy_words(src: &[u8], width: usize, dst: &mut [f32], stride: usize) {
    let (words, rest) = src.as_chunks::<4>();
    assert!(rest.is_empty() && words.len().is_multiple_of(width));
    for (row, slab) in words.chunks_exact(width).enumerate() {
        let first = row * width * stride;
        for (out, value) in dst[first..first + width].iter_mut().zip(slab) {
            *out = f32::from_le_bytes(*value);
        }
    }
}

#[allow(dead_code)]
pub fn download(
    device: &mut tt_bare::Device,
    addr: u32,
    width: usize,
    rows: usize,
    dst: &mut [f32],
    stride: usize,
    #[cfg(test)] mut on_slab: impl FnMut(usize, usize, tt_bare::LaunchStats, usize),
) {
    use tt_bare::dataflow::{Dram, Noc};
    let row = width * 4;
    assert!(row.is_multiple_of(64) && row <= CAP && stride > 0);
    assert!(rows == 0 || ((rows - 1) * stride + 1) * width <= dst.len());
    let mut dma = device.prepare_host_dma(0, CAP).unwrap();
    for first in (0..rows).step_by(CAP / row) {
        let count = (rows - first).min(CAP / row);
        let bytes = count * row;
        let span = Dram::new(0, addr + (first * row) as u32, bytes as u32).unwrap();
        // All five harts have returned from the enclosing prefill or head.
        // The only live device payload is GDDR. The host worker uses the
        // descriptor at 0x10000, two L1 pages starting at 0x20000 and
        // 0x40000 and a PCIe flush at 0x11000. No mesh barrier is touched.
        unsafe { dma.download(span, 0, Noc::Zero).unwrap() }
        // One ARC launch per DMA slab, including the last partial slab.
        #[cfg(test)]
        on_slab(first, count, dma.last_launch(), dma.traffic().probes);
        copy_words(
            &dma.buffer().unwrap()[..bytes],
            width,
            &mut dst[first * stride * width..],
            stride,
        );
    }
}

// A million-token prefix can take several seconds per resident launch.
// Allow two more seconds per 64 Ki tokens, leaving ordinary launches
// on tt_bare's standard three-second path.
pub fn million_timeout(pos: usize) -> std::time::Duration {
    std::time::Duration::from_secs(3 + 2 * (pos >> 16) as u64)
}

// The 128- and 512-row 1M images never run the head inside this
// launch. Its return slot carries the number of attention wraps.
pub fn take_attention_high(status: &mut [u32; 5]) -> u64 {
    u64::from(std::mem::take(&mut status[4])) << 32
}
