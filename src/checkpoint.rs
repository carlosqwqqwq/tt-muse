//! Only mutable blocks are copied. The owner must discard descendants on
//! rollback, before another branch can overwrite their immutable prefix.
use crate::{p150a::Card, schedule::*};
use tt_bare::{
    Memory,
    dataflow::{Dram, Noc},
};

#[derive(Default)]
pub(crate) struct Regions(Vec<(u32, u32, u32)>);
pub(crate) struct Image {
    regions: Regions,
    data: Vec<u8>,
}
impl Regions {
    pub fn add(&mut self, bank: u32, addr: u32, bytes: u32) {
        if bytes != 0 {
            self.0.push((bank, addr, bytes));
        }
    }
    fn coalesce(mut self) -> Self {
        self.0.sort_unstable();
        let mut result = Self::default();
        for (bank, addr, len) in self.0 {
            if let Some((b, a, n)) = result.0.last_mut()
                && *b == bank
                && *a + *n == addr
            {
                *n += len;
            } else {
                result.add(bank, addr, len);
            }
        }
        result
    }
    pub fn read(self, c: &mut Card) -> Image {
        if self.0.is_empty() {
            return Image {
                regions: self,
                data: vec![],
            };
        }
        let regions = self.coalesce();
        let mut data = vec![0u8; regions.0.iter().map(|r| r.2 as usize).sum()];
        // Hint only for complete pages inside this allocation. Avoid thousands
        // of first-write faults on a full sliding window.
        if data.len() >= 4 << 20 {
            let ptr = data.as_mut_ptr();
            let offset = ptr.align_offset(4096);
            unsafe {
                let _ = rustix::mm::madvise(
                    ptr.add(offset).cast(),
                    (data.len() - offset) & !4095,
                    rustix::mm::Advice::LinuxHugepage,
                );
            }
        }
        let cap = c.device.host_dma_capacity().unwrap_or(1 << 20);
        let mut dma = c.device.prepare_host_dma(0, cap).unwrap();
        let mut dst = data.as_mut_slice();
        for &(bank, addr, len) in &regions.0 {
            let (range, rest) = dst.split_at_mut(len as usize);
            dst = rest;
            // All launches are synchronous and the inference worker owns the card.
            for (i, chunk) in range.chunks_mut(cap).enumerate() {
                let src = Dram::new(bank, addr + (i * cap) as u32, chunk.len() as u32).unwrap();
                unsafe {
                    dma.download_into(src, chunk, Noc::One).unwrap();
                }
            }
        }
        Image { regions, data }
    }
}
impl Image {
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
    pub fn restore(&self, c: &mut Card) {
        let mut src = self.data.as_slice();
        for &(bank, addr, len) in &self.regions.0 {
            let (data, rest) = src.split_at(len as usize);
            src = rest;
            unsafe {
                c.device
                    .write_memory(Memory::Gddr(bank as usize), addr as usize, data)
                    .unwrap();
            }
        }
    }
}
fn packed(million: bool, pos: u32) -> Regions {
    let mut regions = Regions::default();
    for l in 0..52 {
        let blocks = if l % 4 != 3 {
            0..pos.div_ceil(64).min(32)
        } else if !million && pos < 1152 {
            // Switching back to FP32 decode can trigger seed(), which
            // rewrites even full short panels from the FP32 mirror.
            0..pos.div_ceil(64)
        } else {
            pos / 64..pos.div_ceil(64)
        };
        for b in blocks {
            for g in 0..2 {
                regions.add(
                    packed_bank(l, g, b),
                    kv_address(million, l, b),
                    kv_bytes(million, l),
                );
            }
        }
    }
    regions
}
pub struct CardCheckpoint {
    pos: usize,
    packed_prefix: usize,
    compact_prefix: usize,
    taps: bool,
    tap_start: usize,
    pending_taps: Vec<f32>,
    image: Image,
}
impl CardCheckpoint {
    pub fn host_bytes(&self) -> usize {
        self.image.bytes() + std::mem::size_of_val(self.pending_taps.as_slice())
    }
}
impl Card {
    pub fn snapshot(&mut self) -> CardCheckpoint {
        CardCheckpoint {
            pos: self.pos,
            packed_prefix: self.packed_prefix,
            compact_prefix: self.compact_prefix,
            taps: self.taps,
            tap_start: self.tap_start,
            pending_taps: self.pending_taps.clone(),
            image: packed(self.million, self.packed_prefix as u32).read(self),
        }
    }
    pub fn restore(&mut self, cp: &CardCheckpoint) {
        cp.image.restore(self);
        self.pos = cp.pos;
        self.packed_prefix = cp.packed_prefix;
        self.compact_prefix = cp.compact_prefix;
        self.taps = cp.taps;
        self.tap_start = cp.tap_start;
        self.pending_taps.clone_from(&cp.pending_taps);
        self.token = None;
    }
    pub fn truncate_fp32(&mut self, k: usize) -> bool {
        if k > self.pos || self.packed_prefix != 0 || !self.uses_fp32_decode(self.pos) {
            return false;
        }
        self.pos = k;
        self.compact_prefix = self.compact_prefix.min(k);
        self.token = None;
        self.pending_taps.clear();
        self.taps = false;
        self.tap_start = k;
        true
    }
}
#[test]
fn checkpoint_layout() {
    let end = cache_base(51) + 67_108_864;
    for addr in [PACKED, RING, X_LONG, TRACE, crate::dflash_resident::CACHE] {
        assert!(end <= addr);
    }
    assert!(packed(false, 0).0.is_empty());
    for million in [false, true] {
        let full = packed(million, 4096).coalesce();
        assert_eq!(full.0.len(), if million { 8 } else { 104 });
        let bytes = |n| {
            packed(million, n)
                .coalesce()
                .0
                .iter()
                .map(|r| r.2)
                .sum::<u32>()
        };
        assert_eq!(bytes(4096), 39 * 2 * 32 * BLOCK);
        assert_eq!(bytes(4097) - bytes(4096), 26 * kv_bytes(million, 3));
    }
}

// Native attention stores transposed K and tiled V. A partial panel's
// initialized bytes are scattered down to individual BF16 values. Transfer
// whole panels for DMA alignment but retain exactly 512 B per live row.
#[derive(Default)]
pub(crate) struct DraftTail(Vec<u8>);
fn draft_slices(rows: usize, mut visit: impl FnMut(std::ops::Range<usize>)) {
    for face in 0..8 {
        for tile in 0..rows.div_ceil(16) {
            let n = (rows - tile * 16).min(16);
            let k = face * 2048 + tile * 512;
            for col in 0..16 {
                let offset = k + col * 32;
                visit(offset..offset + 2 * n);
            }
            let v = 16384 + face / 4 * 8192 + tile * 2048 + face % 4 * 512;
            visit(v..v + n * 32);
        }
    }
}
impl DraftTail {
    pub fn bytes(&self) -> usize {
        self.0.len()
    }
    fn address(layer: u32, pos: usize) -> u32 {
        crate::dflash_resident::CACHE + layer * 1048576 + (pos / 64) as u32 * 32768
    }
    pub fn read(c: &mut Card, pos: usize) -> Self {
        let mut dma = c.device.prepare_host_dma(0, 1 << 20).unwrap();
        let mut data = Vec::with_capacity(40 * (pos % 64) * 512);
        for bank in 0..8 {
            for layer in 0..5 {
                let src = Dram::new(bank, Self::address(layer, pos), 32768).unwrap();
                unsafe {
                    dma.download(src, 0, Noc::One).unwrap();
                }
                let page = dma.buffer().unwrap();
                draft_slices(pos % 64, |span| data.extend_from_slice(&page[span]));
            }
        }
        Self(data)
    }
    pub fn restore(&self, c: &mut Card, pos: usize) {
        if self.0.is_empty() {
            return;
        }
        let mut data = self.0.as_slice();
        let mut page = vec![0; 32768];
        for bank in 0..8 {
            for layer in 0..5 {
                draft_slices(pos % 64, |span| {
                    let (part, rest) = data.split_at(span.len());
                    page[span].copy_from_slice(part);
                    data = rest;
                });
                let addr = Self::address(layer, pos);
                unsafe {
                    c.device
                        .write_memory(Memory::Gddr(bank), addr as usize, &page)
                        .unwrap();
                }
            }
        }
        assert!(data.is_empty());
    }
}
#[test]
fn native_tail_covers_live_faces_once() {
    for rows in 1..=64 {
        let mut bytes = vec![0u8; 32768];
        draft_slices(rows, |span| {
            for b in &mut bytes[span] {
                *b += 1;
            }
        });
        assert_eq!(bytes.iter().filter(|&&v| v == 1).count(), rows * 512);
        for r in 0..64 {
            for f in 0..8 {
                for i in 0..16 {
                    let k = 2 * (f * 1024 + r / 16 * 256 + r % 16) + i * 32;
                    let v =
                        16384 + f / 4 * 8192 + r / 16 * 2048 + f % 4 * 512 + r % 16 * 32 + i * 2;
                    assert_eq!(
                        (bytes[k], bytes[v]),
                        (u8::from(r < rows), u8::from(r < rows))
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "peak_case.rs"]
mod peak;
