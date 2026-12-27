//! Chrome trace export and shared little-endian launch format.
pub const BASE: u32 = 0x05f00000;
const STRIDE: u32 = 8192;
const TILE: u32 = 5 * STRIDE;
pub const BANK_BYTES: u32 = 15 * TILE;
// Reserve four record slots for eight cumulative cycle counters.
const CAP: u32 = STRIDE / 8 - 5;
const MASK: u32 = (1 << 20) - 1;
const _: () = assert!(core::mem::size_of::<TraceRec>() == 8 && CAP >= 52 * 19 + 10);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TraceRec {
    start_rel: u32,
    packed: u32,
}
impl TraceRec {
    pub fn record(t0: u32, start: u32, end: u32, layer: u32, tag: u32) -> Self {
        let dur = (end.wrapping_sub(start) >> 4).min(MASK);
        Self {
            start_rel: start.wrapping_sub(t0),
            packed: dur | ((layer & 63) << 20) | ((tag & 63) << 26),
        }
    }
    pub fn unpack(self) -> (u32, u32, u32, u32) {
        (
            self.start_rel,
            (self.packed & MASK) * 16,
            self.packed >> 20 & 63,
            self.packed >> 26,
        )
    }
}

#[cfg(target_arch = "riscv32")]
pub mod device {
    use super::super::engine::device::{Team, rendezvous, stream_io};
    use super::*;
    use crate::tt_bare::rdcycle;
    const L1: u32 = 0x176000;
    // Only single-row residuals are live in these variants. Even a full
    // 120-way 1 KiB scatter from R ends below the trace slots.
    const _: () =
        assert!(super::super::engine::device::R + 120 * 1024 <= L1 && L1 + TILE <= 0x180000);
    #[repr(C)]
    struct Buffer {
        count: u32,
        t0_cycle: u32,
        events: [TraceRec; CAP as usize],
        totals: [u32; 8],
    }
    const _: () = assert!(core::mem::size_of::<Buffer>() == STRIDE as usize);
    fn buffer(h: u32) -> *mut Buffer {
        (L1 + h * STRIDE) as *mut Buffer
    }
    #[inline(never)]
    pub fn begin<const TRACE: bool>(t: u32, h: u32) {
        if TRACE {
            // The instrumented Team continues at epoch one.
            Team::<0> { t, h, epoch: 0 }.sync();
            let now = rdcycle();
            unsafe {
                let b = buffer(h);
                (*b).count = 0;
                (*b).totals = [0; 8];
                (*b).t0_cycle = now;
            }
        }
    }
    #[inline(never)]
    pub fn accumulate(h: u32, slot: usize, start: u32) {
        let end = rdcycle();
        let cycles = end.wrapping_sub(start);
        unsafe {
            // Sample the first occurrence per wait class. Outer panel
            // timers contain these waits, so never insert their start twice.
            if matches!(slot, 1..=3 | 6 | 7) && (*buffer(h)).totals[slot] == 0 && cycles >= 16 {
                mark_at(h, 63, 26, start);
                mark_at(h, 63, 27 + slot as u32, end);
            }
            let total = &mut (*buffer(h)).totals[slot];
            *total = total.wrapping_add(cycles);
        }
    }
    // A single writer per slot. Consecutive marks close adjacent phases.
    #[inline(never)]
    pub fn mark(h: u32, layer: u32, tag: u32) {
        mark_at(h, layer, tag, rdcycle());
    }
    #[inline(never)]
    fn mark_at(h: u32, layer: u32, tag: u32, end: u32) {
        unsafe {
            let b = buffer(h);
            let i = (*b).count;
            if i >= CAP {
                (*b).count = CAP + 1;
                return;
            }
            let t0 = (*b).t0_cycle;
            let p = core::ptr::addr_of_mut!((*b).events)
                .cast::<TraceRec>()
                .add(i as usize);
            // Pending start stored in the next uncommitted record.
            let start = if i == 0 { t0 } else { (*p).start_rel };
            p.write(TraceRec::record(t0, start, end, layer, tag));
            if i + 1 < CAP {
                (*p.add(1)).start_rel = end;
            }
            (*b).count = i + 1;
        }
    }
    #[inline(never)]
    pub fn flush_all_harts<const TRACE: bool>(t: u32, h: u32, tag: u32, standalone: bool) {
        if TRACE {
            mark(h, 63, tag);
            if standalone {
                // Standalone work has no mesh barrier in the production implementation.
                Team::<0> { t, h, epoch: 1 }.sync();
                mark(h, 63, 12);
                if h == 0 {
                    for i in 0..9 {
                        unsafe { ((0x1c000 + i * 64) as *mut u32).write_volatile(0) }
                    }
                }
            }
            rendezvous();
            if h == 0 {
                stream_io(t, t % 8, BASE + t / 8 * TILE, L1, TILE, true);
            }
        }
    }
}

#[cfg(not(target_arch = "riscv32"))]
pub use host::*;
#[cfg(not(target_arch = "riscv32"))]
#[path = "peak_metrics.rs"]
mod peak_metrics;
#[cfg(not(target_arch = "riscv32"))]
mod host;
