// Blackhole NVFP4 register feed for narrow target products.
// Dst physical rows 0..255 hold up to 32 x 64 FP32 accumulators.
// The BF16 strip slots start at 256 and 640, scales follow each strip.
// Never overlap low-half UNPACR writes with MVMUL accumulation.
// Tensix semaphores 0/1 count ready strips and matrix completions.
// Continuous streams use TRISC2 for decode and semaphore 2 for the
// handoff to TRISC1. Batch decode can release an even strip before
// the next high-half unpack. The first two SrcB loads go ahead of
// that unpack. Odd strips still wait for the next low-half unpack.
// L1 semaphores 0, 4 and 5 hand off SrcA, filled panels and free slots.

// Only the generated parallel decode images opt into the compact
// single-window layout. Verify and standalone probes keep their layout.
pub const BATCH_STREAM: bool = false;
pub const RING_SLOTS: u32 = if BATCH_STREAM { 30 } else { 12 };

fn op(word: u32) {
    unsafe { crate::tt_bare::tensix::op(word) }
}
fn drain() {
    unsafe {
        crate::tt_bare::tensix::drain();
    }
}
#[inline(never)]
fn cfg(i: u32, v: u32) {
    unsafe { crate::tt_bare::tensix::cfg(i, v) }
}
fn fence() {
    crate::tt_bare::fence()
}
#[inline(always)]
fn direct_cfg(i: u32, v: u32) {
    unsafe { crate::tt_bare::tensix::cfg(i, v) }
}
// Queue config writes behind the same wait gate as UNPACR.
fn wr(reg: u32, index: u32) {
    op(0xb0000000 | reg << 16 | index);
}
// The probe can put both weight strips in the upper half. Their
// scales then occupy the space immediately above the FP32 result.
fn strip_row(i: u32, high: bool) -> u32 {
    if high { 512 + i * 256 } else { 256 + i * 384 }
}
fn scale_row(i: u32, high: bool) -> u32 {
    if high { 256 + i * 128 } else { 512 + i * 384 }
}
// T0 GPRs 0..11 hold descriptors, 12..17 slot addresses, 18..33
// scale addresses and 34..53 activation addresses (window_k <= 20).
// Keep them immutable until the last queued configuration write retires.
fn init_unpack<const FOUR: bool>(x: u32, pitch: u32, ring: bool, split: bool, high: bool) {
    let set = |i: u32, v: u32| unsafe { ((0xffe00000u32 + i * 4) as *mut u32).write_volatile(v) };
    for (i, v) in [
        0x100017,
        0x80020,
        8,
        0x817,
        0x10001a,
        if FOUR { 0x100001 } else { 0x10010 },
        1,
        if FOUR { 0xa1a } else { 0x81a },
        1 << 22,
        0,
        0x13,
        512,
    ]
    .into_iter()
    .enumerate()
    {
        set(i as u32, v);
    }
    for i in 0..2 {
        let base = 0x1000 + i * 0x500;
        if !ring {
            set(12 + i, base - 1);
        }
        set(14 + i, 64 + strip_row(i, high) * 16);
        set(16 + i, 64 + scale_row(i, high) * 16);
        if !ring {
            for j in 0..8 {
                set(18 + i * 8 + j, base + 1151 + j * 16);
            }
        }
    }
    if !ring {
        for i in 0..20 {
            set(34 + i, x / 16 + i * pitch * 64 - 1);
        }
    }
    if FOUR {
        set(54, 64);
    }
    fence();
    // SEMINIT ready (capacity two) and consumed (capacity one).
    op(0xa3200004);
    op(0xa3100008);
    if split {
        op(0xa3200010);
    }
}
// Macro 0 schedules LUT into LReg16, then stores it two cycles later.
fn configure_lut_macro() {
    for ins in [
        0x710a0006, 0x71089506, 0x91000000, 0x8f000000, 0x710a4400, 0x71085300, 0x91000040,
        0x8f000000, 0x91001081, 0x8f000000,
    ] {
        op(ins)
    }
}
fn expand_lut(slot: u32) {
    op(0xb2010000 + slot);
    unsafe { crate::tt_bare::tensix::record_loads::<32, 2, 3>() }
    for i in 1..4 {
        op(0xb2010000 + slot + i * 64);
        op(0x04000200);
    }
    // The batch scale loop starts with its own offset reset. Its
    // first multiply reads the opposite end from the last LUT store.
    if !BATCH_STREAM {
        for _ in 0..3 {
            op(0x8f000000)
        }
        op(0xb2010000);
    }
}
fn lut() {
    unsafe {
        use crate::tt_bare::tensix::isa::*;
        crate::tt_bare::tensix_seq!(
            load_imm(0, 10, 0x3c00),
            load_imm(1, 10, 0x3c00),
            load_imm(2, 10, 0x4000),
            load_imm(4, 10, 0x7c00),
            load_imm(5, 10, 0x7c00),
            load_imm(6, 10, 0xc000),
            load_imm(0, 8, 0x3c00),
            load_imm(1, 8, 0x3c00),
            load_imm(2, 8, 0x4400),
            load_imm(4, 8, 0x7c00),
            load_imm(5, 8, 0x7c00),
            load_imm(6, 8, 0xc800)
        )
    }
}

use super::tt;
// One contiguous K range in a single activation window.
#[inline(never)]
pub fn run<const H: u32, const HEAD: bool, const FOUR: bool>(
    gate: tt::Barrier,
    t: u32,
    w: u32,
    x: u32,
    y: u32,
    pitch: u32,
    panels: u32,
    phases: u32,
) {
    run_stream::<H, HEAD, FOUR>(gate, t, w, x, y, pitch, panels, phases, 0, 0)
}

#[inline(never)]
pub fn run_stream<const H: u32, const HEAD: bool, const FOUR: bool>(
    gate: tt::Barrier,
    t: u32,
    w: u32,
    x: u32,
    y: u32,
    pitch: u32,
    panels: u32,
    phases: u32,
    mode: u32,
    serial: u32,
) {
    let continuous = BATCH_STREAM || mode & 128 != 0;
    // Bits 9 through 11 select standalone probe variants.
    let split = continuous || mode & 512 != 0;
    let early = BATCH_STREAM || (!continuous && split && !FOUR && mode & 2048 != 0);
    let high = !continuous && mode & 1024 != 0;
    let decoder = if split { 4 } else { 3 };
    let first = mode & 256 == 0;
    let slots = if BATCH_STREAM { RING_SLOTS } else { mode & 31 };
    let ring = slots != 0;
    let hot = !continuous && mode & 64 != 0;
    let sem = |i: u32| unsafe {
        tt::Semaphore::new(
            tt::Local::new(
                if BATCH_STREAM && i == 0 {
                    0x1b8c0
                } else if continuous && i >= 4 {
                    0x1b500 + (i - 4) * 64
                } else {
                    0x40000 + i * 64
                },
                64,
            )
            .unwrap(),
        )
        .unwrap()
    };
    // The batch rendezvous after packing keeps consecutive groups disjoint.
    // Use the first panel serial as a generation so no reset barrier is needed.
    let generation = if BATCH_STREAM { 2 * serial } else { 0 };
    if !BATCH_STREAM {
        if H == 2 {
            for i in [0, 4, 5] {
                if !continuous || i == 0 {
                    sem(i).swap(0);
                }
            }
        }
        gate.wait();
    }
    let panel = |i: u32| 0x10000 + (i & 1) * 0x5000;
    if H == 0 && !hot && !continuous {
        use tt::{Dram, Local, Noc};
        unsafe {
            tt::transfers_on(t, Noc::Zero, |q| {
                let mut pending = None;
                for i in 0..panels {
                    if ring && i >= slots {
                        sem(5).wait(i + 1 - slots);
                    } else if !ring && i >= 2 {
                        sem(5).wait(i - 1);
                    }
                    let e = q
                        .read(
                            Noc::Zero,
                            Dram::via(
                                t % 8,
                                if mode & 32 != 0 {
                                    (t / 12 + t % 8) % 3
                                } else {
                                    t / 8 % 3
                                },
                                w + i * 18432,
                                18432,
                            )
                            .unwrap(),
                            Local::new(
                                if ring {
                                    address(i % slots)
                                } else {
                                    panel(i) + 2048
                                },
                                18432,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    if FOUR {
                        if let Some(old) = pending.replace(e) {
                            q.wait(old).unwrap();
                            sem(4).swap(i);
                        }
                    } else {
                        q.wait(e).unwrap();
                        sem(4).swap(i + 1);
                    }
                }
                if let Some(e) = pending {
                    q.wait(e).unwrap();
                    sem(4).swap(panels);
                }
            })
        }
    }
    if H == 2 || H == 3 || split && H == 4 {
        if H == 2 {
            // Each group ends with a drained unpacker. Only T0's
            // unpack counters and shared pack format need refreshing.
            if BATCH_STREAM && !first {
                cfg(70, 0x569);
                op(0x5e27fc00);
                op(0x5160000b);
                drain();
            } else {
                for (i, v) in [(1, 0), (49, 0), (71, 0), (86, 0x100010), (70, 0x569)] {
                    cfg(i, v)
                }
                for v in [
                    0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x5e27fc00, 0x5160000b,
                ] {
                    op(v)
                }
                drain();
            }
            let bf = (5 << 17) | (5 << 21);
            if !BATCH_STREAM {
                for (i, v) in [
                    (1, bf | (1 << 29)),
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
                    (113, 0x200000 | pitch),
                    (120, 5),
                    (121, 3),
                    (76, 0x1fff),
                    (124, x / 16 - 1),
                ] {
                    direct_cfg(i, v)
                }
            } else {
                // Only packer and WRCFG targets need restoring between groups.
                if first {
                    for (i, v) in [
                        (119, 0),
                        (24, 65535),
                        (28, 256),
                        (50, 256),
                        (56, 1 << 20),
                        (59, 256),
                        (86, 0x100010),
                        (112, 0x100015),
                        (113, 0x200000 | pitch),
                        (120, 5),
                        (121, 3),
                    ] {
                        direct_cfg(i, v)
                    }
                }
                for (i, v) in [
                    (1, bf | (1 << 29)),
                    (71, 0),
                    (57, 0),
                    (84, 0x400040),
                    (64, 0x100015),
                    (65, 0x10040),
                    (66, 0),
                    (72, 5),
                    (73, 3),
                    (76, 0x1fff),
                    (124, x / 16 - 1),
                ] {
                    direct_cfg(i, v)
                }
            }
            fence();
            for w in [
                0xb2050004,
                0x5e2ffc00,
                0x5e400000 + (pitch * 16 - 1) * 1024,
                0x5160000b,
                0x5460000f,
            ] {
                op(w)
            }
            op(0x420080c1);
            op(0xa2400006);
            drain();
            if !BATCH_STREAM || first {
                init_unpack::<FOUR>(x, pitch, ring, split, high);
            } else {
                // Thread zero retains its descriptors. Reset all three hardware semaphores.
                op(0xa3200004);
                op(0xa3100008);
                if BATCH_STREAM {
                    op(0xa3200010);
                }
            }
            drain();
            sem(0).swap(generation + 1);
        }
        if H == decoder {
            for v in [
                0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x3700000f, 0x8a00300a,
            ] {
                op(v)
            }
            if first {
                configure_lut_macro();
                // Macro 1 multiplies the decoded values by the broadcast FP8 scale.
                op(0x710a0900);
                op(0x71088607);
                op(0x91000010);
                op(0x8f000000);
                op(0x710ac500);
                op(0x71085300);
                op(0x91000050);
                op(0x8f000000);
                op(0x91003081);
                op(0x8f000000);
                lut();
            }
            drain();
            if split {
                sem(0).wait(generation + 1);
            }
        }
        if H == 3 {
            sem(0).wait(generation + 1);
            op(0xb2010000);
            for w in [
                0xb20b0000, 0xb21d0000, 0xb21e0000, 0xb20c8080, 0xb21c8000, 0xb21f2000, 0xb20d0800,
                0xb20e8010, 0xb20f8080, 0x10140000,
            ] {
                op(w)
            }
            drain();
            // Complete ZEROACC before the first UNPACR updates row validity.
            if split {
                sem(0).swap(generation + 2);
            }
        }
        if H == 2 && split {
            sem(0).wait(generation + 2);
        }

        for p in 0..panels * 8 {
            // The 16x64 result needs 64 logical FP32 rows (128 physical rows).
            let slot = strip_row(p & 1, high);
            let scale = scale_row(p & 1, high);
            if H == 2 {
                if p % 8 == 0 {
                    let i = p / 8;
                    if ring && i % 3 == 0 {
                        // WRCFG reads T0 GPRs asynchronously. Recycle only after drain.
                        let set = |j: u32, v: u32| unsafe {
                            ((0xffe00000u32 + j * 4) as *mut u32).write_volatile(v)
                        };
                        // The last group may use fewer than three descriptors.
                        for r in 0..if BATCH_STREAM { 3.min(panels - i) } else { 3 } {
                            let idx = (serial + i + r) % slots;
                            let base = if continuous {
                                resident(idx)
                            } else {
                                address(idx)
                            } / 16;
                            set(42 + r, base - 129);
                            set(45 + r, x / 16 + (i + r) * pitch * 64 - 1);
                            for j in 0..8 {
                                set(18 + r * 8 + j, base + 1023 + j * 16);
                            }
                        }
                        fence();
                    }
                    if !hot {
                        sem(4).wait(serial + i + 1);
                    }
                }
                if p >= 2 {
                    op(0xa6ff8009);
                    op(0xa5000008);
                }
                if early && p % 2 == 1 {
                    if p % 8 == 1 {
                        wr(if ring { 45 + p / 8 % 3 } else { 34 + p / 8 }, 124);
                        op(0x5440000f);
                    }
                    for _ in 0..2 {
                        op(0x428080c1)
                    }
                }
                op(0xb2050000);
                op(0x5e27fc00);
                wr(0, 64);
                wr(1, 65);
                wr(2, 66);
                wr(3, 72);
                wr(10, 73);
                wr(11, 57);
                wr(
                    if ring {
                        42 + p / 8 % 3
                    } else {
                        12 + (p / 8 & 1)
                    },
                    76,
                );
                wr(14 + (p & 1), 84);
                op(0x5420000f | ((p % 8) << 9));
                for _ in 0..8 {
                    op(0x42088081)
                }
                // STALLWAIT includes the configuration and sync units.
                op(0xa2ff8002);
                wr(8, 71);
                wr(4, 64);
                wr(5, 65);
                wr(6, 66);
                wr(7, 72);
                wr(18 + p % (if ring { 24 } else { 16 }), 76);
                wr(16 + (p & 1), 84);
                if FOUR {
                    // Tileize with zero input stride repeats one FP8 face four times.
                    // Advance Z by one compact input row and four output rows (64 FP8 address units).
                    wr(54, 57);
                    op(0x5e20fc00);
                    op(0x5420000f);
                    for _ in 0..16 {
                        op(0x42088081);
                    }
                } else {
                    op(0x5e23fc00);
                    op(0x5420000f);
                    op(0x42000081);
                }
                op(0xa2ff8002);
                op(0x5e27fc00);
                op(0xa4000004);
                let release = if BATCH_STREAM {
                    p % 24 == 23 && p + 1 < panels * 8
                } else {
                    p % 8 == 7 && (!ring || p % 24 == 23 || p + 1 == panels * 8)
                };
                if release {
                    // BRISC can overwrite the slot as soon as it sees this release.
                    drain();
                    sem(5).swap(serial + p / 8 + 1);
                }
                if p > 0 && !(early && p % 2 == 1) {
                    if p % 8 == 1 {
                        wr(if ring { 45 + p / 8 % 3 } else { 34 + p / 8 }, 124);
                        op(0x5440000f);
                    }
                    for _ in 0..4 {
                        op(0x428080c1)
                    }
                }
                if p > 0 && early && p % 2 == 1 {
                    op(0x428080c1);
                    op(0x428080c1);
                }
                if p + 1 == panels * 8 {
                    op(0xa6ff8009);
                    op(0xa5000008);
                    drain();
                    if HEAD {
                        // Restore SrcA bank parity for the next native product.
                        // After a Dst unpack the handoff must use a real UNPACR.
                        for (i, v) in [
                            (57, 0),
                            (71, 0),
                            (84, 0x400040),
                            (64, 0x100015),
                            (65, 0x10040),
                            (66, 0),
                            (72, 5),
                            (73, 3),
                            (76, 0x1fff),
                        ] {
                            direct_cfg(i, v)
                        }
                        fence();
                        for word in [0xb2050004, 0x5e2ffc00, 0x5420000f, 0x420080c1] {
                            op(word)
                        }
                    }
                    for _ in 0..4 {
                        op(0x428080c1)
                    }
                    op(0xa2400006);
                    drain();
                    // This drain also retires the final slot's reads.
                    if BATCH_STREAM {
                        sem(5).swap(serial + panels);
                    }
                }
            } else if H == decoder {
                if p == 0 {
                    op(0xa6ff8005);
                    op(0xa5000004);
                }
                if FOUR {
                    expand_lut(slot);
                    for b in 0..4 {
                        for parity in [0, 2] {
                            op(0xb2010000 + slot + parity);
                            op(0x04000203);
                            for f in 0..4 {
                                op(0x7071e000 + 256 + b * 16 + f * 4);
                                for k in 0..4 {
                                    op(0x9372e000 + b * 64 + f * 16 + k * 4);
                                }
                                for _ in 0..3 {
                                    op(0x8f000000);
                                }
                            }
                        }
                    }
                } else {
                    expand_lut(slot);
                    for b in 0..4 {
                        for offset in 0..2 {
                            let parity = offset * 2;
                            op(0xb2010000);
                            op(0x7071e000 + scale + b * 4 + parity);
                            op(0xb2010000 + slot + b * 64 + parity);
                            if b == 0 && offset == 0 {
                                unsafe { crate::tt_bare::tensix::record_loads::<16, 4, 7>() }
                            } else {
                                op(0x04000100);
                            }
                        }
                    }
                }
                if !BATCH_STREAM {
                    for _ in 0..3 {
                        op(0x8f000000)
                    }
                }
                op(0xb2010000);
                op(0xa2ff8800);
                let ahead = early && p % 2 == 0;
                if ahead {
                    op(0xa4000010);
                }
                if p + 1 < panels * 8 {
                    op(0xa6ff8005);
                    op(0xa5000004);
                }
                if split && !ahead {
                    op(0xa4000010);
                }
            }
            if H == 3 {
                if split {
                    op(0xa6ff8011);
                    op(0xa5000010);
                }
                for k in 0..4 {
                    // MOVD2A includes DEST_TARGET_REG_CFG_MATH_Offset.
                    // Shift by 32 FP32 addresses per 64 BF16 rows, then
                    // restore the accumulator base before issuing MVMUL.
                    op(0xb2010000 + k * 32 + (slot - 256) / 2);
                    if FOUR {
                        moves_four();
                    } else {
                        moves();
                    }
                    op(0xb2010000);
                    if pitch == 32 {
                        for phase in 0..core::hint::black_box(phases) {
                            for col in [0, 8, 16, 24] {
                                op(0x26004000 + col);
                                op(0x26004020 + col);
                                op(0x26004040 + col);
                                op(if col < 24 {
                                    0x26008060 + col
                                } else if phase + 1 < phases {
                                    0x2600c078
                                } else if p + 1 == panels * 8 && k == 3 {
                                    0x26c0c078
                                } else {
                                    0x2680c078
                                });
                            }
                        }
                    } else {
                        unsafe {
                            for _ in 1..core::hint::black_box(phases) {
                                crate::tt_bare::tensix_seq!(
                                    0x26004000u32,
                                    0x26008020u32,
                                    0x26004008u32,
                                    0x26008028u32,
                                    0x26004010u32,
                                    0x26008030u32,
                                    0x26004018u32,
                                    0x2600c038u32
                                )
                            }
                            crate::tt_bare::tensix_seq!(
                                0x26004000u32,
                                0x26008020u32,
                                0x26004008u32,
                                0x26008028u32,
                                0x26004010u32,
                                0x26008030u32,
                                0x26004018u32
                            );
                        }
                        op(if p + 1 == panels * 8 && k == 3 {
                            0x26c0c038
                        } else {
                            0x2680c038
                        });
                    }
                }
                op(0xa2ff8010);
                if p + 1 < panels * 8 {
                    op(0xa4000008);
                } else {
                    drain();
                }
            }
        }

        if H == 3 {
            if HEAD {
                op(0x3740000f);
                op(0xa2010010);
                drain();
            }
            if BATCH_STREAM && !first {
                // Restore the shared Dst and pack formats changed by TRISC0.
                cfg(70, 1);
                cfg(1, 1 << 29);
                cfg(69, y / 16 - 1);
            } else {
                for (i, v) in [
                    (1, 1 << 29),
                    (12, 64 << 16),
                    (18, 1),
                    (68, 0),
                    (70, 1),
                    (40, 0),
                    (13, 16384),
                    (69, y / 16 - 1),
                ] {
                    cfg(i, v)
                }
            }
            fence();
            for w in [0x5e803c00, 0x5480000f] {
                op(w)
            }
            unsafe {
                if pitch == 32 {
                    crate::tt_bare::tensix::pack_rows::<32, 0>()
                } else {
                    crate::tt_bare::tensix::pack_rows::<16, 0>()
                }
            }
            drain();
        }
    }
    // In batch mode the caller already hands off the packed result
    // with the coordinator barrier (or the head rendezvous).
    if !BATCH_STREAM {
        gate.wait();
    }
}

// Invert Adj32 for BF16 data. Physical bit 3 selects the low half.
// Each K row is four consecutive 16-channel faces. MOVD2A needs
// consecutive K rows within a face, so gather with single-row moves.
const fn mov(k: u32, j: u32) -> u32 {
    let r = 256 + k * 64 + j / 16 + j % 16 * 4;
    0x08000000 + (j << 17) + ((r & 8) << 20) + (r / 16 * 8) + (r & 7)
}
#[inline(never)]
fn moves() {
    unsafe {
        crate::tt_bare::tensix_seq!(
            mov(0, 0),
            mov(0, 1),
            mov(0, 2),
            mov(0, 3),
            mov(0, 4),
            mov(0, 5),
            mov(0, 6),
            mov(0, 7),
            mov(0, 8),
            mov(0, 9),
            mov(0, 10),
            mov(0, 11),
            mov(0, 12),
            mov(0, 13),
            mov(0, 14),
            mov(0, 15),
            mov(0, 16),
            mov(0, 17),
            mov(0, 18),
            mov(0, 19),
            mov(0, 20),
            mov(0, 21),
            mov(0, 22),
            mov(0, 23),
            mov(0, 24),
            mov(0, 25),
            mov(0, 26),
            mov(0, 27),
            mov(0, 28),
            mov(0, 29),
            mov(0, 30),
            mov(0, 31),
            mov(0, 32),
            mov(0, 33),
            mov(0, 34),
            mov(0, 35),
            mov(0, 36),
            mov(0, 37),
            mov(0, 38),
            mov(0, 39),
            mov(0, 40),
            mov(0, 41),
            mov(0, 42),
            mov(0, 43),
            mov(0, 44),
            mov(0, 45),
            mov(0, 46),
            mov(0, 47),
            mov(0, 48),
            mov(0, 49),
            mov(0, 50),
            mov(0, 51),
            mov(0, 52),
            mov(0, 53),
            mov(0, 54),
            mov(0, 55),
            mov(0, 56),
            mov(0, 57),
            mov(0, 58),
            mov(0, 59),
            mov(0, 60),
            mov(0, 61),
            mov(0, 62),
            mov(0, 63)
        )
    }
}

// Probe only. Each aligned group carries one face at four successive K values.
const fn mov_four(k: u32, j: u32) -> u32 {
    let r = 256 + k * 64 + j;
    0x08002000 + (j << 17) + ((r & 8) << 20) + (r / 16 * 8) + (r & 7)
}
#[inline(never)]
fn moves_four() {
    unsafe {
        crate::tt_bare::tensix_seq!(
            mov_four(0, 0),
            mov_four(0, 4),
            mov_four(0, 8),
            mov_four(0, 12),
            mov_four(0, 16),
            mov_four(0, 20),
            mov_four(0, 24),
            mov_four(0, 28),
            mov_four(0, 32),
            mov_four(0, 36),
            mov_four(0, 40),
            mov_four(0, 44),
            mov_four(0, 48),
            mov_four(0, 52),
            mov_four(0, 56),
            mov_four(0, 60)
        )
    }
}

fn address(i: u32) -> u32 {
    0xb0800 + i * 20480
}

// Each slot includes a local synthetic BFP exponent page. Only its
// trailing 18 KiB is transferred. Control starts at 0x1b000, scratch
// (including inboxes and attention KV) ends at Y, followed by compact X.
const _: () = {
    assert!(0x10000 + 2 * 0x5000 <= 0x1b000);
    assert!(0x70000 + 13 * 16384 <= 0xb0000);
    assert!(0x20000 + 320 * 2048 <= 0xc0000);
    assert!(0xc0000 + 8704 * 4 <= 0xd0000);
    assert!(0xd0000 + 13 * 32 * 1024 <= 0x138000);
    // In batch decode the paired inbox is dead after its reduction.
    // Down has one group per owner and at most six contributions.
    assert!(0x50000 + 6 * 16384 <= 0x70000);
    assert!(0x70000 + 6 * 16384 <= 0x88000);
    assert!(0x70000 + 2 * 16384 <= 0x80000);
    assert!(0x80000 + 2 * 4096 <= 0x88000);
    assert!(0x1e000 + 52 * 64 <= 0x20000);
    assert!(0x58000 + 16 * 2048 <= 0x60000);
    // Verify retains a full Down window. Batch packs above compact X.
    assert!(0x88000 + 39 * 16384 <= 0x138000);
    assert!(0x88000 + 13 * 16384 <= 0xbc000);
    assert!(0xbc000 + 16384 <= 0xc0000);
    assert!(0xd4000 + 17408 <= 0xe0000);
    // Batch uses ring_head (best at 0x70000, inbox at 0x80000).
    // Only standalone head uses the older 0xe0000..0xf4000 pages.
    if BATCH_STREAM {
        assert!(RING_SLOTS >= 6 && RING_SLOTS < 32);
        assert!(0xe0000 + (RING_SLOTS - 6) * 0x5000 <= 0x158000);
    }
    assert!(0xf0000 + 120 * 64 <= 0xf4000);
    assert!(0x138000 + 6 * 0x5000 <= 0x158000);
    assert!(0x158000 + 0x8000 <= 0x160000);
    assert!(0x160000 + 4 * 0x5000 <= 0x176000);
};
pub fn resident(i: u32) -> u32 {
    (if i < 2 {
        0x10000
    } else if i < RING_SLOTS - 4 {
        (if BATCH_STREAM { 0xe0000 } else { 0x138000 }) - 2 * 0x5000
    } else {
        0x160000 - (RING_SLOTS - 4) * 0x5000
    }) + 2048
        + i * 0x5000
}
