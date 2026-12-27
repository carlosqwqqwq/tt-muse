// Logical rows 0..8 each own 64 tokens. Columns 12..15 fold into
// three disjoint 2x4 rectangles below the eight physical rows.
pub const fn tile(r: u32, c: u32) -> u32 {
    if c < 12 {
        12 * r + c
    } else {
        96 + 12 * (r / 4) + 4 * (c - 12) + r % 4
    }
}
pub const fn coords(t: u32) -> (u32, u32) {
    if t < 96 {
        (t / 12, t % 12)
    } else {
        ((t - 96) / 12 * 4 + t % 4, 12 + t % 12 / 4)
    }
}
pub const fn owner(token: u32, k: u32) -> u32 {
    tile(token / 64, k % 12)
}
// Flatten the two halves of a paired K step. Group numbers are global
// 64-channel strips, while panel indices are local to one GDDR bank.
pub const fn panel_at(g: u32, k: u32, halves: u32, step: u32) -> (u32, u32) {
    let group = g + step % halves * 312;
    (group % 8, group / 8 * k + step / halves)
}
pub const fn staged(k: u32) -> u32 {
    0x90000 + k / 12 * 65536
}
// Leave the fused 21 BF16 strips live across all three gate windows.
// Slot zero uses released raw X staging, the other seven follow SwiGLU.
pub const fn received(row: u32) -> u32 {
    if row == 0 {
        0x20000
    } else {
        0x11a000 + (row - 1) * 34816
    }
}
const X_SLOT: u32 = 0xd0000;
const FUSED: u32 = 0xf0000;
const RESIDUAL: u32 = 0x158000;
const _: () = {
    assert!(received(0) + 34816 <= 0x40000);
    assert!(received(7) + 34816 <= 0x158000);
    assert!(0x40000 + super::schedule::PANEL8 <= 0x50000);
    assert!(0x50000 + 16 * 16384 <= staged(0));
    assert!(staged(38) + 65536 <= 0xd0000);
    assert!(X_SLOT + 2 * 65536 <= FUSED);
    assert!(FUSED + 21 * 8192 <= received(1));
    assert!(RESIDUAL + 5 * 32768 <= 0x180000);
};

#[cfg(target_arch = "riscv32")]
pub use device::*;
#[cfg(target_arch = "riscv32")]
mod device {
    use super::super::{engine::device::*, hw_nvfp4, schedule::*, tt};
    use super::*;
    use tt::{Axis, Mesh, Noc::One};
    fn workers() -> tt::Barrier {
        tt::Barrier::new(counter(0x1d080), counter(0x1d0c0), 4).unwrap()
    }
    fn expand<const H: u32>(t: u32, bank: u32, addr: u32, init: bool) {
        if H == 0 {
            stream_io(t, bank, addr, 0x10800, 18432, false)
        }
        workers().wait();
        hw_nvfp4::expand::<H, true, 512>(workers(), 0x10000, true, true, true, init);
    }
    pub fn layer<const H: u32>(t: u32, l: u32) -> u32 {
        if H == 1 {
            return 0;
        }
        if H == 0 {
            unsafe {
                for a in (0x10000..0x10800).step_by(4) {
                    (a as *mut u32).write_volatile(0x80808080)
                }
            }
        }
        for i in (t / 8..LAYER_BYTES / 18432).step_by(15) {
            expand::<H>(t, t % 8, weights(l, 0) + i * 18432, i < 15);
            if H == 0 {
                stream_io(t, t % 8, RING + i * PANEL8, 0x40000, PANEL8, true)
            }
        }
        t
    }
    fn x(i: u32) -> u32 {
        X_SLOT + i % 2 * 65536
    }
    fn publish_x(t: u32, i: u32) {
        if t >= 96 || t % 12 != i % 12 {
            return;
        }
        unsafe {
            tt::transfers_on(t, One, |q| {
                q.multicast(
                    One,
                    loc(staged(i), 65536),
                    Mesh::row(t).unwrap(),
                    loc(x(i), 65536),
                    true,
                    Axis::X,
                )
                .unwrap();
            })
        }
        for c in 12..15 {
            send(t, staged(i), tile(t / 12, c), x(i), 65536)
        }
    }
    fn publish_w(t: u32, r: u32, c: u32, live: bool) {
        let m = if c < 12 {
            Mesh::new(c, 8, 1)
        } else {
            Mesh::new(tile(0, c), 2, 4)
        }
        .unwrap();
        let w = loc(0x40000, PANEL8);
        // Independent even/odd chains serialize each multicast tree per NoC.
        // No GDDR writes occur in this phase. Each sender waits for all ACKs
        // before releasing the next sender on its own fabric.
        let noc = if r % 2 == 0 { One } else { tt::Noc::Zero };
        unsafe {
            tt::transfers_on(t, noc, |q| {
                // Acknowledge the whole column before the next sender starts.
                // Empty tail lanes still forward the notification.
                if r >= 2 {
                    counter(0x1c100).wait(1);
                    counter(0x1c100).swap(0);
                }
                if live {
                    q.multicast(noc, w, m, loc(received(r), PANEL8), true, Axis::Y)
                        .unwrap();
                }
                if r < 6 {
                    q.notify(
                        noc,
                        tt::Peer::new(tile(r + 2, c), loc(0x1c100, 64)).unwrap(),
                        loc(0x1c140, 64),
                    )
                    .unwrap();
                }
            })
        }
    }
    #[inline(never)]
    pub fn project<const H: u32, const WIDTH: u32, const LONG: bool>(
        team: &mut Team<WIDTH>,
        l: u32,
        p: u32,
        hi: u32,
    ) {
        let t = team.t;
        let (r, c) = coords(t);
        let (out, inner) = shape(p << 26);
        let k = inner / 512;
        let paired = p == 2;
        let n = if paired { 312 } else { out / 64 };
        let count = n.div_ceil(15);
        // Each tile expands or reads one panel. Eight serial broadcasts on
        // each disjoint tree fill a private eight-panel cache. Matrix replay
        // survives across that cache, and NCRISC owns NoC 1 during compute.
        for start in (0..count).step_by(8) {
            let end = (start + 8).min(count);
            let g = (start + r) * 15 + c;
            let halves = if paired { 2 } else { 1 };
            let fetch = |step: u32| {
                let (bank, panel) = panel_at(g, k, halves, step);
                if g < n {
                    if LONG {
                        if H == 0 {
                            stream_io(
                                t,
                                bank,
                                RING + ((weights(l, p) - weights(l, 0)) / 18432 + panel) * PANEL8,
                                0x40000,
                                PANEL8,
                                false,
                            )
                        }
                    } else if H != 1 {
                        expand::<H>(t, bank, weights(l, p) + panel * 18432, true)
                    }
                }
            };
            if H == 1 {
                publish_x(t, 0)
            }
            if LONG {
                fetch(0)
            }
            team.sync();
            for step in 0..k * halves {
                let i = step / halves;
                let half = step % halves;
                if !LONG {
                    fetch(step)
                }
                if H == 0 {
                    publish_w(t, r, c, g < n)
                }
                team.sync();
                // TRISCs consume only the received copies. After the ACK,
                // BRISC may fill the sender slot for the following step.
                if H == 0 {
                    if LONG && step + 1 < k * halves {
                        fetch(step + 1)
                    }
                } else if H == 1 {
                    if half == 0 && i + 1 < k {
                        publish_x(t, i + 1)
                    }
                } else {
                    let math = tt::Barrier::new(counter(0x1d080), counter(0x1d0c0), 3).unwrap();
                    let strips = end.min((n + 14 - c) / 15).saturating_sub(start);
                    if strips > 0 {
                        let y = 0x50000 + (if paired { half * 8 } else { start }) * 16384;
                        hw_nvfp4::matrix_panels::<H, true, false, true, false>(
                            math,
                            x(i),
                            y,
                            hi,
                            i != 0,
                            strips,
                            true,
                            received(0),
                            32,
                            true,
                            6,
                        );
                    }
                }
                team.sync();
            }
            if paired {
                for j in start..end {
                    if j * 15 + c < n {
                        let a = 0x50000 + (j - start) * 16384;
                        if H == 2 {
                            hw_nvfp4::load_pair(a, a + 8 * 16384)
                        }
                        rendezvous();
                        if H == 4 {
                            let s = data(0x1c400, 8);
                            hw_nvfp4::silu(FUSED + j * 8192, s[5], s[6])
                        }
                        rendezvous();
                    }
                }
            } else if end == count {
                for j in 0..end {
                    let g = j * 15 + c;
                    if g < n {
                        if H == 4 {
                            for a in 0..64 {
                                let src = 0x50000 + j * 16384 + a / 8 * 2048 + a % 8 * 64;
                                unsafe {
                                    crate::user::ondevice_ops::rvv::gather_faces(
                                        src,
                                        0x30000 + a * 256,
                                    );
                                }
                            }
                        }
                        rendezvous();
                        if H == 0 {
                            scatter_rows::<WIDTH>(t, r, g, 64, 0x30000, 0x90000)
                        }
                        rendezvous();
                    }
                }
            }
            team.sync();
        }
        if paired && H == 0 {
            for j in 0..count {
                let g = j * 15 + c;
                if g < n {
                    send(
                        t,
                        FUSED + j * 8192,
                        owner(r * 64, g / 8),
                        staged(g / 8) + g % 8 * 8192,
                        8192,
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::*;

    #[test]
    fn folded_grid_and_panels() {
        let mut ring = vec![0u8; (RING_BYTES / PANEL8 * 8) as usize];
        for p in 0..4 {
            let (out, inner) = shape(p << 26);
            let k = inner / 512;
            let halves = if p == 2 { 2 } else { 1 };
            let groups = out / 64 / halves;
            let mut seen = vec![0u8; (8 * out / 64 * k) as usize];
            for t in 0..120 {
                let (r, c) = coords(t);
                assert!(r < 8 && c < 15);
                assert_eq!(tile(r, c), t);
                for start in (0..groups.div_ceil(15)).step_by(8) {
                    for step in 0..halves * k {
                        let leader = (start + r) * 15 + c;
                        if leader < groups {
                            let (bank, panel) = panel_at(leader, k, halves, step);
                            let offset = (weights(0, p) - BASE) / 18432 + panel;
                            ring[(offset * 8 + bank) as usize] += 1;
                        }
                        for j in start..start + 8 {
                            let g = j * 15 + c;
                            if g >= groups {
                                continue;
                            }
                            let sender = tile(j - start, c);
                            let (sr, sc) = coords(sender);
                            let (bank, panel) = panel_at((start + sr) * 15 + sc, k, halves, step);
                            let strip = panel / k * 8 + bank;
                            assert_eq!(strip, g + step % halves * groups);
                            assert_eq!(panel % k, step / halves);
                            seen[((r * out / 64 + strip) * k + panel % k) as usize] += 1;
                        }
                    }
                }
            }
            assert!(seen.iter().all(|&v| v == 1));
        }
        assert!(ring.iter().all(|&v| v == 1));
    }

    #[test]
    fn live_buffers_and_swiglu_routes() {
        let mut ranges = vec![
            (0x10000, 20480),
            (0x30000, 16384),
            (0x40000, PANEL8),
            (0x50000, 16 * 16384),
            (staged(0), 4 * 65536),
            (0xd0000, 2 * 65536),
            (0xf0000, 21 * 8192),
            (0x158000, 5 * 32768),
        ];
        ranges.extend((0..8).map(|r| (received(r), PANEL8)));
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0)
        }
        assert_eq!(ranges.last(), Some(&(0x158000, 5 * 32768)));
        let mut routes = std::collections::HashSet::new();
        for t in 0..120 {
            let (r, c) = coords(t);
            for j in 0..21 {
                let g = 15 * j + c;
                if g < 312 {
                    let k = g / 8;
                    assert!(routes.insert((owner(r * 64, k), staged(k) + g % 8 * 8192)));
                }
            }
        }
        for row in 0..8 {
            for k in 0..39 {
                for face in 0..8 {
                    assert!(
                        routes.remove(&(row * 12 + k % 12, 0x90000 + k / 12 * 65536 + face * 8192))
                    );
                }
            }
        }
        assert!(routes.is_empty());
    }

    #[test]
    fn vector_mask_matches_causal_and_local_edges() {
        for oldest in [true, false] {
            for r in 0..64 {
                for c in 0..64 {
                    let (a, b) = crate::hw_nvfp4::masked_face(r, c / 16, oldest);
                    let query = 2048 + r;
                    let key = if oldest { c } else { 2048 + c };
                    assert_eq!(
                        (a..b).contains(&(c % 16)),
                        key > query || key + 2048 <= query
                    );
                }
            }
        }
    }

    // Reduced channel count, full token grid. One vector per output strip.
    // Model BF16 X and shared BFP8 exponents, with FP32 accumulation.
    #[test]
    fn layer_outer_matches_token_outer() {
        const D: usize = 32;
        let mut seed = 99u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        let input: Vec<_> = (0..2048 * D).map(|_| rand() as f32 / 32768. - 1.).collect();
        let mut weights = vec![0.; 3 * D * D];
        for face in weights.chunks_mut(16) {
            let scale = crate::nvfp4::fp8((16 + rand() % 16) as u8);
            for w in face {
                *w = crate::nvfp4::fp4(rand() as u8) * scale;
            }
        }
        let mut reference = input.clone();
        for token in reference.as_chunks_mut::<D>().0 {
            for layer in weights.as_chunks::<{ D * D }>().0 {
                let x = token.to_vec();
                for (y, w) in token.iter_mut().zip(layer.as_chunks::<D>().0) {
                    *y += x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                }
            }
        }
        let mut actual = input;
        let mut slot = vec![0.; D * D];
        for layer in weights.as_chunks::<{ D * D }>().0 {
            for (dst, face) in slot
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(layer.as_chunks::<16>().0)
            {
                let peak = face.iter().map(|w| w.abs()).fold(0., f32::max);
                let unit = 2f32.powi(peak.log2().floor() as i32 - 6);
                for (d, w) in dst.iter_mut().zip(face) {
                    *d = (w / unit).round_ties_even().clamp(-127., 127.) * unit;
                }
            }
            for chunk in actual.as_chunks_mut::<{ 512 * D }>().0 {
                let x: Vec<_> = chunk
                    .iter()
                    .map(|v| {
                        let u = v.to_bits();
                        f32::from_bits((u + 32767 + ((u >> 16) & 1)) & 0xffff0000)
                    })
                    .collect();
                for t in 0..120 {
                    let (r, c) = coords(t);
                    for g in (c as usize..D).step_by(15) {
                        for row in r as usize * 64..(r as usize + 1) * 64 {
                            let mut dot = 0.;
                            for k in 0..D {
                                dot += x[row * D + k] * slot[g * D + k];
                            }
                            chunk[row * D + g] += dot;
                        }
                    }
                }
            }
        }
        let (err, cos) = crate::cpu_ref::compare(&reference, &actual);
        assert!(cos >= 0.9999, "cos={cos} max_abs={err}");
    }
}
