use super::*;
use crate::{
    p150a::Card,
    safetensors::{default_assistant_dir, default_model_dir},
};
use std::time::Instant;

fn fixture(h: usize, w: usize) -> Vec<f32> {
    let (height, width) = (h * 14, w * 14);
    let mut rgb = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let outside = x.abs_diff(width / 2).pow(2) + y.abs_diff(height / 2).pow(2)
                > width.min(height).pow(2) / 12;
            rgb.push(if outside {
                [(255 * x / width) as u8, (255 * y / height) as u8, 70]
            } else {
                [30, 50, 240]
            });
        }
    }
    let (pixels, ph, pw) = image::process((width, height, rgb)).unwrap();
    assert_eq!((h, w), (ph, pw));
    pixels
}

#[test]
#[ignore = "real checkpoint and exclusive Card 0 under flock /tmp/peak/card.lock"]
fn gpu_parity() {
    let s = Store::open(&default_model_dir());
    let mut card = Card::load(&s.model());
    for (h, w, layout) in [
        (32, 32, PositionLayout::Ij),
        (18, 38, PositionLayout::Swapped),
        (64, 64, PositionLayout::Ij),
    ] {
        let pixels = fixture(h, w);
        let now = Instant::now();
        let reference = forward(&s, &pixels, h, w, layout, |_, _| {});
        let cpu = now.elapsed();
        let now = Instant::now();
        let output = forward_device(&mut card, &s, &pixels, h, w, layout);
        let device = now.elapsed();
        assert_eq!(output.len(), h * w / 4 * H);
        assert_eq!(output.len(), reference.len());
        let (mut aa, mut ab, mut bb, mut max) = (0., 0., 0., 0f64);
        for (a, b) in reference.into_iter().zip(output) {
            let (a, b) = (a as f64, b as f64);
            aa += a * a;
            ab += a * b;
            bb += b * b;
            max = max.max((a - b).abs());
        }
        let cosine = ab / (aa * bb).sqrt();
        eprintln!(
            "{h}x{w} cpu={cpu:?} device={device:?} speedup={:.3} cosine={cosine:.10} max_abs={max:.9}",
            cpu.as_secs_f64() / device.as_secs_f64()
        );
        assert!(cosine >= 0.999 && device < cpu);
    }
}

#[test]
#[ignore = "real checkpoint and exclusive Card 0 under flock /tmp/peak/card.lock"]
fn gpu_max_grid() {
    let s = Store::open(&default_model_dir());
    let mut card = Card::load(&s.model());
    preload_device(&mut card, &s);
    assert_eq!(card.vision_resident, gpu::resident_eligible());
    for (h, w) in [(2, 2), (64, 128), (128, 128)] {
        let pixels = fixture(h, w);
        let now = Instant::now();
        let out = forward_device(&mut card, &s, &pixels, h, w, PositionLayout::Ij);
        eprintln!("{h}x{w} device={:?}", now.elapsed());
        assert_eq!(out.len(), h * w / 4 * H);
        for row in out.chunks_exact(H) {
            assert!((dot(row, row) / H as f32 - 1.).abs() < 0.01);
        }
    }
}

// Compare every accessible byte outside the vision arena. This includes
// the entire native assistant head on bank zero and both KV layouts.
fn protected(card: &mut Card, prior: Option<&[u8]>) -> Vec<u8> {
    use tt_bare::dataflow::{Dram, Noc};
    let mut dma = card.device.prepare_host_dma(0, 1 << 20).unwrap();
    let mut snapshot = Vec::new();
    let mut offset = 0;
    let mut tmp = vec![0; 1 << 20];
    for bank in 0..8 {
        let mut start = schedule::META;
        let mut ranges = Vec::new();
        if bank != 0 {
            if gpu::resident_eligible() {
                for slot in 0..layout::RES_SLOTS {
                    let base = layout::res_slot_base(slot);
                    ranges.push((start, base));
                    start = base + layout::RES_SLOT_BYTES;
                }
            }
            ranges.push((start, layout::R));
            start = layout::END;
        }
        ranges.push((start, 4_000_000_000));
        for (start, limit) in ranges {
            for a in (start..limit).step_by(tmp.len()) {
                let len = (limit - a).min(tmp.len() as u32);
                let dst = &mut tmp[..len as usize];
                let src = Dram::new(bank, a, len).unwrap();
                unsafe {
                    dma.download_into(src, dst, Noc::Zero).unwrap();
                }
                if let Some(bytes) = prior {
                    assert!(
                        dst == &bytes[offset..offset + dst.len()],
                        "GDDR changed, bank {bank} at {a:#x}"
                    );
                } else {
                    snapshot.extend_from_slice(dst);
                }
                offset += dst.len();
            }
        }
    }
    eprintln!(
        "{} {offset} protected bytes",
        if prior.is_some() { "verified" } else { "saved" }
    );
    snapshot
}

#[test]
#[ignore = "target + assistant checkpoints, 32 GiB free host memory and exclusive Card 0 under flock /tmp/peak/card.lock"]
fn gpu_preserves_state() {
    use crate::dflash_hw::{Options, Session};
    let s = Store::open(&default_model_dir());
    let m = s.model();
    let pixels = fixture(18, 38);
    for million in [false, true] {
        let mut card = Card::load_with_kv(&m, million);
        let mut session = Session::open(
            Options {
                dir: default_assistant_dir(),
                ..Default::default()
            },
            &m,
        );
        session.attach(&mut card, &m);
        let prefix: Vec<_> = (1..=512).collect();
        assert!(card.configure_taps(true, prefix.len()));
        session.prepare_continuation(&mut card, 0, prefix.len());
        card.batch(&m, &prefix, false, false, false);
        session.seed_history(&mut card);
        let state = (
            card.pos,
            card.packed_prefix,
            card.compact_prefix,
            card.pending_taps.clone(),
        );
        assert_eq!(state.1, 512);
        let saved = protected(&mut card, None);
        assert!(!card.vision_resident);
        preload_device(&mut card, &s);
        assert_eq!(card.vision_resident, gpu::resident_eligible());
        let first = forward_device(&mut card, &s, &pixels, 18, 38, PositionLayout::Ij);
        let y = forward_device(&mut card, &s, &pixels, 18, 38, PositionLayout::Ij);
        assert_eq!(first, y);
        assert_eq!(card.vision_resident, gpu::resident_eligible());
        protected(&mut card, Some(&saved));
        drop(saved);
        assert_eq!(
            state,
            (
                card.pos,
                card.packed_prefix,
                card.compact_prefix,
                card.pending_taps.clone()
            )
        );
        let rows: Vec<_> = y
            .chunks_exact(H)
            .enumerate()
            .map(|(i, row)| (i + card.pos, row))
            .collect();
        let ids = vec![PATCH; rows.len()];
        session.prepare_continuation(&mut card, prefix.len(), prefix.len() + ids.len());
        card.prefill_with_vision_embeddings(&m, &ids[..128], false, &rows);
        let logits = card.prefill_with_vision_embeddings(&m, &ids[128..], true, &rows);
        assert_eq!(logits.len(), crate::safetensors::V);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(card.pos, prefix.len() + rows.len());
        eprintln!(
            "million={million} resumed at {} with {} image tokens",
            card.pos,
            rows.len()
        );
    }
}
