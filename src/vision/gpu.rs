//! P150a vision path. Activations alias transient prefill scratch.
//! Decode and vision must run sequentially on the same Card.
use super::{D, H, PositionLayout, Store, bf, fp8, layout::*, patch_embedding};
use crate::p150a::Card;
use std::{sync::mpsc::sync_channel, thread};
use tt_bare::{
    Device, HostDma, Memory,
    dataflow::{Dram, Noc},
};

#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/vision/layout.rs",
    module = "src/vision/sfpu.rs",
    module = "src/vision/worker.rs"
)]
mod vision_tower {
    #[brisc]
    fn io0(t: u32, a: u32) -> u32 {
        worker::run_fe(t, 0, a)
    }
    #[ncrisc]
    fn io1(t: u32, a: u32) -> u32 {
        worker::run_fe(t, 1, a)
    }
    #[trisc0]
    fn unpack(t: u32, a: u32) -> u32 {
        worker::run_fe(t, 2, a)
    }
    #[trisc1]
    fn matrix(t: u32, a: u32) -> u32 {
        worker::run_fe(t, 3, a)
    }
    #[trisc2]
    fn pack(t: u32, a: u32) -> u32 {
        worker::run_pack(t, a)
    }
}

#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/vision/layout.rs",
    module = "src/vision/sfpu.rs",
    module = "src/vision/worker.rs"
)]
mod vision_attn {
    #[brisc]
    fn io0(t: u32, a: u32) -> u32 {
        worker::run_attn_fe(t, 0, a)
    }
    #[ncrisc]
    fn io1(t: u32, a: u32) -> u32 {
        worker::run_attn_fe(t, 1, a)
    }
    #[trisc0]
    fn unpack(t: u32, a: u32) -> u32 {
        worker::run_attn_fe(t, 2, a)
    }
    #[trisc1]
    fn matrix(t: u32, a: u32) -> u32 {
        worker::run_attn_fe(t, 3, a)
    }
    #[trisc2]
    fn pack(t: u32, a: u32) -> u32 {
        worker::run_attn_pack(t, a)
    }
}

#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/vision/layout.rs",
    module = "src/vision/sfpu.rs",
    module = "src/vision/worker.rs"
)]
mod vision_tail {
    #[trisc2]
    fn pack(t: u32, a: u32) -> u32 {
        worker::run_tail(t, a)
    }
}

// Keep 2x2 cells together. Every window except the bottom-right
// spans a multiple of 64 patches, even for a two-patch-wide strip.
fn windows(h: usize, w: usize) -> (Vec<usize>, Vec<u32>) {
    let mut order = Vec::with_capacity(h * w);
    let mut ranges = vec![];
    for top in (0..h).step_by(32) {
        for left in (0..w).step_by(32) {
            let start = order.len();
            assert!(start.is_multiple_of(64));
            for r in (top..h.min(top + 32)).step_by(2) {
                for c in (left..w.min(left + 32)).step_by(2) {
                    order.extend([0, 1, w, w + 1].map(|i| r * w + c + i));
                }
            }
            let len = order.len() - start;
            ranges.extend(std::iter::repeat_n(
                ((start / 64) as u32) << 16 | len as u32,
                len.div_ceil(64),
            ));
        }
    }
    (order, ranges)
}

const CAP: usize = 1 << 20;
// Only primitive slices with no uninitialized padding cross the DMA ABI.
macro_rules! bytes {
    ($v:expr) => {{
        let values = $v;
        unsafe {
            std::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&values[..]),
            )
        }
    }};
}
fn open_dma(d: &mut Device) -> HostDma<'_> {
    d.prepare_host_dma(0, CAP).unwrap()
}
fn upload_dma_checked(dma: &mut HostDma<'_>, b: u32, addr: u32, data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap();
    assert!((1..=BANKS).contains(&b));
    assert!(((R..=END).contains(&addr) && len <= END - addr) || res_slot_contains(addr, len));
    for (i, part) in data.chunks(CAP).enumerate() {
        let dst = Dram::new(b, addr + (i * CAP) as u32, part.len() as u32).unwrap();
        unsafe {
            dma.upload_from(part, dst, Noc::One).unwrap();
        }
    }
}
fn write_small(d: &mut Device, b: u32, addr: u32, data: &[u8]) {
    assert!((1..=BANKS).contains(&b) && addr >= R && addr as usize + data.len() <= END as usize);
    unsafe {
        d.write_memory(Memory::Gddr(b as usize), addr as usize, data)
            .unwrap();
    }
}

struct Matrix<'a> {
    data: &'a [u8],
    scale: &'a [u8],
}
fn names(layer: usize, op: u32) -> Vec<String> {
    let root = format!("model.vision_tower.layers.{layer}");
    match op {
        QKV => ["q", "k", "v"]
            .map(|a| format!("{root}.attn.{a}_proj"))
            .into(),
        OUT => vec![format!("{root}.attn.proj")],
        UP => vec![format!("{root}.mlp.fc1")],
        DOWN => vec![format!("{root}.mlp.fc2")],
        ADAPT => vec!["model.vision_adapter.fc1".into()],
        SECOND => vec!["model.vision_adapter.fc2".into()],
        PROJECT => vec!["model.vision_projection".into()],
        _ => unreachable!(),
    }
}
fn matrices(s: &Store, l: usize, op: u32) -> Vec<Matrix<'_>> {
    names(l, op)
        .into_iter()
        .map(|name| Matrix {
            data: s.vision(&format!("{name}.weight")),
            scale: match op {
                UP => s.vision(&format!("{name}.weight_scale")),
                QKV | OUT | DOWN => s.vision(&format!("{name}.weight_scale_inv")),
                _ => &[],
            },
        })
        .collect()
}

// MXFP8 weights, NVFP4 block products and BF16 adapter weights have
// at most seven fraction bits. Flush values below the normal FP16 range.
// Apply the tensor-wide FP32 NVFP4 scale on the worker after reduction.
fn half(v: f32) -> u16 {
    let x = v.to_bits();
    let abs = x & 0x7fff_ffff;
    let magnitude = if abs < 113 << 23 {
        0
    } else {
        ((abs - (112 << 23)) >> 13).min(0x7bff)
    };
    ((x >> 16) & 0x8000 | magnitude) as u16
}
struct Tables {
    nv: Vec<u16>,
    mx: Vec<u16>,
}
impl Tables {
    fn new() -> Self {
        let bits = half;
        Self {
            nv: crate::nvfp4::lut().into_iter().map(bits).collect(),
            mx: (0..65536)
                .map(|i| {
                    let e = i >> 8;
                    bits(fp8(i as u8) * f32::from_bits(if e == 0 { 1 << 22 } else { e << 23 }))
                })
                .collect(),
        }
    }
}
// Stream checkpoint bytes unchanged. The worker expands a 64x256 page
// (scales followed by quantized rows) directly to transposed FP16 faces.
fn pack_weights(buf: &mut Vec<u8>, mat: &[Matrix<'_>], op: u32, b: u32) {
    let (_, _, k, n, _, _) = shape_of(op);
    let k = k as usize;
    buf.clear();
    for group in (b..n).step_by(BANKS as usize) {
        let m = &mat[if op == QKV { group as usize / 24 } else { 0 }];
        let row = if op == QKV { group % 24 } else { group } as usize * 64;
        if op < ADAPT {
            let scale = if op == UP { 16 } else { 32 };
            let div = if op == UP { 2 } else { 1 };
            for col in (0..k).step_by(256) {
                for (src, d) in [(m.scale, scale), (m.data, div)] {
                    for r in row..row + 64 {
                        buf.extend_from_slice(&src[(r * k + col) / d..][..256 / d]);
                    }
                }
            }
        } else {
            let base = buf.len();
            buf.resize(base + 128 * k, 0);
            for (i, face) in buf[base..].as_chunks_mut::<512>().0.iter_mut().enumerate() {
                let start = (row + i % 4 * 16) * k + i / 4 * 16;
                for r in 0..16 {
                    let j = start + r * k;
                    for (p, &x) in m.data[j * 2..][..32].as_chunks::<2>().0.iter().enumerate() {
                        let offset = (p * 16 + r) * 2;
                        face[offset..offset + 2].copy_from_slice(
                            &half(f32::from_le_bytes([0, 0, x[0], x[1]])).to_le_bytes(),
                        );
                    }
                }
            }
        }
    }
}
fn launch(d: &mut Device, op: u32, count: u32) {
    let arg = count << 8 | op;
    let res = if op == POST || op == RMS {
        vision_tail(d, &[arg; 120])
    } else if op == LOCAL || op == FULL {
        vision_attn(d, &[arg; 120])
    } else {
        vision_tower(d, &[arg; 120])
    };
    res.unwrap_or_else(|e| panic!("vision launch op={op} count={count}: {e:?}"));
}

pub fn resident_eligible() -> bool {
    !cfg!(muse_draft_body8)
        && std::env::var_os("MUSE_BF16_KV").is_none()
        && std::env::var("MUSE_VISION_RESIDENT").as_deref() != Ok("0")
}

fn weight_ops() -> impl Iterator<Item = (usize, u32)> {
    (0..50)
        .flat_map(|l| (QKV..=DOWN).map(move |op| (l, op)))
        .chain((ADAPT..=PROJECT).map(|op| (50, op)))
}

type WeightStream = (
    std::sync::mpsc::Receiver<Vec<u8>>,
    std::sync::mpsc::SyncSender<Vec<u8>>,
);

fn weight_streams<'a>(scope: &'a thread::Scope<'a, '_>, s: &'a Store) -> Vec<WeightStream> {
    // One producer per bank. Keep enough lookahead for a full multi-layer batch.
    let depth = LAYERS_PER_BATCH * 4 + 2;
    let mut streams = vec![];
    for b in 0..BANKS {
        let (tx, rx) = sync_channel(depth);
        let (free, take) = sync_channel(depth + 1);
        for _ in 0..=depth {
            free.send(Vec::new()).unwrap();
        }
        streams.push((rx, free));

        scope.spawn(move || {
            for (l, op) in weight_ops() {
                let Ok(mut buf) = take.recv() else { return };
                pack_weights(&mut buf, &matrices(s, l, op), op, b);
                if tx.send(buf).is_err() {
                    return;
                }
            }
        });
    }

    streams
}

fn upload_weights(
    dma: &mut HostDma<'_>,
    streams: &[WeightStream],
    addr: u32,
    recv: &mut std::time::Duration,
    upload: &mut std::time::Duration,
) {
    for (b, (rx, free)) in streams.iter().enumerate() {
        let t = std::time::Instant::now();
        let buf = rx.recv().unwrap();
        *recv += t.elapsed();
        let t = std::time::Instant::now();
        upload_dma_checked(dma, bank(b as u32), addr, &buf);
        *upload += t.elapsed();
        let _ = free.send(buf);
    }
}

fn upload_table(dma: &mut HostDma<'_>, addr: u32) {
    let mut lut = Tables::new();
    lut.mx.extend(lut.nv);
    let data = bytes!(&lut.mx);
    assert_eq!(data.len(), TABLE_BYTES as usize);
    for b in 1..=BANKS {
        upload_dma_checked(dma, b, addr, data);
    }
}

/// Preload once per card, before serving the first image.
pub fn preload_device(card: &mut Card, s: &Store) {
    if !resident_eligible() || card.vision_resident {
        return;
    }
    let start = std::time::Instant::now();
    thread::scope(|scope| {
        let streams = weight_streams(scope, s);
        let mut dma = open_dma(&mut card.device);
        let mut recv = std::time::Duration::ZERO;
        let mut upload = std::time::Duration::ZERO;
        for (l, op) in weight_ops() {
            let addr = if op < ADAPT {
                res_layer_op_addr(l, op)
            } else {
                res_adapter_addr(op)
            };
            upload_weights(&mut dma, &streams, addr, &mut recv, &mut upload);
        }
        upload_table(&mut dma, RES_TABLE);
    });
    card.vision_resident = true;
    if std::env::var("MUSE_VISION_PROFILE").as_deref() == Ok("1") {
        eprintln!(
            "vision_preload total={:.1}ms",
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

/// Encode one preprocessed image. The shared FP32 patch embedder runs
/// on the host. Only the final normalized embeddings return from the card.
pub fn forward_device(
    card: &mut Card,
    s: &Store,
    pixels: &[f32],
    h: usize,
    w: usize,
    layout: PositionLayout,
) -> Vec<f32> {
    assert!(
        h > 0
            && w > 0
            && h.is_multiple_of(2)
            && w.is_multiple_of(2)
            && h.checked_mul(w).is_some_and(|n| n <= MAX as usize)
    );
    assert_eq!(pixels.len(), h * w * 1176);
    let profile = std::env::var("MUSE_VISION_PROFILE").as_deref() == Ok("1");
    let t0 = std::time::Instant::now();
    let resident = resident_eligible();
    let mut dur_upload_w = std::time::Duration::ZERO;
    if resident && !card.vision_resident {
        preload_device(card, s);
        dur_upload_w = t0.elapsed();
    }
    let d = &mut card.device;
    let (order, ranges) = windows(h, w);
    let n = order.len() as u32;
    let blocks = n.div_ceil(64);
    let cells = blocks.div_ceil(4);
    let x = patch_embedding(s, pixels, h, w, layout);
    let t_patch = t0.elapsed() - dur_upload_w;
    let mut table = ranges;
    table.resize(256, 0);
    {
        let mut dma = open_dma(d);
        let mut r = vec![0f32; ROWS as usize];
        let mut angles = vec![0f32; 64 * 96];
        for (i, idx) in order.chunks(64).enumerate() {
            let i = i as u32;
            r.fill(0.);
            angles.fill(0.);
            for (j, &p) in idx.iter().enumerate() {
                r[j * D..][..D].copy_from_slice(&x[p * D..][..D]);
                for a in 0..48 {
                    let pos = if a < 24 { p % w } else { p / w };
                    let (sin, cos) =
                        ((pos + 1) as f32 / 10000f32.powf((a % 24) as f32 / 24.)).sin_cos();
                    angles[j * 96 + a] = sin;
                    angles[j * 96 + a + 48] = cos;
                }
            }
            upload_dma_checked(&mut dma, bank(i), slab(R, i, ROWS * 4), bytes!(&r));
            upload_dma_checked(
                &mut dma,
                bank(i),
                slab(ANGLES, i, 64 * 384),
                bytes!(&angles),
            );
        }
        for b in 1..=BANKS {
            upload_dma_checked(&mut dma, b, PARAM + 90112, bytes!(&table));
        }
        if !resident {
            upload_table(&mut dma, TABLE);
        }
    }
    launch(d, 0, 0);
    let t_init = t0.elapsed() - dur_upload_w;
    let mut dur_recv = std::time::Duration::ZERO;
    let mut dur_expand = std::time::Duration::ZERO;
    let mut dur_gemm_tower = [std::time::Duration::ZERO; 4];
    let mut dur_gemm_adapt = std::time::Duration::ZERO;
    let mut dur_norm_upload = std::time::Duration::ZERO;
    let mut dur_norm_run = std::time::Duration::ZERO;
    let mut dur_rotate = std::time::Duration::ZERO;
    let mut dur_attn_local = std::time::Duration::ZERO;
    let mut dur_attn_full = std::time::Duration::ZERO;
    let mut dur_param = std::time::Duration::ZERO;
    let mut dur_rms = std::time::Duration::ZERO;
    let tower_addr = |l: usize, op: u32| {
        if resident {
            res_layer_op_addr(l, op)
        } else {
            COMPRESSED
                + (l % LAYERS_PER_BATCH) as u32 * layer_compressed_bytes()
                + op_offset_within_layer(op)
        }
    };
    thread::scope(|scope| {
        let streams = (!resident).then(|| weight_streams(scope, s));
        let mut norm = |d: &mut Device, name: &str, delta: Option<String>, op: u32| {
            let t = std::time::Instant::now();
            let mut data = bf(s.vision(&format!("{name}.weight")));
            data.extend(bf(s.vision(&format!("{name}.bias"))));
            if let Some(b) = delta {
                data.extend(bf(s.vision(&b)));
            }
            for b in 1..=BANKS {
                write_small(d, b, PARAM, bytes!(&data));
            }
            dur_norm_upload += t.elapsed();
            let t = std::time::Instant::now();
            launch(d, op, blocks);
            dur_norm_run += t.elapsed();
        };
        let mut run_tower_gemm = |d: &mut Device, l: usize, op: u32| {
            let t = std::time::Instant::now();
            launch(d, op + EXPAND, tower_addr(l, op) >> 8);
            dur_expand += t.elapsed();
            let t = std::time::Instant::now();
            launch(d, op, blocks);
            dur_gemm_tower[(op - QKV) as usize] += t.elapsed();
        };
        for batch_start in (0usize..50).step_by(LAYERS_PER_BATCH) {
            let batch_len = LAYERS_PER_BATCH.min(50 - batch_start);
            if let Some(streams) = &streams {
                let mut dma = open_dma(d);
                for l in batch_start..batch_start + batch_len {
                    for op in QKV..=DOWN {
                        upload_weights(
                            &mut dma,
                            streams,
                            tower_addr(l, op),
                            &mut dur_recv,
                            &mut dur_upload_w,
                        );
                    }
                }
            }
            for l in batch_start..batch_start + batch_len {
                let root = format!("model.vision_tower.layers.{l}");
                norm(
                    d,
                    &format!("{root}.norm1"),
                    l.checked_sub(1)
                        .map(|prev| format!("model.vision_tower.layers.{prev}.mlp.fc2.bias")),
                    if l == 0 { NORM } else { RESIDUAL },
                );
                let t = std::time::Instant::now();
                let mut data = vec![0.; (49152 - 24576) / 4];
                for (i, name) in names(l, QKV).iter().enumerate() {
                    data[i * D..][..D].copy_from_slice(&bf(s.vision(&format!("{name}.bias"))));
                }
                data.extend(bf(s.vision(&format!("{root}.mlp.fc1.bias"))));
                data.push(f32::from_le_bytes(
                    s.vision(&format!("{root}.mlp.fc1.weight_scale_2"))
                        .try_into()
                        .unwrap(),
                ));
                data.resize(data.len() + 15, 0.);
                for b in 1..=BANKS {
                    write_small(d, b, PARAM + 24576, bytes!(&data));
                }
                dur_param += t.elapsed();
                run_tower_gemm(d, l, QKV);
                let t = std::time::Instant::now();
                launch(d, ROTATE, blocks);
                dur_rotate += t.elapsed();
                let t = std::time::Instant::now();
                launch(d, if s.vision_full[l] { FULL } else { LOCAL }, n);
                if s.vision_full[l] {
                    dur_attn_full += t.elapsed();
                } else {
                    dur_attn_local += t.elapsed();
                }
                run_tower_gemm(d, l, OUT);
                norm(
                    d,
                    &format!("{root}.norm2"),
                    Some(format!("{root}.attn.proj.bias")),
                    RESIDUAL,
                );
                run_tower_gemm(d, l, UP);
                run_tower_gemm(d, l, DOWN);
            }
        }
        norm(
            d,
            "model.vision_tower.ln_post",
            Some("model.vision_tower.layers.49.mlp.fc2.bias".into()),
            POST,
        );
        for op in ADAPT..=PROJECT {
            if let Some(streams) = &streams {
                upload_weights(
                    &mut open_dma(d),
                    streams,
                    W,
                    &mut dur_recv,
                    &mut dur_upload_w,
                );
            }
            let t = std::time::Instant::now();
            launch(d, op, if resident { cells | RES_FLAG } else { cells });
            dur_gemm_adapt += t.elapsed();
        }
        let t = std::time::Instant::now();
        launch(d, RMS, cells);
        dur_rms += t.elapsed();
    });
    let t_body = t0.elapsed();
    let mut result = vec![0.; order.len() / 4 * H];
    let mut dma = open_dma(d);
    for (i, idx) in order.chunks(256).enumerate() {
        let i = i as u32;
        let addr = slab(R, i, 64 * 6656 * 4);
        for (j, part) in idx.chunks(128).enumerate() {
            let src = Dram::new(bank(i), addr + j as u32 * 32 * 6656 * 4, 32 * 6656 * 4).unwrap();
            unsafe {
                dma.download(src, 0, Noc::Zero).unwrap();
            }
            let buf = dma.buffer().unwrap();
            for (p, row) in part
                .as_chunks::<4>()
                .0
                .iter()
                .zip(buf.as_chunks::<{ H * 4 }>().0)
            {
                let r = p[0] / w / 2 * (w / 2) + p[0] % w / 2;
                for (out, &v) in result[r * H..][..H].iter_mut().zip(row.as_chunks::<4>().0) {
                    *out = f32::from_le_bytes(v);
                }
            }
        }
    }
    if profile {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.;
        eprintln!(
            "vision_profile {h}x{w} ({} tokens): total={:.1}ms patch={:.1} init_up={:.1} recv_wait={:.1} upload_w={:.1} expand={:.1} qkv={:.1} out={:.1} up={:.1} down={:.1} adapt={:.1} norm_up={:.1} norm_run={:.1} param_up={:.1} rotate={:.1} attn_local={:.1} attn_full={:.1} rms={:.1} download={:.1}",
            order.len() / 4,
            ms(t0.elapsed()),
            ms(t_patch),
            ms(t_init - t_patch),
            ms(dur_recv),
            ms(dur_upload_w),
            ms(dur_expand),
            ms(dur_gemm_tower[0]),
            ms(dur_gemm_tower[1]),
            ms(dur_gemm_tower[2]),
            ms(dur_gemm_tower[3]),
            ms(dur_gemm_adapt),
            ms(dur_norm_upload),
            ms(dur_norm_run),
            ms(dur_param),
            ms(dur_rotate),
            ms(dur_attn_local),
            ms(dur_attn_full),
            ms(dur_rms),
            ms(t0.elapsed() - t_body),
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_image_sizes() {
        for (name, image) in [
            ("vision_tower", vision_tower_image()),
            ("vision_attn", vision_attn_image()),
            ("vision_tail", vision_tail_image()),
        ] {
            let size = image.bytes().len();
            eprintln!("{name} {size:#x} bytes");
            assert!(size < 0xb000);
        }
    }

    #[test]
    fn window_order_and_merge() {
        for (h, w) in [
            (2, 2),
            (2, 8192),
            (8192, 2),
            (34, 38),
            (66, 70),
            (128, 128),
            (18, 38),
        ] {
            let (order, ranges) = windows(h, w);
            assert_eq!(ranges.len(), (h * w).div_ceil(64));
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..h * w));
            for cell in order.chunks_exact(4) {
                let i = cell[0];
                assert_eq!(cell, [i, i + 1, i + w, i + w + 1]);
                assert_eq!((i / w % 2, i % w % 2), (0, 0));
            }
            for (block, &range) in ranges.iter().enumerate() {
                let start = (range >> 16) as usize * 64;
                let end = start + (range & 65535) as usize;
                assert!((start..end).contains(&(block * 64)));
                let window = |i: usize| (i / w / 32, i % w / 32);
                assert!(
                    order[start..end]
                        .iter()
                        .all(|&p| window(p) == window(order[start]))
                );
                assert!(start == 0 || window(order[start - 1]) != window(order[start]));
                assert!(end == order.len() || window(order[end]) != window(order[start]));
            }
        }
    }
    #[test]
    fn face_permutation() {
        let mut seen = vec![false; ROWS as usize];
        for r in 0..64 {
            for c in 0..D as u32 {
                assert!(!std::mem::replace(&mut seen[face(r, c) as usize], true));
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }
    #[test]
    fn packed_pages() {
        for op in QKV..=PROJECT {
            let (_, _, k, n, _, _) = shape_of(op);
            let len = (if op == QKV { 24 } else { n } * 64 * k) as usize;
            let data = vec![
                1;
                match op {
                    UP => len / 2,
                    ADAPT..=PROJECT => len * 2,
                    _ => len,
                }
            ];
            let scale = vec![2; if op == UP { len / 16 } else { len / 32 }];
            let matrices: Vec<_> = (0..if op == QKV { 3 } else { 1 })
                .map(|_| Matrix {
                    data: &data,
                    scale: &scale,
                })
                .collect();
            for b in 0..BANKS {
                let mut buf = vec![];
                pack_weights(&mut buf, &matrices, op, b);
                let size = if op < ADAPT {
                    page(op) * (k / 256)
                } else {
                    128 * k
                };
                assert_eq!(buf.len() as u32, (n - b).div_ceil(BANKS) * size);
                if op < ADAPT {
                    for chunk in buf.chunks_exact(page(op) as usize) {
                        let (s, d) = chunk.split_at(if op == UP { 1024 } else { 512 });
                        assert!(s.iter().all(|&v| v == 2) && d.iter().all(|&v| v == 1));
                    }
                }
            }
        }
    }
}
