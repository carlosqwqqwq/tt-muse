//! Single-frame Muse Glimmer encoder and FP32 reference.
mod image;
use crate::schedule;
mod gpu;
mod layout;
use crate::{
    nvfp4::{fp4, fp8},
    safetensors::{H, Store},
};
pub use gpu::forward_device;
pub use image::{decode, preprocess};
pub const PATCH: usize = 200092;
const D: usize = 1536;
const HEAD: usize = 96;
fn parallel(y: &mut [f32], stride: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let count = y.len() / stride;
    let step = count.div_ceil(
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16),
    );
    std::thread::scope(|s| {
        for (i, part) in y.chunks_mut(step * stride).enumerate() {
            let f = &f;
            s.spawn(move || f(i * step, part));
        }
    });
}
fn bf(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|p| f32::from_le_bytes([0, 0, p[0], p[1]]))
        .collect()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0.; 16];
    for (x, y) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for i in 0..16 {
            sum[i] += x[i] * y[i];
        }
    }
    let end = a.len() / 16 * 16;
    sum.iter().sum::<f32>()
        + a[end..]
            .iter()
            .zip(&b[end..])
            .map(|(x, y)| x * y)
            .sum::<f32>()
}
fn gelu(x: f32) -> f32 {
    // Abramowitz-Stegun 7.1.26
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * z);
    let tail = t
        * (0.2548296 + t * (-0.28449672 + t * (1.4214138 + t * (-1.4531521 + t * 1.0614054))))
        * (-z * z).exp();
    x * 0.5 * (1. + (1. - tail).copysign(x))
}
fn linear(s: &Store, name: &str, x: &[f32], k: usize, act: bool) -> Vec<f32> {
    let get = |suffix: &str| s.vision(&format!("{name}.{suffix}"));
    let w = get("weight");
    let layer = name.contains(".layers.");
    let bias = if layer {
        bf(get("bias"))
    } else {
        vec![0.; w.len() / 2 / k]
    };
    let n = bias.len();
    let m = x.len() / k;
    assert_eq!(x.len(), m * k);
    let nv = name.ends_with("mlp.fc1");
    let scale = if nv {
        get("weight_scale")
    } else if layer {
        get("weight_scale_inv")
    } else {
        &[]
    };
    let global = if nv {
        f32::from_le_bytes(get("weight_scale_2").try_into().unwrap())
    } else {
        1.
    };
    let lut: [f32; 256] = std::array::from_fn(|i| fp8(i as u8));
    let mut columns = vec![0.; n * m];
    parallel(&mut columns, m, |start, part| {
        let mut row = vec![0.; k];
        for (r, out) in part.chunks_exact_mut(m).enumerate() {
            let i = r + start;
            if nv {
                for (j, d) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let block = i * k / 16 + j;
                    let a = lut[scale[block] as usize] * global;
                    for (p, &v) in d.as_chunks_mut::<2>().0.iter_mut().zip(&w[block * 8..]) {
                        p[0] = fp4(v) * a;
                        p[1] = fp4(v >> 4) * a;
                    }
                }
            } else if layer {
                for (j, d) in row.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let block = i * k / 32 + j;
                    let e = scale[block];
                    let a = if e == 0 {
                        f32::from_bits(1 << 22)
                    } else {
                        f32::from_bits((e as u32) << 23)
                    };
                    for (p, &v) in d.iter_mut().zip(&w[block * 32..]) {
                        *p = lut[v as usize] * a;
                    }
                }
            } else {
                for (p, v) in row.iter_mut().zip(w[i * k * 2..].as_chunks::<2>().0) {
                    *p = f32::from_le_bytes([0, 0, v[0], v[1]]);
                }
            }
            for (o, input) in out.iter_mut().zip(x.chunks_exact(k)) {
                let a = dot(input, &row) + bias[i];
                *o = if act { gelu(a) } else { a };
            }
        }
    });
    let mut y = vec![0.; m * n];
    parallel(&mut y, n, |start, part| {
        for (j, d) in part.chunks_exact_mut(n).enumerate() {
            for (p, c) in d.iter_mut().zip(columns.chunks_exact(m)) {
                *p = c[start + j];
            }
        }
    });
    y
}
fn norm(s: &Store, name: &str, x: &[f32]) -> Vec<f32> {
    let w = bf(s.vision(&format!("{name}.weight")));
    let b = bf(s.vision(&format!("{name}.bias")));
    let mut y = x.to_vec();
    for row in y.as_chunks_mut::<D>().0.iter_mut() {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() as f32 / D as f32;
        let var = row
            .iter()
            .map(|&v| ((v - mean) as f64).powi(2))
            .sum::<f64>() as f32
            / D as f32;
        let inv = (var + 1e-5).sqrt().recip();
        for (i, p) in row.iter_mut().enumerate() {
            *p = (*p - mean) * inv * w[i] + b[i];
        }
    }
    y
}
fn rotate(x: &mut [f32], angles: &[[(f32, f32); 48]]) {
    for (row, a) in x.as_chunks_mut::<D>().0.iter_mut().zip(angles) {
        for head in row.as_chunks_mut::<HEAD>().0.iter_mut() {
            for (i, &(s, c)) in a.iter().enumerate() {
                let (u, v) = (head[i], head[i + 48]);
                head[i] = u * c - v * s;
                head[i + 48] = v * c + u * s;
            }
        }
    }
}
// Keep raster order throughout. Restrict keys to the query's window, which
// is equivalent to applying and undoing the reference window permutation.
fn attention(q: &[f32], k: &[f32], v: &[f32], w: usize, full: bool) -> Vec<f32> {
    let n = q.len() / D;
    let mut y = vec![0.; q.len()];
    parallel(&mut y, HEAD, |start, part| {
        let mut scores = Vec::new();
        for (j, out) in part.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
            let pos = (start + j) / 16;
            let head = (start + j) % 16 * HEAD;
            let query = &q[pos * D + head..][..HEAD];
            let size = if full { w.max(n / w) } else { 32 };
            let top = pos / w / size * size;
            let left = pos % w / size * size;
            scores.clear();
            let mut max = f32::NEG_INFINITY;
            for r in top..(top + size).min(n / w) {
                for c in left..(left + size).min(w) {
                    let idx = (r * w + c) * D + head;
                    let a = dot(query, &k[idx..idx + HEAD]) / (HEAD as f32).sqrt();
                    max = max.max(a);
                    scores.push((idx, a));
                }
            }
            let mut z = 0.;
            for (_, a) in &mut scores {
                *a = (*a - max).exp();
                z += *a;
            }
            for &(idx, a) in &scores {
                let p = a / z;
                for (d, t) in out.iter_mut().zip(&v[idx..]) {
                    *d += p * t;
                }
            }
        }
    });
    y
}
#[derive(Clone, Copy)]
pub enum PositionLayout {
    /// Checkpoint use_ij_pos_encoding=true, as in vllm_muse_glimmer.py.
    Ij,
    /// modeling_muse_glimmer.py unconditionally swaps the grid dimensions.
    Swapped,
}
pub fn encode(s: &Store, path: &str) -> Result<Vec<f32>, String> {
    encode_pixels(s, preprocess(path)?)
}
pub fn encode_bytes(s: &Store, b: &[u8]) -> Result<Vec<f32>, String> {
    encode_pixels(s, image::process(image::decode_bytes(b)?)?)
}
pub fn encode_device(
    card: &mut crate::p150a::Card,
    s: &Store,
    path: &str,
) -> Result<Vec<f32>, String> {
    device_pixels(card, s, preprocess(path)?)
}
pub fn encode_bytes_device(
    card: &mut crate::p150a::Card,
    s: &Store,
    b: &[u8],
) -> Result<Vec<f32>, String> {
    device_pixels(card, s, image::process(image::decode_bytes(b)?)?)
}
fn device_pixels(
    card: &mut crate::p150a::Card,
    s: &Store,
    input: (Vec<f32>, usize, usize),
) -> Result<Vec<f32>, String> {
    if std::env::var("MUSE_VISION_CPU").as_deref() == Ok("1") {
        return encode_pixels(s, input);
    }
    let (pixels, h, w) = input;
    let layout = if s.vision_ij {
        PositionLayout::Ij
    } else {
        PositionLayout::Swapped
    };
    Ok(forward_device(card, s, &pixels, h, w, layout))
}
fn encode_pixels(s: &Store, (pixels, h, w): (Vec<f32>, usize, usize)) -> Result<Vec<f32>, String> {
    let layout = if s.vision_ij {
        PositionLayout::Ij
    } else {
        PositionLayout::Swapped
    };
    Ok(forward(s, &pixels, h, w, layout, |_, _| {}))
}
/// Optional intermediate callback for CPU parity checks.
pub fn forward(
    s: &Store,
    pixels: &[f32],
    h: usize,
    w: usize,
    layout: PositionLayout,
    mut trace: impl FnMut(usize, &[f32]),
) -> Vec<f32> {
    assert!(h > 0 && w > 0 && h.is_multiple_of(2) && w.is_multiple_of(2));
    assert_eq!(pixels.len(), h * w * 1176);
    let mut x = patch_embedding(s, pixels, h, w, layout);
    let angles: Vec<_> = (0..w * h)
        .map(|i| {
            std::array::from_fn(|j| {
                let p = if j < 24 { i % w } else { i / w };
                ((p + 1) as f32 / 10000f32.powf((j % 24) as f32 / 24.)).sin_cos()
            })
        })
        .collect();
    for l in 0..50 {
        let name = format!("model.vision_tower.layers.{l}");
        let a = norm(s, &format!("{name}.norm1"), &x);
        let project = |key: &str| linear(s, &format!("{name}.attn.{key}_proj"), &a, D, false);
        let mut q = project("q");
        let mut k = project("k");
        let v = project("v");
        rotate(&mut q, &angles);
        rotate(&mut k, &angles);
        let y = attention(&q, &k, &v, w, s.vision_full[l]);
        let y = linear(s, &format!("{name}.attn.proj"), &y, D, false);
        for (d, t) in x.iter_mut().zip(y) {
            *d += t;
        }
        let a = norm(s, &format!("{name}.norm2"), &x);
        let a = linear(s, &format!("{name}.mlp.fc1"), &a, D, true);
        let a = linear(s, &format!("{name}.mlp.fc2"), &a, 8960, false);
        for (d, t) in x.iter_mut().zip(a) {
            *d += t;
        }
        trace(l, &x);
    }
    let x = norm(s, "model.vision_tower.ln_post", &x);
    let mut y = Vec::with_capacity(x.len());
    for r in (0..h).step_by(2) {
        for c in (0..w).step_by(2) {
            for d in 0..D {
                for j in [0, 1, w, w + 1] {
                    y.push(x[(r * w + c + j) * D + d]);
                }
            }
        }
    }
    let y = linear(s, "model.vision_adapter.fc1", &y, 6144, true);
    let y = linear(s, "model.vision_adapter.fc2", &y, 4096, true);
    let mut y = linear(s, "model.vision_projection", &y, 4096, false);
    for row in y.as_chunks_mut::<H>().0.iter_mut() {
        let inv = (dot(row, row) / H as f32 + 1e-5).sqrt().recip();
        for p in row {
            *p *= inv;
        }
    }
    y
}

#[test]
fn windows_and_global() {
    let q = vec![0.; 34 * D];
    let mut v = q.clone();
    v[32 * D..].fill(17.);
    let local = attention(&q, &q, &v, 34, false);
    assert_eq!(local[0], 0.);
    assert_eq!(local[32 * D], 17.);
    let global = attention(&q, &q, &v, 34, true);
    assert!((global[0] - 1.).abs() < 1e-6);
}

#[test]
fn temporal_patch_dot_includes_tail() {
    let mut x = [0.; 1176];
    x[1175] = 3.;
    assert_eq!(dot(&x, &x), 9.);
}

fn patch_embedding(
    s: &Store,
    pixels: &[f32],
    h: usize,
    w: usize,
    layout: PositionLayout,
) -> Vec<f32> {
    let mut x = linear(
        s,
        "model.vision_tower.patch_embedder.patch_embedding",
        pixels,
        1176,
        false,
    );
    let table = bf(s.vision("model.vision_tower.patch_embedder.position_embedding_table.weight"));
    let (ph, pw) = match layout {
        PositionLayout::Ij => (h, w),
        PositionLayout::Swapped => (w, h),
    };
    for (i, row) in x.as_chunks_mut::<D>().0.iter_mut().enumerate() {
        let coord = |j: usize, n: usize| (j as f32 + 0.5) * 32. / n as f32 - 0.5;
        let (y, u) = (coord(i / pw, ph), coord(i % pw, pw));
        for r in [y.floor(), y.floor() + 1.] {
            for c in [u.floor(), u.floor() + 1.] {
                if (0.0..32.).contains(&r) && (0.0..32.).contains(&c) {
                    let a = (1. - (r - y).abs()) * (1. - (c - u).abs());
                    for (d, t) in row
                        .iter_mut()
                        .zip(&table[(r as usize * 32 + c as usize) * D..])
                    {
                        *d += a * t;
                    }
                }
            }
        }
    }
    norm(s, "model.vision_tower.ln_pre", &x)
}

#[cfg(test)]
#[path = "vision/tests.rs"]
mod tests;
