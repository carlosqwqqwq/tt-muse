//! Single-frame Muse Glimmer encoder and FP32 reference.
mod image;
use crate::schedule;
mod gpu;
mod layout;
use crate::{
    nvfp4::{fp4, fp8},
    safetensors::{H, Store},
};
pub use gpu::{forward_device, preload_device};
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
    let t0 = std::time::Instant::now();
    let img = image::decode_bytes(b)?;
    let t_dec = t0.elapsed();
    let input = image::process(img)?;
    let t_proc = t0.elapsed() - t_dec;
    if std::env::var("MUSE_VISION_PROFILE").as_deref() == Ok("1") {
        eprintln!(
            "vision_host decode={:.1}ms resize={:.1}ms grid={}x{}",
            t_dec.as_secs_f64() * 1000.,
            t_proc.as_secs_f64() * 1000.,
            input.1,
            input.2
        );
    }
    device_pixels(card, s, input)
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // Four patch rows and four weight rows.
unsafe fn patch_tile_4x4_avx2(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
) -> [[f32; 4]; 4] {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c32 = _mm256_setzero_ps();
    let mut c33 = _mm256_setzero_ps();
    let mut k = 0;
    while k < x0.len() {
        unsafe {
            let xv0 = _mm256_loadu_ps(x0.as_ptr().add(k));
            let xv1 = _mm256_loadu_ps(x1.as_ptr().add(k));
            let xv2 = _mm256_loadu_ps(x2.as_ptr().add(k));
            let xv3 = _mm256_loadu_ps(x3.as_ptr().add(k));
            let wv0 = _mm256_loadu_ps(w0.as_ptr().add(k));
            let wv1 = _mm256_loadu_ps(w1.as_ptr().add(k));
            let wv2 = _mm256_loadu_ps(w2.as_ptr().add(k));
            let wv3 = _mm256_loadu_ps(w3.as_ptr().add(k));
            c00 = _mm256_fmadd_ps(xv0, wv0, c00);
            c01 = _mm256_fmadd_ps(xv0, wv1, c01);
            c02 = _mm256_fmadd_ps(xv0, wv2, c02);
            c03 = _mm256_fmadd_ps(xv0, wv3, c03);
            c10 = _mm256_fmadd_ps(xv1, wv0, c10);
            c11 = _mm256_fmadd_ps(xv1, wv1, c11);
            c12 = _mm256_fmadd_ps(xv1, wv2, c12);
            c13 = _mm256_fmadd_ps(xv1, wv3, c13);
            c20 = _mm256_fmadd_ps(xv2, wv0, c20);
            c21 = _mm256_fmadd_ps(xv2, wv1, c21);
            c22 = _mm256_fmadd_ps(xv2, wv2, c22);
            c23 = _mm256_fmadd_ps(xv2, wv3, c23);
            c30 = _mm256_fmadd_ps(xv3, wv0, c30);
            c31 = _mm256_fmadd_ps(xv3, wv1, c31);
            c32 = _mm256_fmadd_ps(xv3, wv2, c32);
            c33 = _mm256_fmadd_ps(xv3, wv3, c33);
        }
        k += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    };
    [
        [hsum(c00), hsum(c01), hsum(c02), hsum(c03)],
        [hsum(c10), hsum(c11), hsum(c12), hsum(c13)],
        [hsum(c20), hsum(c21), hsum(c22), hsum(c23)],
        [hsum(c30), hsum(c31), hsum(c32), hsum(c33)],
    ]
}

// Cache-blocked FP32 GEMM for patch_embedding ([M, 1176] x [1536, 1176]^T).
// Parallelizes across patches and uses an AVX2+FMA 4x4 microkernel on x86_64.
fn patch_linear(s: &Store, pixels: &[f32]) -> Vec<f32> {
    const K: usize = 1176;
    const N: usize = D;
    let raw = s.vision("model.vision_tower.patch_embedder.patch_embedding.weight");
    assert_eq!(raw.len(), N * K * 2);
    let m = pixels.len() / K;
    assert_eq!(pixels.len(), m * K);

    let mut w = vec![0f32; N * K];
    parallel(&mut w, K, |start, part| {
        for (dr, dst) in part.as_chunks_mut::<K>().0.iter_mut().enumerate() {
            let src = &raw[(start + dr) * K * 2..][..K * 2];
            for (o, p) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = f32::from_le_bytes([0, 0, p[0], p[1]]);
            }
        }
    });

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let mut y = vec![0f32; m * N];
    parallel(&mut y, N, |start, part| {
        let rows = part.len() / N;
        // Tile output channels in 64-column strips (64 * 1176 * 4B = 301 KiB)
        // so weights stay resident in each core's 512 KiB L2 cache.
        for c0 in (0..N).step_by(64) {
            let c1 = (c0 + 64).min(N);
            let mut r = 0;
            while r + 4 <= rows {
                let x0 = &pixels[(start + r) * K..][..K];
                let x1 = &pixels[(start + r + 1) * K..][..K];
                let x2 = &pixels[(start + r + 2) * K..][..K];
                let x3 = &pixels[(start + r + 3) * K..][..K];
                let (o0, rest) = part[r * N..].split_at_mut(N);
                let (o1, rest) = rest.split_at_mut(N);
                let (o2, rest) = rest.split_at_mut(N);
                let o3 = &mut rest[..N];
                for c in (c0..c1).step_by(4) {
                    let w0 = &w[c * K..][..K];
                    let w1 = &w[(c + 1) * K..][..K];
                    let w2 = &w[(c + 2) * K..][..K];
                    let w3 = &w[(c + 3) * K..][..K];
                    #[cfg(target_arch = "x86_64")]
                    let a = if use_avx2 {
                        unsafe { patch_tile_4x4_avx2(x0, x1, x2, x3, w0, w1, w2, w3) }
                    } else {
                        let mut a = [[0f32; 4]; 4];
                        for k in 0..K {
                            let xv = [x0[k], x1[k], x2[k], x3[k]];
                            let wv = [w0[k], w1[k], w2[k], w3[k]];
                            for i in 0..4 {
                                for j in 0..4 {
                                    a[i][j] += xv[i] * wv[j];
                                }
                            }
                        }
                        a
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let a = {
                        let mut a = [[0f32; 4]; 4];
                        for k in 0..K {
                            let xv = [x0[k], x1[k], x2[k], x3[k]];
                            let wv = [w0[k], w1[k], w2[k], w3[k]];
                            for i in 0..4 {
                                for j in 0..4 {
                                    a[i][j] += xv[i] * wv[j];
                                }
                            }
                        }
                        a
                    };
                    o0[c..c + 4].copy_from_slice(&a[0]);
                    o1[c..c + 4].copy_from_slice(&a[1]);
                    o2[c..c + 4].copy_from_slice(&a[2]);
                    o3[c..c + 4].copy_from_slice(&a[3]);
                }
                r += 4;
            }
            while r < rows {
                let x0 = &pixels[(start + r) * K..][..K];
                let o0 = &mut part[r * N..][..N];
                for c in c0..c1 {
                    o0[c] = dot(x0, &w[c * K..][..K]);
                }
                r += 1;
            }
        }
    });
    y
}

fn patch_embedding(
    s: &Store,
    pixels: &[f32],
    h: usize,
    w: usize,
    layout: PositionLayout,
) -> Vec<f32> {
    let mut x = patch_linear(s, pixels);
    let table = bf(s.vision("model.vision_tower.patch_embedder.position_embedding_table.weight"));
    let (ph, pw) = match layout {
        PositionLayout::Ij => (h, w),
        PositionLayout::Swapped => (w, h),
    };
    let ln_w = bf(s.vision("model.vision_tower.ln_pre.weight"));
    let ln_b = bf(s.vision("model.vision_tower.ln_pre.bias"));
    parallel(&mut x, D, |start, part| {
        for (dr, row) in part.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            let i = start + dr;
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
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() as f32 / D as f32;
            let var = row
                .iter()
                .map(|&v| ((v - mean) as f64).powi(2))
                .sum::<f64>() as f32
                / D as f32;
            let inv = (var + 1e-5).sqrt().recip();
            for (k, p) in row.iter_mut().enumerate() {
                *p = (*p - mean) * inv * ln_w[k] + ln_b[k];
            }
        }
    });
    x
}

#[cfg(test)]
#[path = "vision/tests.rs"]
mod tests;
