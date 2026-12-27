use crate::{
    nvfp4::{Matrix, lut},
    safetensors::Model,
};
use std::collections::VecDeque;
pub trait Backend {
    fn layer(&mut self, _l: usize) {}
    fn report(&mut self, _phase: &str, _tokens: usize, _secs: f32) {}
    fn attention(
        &mut self,
        cache: &mut Cache,
        layer: usize,
        (_, d): (usize, usize),
        q: &[f32],
        g: &[f32],
        kv: (Vec<f32>, Vec<f32>),
    ) -> Vec<f32> {
        if layer % 4 != 3 && cache.len() == 2048 {
            cache.pop_front();
        }

        cache.push_back(kv);
        attention(cache, q, g, d)
    }
    fn project(&mut self, kind: usize, m: &[Matrix<'_>], x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>>;
}
pub struct Cpu {
    table: Vec<f32>,
    packed: bool,
}
impl Cpu {
    pub fn new(packed: bool) -> Self {
        Self {
            table: lut(),
            packed,
        }
    }
    fn mv(&self, m: Matrix<'_>, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), m.cols);
        let mut out = vec![0.; m.rows()];
        let chunk = out.len().div_ceil(16);
        std::thread::scope(|s| {
            for (t, o) in out.chunks_mut(chunk).enumerate() {
                s.spawn(move || {
                    let mut buf = vec![0; m.stride()];
                    for (i, y) in o.iter_mut().enumerate() {
                        let r = t * chunk + i;
                        let mut lane = [0f32; 32];
                        if self.packed {
                            m.pack(r, &mut buf);
                            for (j, b) in
                                buf.as_chunks::<9>().0.iter().take(m.cols / 16).enumerate()
                            {
                                for l in 0..16 {
                                    let n = (b[l / 2] >> (l % 2 * 4)) & 15;
                                    lane[(j % 2) * 16 + l] +=
                                        x[j * 16 + l] * self.table[b[8] as usize * 16 + n as usize];
                                }
                            }
                            *y = lane.iter().sum::<f32>() * m.global;
                        } else {
                            for ((b, scale), a) in m.blocks(r).zip(x.as_chunks::<16>().0.iter()) {
                                let w = &self.table[(scale as usize) * 16..][..16];
                                for j in 0..8 {
                                    let v = b[j] as usize;
                                    lane[j * 2] += a[j * 2] * (w[v & 15] * m.global);
                                    lane[j * 2 + 1] += a[j * 2 + 1] * (w[v >> 4] * m.global);
                                }
                            }
                            *y = lane.iter().sum();
                        }
                    }
                });
            }
        });
        out
    }
}
impl Backend for Cpu {
    fn project(&mut self, _: usize, m: &[Matrix<'_>], x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        x.iter()
            .map(|row| m.iter().map(|&a| self.mv(a, row)).collect())
            .collect()
    }
}
fn norm(x: &mut [f32], weight: &[f32], offset: f32, eps: f32) {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip();
    for (i, a) in x.iter_mut().enumerate() {
        *a *= inv;
        if !weight.is_empty() {
            *a *= offset + weight[i]
        }
    }
}
fn heads(x: &mut [f32], d: usize, pos: usize, rope: bool, scale: f32) {
    for h in x.chunks_exact_mut(d) {
        norm(h, &[], 0., 1e-5);
        for a in h.iter_mut() {
            *a *= scale
        }
        if rope {
            for j in 0..d / 2 {
                let (s, c) = (pos as f32 / 500000f32.powf((2 * j) as f32 / d as f32)).sin_cos();
                let k = j + d / 2;
                (h[j], h[k]) = (h[j] * c - h[k] * s, h[k] * c + h[j] * s);
            }
        }
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub type Cache = VecDeque<(Vec<f32>, Vec<f32>)>;
fn attention(cache: &Cache, q: &[f32], gate: &[f32], d: usize) -> Vec<f32> {
    let mut y = vec![0.; q.len()];
    let group = q.len() / cache[0].0.len();
    for (h, a) in q.chunks_exact(d).enumerate() {
        let k = h / group * d;
        let mut scores: Vec<_> = cache
            .iter()
            .map(|(keys, _)| {
                a.iter().zip(&keys[k..]).map(|(v, w)| v * w).sum::<f32>() / (d as f32).sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for p in &mut scores {
            *p = (*p - max).exp()
        }
        let sum = scores.iter().sum::<f32>();
        for (p, (_, v)) in scores.iter().zip(cache) {
            for i in 0..d {
                y[h * d + i] += p / sum * v[k + i]
            }
        }
    }
    for (a, &g) in y.iter_mut().zip(gate) {
        *a *= sigmoid(g)
    }
    y
}
pub struct Decoder {
    kv: Vec<Cache>,
    d: usize,
    pos: usize,
}
impl Decoder {
    pub fn new(n: usize, d: usize) -> Self {
        Self {
            kv: vec![Cache::new(); n],
            d,
            pos: 0,
        }
    }
    pub fn step(
        &mut self,
        m: &Model<'_>,
        id: usize,
        b: &mut dyn Backend,
        logits: bool,
    ) -> Vec<f32> {
        self.batch(m, &[id], b, logits)
    }
    // Process up to 64 causal positions. Only the last position needs logits.
    pub fn batch(
        &mut self,
        m: &Model<'_>,
        ids: &[usize],
        b: &mut dyn Backend,
        logits: bool,
    ) -> Vec<f32> {
        self.batch_with_vision(m, ids, b, logits, &[])
    }
    pub fn batch_with_vision(
        &mut self,
        m: &Model<'_>,
        ids: &[usize],
        b: &mut dyn Backend,
        logits: bool,
        rows: &[(usize, &[f32])],
    ) -> Vec<f32> {
        assert!((1..=64).contains(&ids.len()));
        let mut xs: Vec<Vec<_>> = ids
            .iter()
            .map(|&id| {
                let mut x: Vec<_> = m.m[0].values(id).collect();
                norm(&mut x, &[], 0., 1e-5);
                x
            })
            .collect();
        for &(pos, row) in rows {
            if (self.pos..self.pos + ids.len()).contains(&pos) {
                let i = pos - self.pos;
                assert_eq!(ids[i], crate::vision::PATCH);
                xs[i].copy_from_slice(row);
            }
        }
        for (l, cache) in self.kv.iter_mut().enumerate() {
            b.layer(l);
            let w = &m.m[2 + l * 8..][..8];
            let n = &m.norms[4 * l..][..4];
            for sub in 0..2 {
                let mut a = xs.clone();
                for x in &mut a {
                    norm(x, &n[2 * sub], 1., 1e-5)
                }
                let mut mid = vec![];
                if sub == 0 {
                    for (i, part) in b.project(0, &w[..4], &a).into_iter().enumerate() {
                        let [mut q, mut k, v, g]: [_; 4] = part.try_into().unwrap();
                        let local = l % 4 != 3;
                        heads(&mut q, self.d, self.pos + i, local, 3.87);
                        heads(&mut k, self.d, self.pos + i, local, 1.);
                        mid.push(b.attention(cache, l, (self.pos + i, self.d), &q, &g, (k, v)));
                    }
                } else {
                    for part in b.project(2, &w[5..7], &a) {
                        let [mut gate, up]: [_; 2] = part.try_into().unwrap();
                        for (g, u) in gate.iter_mut().zip(up) {
                            *g = *g * sigmoid(*g) * u
                        }
                        mid.push(gate)
                    }
                }
                let p = 4 + 3 * sub;
                for (x, mut part) in xs.iter_mut().zip(b.project(1 + 2 * sub, &w[p..=p], &mid)) {
                    let mut y = part.pop().unwrap();
                    norm(&mut y, &n[2 * sub + 1], 1., 1e-8);
                    for (a, v) in x.iter_mut().zip(y) {
                        *a += v
                    }
                }
            }
        }
        self.pos += ids.len();
        let mut x = xs.pop().unwrap();
        if !logits {
            return x;
        }
        norm(&mut x, m.norms.last().unwrap(), 0., 1e-5);
        b.layer(52);
        let mut z = b.project(4, &m.m[1..2], &[x]).pop().unwrap().pop().unwrap();
        for v in &mut z {
            *v = 20. * (*v * 0.19611613 / 20.).tanh()
        }
        z
    }
}
pub fn compare(x: &[f32], y: &[f32]) -> (f32, f32) {
    assert_eq!(x.len(), y.len());
    let mut diff = 0f32;
    let mut sums = [0f32; 3];
    let mut correction = [0f32; 3];
    for (&v, &w) in x.iter().zip(y) {
        assert!(v.is_finite() && w.is_finite(), "{v} {w}");
        diff = diff.max((v - w).abs());
        for (i, value) in [v * v, w * w, v * w].into_iter().enumerate() {
            let term = value - correction[i];
            let next = sums[i] + term;
            correction[i] = (next - sums[i]) - term;
            sums[i] = next;
        }
    }
    let [a, b, c] = sums;
    (diff, (c / (a * b).sqrt()).clamp(-1., 1.))
}
#[test]
fn synthetic() {
    let bytes: Vec<_> = (0..512)
        .map(|i| ((i * 197 + i * i * 17 + 73) % 256) as u8)
        .collect();
    let mat = |r, k| Matrix {
        cols: k,
        data: &bytes[..r * k / 2],
        scales: &[56; 64][..r * k / 16],
        global: 0.031,
    };
    let mut m = vec![mat(32, 16), mat(32, 16)];
    for _ in 0..4 {
        m.extend([
            mat(32, 16),
            mat(16, 16),
            mat(16, 16),
            mat(32, 16),
            mat(16, 32),
            mat(32, 16),
            mat(32, 16),
            mat(16, 32),
        ])
    }
    let model = Model {
        m,
        norms: vec![vec![0.2; 16]; 17],
    };
    let (mut a, mut b) = (Decoder::new(4, 8), Decoder::new(4, 8));
    let single = Decoder::new(4, 8).batch(&model, &[1, 3, 9], &mut Cpu::new(false), true);
    for token in [1, 3, 9] {
        let x = a.step(&model, token, &mut Cpu::new(false), true);
        let y = b.step(&model, token, &mut Cpu::new(true), true);
        if token == 9 {
            assert_eq!(single, x)
        }
        let (d, c) = compare(&x, &y);
        assert!(d < 1e-4 && c > 0.99999, "{d} {c}");
    }
}

#[test]
fn norm_weights_and_rope() {
    let mut a = [3., 4.];
    let mut b = a;
    norm(&mut a, &[0., 1.], 1., 1e-5);
    norm(&mut b, &[0., 1.], 0., 1e-5);
    assert_eq!(b[0], 0.);
    assert_eq!(a[1], b[1] * 2.);
    let mut x = [1., 0., 0., 0.];
    let mut y = x;
    heads(&mut x, 4, 1, true, 3.87);
    heads(&mut y, 4, 1, false, 3.87);
    assert_eq!(x[1], 0.);
    assert_eq!(y[2], 0.);
    assert!((x[2] / y[0] - 1f32.sin()).abs() < 1e-6);
    assert!((x[0] / y[0] - 1f32.cos()).abs() < 1e-6);
}

#[test]
fn banked_attention() {
    let d = 128;
    let len = 289;
    let wave = |i: usize| ((i * 43 % 157) as f32 - 78.) / 64.;
    let q: Vec<_> = (0..4096).map(wave).collect();
    let g: Vec<_> = (0..4096).map(|i| wave(i + 7)).collect();
    let cache: Cache = (0..len)
        .map(|i| {
            (
                (0..256).map(|j| wave(i * 256 + j)).collect(),
                (0..256).map(|j| wave(i * 331 + j)).collect(),
            )
        })
        .collect();
    let reference = attention(&cache, &q, &g, d);
    let mut banks = vec![vec![]; 8];
    for (i, (k, _)) in cache.iter().enumerate() {
        for h in 0..32 {
            let score = (0..128)
                .map(|j| q[h * 128 + j] * k[(h / 16) * 128 + j])
                .sum::<f32>();
            banks[i / 32 % 8].push(score / 128f32.sqrt());
        }
    }
    crate::p150a::normalize_heads(&mut banks);
    let mut y = vec![0.; 4096];
    for (i, (_, v)) in cache.iter().enumerate() {
        for h in 0..32 {
            let p = banks[i / 32 % 8][(i / 256 * 32 + i % 32) * 32 + h];
            for j in 0..128 {
                y[h * 128 + j] += p * v[(h / 16) * 128 + j]
            }
        }
    }
    for (x, g) in y.iter_mut().zip(g) {
        *x /= 1. + (-g).exp()
    }
    assert!(compare(&reference, &y).0 < 1e-5)
}
