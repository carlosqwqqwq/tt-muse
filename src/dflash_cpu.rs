//! FP32 reference for the quantized DFlash-2 checkpoint. Dense copies here
//! are host-only, for reuse by the CPU BLAS reference.
use crate::{
    dflash::*,
    json::J,
    nvfp4::Matrix,
    safetensors::{H, Model, V},
};
use std::{collections::HashMap, path::Path};

#[cfg(test)]
#[link(name = "libblas.so.3", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn cblas_sgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}
#[cfg(not(test))]
fn project(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    x.chunks_exact(k)
        .flat_map(|row| {
            w.chunks_exact(k)
                .map(move |col| row.iter().zip(col).map(|(a, b)| a * b).sum())
        })
        .collect()
}
#[cfg(test)]
fn project(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    assert!(x.len().is_multiple_of(k) && w.len().is_multiple_of(k));
    let m = i32::try_from(x.len() / k).unwrap();
    let n = i32::try_from(w.len() / k).unwrap();
    let k = i32::try_from(k).unwrap();
    let mut y = vec![0.; m as usize * n as usize];
    // Row-major X @ W.T. Dimensions above cover both input slices and output.
    if m > 0 {
        unsafe {
            cblas_sgemm(
                101,
                111,
                112,
                m,
                n,
                k,
                1.,
                x.as_ptr(),
                k,
                w.as_ptr(),
                k,
                0.,
                y.as_mut_ptr(),
                n,
            )
        }
    }
    y
}
fn dense(m: Matrix<'_>) -> Vec<f32> {
    let mut w = vec![0.; m.cols * m.rows()];
    let lut = crate::nvfp4::lut();
    std::thread::scope(|scope| {
        let chunk = m.rows().div_ceil(8) * m.cols;
        for (i, part) in w.chunks_mut(chunk).enumerate() {
            let lut = &lut;
            scope.spawn(move || {
                for (j, out) in part.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let b = i * chunk / 16 + j;
                    let t = &lut[m.scales[b] as usize * 16..][..16];
                    for (dst, &byte) in out
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(&m.data[b * 8..][..8])
                    {
                        dst[0] = t[(byte & 15) as usize] * m.global;
                        dst[1] = t[(byte >> 4) as usize] * m.global;
                    }
                }
            });
        }
    });
    w
}
fn norm(x: &mut [f32], w: &[f32]) {
    for r in x.chunks_exact_mut(w.len()) {
        let s = (r.iter().map(|v| v * v).sum::<f32>() / w.len() as f32 + 1e-5)
            .sqrt()
            .recip();
        for (v, g) in r.iter_mut().zip(w) {
            *v *= s * g;
        }
    }
}
fn rope(x: &mut [f32], heads: usize, pos: usize, w: &[f32]) {
    norm(x, w);
    for (i, h) in x.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        for j in 0..64 {
            let (s, c) = ((pos + i / heads) as f32 / 500000f32.powf(j as f32 / 64.)).sin_cos();
            (h[j], h[j + 64]) = (h[j] * c - h[j + 64] * s, h[j + 64] * c + h[j] * s);
        }
    }
}
fn conv(x: &[f32], dynamic: &[f32], base: &[f32], pass: usize) -> Vec<f32> {
    let g = H / 16;
    (0..x.len())
        .map(|i| {
            let d = (i / H * 4 + pass * 2) * g + (i % H) / 16;
            let w = pass * 2 * H + i % H;
            let mut y = x[i] * (base[w] + dynamic[d]);
            if i >= H {
                y += x[i - H] * (base[w + H] + dynamic[d + g]);
            }
            y
        })
        .collect()
}
#[derive(Default, Clone)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}
#[derive(Default, Clone)]
pub struct Context {
    layers: [Cache; 5],
    pub(crate) on_card: Option<bool>,
    #[cfg(test)]
    output: Vec<f32>,
    pub(crate) pos: usize,
    pub(crate) resident_rows: usize,
    pub(crate) short_head: bool,
}
impl Context {
    pub(crate) fn host_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| (l.k.len() + l.v.len()) * size_of::<f32>())
            .sum()
    }
}
use crate::dflash_hw::{Projection, prepare};
pub struct Assistant {
    banks: [Vec<u8>; 8],
    conv_banks: [Vec<u8>; 8],
    panels: HashMap<String, Projection>,
    weights: HashMap<String, Vec<f32>>,
    pred: Vec<u8>,
    succ: Vec<u8>,
}
// Seed the same bank-striped, face-major BF16 buffer as tree_commit.
// Each transfer covers one 64-row slice. Unused rows are never consumed.
fn stage_history(d: &mut tt_bare::Device, taps: &[f32]) {
    let mut page = [0u16; 64 * 512];
    for part in 0..65 {
        for (row, token) in taps.as_chunks::<{ 5 * H }>().0.iter().enumerate() {
            let start = part * 512;
            for (face, src) in token[start..start + 512]
                .as_chunks::<16>()
                .0
                .iter()
                .enumerate()
            {
                let dst = &mut page[(face * 64 + row) * 16..][..16];
                for (out, x) in dst.iter_mut().zip(src) {
                    let bits = x.to_bits();
                    *out = (bits.wrapping_add(32767 + ((bits >> 16) & 1)) >> 16) as u16;
                }
            }
        }
        unsafe {
            let bytes = std::slice::from_raw_parts(page.as_ptr().cast::<u8>(), 65536);
            d.write_memory(
                tt_bare::Memory::Gddr(part % 13 % 8),
                crate::dflash_resident::PENDING as usize + part * 65536,
                bytes,
            )
            .unwrap();
        }
    }
}
fn upload(d: &mut tt_bare::Device, addr: u32, values: &[f32]) {
    for (i, chunk) in values.chunks(1 << 18).enumerate() {
        // Borrow the initialized f32 representation for the synchronous
        // transfer. Large tap histories previously allocated per MiB.
        #[cfg(target_endian = "little")]
        let bytes = unsafe {
            std::slice::from_raw_parts(chunk.as_ptr().cast::<u8>(), std::mem::size_of_val(chunk))
        };
        #[cfg(target_endian = "big")]
        let bytes = &chunk
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        unsafe {
            d.write_memory(tt_bare::Memory::Gddr(0), addr as usize + (i << 20), bytes)
                .unwrap();
        }
    }
}
impl Assistant {
    pub fn open(dir: &Path, m: &Model<'_>, device: bool) -> Self {
        let mut banks = Default::default();
        let mut panels = HashMap::new();
        let raw = std::fs::read(dir.join("model.safetensors")).unwrap();
        let n = usize::from_le_bytes(raw[..8].try_into().unwrap());
        let header = J::parse(std::str::from_utf8(&raw[8..8 + n]).unwrap());
        let tensors = header.obj();
        assert_eq!(tensors.len(), 153);
        let get = |name: &str, ty: &str, shape: &[usize]| {
            let t = &tensors[name];
            assert_eq!(t["dtype"].s(), ty);
            assert_eq!(t["shape"].arr().iter().map(J::n).collect::<Vec<_>>(), shape);
            let offsets = t["data_offsets"].arr();
            let data = &raw[8 + n + offsets[0].n()..8 + n + offsets[1].n()];
            assert_eq!(
                data.len(),
                shape.iter().product::<usize>()
                    * match ty {
                        "BF16" => 2,
                        "F32" => 4,
                        _ => 1,
                    }
            );
            data
        };
        let mut weights = HashMap::new();
        let mut add = |name: &str, r: usize, k: usize| {
            let mat = Matrix {
                cols: k,
                data: get(&format!("{name}.weight"), "U8", &[r, k / 2]),
                scales: get(&format!("{name}.weight_scale"), "F8_E4M3", &[r, k / 16]),
                global: f32::from_le_bytes(
                    get(&format!("{name}.weight_scale_2"), "F32", &[])
                        .try_into()
                        .unwrap(),
                ),
            };
            assert!(mat.global.is_finite() && mat.global > 0.);
            if device {
                panels.insert(name.to_owned(), Projection::pack(mat, &mut banks));
            } else {
                weights.insert(name.to_owned(), dense(mat));
            }
        };
        add("fc", H, H * 5);
        for i in 0..5 {
            for (name, r, k) in [
                ("self_attn.q_proj", 4096, H),
                ("self_attn.k_proj", 1024, H),
                ("self_attn.v_proj", 1024, H),
                ("self_attn.o_proj", H, 4096),
                ("mlp.up_proj", 19968, H),
                ("mlp.gate_proj", 19968, H),
                ("mlp.down_proj", H, 19968),
            ] {
                add(&format!("layers.{i}.{name}"), r, k);
            }
        }
        let mut bf = |name: &str, shape: &[usize]| {
            weights.insert(
                name.to_owned(),
                get(name, "BF16", shape)
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
                    .collect(),
            );
        };
        for name in ["norm.weight", "hidden_norm.weight"] {
            bf(name, &[H]);
        }
        bf("candidate_selector.hidden_projection.weight", &[R, H]);
        for i in 0..5 {
            for name in ["input_layernorm", "post_attention_layernorm"] {
                bf(&format!("layers.{i}.{name}.weight"), &[H]);
            }
            for name in ["q_norm", "k_norm"] {
                bf(&format!("layers.{i}.self_attn.{name}.weight"), &[128]);
            }
            for name in ["attention_conv", "mlp_conv"] {
                bf(&format!("layers.{i}.{name}.base_kernel"), &[2, 2, H]);
                bf(
                    &format!("layers.{i}.{name}.kernel_projection.weight"),
                    &[H / 4, H],
                );
            }
        }
        if device {
            if crate::dflash_hw::native_head() {
                Projection::pack(m.m[1], &mut banks);
            }
            panels.insert("head".into(), Projection::head(m.m[1]));
        } else {
            weights.insert("head".into(), dense(m.m[1]));
        }
        let mut conv_banks = Default::default();
        if device {
            for i in 0..10 {
                let name = if i % 2 == 0 {
                    "attention_conv"
                } else {
                    "mlp_conv"
                };
                let key = format!("layers.{}.{name}.kernel_projection.weight", i / 2);
                crate::dflash_hw::pack_conv(&mut conv_banks, i, &weights[&key]);
                if std::env::var_os("MUSE_DFLASH_CHECK").is_none() {
                    weights.remove(&key);
                }
            }
        }
        if device {
            crate::dflash_hw::pack_conv(
                &mut conv_banks,
                10,
                &weights["candidate_selector.hidden_projection.weight"],
            );
        }
        Self {
            banks,
            conv_banks,
            panels,
            weights,
            pred: get("candidate_selector.predecessor_codebook", "BF16", &[V, R]).to_vec(),
            succ: get("candidate_selector.successor_codebook", "BF16", &[V, R]).to_vec(),
        }
    }
    pub fn limited_table(
        &self,
        d: &Draft,
        anchor: usize,
        temp: f64,
        depth: usize,
        linear: bool,
    ) -> Table {
        d.limited(anchor, temp, &self.pred, &self.succ, depth, linear)
    }
    #[cfg(test)]
    pub fn table(&self, d: &Draft, anchor: usize, temp: f64) -> Table {
        d.transitions(anchor, temp, &self.pred, &self.succ)
    }
    pub(crate) fn attach(&mut self, d: &mut tt_bare::Device, m: &Model<'_>) {
        if !self.banks[0].is_empty() {
            self.upload_params(d, m);
            prepare(d, &mut self.banks, &mut self.conv_banks);
        }
    }
    fn upload_params(&self, d: &mut tt_bare::Device, m: &Model<'_>) {
        use crate::dflash_resident as dev;
        let mut params = vec![self.panels["fc"].scale];
        for l in 0..5 {
            for name in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.up_proj",
                "mlp.gate_proj",
                "mlp.down_proj",
            ] {
                params.push(self.panels[&format!("layers.{l}.{name}")].scale);
            }
        }
        params.resize(128, 0.);
        for name in ["hidden_norm.weight", "norm.weight"] {
            params.extend_from_slice(&self.weights[name]);
        }
        for l in 0..5 {
            for name in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "attention_conv.base_kernel",
                "mlp_conv.base_kernel",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                params.extend_from_slice(&self.weights[&format!("layers.{l}.{name}")]);
            }
        }
        assert_eq!(params.len() * 4, (dev::MASK - dev::PARAM) as usize);
        upload(d, dev::PARAM, &params);
        // Mirror just the assistant convolution stripes consumed by the
        // six nonzero worker banks. The first stripe stays on bank zero.
        for layer in 0..5 {
            for row in 2..10 {
                let base = 512 + 2 * dev::ROW + layer * dev::LAYER + row * dev::ROW;
                for bank in 1..7 {
                    let offset = bank * 4096;
                    let start = (base + offset) as usize / 4;
                    let n = (dev::ROW - offset).min(4096) as usize / 4;
                    let bytes: Vec<_> = params[start..start + n]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    unsafe {
                        d.write_memory(
                            tt_bare::Memory::Gddr(bank as usize),
                            (dev::PARAM + base + offset) as usize,
                            &bytes,
                        )
                        .unwrap();
                    }
                }
            }
        }
        upload(d, dev::MASK, &m.m[0].values(201818).collect::<Vec<_>>());
    }
    fn seed(d: &mut tt_bare::Device, ctx: &mut Context, rows: usize, packed: bool) {
        let arg = crate::dflash_hw::draft_flags()
            | ctx.pos as u32
            | (rows as u32) << 20
            | 1 << 30
            | (packed as u32) << 31;
        crate::perfetto::launch(
            d,
            "dflash_resident",
            |d| {
                (if arg & (1 << 29) != 0 {
                    crate::kernels::dflash_resident
                } else {
                    crate::kernels::dflash_nv
                })(d, &[arg; 120])
                .unwrap()
            },
            |d| {
                (if arg & (1 << 29) != 0 {
                    crate::kernels::dflash_resident_trace
                } else {
                    crate::kernels::dflash_nv_trace
                })(d, &[arg; 120])
                .unwrap()
            },
        );
        ctx.pos += rows;
    }

    // Narrow prefill trace plane 53 aliases PENDING on bank zero. Consume it
    // before any prefill launch, even when the suffix is only a few rows.
    pub(crate) fn flush_staged(d: &mut tt_bare::Device, ctx: &mut Context, taps: &mut Vec<f32>) {
        let rows = std::mem::take(&mut ctx.resident_rows);
        if rows == 0 {
            return;
        }
        if ctx.on_card == Some(true) {
            Self::seed(d, ctx, rows, true);
            return;
        }
        // Invert stage_history for the host attention fallback. The values
        // were already rounded to BF16 by commit, so conversion is exact.
        let mut history = vec![0.; rows * 5 * H];
        let mut page = vec![0u8; 65536];
        for part in 0..65 {
            let addr = crate::dflash_resident::PENDING as usize + part * 65536;
            unsafe {
                d.read_memory(tt_bare::Memory::Gddr(part % 13 % 8), addr, &mut page)
                    .unwrap();
            }
            for (row, token) in history
                .as_chunks_mut::<{ 5 * H }>()
                .0
                .iter_mut()
                .enumerate()
            {
                for (i, v) in token[part * 512..][..512].iter_mut().enumerate() {
                    let off = ((i / 16 * 64 + row) * 16 + i % 16) * 2;
                    *v = f32::from_le_bytes([0, 0, page[off], page[off + 1]]);
                }
            }
        }
        history.append(taps);
        *taps = history;
    }
    // PENDING also backs stage_history, so consume committed rows first.
    pub(crate) fn seed_history(d: &mut tt_bare::Device, ctx: &mut Context, taps: &[f32]) -> usize {
        if !taps.is_empty() && ctx.resident_rows != 0 {
            let rows = std::mem::take(&mut ctx.resident_rows);
            Self::seed(d, ctx, rows, true);
        }
        let total = taps.len();
        let mut taps = taps;
        // Context K/V is independent of the masked block. Seed long prefixes
        // in chunks without running the assistant MLP for historical tokens.
        while taps.len() > 48 * 5 * H {
            // Seed-only launches have no speculative rows. The six-bit
            // count permits 63 rows. Leave at least one for the final
            // launch, where the 16 speculative rows share the same tile.
            let rows = if crate::dflash_hw::native() {
                (taps.len() / (5 * H) - 1).min(63)
            } else {
                48
            };
            let (chunk, rest) = taps.split_at(rows * 5 * H);
            let packed = cfg!(target_endian = "little") && crate::dflash_hw::native();
            if packed {
                stage_history(d, chunk);
            } else {
                upload(d, crate::verify_tree::TREE_TAPS, chunk);
            }
            Self::seed(d, ctx, rows, packed);
            taps = rest;
        }
        total - taps.len()
    }
    pub(crate) fn seed_tail(d: &mut tt_bare::Device, ctx: &mut Context, taps: &mut Vec<f32>) {
        if !taps.is_empty() {
            let rows = taps.len() / (5 * H);
            assert!((1..=48).contains(&rows));
            upload(d, crate::verify_tree::TREE_TAPS, taps);
            Self::seed(d, ctx, rows, false);
            taps.clear();
        }
    }
    fn resident(
        &self,
        d: &mut tt_bare::Device,
        m: &Model<'_>,
        ctx: &mut Context,
        taps: &[f32],
        anchor: usize,
    ) -> Draft {
        use crate::dflash_resident as dev;
        let times = std::time::Instant::now();
        let taps = &taps[Self::seed_history(d, ctx, taps)..];
        let staged = std::mem::take(&mut ctx.resident_rows);
        let added = if staged == 0 {
            upload(d, crate::verify_tree::TREE_TAPS, taps);
            taps.len() / (5 * H)
        } else {
            assert!(taps.is_empty());
            staged
        };
        assert!((1..=48).contains(&added));
        upload(
            d,
            dev::MASK + dev::ROW,
            &m.m[0].values(anchor).collect::<Vec<_>>(),
        );
        let arg = crate::dflash_hw::draft_flags()
            | ctx.pos as u32
            | (added as u32) << 20
            | ((staged != 0) as u32) << 31
            | ((ctx.short_head && std::env::var_os("MUSE_DFLASH_BLOCK8").is_some()) as u32) << 26;
        let before = times.elapsed();
        let phases = crate::perfetto::launch(
            d,
            "dflash_resident",
            |d| {
                (if arg & (1 << 29) != 0 {
                    crate::kernels::dflash_resident
                } else {
                    crate::kernels::dflash_nv
                })(d, &[arg; 120])
                .unwrap()
            },
            |d| {
                (if arg & (1 << 29) != 0 {
                    crate::kernels::dflash_resident_trace
                } else {
                    crate::kernels::dflash_nv_trace
                })(d, &[arg; 120])
                .unwrap()
            },
        );
        let after = times.elapsed();
        ctx.pos += added;
        #[cfg(test)]
        if std::env::var_os("D3_MODES").is_none() {
            let mut bytes = vec![0; 16 * H * 4];
            unsafe {
                d.read_memory(tt_bare::Memory::Gddr(0), dev::OUT as usize, &mut bytes)
                    .unwrap();
            }
            ctx.output = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
        }
        let mut buf = vec![0; 4 * 4096];
        unsafe {
            d.read_memory(
                tt_bare::Memory::Gddr(0),
                crate::dflash_projection::Y as usize,
                &mut buf,
            )
            .unwrap();
        }
        let words = buf.as_chunks::<4>().0;
        let hidden: [[f32; R]; L] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                f32::from_le_bytes(
                    words[j / 64 * 1024
                        + tt_bare::matrix::Tile::output_index(i as u32, (j % 64) as u32)],
                )
            })
        });
        let start = times.elapsed();
        let logits = self.panels["head"].apply(d, &[], if ctx.short_head { 7 } else { 15 });
        if std::env::var_os("MUSE_DRAFT_TIMES").is_some() {
            let h = usize::from(arg & (1 << 29) != 0);
            eprintln!("resident_cycles init={} layers={} conv={} gqa={} attn_body={} mlp_body={} total={}",
                phases[0][h], phases[1][h], phases[2][h], phases[3][h], phases[4][h], phases[5][h], phases[6][h]);
            eprintln!(
                "upload={before:?} resident={:?} read={:?} head={:?}",
                after - before,
                start - after,
                times.elapsed() - start
            );
        }
        let mut draft = Draft {
            ids: [[0; K]; L],
            scores: [[0.; K]; L],
            hidden,
        };
        for (i, pair) in logits.as_chunks::<2>().0.iter().enumerate() {
            draft.ids[i / K][i % K] = pair[0] as usize;
            draft.scores[i / K][i % K] = 20. * (pair[1] * 0.19611613 / 20.).tanh();
        }
        draft
    }
    pub fn forward(
        &mut self,
        mut device: Option<&mut tt_bare::Device>,
        m: &Model<'_>,
        ctx: &mut Context,
        taps: &[f32],
        anchor: usize,
    ) -> Draft {
        if let Some(d) = device.as_mut() {
            self.attach(d, m);
            let enabled = *ctx
                .on_card
                .get_or_insert_with(|| std::env::var("MUSE_DFLASH_RESIDENT").as_deref() != Ok("0"));
            if enabled {
                return self.resident(d, m, ctx, taps, anchor);
            }
        }
        let device = std::cell::RefCell::new(device);
        let w = &self.weights;
        let resident = std::mem::take(&mut ctx.resident_rows);
        let linear = |x: &[f32], name: &str, k: usize| {
            let now = std::time::Instant::now();
            let output = if let Some(p) = self.panels.get(name) {
                p.apply(
                    device.borrow_mut().as_mut().unwrap(),
                    x,
                    if name == "fc" { resident } else { 0 },
                )
            } else {
                project(x, &w[name], k)
            };
            if std::env::var_os("MUSE_DFLASH_PROFILE").is_some() {
                eprintln!("draft {name} {:?}", now.elapsed());
            }
            output
        };
        let mut target = if resident == 0 {
            linear(taps, "fc", 5 * H)
        } else {
            let mut staged = linear(&[], "fc", 5 * H);
            if !taps.is_empty() {
                staged.extend(self.panels["fc"].apply(
                    device.borrow_mut().as_mut().unwrap(),
                    taps,
                    0,
                ));
            }
            staged
        };
        norm(&mut target, &w["hidden_norm.weight"]);
        let added = target.len() / H;
        let mut x: Vec<_> = (0..16)
            .flat_map(|i| m.m[0].values(if i == 0 { anchor } else { 201818 }))
            .collect();
        for (i, cache) in ctx.layers.iter_mut().enumerate() {
            let weight = |name: &str| &w[&format!("layers.{i}.{name}")];
            let mat = |a: &[f32], name: &str| linear(a, &format!("layers.{i}.{name}"), H);
            for pass in 0..2 {
                let (name, norm_name) = if pass == 0 {
                    ("attention_conv", "input_layernorm.weight")
                } else {
                    ("mlp_conv", "post_attention_layernorm.weight")
                };
                let mut h = x.clone();
                norm(&mut h, weight(norm_name));
                let dyn_w = if self.panels.is_empty() {
                    mat(&h, &format!("{name}.kernel_projection.weight"))
                } else {
                    let z = crate::dflash_hw::conv_apply(
                        device.borrow_mut().as_mut().unwrap(),
                        (i * 2 + pass) as u32,
                        &h,
                    );
                    if std::env::var_os("MUSE_DFLASH_CHECK").is_some() {
                        let reference = mat(&h, &format!("{name}.kernel_projection.weight"));
                        let score = crate::cpu_ref::compare(&reference, &z);
                        eprintln!("conv {i}/{pass} {score:?}");
                        assert!(score.1 > 0.999);
                    }
                    z
                };
                let base = weight(&format!("{name}.base_kernel"));
                let h = conv(&h, &dyn_w, base, 0);
                let y = if pass == 0 {
                    let mut q = mat(&h, "self_attn.q_proj");
                    rope(
                        &mut q,
                        32,
                        ctx.pos + added,
                        weight("self_attn.q_norm.weight"),
                    );
                    let kv = [target.as_slice(), &h].concat();
                    let mut k = mat(&kv, "self_attn.k_proj");
                    rope(&mut k, 8, ctx.pos, weight("self_attn.k_norm.weight"));
                    cache.k.extend(k);
                    cache.v.extend(mat(&kv, "self_attn.v_proj"));
                    let len = cache.k.len() / 1024;
                    let mut out = vec![0.; q.len()];
                    for (j, (a, b)) in q
                        .as_chunks::<128>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<128>().0.iter_mut())
                        .enumerate()
                    {
                        let start = (len - 16 + j / 32).saturating_sub(2047);
                        let offset = j % 32 / 4 * 128;
                        let mut p: Vec<_> = (start..len)
                            .map(|t| {
                                let row = &cache.k[t * 1024 + offset..][..128];
                                a.iter().zip(row).map(|(x, y)| x * y).sum::<f32>() as f64
                                    / 128f64.sqrt()
                            })
                            .collect();
                        softmax(&mut p);
                        for (t, prob) in (start..len).zip(p) {
                            for (o, v) in b.iter_mut().zip(&cache.v[t * 1024 + offset..][..128]) {
                                *o += prob as f32 * v;
                            }
                        }
                    }
                    for a in [&mut cache.k, &mut cache.v] {
                        a.truncate((len - 16) * 1024);
                        a.drain(..(len - 16).saturating_sub(2048) * 1024);
                    }
                    linear(&out, &format!("layers.{i}.self_attn.o_proj"), 4096)
                } else {
                    let mut gate = mat(&h, "mlp.gate_proj");
                    for (v, u) in gate.iter_mut().zip(mat(&h, "mlp.up_proj")) {
                        *v = *v / (1. + (-*v).exp()) * u;
                    }
                    linear(&gate, &format!("layers.{i}.mlp.down_proj"), 19968)
                };
                for (v, z) in x.iter_mut().zip(conv(&y, &dyn_w, base, 1)) {
                    *v += z;
                }
            }
        }
        ctx.pos += added;
        norm(&mut x, &w["norm.weight"]);
        #[cfg(test)]
        {
            ctx.output = x.clone();
        }
        let hidden = project(
            &x[H..],
            &w["candidate_selector.hidden_projection.weight"],
            H,
        );
        let logits = linear(&x[H..], "head", H);

        let mut d = Draft {
            ids: [[0; K]; L],
            scores: [[0.; K]; L],
            hidden: hidden.as_chunks::<R>().0.try_into().unwrap(),
        };
        if !self.panels.is_empty() {
            assert_eq!(logits.len(), 2 * K * L);
            for (i, pair) in logits.as_chunks::<2>().0.iter().enumerate() {
                d.ids[i / K][i % K] = pair[0] as usize;
                d.scores[i / K][i % K] = 20. * (pair[1] * 0.19611613 / 20.).tanh();
            }
            return d;
        }
        for (i, row) in logits.as_chunks::<V>().0.iter().enumerate() {
            let mut ids: Vec<_> = (0..V).collect();
            let cmp = |&a: &usize, &b: &usize| row[b].total_cmp(&row[a]).then(a.cmp(&b));
            ids.select_nth_unstable_by(K, cmp);
            ids[..K].sort_unstable_by(cmp);
            d.ids[i].copy_from_slice(&ids[..K]);
            d.scores[i] = d.ids[i].map(|id| 20. * (row[id] * 0.19611613 / 20.).tanh());
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_and_dynamic_conv() {
        assert_eq!(
            project(&[2., 3., 5., 7.], &[1., 0., 0., 2., 1., 1.], 2),
            [2., 6., 5., 5., 14., 12.]
        );
        let mut input = vec![1.; 2 * H];
        input[H..].fill(3.);
        let mut dynamic = vec![0.; H / 2];
        let mut base = vec![0.; 4 * H];
        base[H..2 * H].fill(1.);
        dynamic[H / 4 + 1] = 2.;
        let a = conv(&input, &dynamic, &base, 0);
        assert_eq!(
            (a[0], a[H], a[H + 16], a[H + 31], a[H + 32]),
            (0., 1., 7., 7., 1.)
        );
        assert!(conv(&input, &dynamic, &base, 1).iter().all(|&x| x == 0.));
    }
    #[test]
    fn scaled_nvfp4_matches_scalar() {
        let data = [0x8f; 256];
        let scales = [55; 32];
        let m = Matrix {
            data: &data,
            scales: &scales,
            global: 0.023,
            cols: 16,
        };
        let expected: Vec<_> = (0..32).flat_map(|i| m.values(i)).collect();
        assert_eq!(dense(m), expected);
    }
    #[test]
    #[ignore = "requires exclusive /dev/tenstorrent/0, target and assistant checkpoints"]
    fn dflash_cpu_reference_parity() {
        use crate::{
            cpu_ref::compare,
            p150a::Card,
            safetensors::{Store, default_assistant_dir, default_model_dir},
        };
        let store = Store::open(&default_model_dir());
        let model = store.model();
        let mut card = Card::load(&model);
        card.taps = true;
        let ids = [200000, 19, 37, 123, 412, 1024, 321, 345];
        card.prefill_prompt(&model, &ids, false);
        let anchor = card.token.unwrap();
        let dir = default_assistant_dir();
        let mut hw = Assistant::open(&dir, &model, true);
        let mut cpu = Assistant::open(&dir, &model, false);
        let mut a = Context::default();
        let mut b = Context::default();
        for step in 0..2 {
            let id = if step == 0 {
                anchor
            } else {
                card.token.unwrap()
            };
            let reference = cpu.forward(None, &model, &mut a, &card.pending_taps, id);
            let actual = hw.forward(
                Some(&mut card.device),
                &model,
                &mut b,
                &card.pending_taps,
                id,
            );
            let (max, cos) = compare(&a.output, &b.output);
            let (_, sel_cos) = compare(
                reference.hidden.as_flattened(),
                actual.hidden.as_flattened(),
            );
            let overlap: usize = reference
                .ids
                .iter()
                .zip(actual.ids)
                .map(|(r, got)| r.iter().filter(|v| got.contains(v)).count())
                .sum();
            eprintln!(
                "step={step} output_cos={cos:.8} max_abs={max:.6} selector_cos={sel_cos:.8} candidates={overlap}/240"
            );
            assert!(cos > 0.999 && sel_cos > 0.999 && overlap >= 225);
            assert_eq!(a.pos, ids.len() + step);
            assert_eq!(a.pos, b.pos);
            for layer in b.layers.iter().filter(|_| b.on_card != Some(true)) {
                assert_eq!(layer.k.len(), b.pos * 1024);
                assert_eq!(layer.v.len(), b.pos * 1024);
            }
            card.pending_taps.clear();
            card.decode_step(&model, id, false);
        }
    }
}
