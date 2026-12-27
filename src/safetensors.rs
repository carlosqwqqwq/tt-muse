use crate::{json::J, nvfp4::Matrix};
use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
};

/// Resolve the target model directory from `MUSE_MODEL_DIR` or fall back to
/// `./Muse-Glimmer-1.5-30B-NVFP4`.
pub fn default_model_dir() -> PathBuf {
    std::env::var_os("MUSE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("Muse-Glimmer-1.5-30B-NVFP4"))
}

/// Resolve the DFlash2 assistant directory from `MUSE_ASSISTANT_DIR` or
/// `<default_model_dir>-assistant`.
pub fn default_assistant_dir() -> PathBuf {
    std::env::var_os("MUSE_ASSISTANT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let mut s = default_model_dir().into_os_string();
            s.push("-assistant");
            PathBuf::from(s)
        })
}
pub const CTX: usize = 262144;
pub const H: usize = 6656;
pub const V: usize = 202048;
pub const SHAPES: [(&str, usize, usize); 8] = [
    ("self_attn.q_proj", 4096, H),
    ("self_attn.k_proj", 256, H),
    ("self_attn.v_proj", 256, H),
    ("self_attn.gate_proj", 4096, H),
    ("self_attn.o_proj", H, 4096),
    ("mlp.gate_proj", 19968, H),
    ("mlp.up_proj", 19968, H),
    ("mlp.down_proj", H, 19968),
];
pub const NORMS: [&str; 4] = [
    "input",
    "post_attention",
    "pre_feedforward",
    "post_feedforward",
];
struct Map(*mut std::ffi::c_void, usize);
// SAFETY: mappings are read-only and stay mapped until the last borrow ends.
unsafe impl Sync for Map {}
impl Drop for Map {
    fn drop(&mut self) {
        unsafe { munmap(self.0, self.1).unwrap() }
    }
}
struct Tensor {
    file: usize,
    offset: usize,
    len: usize,
    dtype: String,
    shape: Vec<usize>,
}
pub struct Store {
    pub(crate) vision_full: [bool; 50],
    pub(crate) vision_ij: bool,
    maps: Vec<Map>,
    t: HashMap<String, Tensor>,
}
impl Store {
    pub fn open(dir: &Path) -> Self {
        let json = |f: &str| J::parse(&std::fs::read_to_string(dir.join(f)).unwrap());
        let cfg = json("config.json");
        let c = &cfg["text_config"];
        for (k, n) in [
            ("num_hidden_layers", 52),
            ("hidden_size", H),
            ("vocab_size", V),
            ("head_dim", 128),
            ("num_attention_heads", 32),
            ("num_key_value_heads", 2),
            ("intermediate_size", 19968),
            ("sliding_window", 2048),
        ] {
            assert_eq!(c[k].n(), n)
        }
        for (name, expected) in [
            ("qk_scale_factor", 3.87f32),
            ("rms_norm_eps", 1e-5),
            ("post_norm_eps", 1e-8),
            ("final_logit_softcapping", 20.),
            ("output_multiplier", 0.19611613),
        ] {
            assert_eq!(c[name].s().parse::<f32>().unwrap(), expected);
        }
        for i in 0..52 {
            assert_eq!(
                c["layer_rope_theta"].arr()[i].s().parse::<f32>().unwrap(),
                if i % 4 == 3 { 0. } else { 500000. }
            );
            assert_eq!(
                c["layer_types"].arr()[i].s(),
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            );
        }
        let idx = json("model.safetensors.index.json");
        let w = idx["weight_map"].obj();
        let mut maps = vec![];
        let mut t = HashMap::new();
        let mut count = 0;
        for file in 0..5 {
            let name = format!("model-{:05}-of-00005.safetensors", file + 1);
            let f = File::open(dir.join(&name)).unwrap();
            let len = f.metadata().unwrap().len() as usize;
            assert!(len >= 8);
            // Checkpoint shards must remain immutable while mapped.
            let p = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    ProtFlags::READ,
                    MapFlags::PRIVATE,
                    &f,
                    0,
                )
                .unwrap()
            };
            maps.push(Map(p, len));
            let bytes = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
            let h = usize::from_le_bytes(bytes[..8].try_into().unwrap());
            assert!(h <= len - 8);
            let header = J::parse(std::str::from_utf8(&bytes[8..8 + h]).unwrap());
            let mut ranges = vec![];
            for (k, v) in header.obj() {
                if k == "__metadata__" {
                    continue;
                }
                assert_eq!(w[k].s(), name);
                count += 1;
                let dtype = v["dtype"].s();
                let size = match dtype {
                    "F32" => 4,
                    "BF16" => 2,
                    "U8" | "F8_E4M3" => 1,
                    _ => panic!("{k}"),
                };
                let shape: Vec<_> = v["shape"].arr().iter().map(J::n).collect();
                let d = v["data_offsets"].arr();
                assert_eq!(d.len(), 2);
                let (a, b) = (d[0].n(), d[1].n());
                assert!(a <= b && b <= len - 8 - h);
                assert_eq!(
                    shape.iter().copied().try_fold(size, usize::checked_mul),
                    Some(b - a),
                    "{k}"
                );
                ranges.push((a, b));
                if k.starts_with("model.vision_") {
                    assert_eq!((dtype, shape.as_slice()), vision_schema(k), "{k}");
                }
                t.insert(
                    k.clone(),
                    Tensor {
                        file,
                        offset: 8 + h + a,
                        len: b - a,
                        dtype: dtype.into(),
                        shape,
                    },
                );
            }
            ranges.sort_unstable();
            let mut end = 0;
            for (a, b) in ranges {
                assert_eq!(a, end);
                end = b
            }
            assert_eq!(end + 8 + h, len);
        }
        assert_eq!(count, w.len());
        assert_eq!(count, 2778);
        assert_eq!(
            t.keys().filter(|k| k.starts_with("model.vision_")).count(),
            1159
        );
        assert_eq!(t.len(), count);
        let vision = &cfg["vision_config"];
        assert_eq!(cfg["image_token_id"].n(), crate::vision::PATCH);
        assert_eq!(vision["layer_types"].arr().len(), 50);
        let vision_full = std::array::from_fn(|i| match vision["layer_types"].arr()[i].s() {
            "window_attention" => false,
            "full_attention" => true,
            other => panic!("unexpected vision layer type {other}"),
        });
        let crate::json::J::Bool(vision_ij) = vision["use_ij_pos_encoding"] else {
            panic!("missing vision position encoding flag")
        };
        Self {
            maps,
            t,
            vision_full,
            vision_ij,
        }
    }
    pub(crate) fn vision(&self, name: &str) -> &[u8] {
        let (ty, shape) = vision_schema(name);
        self.get(name, ty, shape)
    }
    fn get(&self, name: &str, dtype: &str, shape: &[usize]) -> &[u8] {
        let t = &self.t[name];
        assert_eq!(t.dtype, dtype, "{name}");
        assert_eq!(t.shape, shape, "{name}");
        unsafe { std::slice::from_raw_parts(self.maps[t.file].0.cast::<u8>().add(t.offset), t.len) }
    }
    pub fn model(&self) -> Model<'_> {
        let mut m = vec![];
        let mut add = |name: &str, r: usize, k: usize| {
            let mlp = name.contains(".mlp.");
            if mlp {
                self.get(&format!("{name}.input_scale"), "F32", &[]);
            }
            let s = self.get(
                &format!("{name}.weight_scale_2"),
                "F32",
                if mlp { &[] } else { &[1] },
            );
            let global = f32::from_le_bytes(s.try_into().unwrap());
            assert!(global.is_finite() && global > 0.);
            let mat = Matrix {
                global,
                cols: k,
                data: self.get(&format!("{name}.weight"), "U8", &[r, k / 2]),
                scales: self.get(&format!("{name}.weight_scale"), "F8_E4M3", &[r, k / 16]),
            };
            m.push(mat);
        };
        let norm = |n: &str| {
            self.get(&format!("model.language_model.{n}.weight"), "BF16", &[H])
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect::<Vec<_>>()
        };
        add("model.language_model.embed_tokens", V, H);
        add("lm_head", V, H);
        let mut norms = vec![];
        for i in 0..52 {
            for (n, r, k) in SHAPES {
                add(&format!("model.language_model.layers.{i}.{n}"), r, k)
            }
            for n in NORMS {
                norms.push(norm(&format!("layers.{i}.{n}_layernorm")))
            }
        }
        norms.push(norm("norm"));
        let model = Model { m, norms };
        model.audit();
        model
    }
}
pub struct Model<'a> {
    pub m: Vec<Matrix<'a>>,
    pub norms: Vec<Vec<f32>>,
}
impl Model<'_> {
    pub fn audit(&self) -> usize {
        use crate::schedule::*;
        assert_eq!(self.norms.len(), 209);
        assert!(self.norms.iter().all(|w| w.len() == H));
        assert_eq!(self.m.len(), 418);
        let bytes: usize = self.m[1..].iter().map(|m| m.rows() * m.cols / 16 * 9).sum();
        assert_eq!(bytes, crate::fast_loader::BYTES);
        assert!(META + 65536 + self.norms.len() as u32 * HIDDEN <= INPUT);
        let mut end = weights(52, 4) as usize + (V / 64).div_ceil(8) * (H / 512) * 18432;
        for i in 0..52 {
            let base = crate::schedule::cache_base(i) as usize;
            assert!(end <= base);
            end = base;
            end += if i % 4 == 3 { CTX } else { 2048 } * 2 * 256 * 4 / 8;
            assert!(end <= 4_000_000_000)
        }
        assert!(end <= PACKED as usize);
        const {
            assert!(PACKED + PACKED_BANK_BYTES <= TRACE);
        }
        end
    }
}
#[test]
#[ignore = "requires local Muse-Glimmer-1.5-30B-NVFP4 checkpoint (set MUSE_MODEL_DIR)"]
fn real_layout() {
    let dir = default_model_dir();
    let s = Store::open(&dir);
    let m = s.model();
    assert!(8 * m.audit() < 32usize << 30);
    assert_eq!(m.m.len(), 418);
    let [low, high] = channel_check(&m);
    assert!(low > 0.7 && high.abs() < 0.05);
    for l in 0..52 {
        let first = 2 + 8 * l;
        for (kind, (start, end)) in [(0, 4), (4, 5), (5, 7), (7, 8)].into_iter().enumerate() {
            let group = &m.m[first + start..first + end];
            let (r, k) = crate::schedule::shape((kind as u32) << 26);
            assert_eq!(r as usize, group.iter().map(|w| w.rows()).sum::<usize>());
            assert!(group.iter().all(|w| w.cols == k as usize));
        }
    }
}

// Validate the vision schema without fetching any of its payload pages.
fn vision_schema(name: &str) -> (&'static str, &'static [usize]) {
    let suffix = if let Some(rest) = name.strip_prefix("model.vision_tower.layers.") {
        let (l, s) = rest.split_once('.').unwrap();
        assert!(l.parse::<usize>().unwrap() < 50);
        s
    } else {
        name
    };
    match suffix {
        "model.vision_adapter.fc1.weight" => ("BF16", &[4096, 6144]),
        "model.vision_adapter.fc2.weight" => ("BF16", &[4096, 4096]),
        "model.vision_projection.weight" => ("BF16", &[6656, 4096]),
        "model.vision_tower.patch_embedder.patch_embedding.weight" => ("BF16", &[1536, 1176]),
        "model.vision_tower.patch_embedder.position_embedding_table.weight" => {
            ("BF16", &[1024, 1536])
        }
        "mlp.fc1.bias" => ("BF16", &[8960]),
        "mlp.fc1.weight" => ("U8", &[8960, 768]),
        "mlp.fc1.weight_scale" => ("F8_E4M3", &[8960, 96]),
        "mlp.fc1.weight_scale_2" => ("F32", &[1]),
        "mlp.fc2.weight" => ("F8_E4M3", &[1536, 8960]),
        "mlp.fc2.weight_scale_inv" => ("U8", &[1536, 280]),
        s if s.starts_with("attn.") && s.ends_with(".weight") => ("F8_E4M3", &[1536, 1536]),
        s if s.starts_with("attn.") && s.ends_with(".weight_scale_inv") => ("U8", &[1536, 48]),
        s if s.ends_with(".bias")
            || s.starts_with("norm")
            || s.starts_with("model.vision_tower.ln_") =>
        {
            ("BF16", &[1536])
        }
        _ => panic!("unexpected vision tensor {name}"),
    }
}
#[test]
fn stripes_and_scratch() {
    use crate::schedule::*;
    const {
        assert!(INPUT + 256 * HIDDEN <= LOGITS);
        assert!(LOGITS + 4 * V as u32 <= BASE);
        assert!(TRACE + 52 * 128 * HIDDEN <= 4_000_000_000);
    }
    for kind in 0..5 {
        let (rows, k) = shape(kind << 26);
        assert_eq!(k % 512, 0);
        assert_eq!(rows % 64, 0);
        let groups = rows / 64;
        let mut seen = vec![false; groups as usize];
        for t in 0..120 {
            let bank = t % 8;
            for job in (t / 8..(groups + 7 - bank) / 8).step_by(15) {
                let group = job * 8 + bank;
                assert!(!std::mem::replace(&mut seen[group as usize], true));
            }
        }
        assert!(seen.into_iter().all(|v| v));
        if kind < 4 {
            assert_eq!(groups % 8, 0);
            let next = if kind == 3 {
                weights(1, 0)
            } else {
                weights(0, kind + 1)
            };
            assert_eq!(weights(0, kind) + groups / 8 * (k / 512) * 18432, next);
            let right_end = 0x2e000 + (k / 512) * 34816;
            assert!(right_end <= if kind == 3 { 0x180000 } else { 0xd0000 });
        }
    }
    for i in 0..52 {
        let cap = if i % 4 == 3 { CTX } else { 2048 };
        let base = crate::schedule::cache_base(i) as usize;
        assert_eq!(
            base + cap / 8 * 2048,
            crate::schedule::cache_base(i + 1) as usize
        );
    }
}

// A nibble swap leaves a row's energy invariant, but permutes the input
// channels of down_proj relative to the output channels of up_proj.
pub fn channel_check(model: &Model<'_>) -> [f32; 2] {
    let up = model.m[8];
    let down = model.m[9];
    let mut a: Vec<_> = (0..up.rows())
        .map(|r| up.values(r).map(|v| v * v).sum::<f32>())
        .collect();
    let mut b = vec![0.; down.cols];
    for r in 0..down.rows() {
        for (y, v) in b.iter_mut().zip(down.values(r)) {
            *y += v * v
        }
    }
    for x in [&mut a, &mut b] {
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        for v in x.iter_mut() {
            *v -= mean
        }
        let inv = x.iter().map(|v| v * v).sum::<f32>().sqrt().recip();
        for v in x.iter_mut() {
            *v *= inv
        }
    }
    [0, 1].map(|swap| a.iter().enumerate().map(|(i, v)| v * b[i ^ swap]).sum())
}
