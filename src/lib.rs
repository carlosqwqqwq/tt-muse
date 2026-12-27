mod checkpoint;
pub mod bfp8_gemv;
pub mod bfp8_nvfp4;
pub mod json;
pub mod nvfp4;
pub mod prefill_tail;
pub mod prefill_v2;
pub mod safetensors;
pub mod schedule;
pub mod cpu_ref {
    include!("cpu_ref.rs");
    pub fn reference_norm(x: &mut [f32], w: &[f32], offset: f32, eps: f32) {
        norm(x, w, offset, eps)
    }
    pub fn reference_heads(x: &mut [f32], pos: usize, rope: bool, scale: f32) {
        heads(x, 128, pos, rope, scale)
    }
    pub fn reference_attention(c: &Cache, q: &[f32], g: &[f32]) -> Vec<f32> {
        attention(c, q, g, 128)
    }
}
pub mod engine;
pub mod fast_loader;
pub mod fpu_attn;
pub mod hw_nvfp4;
pub mod kernels;
pub mod kv_bfp4;
pub mod ondevice_attn;
pub mod ondevice_ops;
pub mod p150a;
pub mod pc_decode;
pub mod sfpu_nvfp4;
pub mod torus_comm;

#[test]
fn short_flash_ranges_are_a_dense_prefix() {
    for layer in [2, 3] {
        for blocks in 1u32..=121 {
            for pos in [(blocks - 1) * 64, blocks * 64 - 1] {
                let mut next = if layer == 3 {
                    0
                } else {
                    pos.saturating_sub(2047u32) / 64
                };
                let active = (blocks - next).min(60);
                for rank in 0..60 {
                    let (lo, hi) = schedule::decode_range(layer, pos, rank);
                    assert_eq!(lo, next);
                    assert_eq!(hi > lo, rank < active);
                    next = hi;
                }
                assert_eq!(next, blocks);
            }
        }
    }
}
#[cfg(test)]
mod classes;
pub mod dflash;
mod ngram;
pub mod dflash_cpu;
pub mod dflash_hw;
mod dflash_projection;
mod dflash_resident;
pub mod perfetto;
#[cfg(test)]
mod tokenizer;
mod verify_tree;
pub mod vision;
