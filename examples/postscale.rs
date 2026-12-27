//! Numerical prerequisite for feeding a block product back through BF16 SrcA.
use tt_muse::nvfp4::{fp4, fp8};
fn bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}
fn main() {
    for fractional in [false, true] {
        let mut bad = [0; 2];
        let mut error = [0f32; 2];
        for i in 0..16 {
            for j in 0..64 {
                let mut reference = 0.;
                let mut got = [0.; 2];
                for b in 0..32 {
                    let s = j * 32 + b;
                    let scale = fp8(48 + ((s + s / 32 + s / 512) % 16) as u8);
                    let mut acc = 0.;
                    for k in b * 16..b * 16 + 16 {
                        let n = j * 512 + k;
                        let byte = ((n as u32 / 2).wrapping_mul(2654435761) >> 24) as u8;
                        let w = fp4((byte >> (4 * (n % 2))) & 15);
                        let x = ((k * 7 + i * 13 + k / 16) % 11) as f32 - 5.;
                        let x = if fractional { bf16(x / 7.) } else { x };
                        reference += x * (w * scale);
                        acc += x * w;
                    }
                    got[0] += acc * scale;
                    got[1] += bf16(acc) * scale;
                }
                for p in 0..2 {
                    bad[p] += usize::from(got[p] != reference);
                    error[p] = error[p].max((got[p] - reference).abs());
                }
            }
        }
        println!("fractional={fractional} fp32,bf16 bad={bad:?} max_err={error:?}");
    }
}
