//! Fixed exponent for the worst case nibble (6) of each scale.
use crate::nvfp4::{fp4, fp8};
pub fn scale(s: u8) -> Option<(u8, usize)> {
    let x = fp8(s).abs();
    if x.is_nan() {
        return None;
    }
    if x == 0. {
        return Some((0, 8));
    }
    Some((
        ((6. * x).to_bits() >> 23) as u8,
        ((x.to_bits() >> 20) & 7) as usize,
    ))
}
pub fn tables() -> Vec<u8> {
    let mut t = vec![0; 5120];
    for m in 0..8 {
        let s = 56 + m as u8;
        let unit = f32::from_bits((scale(s).unwrap().0 as u32 - 6) << 23);
        for b in 0..256 {
            for j in 0..2 {
                let x = fp4((b >> (4 * j)) as u8) * fp8(s);
                t[m * 512 + b * 2 + j] =
                    (x.abs() / unit).round_ties_even() as u8 | if x < 0. { 128 } else { 0 };
            }
        }
    }
    for s in 0..128 {
        if let Some((e, m)) = scale(s) {
            t[4608 + s as usize * 4..4612 + s as usize * 4]
                .copy_from_slice(&((0x27000 + m as u32 * 512) << 8 | e as u32).to_le_bytes());
        }
    }
    t
}
#[test]
fn exhaustive() {
    let t = tables();
    let mut counts = [0; 3];
    let mut worst = 0f32;
    for s in 0..=255u8 {
        for n in 0..16 {
            let x = fp8(s) * fp4(n);
            let Some((e, m)) = scale(s) else {
                assert!(x.is_nan());
                counts[2] += 1;
                continue;
            };
            let b = n ^ ((s >> 4) & 8);
            let a = t[m * 512 + b as usize * 2];
            let y = (a & 127) as f32 * 2f32.powi(e as i32 - 133) * if a >= 128 { -1. } else { 1. };
            let err = (x - y).abs();
            assert!(err <= 2f32.powi(e as i32 - 134));
            counts[usize::from(err != 0.)] += 1;
            worst = worst.max(err);
        }
    }
    println!("{counts:?} worst={worst}");
    assert_eq!(counts, [3712, 352, 32]);
    assert_eq!(worst, 16.)
}

#[test]
fn pairs_match_fp32_reference() {
    let table = tables();
    for s in 0..=255u8 {
        let Some((e, m)) = scale(s) else { continue };
        let off = 4608 + 4 * (s & 127) as usize;
        let meta = u32::from_le_bytes(table[off..off + 4].try_into().unwrap());
        assert_eq!(meta as u8, e);
        assert_eq!((meta >> 8) as usize, 0x27000 + m * 512);
        for pair in 0..=255u8 {
            let mut values = [6.0 * fp8(s); 16];
            values[0] = fp4(pair) * fp8(s);
            values[1] = fp4(pair >> 4) * fp8(s);
            let reference = encode(values, false);
            let index = m * 512 + 2 * (pair ^ ((s & 128) | (s & 128) >> 4)) as usize;
            assert_eq!(reference.exponent, e);
            assert_eq!(&reference.values[..2], &table[index..index + 2]);
        }
    }
}

/// Host reference for the isolated panel benchmarks. The shared exponent
/// is the largest normal exponent. A rounded zero has no sign bit.
pub struct Block {
    pub exponent: u8,
    pub values: [u8; 16],
}
pub fn encode(x: [f32; 16], four: bool) -> Block {
    let exponent = x.iter().map(|v| (v.to_bits() >> 23) as u8).max().unwrap();
    let bits = if four { 3 } else { 7 };
    let values = x.map(|v| {
        let mag = (v.abs() * 2f32.powi(126 + bits - exponent as i32)).round_ties_even() as u8;
        mag.min((1 << bits) - 1) | if mag != 0 && v < 0. { 1 << bits } else { 0 }
    });
    Block { exponent, values }
}
