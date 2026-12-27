//! Native bfloat4_b RHS (tt_bare device/matrix.rs format 7). One biased
//! exponent (bias 127) per 16 consecutive right_index values. K has 512
//! headers then 4096 payload bytes. Each V half has 256 then 2048.
//! As in tt_bare/examples/matrix.rs, even elements occupy bits 0..3. Bit 3 is sign, magnitude times
//! 2^(exponent-129) gives absolute value. Use DType::Bfp4 NearestEven,
//! distinct from the BF16 -> BFP8 -> truncated hardware packer path.

fn exponent(x: f32) -> u32 {
    (x.to_bits() >> 23) & 255
}
pub(crate) fn quant(x: f32, e: u32) -> u8 {
    let bits = x.to_bits();
    let exp = exponent(x);
    // Subnormals have no implicit bit and share the smallest normal scale.
    let shift = 21 + e - exp.max(1);
    if shift > 24 {
        return 0;
    }
    let m = (bits & 0x7fffff) | ((exp != 0) as u32) << 23;
    let q = ((m + ((1 << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift).min(7);
    if q == 0 {
        0
    } else {
        (q | ((bits >> 28) & 8)) as u8
    }
}

fn rebase(a: &mut [u8], n: u32) {
    if n >= 4 {
        a.fill(0);
        return;
    }
    #[cfg(not(target_arch = "riscv32"))]
    let bias = (1u32 << (n - 1)) - 1;
    #[cfg(not(target_arch = "riscv32"))]
    for byte in a {
        let shift = |v: u8| {
            let m = (v & 7) as u32;
            let q = (m + bias + ((m >> n) & 1)) >> n;
            if q == 0 { 0 } else { (v & 8) | q as u8 }
        };
        *byte = shift(*byte) | shift(*byte >> 4) << 4;
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        // Separate even/odd lanes before rounding. Preserve sign only for nonzero results.
        crate::tt_bare::trisc2::rvv::rebase_bfp4(a, n);
    }
}

#[inline(never)]
fn face(dst: &mut [u8], headers: usize, i: usize, x: &[f32], stride: usize) {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        // The vector kernel reads all 16 lanes and writes a full eight-byte face.
        // The private callers use a stride of 1 or 32 and small face indices.
        // Checking the final payload byte also covers the earlier header.
        let _ = x[15 * stride];
        let _ = dst[headers + i * 8 + 7];
        let base = dst.as_mut_ptr();
        crate::tt_bare::trisc2::rvv::pack_bfp4_face(
            x.as_ptr(),
            stride,
            base.add(i),
            base.add(headers + i * 8),
        )
    }
    #[cfg(not(target_arch = "riscv32"))]
    {
        let mut e = 0;
        for j in 0..16 {
            e = e.max(exponent(x[j * stride]));
        }
        dst[i] = e as u8;
        for j in 0..8 {
            dst[headers + i * 8 + j] =
                quant(x[2 * j * stride], e) | quant(x[(2 * j + 1) * stride], e) << 4;
        }
    }
}

/// Append in token order into a zero-initialized 64-token group.
pub fn append4(dst: &mut [u8], row: usize, k: &[f32], v: &[f32]) {
    for (d, &x) in k.iter().enumerate() {
        let i = d / 16 * 64 + row / 16 * 16 + d % 16;
        let old = dst[i] as u32;
        let e = old.max(exponent(x));
        dst[i] = e as u8;
        let a = &mut dst[512 + 8 * i..520 + 8 * i];
        if e > old {
            rebase(a, e - old);
        }
        let p = &mut a[row % 16 / 2];
        let shift = row % 2 * 4;
        *p = (*p & !(15 << shift)) | quant(x, e) << shift;
    }
    for (d, x) in v.as_chunks::<16>().0.iter().enumerate() {
        let i = row / 16 * 64 + d % 4 * 16 + row % 16;
        face(&mut dst[4608 + d / 4 * 2304..], 256, i, x, 1);
    }
}

/// One of four 64x32 K strips or two 64x64 V halves gathered by Prefill.
/// Quantize each face once with its final shared exponent.
pub fn pack_kv_bfp4(d: u32, src: &[f32], dst: &mut [u8]) {
    let key = d < 4;
    let n = if key { 128 } else { 256 };
    for i in 0..n {
        let row = i / 64 * 16 + i % 16;
        let col = i % 64 / 16 * 16;
        let (offset, stride) = if key {
            (col * 32 + row, 32)
        } else {
            (row * 64 + col, 1)
        };
        face(dst, n, i, &src[offset..], stride);
    }
}

#[cfg(target_arch = "riscv32")]
pub struct Million;
#[cfg(target_arch = "riscv32")]
impl super::engine::Cache for Million {
    const MILLION: bool = true;
    fn append(l: u32, dst: &mut [u8], r: usize, k: &[f32], v: &[f32]) {
        if l % 4 == 3 {
            append4(dst, r, k, v)
        } else {
            super::fpu_attn::append8(dst, r, k, v)
        }
    }
    fn pack(l: u32, d: u32) {
        if l % 4 != 3 {
            return unsafe { super::fpu_attn::pack_kv_bfp8(d) };
        }
        // Fixed L1 gather and output windows owned by this strip's TRISC2.
        unsafe {
            pack_kv_bfp4(
                d,
                core::slice::from_raw_parts(0x60000 as *const f32, 4096),
                core::slice::from_raw_parts_mut(0x68000 as *mut u8, 2304),
            );
        }
    }
}

/// Independent CPU oracle using tt_bare's right-hand matrix indexing and decoder.
#[cfg(not(target_arch = "riscv32"))]
pub(crate) fn unpack_panel(panel: &[u8], rows: &mut [f32]) {
    use tt_bare::{DType, matrix::Format};
    for part in 0..3 {
        let tile = super::fpu_attn::product(super::fpu_attn::KV, part);
        let offset = [0, 4608, 6912][part as usize];
        let header = Format::Bfp4.header_bytes(tile.depth()) as usize;
        for k in 0..tile.depth() {
            for col in 0..64 {
                let i = tile.right_index(k, col);
                let e = panel[offset + i / 16];
                let v = (panel[offset + header + i / 2] >> (4 * (i % 2))) & 15;
                let j = if part == 0 {
                    col * 256 + k
                } else {
                    k * 256 + 128 + (part - 1) * 64 + col
                };
                rows[j as usize] = DType::Bfp4.decode_block_value(e, v).unwrap() as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_bare::{
        BfpRounding, DType,
        matrix::{Fidelity, Format},
    };

    #[test]
    fn native_format_and_rne() {
        assert_eq!(Format::from_code(7), Some(Format::Bfp4));
        assert!(Format::Bfp4.supports(Fidelity::LoFi));
        for (k, h, n) in [(128, 512, 4608), (64, 256, 2304)] {
            assert_eq!(Format::Bfp4.header_bytes(k), h);
            assert_eq!(Format::Bfp4.bytes(k), n);
        }
        let x = [
            1., -1., 0., -0., 0.125, -0.125, 0.375, -0.375, 0.625, -0.625, 1.625, -1.625, 1.875,
            -1.875, 1.99, -1.99,
        ];
        let mut bytes = [0; 9];
        face(&mut bytes, 1, 0, &x, 1);
        assert_eq!(bytes, [127, 0xc4, 0, 0, 0xa2, 0xa2, 0xe6, 0xf7, 0xf7]);
        for e in 0..=254u32 {
            let scale = f32::from_bits(if e == 0 { 1 << 22 } else { e << 23 });
            let group = x.map(|a| a * scale);
            let reference = DType::Bfp4
                .encode_block(group.map(f64::from), BfpRounding::NearestEven)
                .unwrap();
            face(&mut bytes, 1, 0, &group, 1);
            assert_eq!(bytes[0], reference.exponent);
            for (j, &v) in reference.values.iter().enumerate() {
                assert_eq!((bytes[1 + j / 2] >> (4 * (j % 2))) & 15, v);
            }
        }
    }

    #[test]
    fn exhaustive_rebase() {
        for n in 1..=8 {
            for byte in 0..=255u8 {
                let mut a = [byte; 8];
                rebase(&mut a, n);
                let reference = |v: u8| {
                    let q = ((v & 7) as f32 / (1 << n) as f32).round_ties_even() as u8;
                    if q == 0 { 0 } else { q | (v & 8) }
                };
                assert_eq!(a, [reference(byte) | reference(byte >> 4) << 4; 8]);
            }
        }
        let mut a = [0; 9216];
        for (r, k) in [1.25, -1.75, 2., 32.].into_iter().enumerate() {
            append4(&mut a, r, &[k; 128], &[0.; 128]);
            if r == 2 {
                assert_eq!(&a[512..514], &[0xc2, 4]);
            }
        }
        assert_eq!(&a[512..514], &[0, 0x40]);
        assert_eq!(a[16], 0);
    }

    fn prefill(rows: &[f32]) -> Vec<u8> {
        let mut panel = vec![0; 9216];
        for d in 0..6 {
            let mut strip = Vec::new();
            for row in rows.as_chunks::<256>().0 {
                let a = if d < 4 { d * 32 } else { 128 + (d - 4) * 64 };
                strip.extend_from_slice(&row[a..a + if d < 4 { 32 } else { 64 }]);
            }
            let mut out = [0; 2304];
            pack_kv_bfp4(d as u32, &strip, &mut out);
            if d < 4 {
                panel[d * 128..][..128].copy_from_slice(&out[..128]);
                panel[512 + d * 1024..][..1024].copy_from_slice(&out[128..1152]);
            } else {
                panel[(d - 2) * 2304..][..2304].copy_from_slice(&out);
            }
        }
        panel
    }

    #[test]
    fn panel_layout() {
        let rows: Vec<_> = (0..16384)
            .map(|i| (((i * 37 + i / 256 * 9) % 15) as f32 - 7.) * 0.25)
            .collect();
        let mut dst = vec![0; 9216];
        for (r, row) in rows.as_chunks::<256>().0.iter().enumerate() {
            append4(&mut dst, r, &row[..128], &row[128..]);
        }
        let mut decoded = vec![0.; 16384];
        unpack_panel(&dst, &mut decoded);
        assert_eq!(decoded, rows);
        assert_eq!(dst, prefill(&rows));
    }

    #[test]
    fn attention_vs_fp32() {
        let mut state = 9u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608. - 1.
        };
        let rows: Vec<_> = (0..8 * 16384).map(|_| sample() * 1.75).collect();
        let mut decoded = vec![0.; rows.len()];
        for (block, out) in rows
            .as_chunks::<16384>()
            .0
            .iter()
            .zip(decoded.as_chunks_mut::<16384>().0)
        {
            unpack_panel(&prefill(block), out);
        }
        let mut worst = 1f32;
        for _ in 0..32 {
            let q: [f32; 128] = std::array::from_fn(|_| sample());
            let attention = |data: &[f32]| {
                let mut sum = 0.;
                let mut out = [0.; 128];
                for row in data.as_chunks::<256>().0 {
                    let score = q.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
                    let weight = (score / 128f32.sqrt()).exp();
                    sum += weight;
                    for (v, x) in out.iter_mut().zip(&row[128..]) {
                        *v += weight * x;
                    }
                }
                out.map(|x| x / sum)
            };
            let cos = crate::cpu_ref::compare(&attention(&rows), &attention(&decoded)).1;
            worst = worst.min(cos);
        }
        println!("min head cosine={worst}");
        assert!(worst >= 0.995);
    }
    #[test]
    fn high_position_rope() {
        for p in (262144..1048576).step_by(257).chain([1048575]) {
            for v in crate::ondevice_attn::divisors() {
                let (s, c) = crate::ondevice_attn::sincos(crate::ondevice_ops::div(p as f32, v));
                let (sr, cr) = (p as f32 / v).sin_cos();
                assert!((s - sr).abs().max((c - cr).abs()) < 1e-5);
            }
        }
    }
}
