pub fn fp4(n: u8) -> f32 {
    let v = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(n & 7) as usize];
    if n & 8 != 0 { -v } else { v }
}
pub fn fp8(n: u8) -> f32 {
    let e = (n >> 3) & 15;
    let m = n & 7;
    let a = match (e, m) {
        (15, 7) => f32::NAN,
        (0, m) => m as f32 / 512.,
        _ => f32::from_bits(((e as u32 + 120) << 23) | ((m as u32) << 20)),
    };
    if n & 128 != 0 { -a } else { a }
}
pub fn lut() -> Vec<f32> {
    (0..4096)
        .map(|i| fp8((i >> 4) as u8) * fp4(i as u8))
        .collect()
}
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub global: f32,
    pub cols: usize,
}
impl<'a> Matrix<'a> {
    pub fn rows(self) -> usize {
        self.data.len() * 2 / self.cols
    }
    pub fn stride(self) -> usize {
        (self.cols / 16 * 9).next_multiple_of(64)
    }
    pub fn blocks(self, row: usize) -> impl Iterator<Item = (&'a [u8; 8], u8)> {
        let s = row * self.cols / 16;
        let e = s + self.cols / 16;
        self.data[s * 8..e * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(self.scales[s..e].iter().copied())
    }
    pub fn pack(self, row: usize, out: &mut [u8]) {
        for ((b, s), o) in self.blocks(row).zip(out.as_chunks_mut::<9>().0.iter_mut()) {
            o[..8].copy_from_slice(b);
            o[8] = s;
        }
    }
    pub fn values(self, r: usize) -> impl Iterator<Item = f32> {
        self.blocks(r).flat_map(move |(b, s)| {
            b.iter()
                .flat_map(move |&v| [v, v >> 4].map(|n| fp4(n) * fp8(s) * self.global))
        })
    }
}
#[test]
fn formats() {
    assert_eq!(fp4(15), -6.);
    assert_eq!(fp4(8).to_bits(), 1 << 31);
    assert_eq!(fp8(1), 1. / 512.);
    assert_eq!(fp8(8), 1. / 64.);
    assert_eq!(fp8(126), 448.);
    assert_eq!(fp8(254), -448.);
    assert!(fp8(127).is_nan() && fp8(255).is_nan());
    let m = Matrix {
        data: &[0xf1; 8],
        scales: &[56],
        global: 2.,
        cols: 16,
    };
    assert_eq!(m.values(0).take(2).collect::<Vec<_>>(), [1., -12.]);
}

#[test]
fn fp4_times_fp8_has_short_mantissa() {
    // The unscaled FP4 × E4M3 product is exact in FP32.
    for v in lut().into_iter().filter(|v| v.is_finite()) {
        assert_eq!(v.to_bits() & 0xffff, 0);
    }
}
