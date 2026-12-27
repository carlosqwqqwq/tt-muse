// Compare an independent scalar prefix with the device's balanced cuts,
// row mapping, non-power-of-two reduction, and suffix worker ownership.
use tt_muse::{
    fpu_attn::{Row, merge},
    schedule::batch_range,
};

#[test]
fn packed_global_prefix() {
    for n in [8u32, 16] {
        let heads = 64 / n;
        let slices = 16 / heads;
        let splits = 60 / slices;
        let workers = 120 / (2 * n);
        for pos in [2048u32, 2049, 2065, 2111, 4096, 16384] {
            let mut expected = vec![0f64; (32 * n) as usize];
            let mut actual = vec![f64::NAN; expected.len()];
            for lane in 0..2 * slices {
                let mut parts = Vec::new();
                for rank in 0..splits {
                    let t = rank * 2 * slices + lane;
                    let (start, end) = batch_range(t / (2 * slices), splits, pos.div_ceil(64));
                    let mut states = vec![Row::EMPTY; 64];
                    let mut out = vec![0.; 8192];
                    for r in 0..64u32 {
                        let id = (r / heads * 32 + lane * heads + r % heads) as usize;
                        let key = |k: u32| {
                            let z = (k * 7919 + id as u32 * 101) % 1009;
                            let score = z as f64 / 211.;
                            let value = (z % 31) as f64 / 31. + (id % 32) as f64;
                            (score, value)
                        };
                        let mut sum = 0.;
                        let mut acc = 0.;
                        let mut m = f64::NEG_INFINITY;
                        for k in start * 64..(end * 64).min(pos) {
                            let (score, x) = key(k);
                            let next = m.max(score);
                            let a = (m - next).exp();
                            let b = (score - next).exp();
                            acc = acc * a + x * b;
                            sum = sum * a + b;
                            m = next;
                        }
                        states[r as usize] = Row {
                            max: m as f32,
                            sum: sum as f32,
                            alpha: 1.,
                        };
                        out[r as usize * 128] = acc as f32;
                        if rank == 0 {
                            let (mut sum, mut acc) = (0., 0.);
                            for k in 0..pos {
                                let (score, x) = key(k);
                                sum += score.exp();
                                acc += score.exp() * x;
                            }
                            expected[id] = acc / sum;
                        }
                    }
                    parts.push((states, out));
                }
                let mut step = parts.len().next_power_of_two() / 2;
                while step > 0 {
                    let prev = parts.clone();
                    for (rank, (s, o)) in parts.iter_mut().take(step.max(8)).enumerate() {
                        let peer = rank ^ step;
                        if peer >= prev.len() {
                            continue;
                        }
                        let r = (rank & !(step - 1)) * 8;
                        let end = r + 8 * step.min(8);
                        merge(
                            &mut s[r..end],
                            &mut o[r * 128..end * 128],
                            &prev[peer].0[r..end],
                            &prev[peer].1[r * 128..end * 128],
                        );
                    }
                    step /= 2;
                }
                for t in 0..workers * 2 * n {
                    let rank = t / (2 * n);
                    for h in rank * 16 / workers..(rank + 1) * 16 / workers {
                        let group = t / n % 2;
                        if group * slices + h / heads != lane {
                            continue;
                        }
                        let id = ((t % n) * 32 + group * 16 + h) as usize;
                        let r = ((t % n) * heads + h % heads) as usize;
                        let (s, o) = &parts[r / 8];
                        assert!(actual[id].is_nan());
                        actual[id] = (o[r * 128] / s[r].sum) as f64;
                    }
                }
            }
            for (a, b) in actual
                .as_chunks::<32>()
                .0
                .iter()
                .zip(expected.as_chunks::<32>().0.iter())
            {
                let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
                let argmax = |a: &[f64]| (0..32).max_by(|&i, &j| a[i].total_cmp(&a[j]));
                assert!(dot(a, b) / (dot(a, a) * dot(b, b)).sqrt() >= 0.9999);
                assert_eq!(argmax(a), argmax(b));
                assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.0001));
            }
        }
    }
}
