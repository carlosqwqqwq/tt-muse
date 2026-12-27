fn order(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then(b.0.cmp(&a.0))
}
use std::collections::HashMap;
#[derive(Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub max_tokens: usize,
    pub stop: Vec<String>,
}
impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.,
            repetition_penalty: 1.,
            presence_penalty: 0.,
            frequency_penalty: 0.,
            seed: None,
            max_tokens: 1024,
            stop: vec![],
        }
    }
}
impl SamplingParams {
    pub fn fast(&self) -> bool {
        self.temperature == 0.
            && self.repetition_penalty == 1.
            && self.presence_penalty == 0.
            && self.frequency_penalty == 0.
    }
    pub fn candidates(&self) -> bool {
        self.temperature > 0.
            && self.repetition_penalty == 1.
            && self.presence_penalty == 0.
            && self.frequency_penalty == 0.
            && std::env::var("MUSE_CANDIDATES").as_deref() != Ok("0")
    }
    pub fn valid(&self) -> bool {
        self.temperature >= 0.
            && self.temperature.is_finite()
            && (0.0..=1.).contains(&self.top_p)
            && (0.0..=1.).contains(&self.min_p)
            && self.repetition_penalty > 0.
            && self.repetition_penalty.is_finite()
            && self.presence_penalty.is_finite()
            && self.frequency_penalty.is_finite()
            && self.stop.iter().all(|s| !s.is_empty())
    }
}
pub struct Sampler<'a> {
    p: &'a SamplingParams,
    rng: [u64; 4],
    counts: HashMap<usize, usize>,
}
impl<'a> Sampler<'a> {
    pub fn new(p: &'a SamplingParams, history: &[usize]) -> Self {
        let mut seed = p.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        // SplitMix64 expands even seed zero into a nonzero state.
        let rng = std::array::from_fn(|_| {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        });
        let mut s = Self {
            p,
            rng,
            counts: HashMap::new(),
        };
        if p.repetition_penalty != 1. || p.presence_penalty != 0. || p.frequency_penalty != 0. {
            for &id in history {
                s.observe(id)
            }
        }
        s
    }
    pub fn observe(&mut self, id: usize) {
        *self.counts.entry(id).or_default() += 1
    }
    fn draw(&mut self) -> f64 {
        let s = &mut self.rng;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        (r >> 11) as f64 / 9007199254740992.
    }
    pub fn sample(&mut self, z: &[f32]) -> usize {
        let p = self.p;
        if p.fast() {
            return z
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
        }
        let mut v: Vec<_> = z.iter().enumerate().map(|(i, &x)| (i, x as f64)).collect();
        for (&i, &n) in &self.counts {
            if let Some((_, x)) = v.get_mut(i) {
                let r = p.repetition_penalty as f64;
                *x = if *x < 0. { *x * r } else { *x / r };
                *x -= p.presence_penalty as f64 + n as f64 * p.frequency_penalty as f64
            }
        }
        self.select(v)
    }

    // All omitted weights are below exp(-7/T). Rank is unchanged.
    // If k or min_p removes the tail, the entire retained set is known.
    // Otherwise certify that the same nucleus boundary holds for every
    // possible omitted mass. Decline ambiguous cases before drawing.
    pub fn shortlist(&mut self, mut v: Vec<(usize, f64)>) -> Option<usize> {
        let p = self.p;
        if v.is_empty()
            || p.temperature <= 0.
            || p.repetition_penalty != 1.
            || p.frequency_penalty != 0.
            || p.presence_penalty != 0.
        {
            return None;
        }
        let k = if p.top_k == 0 {
            202048
        } else {
            p.top_k.min(202048)
        };
        let tail = (-7. / p.temperature as f64).exp();
        if k > v.len() && tail >= p.min_p as f64 {
            v.sort_unstable_by(order);
            let max = v[0].1;
            let weights = || {
                v.iter()
                    .map(|&(_, x)| ((x - max) / p.temperature as f64).exp())
            };
            let sum = weights().sum::<f64>();
            let target = sum * p.top_p as f64;
            // Bound float64 rounding of up to 202048 positive additions.
            let upper = (sum + (k - v.len()) as f64 * tail) * p.top_p as f64 * (1. + 1e-9);
            let mut cumulative = 0.;
            for w in weights() {
                cumulative += w;
                if cumulative >= target {
                    break;
                }
            }
            if cumulative < upper {
                return None;
            }
        }
        Some(self.select(v))
    }
    fn select(&mut self, mut v: Vec<(usize, f64)>) -> usize {
        let p = self.p;
        if p.temperature == 0. {
            return v.iter().min_by(|a, b| order(a, b)).unwrap().0;
        }
        // Positive temperature preserves rank. Scale after subtracting max for stability.
        if p.top_k > 0 && p.top_k < v.len() {
            v.select_nth_unstable_by(p.top_k, order);
            v.truncate(p.top_k)
        }
        v.sort_unstable_by(order);
        let max = v[0].1;
        for (_, x) in &mut v {
            *x = ((*x - max) / p.temperature as f64).exp()
        }
        // Unnormalized softmax has peak 1.
        let end = v.partition_point(|x| x.1 >= p.min_p as f64).max(1);
        let target = v[..end].iter().map(|x| x.1).sum::<f64>() * p.top_p as f64;
        let mut total = 0.;
        let mut n = 0;
        for x in &v[..end] {
            total += x.1;
            n += 1;
            if total >= target {
                break;
            }
        }
        let mut r = self.draw() * total;
        for &(i, x) in &v[..n] {
            r -= x;
            if r < 0. {
                return i;
            }
        }
        v[0].0
    }
}
#[derive(Default)]
pub struct Utf8StreamDecoder(Vec<u8>);
impl Utf8StreamDecoder {
    pub fn push(&mut self, b: &[u8]) -> String {
        self.0.extend(b);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.0) {
                Ok(s) => {
                    out.push_str(s);
                    self.0.clear();
                    break;
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.0[..n]).unwrap());
                    self.0.drain(..n + e.error_len().unwrap_or(0));
                    if e.error_len().is_none() {
                        break;
                    }
                }
            }
        }
        out
    }
}
pub struct StopBuffer<'a> {
    stop: &'a [String],
    buf: String,
    pub stopped: bool,
    pub matched: Option<&'a str>,
}
impl<'a> StopBuffer<'a> {
    pub fn new(stop: &'a [String]) -> Self {
        Self {
            stop,
            buf: String::new(),
            stopped: false,
            matched: None,
        }
    }
    pub fn push(&mut self, s: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.buf.push_str(s);
        if let Some((i, pat)) = self
            .stop
            .iter()
            .filter(|x| !x.is_empty())
            .filter_map(|x| self.buf.find(x).map(|i| (i, x.as_str())))
            .min_by_key(|(i, _)| *i)
        {
            self.stopped = true;
            self.matched = Some(pat);
            self.buf.truncate(i);
            return self.flush();
        }
        let n = self
            .buf
            .char_indices()
            .find(|(i, _)| {
                self.stop
                    .iter()
                    .any(|x| !x.is_empty() && x.starts_with(&self.buf[*i..]))
            })
            .map_or(self.buf.len(), |x| x.0);
        self.buf.drain(..n).collect()
    }
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}
#[test]
fn sampling() {
    let mut p = SamplingParams {
        seed: Some(0),
        ..Default::default()
    };
    let run = |p: &SamplingParams| {
        let mut s = Sampler::new(p, &[0, 0]);
        (0..100)
            .map(|_| s.sample(&[2., 1., 0.]))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(&p), vec![0; 100]);
    for (r, a, b) in [(3., 0., 0.), (1., 1.5, 0.), (1., 0., 0.6)] {
        let q = SamplingParams {
            repetition_penalty: r,
            presence_penalty: a,
            frequency_penalty: b,
            ..p.clone()
        };
        assert_eq!(run(&q), vec![1; 100])
    }
    p.temperature = 2.;
    assert_eq!(run(&p), run(&p));
    assert!(run(&p).contains(&2));
    for (k, t, m) in [(1, 1., 0.), (0, 0.1, 0.), (0, 1., 0.8)] {
        p.top_k = k;
        p.top_p = t;
        p.min_p = m;
        assert_eq!(run(&p), vec![0; 100])
    }
}
#[test]
fn streaming() {
    let mut d = Utf8StreamDecoder::default();
    let stops = ["終了".into(), "STOP".into()];
    let mut b = StopBuffer::new(&stops);
    let s: String = "東京終わり終了漏"
        .bytes()
        .map(|x| b.push(&d.push(&[x])))
        .collect();
    assert_eq!(s, "東京終わり");
    assert!(b.stopped);
    let mut b = StopBuffer::new(&stops);
    assert_eq!(b.push("okST"), "ok");
    assert_eq!(b.flush(), "ST");
}

#[test]
fn shortlist_matches_seeded_full_sampling() {
    let z = [1., -6., 1., -6.00001, 0.5, -0.1, -9., -15.];
    let list = || {
        z.iter()
            .enumerate()
            .filter(|&(_, &x)| x >= -6.)
            .map(|(id, &x)| (id, x as f64))
            .collect()
    };
    for temperature in [0.01, 0.8, 1., 3.] {
        for top_k in [0, 1, 2, 5, 6, 8] {
            for min_p in [0., 0.02, 1.] {
                for top_p in [0., 0.5, 0.95, 1.] {
                    let p = SamplingParams {
                        temperature,
                        top_k,
                        min_p,
                        top_p,
                        seed: Some(45),
                        ..Default::default()
                    };
                    let mut full = Sampler::new(&p, &[]);
                    let mut compact = Sampler::new(&p, &[]);
                    for _ in 0..32 {
                        let got = compact.shortlist(list());
                        if (1..=5).contains(&top_k) {
                            assert!(got.is_some());
                        }
                        assert_eq!(got.unwrap_or_else(|| compact.sample(&z)), full.sample(&z));
                        assert_eq!(compact.rng, full.rng);
                    }
                }
            }
        }
    }
}

#[test]
fn uncovered_tail_and_penalties_do_not_draw() {
    for repetition_penalty in [1., 1.1] {
        let p = SamplingParams {
            temperature: 1.,
            top_k: 0,
            top_p: 1.,
            repetition_penalty,
            seed: Some(2),
            ..Default::default()
        };
        let mut sampler = Sampler::new(&p, &[2]);
        let before = sampler.rng;
        assert!(sampler.shortlist(vec![(2, 0.)]).is_none());
        assert_eq!(before, sampler.rng);
    }
}
