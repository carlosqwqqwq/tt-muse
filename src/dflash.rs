//! DFlash-2 selector and probability-ranked prefix trees. Index zero is the anchor.
use std::io::{self, Write};
pub const L: usize = 15;
pub const K: usize = 16;
pub const R: usize = 256;
pub const BUDGETS: [usize; 5] = [0, 7, 15, 31, 63];
pub type Table = [[[f64; K]; K]; L];
pub struct Draft {
    pub ids: [[usize; K]; L],
    pub scores: [[f32; K]; L],
    pub hidden: [[f32; R]; L],
}
pub fn softmax(x: &mut [f64]) {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.;
    for p in &mut *x {
        *p = (*p - m).exp();
        total += *p;
    }
    for p in x {
        *p /= total;
    }
}
impl Draft {
    pub fn transitions(&self, anchor: usize, temp: f64, pred: &[u8], succ: &[u8]) -> Table {
        self.limited(anchor, temp, pred, succ, L, false)
    }
    pub fn limited(
        &self,
        anchor: usize,
        temp: f64,
        pred: &[u8],
        succ: &[u8],
        depth: usize,
        linear: bool,
    ) -> Table {
        assert!((0.05..=2.0).contains(&temp));
        let row = |data: &[u8], id: usize| -> [f32; R] {
            let bytes = &data[id * R * 2..][..R * 2];
            std::array::from_fn(|i| f32::from_le_bytes([0, 0, bytes[i * 2], bytes[i * 2 + 1]]))
        };
        let mut parent = 0;
        std::array::from_fn(|d| {
            if d >= depth {
                return [[0.; K]; K];
            }
            let selected = parent;
            let s = self.ids[d].map(|id| row(succ, id));
            // The first position has one predecessor (the anchor).
            // Reuse its distribution for all predecessor slots.
            let mut root = [0.; K];
            std::array::from_fn(|p| {
                if d == 0 && p > 0 && !linear {
                    return root;
                }
                if linear && p != selected {
                    return [0.; K];
                }
                let mut h = row(pred, if d == 0 { anchor } else { self.ids[d - 1][p] });
                for (a, b) in h.iter_mut().zip(self.hidden[d]) {
                    *a *= b;
                }
                let mut q = std::array::from_fn(|k| {
                    let mut acc = [0f32; 8];
                    for (a, b) in h
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .zip(s[k].as_chunks::<8>().0.iter())
                    {
                        for j in 0..8 {
                            acc[j] += a[j] * b[j];
                        }
                    }
                    (self.scores[d][k] + acc.iter().sum::<f32>()) as f64 / temp
                });
                softmax(&mut q);
                if d == 0 {
                    root = q;
                }
                if linear {
                    let mut mass = q;
                    for k in 1..K {
                        if let Some(j) = self.ids[d][..k].iter().position(|&x| x == self.ids[d][k])
                        {
                            mass[j] += mass[k];
                            mass[k] = 0.;
                        }
                    }
                    parent = (1..K).fold(0, |a, b| if mass[b] > mass[a] { b } else { a });
                }
                q
            })
        })
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Node {
    pub token: usize,
    pub parent: usize,
    pub depth: usize,
    pub p: f64,
    pub rank: usize,
    pub top1: f64,
    pub top2: f64,
    pub entropy: f64,
    slot: usize,
}
impl Node {
    pub(crate) fn proposal(token: usize, parent: usize, depth: usize) -> Self {
        Self { token, parent, depth, rank: 1, ..Self::default() }
    }
}
#[derive(Debug)]
pub struct Tree(pub Vec<Node>);
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Mode {
    Linear(usize),
    Expected(usize),
    Chain32,
    #[default]
    Dynamic,
}
#[derive(Clone, Copy)]
pub struct Costs {
    pub draft_ms: f64,
    pub search_ms: f64,
    /// Measured times for widths 1,8,16,32,64.
    pub verify_ms: [f64; 5],
}
impl Tree {
    /// Keep the first 15 ranked proposals and insert any missing links
    /// of the greedy chain before filling the remaining budget. The beam
    /// may have pruned a greedy prefix, so replay it independently.
    pub fn preserve_chain(&mut self, chain: Tree) {
        self.insert_chain(chain, 16);
    }
    /// Emit the greedy path first, then the highest probability unused
    /// prefixes. Ranked parents precede children, including ties.
    pub fn chain_first(&mut self, chain: Tree) {
        self.insert_chain(chain, 1);
    }
    fn insert_chain(&mut self, chain: Tree, keep: usize) {
        let mut out = self.0[..keep].to_vec();
        let mut parent = 0;
        for mut node in chain.0.into_iter().skip(1) {
            node.parent = parent;
            parent = out
                .iter()
                .position(|v| v.depth != 0 && v.parent == parent && v.token == node.token)
                .unwrap_or_else(|| {
                    out.push(node);
                    out.len() - 1
                });
        }
        let mut indices: Vec<_> = (0..keep).collect();
        for mut node in self.0.iter().skip(keep).copied() {
            if out.len() >= 64 {
                break;
            }
            node.parent = indices[node.parent];
            let at = out
                .iter()
                .position(|v| v.depth != 0 && v.parent == node.parent && v.token == node.token)
                .unwrap_or_else(|| {
                    out.push(node);
                    out.len() - 1
                });
            indices.push(at);
        }
        self.0 = out;
    }
    /// Conditional hit model fitted on reached parents only. Keep beam
    /// ordering and parent references fixed while scoring each budget.
    pub fn calibrate(&mut self) {
        let raw: Vec<_> = self.0.iter().map(|n| n.p).collect();
        for i in 1..self.0.len() {
            let n = self.0[i];
            let parent = raw[n.parent];
            let conditional = if parent > 0. { raw[i] / parent } else { 0. };
            let z = -0.65826356
                + 1.65147959 * conditional.max(1e-7).ln()
                + 1.15575664 * (n.top1 - n.top2)
                + 0.23407646 * n.entropy
                - 0.03931280 * (n.rank - 1) as f64
                + 1.58656012 * n.depth as f64 / 15.
                + 1.29149011 * parent;
            self.0[i].p = self.0[n.parent].p / (1. + (-z).exp());
        }
    }
    pub fn expected(&self, b: usize) -> f64 {
        self.0[1..=b].iter().map(|n| n.p).sum()
    }
    pub fn choose(&self, c: Costs) -> usize {
        self.choose_from(c, 0..BUDGETS.len())
    }
    // Dynamic has already scored all 15 positions. Compare the three
    // accelerated verifier widths with that same draft and search cost.
    pub fn choose_fast(&self, c: Costs) -> usize {
        self.choose_from(c, 1..4)
    }
    fn choose_from(&self, c: Costs, indices: std::ops::Range<usize>) -> usize {
        let mut best = (0, 0.);
        for i in indices {
            let (b, v) = (BUDGETS[i], c.verify_ms[i]);
            let ms = if b == 0 {
                v
            } else {
                c.draft_ms + c.search_ms + v
            };
            assert!(ms.is_finite() && ms > 0.);
            let j = (1. + self.expected(b)) / ms;
            if j > best.1 {
                best = (b, j);
            }
        }
        best.0
    }
    pub fn mask(&self) -> Vec<u64> {
        assert!(self.0.len() <= 64);
        let mut m = vec![1; self.0.len()];
        for i in 1..m.len() {
            m[i] = m[self.0[i].parent] | (1 << i);
        }
        m
    }
    pub fn child(&self, i: usize, token: usize) -> Option<usize> {
        (i + 1..self.0.len()).find(|&j| self.0[j].parent == i && self.0[j].token == token)
    }
    pub fn accept_tree(&self, argmax: &[usize]) -> (Vec<usize>, usize) {
        assert_eq!(argmax.len(), self.0.len());
        let mut visited = vec![0];
        let mut i = 0;
        while let Some(j) = self.child(i, argmax[i]) {
            visited.push(j);
            i = j;
        }
        (visited, argmax[i])
    }
    pub fn log(&self, w: &mut impl Write, step: usize, visited: &[usize]) -> io::Result<()> {
        for (i, n) in self.0.iter().enumerate().skip(1) {
            writeln!(
                w,
                "{step},{i},{},{},{},{},{},{},{},{},{},{},{}",
                n.parent,
                n.token,
                n.depth,
                n.rank,
                n.top1,
                n.top2,
                n.top1 - n.top2,
                n.entropy,
                self.0[n.parent].p,
                n.p,
                visited.contains(&i) as u8
            )?;
        }
        Ok(())
    }
}
pub const HEADER: &str =
    "step,node,parent,token,depth,rank,p_top1,p_top2,margin,entropy,parent_p,cum_p,accepted";
pub fn beam_search(anchor: usize, ids: &[[usize; K]; L], q: &Table, linear: bool) -> Tree {
    beam_depth(anchor, ids, q, linear, L)
}
pub fn beam_depth(
    anchor: usize,
    ids: &[[usize; K]; L],
    q: &Table,
    linear: bool,
    depth: usize,
) -> Tree {
    let mut pool = Vec::with_capacity(if linear {
        depth + 1
    } else {
        1 + K + (depth - 1) * K * K
    });
    pool.push(Node {
        token: anchor,
        p: 1.,
        ..Node::default()
    });
    let mut beam = vec![0];
    for d in 0..depth {
        let start = pool.len();
        for &parent in &beam {
            let prev = pool[parent];
            let mut prob = q[d][prev.slot];
            // Coalesce duplicate token mass before ranking siblings.
            for k in 1..K {
                if let Some(j) = ids[d][..k].iter().position(|&x| x == ids[d][k]) {
                    prob[j] += prob[k];
                    prob[k] = 0.;
                }
            }
            let mut slots: [usize; K] = std::array::from_fn(|i| i);
            slots.sort_by(|&a, &b| prob[b].total_cmp(&prob[a]));
            let entropy = prob.iter().filter(|&&p| p > 0.).map(|p| -p * p.ln()).sum();
            for (rank, &slot) in slots.iter().enumerate() {
                let token = ids[d][slot];
                if ids[d][..slot].contains(&token) {
                    continue;
                }
                pool.push(Node {
                    token,
                    parent,
                    depth: d + 1,
                    p: prev.p * prob[slot].min(1.),
                    slot,
                    rank: rank + 1,
                    top1: prob[slots[0]],
                    top2: prob[slots[1]],
                    entropy,
                });
                if linear {
                    break;
                }
            }
        }
        if linear {
            beam[0] = start;
            continue;
        }
        beam = (start..pool.len()).collect();
        beam.sort_by(|&i, &j| pool[j].p.total_cmp(&pool[i].p));
        beam.truncate(K);
    }
    if linear {
        return Tree(pool);
    }
    // Stable depth order resolves ties, including rounded q=1 and underflow.
    let mut order: Vec<_> = (0..pool.len()).collect();
    order.sort_by(|&i, &j| pool[j].p.total_cmp(&pool[i].p));
    let mut index = vec![0; pool.len()];
    for (new, &old) in order.iter().enumerate() {
        index[old] = new;
    }
    Tree(
        order
            .into_iter()
            .map(|i| Node {
                parent: index[pool[i].parent],
                ..pool[i]
            })
            .collect(),
    )
}
pub fn build_tree_expected(mut tree: Tree, mode: Mode, costs: Costs) -> Tree {
    let b = match mode {
        Mode::Linear(b) => {
            assert!(matches!(b, 7 | 15));
            b
        }
        Mode::Expected(b) => {
            assert!(BUDGETS[1..].contains(&b));
            b
        }
        Mode::Chain32 => 31,
        Mode::Dynamic => tree.choose(costs),
    };
    assert!(tree.0.len() > b);
    tree.0.truncate(b + 1);
    tree
}
#[cfg(test)]
mod tests {
    use super::*;
    fn tree() -> Tree {
        let mut p = [0.01; K];
        p[0] = 0.85;
        beam_search(99, &[std::array::from_fn(|i| i); L], &[[p; K]; L], false)
    }
    #[test]
    fn calibrated_tree_preserves_ancestry() {
        let mut t = tree();
        t.0.truncate(64);
        let mask = t.mask();
        t.calibrate();
        assert_eq!(mask, t.mask());
        for n in &t.0[1..] {
            assert!((0.0..=t.0[n.parent].p).contains(&n.p));
        }
    }
    #[test]
    fn beam_search_pool() {
        let t = tree();
        assert_eq!(t.0.len(), 3601);
        assert_eq!(t.0[15].depth, 15);
    }
    #[test]
    fn build_tree_expected_mask() {
        let mut t = tree();
        t.0.truncate(64);
        let m = t.mask();
        for (i, n) in t.0.iter().enumerate() {
            assert_eq!(m[i].count_ones() as usize, n.depth + 1);
            assert!(i == 0 || n.parent < i);
            assert!(i == 0 || n.p <= t.0[i - 1].p);
        }
    }
    #[test]
    fn accept_tree() {
        let mut t = tree();
        t.0.truncate(64);
        let mut a = [0; 64];
        a[0] = 1;
        a[16] = 99;
        assert_eq!(t.accept_tree(&a), (vec![0, 16], 99));
    }
    #[test]
    fn fast_width_tracks_probability_mass() {
        let c = Costs {
            draft_ms: 12.8,
            search_ms: 0.49,
            verify_ms: [30.8, 32.1, 35.4, 46.5, 193.56],
        };
        for b in [7, 15, 31] {
            let mut t = tree();
            for (i, n) in t.0.iter_mut().enumerate().skip(1) {
                n.p = if i <= b { 0.05 } else { 0. };
            }
            assert_eq!(t.choose_fast(c), b);
        }
    }
    #[test]
    fn j_score_dynamic() {
        let t = tree();
        let mut c = Costs {
            draft_ms: 10.,
            search_ms: 1.,
            verify_ms: [30., 40., 41., 100., 150.],
        };
        assert_eq!(t.choose(c), 15);
        c.draft_ms = 500.;
        assert_eq!(t.choose(c), 0);
    }
    #[test]
    fn chain_first_on_diffuse_beam() {
        let ids = [std::array::from_fn(|i| i); L];
        let q = [[[1. / 16.; K]; K]; L];
        let mut t = beam_search(99, &ids, &q, false);
        t.chain_first(beam_search(99, &ids, &q, true));
        t.0.truncate(32);
        assert_eq!(t.accept_tree(&[0; 32]).0, (0..16).collect::<Vec<_>>());
        assert!(t.0[16..].windows(2).all(|p| p[0].p >= p[1].p));
        assert_eq!(t.mask()[15], 65535);
    }
    #[test]
    fn chain_survives_diffuse_beam() {
        let ids = [std::array::from_fn(|i| i); L];
        let q = [[[1. / 16.; K]; K]; L];
        let mut tree = beam_search(99, &ids, &q, false);
        tree.preserve_chain(beam_search(99, &ids, &q, true));
        tree.0.truncate(32);
        assert_eq!(tree.accept_tree(&[0; 32]).0.len(), 16);
        assert!(tree.0.iter().enumerate().skip(1).all(|(i, v)| v.parent < i));
    }
    #[test]
    fn bounded_search_matches_full_prefix() {
        let mut d = Draft {
            ids: [std::array::from_fn(|i| i); L],
            scores: [[0.; K]; L],
            hidden: [[1.; R]; L],
        };
        d.ids[1][3] = 1;
        for i in 0..L {
            d.scores[i][i % K] = 1.;
        }
        let b = vec![0; 2 * R * K];
        let full = d.transitions(0, 0.35, &b, &b);
        for linear in [false, true] {
            let reference = beam_search(0, &d.ids, &full, linear);
            for depth in [7, 15] {
                let mode = if linear {
                    Mode::Linear(depth)
                } else {
                    Mode::Expected(depth)
                };
                let q = d.limited(0, 0.35, &b, &b, depth, linear);
                let tree = build_tree_expected(
                    beam_depth(0, &d.ids, &q, linear, depth),
                    mode,
                    Costs {
                        draft_ms: 1.,
                        search_ms: 1.,
                        verify_ms: [1.; 5],
                    },
                );
                assert_eq!(tree.0.len(), depth + 1);
                for (i, (a, b)) in tree.0.iter().zip(&reference.0).enumerate() {
                    assert_eq!(
                        (a.parent, a.token, a.depth, a.p),
                        (b.parent, b.token, b.depth, b.p)
                    );
                    if linear {
                        assert_eq!(a.depth, i);
                    }
                }
            }
        }
    }

    #[test]
    fn selector() {
        let mut d = Draft {
            ids: [std::array::from_fn(|i| i); L],
            scores: [[0.; K]; L],
            hidden: [[1.; R]; L],
        };
        let mut b = vec![0; 2 * R * K];
        b[..2].copy_from_slice(&0x3f80u16.to_le_bytes());
        d.scores[0][0] = 1.;
        let q = d.transitions(0, 0.5, &b, &b);
        assert!((q[0][0][0] / q[0][0][1] - 4f64.exp()).abs() < 1e-10);
        assert_eq!(q[1][1][0], 1. / 16.);
    }
}
