// All tiles participate. Zero [CTRL,CTRL+1152) before the first call,
// then keep the same Rings across operations. Layout is column-major
// by owner (10*column+row), contiguous and padded to 64 B per shard.
pub const CTRL: u32 = 0x110000;
pub const DATA: u32 = 0x20000;
pub const INBOX: u32 = 0x80000;
// Modes 2/3 use zero-padded hidden partials. Modes 4/5 gather QKVG
// and gate/up respectively. Each rank writes its own owner_index slot.
pub const fn shard_bytes(mode: u32) -> u32 {
    let words: u32 = match mode {
        4 => 8704,
        5 => 39936,
        _ => 6656,
    };
    words.div_ceil(120 * 16) * 64
}
pub const fn owner_index(tile: u32) -> u32 {
    tile % 12 * 10 + tile / 12
}

#[cfg(target_arch = "riscv32")]
mod device {
    use super::{super::tt, *};
    use tt::{
        Gather, Group, Local, Mesh,
        Noc::{One, Zero},
        Transfers,
    };
    struct Sum;
    impl tt::Reducer for Sum {
        fn reduce(&self, d: &mut [u32], s: &[u32]) {
            for (x, &y) in d.iter_mut().zip(s) {
                *x = (f32::from_bits(*x) + f32::from_bits(y)).to_bits()
            }
        }
    }
    pub struct Rings {
        row: Group,
        col: Group,
    }
    impl Rings {
        pub unsafe fn new(t: u32) -> Self {
            let make = |m, i| unsafe {
                Group::new(
                    t,
                    m,
                    Local::new(CTRL + i * tt::GROUP_BYTES, tt::GROUP_BYTES).unwrap(),
                )
                .unwrap()
            };
            Self {
                row: make(Mesh::row(t).unwrap(), 0),
                col: make(Mesh::column(t).unwrap(), 1),
            }
        }
        // A pre-barrier protects consumers of the previous generation.
        pub fn torus_broadcast_l1(&mut self, q: &mut Transfers<'_>, root: u32, b: Local) {
            self.row.barrier(q, Zero).unwrap();
            self.col.barrier(q, One).unwrap();
            if self.col.rank() == root / 12 {
                self.row
                    .broadcast(q, Zero, root % 12, b, tt::Broadcast::Multicast(tt::Axis::X))
                    .unwrap();
            }
            self.col
                .broadcast(q, One, root / 12, b, tt::Broadcast::Multicast(tt::Axis::Y))
                .unwrap();
        }
        pub fn torus_reduce_scatter_l1(&mut self, q: &mut Transfers<'_>, b: Local, i: Local) {
            self.row.barrier(q, Zero).unwrap();
            self.row.reduce_scatter(q, Zero, b, i, Sum).unwrap();
            let shard = |v| self.row.mesh().shard(v, self.row.rank()).unwrap();
            self.col.barrier(q, One).unwrap();
            self.col
                .reduce_scatter(q, One, shard(b), shard(i), Sum)
                .unwrap();
        }
        pub fn torus_allgather_l1(&mut self, q: &mut Transfers<'_>, b: Local) {
            let s = self.row.mesh().shard(b, self.row.rank()).unwrap();
            self.col.barrier(q, One).unwrap();
            self.col.all_gather(q, One, s, Gather::Ring).unwrap();
            self.row.barrier(q, Zero).unwrap();
            self.row.all_gather(q, Zero, b, Gather::Ring).unwrap();
        }
        pub fn torus_allreduce_sum_l1(&mut self, q: &mut Transfers<'_>, b: Local, i: Local) {
            self.torus_reduce_scatter_l1(q, b, i);
            self.torus_allgather_l1(q, b);
        }
    }
}
#[cfg(target_arch = "riscv32")]
pub use device::Rings;
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/torus_comm.rs")]
pub mod collective {
    #[brisc]
    fn run(t: u32, a: u32) -> u32 {
        use torus_comm::*;
        unsafe {
            tt::transfers(t, |q| {
                let mut r = Rings::new(t);
                let b = tt::Local::new(DATA, 120 * shard_bytes(a)).unwrap();
                let i = tt::Local::new(INBOX, 120 * shard_bytes(a)).unwrap();
                match a {
                    0 | 1 => r.torus_broadcast_l1(q, 0, tt::Local::new(DATA, 26624 >> a).unwrap()),
                    2 => r.torus_allreduce_sum_l1(q, b, i),
                    3 => r.torus_reduce_scatter_l1(q, b, i),
                    _ => r.torus_allgather_l1(q, b),
                }
            });
        }
        t
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use tt_bare::dataflow::Mesh;
    #[test]
    fn all_coordinates_and_epochs() {
        let mut owners = [false; 120];
        for t in 0..120 {
            let r = Mesh::row(t).unwrap();
            let c = Mesh::column(t).unwrap();
            assert_eq!(r.at(t % 12).unwrap(), t);
            assert_eq!(c.at(t / 12).unwrap(), t);
            assert!(!std::mem::replace(
                &mut owners[owner_index(t) as usize],
                true
            ));
            for root in 0..120 {
                let relay = c.at(root / 12).unwrap();
                assert_eq!(Mesh::row(relay).unwrap().at(root % 12).unwrap(), root);
            }
        }
        const { assert!(DATA + 120 * shard_bytes(5) <= INBOX && INBOX + 120 * shard_bytes(5) <= CTRL) }
        // Simulate a full shard, with an independent contribution at every word.
        let mut x: Vec<Vec<f32>> = (0..120)
            .map(|t| (0..7680).map(|i| (t + i % 113) as f32).collect())
            .collect();
        for (row, reduce) in [(true, true), (false, true), (false, false), (true, false)] {
            let p = if row { 12 } else { 10 };
            let mut written = vec![[false; 120]; 120];
            for step in 0..p - 1 {
                let prev = x.clone();
                for t in 0..120 {
                    let (rank, dir, peer) = if row {
                        (t % 12, 1, t / 12 * 12 + (t + 1) % 12)
                    } else {
                        (t / 12, 9, (t + 108) % 120)
                    };
                    let shard = (rank + p - (step + usize::from(reduce)) * dir % p) % p;
                    let start = if row {
                        10 * shard
                    } else {
                        10 * (t % 12) + shard
                    };
                    for (s, seen) in written[peer]
                        .iter_mut()
                        .enumerate()
                        .skip(start)
                        .take(if row { 10 } else { 1 })
                    {
                        assert!(!std::mem::replace(seen, true));
                        for i in s * 64..s * 64 + 64 {
                            x[peer][i] = prev[t][i] + if reduce { prev[peer][i] } else { 0. };
                        }
                    }
                }
            }
            if reduce && !row {
                for (t, v) in x.iter().enumerate() {
                    let i = owner_index(t as u32) as usize * 64;
                    assert_eq!(v[i], 7140. + 120. * (i % 113) as f32)
                }
            }
        }
        for v in x {
            for (i, a) in v.iter().enumerate() {
                assert_eq!(*a, 7140. + 120. * (i % 113) as f32)
            }
        }
    }
}
