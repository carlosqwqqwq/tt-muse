// One helper serves eight owners. Assign jobs in strictly increasing
// visit order. Its slot sequence is 0,3,6,1,4,7,2,5 and its inverse
// is the same permutation. The first visit remains local on every tile.
#[derive(Clone, Copy)]
pub struct Cadence(u32);
impl Cadence {
    // 1 is a control matching the old one-in-three cadence. 2 gives
    // BF16 half. 3 and 4 increase only the three-phase quota to two
    // thirds or three quarters. 5 also tries two thirds at two phases.
    #[inline(never)]
    pub const fn new(option: u32, phases: u32, bfp: bool) -> Self {
        // Store jobs per three visits with a fixed-point visit interval.
        // Only the 18-job case needs rounding. j<=235 gives an error
        // <=235/3072, less than the 1/6 distance to the next integer.
        if bfp || option == 1 || phases < 2 {
            Self((8 << 10) + 384)
        } else if option == 2 || (phases == 2 && option != 5) {
            Self((12 << 10) + 256)
        } else if option == 3 || phases == 2 {
            Self((16 << 10) + 192)
        } else {
            Self((18 << 10) + 171)
        }
    }
    #[inline(always)]
    pub const fn visit(self, job: u32) -> u32 {
        1 + ((job * (self.0 & 1023)) >> 10)
    }
    #[inline(always)]
    pub const fn jobs(self, visits: u32) -> u32 {
        // ceil((visits-1) * rate / 3), with a numerator <=684.
        (((visits - 1) * (self.0 >> 10) + 2) * 683) >> 11
    }
    #[inline(always)]
    pub const fn slot(job: u32) -> u32 {
        (3 * job) & 7
    }
    #[inline(always)]
    pub const fn port(owner: u32) -> u32 {
        let i = owner / 8 + owner % 8;
        i - 3 * ((43 * i) >> 7)
    }
    #[inline(always)]
    pub const fn owner(t: u32, job: u32) -> u32 {
        let slot = Self::slot(job);
        let x = t - 96 - slot;
        let lane = if t == 106 {
            12
        } else if x >= 12 {
            x - 12
        } else {
            x
        };
        13 * slot + lane
    }
}

// The NoC hart and the three matrix harts advance independently through
// the same immutable schedule. job is the next epoch for this owner.
pub struct Reader {
    job: u32,
    right: u32,
}
impl Reader {
    #[inline(always)]
    pub const fn new(t: u32) -> Self {
        Self {
            job: Cadence::slot(Self::slot(t)),
            right: 0x40000,
        }
    }
    #[inline(always)]
    pub const fn slot(t: u32) -> u32 {
        (79 * t) >> 10
    }
    #[inline(always)]
    pub const fn source(t: u32) -> u32 {
        let x = t + 1;
        if t - 13 * Self::slot(t) == 12 {
            106
        } else {
            107 + x - 12 * ((43 * x) >> 9)
        }
    }
    #[inline(always)]
    pub fn next(&mut self, cadence: Cadence, n: u32) -> bool {
        let remote = n == cadence.visit(self.job);
        // A local expansion after the previous matrix gate always
        // writes 0x40000. A remote read during the previous GEMM
        // must take the other 64 KiB slot.
        self.right = if remote && self.right == 0x40000 {
            0x30000
        } else {
            0x40000
        };
        self.job += 8 * (remote as u32);
        remote
    }
    #[inline(always)]
    pub const fn epoch(&self) -> u32 {
        self.job / 8
    }
    #[inline(always)]
    pub const fn again(&self, jobs: u32) -> bool {
        self.job < jobs
    }
    #[inline(always)]
    pub const fn right(&self) -> u32 {
        self.right
    }
}
