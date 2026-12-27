// One LoFi cycle issues 2048 FMAs per compute tile. Report useful FLOPs.
pub fn projection_ops(rows: u64) -> u64 {
    (0..4).map(|p| {
        let (n,k) = tt_muse::schedule::shape(p<<26);
        2*rows*u64::from(n)*u64::from(k)
    }).sum()
}

pub fn projection_cycles(rows: u64, phases: [u64;4]) -> u64 {
    phases.into_iter().enumerate().map(|(p,f)| {
        let (n,k) = tt_muse::schedule::shape((p as u32)<<26);
        rows*u64::from(n)*u64::from(k)*f
    }).sum::<u64>().div_ceil(120*2048)
}

pub fn pairs(first: u64, n: u64, local: bool) -> u64 {
    let triangle = |x: u64| x*(x+1)/2;
    let prefix = |x: u64| triangle(x) - if local {triangle(x.saturating_sub(2048))} else {0};
    prefix(first+n)-prefix(first)
}

pub fn executed_pairs(first: u64, n: u64, local: bool) -> u64 {
    assert_eq!((first%64,n%64),(0,0));
    (first/64..(first+n)/64).map(|b| {
        let lo = if local { b.saturating_sub(32) } else { 0 };
        (b+1-lo)*64*64
    }).sum()
}
