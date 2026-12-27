//! Resident panel throughput. Excludes weight DMA, transport and argmax.
#[tt_bare::tile(module = "src/hw_nvfp4.rs", module = "examples/probes/dot.rs")]
pub mod replay {
    #[brisc]
    fn r0(_t: u32, k: u32) -> u32 {
        dot::run::<0>(k)
    }
    #[ncrisc]
    fn r1(_t: u32, k: u32) -> u32 {
        dot::run::<1>(k)
    }
    #[trisc0]
    fn r2(_t: u32, k: u32) -> u32 {
        dot::run::<2>(k)
    }
    #[trisc1]
    fn r3(_t: u32, k: u32) -> u32 {
        dot::run::<3>(k)
    }
    #[trisc2]
    fn r4(_t: u32, k: u32) -> u32 {
        dot::run::<4>(k)
    }
}
fn main() -> tt_bare::Result<()> {
    let mut d = tt_bare::Device::open()?;
    replay(&mut d, &[0; 120])?;
    // Each vector replays direct_dot on the same compressed panel.
    // Count the shared weight bytes only once per output group.
    for streams in [1, 4, 8] {
        for k in [8, 13, 39] {
            for _ in 0..3 {
                let out = replay(&mut d, &[k | streams << 8; 120])?;
                let cycles = out.iter().flatten().copied().max().unwrap();
                println!(
                    "streams={streams} K={} cycles={} GB/s={:.3}",
                    k * 512,
                    cycles,
                    120. * 128. * k as f32 * 18432. * 1.35 / cycles as f32
                );
            }
        }
    }
    Ok(())
}
