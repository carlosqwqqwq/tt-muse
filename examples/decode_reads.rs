//! Read-only NoC 0 bandwidth with Decode's exact panel and port mapping.
use tt_bare::{Device, TILES, Tiles};

#[tt_bare::kernel(zba_zbb)]
fn reads(t: u32, h: u32, depth: u32) -> u32 {
    if h != 0 {
        return 0;
    }
    use tt::{Dram, Local, Noc::Zero};
    fn clock() -> u32 {
        let c;
        unsafe { core::arch::asm!("rdcycle {}",out(reg)c) }
        c
    }
    let start = clock();
    unsafe {
        tt::transfers_on(t, Zero, |q| {
            let mut tickets = [const { None }; 4];
            for n in 0..4096 {
                let src = Dram::via(
                    t % 8,
                    t / 8 % 3,
                    0x6000000 + (t / 8 * 4096 + n) * 18432,
                    18432,
                )
                .unwrap();
                let dst = Local::new(0xd1800 + n % 24 * 20480, 18432).unwrap();
                tickets[(n % 4) as usize] = Some(q.read(Zero, src, dst).unwrap());
                if depth == 0 {
                    q.barrier()
                } else if n + 1 >= depth {
                    q.wait(tickets[((n + 1 - depth) % 4) as usize].take().unwrap())
                        .unwrap()
                }
            }
        })
    }
    clock().wrapping_sub(start)
}
fn main() -> tt_bare::Result<()> {
    let mut d = Device::open()?;
    let mut kernel = unsafe { d.prepare_kernel(Tiles::ALL, reads_image())? };
    // Depth zero drains each read with a queue barrier.
    for depth in 0..=4 {
        for _ in 0..3 {
            let out = kernel.run(&[depth; TILES])?;
            let cycles = out.iter().map(|x| x[0]).max().unwrap();
            println!(
                "depth={depth} cycles={cycles} GB/s={:.3}",
                120. * 4096. * 18432. * 1.35 / cycles as f32
            );
        }
    }
    Ok(())
}
