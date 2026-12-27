// Broadcast one X slice at a time. Launch completion fences all receivers.
#[tt_bare::kernel]
pub fn distribute(tile: u32, hart: u32, count: u32) -> u32 {
    if tile == 0 && hart == 0 {
        unsafe {
            tt::transfers(tile, |q| {
                for i in 0..=count {
                    let (src, dst, len) = if i == count {
                        (0x4000000, 0x27000, 5120)
                    } else {
                        (0x4010000 + i * 34816, 0x34000 + i * 34816, 34816)
                    };
                    let buf = tt::Local::new(0x10000, len).unwrap();
                    let r = q
                        .read(tt::Noc::Zero, tt::Dram::new(0, src, len).unwrap(), buf)
                        .unwrap();
                    q.wait(r).unwrap();
                    q.multicast(
                        tt::Noc::One,
                        buf,
                        tt::Mesh::ALL,
                        tt::Local::new(dst, len).unwrap(),
                        true,
                        tt::Axis::X,
                    )
                    .unwrap();
                }
            })
        }
    }
    if hart == 0 {
        unsafe {
            for i in 0..4 {
                ((0x29000 + i * 64) as *mut u32).write_volatile(0)
            }
        }
    }
    tile
}
#[tt_bare::tile(module = "src/bfp8_panel.rs")]
pub mod product {
    #[brisc]
    fn role0(t: u32, a: u32) -> u32 {
        bfp8_panel::run::<0>(t, a)
    }
    #[ncrisc]
    fn role1(t: u32, a: u32) -> u32 {
        bfp8_panel::run::<1>(t, a)
    }
    #[trisc0]
    fn role2(t: u32, a: u32) -> u32 {
        bfp8_panel::run::<2>(t, a)
    }
    #[trisc1]
    fn role3(t: u32, a: u32) -> u32 {
        bfp8_panel::run::<3>(t, a)
    }
    #[trisc2]
    fn role4(t: u32, a: u32) -> u32 {
        bfp8_panel::run::<4>(t, a)
    }
}
