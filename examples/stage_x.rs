use tt_bare::{Device, Memory, Tiles};
#[tt_bare::tile(module = "src/hw_nvfp4.rs")]
mod stage_x_probe {
    #[trisc0]
    fn load(_: u32, _: u32) -> u32 {
        hw_nvfp4::load_pair(0x10000, 0x14000);
        unsafe {
            tt::Semaphore::new(tt::Local::new(0x20000, 64).unwrap())
                .unwrap()
                .swap(1);
        }
        0
    }
    #[trisc2]
    fn pack(_: u32, _: u32) -> u32 {
        unsafe {
            tt::Semaphore::new(tt::Local::new(0x20000, 64).unwrap())
                .unwrap()
                .wait(1);
        }
        hw_nvfp4::tile_x(0x30000);
        0
    }
}
fn main() -> tt_bare::Result<()> {
    let mut d = Device::open()?;
    let x: Vec<_> = (0..8192u32)
        .map(|i| 0x30000000 + (i << 16) + (i % 3 + 1) * 0x4000)
        .collect();
    let bytes: Vec<_> = x.iter().copied().flat_map(u32::to_le_bytes).collect();
    let mut y = vec![0; 65536];
    unsafe {
        d.write_memory(Memory::L1(0), 0x10000, &bytes)?;
        d.write_memory(Memory::L1(0), 0x20000, &[0; 64])?;
        d.write_memory(Memory::L1(0), 0x30000, &y)?;
    }
    stage_x_probe_on(&mut d, Tiles::new(0..1)?, &[0; 120])?;
    unsafe {
        d.read_memory(Memory::L1(0), 0x30000, &mut y)?;
    }
    let mut bad = 0;
    for (i, v) in x.into_iter().enumerate() {
        let j = (i % 512 / 16 * 1024 + i / 512 * 16 + i % 16) * 2;
        let got = u16::from_le_bytes([y[j], y[j + 1]]);
        let want = ((v + 32767 + ((v >> 16) & 1)) >> 16) as u16;
        if got != want {
            if bad < 20 {
                println!("{i} {got:x} {want:x}");
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0);
    Ok(())
}
