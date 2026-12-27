//! Exercise every word of one 64x64 paired activation, including the
//! change in Dst precision after matrix unpack and the BF16 face order.
//! Run only with exclusive access to the card.
use tt_muse::schedule::paired_offset;

#[tt_bare::tile(module = "src/hw_nvfp4.rs")]
mod paired {
    #[trisc0]
    fn load(_t: u32, step: u32) -> u32 {
        unsafe {
            let ready = 0x26000 as *mut u32;
            if step == 0 {
                ready.write_volatile(0);
                return 0;
            }
            for i in 0u32..4096 {
                let gate = (0x3d000000 + (i % 2048) * 0x8000) | (i / 2048) << 31;
                let up = (0x3f000000 + (i % 127) * 0x10000) | (i % 2) << 31;
                ((0x50000 + i * 4) as *mut u32).write_volatile(gate);
                ((0x54000 + i * 4) as *mut u32).write_volatile(up);
            }
            for (i, v) in [
                (1, (1 << 29) | (6 << 17) | (5 << 21)),
                (49, 0),
                (86, 0x100010),
                (70, 1),
                (12, 64 << 16),
                (18, 1),
                (68, 0),
                (40, 0),
                (13, 16384),
            ] {
                ((0xffef0000u32 + i * 4) as *mut u32).write_volatile(v);
            }
            (0xffe40000u32 as *mut u32).write_volatile(0xb2050004);
            hw_nvfp4::load_pair(0x50000, 0x54000);
            core::arch::asm!("fence rw,rw");
            ready.write_volatile(step);
        }
        step
    }
    #[trisc2]
    fn pack(t: u32, step: u32) -> u32 {
        if step == 0 {
            return 0;
        }
        unsafe {
            while (0x26000 as *const u32).read_volatile() != step {}
            core::arch::asm!("fence rw,rw");
            hw_nvfp4::silu(0x30000, 0.75, 0.375);
            let index = ((step - 1) * 120 + t) % 2048;
            ((0x30000 + index * 4) as *const u32).read_volatile()
        }
    }
}
fn main() -> tt_bare::Result<()> {
    let mut device = tt_bare::Device::open()?;
    paired(&mut device, &[0; 120])?;
    let mut packed = Vec::new();
    for step in 1..=18 {
        for result in paired(&mut device, &[step; 120])? {
            assert_eq!(result[2], step);
            packed.extend([result[4] as u16, (result[4] >> 16) as u16]);
        }
    }
    let mut exact = 0;
    let mut worst = 0;
    for i in 0u32..4096 {
        let gate = f32::from_bits((0x3d000000 + (i % 2048) * 0x8000) | (i / 2048) << 31) * 0.75;
        let up = f32::from_bits((0x3f000000 + (i % 127) * 0x10000) | (i % 2) << 31) * 0.375;
        let y = gate * (1. / (1. + (-gate).exp())) * up;
        let bits = y.to_bits();
        let expected = ((bits + 32767 + ((bits >> 16) & 1)) >> 16) as u16;
        let actual = packed[(paired_offset(i / 128) / 2 + i % 128) as usize];
        exact += usize::from(actual == expected);
        worst = worst.max(actual.abs_diff(expected));
    }
    println!("BF16 exact={exact}/4096 worst_ulp={worst}");
    assert!(worst <= 1);
    Ok(())
}
