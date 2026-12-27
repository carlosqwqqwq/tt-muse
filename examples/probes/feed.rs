use super::{direct_panel, tt};
pub fn run<const H: u32>(t: u32, a: u32) -> u32 {
    let sem = |addr| unsafe { tt::Semaphore::new(tt::Local::new(addr, 64).unwrap()).unwrap() };
    let gate = tt::Barrier::new(sem(0x21000), sem(0x21040), 4).unwrap();
    let panels = (a >> 2) & 255;
    let start = crate::tt_bare::rdcycle();
    if a & (1 << 16) != 0 {
        direct_panel::run::<H, false, true>(
            gate,
            t,
            0x6000000 + t / 8 * panels * 18432,
            0x60000,
            0x30000,
            (a >> 10) & 63,
            panels,
            a & 3,
        );
    } else {
        direct_panel::run_stream::<H, false, false>(
            gate,
            t,
            0x6000000 + t / 8 * panels * 18432,
            0x60000,
            0x30000,
            (a >> 10) & 63,
            panels,
            a & 3,
            a >> 17,
            0,
        );
    }
    crate::tt_bare::rdcycle().wrapping_sub(start)
}
