use super::tt;

// Four producers unpack row i while TRISC1 consumes row i-1.
// Each lane group has one writer, and every row ends at a barrier.
pub fn expand(i: u32, k: u32, h: u32) {
    unsafe {
        let row = (0x40000 + (i & 1) * 0x4000) as *const u8;
        let out = (0x60000 + (i & 1) * 0x20000) as *mut u32;
        let mut j = h;
        while j < k / 16 {
            let b = row.add((j * 9) as usize);
            let lut = (0x124000 as *const u32).add(b.add(8).read_volatile() as usize * 16);
            let dst = out.add((j * 16) as usize);
            for u in 0..8usize {
                let byte = b.add(u).read_volatile();
                dst.add(2 * u)
                    .write_volatile(lut.add((byte & 15) as usize).read_volatile());
                dst.add(2 * u + 1)
                    .write_volatile(lut.add((byte >> 4) as usize).read_volatile());
            }
            j += 4;
        }
    }
}
pub fn gate() -> tt::Barrier {
    unsafe {
        let sem = |a| tt::Semaphore::new(tt::Local::new(a, 64).unwrap()).unwrap();
        tt::Barrier::new(sem(0x120000), sem(0x120040), 5).unwrap()
    }
}
pub fn helper(tile: u32, arg: u32, h: u32) -> u32 {
    let (rows, k) = super::schedule::shape(arg);
    let g = gate();
    let mut r = tile;
    let mut i = 0;
    while r < rows {
        g.wait();
        expand(i, k, h);
        g.wait();
        r += 120;
        i += 1;
    }
    g.wait();
    g.wait();
    rows
}
