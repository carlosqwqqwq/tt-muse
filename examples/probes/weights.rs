pub fn upload(dev: &mut Device, long: bool) -> tt_bare::Result<()> {
    let ps = if long { PANEL8 } else { 18432 };
    let count = (LAYER_BYTES / 18432) as usize;
    let mut data = vec![0; ps as usize * count];
    for bank in 0..8 {
        let mut seed = bank as u32 + 114;
        for panel in data.chunks_exact_mut(ps as usize) {
            for (n, d) in panel.chunks_exact_mut(4).enumerate() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                // Force a nonzero magnitude. Random sign-only zero
                // nibbles are noncanonical and skipped by the loader.
                let word = match (long, n) {
                    (true, 0..512) => 0x7a7a7a7a + (seed & 0x03030303),
                    (true, _) => seed | 0x41414141,
                    (false, 4096..) => 0x26262626 + (seed & 0x0f0f0f0f),
                    (false, _) => seed | 0x11111111,
                };
                d.copy_from_slice(&word.to_le_bytes());
            }
        }
        unsafe {
            dev.write_memory(
                Memory::Gddr(bank),
                if long { RING } else { BASE } as usize,
                &data,
            )?;
        }
    }
    Ok(())
}

