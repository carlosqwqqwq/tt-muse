fn read_output(dev: &mut Device, case: u32, local_glu: bool) -> tt_bare::Result<Vec<u8>> {
    let (n, count) = match case {
        0 | 1 | 3 => (shape(case << 26).0 as usize * 4, 512),
        2 => (262144, 78),
        4..=6 => (131072, 120),
        7 => (PANEL8 as usize, 120),
        _ => unreachable!(),
    };
    let mut output = vec![0; n * count];
    for (c, row) in output.chunks_exact_mut(n).enumerate() {
        let (tile, addr) = match case {
            0 | 1 | 3 => (c % 120, 0x90000 + c / 120 * 0x28000),
            2 if local_glu => (c % 39 + 13 + c / 39 * 52, 0x90000),
            2 => (c, 0x90000),
            7 => (c, 0x40000),
            _ => (c, 0x50000),
        };
        unsafe {
            dev.read_memory(Memory::L1(tile), addr, row)?;
        }
    }
    assert!(output.iter().filter(|x| **x != 0).count() > output.len() / 4);
    match case {
        2 => assert!(
            output
                .chunks_exact(2)
                .all(|v| (u16::from_le_bytes(v.try_into().unwrap()) & 0x7f80) != 0x7f80)
        ),
        7 => assert!(
            output
                .chunks_exact(PANEL8 as usize)
                .all(|p| !p[..2048].contains(&255))
        ),
        _ => assert!(
            output
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite())
        ),
    }
    Ok(output)
}

