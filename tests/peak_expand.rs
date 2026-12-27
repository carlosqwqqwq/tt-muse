#[test]
fn all_unpacked_weights_use_disjoint_eight_row_groups() {
    // Model a 512 x 64 panel. Each UNPACR reads 64 contiguous BFP4
    // datums and writes four consecutive Dst16 rows. The next strip
    // cannot overwrite these rows until the packer's epoch advances.
    let mut loaded = [false; 32768];
    for p in 0..8 {
        let slot = (p % 2) * 512;
        let mut dst = [None; 1024];
        for z in 0..64 {
            let input = (p * 64 + z) * 4 * 16;
            assert_eq!(input % 64, 0);
            let out = slot * 16 + (z % 32) * 128 + (z / 32) * 64;
            for face in 0..4 {
                let row = out / 16 + face;
                assert!(row >= slot && row < slot + 256);
                assert!(dst[row].replace((z, face)).is_none());
                for col in 0..16 {
                    assert!(!std::mem::replace(
                        &mut loaded[input + face * 16 + col],
                        true
                    ));
                }
            }
        }
        for b in 0..4 {
            let base = slot + (b % 2) * 128 + (b / 2) * 4;
            let scale = slot + 256 + 4 * b;
            for z in 0..16 {
                for face in 0..4 {
                    let row = base + z * 8 + face;
                    assert_eq!(dst[row], Some((16 * b + z, face)));
                    assert!(dst[scale + face].is_none());
                    // Concurrent UNPACR and SFPU writes must never touch
                    // the same group of 256 rows, even at different rows.
                    let other = slot ^ 512;
                    assert_ne!(row / 256, other / 256);
                    assert_ne!(row / 256, (other + 256) / 256);
                }
            }
        }

        // Channel 0 of SETADCZW sets W, Z. AddrMod 1 increments Y,
        // AddrMod 2 restores it and advances Z after each fourth PACR.
        let mut output = 0;
        for (z0, y0) in [(0, 0), (0, 4), (4, 0), (4, 4)] {
            let mut z = z0;
            let mut y = y0;
            for step in 0..16 {
                let first = (p % 2 * 16384 + z * 32 + y * 1024) / 32;
                assert_eq!(first & 24, 0);
                for interface in 0..4 {
                    let row = first + interface * 8;
                    let expected = (output / 64) * 16 + output % 16;
                    assert_eq!(dst[row], Some((expected, output / 16 % 4)));
                    output += 1;
                }
                if step % 4 == 3 {
                    z += 1;
                    y = y0;
                } else {
                    y += 1;
                }
            }
        }
        assert_eq!(output, 256);
    }
    assert!(loaded.into_iter().all(|v| v));
}

#[test]
fn restore_both_pack_modifiers_after_the_final_pacr() {
    let src = include_str!("../src/peak_pack_fast.rs.in");
    let mut pos = 0;
    for op in [
        "0xb2260001",
        "0xb2271010",
        "0x41020001",
        "0xa2420008",
        "0xb2260000",
        "0xb2270000",
    ] {
        pos += src[pos..].find(op).unwrap() + op.len();
    }
    let src = include_str!("../src/peak_unpack_fast.rs.in");
    assert!(src.contains("direct_cfg(73, 0x13)"));
    assert!(src.contains("0x5420800c"));
    assert!(src.contains("0xa2400006"));
}

#[test]
fn all_two_strip_expansion_interleavings_make_progress() {
    use std::collections::HashSet;
    fn visit(seen: &mut HashSet<[usize; 3]>, s: [usize; 3], stalled: &mut [bool; 3]) {
        if !seen.insert(s) {
            return;
        }
        // Each thread has one input semaphore and a different output.
        // The four events per strip separate passing SEMWAIT, applying
        // SEMGET, finishing all the writes/reads and applying SEMPOST.
        let posted = s.map(|i| i / 4);
        let taken = s.map(|i| (i + 2) / 4);
        let busy = s.map(|i| i % 4 >= 2);
        let count = [
            2 + posted[2] - taken[0],
            posted[0] - taken[1],
            posted[1] - taken[2],
        ];
        assert!(count.iter().all(|&n| n <= 2));
        assert_eq!(
            count.iter().sum::<usize>() + busy.into_iter().filter(|&b| b).count(),
            2
        );
        let mut slot = [false; 2];
        for t in 0..3 {
            if busy[t] {
                assert!(!std::mem::replace(&mut slot[posted[t] % 2], true));
            }
        }
        if s == [32; 3] {
            assert_eq!(count, [2, 0, 0]);
            return;
        }
        let mut can_run = [false; 3];
        for t in 0..3 {
            if s[t] == 32 {
                continue;
            }
            match s[t] % 4 {
                0 if count[t] == 0 => continue,
                1 => {
                    assert!(count[t] > 0);
                    if t > 0 {
                        assert!(posted[t - 1] > posted[t]);
                    } else if posted[0] >= 2 {
                        assert!(posted[2] > posted[0] - 2);
                    }
                }
                3 => assert!(count[(t + 1) % 3] < 2),
                _ => (),
            }
            can_run[t] = true;
            let mut next = s;
            next[t] += 1;
            visit(seen, next, stalled);
        }
        assert!(can_run.contains(&true));
        if can_run.iter().filter(|&&ok| ok).count() == 1 && s.iter().all(|&i| i < 32) {
            stalled[can_run.iter().position(|&ok| ok).unwrap()] = true;
        }
    }

    // SEMINIT overwrites every value and maximum, even after a cold
    // reset or old contents at the four-bit limit. Inside each panel
    // the reachable values are 0..=2, so rollover is impossible.
    let mut seen = HashSet::new();
    let mut stalled = [false; 3];
    visit(&mut seen, [0; 3], &mut stalled);
    assert_eq!(stalled, [true; 3]);
    assert!(seen.contains(&[32; 3]));
    println!("states={}", seen.len());
}

#[test]
fn expansion_semaphores_only_wait_for_their_producer() {
    let src = include_str!("../src/peak_expand.rs.in");
    for (unit, cond, input, output) in [(3, 1, 2, 0), (8, 11, 0, 1), (2, 3, 1, 2)] {
        let before = 0xa6010001u32 | (4 << input);
        let acquire = 0xa5000000u32 | (4 << input);
        let drain = 0xa2010000u32 | (0x8000 << unit) | (1 << cond);
        let publish = 0xa4000000u32 | (4 << output);
        for (x, y) in [(before, acquire), (drain, publish)] {
            assert!(src.contains(&format!("0x{x:08x}u32, 0x{y:08x}u32")));
        }
    }
    assert!(src.contains("0xa3200004u32, 0xa3200008u32, 0xa3220010u32"));
}
