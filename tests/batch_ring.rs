// Cross-check the group-major producer and the compact partial-sum layout
// in balanced.rs.in. Model one bank, since banks use disjoint tiles.
use tt_muse::schedule::{paired_group, shape};
use std::collections::BTreeSet;

#[test]
fn full_window_partial_destinations_are_unique() {
    let mut bytes = 0u64;
    for p in 0..4 {
        let (m, k) = shape(p << 26);
        let (groups, span) = (m / 512, k / 512);
        let panels = groups * span;
        bytes += u64::from(panels) * 18432 * 8 * 52;
        let mut destinations = BTreeSet::new();
        let mut covered = vec![0; groups as usize];
        for lane in 0..15 {
            let first = lane * panels / 15;
            let end = (lane + 1) * panels / 15;
            for group in first / span..end.div_ceil(span) {
                let begin = group * span;
                let count = end.min(begin + span) - first.max(begin);
                assert!(count > 0);
                covered[group as usize] += count;
                let primary = ((begin + 1) * 15 - 1) / panels;
                let rank = lane - primary;
                let (owner, slot) = if p == 2 {
                    let owner = group % 13;
                    let slot = group % 39 / 13 * 2 + group / 39;
                    assert_eq!(paired_group(owner + slot * 15), group);
                    (owner, slot)
                } else {
                    (group % 15, group / 15)
                };
                let address = if rank == 0 {
                    0x50000 + slot * 16384
                } else {
                    0x70000 + (slot + rank - 1) * 16384
                };
                assert!(destinations.insert((owner, address)));
                assert!(address + 16384 <= if groups == 13 { 0x78000 } else { 0x88000 });
            }
        }
        assert!(covered.iter().all(|&n| n == span));
    }
    assert_eq!(bytes, 14_154_596_352);
    assert_eq!(bytes + 3157 * 13 * 18432, 14_911_064_064);
}

#[test]
fn query_workers_partition_all_heads() {
    for b in [4, 8, 16] {
        let mut workers = BTreeSet::new();
        for root in 0..2 * b {
            let ranks = ((119 - root) / (2 * b)).min(16);
            let mut heads = Vec::new();
            for i in 0..ranks {
                let tile = root + (i + 1) * 2 * b;
                assert!(tile < 120);
                assert!(workers.insert(tile));
                assert_eq!(tile % b, root % b);
                let range = i * 16 / ranks..(i + 1) * 16 / ranks;
                assert!(!range.is_empty() && range.len() <= 8);
                heads.extend(range);
            }
            assert_eq!(heads, (0..16).collect::<Vec<_>>());
        }
        assert_eq!(workers.len(), (120 - 2 * b) as usize);
    }
}

#[test]
fn down_row_pairs_cover_each_panel_once() {
    let mut panels = BTreeSet::new();
    let mut inbox = BTreeSet::new();
    for lane in 0u32..15 {
        let band = lane / 3;
        let span = 8.min(39 - band * 8);
        let cut = |r| r * 13 * span / 3;
        let mut start = cut(lane % 3);
        let end = cut(lane % 3 + 1);
        assert!(end - start <= 35);
        while start < end {
            let owner = (start / span + band * 5) % 13;
            let offset = start % span;
            let len = (span - offset).min(end - start);
            let slot = if offset == 0 { band } else { 5 };
            assert!(inbox.insert((owner, slot)));
            for k in offset..offset + len {
                assert!(panels.insert(owner * 39 + band * 8 + k));
            }
            start += len;
        }
    }
    assert_eq!(panels, (0..507).collect());
    for owner in 0..13 {
        let n = if matches!(owner, 3 | 7 | 12) { 5 } else { 6 };
        for slot in 0..n {
            assert!(inbox.remove(&(owner, slot)));
        }
    }
    assert!(inbox.is_empty());
}

#[test]
fn owner_arrivals_match_the_group_cuts() {
    for (p, expected) in [
        (0, [3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2]),
        (1, [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0]),
        (2, [6, 6, 9, 6, 6, 9, 6, 9, 6, 6, 9, 6, 6, 0, 0]),
        (3, [6, 6, 6, 5, 6, 6, 6, 5, 6, 6, 6, 6, 5, 0, 0]),
    ] {
        let (m, k) = shape(p << 26);
        let mut arrivals = [0; 15];
        for lane in 0..15 {
            let (span, lanes, rotation) = if p == 3 {
                (8.min(39 - lane / 3 * 8), 3, lane / 3 * 5)
            } else {
                (k / 512, 15, 0)
            };
            let total = m / 512 * span;
            let first = lane % lanes * total / lanes;
            let end = (lane % lanes + 1) * total / lanes;
            for g in first / span..end.div_ceil(span) {
                let owner = (g + rotation) % if p >= 2 { 13 } else { 15 };
                arrivals[owner as usize] += 1;
            }
        }
        assert_eq!(arrivals, expected);
    }
}

#[test]
fn live_face_gather_counts() {
    for b in [4u32, 8, 16] {
        let mut counts = [0; 13];
        for t in 0..120 {
            let start = t / b * b;
            if start < 104 {
                for group in start / 8..(start + b).min(104).div_ceil(8) {
                    counts[group as usize] += 1;
                }
            }
        }
        assert_eq!(counts, [if b == 4 { 2 * b } else { b }; 13]);
        assert!(0x88000 + 13 * b * 1024 <= 0xbc000);
    }
}
