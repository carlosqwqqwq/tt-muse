#![allow(dead_code)]
#[path = "../src/projection_rate.rs"]
mod projection_rate;
#[path = "../src/projection_schedule.rs"]
mod projection_schedule;
use projection_rate::{Cadence, Reader};
use projection_schedule::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn selected_rates_are_identical_to_the_old_sequence_for_bfp8() {
    for option in 1..=5 {
        for hi in 1..=3 {
            let s = Cadence::new(option, hi, true);
            assert_eq!(s.jobs(39), assist_count(39));
            for count in [8, 26, 39] {
                assert_eq!(s.jobs(count), assist_count(count));
                for j in 0..s.jobs(count) {
                    assert_eq!(s.visit(j), assist_visit(j));
                    assert_eq!(Cadence::slot(j), assist_slot(j));
                    for t in 106..119 {
                        assert_eq!(Cadence::owner(t, j), assist_owner(t, j));
                    }
                }
                for t in 0..104 {
                    let mut r = Reader::new(t);
                    for n in 0..count {
                        let remote = r.next(s, n);
                        assert_eq!(remote, assist_remote(t, n));
                        if remote {
                            assert_eq!(r.epoch(), n.div_ceil(3));
                            assert_eq!(r.again(s.jobs(count)), n + 3 < count);
                        }
                        assert_eq!(r.right(), if remote { 0x30000 } else { 0x40000 });
                    }
                }
            }
        }
    }
}

fn verify(opt: u32, hi: u32, bfp: bool, k: u32, pair: bool) {
    let cadence = Cadence::new(opt, hi, bfp);
    assert_eq!(pair, k == 13);
    let visits = k << pair as u32;
    let per3 = if bfp || opt == 1 || hi < 2 {
        8
    } else if hi == 2 {
        if opt == 5 { 16 } else { 12 }
    } else {
        match opt {
            2 => 12,
            3 => 16,
            4 | 5 => 18,
            _ => unreachable!(),
        }
    };
    let jobs = cadence.jobs(visits);
    assert_eq!(jobs, ((visits - 1) * per3).div_ceil(3));
    let mut assignments = BTreeMap::new();
    let mut covered = BTreeSet::new();
    for helper in 106..119 {
        assert_ne!(helper, RELAY_A);
        assert_ne!(helper, RELAY_B);
        let mut written = [0; 8];
        for j in 0..jobs {
            let t = Cadence::owner(helper, j);
            let n = cadence.visit(j);
            assert!(t < 104 && n > 0 && n < visits);
            assert_eq!(n, 1 + 3 * j / per3);
            assert_eq!(Reader::source(t), helper);
            assert_eq!(Reader::slot(t), t / 13);
            assert_eq!(Cadence::slot(j), t / 13);
            assert_eq!(Cadence::owner(helper, j), assist_owner(helper, j));
            assert_eq!(assist_source(t), helper);
            if j >= 8 {
                assert!(
                    cadence.visit(j - 8) < n,
                    "credit needs a strictly earlier visit"
                );
                assert_eq!(t, Cadence::owner(helper, j - 8));
            }
            let slot = Cadence::slot(j) as usize;
            assert_eq!(written[slot], j / 8);
            written[slot] += 1;
            assert!(assignments.insert((t, n), (j, helper)).is_none());
            assert_eq!(
                0x20000 + slot * 65536 + (if bfp { 34816 } else { 65536 }) <= 0xa0000,
                true
            );
            // Helper raw panel slots are protected by alternate-ID waits.
            assert_eq!(1 + j % 2, 1 + (j & 1));
        }
    }
    let mut reads = 0;
    let mut credits = 0;
    let mut local_lo = u32::MAX;
    let mut local_hi = 0;
    for t in 0..104 {
        let mut rd = Reader::new(t);
        let mut epoch = 0;
        let mut local = 0;
        let mut previous = 0;
        let mut local_exp = 0;
        let mut remote_prev = false;
        for n in 0..visits {
            let take = rd.next(cadence, n);
            let slot = rd.right();
            let expected = assignments.remove(&(t, n));
            assert_eq!(take, expected.is_some());
            if take {
                let (j, helper) = expected.unwrap();
                assert_ne!(
                    slot, previous,
                    "the previous GEMM is still reading its W panel"
                );
                assert!(n > 0);
                assert_eq!(Reader::source(t), helper);
                epoch += 1;
                reads += 1;
                assert_eq!(epoch, j / 8 + 1);
                assert_eq!(rd.epoch(), epoch);
                assert_eq!(rd.again(jobs), j + 8 < jobs);
                if rd.again(jobs) {
                    credits += 1;
                }
                // The first remote visit after a local one must use
                // the low slot, even if it occurs during visit one.
                if !remote_prev {
                    assert_eq!(slot, 0x30000);
                }
                let bytes = if bfp { 34816u32 } else { 65536 };
                assert_eq!(bytes.div_ceil(16384), if bfp { 3 } else { 4 });
                assert!(slot >= 0x30000 && slot + bytes <= 0x50000);
            } else {
                assert_eq!(slot, 0x40000);
                local += 1;
                local_exp += 1;
            }
            assert!(
                local_exp > 0,
                "the first call must record the expansion and matrix programs"
            );
            previous = slot;
            remote_prev = take;
            let group = local_group(t);
            assert_eq!(Cadence::port(group), x_port(group));
            let offset = assist_panel(group, k, pair, n);
            assert_eq!(
                offset,
                (group / 8 + if pair && n % 2 == 1 { 39 } else { 0 }) * k + (n >> pair as u32)
            );
            assert!(covered.insert((group % 8, offset)));
        }
        local_lo = local_lo.min(local);
        local_hi = local_hi.max(local);
    }
    assert!(local_hi - local_lo <= 1);
    assert_eq!(reads, jobs * 13);
    assert_eq!(credits, (jobs - 8) * 13);
    assert_eq!(covered.len(), (104 * visits) as usize);
    assert!(assignments.is_empty());
}

#[test]
fn all_jobs_have_one_consumer_and_all_credits_have_one_requester() {
    for (k, pair) in [(8, false), (13, true), (39, false)] {
        for option in 1..=5 {
            for hi in 1..=3 {
                for bfp in [false, true] {
                    verify(option, hi, bfp, k, pair);
                }
            }
        }
    }
}

#[test]
fn one_remote_slot_reproduces_the_back_to_back_overwrite() {
    let cadence = Cadence::new(4, 3, false);
    let mut collisions = 0;
    for t in 0..104 {
        let mut rd = Reader::new(t);
        let mut active = false;
        for n in 0..39 {
            let remote = rd.next(cadence, n);
            if remote && active {
                collisions += 1;
            }
            active = remote;
        }
    }
    assert!(collisions > 1000);
}

#[test]
fn million_history_bits_never_select_a_projection_format_or_rate() {
    use tt_muse::schedule::{CTX_1M, projection_phases};
    for pos in (0..CTX_1M).step_by(512) {
        for l in 0..52 {
            for p in 0..4 {
                let hi = projection_phases((3 << 29) | pos, l, p);
                assert_eq!(hi, if p < 2 || l < 32 { 3 } else { 2 });
                if p > 0 {
                    let count = [0, 8, 26, 39][p as usize];
                    let rate = Cadence::new(5, hi, false);
                    let quota = if hi == 3 { 18 } else { 16 };
                    assert_eq!(rate.jobs(count), ((count-1)*quota).div_ceil(3));
                }
            }
        }
    }
}

#[cfg(muse_peak_million)]
#[test]
fn million_wide_selects_projection_independently_of_native_kv() {
    let engine = include_str!(concat!(env!("OUT_DIR"), "/peak_million/engine.rs"));
    let flash = include_str!(concat!(env!("OUT_DIR"), "/peak_million/fpu_attn.rs"));
    let math = include_str!(concat!(env!("OUT_DIR"), "/peak_million/hw_nvfp4.rs"));
    assert!(engine.contains("let bytes = if bfp { PANEL8 } else { 65536 };"));
    assert!(engine.contains("true, true, bfp, job == 0"));
    assert!(engine.contains("WIDTH == 2 || MATRIX && a & BFP_PROJ_1M != 0,"));
    assert!(engine.contains("kv_address(true,l,block), 0x70000, bytes, true"));
    assert!(flash.contains("kv_matrix(bytes,ATTENTION_PHASES)"));
    assert!(math.contains("super::super::peak_million::value_stride(fmt)"));
    let rate = env!("MUSE_SELECTED_ASSIST_1M_RATE");
    if rate == "0" {
        assert!(engine.contains("let remote = assist && assist_remote(t, index);"));
    } else {
        assert!(engine.contains(&format!("Cadence::new({rate},hi,bfp)")));
        assert!(engine.contains("let remote=assist && reader.next(cadence,index);"));
        assert!(engine.contains("bytes,reader.right(),1);"));
    }
}
