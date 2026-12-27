//! Public shape policy. Device feature combinations have separate link tests.
#[path = "../src/peak_policy.rs"]
mod policy;
#[allow(dead_code)]
#[path = "../src/peak_stripe.rs"]
mod stripe;

#[test]
fn layer_major_continuation_preserves_precision_and_packed_positions() {
    for mode in [Some("A"),Some("B"),Some("baseline"),Some("H"),None] {
        for pos in [64,511,512,2048,4096,512*63,65536,262144-4096] {
            let expected=matches!(mode,Some("A"|"B")) && pos%512==0;
            assert_eq!(policy::can_append(true,mode,false,pos,pos), expected);
            assert!(!policy::can_append(false,mode,false,pos,pos));
            assert!(!policy::can_append(true,mode,true,pos,pos));
            assert!(!policy::can_append(true,mode,false,pos,pos-1));
        }
    }
}

#[test]
fn one_switch_and_explicit_overrides() {
    for default in [false, true] {
        assert_eq!(policy::enabled(default, None), default);
        assert!(policy::enabled(default, Some("1")));
        assert!(!policy::enabled(default, Some("0")));
        assert_eq!(policy::glu_pipe(default, Some("1")), "1");
        assert_eq!(policy::glu_pipe(default, Some("0")), "0");
    }
    assert_eq!(policy::glu_pipe(true, None), "2");
    assert_eq!(policy::glu_pipe(false, None), "0");
}

#[test]
fn alternate_transports_fit_with_their_compatible_stages() {
    use policy::WideBundle as W;
    let full = W::resolve(true, true, true, true, true);
    assert!(full.cast && full.direct && full.norm && full.assist && full.stream);
    let old_projection = W::resolve(false, true, true, true, true);
    assert!(old_projection.norm && !old_projection.stream && !old_projection.assist);
    for old in [
        W::resolve(true, false, true, true, true),
        W::resolve(true, true, false, true, true),
    ] {
        assert!(old.assist && old.stream && !old.norm);
    }
    let generic = W::resolve(true, true, true, false, true);
    assert!(!generic.cast && !generic.direct && !generic.assist && !generic.norm);
    assert!(generic.stream);
    let unicast = W::resolve(true, true, true, true, false);
    assert!(!unicast.cast && unicast.direct && !unicast.assist && !unicast.norm);
    assert!(!unicast.stream);
}

#[test]
fn default_precision_never_crosses_the_original_boundary() {
    for optimized in [false, true] {
        for mode in [None, Some("baseline")] {
            for n in [0, 512, 1536, 2048, 2560, 3584, 4095, 4096, 16384, 262144] {
                assert_eq!(
                    policy::long(optimized, mode, false, false, n, None),
                    n >= 4096
                );
                assert_eq!(
                    policy::long(optimized, mode, false, true, n, None),
                    n >= 2048
                );
            }
        }
    }
}

#[test]
fn faster_bfp8_crossover_keeps_the_selected_weight_format() {
    for (mode, start) in [("A", 2048), ("B", 2560)] {
        for n in [
            511, 512, 1536, 2047, 2048, 2049, 2559, 2560, 3073, 4095, 4096, 32768, 65536,
        ] {
            let path = |fast| policy::long(fast, Some(mode), false, false, n, None);
            assert_eq!(path(false), n >= 4096);
            assert_eq!(path(true), n >= start);
            for fast in [false, true] {
                assert!(!policy::long(fast, Some(mode), false, false, n, Some("0")));
                assert_eq!(
                    policy::long(fast, Some(mode), false, false, n, Some("1")),
                    n >= 2048
                );
                assert_eq!(policy::long(fast, Some(mode), true, false, n, Some("1")), fast && n >= 2048);
                assert!(!policy::long(fast, Some(mode), true, true, n, None));
            }
        }
    }
}

#[test]
fn hybrid_keeps_h_resident_and_obeys_opt_out() {
    for mode in [None, Some("baseline"), Some("A"), Some("B")] {
        for n in [512, 2048, 2560, 4096, 65536, 1048576] {
            let enabled = match mode {
                Some("A") => n >= 2048,
                Some("B") => n >= 2560,
                _ => false,
            };
            assert_eq!(policy::long(true, mode, true, false, n, None), enabled);
            assert!(!policy::long(true, mode, true, false, n, Some("0")));
        }
    }
}

#[test]
fn hybrid_groups_preserve_all_position_layer_and_control_bits() {
    use tt_muse::schedule::*;
    for chunk in 0..2048 {
        for layer in 0..52 {
            let count = 64.min(2048 - chunk);
            for flags in 0..8 {
                let capture = flags & 1 != 0;
                let last = flags & 2 != 0;
                let mode = BFP_PROJ_1M | ((1 + (flags >> 2)) << 29);
                let a = layer_arg_1m(chunk * 512, count, layer, capture, last, mode);
                assert_eq!(a & 63, count - 1);
                for index in [0, count - 1] {
                    let arg = stripe::chunk_arg(a, index);
                    assert_eq!(unpack_1m(arg), ((chunk + index) * 512, layer + 1));
                    let control = layer_flags_1m(arg);
                    assert_eq!(control >> 25 & 3, capture as u32);
                    assert_eq!(control >> 27 & 1, (last && index == count - 1) as u32);
                    assert_eq!(control >> 28, mode >> 28);
                }
            }
        }
    }
}
