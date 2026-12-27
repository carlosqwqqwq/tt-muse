//! Full-width traces have exactly the same generated kernels and host
//! argument format as normal runs. Calibration-only images are separate.
#[cfg(muse_peak_profiled)]
#[test]
fn wide_traces_include_the_shared_engine() {
    let built = include_str!(concat!(env!("OUT_DIR"),"/profiled.rs"));
    for name in ["resident_wide","prefill_long_layer","prefill_seed_layer"] {
        if name=="prefill_seed_layer" && !cfg!(muse_seed_layer) {continue}
        let module = |n:&str| {
            let at=built.find(&format!("pub mod {n} {{")).unwrap();
            let start=built[..at].rfind("#[tt_bare::tile(").unwrap();
            &built[start..at]
        };
        let reference=module(name);
        let measured=module(&format!("{name}_trace"));
        for field in ["peak_x","peak_vec","projection_schedule","fpu_attn","hw_nvfp4","peak_embed"] {
            let path=|attrs:&str| attrs.split('"').find(|s|s.ends_with(&format!("/{field}.rs"))).map(String::from);
            assert_eq!(path(reference),path(measured),"{name} {field}");
        }
        assert!(measured.contains("peak_trace/"));
    }
}

#[test]
fn wide_trace_capacity_and_padding() {
    // 2 pre-norm, 3 X, 4 projection, 3 post, 1 attention per layer.
    // Five DFlash taps and a setup and final flush also fit.
    let slots=6144usize/8-5;
    assert!(52*13+5+2<=slots);
    assert!(32*(13+3)+1<=slots);
    assert!(0x158000+4*32768+26624+6144<=0x180000);
    assert!(0x44000+3776<=0x50000);
    let prompt=include_str!("../src/peak_prompt.rs.in");
    assert!(!prompt.contains("r+HIDDEN"),"packed input cannot overwrite trace storage");
}
