// Select only the 512-row path with direct KV multicast. The 128/256
// resident kernels have different job counts and keep their own schedule.
fn span(source: &mut String, a: &str, b: &str, body: &str) {
    let start = source.find(a).unwrap_or_else(|| panic!("missing {a}"));
    let end = start
        + source[start..]
            .find(b)
            .unwrap_or_else(|| panic!("missing {b}"));
    source.replace_range(start..end, body);
}
fn one(source: &mut String, a: &str, b: &str) {
    assert_eq!(source.matches(a).count(), 1, "missing {a}");
    *source = source.replace(a, b);
}

pub fn bank(hw: &mut String) {
    if !hw.contains("fn pipe_prepare(") {
        return;
    }
    // The cold product shares the original matrix prologue. The QK bank
    // bit only applies to the eight-panel shape. Projection is unchanged.
    let start = hw.find("    pub fn matrix_panels<").unwrap();
    let end = start
        + hw[start..]
            .find("    // TRISC0 unpacks, TRISC1 converts")
            .unwrap();
    let mut m = hw[start..end].to_string();
    one(
        &mut m,
        "        let fmt = fmt & 255;",
        "        let qk_bank = if panels == 8 { (fmt >> 8) & 1 } else { 0 };\n        let fmt = fmt & 255;",
    );
    one(
        &mut m,
        "op(0xb2010000 + ((s & 1) << 8));",
        "let b = qk_bank | (s & 1);\n                op(0xb2010000 + (b << 8));",
    );
    one(&mut m, "op(0x10140000 + (s & 1));", "op(0x10140000 + b);");
    hw.replace_range(start..end, &m);
}

pub fn product(engine: &mut String, hw: &mut String, f: &mut String) {
    // The statically known semaphore addresses let rustc fold the local
    // range checks. Keep the checks at dynamic sites. This saves about
    // 700 bytes in the traced image without varying its inline threshold.
    for header in [
        "    pub fn loc(a: u32, n: u32) -> Local {",
        "    pub fn counter(a: u32) -> tt::Semaphore {",
    ] {
        one(engine, header, &format!("    #[inline(always)]\n{header}"));
    }
    for item in ["core", "exp", "state", "product"] {
        println!("cargo:rerun-if-changed=src/peak_pipe_{item}.rs.in");
    }
    // Dispatch once per strip. Zero deliberately produces a single strategy
    // so experiments can isolate the cost of choosing between schedules.
    let minimum = std::env::var("MUSE_BUILD_PIPE_MIN").map_or(0, |value| {
        value
            .parse::<u32>()
            .expect("MUSE_BUILD_PIPE_MIN must be an unsigned panel count")
    });
    let both = match minimum {
        0 | 1 => "true".to_owned(),
        2..=16384 => format!("last - begin >= {}", minimum - 1),
        _ => "false".to_owned(),
    };
    span(
        f,
        "// In long histories rescaling grows sparse.",
        "/// Q arrives as contiguous FP32 rows.",
        r#"// T0 stores either the ordered sum or the eight lane sums of a row.
// T2 consumes the latter during P packing and the following low PV.
// Both harts choose the same policy before entering their panel loop.
#[inline(always)]
pub fn split_sum(rows: u32, ticket: u32, both: bool) -> bool {
    rows >= 32 && ticket >= maximum_ticket(if both { 16 } else { 256 })
}
"#,
    );
    one(
        hw,
        "    prepare_value, flash_product, gate_horner,",
        "    pipe_prepare, pipe_finish, pipe_setup, pipe_claim, pipe_product, pipe_acquire, pipe_release, copy_stats, gate_horner,",
    );
    span(
        hw,
        "    // QK initializes this stream.",
        "// TRISC0 exclusively owns Dst",
        include_str!("peak_pipe_product.rs.in"),
    );
    span(
        hw,
        "    // Load four uniform",
        "#[inline(never)]\npub fn pack_p(",
        include_str!("peak_pipe_exp.rs.in"),
    );
    one(f, "const WARM_PRODUCTS:bool=true;", "");
    span(
        f,
        "/// Streaming equivalent of tt_bare::rvv::softmax_prefill.",
        "// One 16-bit changed-row mask",
        include_str!("peak_pipe_state.rs.in"),
    );
    let start = f.find("pub unsafe fn run_wide<").unwrap();
    let mut c = f.split_off(start);
    span(
        &mut c,
        "    // The math and unpack harts",
        "    use super::{hw_nvfp4 as hw, schedule::",
        "",
    );
    span(
        &mut c,
        "        let progress = sem(15);",
        "        let slot = kv_slot;",
        "        let done = sem(15);\n        let guard = sem(16);\n        let zero = sem(18);\n",
    );
    span(
        &mut c,
        "            let gates = rows;",
        "        }\n        io.wait();",
        include_str!("peak_pipe_core.rs.in"),
    );
    one(&mut c, "PIPE_BOTH_ENDS", &both);
    f.push_str(&c);
}
