// Build-time selection of the prefill attention softmax arithmetic.
// With MUSE_BUILD_SOFTMAX unset, build.rs keeps the bit-exact
// deg3_fastpack schedule for the 512-row resident/regular images and
// uses the one-pass pipeline for the long and seed layer images.
// MUSE_BUILD_SOFTMAX=stock and deg3_fastpack preserve the previous
// alternatives exactly; 1pass forces the one-pass arithmetic globally.
use std::env;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Stock,
    Deg3,
    Deg3Fastpack,
    Deg2,
    OnePass,
    Schraudolph,
    Sfparecip,
}

// Explicit softmax experiments retain their own arithmetic. Only the
// default split schedule has the one-pass source needed for global.
pub fn maxless() -> String {
    env::var("MUSE_BUILD_MAXLESS").unwrap_or_else(|_| {
        if env::var_os("MUSE_BUILD_SOFTMAX").is_none() && super::prefill_feature("MUSE_BUILD_PIPE_FLASH") {
            "global".into()
        } else {
            "0".into()
        }
    })
}

pub fn mode() -> Mode {
    match env::var("MUSE_BUILD_SOFTMAX").ok().as_deref() {
        None | Some("deg3_fastpack") => Mode::Deg3Fastpack,
        Some("1pass") | Some("fast") | Some("1pass_fast") => Mode::OnePass,
        Some("stock") => Mode::Stock,
        Some("deg3") => Mode::Deg3,
        Some("deg2") => Mode::Deg2,
        Some("schraudolph") => Mode::Schraudolph,
        Some("sfparecip") => Mode::Sfparecip,
        Some("p1_fpu") => panic!("MUSE_BUILD_SOFTMAX=p1_fpu is not implemented in this build"),
        Some(value) => panic!("MUSE_BUILD_SOFTMAX must be stock, deg3, deg3_fastpack, deg2, 1pass, schraudolph or sfparecip, got {value:?}"),
    }
}

fn span(source: &mut String, a: &str, b: &str, body: &str) {
    let start = source
        .find(a)
        .unwrap_or_else(|| panic!("missing softmax anchor {a}"));
    let end = start
        + source[start..]
            .find(b)
            .unwrap_or_else(|| panic!("missing softmax end {b}"));
    source.replace_range(start..end, body);
}

fn one(source: &mut String, old: &str, new: &str) {
    assert_eq!(source.matches(old).count(), 1, "missing softmax hook {old}");
    *source = source.replace(old, new);
}

fn span_record(source: &mut String, body: &str) {
    let fn_at = source
        .find("    fn record_flash_pair() {")
        .unwrap_or_else(|| panic!("missing record_flash_pair"));
    let start = source[..fn_at]
        .rfind("    // Two independent column parities of each face travel through")
        .unwrap();
    let end = fn_at
        + source[fn_at..]
            .find("\n// As in packed_softmax")
            .unwrap();
    source.replace_range(start..end, body);
}

pub fn rewrite(hw: &mut String, fpu: &mut String) {
    rewrite_mode(hw, fpu, mode());
}

pub fn rewrite_mode(hw: &mut String, fpu: &mut String, mode: Mode) {
    for item in [
        "softmax_pack_q.rs.in",
        "softmax_state.rs.in",
        "softmax_record_deg3.rs.in",
        "softmax_record_deg2.rs.in",
        "softmax_pack_p_fast.rs.in",
        "softmax_record_sfparecip.rs.in",
        "softmax_record_schraudolph.rs.in",
    ] {
        println!("cargo:rerun-if-changed=src/{item}");
    }
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_SOFTMAX");
    if mode == Mode::Stock {
        return;
    }
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_DEG2");
    let deg2 = mode == Mode::Deg2
        || (mode == Mode::OnePass && env::var("MUSE_BUILD_DEG2").as_deref() == Ok("1"));
    // Base-2 Q packing and state update are shared by all base-2 modes.
    span(
        fpu,
        "/// Q arrives as contiguous FP32 rows.",
        "\n// The V strip is twice the size of K.",
        include_str!("softmax_pack_q.rs.in"),
    );
    span(
        fpu,
        "/// Streaming equivalent of tt_bare::rvv::softmax_prefill. Its fixed",
        "\n// Both PV halves are retired.",
        include_str!("softmax_state.rs.in"),
    );
    // These modes use L11..L14 for all constants; the old Dst constant
    // stores in block_exp are dead.
    one(
        hw,
        "    imm(0, 0.24022212);\n    issue!(0x7204e0f0);\n    imm(0, core::f32::consts::LN_2);\n    issue!(0x7204e0f2);\n    imm(0, core::f32::consts::LOG2_E);\n    issue!(0x7204e0f4);\n",
        "",
    );
    if deg2 {
        span_record(hw, include_str!("softmax_record_deg2.rs.in"));
        one(
            hw,
            "flash_constants(&[0.088388346, 0.001339529, 0.00967076, 0.05550341]);",
            "flash_constants(&[0.7029348015785217, 0.23985670506954193, 12582912., -115.41560363769531]);",
        );
        one(hw, "0x710a0041u32, 0x71089200u32", "0x710a00e1u32, 0x71089200u32");
        one(hw, "0x91842741u32, 0x91008771u32", "0x91841741u32, 0x91008771u32");
        one(hw, "issue!(0x91842f71); issue!(0x8f000000);", "issue!(0x91841771); issue!(0x8f000000);");
        one(hw, "                op(0x7073e000 + 192 + r);\n", "");
        one(hw, "issue!(0x040001c0)", "issue!(0x04000110)");
        one(
            hw,
            "        let a = g / 2 * 32 + g % 2 * 4;\n        macro_rules! pair {",
            "        let a = g / 2 * 32 + g % 2 * 4;\n        op(0x7073e000 + 192 + r);\n        macro_rules! pair {",
        );
    } else {
        span_record(hw, include_str!("softmax_record_deg3.rs.in"));
        one(
            hw,
            "flash_constants(&[0.088388346, 0.001339529, 0.00967076, 0.05550341]);",
            "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);",
        );
        one(hw, "0x710a0041u32, 0x71089200u32", "0x710a0091u32, 0x71089200u32");
        one(hw, "0x91842741u32, 0x91008771u32", "0x91841741u32, 0x91008771u32");
        one(hw, "issue!(0x91842f71); issue!(0x8f000000);", "issue!(0x91841771); issue!(0x8f000000);");
        one(hw, "                op(0x7073e000 + 192 + r);\n", "");
        one(hw, "issue!(0x040001c0)", "issue!(0x04000130)");
        one(
            hw,
            "        let a = g / 2 * 32 + g % 2 * 4;\n        macro_rules! pair {",
            "        let a = g / 2 * 32 + g % 2 * 4;\n        op(0x7073e000 + 192 + r);\n        issue!(0x75c2e870);\n        macro_rules! pair {",
        );
    }
    let fastpack = matches!(mode, Mode::Deg3Fastpack | Mode::Sfparecip);
    let sfparecip = mode == Mode::Sfparecip;
    let one_pass_mode = matches!(mode, Mode::OnePass | Mode::Schraudolph);
    if fastpack {
        span(
            hw,
            "#[inline(always)]\npub fn pack_flash_p(",
            "\n#[inline(never)]\npub fn pack_p(",
            include_str!("softmax_pack_p_fast.rs.in"),
        );
    }
    if sfparecip {
        span_record(hw, include_str!("softmax_record_sfparecip.rs.in"));
        one(
            hw,
            "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);",
            "flash_constants(&[core::f32::consts::LN_2, 0.2422105073928833, 0.055008284747600555, 12582795.]);",
        );
    }
    if mode == Mode::Schraudolph {
        span_record(hw, include_str!("softmax_record_schraudolph.rs.in"));
        one(
            hw,
            "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);",
            "flash_constants(&[128.0, 0.0, 0.0, 12584314.]);",
        );
        one(hw, "issue!(0x04000130)", "issue!(0x04000070)");
    }
    // Accumulate each odd result directly after storing its parity:
    // removes the wasted face-zero add that the fixed replay carried.
    one(
        hw,
        "                if $face == 3 { issue!(0x850a0200); }\n",
        "                issue!(0x850a0200);\n",
    );
    if one_pass_mode {
        one_pass(hw, fpu);
        println!("cargo:rerun-if-changed=src/softmax_fine.rs.in");
        let variant = maxless();
        if !matches!(variant.as_str(), "" | "0" | "global") {
            assert!(matches!(variant.as_str(), "1" | "fine"), "expected 0, 1, fine or global");
            assert!(mode == Mode::OnePass && !deg2 && env::var("MUSE_BUILD_DEG4").as_deref() != Ok("1"));
            bounded(hw, fpu, variant == "fine");
        }
    }
    if mode == Mode::Deg3Fastpack {
        // Schedule-only changes preserve the baseline bit-exact arithmetic.
        one(fpu,
            "                    if i > begin { rescale_flash(rows); }\n                    zero.wait(tag + 2);\n                    hw::copy_stats(rows, bank);",
            "                    if i > begin { rescale_flash(rows); }\n                    done.wait(tag + 2);\n                    hw::copy_stats(rows, bank);");
        one(hw,
            "    zero.wait(tag + 3);\n    guard.wait(tag + 3);\n    cfg(70, 0x59);",
            "    guard.wait(tag + 3);\n    cfg(70, 0x59);");
    }
}

fn one_pass(hw: &mut String, fpu: &mut String) {
    for item in ["softmax_pack_p_1pass.rs.in", "softmax_pipe_state_1pass.rs.in"] {
        println!("cargo:rerun-if-changed=src/{item}");
    }
    println!("cargo:rerun-if-changed=src/softmax_record_deg4.rs.in");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_DEG4");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PACR_TRUNC");
    if env::var("MUSE_BUILD_DEG4").as_deref() == Ok("1") {
        span_record(hw, include_str!("softmax_record_deg4.rs.in"));
        one(
            hw,
            "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);",
            "flash_constants(&[0.6931471805599453, 0.2402265069591007, 0.055504108664821576, 0.009618129107628477]);",
        );
        one(hw, "issue!(0x04000130);", "issue!(0x04000150);");
    }
    // Fuse m_old into the SFPU max pass with a two-column staged copy.
    span(
        hw,
        "    for g in 0..rows / 4 {\n        let r = g * 4;\n        let a = g / 2 * 32 + g % 2 * 4;\n        // Use a fixed base per group for both maximum reductions.",
        "        op(0x7204e000 + 192 + r - a);",
        r#"    // Mask lane 0 (column 0) and fill the other lanes with -inf so
    // the single-column running maximum can be merged into the
    // lane-wise score maximum before the horizontal reduction.
    unsafe {
        crate::tt_bare::tensix_seq!(
            0x7152000eu32, // L5 = USHORT 14 (keep lane 0 only)
            0x7e000f50u32, // L5 &= L15
            0x79fff555u32, // L5 -= 1
            0x7afe1053u32, // L5 >>= 31 arithmetic
            0x80000560u32  // L6 = ~L5
        );
    }
    imm(7, f32::NEG_INFINITY);
    issue!(0x7e000760); // L6 &= L7 (-inf)
    for g in 0..rows / 4 {
        let r = g * 4;
        let a = g / 2 * 32 + g % 2 * 4;
        // Use a fixed base per group for both maximum reductions.
        op(0xb2010000 + bank + a);
        op(0x7003e000); // L0 = first score vector
        op(0x7073e000 + 192 + r - a); // L7 = staged m_old (2 columns)
        if g == 0 {
            // 7 load/swap pairs + 1 NOP + 3 m_old merge words + 13
            // horizontal-reduction words = 31 replay words.
            issue!(0x040001f3);
            unsafe {
                crate::tt_bare::tensix_seq!(
                    0x93d3e002u32, 0x8f000000u32, 0x93e3e008u32, 0x8f000000u32,
                    0x93d3e00au32, 0x8f000000u32, 0x93e3e010u32, 0x8f000000u32,
                    0x93d3e012u32, 0x8f000000u32, 0x93e3e018u32, 0x8f000000u32,
                    0x93d3e01au32, 0x8f000000u32
                );
            }
            issue!(0x8f000000);
            // Merge staged m_old in lane 0 only; all other lanes are
            // -inf so the horizontal maximum sees m_old once.
            issue!(0x7e000570); // L7 &= L5
            issue!(0x7f000670); // L7 |= L6
            issue!(0x92000071); // L0 = max(L0, L7)
            macro_rules! flash_max {
                ($lanes:literal) => {{
                    issue!(0x94000033);
                    if $lanes >= 2 { issue!(0x94000333); }
                    if $lanes == 4 { issue!(0x94000333); issue!(0x94000333); }
                    issue!(0x92000031); issue!(0x8f000000);
                }};
            }
            flash_max!(1);
            flash_max!(2);
            flash_max!(4);
        } else {
            issue!(0x040001f0);
        }
"#,
    );
    let trunc = env::var("MUSE_BUILD_PACR_TRUNC").as_deref() != Ok("0");
    if !trunc {
        one(
            hw,
            "                if $face == 0 { issue!(0x7c000100); }\n                else { issue!(0x850a0100); }\n                op(0x7214e000 + d);\n                issue!(0x850a0200);\n                op(0x7224e000 + d + 2);\n",
            "                if $face == 0 { issue!(0x7c000100); }\n                else { issue!(0x850a0100); }\n                issue!(0x8e009141); // L4 = BF16 RNE(L1)\n                issue!(0x8e009261); // L6 = BF16 RNE(L2)\n                issue!(0x850a0200);\n                op(0x7244e000 + d);\n                op(0x7264e000 + d + 2);\n",
        );
    }
    span(
        hw,
        "    // T2 wrote beta into columns 0 and 8 of the other bank after",
        "    issue!(0x91000081); issue!(0x8f000000);\n",
        "    // Beta is identically one; only the PV-release ordering gate remains.\n    guard.wait(tag + 2);\n",
    );
    span(
        hw,
        "#[inline(always)]\npub fn pack_flash_p(",
        "\n#[inline(never)]\npub fn pack_p(",
        include_str!("softmax_pack_p_1pass.rs.in"),
    );
    span(
        fpu,
        "/// Streaming equivalent of tt_bare::rvv::softmax_prefill. Its fixed",
        "\n// One 16-bit changed-row mask",
        include_str!("softmax_pipe_state_1pass.rs.in"),
    );
    one(
        fpu,
        "                    let mask = j.prefill_mask(j.first + i * 64);\n                    if mask != 0 {\n                        hw::mask_dst(rows, j.partial, mask == 32, (-1e30f32).to_bits());\n                    }\n                    guard.swap(tag);\n",
        "                    let mask = j.prefill_mask(j.first + i * 64);\n                    if mask != 0 {\n                        hw::mask_dst(rows, j.partial, mask == 32, (-1e30f32).to_bits());\n                    }\n                    if i <= last {\n                        put_m_old(rows, bank);\n                    }\n                    guard.swap(tag);\n",
    );
    one(fpu, "                    put_beta(rows, other);\n", "");
    // T0 finished its exponent SFPU stores; the statistics copy can
    // start immediately instead of waiting for the next QK clear.
    one(
        fpu,
        "                    if i > begin { rescale_flash(rows); }\n                    zero.wait(tag + 2);\n                    hw::copy_stats(rows, bank);",
        "                    if i > begin { rescale_flash(rows); }\n                    done.wait(tag + 2);\n                    hw::copy_stats(rows, bank);",
    );
}

/// Experimental only. The running maximum changes BF16 quantization.
/// Keep the regular arithmetic untouched in a dual build.
pub fn bounded(hw: &mut String, fpu: &mut String, fine: bool) {
    span(hw, "    // Mask lane 0", "    done.swap(tag + 1);", "");
    one(hw, "op(0x7073e000 + 192 + r);\n        issue!(0x75c2e870);",
        "issue!(0x7170c2e8); // L7 = -116, fixed zero reference");
    one(fpu, "                    if i <= last {\n                        put_m_old(rows, bank);\n                    }\n", "");
    one(fpu, "                            state_flash(0, bank);\n", "");
    span(fpu, "                    // High PV is still owned by T2.", "                    if i > begin {\n                        hw::pipe_release(true);", "");
    span(fpu, "                    // Rescale only Q in L1.", "                    done.wait(tag + 2);", "");
    one(fpu, r#""vle32.v v20,({s})", "vle32.v v4,({a})","#, r#""vle32.v v20,({s})","#);
    one(fpu, "vfmacc.vv v24,v20,v4", "vfadd.vv v24,v24,v20");
    one(fpu, ", a=in(reg)STATE + stat_offset(chunk*16,2)", "");
    if fine {
        // UINT16 conversion uses absolute value, so mask before conversion
        // with a finite exponent below the smallest real normalized score.
        one(fpu, "(-1e30f32).to_bits()", "(-116f32).to_bits()");
        let base = hw.find("pub fn block_exp(").unwrap();
        let start = base + hw[base..].find("    if first {").unwrap();
        let end = start + hw[start..].find("        // Once split").unwrap();
        hw.replace_range(start..end, include_str!("softmax_fine.rs.in"));
    }
}
// Global attention has no per-panel rescaling. The matrix packer can
// accumulate P in OUT, which is dead until the final gate. The last
// masked panel must be zeroed before packing either copy of P.
pub fn deferred(hw: &mut String, fpu: &mut String) {
    println!("cargo:rerun-if-changed=src/softmax_accumulate.rs.in");
    println!("cargo:rerun-if-changed=src/softmax_reduce.rs.in");
    // Every global job (including the one-live-row tail) has 32 or 48
    // physical rows. The low PV clear has already drained. Do four groups
    // of exp while low PV runs, then drain stores before authorizing high
    // PV ZEROACC. Even the opposite Dst half can lose a concurrent store.
    one(
        hw,
        r#"    done.swap(tag + 1);
    if !first { zero.wait(tag + 1); }
    for g in 0..rows / 4 {"#,
        r#"    for g in 0..rows / 4 {
        if g == 4 {
            issue!(0xa28e0800);
            drain();
            done.swap(tag + 1);
            if !first { zero.wait(tag + 1); }
        }"#,
    );
    span(
        hw,
        "            // Sum stored FP32",
        "    // Beta is",
        "        ) }\n    }\n",
    );
    span(
        hw,
        "    // The packer is idle between previous PV",
        "// TRISC0 exclusively",
        concat!(
            "    #[inline(always)]\n    ",
            include_str!("softmax_accumulate.rs.in")
        ),
    );
    span(
        fpu,
        "/// Consume the base-2 block numerator",
        "// One 16-bit",
        concat!(
            "#[cfg(target_arch = \"riscv32\")]\n#[inline(never)]\n",
            include_str!("softmax_reduce.rs.in")
        ),
    );
    span(
        fpu,
        "                let groups = rows / 16;\n                // All cold groups",
        "                for i in begin..=last + 1 {",
        "",
    );
    span(
        fpu,
        "                        // The previous statistics",
        "                        hw::pipe_acquire(rows, other, Q, acc);",
        "",
    );
    span(
        fpu,
        "                    hw::copy_stats(rows, bank);",
        "                    if gated < rows",
        r#"                    if mask != 0 { hw::mask_dst(rows, j.partial, mask == 32, 0); }
                    hw::copy_stats(rows, bank, i != begin);
                    guard.swap(tag + 3);
"#,
    );
    one(
        fpu,
        "                finish_flash(g, rows);",
        "                sum_flash(rows);\n                finish_flash(g, rows);",
    );
}
