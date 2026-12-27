// Only 512-row prefill calls this generator. Keep decode, folded 2D,
// independent BF16 jobs and the BFP4 1M images on their own layouts.
fn peak_attn(engine: &mut String, fpu: &mut String, hw: &mut String) {
    let at = engine
        .find("    // Gather and append new native KV panels")
        .unwrap();
    let end = engine.find("    // Each bank receives").unwrap();
    engine.replace_range(at..end, include_str!("peak_attn_flash.rs.in"));
    engine.insert_str(at, include_str!("peak_attn_io.rs.in"));

    fpu.push_str(include_str!("peak_attn_layout.rs.in"));
    let at = engine.find("    // All 32 queries and both keys").unwrap();
    engine.insert_str(at, include_str!("peak_attn_qk.rs.in"));
    *engine = engine
        .replace(
            "            angles(pos, div);",
            "            flash_angles(pos, div);",
        )
        .replace(
            "            prepare_head(a + i * 512, rot, i < 32)",
            "            data(0x20600, 34)[i as usize] = ops::sum_sq_slice(data(a + i * 512, 128));
        }
        flash_inverse();
        for i in 32..34 {
            flash_head(a + i * 512, data(0x20600, 34)[i as usize], i < 32, rot)",
        );
    fpu.push_str(include_str!("peak_attn_pack.rs.in"));
    fpu.push_str(include_str!("peak_attn_finish.rs.in"));
    fpu.push_str(include_str!("peak_attn_state.rs.in"));
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_FLASH_PRODUCT");
    println!("cargo:rerun-if-changed=src/peak_flash_product.rs.in");
    let warm = prefill_feature("MUSE_BUILD_FLASH_PRODUCT");
    // In the specialized 512-row image the shared matrix setup handles
    // only a projection (32 panels) or the first QK (8). The steady-state
    // PV and QK go through flash_product, so omit their cold-path variants.
    if warm && prefill_feature("MUSE_BUILD_PROJECTION") {
        let key="        let shape = panels << 16 | 64;";
        assert_eq!(hw.matches(key).count(),1);
        *hw=hw.replace(key, r#"        let qk=panels==8;
        let panels=if qk {8u32} else {32u32};
        let first=qk || first;
        let rows=true;
        let shape = panels << 16 | 64;"#);
    }
    fpu.push_str(&format!("\nconst WARM_PRODUCTS:bool={warm};\n"));
    fpu.push_str(include_str!("peak_attn_core.rs.in"));
    // Move SFPU issuance to TRISC0. Its UNPACR replay must be recorded
    // again after each block_exp. Both PV products use the same program.
    let at = hw.find("    // Matrix order interleaves four").unwrap();
    let end = hw
        .find("#[inline(never)]\npub fn pack_p(rows: u32)")
        .unwrap();
    hw.replace_range(at..end, include_str!("peak_attn_exp.rs.in"));
    hw.insert_str(at, include_str!("peak_attn_mask.rs.in"));
    hw.insert_str(at, include_str!("peak_attn_gate.rs.in"));
    hw.insert_str(at, include_str!("peak_flash_product.rs.in"));
    *hw = hw
        .replace(
            "    block_exp, direct_dot,",
            "    prepare_value, flash_product, gate_horner, rotate_queries, mask_dst, pack_flash_p, block_exp, direct_dot,",
        )
        .replace(
            "                if first {\n                    op(0x04000023);",
            "                if first || panels == 4 {\n                    op(0x04000023);",
        );
    let start = hw
        .find("                    let edge = !SHORT && y != 0x54000;")
        .unwrap();
    let end = start
        + hw[start..]
            .find("                } else if SHORT && panels == 4 {")
            .unwrap();
    hw.replace_range(
        start..end,
        "                    // run_wide owns masking and exponentiation.\n",
    );
    *hw = hw.replace(
        "        gate.wait();\n\n        for s in 0..slices {",
        "        if SHORT || !rows || panels > 8 || first { gate.wait(); }

        for s in 0..slices {",
    );
    *hw = hw.replace(
        "        if SHORT || panels != 8 {\n            gate.wait();",
        "        if SHORT || (panels != 8 && !(rows && panels == 4 && !first)) {
            gate.wait();",
    );
    // Only P feeds PV at the active height. KV in SrcA and Q keep
    // the native pitch of 64.
    *hw = hw.replace(
        "let x_shape = if SHORT && fmt > 255 {",
        "let x_shape = if !SHORT && rows {
            panels << 16 | super::super::fpu_attn::p_stride(panels, fmt >> 16)
        } else if SHORT && fmt > 255 {",
    );
    // Configure the packer before the Dst hardware wait, while the
    // matrix product is running. The first QK installs the invariant
    // fields. P restores the output mode and Z stride (70 and 13).
    // The next matrix sets its own destination. PACR accumulation is enabled on subsequent PV.
    *hw = hw
        .replace(
            "                if SHORT && panels != 32 {",
            "                if !first && (SHORT || (rows && panels <= 8)) && panels != 32 {",
        )
        .replace(
            "                    configure(69, y / 16 - 1);\n                    fence();",
            "                    configure(69, y / 16 - 1);
                    if !SHORT { configure(71, (accumulate as u32) << 19); }
                    fence();",
        );
    *hw=hw.replace("            let x = if SHARED {",
            "            let x = if SHARED || panels == 4 {")
        .replace("                if SHARED && s != 0 {",
            "                if panels == 4 && s != 0 { configure(76, (right + 4352) / 16 - 1); }
                if SHARED && s != 0 {")
        .replace("                            pack_rows::<false>(0, 16384)",
            "                            cfg(13, 16384);
                            fence();
                            op(0x5480000f + (s & 1) * 64);
                            // TRISC2 has no live replay between value
                            // packs. AddrMod 3 advances four FP32 rows.
                            unsafe {
                                crate::tt_bare::tensix_seq!(0xb2280004u32, 0x50840000u32, 0x04000083u32);
                                crate::tt_bare::tensix_seq!(repeat 8; 0x41018000u32);
                                for _ in 2..height { op(0x04000080); }
                                crate::tt_bare::tensix_seq!(repeat 7; 0x41018000u32);
                                crate::tt_bare::tensix_seq!(0x41018001u32, 0xa2420008u32, 0xb2280000u32);
                            }")
        .replace("        let height = if TRIM {", "        let height = if TRIM || (rows && panels <= 8 && fmt > 65535) {");
}

// Apply once to each selected prefill module after substituting its
// mask. Enabled by default because unaligned TRISC2 RVV stores to Dst
// can leave future QK scores visible; set MUSE_BUILD_CAUSAL_MASK=0 only
// for historical A/B comparison.
fn peak_causal_mask(hw: &mut String) {
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_CAUSAL_MASK");
    if std::env::var("MUSE_BUILD_CAUSAL_MASK").as_deref() == Ok("0") {
        return;
    }
    let start = hw.find("fn mask_dst(").expect("missing prefill mask");
    let end = start + hw[start..].find("fence();").expect("missing mask fence");
    let fill = "crate::tt_bare::trisc2::rvv::fill_face(";
    assert_eq!(hw[start..end].matches(fill).count(), 1);
    let body = hw[start..end].replace(fill, "mask_fill_aligned(");
    hw.replace_range(start..end, &body);
    let marker = "mod device {";
    let pos = hw.find(marker).expect("missing hw device module") + marker.len();
    hw.insert_str(pos, concat!("\n", include_str!("peak_attn_correct.rs.in")));
}
