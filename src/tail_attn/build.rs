// Private 64-row attention for the 128- and 256-token prefill images.
// Each wave owns complete 64-row query blocks. Freeze the pack, mask,
// height and ticket protocol together so full-width experiments can
// vary their row counts, offsets and ownership independently.
pub fn resident_attention(engine: &mut String, fpu: &mut String, hw: &mut String) {
    for file in [
        "src/tail_attn/build.rs",
        "src/tail_flash.rs.in",
        "src/tail_attn/core.rs.in",
        "src/tail_attn/exp.rs.in",
        "src/tail_attn/finish.rs.in",
        "src/tail_attn/gate.rs.in",
        "src/tail_attn/io.rs.in",
        "src/tail_attn/layout.rs.in",
        "src/tail_attn/mask.rs.in",
        "src/tail_attn/pack.rs.in",
        "src/tail_attn/qk.rs.in",
        "src/tail_attn/state.rs.in",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    let at = engine
        .find("    // Gather and append new native KV panels")
        .unwrap();
    let end = engine.find("    // Each bank receives").unwrap();
    engine.replace_range(at..end, include_str!("../tail_flash.rs.in"));
    engine.insert_str(at, include_str!("io.rs.in"));

    fpu.push_str(include_str!("layout.rs.in"));
    let at = engine.find("    // All 32 queries and both keys").unwrap();
    engine.insert_str(at, include_str!("qk.rs.in"));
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
    fpu.push_str(include_str!("pack.rs.in"));
    fpu.push_str(include_str!("finish.rs.in"));
    fpu.push_str(include_str!("state.rs.in"));
    fpu.push_str(include_str!("core.rs.in"));
    // Move SFPU issuance to TRISC0. Its UNPACR replay must be recorded
    // again after each block_exp. Both PV products use the same program.
    let at = hw.find("    // Matrix order interleaves four").unwrap();
    let end = hw
        .find("#[inline(never)]\npub fn pack_p(rows: u32)")
        .unwrap();
    hw.replace_range(at..end, include_str!("exp.rs.in"));
    hw.insert_str(at, include_str!("mask.rs.in"));
    hw.insert_str(at, include_str!("gate.rs.in"));
    *hw = hw
        .replace(
            "    block_exp, direct_dot,",
            "    gate_horner, rotate_queries, mask_dst, pack_flash_p, block_exp, direct_dot,",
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
    // Only compact P feeds the height-2 PV left operand. KV in
    // SrcA keeps its native pitch of 64. Q is still packed at 64.
    *hw = hw.replace(
        "let x_shape = if SHORT && fmt > 255 {",
        "let x_shape = if !SHORT && rows {
            panels << 16 | super::super::fpu_attn::p_stride(panels, fmt >> 16)
        } else if SHORT && fmt > 255 {",
    );
    // Configure the packer before the Dst hardware wait, while the
    // matrix product is running. The first QK installs the invariant
    // fields. The P pass restores 70, the only field it changes besides
    // the destination. PACR accumulation is enabled on subsequent PV.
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
    *hw = hw
        .replace(
            "            let x = if SHARED {",
            "            let x = if SHARED || panels == 4 {",
        )
        .replace(
            "                if SHARED && s != 0 {",
            "                if panels == 4 && s != 0 { configure(76, (right + 4352) / 16 - 1); }
                if SHARED && s != 0 {",
        )
        .replace(
            "                            pack_rows::<false>(0, 16384)",
            "                            if height == 2 {
                                cfg(13, 16384);
                                fence();
                                op(0x5480000f + (s & 1) * 64);
                                unsafe { crate::tt_bare::tensix::pack_rows::<16, 0>() }
                            } else {
                                pack_rows::<true>((s & 1) * 256, 16384)
                            }",
        )
        .replace(
            "        let height = if TRIM {",
            "        let height = if TRIM || (rows && panels <= 8 && fmt > 65535) {",
        );
}

// Reuse the FP32 Horner program in the early GLU. This image never
// enters flash, so the SFPU gate has exclusive use of both Dst halves.
pub fn fresh_gate(hw: &mut String, fpu: &mut String) {
    let exp = include_str!("exp.rs.in");
    let pos = hw.find("    // Row-contiguous decode").unwrap();
    hw.insert_str(pos, include_str!("gate.rs.in"));
    hw.insert_str(
        pos,
        &exp[..exp.find("    // Two independent column parities").unwrap()],
    );
    let key = "    block_exp, direct_dot,";
    assert_eq!(hw.matches(key).count(), 1);
    *hw = hw.replace(key, "    gate_horner, block_exp, direct_dot,");
    fpu.push_str(include_str!("layout.rs.in"));
}
