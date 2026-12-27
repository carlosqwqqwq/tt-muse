use super::peak_causal_mask;
use super::{patch::*, peak_build, peak_gemm, peak_million};
use std::{fs, path::Path};
#[path = "../src/tail_attn/build.rs"]
mod tail_attn;

pub(super) fn assemble(out: &Path, kernels: &mut String) -> bool {
    // Suffix images share the internal Decode projection stream, attention,
    // barriers and RMS helpers. Isolate their code and memory layout so a
    // suffix change cannot move the 2-D image into the launch mailbox.
    println!("cargo:rerun-if-changed=src/tail_sfpu.rs.in");
    println!("cargo:rerun-if-changed=src/prefill_tail.rs");
    for name in ["peak_vec.rs", "peak_wire.rs", "peak_x.rs"] {
        println!("cargo:rerun-if-changed=src/{name}");
    }
    let suffix = out.join("tail_sfpu");
    fs::create_dir_all(&suffix).unwrap();
    let mut source = read("engine");
    before(
        &mut source,
        "    // Width tag 513 selects",
        include_str!("../src/tail_sfpu.rs.in"),
    );
    fs::write(suffix.join("engine.rs"), source).unwrap();
    println!("cargo:rerun-if-changed=src/tail_dot.rs.in");
    let mut hw = read("hw_nvfp4");
    let start = hw.find("                    for b in 0..4 {\n                        op(0xb2010000 + slot + b * 64);").unwrap();
    let end = start
        + hw[start..]
            .find("                    issue!(0xb2010000);")
            .unwrap();
    hw.replace_range(
        start..end,
        "                    unsafe { dot_group(x + (p - 1) * 256, slot); }\n",
    );
    before(
        &mut hw,
        "    // Row-contiguous decode",
        include_str!("../src/tail_dot.rs.in"),
    );
    // A full 16-row Decode panel uses the same score polynomial and
    // reduction order as Prefill. Share its constant-issue sequence.
    // Only the causal and wrapped SWA edges need tail_packed::edge_row.
    let start = hw.find("    #[inline(never)]\n    pub fn pack_p(").unwrap();
    let end = start + hw[start..].find("    // Dst 384").unwrap();
    hw.replace_range(start..end, "");
    let start = hw
        .find("    #[inline(never)]\n    pub fn block_exp(")
        .unwrap();
    let end = start + hw[start..].find("    // One MVMUL").unwrap();
    let sfpu = include_str!("../src/packed_softmax.rs.in")
        .replace("pack_faces(0x3d000, rows, 64)", "pack_faces(0x3d000, rows)");
    hw.replace_range(start..end, &sfpu);
    println!("cargo:rerun-if-changed=src/tail_pv.rs.in");
    let start = hw
        .find("                    let base = 384 + (y - 0x3f000) / 128;")
        .unwrap();
    let end = start
        + hw[start..]
            .find("                    op(0xa28e0800);")
            .unwrap();
    hw.replace_range(
        start..end,
        r#"                    let base = 384 + (y - 0x3f000) / 128;
                    if accumulate { tail_pv::<false>(base); } else { tail_pv::<true>(base); }
"#,
    );
    before(
        &mut hw,
        "    // Row-contiguous decode",
        include_str!("../src/tail_pv.rs.in"),
    );
    fs::write(suffix.join("hw_nvfp4.rs"), hw).unwrap();

    // Suffix Q is already in the 16-head BF16 face layout at each
    // decoder. Keep re-packing in the original, non-suffix images.
    let mut packed = read("fpu_attn");
    let a = packed
        .find("                for (r, row) in region::<f32>(Q + group * 8192, 2048)")
        .unwrap();
    let b = a + packed[a..]
        .find("                region::<Row>(STATE, 16)")
        .unwrap();
    packed.replace_range(a..b, "");
    println!("cargo:rerun-if-changed=src/tail_packed.rs.in");
    let a = packed.find("                    softmax::<true>(").unwrap();
    let b = a + packed[a..]
        .find("                }\n                if H == 4 && i > 0")
        .unwrap();
    packed.replace_range(
        a..b,
        "                    edge_softmax(bounds, j.first + i * 64);\n",
    );
    // The suffix launcher pre-stages immutable one-block jobs in KV.
    // Preserve the io rendezvous, including the long multi-block path.
    let resume = packed
        .find("                    if TREE && i >= local_blocks {")
        .unwrap();
    packed.insert_str(
        resume,
        "                    if j.address != 0 { io.wait(); continue; }\n",
    );
    for (from, to) in [
        ("block_state(16);", "full_state();"),
        ("if H == 4 && i > 0 {", "if H == 4 && i > 0 && !full {"),
    ] {
        assert_eq!(
            packed.matches(from).count(),
            1,
            "unexpected suffix hook {from}"
        );
        packed = packed.replace(from, to);
    }
    packed.push_str(include_str!("../src/tail_packed.rs.in"));
    println!("cargo:rerun-if-changed=src/tail_mask_test.rs.in");
    let probe = suffix.join("probe");
    fs::create_dir_all(&probe).unwrap();
    let mut edge = packed.clone();
    edge.push_str(include_str!("../src/tail_mask_test.rs.in"));
    fs::write(probe.join("fpu_attn.rs"), edge).unwrap();
    *kernels += &format!(
        r#"#[cfg(test)]
        #[tt_bare::tile(opt="s",inline_threshold=60,unroll_threshold=0,relax=true,lto=true,
            module="src/schedule.rs",module="src/ondevice_ops.rs",module="src/ondevice_attn.rs",
            module="src/hw_nvfp4.rs",module={:?},module="src/prefill_v2.rs",
            module="src/engine.rs")]
        pub mod tail_mask_probe {{
            #[brisc] fn r0(t:u32,a:u32)->u32 {{ t }}
            #[ncrisc] fn r1(t:u32,a:u32)->u32 {{ t }}
            #[trisc0] fn r2(t:u32,a:u32)->u32 {{ t }}
            #[trisc1] fn r3(t:u32,a:u32)->u32 {{ t }}
            #[trisc2] fn r4(t:u32,a:u32)->u32 {{ fpu_attn::tail_probe(t) }}
        }}
"#,
        probe.join("fpu_attn.rs")
    );
    fs::write(suffix.join("fpu_attn.rs"), packed).unwrap();
    println!("cargo:rerun-if-changed=src/tail_fp32.rs.in");
    let mut attn = read("ondevice_attn");
    attn.push_str(include_str!("../src/tail_fp32.rs.in"));
    fs::write(suffix.join("ondevice_attn.rs"), attn).unwrap();
    for (name, packed, cache) in [
        ("tail_sfpu_short", false, "engine::device::DefaultCache"),
        ("tail_sfpu_bfp8", true, "engine::device::DefaultCache"),
        ("tail_sfpu_1m", true, "kv_bfp4::Million"),
    ] {
        *kernels += &format!(
            r#"#[tt_bare::tile(opt={:?},inline_threshold=70,unroll_threshold=0,relax=true,lto=true,
                module="src/schedule.rs",module="src/ondevice_ops.rs",module={:?},
                module={:?},module={:?},module="src/prefill_v2.rs",
                module="src/prefill_tail.rs",module="src/kv_bfp4.rs",module={:?})]
            pub mod {name} {{
"#,
            if packed { "s" } else { "3" },
            suffix.join("ondevice_attn.rs"),
            suffix.join("hw_nvfp4.rs"),
            suffix.join("fpu_attn.rs"),
            suffix.join("engine.rs")
        );
        for (h, role) in ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
            .iter()
            .enumerate()
        {
            *kernels += &format!(
                "#[{role}] fn r{h}(t:u32,a:u32)->u32 {{engine::device::tail_sfpu::run::<{h},{packed},{cache}>(t,a)}}\n"
            );
        }
        *kernels += "}\n";
    }
    // Early matrix_prefill batches still use their original projection
    // and FP32 cache. Give these batches separate attention and scratch
    // space without relinking the general matrix or long-context images.
    println!("cargo:rerun-if-changed=src/tail_prefill.rs.in");
    let fresh = out.join("tail_prefill");
    fs::create_dir_all(&fresh).unwrap();
    let mut short = read("engine");
    let a = short
        .find("    #[inline(never)]\n    fn attention<const H: u32, const WIDTH: u32>(")
        .unwrap();
    let b = short
        .find("    #[inline(never)]\n    pub(crate) fn norm<const H: u32")
        .unwrap();
    short.replace_range(a..b, include_str!("../src/tail_prefill.rs.in"));
    before(
        &mut short,
        "        // The startup launch reserves the image",
        "        if H == 2 { unsafe { crate::tt_bare::tensix::cfg(24, 65535); crate::tt_bare::tensix::cfg(86, 0x100010); crate::tt_bare::tensix::cfg(220, 0); } crate::tt_bare::fence(); }\n",
    );
    println!("cargo:rerun-if-changed=src/tail_stage.rs.in");
    let a = short
        .find("    #[inline(never)]\n    pub(crate) fn stage_x<")
        .unwrap();
    let b = short
        .find("    #[inline(never)]\n    pub(crate) fn prefill<")
        .unwrap();
    short.replace_range(a..b, include_str!("../src/tail_stage.rs.in"));
    // Use resident_pair's pack primitives and single-NoC scatter, with
    // the original 64 owners and two slots per tile in this image.
    for (from, to, n) in [
        (
            "                        } else if matches!(WIDTH, 2 | 3) {\n                            hw_nvfp4::matrix_panels",
            "                        } else if matches!(WIDTH, 2 | 3) || WIDTH == 0 && b <= 32 {\n                            hw_nvfp4::matrix_panels",
            1,
        ),
        (
            "6 | (if b <= 32 { 4 } else { 8 }) << 16,",
            "5 | (if b <= 16 { 2 } else { 4 }) << 16,",
            1,
        ),
        (
            "hw_nvfp4::expand::<H, FAST, WIDTH>(",
            "hw_nvfp4::expand::<H, true, WIDTH>(",
            2,
        ),
        (
            "hw_nvfp4::matrix::<H, FAST>(",
            "hw_nvfp4::matrix::<H, true>(",
            1,
        ),
        (
            "H == 0 && (FAST || matches!(WIDTH, 2 | 3))",
            "H == 0 && (FAST || matches!(WIDTH, 0 | 2 | 3))",
            1,
        ),
        ("if WIDTH == 2 { groups } else { H },", "groups,", 1),
        (
            "} else if !(MATRIX && b >= 256) || p != 2 {",
            "} else if WIDTH == 0 && p == 2 { fresh_mlp::<H>(t,b); } else if !(MATRIX && b >= 256) || p != 2 {",
            1,
        ),
        (
            "} else if WIDTH >= 256 {",
            "} else if WIDTH == 0 || WIDTH >= 256 {",
            1,
        ),
    ] {
        assert_eq!(
            short.matches(from).count(),
            n,
            "unexpected short hook {from}"
        );
        short = short.replace(from, to);
    }
    let a = short.find("            set(12, dst + c / 120 *").unwrap();
    let b = a + short[a..].find("            set(20, xy(dest));").unwrap();
    short.replace_range(
        a..b,
        r#"            let (dest,off) = if part==78 {
                super::super::prefill_tail::fresh_glu(c,group,rows)
            } else {
                (c%64,c/64*0x28000 + group*256)
            };
            set(12,dst + off);
"#,
    );
    // The complete 6656-element rows retain ordered norm reductions.
    // In post-norm the same pass publishes the separately rounded scale.
    let matrix_rows = |source: &mut String| {
        for (from, to) in [
            // tile_x always consumes one complete FP32 group of 16
            // tokens by 512 channels, including the final zero padding.
            ("hw_nvfp4::tile_x(", "super::super::peak_x::tile_x("),
            ("scale(ybase, 6656, s[if p == 1 { 4 } else { 7 }]);", ""),
            (
                "let inv = ops::inverse_rms(ops::sum_sq_slice(y), 6656, kind);",
                "let sum = unsafe { super::super::peak_vec::squares::<true>(y.as_mut_ptr() as u32, data(S,8)[if i%4==1 {4}else{7}]) }; let inv = ops::inverse_rms(sum, 6656, kind);",
            ),
            (
                "let inv = ops::inverse_rms(ops::sum_sq_slice(r), 6656, kind);",
                "let inv = ops::inverse_rms(unsafe { super::super::peak_vec::squares::<false>(rbase, 1.) }, 6656, kind);",
            ),
        ] {
            assert_eq!(
                source.matches(from).count(),
                1,
                "missing short norm hook {from}"
            );
            *source = source.replace(from, to);
        }
    };
    matrix_rows(&mut short);
    fs::write(fresh.join("engine.rs"), short).unwrap();
    let mut hw = read("hw_nvfp4");
    peak_gemm::projection_small(&mut hw);
    before(
        &mut hw,
        "                direct_cfg(119, 0);",
        "                direct_cfg(220, 0);\n",
    );
    peak_build::expansion(&mut hw);
    let mut fresh_hw = hw.clone();
    let mut fresh_fpu = read("fpu_attn");
    tail_attn::fresh_gate(&mut fresh_hw, &mut fresh_fpu);
    fs::write(fresh.join("hw_nvfp4.rs"), fresh_hw).unwrap();
    fs::write(fresh.join("fpu_attn.rs"), fresh_fpu).unwrap();

    *kernels += &format!(
        r#"#[tt_bare::tile(opt="3",inline_threshold=60,unroll_threshold=0,relax=true,lto=true,
            module="src/schedule.rs",module="src/ondevice_ops.rs",module={:?},
            module={:?},module={:?},module="src/prefill_v2.rs",
            module="src/peak_x.rs",module="src/peak_wire.rs",module="src/peak_vec.rs",
            module="src/prefill_tail.rs",module={:?})]
        pub mod tail_prefill {{
"#,
        suffix.join("ondevice_attn.rs"),
        fresh.join("hw_nvfp4.rs"),
        fresh.join("fpu_attn.rs"),
        fresh.join("engine.rs")
    );
    for (h, role) in ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
        .iter()
        .enumerate()
    {
        *kernels += &format!(
            "#[{role}] fn r{h}(t:u32,a:u32)->u32 {{engine::run::<{h},0,false,false,false>(t,a)}}\n"
        );
    }
    *kernels += "}\n";
    // Intermediate packed widths retain flash, both histories, and
    // their existing resident projection modes. A private expansion
    // avoids any relink of the fallback or million-context image.
    let mid = out.join("tail_resident");
    fs::create_dir_all(&mid).unwrap();
    let mut resident = read("engine");
    before(
        &mut resident,
        "        // The startup launch reserves the image",
        "        if H == 2 { unsafe { crate::tt_bare::tensix::cfg(24, 65535); crate::tt_bare::tensix::cfg(86, 0x100010); crate::tt_bare::tensix::cfg(220, 0); } crate::tt_bare::fence(); }\n",
    );
    // A pair uses the same 39 complete 512-channel GLU groups as the
    // early FP32 image. The quad retains the native gate/Up layout.
    resident = resident.replace("} else if WIDTH >= 256 {", "} else if WIDTH >= 128 {");
    let start = resident
        .find("    #[inline(never)]\n    pub(crate) fn stage_x<")
        .unwrap();
    let end = resident
        .find("    #[inline(never)]\n    pub(crate) fn prefill<")
        .unwrap();
    resident.replace_range(start..end, include_str!("../src/tail_stage.rs.in"));
    matrix_rows(&mut resident);
    for (from, to) in [
        ("if WIDTH == 2 { groups } else { H },", "groups,"),
        (
            "} else if !(MATRIX && b >= 256) || p != 2 {",
            "} else if WIDTH == 128 && p == 2 { fresh_mlp::<H>(t,b); } else if !(MATRIX && b >= 256) || p != 2 {",
        ),
    ] {
        assert_eq!(resident.matches(from).count(), 1);
        resident = resident.replace(from, to);
    }
    let a = resident
        .find("            set(12, dst + c / 120 *")
        .unwrap();
    let b = a + resident[a..]
        .find("            set(20, xy(dest));")
        .unwrap();
    resident.replace_range(
        a..b,
        r#"            let (dest,off) = if WIDTH == 128 && part == 78 {
                super::super::prefill_tail::fresh_glu(c,group,rows)
            } else {
                (c%120,c/120*0x28000 + group*256)
            };
            set(12,dst + off);
"#,
    );
    // Generate the common SFPU probability pack and feed the same
    // mask, state, exponent, and Q/K routines as the full-width image.
    let start = hw.find("    #[inline(never)]\n    pub fn pack_p(").unwrap();
    let end = start + hw[start..].find("    // Dst 384").unwrap();
    hw.replace_range(start..end, "");
    let start = hw
        .find("    #[inline(never)]\n    pub fn block_exp(")
        .unwrap();
    let end = start + hw[start..].find("    // One MVMUL").unwrap();
    let sfpu = include_str!("../src/packed_softmax.rs.in")
        .replace("pack_faces(0x3d000, rows, 64)", "pack_faces(0x3d000, rows)");
    hw.replace_range(start..end, &sfpu);
    let mut fpu = read("fpu_attn");
    let warm_pair = peak_million::small_flash(&mut resident, &mut fpu, &mut hw);
    let transfer_module = if warm_pair {
        r#"module="src/projection_schedule.rs","#
    } else {
        tail_attn::resident_attention(&mut resident, &mut fpu, &mut hw);
        ""
    };
    fs::write(mid.join("fpu_attn.rs"), fpu).unwrap();
    fs::write(mid.join("engine.rs"), resident).unwrap();
    peak_causal_mask(&mut hw);
    fs::write(mid.join("hw_nvfp4.rs"), hw).unwrap();
    for (name, width) in [("tail_pair", 128), ("tail_quad", 256)] {
        *kernels += &format!(
            r#"#[tt_bare::tile(opt="s",inline_threshold=55,unroll_threshold=0,relax=true,lto=true,
                {transfer_module}module="src/schedule.rs",module="src/ondevice_ops.rs",module="src/ondevice_attn.rs",
                module={:?},module={:?},module="src/prefill_v2.rs",
                module="src/peak_x.rs",module="src/peak_wire.rs",module="src/peak_vec.rs",
            module="src/prefill_tail.rs",module={:?})]
            pub mod {name} {{
"#,
            mid.join("hw_nvfp4.rs"),
            mid.join("fpu_attn.rs"),
            mid.join("engine.rs")
        );
        for (h, role) in ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
            .iter()
            .enumerate()
        {
            *kernels += &format!(
                "#[{role}] fn r{h}(t:u32,a:u32)->u32 {{engine::run::<{h},{width},true,false,false>(t,a)}}\n"
            );
        }
        *kernels += "}\n";
    }
    warm_pair
}
