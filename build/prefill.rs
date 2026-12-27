use super::{
    patch::*, peak_assist, peak_build, peak_gemm, peak_million, peak_pipe, peak_policy,
    peak_softmax, peak_trace, phase_hooks,
};
use super::{peak_attn, peak_causal_mask};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
include!("projection_build.rs");

pub(super) fn optimized_prefill() -> bool {
    peak_policy::enabled(true, std::env::var("MUSE_BUILD_PEAK").ok().as_deref())
}

// The global switch controls only validated optimizations. Diagnostic
// counters, changed arithmetic and alternative masks are explicit opt-ins.
pub(super) fn prefill_feature(name: &str) -> bool {
    peak_policy::enabled(optimized_prefill(), std::env::var(name).ok().as_deref())
}

pub(super) fn causal_images(out: &Path, kernels: &mut String) {
    // These native matrix images share the original mask_dst.
    // Generate corrected copies only when explicitly requested.
    println!("cargo:rustc-cfg=muse_causal_mask");
    let path = out.join("aligned_mask/hw_nvfp4.rs");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    // V2 is close to the mailbox limit. A scalar partial face is
    // compact and provides an independent reference for vector masks.
    let hw = peak_build::scalar_mask(read("hw_nvfp4"));
    fs::write(&path, hw).unwrap();
    let src = read("kernels");
    for name in [
        "resident_pair",
        "resident_quad",
        "prefill_bfp4_1m",
        "prefill_bfp4_1m_wide",
        "prefill_2d",
    ] {
        let body = src.find(&format!("pub mod {name} {{")).unwrap();
        let start = src[..body].rfind("#[tt_bare::tile(").unwrap();
        let end = body + src[body..].find("\n}").unwrap() + 2;
        kernels.push_str(&src[start..end].replace("src/hw_nvfp4.rs", path.to_str().unwrap()));
        kernels.push('\n');
    }
}

pub(super) fn assemble(out: &Path, kernels: &mut String, causal: bool, warm_pair: bool) {
    // Keep the size-constrained folded 2D image byte-identical.
    println!("cargo:rustc-check-cfg=cfg(muse_prefill_sfpu)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PREFILL_SFPU");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_L1_GLU");
    println!("cargo:rerun-if-changed=src/l1_glu.rs.in");
    let sfpu_enabled = env::var("MUSE_BUILD_PREFILL_SFPU").as_deref() == Ok("1");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_GLU_PIPE");
    println!("cargo:rerun-if-changed=src/peak_glu.rs.in");
    println!("cargo:rerun-if-changed=src/peak_glu_exp.rs.in");
    let requested_pipe = env::var("MUSE_BUILD_GLU_PIPE").ok();
    println!("cargo:rustc-check-cfg=cfg(muse_phase_profile)");
    println!("cargo:rerun-if-changed=build/phase_hooks.rs");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PHASES");
    let profile = env::var("MUSE_BUILD_PHASES").as_deref() == Ok("1");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_ATTN");
    let attn = prefill_feature("MUSE_BUILD_ATTN");
    for name in [
        "peak_attn_build.rs",
        "peak_attn_gate.rs.in",
        "peak_attn_state.rs.in",
        "peak_attn_finish.rs.in",
        "peak_attn_io.rs.in",
        "peak_attn_core.rs.in",
        "peak_attn_mask.rs.in",
        "peak_attn_exp.rs.in",
        "peak_attn_pack.rs.in",
        "peak_attn_qk.rs.in",
        "peak_attn_flash.rs.in",
        "peak_attn_layout.rs.in",
        "packed_softmax.rs.in",
    ] {
        println!("cargo:rerun-if-changed=src/{name}");
    }
    println!("cargo:rustc-check-cfg=cfg(muse_striped_x)");
    println!("cargo:rerun-if-changed=src/peak_build.rs");
    println!("cargo:rerun-if-changed=src/peak_stripe.rs");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_STRIPE");
    let stripe = prefill_feature("MUSE_BUILD_STRIPE");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PROJECTION");
    for name in [
        "peak_gemm_build.rs",
        "peak_sync.rs.in",
        "projection_setup.rs.in",
        "projection_pack.rs.in",
        "projection.rs.in",
        "projection_schedule.rs",
    ] {
        println!("cargo:rerun-if-changed=src/{name}");
    }
    let proj = prefill_feature("MUSE_BUILD_PROJECTION");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_NORM");
    println!("cargo:rerun-if-changed=src/peak_norm.rs.in");
    println!("cargo:rerun-if-changed=src/peak_vec.rs");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_X");
    for name in ["peak_x.rs", "peak_wire.rs", "peak_stage.rs.in"] {
        println!("cargo:rerun-if-changed=src/{name}");
    }
    let x = prefill_feature("MUSE_BUILD_X");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_DIRECT_O");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_TILE_O");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_ASSIST");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_EXPAND");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_EXPAND_FAST");
    println!("cargo:rerun-if-changed=src/peak_unpack_fast.rs.in");
    println!("cargo:rerun-if-changed=src/peak_pack_fast.rs.in");
    println!("cargo:rerun-if-changed=src/peak_pack.rs.in");
    println!("cargo:rerun-if-changed=src/peak_expand.rs.in");
    let expand = prefill_feature("MUSE_BUILD_EXPAND");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_OVERLAP_X");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_EARLY_X");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_POST_W");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_QG");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_QK_SUM");
    println!("cargo:rustc-check-cfg=cfg(muse_post_w)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PIPE_Y");
    let pipe_y = env::var("MUSE_BUILD_PIPE_Y").as_deref() != Ok("0");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_DIRECT_IO");
    println!("cargo:rerun-if-changed=src/peak_kv.rs.in");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_KV_CAST");
    let plan = peak_policy::WideBundle::resolve(
        proj,
        attn,
        x,
        env::var("MUSE_BUILD_DIRECT_IO").as_deref() != Ok("0"),
        env::var("MUSE_BUILD_KV_CAST").as_deref() != Ok("0"),
    );
    let direct = plan.direct;
    let norm = prefill_feature("MUSE_BUILD_NORM") && (!optimized_prefill() || plan.norm);
    let assist = proj
        && expand
        && (!optimized_prefill() || plan.assist)
        && env::var("MUSE_BUILD_ASSIST").as_deref() != Ok("0");
    let assist_rate = peak_assist::policy(assist, optimized_prefill() && plan.cast);
    let glu_pipe = peak_policy::glu_pipe(
        optimized_prefill() && plan.stream,
        requested_pipe.as_deref(),
    );
    let stream_glu = matches!(glu_pipe, "1" | "2");
    let glu_enabled = prefill_feature("MUSE_BUILD_L1_GLU") || stream_glu;
    let overlap = norm && x && env::var("MUSE_BUILD_OVERLAP_X").as_deref() != Ok("0");
    if optimized_prefill() && !(plan.norm && plan.stream && plan.assist) {
        println!(
            "cargo:warning=512-row mailbox fallback: norm={norm} assist={assist} GLU={glu_pipe} direct={direct} multicast={}",
            plan.cast
        );
    }
    println!("cargo:rustc-check-cfg=cfg(muse_grouped_long)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_GROUPED_LONG");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_FINAL_KV");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PIPE_IO");
    println!("cargo:rerun-if-changed=src/peak_io.rs.in");
    let grouped = stripe && direct && env::var("MUSE_BUILD_GROUPED_LONG").as_deref() != Ok("0");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_SEED");
    println!("cargo:rustc-check-cfg=cfg(muse_seed_layer)");
    println!("cargo:rerun-if-changed=src/peak_seed.rs.in");
    let seed = grouped
        && expand
        && !profile
        && env::var("MUSE_BUILD_FINAL_KV").as_deref() != Ok("0")
        && prefill_feature("MUSE_BUILD_SEED");
    println!("cargo:rerun-if-changed=src/peak_prompt.rs.in");
    println!("cargo:rerun-if-changed=src/peak_embed.rs");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_EMBED");
    println!("cargo:rustc-check-cfg=cfg(muse_compressed_prompt)");
    let compressed = norm
        && grouped
        && !profile
        && env::var("MUSE_BUILD_PIPE_IO").as_deref() != Ok("0")
        && prefill_feature("MUSE_BUILD_EMBED");
    println!("cargo:rerun-if-changed=src/peak_trace_build.rs");
    println!("cargo:rustc-check-cfg=cfg(muse_peak_profiled)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_MAXLESS");
    println!("cargo:rustc-check-cfg=cfg(muse_global_exp)");
    println!("cargo:rustc-check-cfg=cfg(muse_peak_assist)");
    let trace_peak =
        grouped && norm && x && !profile && env::var("MUSE_BUILD_FINAL_KV").as_deref() != Ok("0");
    if trace_peak {
        println!("cargo:rustc-cfg=muse_peak_profiled");
    }
    let specialized = causal
        || sfpu_enabled
        || glu_enabled
        || attn
        || profile
        || stripe
        || proj
        || norm
        || x
        || expand;
    // Use only the validated compact-hart resident schedule for the
    // separate million-context image. Other build profiles keep stock.
    let million = prefill_feature("MUSE_BUILD_PREFILL_1M");
    let million_ready = trace_peak && expand && stream_glu && plan.cast;
    if million && !million_ready {
        println!("cargo:warning=1M candidate requires full 512-row schedule, using original.");
    }
    if specialized {
        println!("cargo:rustc-cfg=muse_prefill_sfpu");
        let dir = out.join("prefill_sfpu");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("hw_nvfp4.rs");
        let mut hw = read("hw_nvfp4");
        let start = hw.find("    #[inline(never)]\n    pub fn pack_p(").unwrap();
        let end = start + hw[start..].find("    // Dst 384").unwrap();
        hw.replace_range(start..end, "");
        let start = hw
            .find("    #[inline(never)]\n    pub fn block_exp(")
            .unwrap();
        let end = start + hw[start..].find("    // One MVMUL").unwrap();
        // Prefill always packs 64 rows. Its pack_faces has no stride argument.
        let sfpu = include_str!("../src/packed_softmax.rs.in")
            .replace("pack_faces(0x3d000, rows, 64)", "pack_faces(0x3d000, rows)");
        hw.replace_range(start..end, &sfpu);
        let engine_path = dir.join("engine.rs");
        let fpu_path = dir.join("fpu_attn.rs");
        let mut fpu = read("fpu_attn");
        let mut engine = read("engine");
        let direct_o = attn && x && env::var("MUSE_BUILD_DIRECT_O").as_deref() != Ok("0");
        if x {
            peak_build::stage_x(&mut engine, overlap, direct_o);
        }
        if !sfpu_enabled && !attn {
            hw = read("hw_nvfp4");
        }
        if proj {
            hw = peak_gemm::projection_hw(hw);
            engine = peak_gemm::projection(engine, !attn);
        }
        if glu_enabled {
            let start = engine
                .find("                        } else if window < 2 {")
                .unwrap();
            let end = start + engine[start..].find("\n                        }\n                    }\n                }\n                team.sync();").unwrap();
            engine.replace_range(start..end, include_str!("../src/l1_glu.rs.in").trim_end());
            // Only Down has K=39. Keep the two live Gate/Up X owner ranges
            // 0..13 and 52..65 intact across all three windows.
            let (old, new) = if proj {
                ("const X_GLU: bool = false;", "const X_GLU: bool = true;")
            } else {
                (
                    "let second = big && t == i + if k <= 13 { 4 * k } else { k };\n            if t == i || second {",
                    r#"let second = t == i + if k == 39 { 65 } else { 4 * k };
            if t == i + if k == 39 { 13 } else { 0 } || second {"#,
                )
            };
            assert_eq!(engine.matches(old).count(), 1);
            engine = engine.replace(old, new);
        }
        if expand {
            peak_build::expansion(&mut hw);
        }
        if assist {
            println!("cargo:rustc-cfg=muse_peak_assist");
            peak_gemm::assist(&mut engine, &mut hw);
        }
        let pipe_io = norm && grouped && env::var("MUSE_BUILD_PIPE_IO").as_deref() != Ok("0");
        if norm {
            peak_build::norm(&mut engine, overlap, pipe_y, pipe_io);
        }
        let norm_weights = env::var("MUSE_BUILD_POST_W").unwrap_or_default();
        if norm && plan.cast && matches!(norm_weights.as_str(), "1" | "2") {
            peak_build::post_weights(&mut engine, norm_weights == "2");
            println!("cargo:rustc-cfg=muse_post_w");
        }
        let early_x = norm && x && env::var("MUSE_BUILD_EARLY_X").as_deref() == Ok("1");
        engine = engine.replace("EARLY_X", &early_x.to_string());
        if stripe {
            println!("cargo:rustc-cfg=muse_striped_x");
            peak_build::striped_x(&mut engine);
        }
        if grouped {
            println!("cargo:rustc-cfg=muse_grouped_long");
            peak_build::grouped_long(&mut engine);
            if pipe_io {
                peak_build::overlap_rows(&mut engine);
            }
            if compressed {
                println!("cargo:rustc-cfg=muse_compressed_prompt");
                peak_build::prompt(&mut engine);
            }
        }
        if attn {
            peak_attn(&mut engine, &mut fpu, &mut hw);
        }
        if direct_o && env::var("MUSE_BUILD_TILE_O").as_deref() == Ok("1") {
            peak_build::tile_o(&mut engine, &mut fpu);
        } else if direct_o {
            peak_build::direct_o(&mut engine);
        }
        if attn {
            peak_causal_mask(&mut hw);
        } else if causal {
            hw = peak_build::scalar_mask(hw);
        }
        if stream_glu {
            peak_build::glu(&mut engine, &mut hw, attn && glu_pipe != "1");
        }
        if direct {
            peak_build::direct_io(&mut engine);
            if env::var("MUSE_BUILD_FINAL_KV").as_deref() != Ok("0") {
                peak_build::terminal_kv(&mut engine);
            }
            if plan.cast {
                peak_build::kv_cast(&mut engine, &mut fpu);
            }
        }
        if profile {
            println!("cargo:rustc-cfg=muse_phase_profile");
            phase_hooks::instrument(&mut engine);
        }
        if grouped && norm && x && env::var("MUSE_BUILD_FINAL_KV").as_deref() != Ok("0") {
            peak_build::compact_harts(&mut engine);
            if attn && env::var("MUSE_BUILD_QG").as_deref() == Ok("1") {
                peak_build::gate_query(&mut engine, &mut hw);
            }
            if attn && env::var("MUSE_BUILD_QK_SUM").as_deref() == Ok("1") {
                let old = "        for i in 0..34 {\n            data(0x20600, 34)[i as usize] = ops::sum_sq_slice(data(a + i * 512, 128));\n        }";
                assert_eq!(engine.matches(old).count(), 1);
                engine = engine.replace(
                    old,
                    "        unsafe { super::super::peak_vec::head_sums(a,0x20600); }",
                );
            }
        }
        println!("cargo:rerun-if-env-changed=MUSE_BUILD_PIPE_FLASH");
        println!("cargo:rerun-if-env-changed=MUSE_BUILD_PIPE_MIN");
        // Default arithmetic: regular 512-row images stay
        // bit-exact with 0cbc5d2, while long/seed layers use one-pass.
        // peak_million specializes non-seed global launches separately.
        let hybrid_default = env::var("MUSE_BUILD_SOFTMAX").is_err();
        let mut hw_onepass = None;
        let mut fpu_onepass = None;
        if plan.cast
            && fpu.contains("const WARM_PRODUCTS:bool=true;")
            && prefill_feature("MUSE_BUILD_PIPE_FLASH")
        {
            peak_pipe::product(&mut engine, &mut hw, &mut fpu);
            if hybrid_default {
                let mut h = hw.clone();
                let mut f = fpu.clone();
                peak_softmax::rewrite_mode(&mut hw, &mut fpu, peak_softmax::Mode::Deg3Fastpack);
                peak_softmax::rewrite_mode(&mut h, &mut f, peak_softmax::Mode::OnePass);
                hw_onepass = Some(h);
                fpu_onepass = Some(f);
            } else {
                peak_softmax::rewrite(&mut hw, &mut fpu);
            }
        }
        if seed {
            println!("cargo:rustc-cfg=muse_seed_layer");
            fs::create_dir_all(out.join("peak_seed")).unwrap();
            fs::write(
                out.join("peak_seed/engine.rs"),
                peak_build::seed_layer(&engine),
            )
            .unwrap();
        }
        println!("cargo:rerun-if-env-changed=MUSE_BUILD_PACR_DEFAULT");
        let default_engine = if (hybrid_default
            || peak_softmax::mode() == peak_softmax::Mode::OnePass)
            && env::var("MUSE_BUILD_PACR_DEFAULT").as_deref() != Ok("0")
        {
            let dir = out.join("peak_default");
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("engine.rs");
            let mut e = engine.clone();
            peak_million::default_packer(&mut e);
            fs::write(&path, e).unwrap();
            if seed {
                let sdir = out.join("peak_default_seed");
                fs::create_dir_all(&sdir).unwrap();
                let mut se = fs::read_to_string(out.join("peak_seed/engine.rs")).unwrap();
                peak_million::default_packer(&mut se);
                fs::write(sdir.join("engine.rs"), se).unwrap();
            }
            Some(path)
        } else {
            None
        };
        let long_hw = out.join("prefill_stream/hw_nvfp4.rs");
        if proj {
            fs::create_dir_all(long_hw.parent().unwrap()).unwrap();
            let mut long = peak_gemm::projection_long(&hw);
            peak_pipe::bank(&mut long);
            fs::write(&long_hw, long).unwrap();
        }
        let onepass_dir = out.join("prefill_onepass");
        let onepass_hw_path = onepass_dir.join("hw_nvfp4.rs");
        let onepass_fpu_path = onepass_dir.join("fpu_attn.rs");
        let onepass_long_hw = out.join("prefill_stream_op/hw_nvfp4.rs");
        let onepass_ready = hw_onepass.is_some();
        if let Some(h) = hw_onepass {
            fs::create_dir_all(&onepass_dir).unwrap();
            let raw_hw = h.clone();
            let mut h = h;
            peak_pipe::bank(&mut h);
            fs::write(&onepass_hw_path, h).unwrap();
            fs::write(&onepass_fpu_path, fpu_onepass.take().unwrap()).unwrap();
            if proj {
                fs::create_dir_all(onepass_long_hw.parent().unwrap()).unwrap();
                let mut long = peak_gemm::projection_long(&raw_hw);
                peak_pipe::bank(&mut long);
                fs::write(&onepass_long_hw, long).unwrap();
            }
        }
        let default_long_hw_proj = if default_engine.is_some() && onepass_ready {
            let dir = out.join("peak_default_long_proj");
            fs::create_dir_all(&dir).unwrap();
            let dst = dir.join("hw_nvfp4.rs");
            let mut src = fs::read_to_string(&onepass_long_hw).unwrap();
            let old_c = "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);";
            let new_c = "flash_constants(&[0.6933166124747733, 0.24192479980589224, 0.054602282099155595, 12582796.]);";
            if src.contains(old_c) {
                src = src.replace(old_c, new_c);
                fs::write(&dst, src).unwrap();
                Some(dst)
            } else {
                None
            }
        } else {
            None
        };
        peak_pipe::bank(&mut hw);
        fs::write(&path, hw).unwrap();
        let default_long_hw = if default_engine.is_some() {
            let dir = out.join("peak_default_long");
            fs::create_dir_all(&dir).unwrap();
            let dst = dir.join("hw_nvfp4.rs");
            let mut src = fs::read_to_string(if onepass_ready {
                &onepass_hw_path
            } else {
                &path
            })
            .unwrap();
            let old_c = "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);";
            let new_c = "flash_constants(&[0.6933166124747733, 0.24192479980589224, 0.054602282099155595, 12582796.]);";
            if src.contains(old_c) {
                src = src.replace(old_c, new_c);
                fs::write(&dst, src).unwrap();
                Some(dst)
            } else {
                None
            }
        } else {
            None
        };
        fs::write(&engine_path, engine).unwrap();
        fs::write(&fpu_path, fpu).unwrap();
        let source = read("kernels");
        for name in ["resident_wide", "prefill_long_layer"] {
            let body = source.find(&format!("pub mod {name} {{")).unwrap();
            let start = source[..body].rfind("#[tt_bare::tile(").unwrap();
            let end = body + source[body..].find("\n}").unwrap() + 2;
            let mut image = source[start..end].to_owned();
            if attn {
                image = image.replace("src/fpu_attn.rs", fpu_path.to_str().unwrap());
            }
            if proj {
                image = image.replace(
                    r#"module = "src/schedule.rs""#,
                    r#"module = "src/projection_schedule.rs", module = "src/schedule.rs""#,
                );
            }
            if causal || sfpu_enabled || attn || proj || expand {
                image = image.replace("src/hw_nvfp4.rs", path.to_str().unwrap());
            }
            if norm {
                image = image.replace(
                    r#"module = "src/schedule.rs""#,
                    r#"module = "src/peak_vec.rs", module = "src/schedule.rs""#,
                );
            }
            if compressed {
                image = image.replace(
                    r#"module = "src/schedule.rs""#,
                    r#"module = "src/peak_embed.rs", module = "src/schedule.rs""#,
                );
            }
            if x || stream_glu || norm || direct || proj {
                image = image.replace(r#"module = "src/schedule.rs""#, r#"module = "src/peak_wire.rs", module = "src/peak_x.rs", module = "src/schedule.rs""#);
            }
            if glu_enabled || attn || profile || stripe || proj || norm || x {
                image = image.replace("src/engine.rs", engine_path.to_str().unwrap());
            }
            let hybrid_op = onepass_ready;
            let op_image = if hybrid_op {
                image
                    .replace(path.to_str().unwrap(), onepass_hw_path.to_str().unwrap())
                    .replace(
                        fpu_path.to_str().unwrap(),
                        onepass_fpu_path.to_str().unwrap(),
                    )
            } else {
                image.clone()
            };
            if million && million_ready && name == "resident_wide" {
                println!("cargo:rustc-cfg=muse_peak_million");
                let pair = peak_million::pair(out, kernels, warm_pair);
                kernels.push_str(&pair);
                kernels.push('\n');
                let rate = peak_assist::rate("MUSE_BUILD_ASSIST_1M_RATE", assist_rate, assist);
                println!("cargo:rustc-env=MUSE_SELECTED_ASSIST_1M_RATE={rate}");
                kernels.push_str(&peak_million::variant(
                    out,
                    &dir,
                    &image,
                    rate,
                    name,
                    &engine_path,
                    &path,
                ));
                kernels.push_str(&peak_million::variant(
                    out,
                    &dir,
                    &image,
                    rate,
                    "peak_million_wide_h",
                    &engine_path,
                    &path,
                ));
                kernels.push('\n');
            }
            if name == "resident_wide" && assist_rate != 0 {
                let engine = peak_assist::build(out, &engine_path, &mut image, assist_rate);
                if default_engine.is_some() && !hybrid_op {
                    let mut e = fs::read_to_string(&engine).unwrap();
                    peak_million::default_packer(&mut e);
                    fs::write(&engine, e).unwrap();
                }
                if trace_peak {
                    peak_trace::wide(out, kernels, name, &engine, &image);
                }
                kernels.push_str(&image);
                kernels.push('\n');
                continue;
            }
            if seed && name == "prefill_long_layer" {
                let source_image = if hybrid_op { &op_image } else { &image };
                let seeded = source_image
                    .replace(
                        engine_path.to_str().unwrap(),
                        out.join("peak_seed/engine.rs").to_str().unwrap(),
                    )
                    .replace("pub mod prefill_long_layer", "pub mod prefill_seed_layer");
                if million && million_ready {
                    if hybrid_op {
                        kernels.push_str(&peak_million::variant(
                            out,
                            &onepass_dir,
                            &seeded,
                            0,
                            "prefill_seed_layer",
                            &out.join("peak_seed/engine.rs"),
                            &onepass_hw_path,
                        ));
                        let layer = op_image.replace(
                            onepass_hw_path.to_str().unwrap(),
                            if proj {
                                onepass_long_hw.to_str().unwrap()
                            } else {
                                onepass_hw_path.to_str().unwrap()
                            },
                        );
                        kernels.push_str(&peak_million::variant(
                            out,
                            &onepass_dir,
                            &layer,
                            0,
                            name,
                            &engine_path,
                            if proj {
                                &onepass_long_hw
                            } else {
                                &onepass_hw_path
                            },
                        ));
                    } else {
                        kernels.push_str(&peak_million::variant(
                            out,
                            &dir,
                            &seeded,
                            0,
                            "prefill_seed_layer",
                            &out.join("peak_seed/engine.rs"),
                            &path,
                        ));
                        let layer =
                            image.replace(path.to_str().unwrap(), long_hw.to_str().unwrap());
                        kernels.push_str(&peak_million::variant(
                            out,
                            &dir,
                            &layer,
                            0,
                            name,
                            &engine_path,
                            &long_hw,
                        ));
                    }
                }
                let seeded = if hybrid_op {
                    let mut x = seeded.replace(
                        out.join("peak_seed/engine.rs").to_str().unwrap(),
                        out.join("peak_default_seed/engine.rs").to_str().unwrap(),
                    );
                    if let Some(dlh) = &default_long_hw {
                        x = x.replace(onepass_hw_path.to_str().unwrap(), dlh.to_str().unwrap());
                    }
                    x
                } else if default_engine.is_some() {
                    let mut x = seeded.replace(
                        out.join("peak_seed/engine.rs").to_str().unwrap(),
                        out.join("peak_default_seed/engine.rs").to_str().unwrap(),
                    );
                    if let Some(dlh) = &default_long_hw {
                        x = x.replace(path.to_str().unwrap(), dlh.to_str().unwrap());
                    }
                    x
                } else {
                    seeded
                };
                if trace_peak {
                    let seed_engine = if hybrid_op {
                        out.join("peak_default_seed/engine.rs")
                    } else {
                        out.join("peak_seed/engine.rs")
                    };
                    peak_trace::wide(out, kernels, "prefill_seed_layer", &seed_engine, &seeded);
                }
                kernels.push_str(&seeded);
                kernels.push('\n');
            }
            if hybrid_op && name == "prefill_long_layer" {
                let mut img = op_image;
                if proj {
                    img = img.replace(
                        onepass_hw_path.to_str().unwrap(),
                        onepass_long_hw.to_str().unwrap(),
                    );
                    if let Some(dlh) = &default_long_hw_proj {
                        img = img.replace(onepass_long_hw.to_str().unwrap(), dlh.to_str().unwrap());
                    }
                } else if let Some(dlh) = &default_long_hw {
                    img = img.replace(onepass_hw_path.to_str().unwrap(), dlh.to_str().unwrap());
                }
                if let Some(de) = &default_engine {
                    img = img.replace(engine_path.to_str().unwrap(), de.to_str().unwrap());
                }
                let trace_engine = default_engine.as_deref().unwrap_or(&engine_path);
                if trace_peak {
                    peak_trace::wide(out, kernels, name, trace_engine, &img);
                }
                kernels.push_str(&img);
                kernels.push('\n');
                continue;
            }
            if !hybrid_op {
                if proj && name == "prefill_long_layer" {
                    image = image.replace(path.to_str().unwrap(), long_hw.to_str().unwrap());
                }
                if let Some(de) = &default_engine {
                    image = image.replace(engine_path.to_str().unwrap(), de.to_str().unwrap());
                }
                let trace_engine = default_engine.as_deref().unwrap_or(&engine_path);
                if trace_peak {
                    peak_trace::wide(out, kernels, name, trace_engine, &image);
                }
                kernels.push_str(&image);
                kernels.push('\n');
            } else {
                // Hybrid default: regular resident_wide keeps baseline arithmetic.
                let trace_engine = &engine_path;
                if trace_peak {
                    peak_trace::wide(out, kernels, name, trace_engine, &image);
                }
                kernels.push_str(&image);
                kernels.push('\n');
            }
        }
    }
    println!("cargo:rerun-if-changed=build/projection_build.rs");
    projection_roof(out, specialized, glu_enabled, proj);
    if assist_rate != 0 {
        peak_assist::probe(out);
    }
    if seed {
        let s = fs::read_to_string(out.join("projection_roof.rs")).unwrap();
        let a = s.find("pub mod short_selected {").unwrap();
        let code = s[s[..a].rfind("#[tt_bare::tile(").unwrap()..]
            .replace("short_selected", "seed_selected")
            .replace("prefill_sfpu/engine.rs", "peak_seed/engine.rs");
        fs::write(out.join("seed_roof.rs"), code).unwrap();
    }
    println!("cargo:rustc-check-cfg=cfg(muse_stream_expand)");
    println!("cargo:rerun-if-changed=src/peak_layer.rs");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_LAYER");
    let layer = peak_build::layer(out, read("hw_nvfp4"), &read("kernels"));
    if prefill_feature("MUSE_BUILD_LAYER") {
        println!("cargo:rustc-cfg=muse_stream_expand");
        peak_trace::expansion(out, kernels);
        kernels.push_str(&layer);
    }
}
