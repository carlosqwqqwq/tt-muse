// Million-context resident and layer-major images share the same Flash path.
// The 512-row flash retains its 8-slot L1 ring at the maximum pitch.
// Global layers consume 9216 B (BFP4, one phase) per slot. SWA uses
// 17408 B (BFP8) and the ordinary attention phase count.
use std::{fs, path::Path};

pub fn variant(
    out: &Path,
    base: &Path,
    image: &str,
    rate: u32,
    name: &str,
    engine_path: &Path,
    hw_path: &Path,
) -> String {
    let baseline = name == "peak_million_wide_h";
    let resident = name == "resident_wide";
    let name = if baseline { "resident_wide" } else { name };
    let module = if baseline {
        "peak_million_wide_h".to_owned()
    } else if resident {
        "peak_million_wide".to_owned()
    } else {
        format!("{name}_1m")
    };
    let dir = out.join(if resident { "peak_million" } else { &module });
    fs::create_dir_all(&dir).unwrap();
    let mut image = image
        .replace(&format!("pub mod {name} "), &format!("pub mod {module} "))
        .replace(r#"module = "src/schedule.rs""#,r#"module = "src/schedule.rs", module = "src/peak_million.rs", module = "src/kv_bfp4.rs""#)
        .replace("engine::run::<", "engine::specialize::<")
        .replace("512, true, false, false>", "512, true, false, false, kv_bfp4::Million>")
        .replace("512, true, false, true>", "512, true, false, true, kv_bfp4::Million>");
    assert_eq!(image.matches("kv_bfp4::Million").count(), 5);
    let mut specialize = |name: &str, transform: fn(&mut String)| {
        let path = match name {
            "engine.rs" => engine_path.to_owned(),
            "hw_nvfp4.rs" => hw_path.to_owned(),
            _ => base.join(name),
        };
        let target = dir.join(name);
        assert_eq!(image.matches(path.to_str().unwrap()).count(), 1);
        let mut src = fs::read_to_string(&path).unwrap();
        if rate != 0 && name == "engine.rs" {
            super::peak_assist::engine(&mut src, rate);
        }
        transform(&mut src);
        if !baseline && name == "engine.rs" {
            packer(&mut src);
        }
        fs::write(&target, src).unwrap();
        image = image.replace(path.to_str().unwrap(), target.to_str().unwrap());
    };
    specialize("engine.rs", engine);
    if baseline {
        specialize("fpu_attn.rs", attention);
    } else {
        specialize("fpu_attn.rs", |src| {
            attention(src);
            if super::peak_softmax::mode() == super::peak_softmax::Mode::Deg3Fastpack
                && src.contains("hw::pipe_prepare(")
                && !src.contains("fn put_m_old(")
            {
                offload(src);
            }
        });
    }
    specialize("hw_nvfp4.rs", |src| {
        one(
            src,
            "(right + 4352) / 16 - 1",
            "(right + super::super::peak_million::value_stride(fmt)) / 16 - 1",
        );
    });
    if module == "prefill_long_layer_1m" || module == "prefill_seed_layer_1m" {
        let path = dir.join("hw_nvfp4.rs");
        let mut src = fs::read_to_string(&path).unwrap();
        let old_c = "flash_constants(&[0.693282961845398, 0.2422105073928833, 0.055008284747600555, 12582796.]);";
        if src.contains(old_c) {
            one(
                &mut src,
                old_c,
                "flash_constants(&[0.6933166124747733, 0.24192479980589224, 0.054602282099155595, 12582796.]);",
            );
            fs::write(&path, src).unwrap();
        }
    }
    // Default second image for the expensive global layers. Local
    // windows, seed launches and regular prefill keep the reference path.
    if module == "prefill_long_layer_1m"
        && super::peak_softmax::maxless() == "global"
    {
        assert!(std::env::var_os("MUSE_BUILD_SOFTMAX").is_none());
        let mut hw = fs::read_to_string(dir.join("hw_nvfp4.rs")).unwrap();
        let mut fpu = fs::read_to_string(dir.join("fpu_attn.rs")).unwrap();
        super::peak_softmax::bounded(&mut hw, &mut fpu, true);
        println!("cargo:rerun-if-env-changed=MUSE_BUILD_DEFERRED");
        if std::env::var("MUSE_BUILD_DEFERRED").as_deref() != Ok("0") {
            super::peak_softmax::deferred(&mut hw, &mut fpu);
        }
        let global = out.join("prefill_global_1m");
        fs::create_dir_all(&global).unwrap();
        fs::write(global.join("hw_nvfp4.rs"), hw).unwrap();
        fs::write(global.join("fpu_attn.rs"), fpu).unwrap();
        let mut variant = image.replace("pub mod prefill_long_layer_1m ", "pub mod prefill_global_1m ");
        for file in ["hw_nvfp4.rs", "fpu_attn.rs"] {
            one(&mut variant, dir.join(file).to_str().unwrap(), global.join(file).to_str().unwrap());
        }
        image.push_str(&variant);
        println!("cargo:rustc-cfg=muse_global_exp");
    }
    image
}

fn one(s: &mut String, old: &str, new: &str) {
    assert_eq!(
        s.matches(old).count(),
        1,
        "unexpected million-context hook {old}"
    );
    *s = s.replace(old, new);
}

fn engine(s: &mut String) {
    // Fixed 512-row images never use the greedy decode bit. Preserve
    // position bits 18 and 19 even when the projection format changes.
    let flag = "MATRIX && !C::MILLION && a & (1 << 18) != 0";
    assert!((1..=2).contains(&s.matches(flag).count()));
    *s = s.replace(flag, "MATRIX && a & BFP_PROJ_1M != 0");
    one(s, "(a >> 19) & 63", "unpack_1m(a).1");
    // Restore the common tap/trace ABI after consuming the layer field.
    one(
        s,
        "let x_chunk = (a >> 9) & 63;",
        "let a = if SPECIAL { layer_flags_1m(a) } else { a };\n        let x_chunk = (a >> 9) & 63;",
    );
    // No short FP32 KV in this address space. Disable compressed prompt
    // specialization here, too, since the host always supplies FP32.
    if s.contains("let compressed=a & super::super::peak_embed::FLAG") {
        one(
            s,
            "let compressed=a & super::super::peak_embed::FLAG != 0;",
            "let compressed=false;",
        );
    }
    flash_engine(s);
}

fn flash_engine(s: &mut String) {
    let lo = s
        .find("                    // Preserve the native FP32 snapshot")
        .unwrap();
    let hi = lo + s[lo..].find("                    attn_begin(t);").unwrap();
    s.replace_range(lo..hi, "");
    one(
        s,
        "        let begin = pos / 64;\n        if ROLE == 0",
        "        let bytes = kv_bytes(true, l);\n        let begin = pos / 64;\n        if ROLE == 0",
    );
    one(
        s,
        "if d < 4 { C::pack(l, d); }",
        "if d < 4 || l % 4 == 3 { C::pack(l, d); }",
    );
    let lo = s
        .find("                    if d < 4 {\n                        attn_packet(0x68000")
        .unwrap();
    let hi = lo + s[lo..].find("                    attn_drain();").unwrap();
    s.replace_range(
        lo..hi,
        r#"                    if d < 4 {
                        attn_packet(0x68000, peer, 0x70000 + d * 128, 128);
                    }
                    let (off,len)=super::super::peak_million::payload(bytes,d);
                    attn_packet(if d<4 {0x68080}else{0x68000},peer,0x70000+off,len);
"#,
    );
    one(
        s,
        "packed_kv(l, block), 0x70000, BLOCK, true",
        "kv_address(true,l,block), 0x70000, bytes, true",
    );
}

fn attention(s: &mut String) {
    let split = s.find("pub unsafe fn run_wide<").unwrap();
    let mut core = s.split_off(split);
    one(
        &mut core,
        "ATTENTION_PHASES, BLOCK, packed_kv",
        "ATTENTION_PHASES, kv_address, kv_bytes, kv_matrix",
    );
    one(
        &mut core,
        "let slot = kv_slot;",
        "let slot = kv_slot;\n        let bytes = kv_bytes(true,j.layer);",
    );
    one(
        &mut core,
        "packed_kv(j.layer,block)",
        "kv_address(true,j.layer,block)",
    );
    one(
        &mut core,
        "source,addr,BLOCK,false,0",
        "source,addr,bytes,false,0",
    );
    one(&mut core, "mesh,slot(i),BLOCK", "mesh,slot(i),bytes");
    one(
        &mut core,
        "let fmt = 6 |",
        "let (format,phases)=kv_matrix(bytes,ATTENTION_PHASES);\n            let fmt = format |",
    );
    if core.contains("hw::pipe_prepare(") {
        one(
            &mut core,
            "            let bytes = BLOCK;\n            let phases = ATTENTION_PHASES;\n",
            "",
        );
        s.push_str(&core);
        return;
    }
    one(
        &mut core,
        "math, LEFT, SCORES, ATTENTION_PHASES,",
        "math, LEFT, SCORES, phases,",
    );
    one(
        &mut core,
        "math, P, Q, ATTENTION_PHASES,",
        "math, P, Q, phases,",
    );
    one(&mut core, "slot(i) + BLOCK / 2", "slot(i) + bytes / 2");
    s.push_str(&core);
}

/// Retain projection, normalization and GLU for both 128 and 256.
/// The complete 512-row Flash program can then be specialized for one
/// or two pairs of panels. Each wave uses 60 workers per KV group.
pub fn small_flash(engine: &mut String, fpu: &mut String, hw: &mut String) -> bool {
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_SMALL_FLASH");
    println!("cargo:rerun-if-changed=src/peak_million_layout.rs.in");
    let enabled = std::env::var("MUSE_BUILD_SMALL_FLASH").as_deref() == Ok("1")
        && [
            "MUSE_BUILD_FLASH_PRODUCT",
            "MUSE_BUILD_ATTN",
            "MUSE_BUILD_PROJECTION",
        ]
        .into_iter()
        .all(super::prefill_feature)
        && ["MUSE_BUILD_DIRECT_IO", "MUSE_BUILD_KV_CAST"]
            .iter()
            .all(|key| std::env::var(key).as_deref() != Ok("0"));
    if !enabled {
        return false;
    }
    super::peak_attn(engine, fpu, hw);
    // Use the same eight-slot KV pipeline as the full resident image.
    // Small projections have no relay module. Retain just the original
    // acknowledged credit operation and its translated worker addresses.
    let ops = include_str!("projection.rs.in");
    let credit = ops.find("    fn credit(").unwrap();
    let direct = ops.find("    fn direct_credit(").unwrap();
    let end = direct + ops[direct..].find("\n    }").unwrap() + 6;
    let credit = ops[credit..end].replace("projection_xy(", "super::super::peak_wire::xy(");
    let start = engine.find("    // Prepare all eight panels").unwrap();
    engine.insert_str(start, &format!("{credit}\n"));
    super::peak_build::kv_cast(engine, fpu);
    let start = fpu.find("// Flatten each 64-token panel").unwrap();
    let end = start + fpu[start..].find("// Older blocks are read").unwrap();
    fpu.replace_range(start..end, include_str!("peak_million_layout.rs.in"));
    // The resident launch passes the first panel index (0 or 2).
    // One writer per 64-row panel and KV head receives six strips,
    // across 24 or 48 compressors. 128 rows use one query wave.
    for (old, new) in [
        (
            "let wave = offset / 3;",
            "let wave = offset / 2; let writers = WIDTH / 32;",
        ),
        // The small resident QKV rows and the O inputs both live
        // at Y. Only the 512-row image places them at 0x90000.
        (
            "let base = 0x90000 + slot * 0x28000;",
            "let base = Y + slot * 0x28000;",
        ),
        (
            "0x90000 + token / 120 * 0x28000",
            "Y + token / 120 * 0x28000",
        ),
        ("if token >= 512 {", "if token >= WIDTH {"),
        // Keep the narrow resident's snapshot boundary. The 1M
        // variant drops this entire block when it fixes the pool.
        (
            "pos + token / 192 * 192 < 1024",
            "pos + token / 128 * 128 < 1024",
        ),
        ("peer + d * 16,", "peer + d * writers,"),
        ("if t < 96 {", "if t < writers * 6 {"),
        ("let d = t / 16;", "let d = t / writers;"),
        ("let peer = t % 16;", "let peer = t % writers;"),
        ("if offset == 6 {", "if (wave + 1) * 128 == WIDTH {"),
        ("hart == 0 && t < 16 {", "hart == 0 && t < writers {"),
    ] {
        one(engine, old, new);
    }
    true
}

/// Each wave handles two 64-token panels per KV head. The four
/// writers per wave keep all the current panels in L1 until the
/// final wave, preserving the oldest live SWA alias. Position bit
/// 19 belongs to the million-context ABI for both widths.
pub fn pair(out: &Path, images: &str, warm: bool) -> String {
    let base = out.join("tail_resident");
    let dir = out.join("peak_million_pair");
    fs::create_dir_all(&dir).unwrap();
    let body = images.find("pub mod tail_pair {").unwrap();
    let start = images[..body].rfind("#[tt_bare::tile(").unwrap();
    let end = body + images[body..].find("\n}").unwrap() + 2;
    let mut image = images[start..end].to_owned();
    one(
        &mut image,
        "pub mod tail_pair {",
        "pub mod peak_million_pair {",
    );
    one(
        &mut image,
        r#"module="src/schedule.rs""#,
        r#"module="src/schedule.rs",module="src/peak_million.rs",module="src/kv_bfp4.rs""#,
    );
    image = image
        .replace("engine::run::<", "engine::specialize::<")
        .replace(
            ",128,true,false,false>",
            ",128,true,false,false,kv_bfp4::Million>",
        );
    assert_eq!(image.matches("kv_bfp4::Million").count(), 5);
    for name in ["engine.rs", "hw_nvfp4.rs", "fpu_attn.rs"] {
        let path = base.join(name);
        let expanded = dir.join(name);
        let mut src = fs::read_to_string(&path).unwrap();
        match name {
            "engine.rs" => pair_engine(&mut src, warm),
            "hw_nvfp4.rs" => one(
                &mut src,
                "(right + 4352) / 16 - 1",
                "(right + super::super::peak_million::value_stride(fmt)) / 16 - 1",
            ),
            _ if warm => attention(&mut src),
            _ => pair_attention(&mut src),
        }
        fs::write(&expanded, src).unwrap();
        one(
            &mut image,
            path.to_str().unwrap(),
            expanded.to_str().unwrap(),
        );
    }
    // Quad executes two independent attention waves. Keep both query
    // buffers live through QKV and publish all four panels at the end.
    let quad = image
        .replace("pub mod peak_million_pair {", "pub mod peak_million_quad {")
        .replace(
            ",128,true,false,false,kv_bfp4::Million>",
            ",256,true,false,false,kv_bfp4::Million>",
        );
    assert_eq!(
        quad.matches("256,true,false,false,kv_bfp4::Million")
            .count(),
        5
    );
    image.push('\n');
    image.push_str(&quad);
    image
}

fn pair_engine(s: &mut String, warm: bool) {
    // A native 256-row GLU uses a different sigmoid polynomial and
    // three reciprocal steps. A million prompt previously issued two
    // 128-row calls here. Preserve their FP32 Gate/Up path and four
    // refinements. Six 64 KiB accumulators end exactly at X (0xb0000).
    for (a, b) in [
        (
            "let paired = (tree_pair || FAST && b >= 256) && groups == 78;",
            "let paired = false;",
        ),
        ("if WIDTH == 128 && part == 78 {", "if part == 78 {"),
        (
            "super::super::prefill_tail::fresh_glu(c,group,rows)",
            r#"let (tile,off)=super::super::prefill_tail::fresh_glu(c,group,rows);
                (tile,off+if group>=312 {super::super::peak_million::up_offset(rows)} else {0})"#,
        ),
        (
            "let (tmp, gate, up, count) = fresh_glu_page(i - 2, jobs);",
            "let (tmp, gate, up, count) = fresh_glu_page(i - 2, jobs);\n            let up=up+super::super::peak_million::up_offset(b);",
        ),
        (
            "let (target, row) = fresh_stage(token % b, token / b, count);",
            r#"let (target,row)=if WIDTH==256 {
                    super::super::peak_million::down_target(token,b)
                } else {fresh_stage(token%b,token/b,count)};"#,
        ),
        (
            "let rows = fresh_live(t, count, b);",
            r#"let quad_down=WIDTH==256 && count==39;
    let rows=if quad_down {super::super::peak_million::down_live(t)}
        else {fresh_live(t,count,b)};"#,
        ),
        (
            "let (bulk, missing, inactive) = super::super::prefill_tail::stage_padding(rows);",
            r#"let (bulk,missing,inactive)=if quad_down {(rows,0,0)}
            else {super::super::prefill_tail::stage_padding(rows)};"#,
        ),
        (
            "tile_x(TILE + c * 32);",
            "tile_x(super::super::peak_million::tilized_row(c));",
        ),
        (
            "} else if WIDTH == 128 && p == 2 { fresh_mlp::<H>(t,b); }",
            "} else if p == 2 { fresh_mlp::<H>(t,b); }",
        ),
        (
            "} else if !(MATRIX && b >= 256) || p != 3 {\n                        stage_x",
            "} else {\n                        stage_x",
        ),
        (
            "if let Some((peer, dst)) = super::super::prefill_tail::stage_gather(t, count, b) {",
            r#"if quad_down {
                if t>=39 {
                    for page in 0..8 {
                        send(t,TILE+page*16384,t-39,0xd0000+page*16384,16384);
                    }
                }
            } else if let Some((peer,dst))=super::super::prefill_tail::stage_gather(t,count,b) {"#,
        ),
    ] {
        one(s, a, b);
    }

    one(
        s,
        "let extended = C::MILLION && matches!(WIDTH, 128 | 512);",
        "let extended = C::MILLION && matches!(WIDTH, 128 | 256 | 512);",
    );
    if warm {
        flash_engine(s);
        return;
    }
    let from = s
        .find("                // Preserve the native FP32 snapshot")
        .unwrap();
    let to = from + s[from..].find("                attn_begin(t);").unwrap();
    s.replace_range(from..to, "");
    one(
        s,
        "    let begin = pos / 64;",
        "    let bytes = kv_bytes(true,l);\n    let begin = pos / 64;",
    );
    one(
        s,
        "if d < 4 {\n                    C::pack(l, d);",
        "if d < 4 || l % 4 == 3 {\n                    C::pack(l, d);",
    );
    let from = s
        .find("                if d < 4 {\n                    attn_packet(0x68000")
        .unwrap();
    let to = from + s[from..].find("                attn_drain();").unwrap();
    s.replace_range(
        from..to,
        r#"                if d < 4 {
                    attn_packet(0x68000, peer, 0x70000 + d * 128, 128);
                }
                let (off,len)=super::super::peak_million::payload(bytes,d);
                attn_packet(if d<4 {0x68080}else{0x68000},peer,0x70000+off,len);
"#,
    );
    one(
        s,
        "packed_kv(l, block),\n                0x70000,\n                BLOCK,",
        "kv_address(true,l,block),\n                0x70000,\n                bytes,",
    );
}

fn pair_attention(s: &mut String) {
    let from = s.find("pub unsafe fn run_wide<").unwrap();
    let mut core = s.split_off(from);
    for (a, b) in [
        (
            "ATTENTION_PHASES, BLOCK, packed_kv",
            "ATTENTION_PHASES, kv_address, kv_bytes, kv_matrix",
        ),
        (
            "let slot = kv_slot;",
            "let slot = kv_slot;\n        let bytes=kv_bytes(true,j.layer);",
        ),
        ("local(slot(i), BLOCK)", "local(slot(i), bytes)"),
        ("local(0x70000, BLOCK)", "local(0x70000, bytes)"),
        (
            "packed_kv(j.layer, block), BLOCK",
            "kv_address(true,j.layer,block), bytes",
        ),
        (
            "let fmt = 6 |",
            "let (format,phases)=kv_matrix(bytes,ATTENTION_PHASES);\n            let fmt = format |",
        ),
        (
            "math, LEFT, SCORES, ATTENTION_PHASES,",
            "math, LEFT, SCORES, phases,",
        ),
        ("math, P, Q, ATTENTION_PHASES,", "math, P, Q, phases,"),
        ("slot(i) + BLOCK / 2", "slot(i) + bytes / 2"),
    ] {
        one(&mut core, a, b);
    }
    s.push_str(&core);
}

// Only the million-context 512-row pipeline uses this schedule. The other
// widths and selectable softmax experiments keep their original ABI.
fn offload(src: &mut String) {
    let policy = std::env::var("MUSE_BUILD_1M_OFFLOAD").unwrap_or_else(|_| "fold".into());
    match policy.as_str() {
        "stock" => return,
        "fold" | "fast" => {}
        _ => panic!("MUSE_BUILD_1M_OFFLOAD must be stock, fold or fast"),
    }
    // Both SFPU and the denominator consumer consult this predicate.
    // Force the ordered SFPU reduction for every group. Remove the RVV
    // fallback entirely, including the per-chunk branch in inline asm.
    one(
        src,
        "rows >= 32 && ticket >= maximum_ticket(if both { 16 } else { 256 })",
        "false",
    );
    let a = src.find("// The odd-column sums start").unwrap();
    let b = src[a..].find("// One 16-bit changed-row mask").unwrap() + a;
    src.replace_range(a..b, include_str!("million_sum.rs.in"));
    if policy == "fast" {
        let a = src
            .find("/// Streaming equivalent of tt_bare::rvv::softmax_prefill.")
            .unwrap();
        let b = src[a..].find("// Both PV halves are retired.").unwrap() + a;
        src.replace_range(a..b, include_str!("million_state.rs.in"));
    }
}

pub fn default_packer(src: &mut String) {
    one(
        src,
        "if d < 4 { C::pack(l, d); } else { unsafe { f::pack_flash_v(); } }",
        "super::pack_strip(d < 4, 6);",
    );
    src.push_str(include_str!("million_pacr.rs.in"));
}

fn packer(src: &mut String) {
    let mode = std::env::var("MUSE_BUILD_1M_PACR").unwrap_or_else(|_| "all".into());
    let pack = match mode.as_str() {
        "off" => return,
        "swa" => "if l % 4 == 3 { C::pack(l, d); } else { super::pack_strip(d < 4, 6); }",
        "all" => "super::pack_strip(d < 4, if l % 4 == 3 { 7 } else { 6 });",
        _ => panic!("MUSE_BUILD_1M_PACR must be off, swa or all"),
    };
    one(
        src,
        "if d < 4 || l % 4 == 3 { C::pack(l, d); } else { unsafe { f::pack_flash_v(); } }",
        pack,
    );
    src.push_str(include_str!("million_pacr.rs.in"));
}
