use super::patch::*;
use std::{env, fs, path::Path};
// Native assistant only. Leave the target and the NVFP4 fallback unchanged.
// Native draft matrix flags above the height byte. Bit 24 keeps
// accumulation in FP32 Dst. Bit 25 retires math without packing,
// leaving the accumulator intact for the next contiguous K panel.
fn draft_product(mut body: String) -> String {
    let start = body.find("pub fn matrix_panels<").unwrap();
    let end = body.find("fn stage_scales(").unwrap();
    let product = body[start..end]
        .replace("let height = if TRIM {", "let live = fmt & (1 << 24) != 0; let hold = fmt & (1 << 25) != 0; let height = if TRIM {")
        .replace("fmt >> 16", "(fmt >> 16) & 255")
        .replace("op(0x10140000 + (s & 1));", "if !live || !accumulate { op(0x10140000 + (s & 1)); }")
        .replace("if H == 4 {", "if H == 4 && hold { op(0xa6010005); op(0xa5000004); op(0xa4000008); } else if H == 4 {")
        .replace("(accumulate as u32) << 19", "((accumulate && !live) as u32) << 19")
        .replacen("gate.wait();", "if first || panels != 32 { gate.wait(); }", 1);
    body.replace_range(start..end, &product);
    body
}

pub(super) fn draft_ring(mut engine: String) -> String {
    before(
        &mut engine,
        "if H == 1 { multicast(0) }",
        r#"
        if H == 0 {
            for a in [0x1b600, 0x1b640, 0x1b680, 0x1b6c0] {
                counter(a).swap(0);
            }
        }
    "#,
    );
    let start = engine.find("// Only assistant images use tags").unwrap();
    let a = start + engine[start..].find("let compute = || {").unwrap();
    let b = a + engine[a..].find("continue;").unwrap();
    let matrix = a + engine[a..].find("hw_nvfp4::matrix_panels").unwrap();
    let end = matrix + engine[matrix..].find(");").unwrap() + 2;
    let mut code =
        include_str!("../src/draft_ring.rs.in").replace("/* MATRIX */", &engine[matrix..end]);
    if engine.contains("perfetto::device::accumulate") {
        timed(&mut code, "q.wait(event).unwrap()", "0", 7);
        timed(&mut code, "loaded.wait(index + 1)", "2", 6);
    }
    engine.replace_range(a..b, &code);
    engine = engine
        .replace(
            "let resident = draft && hi == 0 && b == 16 && w >= DRAFT_BASE + 845 * 18432;",
            "let resident = draft && (b<=16 || matches!(groups,4|12) && b<=32);",
        )
        .replace(
            "let pitch = if compact { b.max(16) }",
            "let pitch = if resident && b>16 {32} else if compact { b.max(16) }",
        )
        .replace(
            "if resident { 0x110000 + i * bytes }",
            "if resident { (if b>16 {0xd0000} else {0x110000}) + i * bytes }",
        );
    engine.replace("let slot = |i: u32| 0x30000 + (i & 1) * 0x10000;",
        "let slots = if hi == 4 { 3 } else { 7 }; let slot = |i: u32| 0x30000 + (i % slots) * bytes;")
}

fn stream_draft(mut engine: String, trace: bool) -> String {
    after(
        &mut engine,
        "fn transfer(t: u32, a: u32, p: u32, d: u32, n: u32, write: bool, noc: tt::Noc) {",
        include_str!("../src/request.rs.in"),
    );
    let mut feed =
        include_str!("../src/draft_stream.rs.in").replace("BODY8", &draft_body8().to_string());
    if trace {
        // One 20-bit duration saturates after 12.43 ms. Bound producer
        // records even when a lane has no work for an entire layer.
        feed = feed.replace(
            "let serve = |q:",
            "let mut last = clock(); let mut serve = |q:",
        );
        after(
            &mut feed,
            "let mut serve = |q: &mut tt::Transfers<'_>| {",
            "let now=clock(); if now.wrapping_sub(last)>4000000 {super::super::perfetto::device::mark(0,63,33);last=now;}",
        );
    }
    before(&mut engine, "    pub fn counter(a: u32)", &feed);
    engine = engine
        .replace(
            "if WIDTH == 0 && b == 16 {",
            "if WIDTH == 0 && !WIDE && b == 16 {",
        )
        .replace("fn join() {", "pub fn join() {")
        .replace("local_gate::<0>()", "local_gate::<1>()")
        .replace(
            "if WIDTH == 1 { 4 } else { 5 }",
            "if WIDTH <= 1 { 4 } else { 5 }",
        )
        .replace("if WIDTH == 1 || matches!(WIDTH, 24 | 513)", "if true")
        .replace("tt::transfers(t, f)", "tt::transfers_on(t, One, f)")
        .replace("if H == 1 { multicast(0) }", "if H == 0 { multicast(0) }")
        .replace(
            "if H == 1 {\n                    if i % window_k",
            "if H == 0 {\n                    if i % window_k",
        )
        .replace("if WIDTH==1 && self.h==0", "if WIDTH<=1 && self.h==0");
    engine = engine
        .replace("let groups = if WIDTH == 3 && t % 8", "let groups = if groups == 78 && b == 16 {if t < 104 {88} else {0}} else if WIDTH == 3 && t % 8");
    before(
        &mut engine,
        "// Untilize two groups at a time",
        "if groups==78 && b==16 {return mc;}\n",
    );
    let a = engine.find("// 128 KiB below the accumulator").unwrap();
    let b = a + engine[a..].find("    let workers = tt::Barrier").unwrap();
    let mut consume = r#"
        let serial = counter(0x1b540).load();
        let slot = |_:u32| draft_slot(serial);
        if H == 2 {
            counter(0x1b500).wait(serial + 1);
        }
    "#
    .to_owned();
    if trace {
        timed(&mut consume, "counter(0x1b500).wait(serial + 1)", "2", 6);
    }
    engine.replace_range(a..b, &consume);
    // The upper two bits accompany each FC/Down slice through prefill.
    // In between, only NoC copies and RVV packing may touch the inputs.
    after(
        &mut engine,
        "let owners = if FAST { 120 } else { 64 };",
        "let resume = hi & 16 != 0; let defer = hi & 32 != 0; let hi = hi & 7;",
    );
    engine = engine.replace(
        "if groups==78 && b==16 {return mc;}",
        "if defer || groups==78 && b==16 {return mc;}",
    );
    let accum = a + engine[a..].find("i != 0,").unwrap();
    engine.insert_str(accum, "resume || ");
    // Reorder the six compact Up/Gate groups to consume K contiguously.
    after(
        &mut engine,
        "let index = i * ((groups + 14 - t / 8) / 15) + j / 15;",
        "
        let (i,j) = if groups == 88 {
            (index % 13, t/8 + (index/13)*15)
        } else { (i,j) };",
    );
    // The optional eight-row block still interleaves groups at each K.
    // All other outputs consume contiguous panels with a live sum.
    let tag = "(if hi == 4 { 6 } else { 7 }) | pitch << 8";
    let pos = a + engine[a..].find(tag).unwrap();
    engine.insert_str(
        pos,
        "(if groups != 78 { (1 << 24) | (((defer || i+1 < k) as u32) << 25) } else {0}) | ",
    );
    // Set fidelity only for the resident native FC and transformer linears.
    // The attention products, convolution and separate head stay fixed.
    if std::env::var_os("MUSE_BUILD_DFLASH_HIFI2").is_some() {
        let output = "0x50000 + j / 15 * 16384,";
        let start = a + engine[a..].find(output).unwrap() + output.len();
        let phase = start + engine[start..].find('1').unwrap();
        assert_eq!(engine[start..=phase].trim(), "1");
        engine.replace_range(phase..=phase, "2");
    }
    let a = engine.find("        consumed.swap(index + 1);").unwrap();
    let b = a + engine[a..].find("continue;").unwrap();
    engine.replace_range(
        a..b,
        "counter(0x1b540).swap(serial+if hi==4 {2}else{1}); }\n",
    );
    assert!(engine.contains("if H == 0 {\n                    if i % window_k"));
    engine
}
fn resident_workers(mut s: String, trace: bool) -> String {
    s = s.replace("fn angles(", "#[inline(never)] fn angles(");
    s = s.replace(
        "let native = a >> 28 & 3;",
        "let native = 2 | (a >> 28 & 1);",
    );
    // Specialize the native resident only. The NV fallback has its own feeder.
    let a = s.find("if pass == 0 {").unwrap() + "if pass == 0 {".len();
    let b = a + s[a..].find("let attention = if H").unwrap();
    let b = s[..b].rfind('\n').unwrap();
    let mut qkv = include_str!("../src/draft_qkv.rs.in").to_owned();
    if trace {
        qkv = qkv.replace("proj::<H>", "proj::<H, NATIVE>");
    }
    s.replace_range(a..b, &format!("\n{qkv}"));
    s = s.replace("0 => (0, 13, 8)", "0 => (0, 13, 12)")
        .replace("g == 4 && rows", "matches!(g, 4 | 12) && rows")
        .replace("let count = if matches!(g, 4 | 78)", "if g == 12 { scale(Y,4096,data(S,36)[index as usize]); scale(Y+16384,1024,data(S,36)[(index+1) as usize]); scale(Y+20480,1024,data(S,36)[(index+2) as usize]); } else { let count = if matches!(g, 4 | 78)")
        .replace("if index == 0 || index % 7 == 0", "} if index == 0 || index % 7 == 0");
    // The 16-row hardware tilizer uses Dst, so stage those FC rows
    // via RVV like other wide batches. Down uses prepacked inputs.
    let a = s.find("    prefill::<H, true, 0, true>(").unwrap();
    let b = a + s[a..].find("    if native != 0 && g == 78").unwrap();
    s.replace_range(
        a..b,
        r#"
    let split = index % 7 == 0;
    let defer = split && part < if index == 0 { 4 } else { 2 };
    let flags = if native >= 4 || index == 0 && native == 3 { 4 } else { 0 };
    prefill::<H, true, 0, true>(team, rows, k, g, dp::BASE + panel * 18432,
        flags | ((part != 0) as u32) << 4 | (defer as u32) << 5, false);
    if defer { return; }
"#,
    );
    let a = s.find(" if index == 0 || index % 7 == 0 {").unwrap();
    let b = a + s[a..].find("\n    }\n    rendezvous();").unwrap();
    s.replace_range(a..b, "");
    s = s
        .replace("copy(TARGET, SUM, ROW);", "copy(TARGET, Y, ROW);")
        .replace(
            "if H == 4 && t < width {\n                    copy(Y, SUM, ROW);\n                }",
            "",
        );
    // Keep the 26 reduced coefficient tiles live across attention/MLP.
    // The native path no longer stages Q at 0x87000.
    let a = s.find("    if t < 26 {\n        rendezvous();").unwrap();
    let b = a + s[a..].find("    team.sync();").unwrap();
    s.replace_range(
        a..b,
        "    if H == 4 && t < 26 { copy(Q, 0x70000, 4096); }\n",
    );
    let a = s.find("fn conv<").unwrap();
    let b = a + s[a..].find("#[cfg(target_arch").unwrap();
    s.replace_range(a..b, include_str!("../src/draft_conv.rs.in"));
    s = s
        .replace(
            "conv::<H>(&mut team, base, false);",
            "conv::<H>(&mut team, base, false, if pass == 0 {added} else {0});",
        )
        .replace(
            "conv::<H>(&mut team, base + 2 * ROW, true);",
            "conv::<H>(&mut team, base + 2 * ROW, true, 0);",
        );
    // Native RHS panels already carry their exponents.
    let a = s.find("        for base in [0x10000, 0x15000]").unwrap();
    let b = a + s[a..].find("        io(t, S, PARAM").unwrap();
    s.replace_range(a..b, "");
    // In seed-only launches all five KV projections use the same
    // normalized history. The staged faces at 0xb0000 survive GQA.
    s = s.replace(
        "stage_x::<H, true, 0>(team, rows, k);",
        "if g != 4 || index == 2 { stage_x::<H, true, 0>(team, rows, k); }",
    );
    // KV owners normalize as they pack both historical and draft panels.
    let a = s
        .find("            if t < added {\n                weight::<H>(t, w + 10 * ROW + 512")
        .unwrap();
    let b = a + s[a..].find("            team.sync();").unwrap();
    s.replace_range(a..b, "");
    let a = s
        .find("        if !seed && t < width {\n            angles(")
        .unwrap();
    let b = a + s[a..].find("\n    }").unwrap();
    s.replace_range(a..b, "");
    let start = s.find("fn gqa<").unwrap();
    let end = start + s[start..].find("#[cfg(target_arch").unwrap();
    s.replace_range(
        start..end,
        concat!(
            include_str!("../src/draft_attention.rs.in"),
            include_str!("../src/draft_geometry.rs.in"),
        ),
    );
    // Share the packed decoder's ordered FP32 reduction and BF16 RNE
    // face stores. The draft has a different query scale and module alias.
    let packed = include_str!("../src/tail_packed.rs.in");
    let start = packed.find("unsafe fn edge_row(").unwrap();
    let edge = &packed[start..];
    let edge = &edge[..edge.find("\n}").unwrap() + 2];
    assert_eq!(edge.matches("[SCALE,").count(), 1);
    s.push_str("\n#[inline(never)]\n");
    s.push_str(
        &edge
            .replace("[SCALE,", "[0.088388346,")
            .replace("op::", "ops::"),
    );
    // The trace image only fits the single-shard schedule.
    if trace {
        // Perfetto already records these phases and its image has no room for counters.
        s = s.replace("clock()", "0u32");
        s = s.replace("const SPLIT: bool = true;", "const SPLIT: bool = false;");
    }
    let a = s
        .find("        if t < 4 {\n            dp::convolution")
        .unwrap();
    let b = a + s[a..].find("\n    }\n    team.sync();").unwrap();
    s.replace_range(a..b, "");
    s = s
        .replace("pub fn run<const H:", "fn run_workers<const H:")
        .replace(
            "} else if H == 1 {\n                    transfer(t, x,",
            "    transfer(t, x,",
        )
        .replace("mark(H,", "mark(if H==0 {1}else{H},");
    s.push_str(
        r#"
#[cfg(target_arch = "riscv32")]
pub fn run<const H:u32>(t:u32,a:u32)->u32 {
    if H==0 {
        for addr in [0x1b500,0x1b540,0x1b700,0x1b800] {counter(addr).swap(0);}
    }
    join();
    let mut timing = t;
    if H==0 {feed_draft(t,a);}
    else if H==1 {timing = run_workers::<0>(t,a);counter(0x1b800).swap(1);}
    else {run_workers::<H>(t,a);}
    join();
    if a & (1<<30)==0 && t<4 {dp::convolution::<H>(t,26 + 32 * BODY8 as u32);}
    timing
}
"#,
    );
    if trace {
        s = s
            .replace(
                "pub fn run<const H:u32>",
                "pub fn run<const H:u32,const NATIVE:bool>",
            )
            .replace("run_workers::<0>", "run_workers::<0,NATIVE>")
            .replace("run_workers::<H>", "run_workers::<H,NATIVE>");
    }
    if draft_body8() {
        s = s
            .replace("2 | (a >> 28 & 1)", "6u32")
            .replace("2 | (a>>28 & 1)", "6u32");
    }
    s.replace("BODY8", &draft_body8().to_string())
}

pub(super) fn draft_body8() -> bool {
    env::var("MUSE_BUILD_DFLASH_BODY").as_deref() == Ok("bfp8")
}

pub(super) fn resident(narrow: &Path, kernels: &mut String, engine: &str, small: &str) {
    let key = "(WIDTH == 0 || WIDTH == 3) && RING_READ && matches!(hi, 0 | 4)";
    let start = small.rfind("#[tt_bare::tile(").unwrap();
    let draft = small[..start].rfind("#[tt_bare::tile(").unwrap();
    for (name, flag) in [("dflash_resident", "true"), ("dflash_nv", "false")] {
        let dir = narrow.join(name);
        fs::create_dir_all(&dir).unwrap();
        let native_engine = engine.replace(key, flag);
        fs::write(
            dir.join("engine.rs"),
            if flag == "true" {
                draft_ring(native_engine)
            } else {
                native_engine
            },
        )
        .unwrap();
        let resident = read("dflash_resident")
            .replace("dynamic::<H, true>", &format!("dynamic::<H, {flag}>"))
            .replace(
                "let native = a >> 28 & 3;",
                if flag == "false" {
                    "let native = 0;"
                } else {
                    "let native = a >> 28 & 3;"
                },
            )
            .replace(
                "if native != 0 && index != 0",
                &format!("if {flag} && native != 0 && index != 0"),
            );
        fs::write(dir.join("dflash_resident.rs"), resident).unwrap();
        *kernels += &small[draft..start]
            .replace(
                "src/dflash_resident.rs",
                dir.join("dflash_resident.rs").to_str().unwrap(),
            )
            .replace(
                "src/hw_nvfp4.rs",
                narrow.join("hw_nvfp4.rs").to_str().unwrap(),
            )
            .replace("pub mod dflash_resident", &format!("pub mod {name}"))
            .replace("src/engine.rs", dir.join("engine.rs").to_str().unwrap());
    }
    *kernels += &format!("{}{}", &small[..draft], &small[start..])
        .replace("src/engine.rs", narrow.join("engine.rs").to_str().unwrap())
        .replace(
            "src/hw_nvfp4.rs",
            narrow.join("hw_nvfp4.rs").to_str().unwrap(),
        );
}

pub(super) fn assemble(out: &Path, kernels: &mut String) {
    // Keep the shared schedule byte-identical for prefill_2d. The device
    // image ID includes every module, even functions removed by LTO.
    println!("cargo:rerun-if-changed=src/draft_layout.rs.in");
    let mut head_schedule = read("schedule");
    let start = head_schedule.find("// Bank zero holds all 53").unwrap();
    let end = head_schedule.find("pub const DRAFT_HIGH").unwrap();
    head_schedule.replace_range(start..end, "");
    let start = head_schedule.find("pub const fn draft_head").unwrap();
    let end = head_schedule.find("pub const KV_1M").unwrap();
    head_schedule.replace_range(start..end, include_str!("../src/draft_layout.rs.in"));
    // Specialize only the native draft head. Even a dead branch in the
    // shared engine can change RV32 code layout in prefill_2d.
    for (module, base) in [
        ("dflash_head_topk", out.join("window")),
        ("dflash_head_topk_trace", out.join("measured")),
    ] {
        let old = base.join("engine.rs");
        let dir = base.join("head");
        fs::create_dir_all(&dir).unwrap();
        let new = dir.join("engine.rs");
        let mut engine = fs::read_to_string(&old).unwrap();
        if draft_body8() {
            engine = engine.replace("1 + i % 7,", "t % 8,").replace(
                "DRAFT_HIGH + (i / 7) * PANEL8",
                "DRAFT_BASE + (high_offset + panel) * PANEL8",
            );
        }
        let a = engine
            .find("if RING_READ {\n                                for i in 0..64 {")
            .unwrap();
        let b = a + engine[a..]
            .find("unsafe {\n                                let q =")
            .unwrap();
        engine.replace_range(a..b, include_str!("../src/draft_select.rs.in"));
        assert_eq!(engine.matches("| (if b <= 16 {").count(), 1);
        fs::write(
            &new,
            draft_ring(engine)
                // Walk all 13 panels of each vocabulary group in Dst.
                .replace("let bytes = if hi == 4 { PANEL8 } else { 18432 };",
                    "let (i,j) = (index % 13, t/8 + index/13 * 15); let bytes = if hi == 4 { PANEL8 } else { 18432 };")
                .replace("(if hi == 4 { 6 } else { 7 }) | pitch << 8",
                    "(1 << 24) | (((i < 12) as u32) << 25) | (if hi == 4 { 6 } else { 7 }) | pitch << 8")
                // 13 compact inputs end at 0x124000. Sixteen BFP4 panels
                // fit before 0x16c000, below trace storage.
                .replace("let slots = if hi == 4 { 3 } else { 7 }; let slot = |i: u32| 0x30000 + (i % slots) * bytes;",
                    "let slots = if hi == 4 { 8 } else { 16 }; let slot = |i: u32| 0x124000 + (i % slots) * bytes;")
                // Each hart owns whole lists. Reject below-threshold keys
                // before entering the insertion routine, preserving FP32 ties.
                .replace("if WIDTH == 3 && H == 0 {\n                    let stripe", "if WIDTH == 3 && (RING_READ || H == 0) {\n                    let stripe")
                .replace("groups == 35 {", "matches!(groups, 35 | 395) {")
                .replace("                        34\n", "                        groups - 1\n")
                .replace("| (if b <= 16 {", "| (if b <= 8 { 1 } else if b <= 16 {")
                .replace("let compact = resident ||", "let compact = matches!(hi, 0 | 4) || resident ||")
                .replace("if !(WIDTH == 3 && compact && w != weights(52, 0)) {", "{")
                .replace("if H == 1 { multicast(0) }", "if H == 1 && (!compact || w == weights(52, 0)) { multicast(0) }"),
        )
        .unwrap();
        let end = kernels.find(&format!("pub mod {module} {{")).unwrap();
        let start = kernels[..end].rfind("#[tt_bare::tile(").unwrap();
        let schedule = dir.join("schedule.rs");
        fs::write(&schedule, &head_schedule).unwrap();
        // The native head has a single X window. The pack semaphore
        // protects Dst until TRISC2 retires the previous group.
        let source_hw = base.join("hw_nvfp4.rs");
        let head_hw = dir.join("hw_nvfp4.rs");
        let body = draft_product(fs::read_to_string(&source_hw).unwrap());
        fs::write(&head_hw, body).unwrap();
        let attrs = kernels[start..end]
            .replace(source_hw.to_str().unwrap(), head_hw.to_str().unwrap())
            .replace(old.to_str().unwrap(), new.to_str().unwrap())
            .replace("src/schedule.rs", schedule.to_str().unwrap());
        assert!(
            attrs.contains(new.to_str().unwrap()) && attrs.contains(schedule.to_str().unwrap())
        );
        kernels.replace_range(start..end, &attrs);
    }
    for trace in [false, true] {
        let name = if trace {
            "dflash_resident_trace"
        } else {
            "dflash_resident"
        };
        let dir = if trace {
            out.join("native")
        } else {
            out.join("window/dflash_resident")
        };
        let engine = dir.join("engine.rs");
        fs::write(
            &engine,
            stream_draft(fs::read_to_string(&engine).unwrap(), trace),
        )
        .unwrap();
        // Use the same trimmed FP32 packer for projection and SDPA.
        let old_hw = if trace {
            out.join("measured/hw_nvfp4.rs")
        } else {
            out.join("window").join("hw_nvfp4.rs")
        };
        let new_hw = dir.join("hw_nvfp4.rs");
        let body = fs::read_to_string(out.join("window/hw_nvfp4.rs"))
            .unwrap()
            .replace(
                "if (!SHORT || y == 0x54000)",
                "if !TRIM && (!SHORT || y == 0x54000)",
            )
            .replace("if panels <= 8 {", "if !TRIM && panels <= 8 {");
        let body = draft_product(body);
        fs::write(&new_hw, body).unwrap();
        let end = kernels.find(&format!("pub mod {name} {{")).unwrap();
        let start = kernels[..end].rfind("#[tt_bare::tile(").unwrap();
        let attrs = kernels[start..end].replace(old_hw.to_str().unwrap(), new_hw.to_str().unwrap());
        let attrs = if trace {
            attrs.replace(
                "opt=\"z\"",
                "opt=\"z\",inline_threshold=20,unroll_threshold=0",
            )
        } else {
            attrs
        };
        assert!(attrs.contains(new_hw.to_str().unwrap()));
        kernels.replace_range(start..end, &attrs);
        let input = if trace {
            out.join("dflash_resident.rs")
        } else {
            dir.join("dflash_resident.rs")
        };
        let resident = dir.join("dflash_resident.rs");
        fs::write(
            &resident,
            resident_workers(fs::read_to_string(&input).unwrap(), trace),
        )
        .unwrap();
        if trace {
            let old = out.join("perfetto.rs");
            let new = dir.join("perfetto.rs");
            let perf = fs::read_to_string(&old)
                .unwrap()
                .replace("rendezvous", "join")
                .replace("Team::<0>", "Team::<3>");
            fs::write(&new, perf).unwrap();
            let end = kernels.find(&format!("pub mod {name} {{")).unwrap();
            let start = kernels[..end].rfind("#[tt_bare::tile(").unwrap();
            let attrs = kernels[start..end]
                .replace(old.to_str().unwrap(), new.to_str().unwrap())
                .replace(input.to_str().unwrap(), resident.to_str().unwrap());
            assert!(
                attrs.contains(new.to_str().unwrap()) && attrs.contains(resident.to_str().unwrap())
            );
            kernels.replace_range(start..end, &attrs);
        }
    }
}
