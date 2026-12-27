use super::patch::*;
use std::{env, fs, path::Path};

pub(super) fn ring_verify(mut s: String, trace: bool) -> String {
    let a = s
        .find("            let mut state = att::Online::new")
        .unwrap();
    let b = a + s[a..]
        .find("\n        }\n    }\n    rendezvous();")
        .unwrap();
    s.replace_range(a..b, include_str!("../src/tree_block.rs.in"));
    // Stage X already synchronizes direct norm sends before packing.
    s = s.replace("            team.sync();\n            if WIDTH == 2 {\n                if p != 3", "            if p%2!=0 {team.sync();}\n            if WIDTH == 2 {\n                if p != 3");
    let start = s.find("    if H == 0 {\n        for base").unwrap();
    let end = start + s[start..].find("    rendezvous();").unwrap();
    s.replace_range(start..end, "");
    s = s
        .replace("0x140000", "0xd0000")
        .replace("pub fn run<const H:", "pub fn verify_workers<const H:");
    before(
        &mut s,
        "    }\n    if H == 0 && t < n {\n        io(t, R, INPUT + t * HIDDEN, HIDDEN, true);",
        "if matches!(l,1|13|25|37|49){team.sync();}",
    );
    let a = s
        .find("        let mut p = 0;\n        while p < pos")
        .unwrap();
    let b = a + s[a..].find("        broadcast(kv,").unwrap();
    let prefix = s[a..b].to_owned();
    s.replace_range(a..b, "");
    before(
        &mut s,
        "    if H == 4 && part < parts {\n        for h in first..end {\n            tree_head",
        &format!("if H==0 && t==0 {{{prefix}}}\n"),
    );
    if trace {
        s = s.replace("mark(H,", "mark(if H==0 {1}else{H},");
    }
    s.push_str(
        r#"
#[cfg(target_arch = "riscv32")]
pub fn run<const H:u32,const WIDTH:u32,const FAST:bool,const FORMAT:u32>(t:u32,a:u32)->u32 {
    begin_ring::<H,false>(t, (a>>20 & 127)<=16);
    if H==1 {verify_workers::<0,WIDTH,FAST,FORMAT>(t,a);counter(0x1b800).swap(1);}
    else if H!=0 {verify_workers::<H,WIDTH,FAST,FORMAT>(t,a);}
    finish_ring();
    t
}
"#,
    );
    s
}
// Private verifier copies only. Keep the shared prefill and short images intact.
fn long_attention(mut source: String, fine: bool, polynomial: bool) -> String {
    source.push_str(&format!("\nconst VERIFY_FINE: bool = {fine};\n"));
    // Match B=1 by rounding Q before applying the attention scale.
    let packed_scale = if polynomial {
        "1f32.to_bits()"
    } else {
        "0x3e0293eeu32"
    };
    source.push_str(&include_str!("../src/softmax_pack_q.rs.in").replace(
        "scale=in(reg)0x3e0293eeu32",
        &format!("scale=in(reg)if rows == 64 {{{packed_scale}}} else {{1f32.to_bits()}}"),
    ));
    source.push_str(include_str!("../src/packed_decode.rs.in"));
    source
}

// Keep the final residual in R for a separate vocabulary launch. The
// BRISC ring must service requests through the last post-norm read.
fn long_engine(mut v: String) -> String {
    v = v
        .replace(
            "for start in (0..k).step_by(window_k as usize) {",
            "{let start=0u32;",
        )
        .replace("if pos<=192", "if false")
        .replace("if pos<=24", "if false")
        .replace("let parts = blocks.min(3);", "let parts=3;")
        .replace(
            "let parts = if short { 0 } else { blocks.min(7) };",
            "let parts=7;",
        )
        .replace("if HEAD || mode & 4096 != 0 {", "if HEAD {")
        .replace(
            "counter(0x1b700).swap(0);\n        if HEAD",
            "counter(0x1b700).swap(0);counter(0x1b800).swap(0);\n        if HEAD",
        );
    let i = v
        .find("            if HEAD {\n                for g in (lane..")
        .unwrap();
    let j = v[i..]
        .find("        });\n    }\n}\npub fn finish_ring")
        .unwrap()
        + i;
    v.replace_range(i..j, "while counter(0x1b800).load()==0 {serve(q);}\n");
    let i = v.find("let token=ring_head::<H,WIDTH>").unwrap();
    let j = v[i..].find("            if WIDTH == 3 {").unwrap() + i;
    v.replace_range(i..j, "if H==0 {counter(0x1b800).swap(1);} }\n");
    v
}

// Reuse the online kernel's polynomial and FP32 lane sums with a fixed
// zero reference. The existing verify_exp suffix owns cross-panel sums
// and the final horizontal reduction. It clobbers L1 when adding the
// previous panel, so reload the attention scale for every four rows.
fn verify_polynomial() -> String {
    let base = include_str!("../src/packed_softmax.rs.in");
    let start = base.find("        for j in 0..8 {").unwrap();
    let end = base.find("        issue!(0x7c000030);").unwrap();
    let body = &base[start..end];
    let subtract_max = "            issue!(0x850a3032);";
    assert_eq!(body.matches(subtract_max).count(), 1);
    // Keep generated line numbers stable for the measured device image.
    let setup = concat!(
        "imm(2, 12582912.); for g in 0..rows / 4 {",
        "imm(1, 0.088388346); let r = g*4; let a = g/2*32 + g%2*4; ",
    );
    format!("{setup}{}", body.replace(subtract_max, ""))
}

fn long_matrix(mut hw: String, fine: bool, polynomial: bool, hybrid: bool) -> String {
    let i = hw.find("    #[inline(never)]\n    pub fn pack_p(").unwrap();
    let j = hw[i..].find("// Dst 384").unwrap() + i;
    hw.replace_range(i..j, "");
    let i = hw
        .find("    #[inline(never)]\n    pub fn block_exp(")
        .unwrap();
    let j = hw[i..].find("// One MVMUL").unwrap() + i;
    hw.replace_range(i..j, include_str!("../src/packed_softmax.rs.in"));
    hw = hw.replace(
        "for r in (0..rows).step_by(4) {",
        "for g in 0..rows/4 { let r=g*4;",
    );
    hw=hw.replace("for g in 0..rows/4 { let r=g*4;\n                op(0x50840000 + r / 8 * 32 + r % 8 + face * 8);\n                op(0x41000000 + u32::from(r + 4 == rows));", "for g in 0..rows/8 { let a=0x50840000+g*32+face*8;op(a);issue!(0x41000000);op(a+4);op(0x41000000+u32::from(g+1==rows/8));");
    // Share the MOP setup between both heights to fit the RV32 mailbox.
    let start = hw.find("let configure = |i: u32, v: u32|").unwrap();
    let end = hw[start..].find("// TRISC0 unpacks").unwrap() + start;
    let i = hw[start..].find("let shape = panels").unwrap() + start;
    let body = hw[i..end]
        .replace("SHORT", "short")
        .replace("panels == 32", "false")
        .replace("panels != 32", "true")
        .replace("if panels <= 8", "if true")
        .replace("short && panels == 4", "short")
        .replace("if (short || TRIM) && fmt & 0xff00 != 0", "if false")
        .replace("block_exp(16);", "block_exp(if short {16} else {64});")
        .replace(
            "mask_decode(mask,",
            "mask_decode(if short {16} else {64}, mask,",
        );
    hw.replace_range(
        start..end,
        &format!("let configure=cfg; let short = fmt >> 31 == 0; {body}"),
    );
    let start = hw.find("fn mask_decode(").unwrap();
    let end = hw[start..].find("fence();").unwrap() + start;
    let body = hw[start..end]
        .replace("mask_decode(", "mask_decode(rows:u32,")
        .replace("0..16", "0..rows");
    hw.replace_range(start..end, &body);
    if fine {
        let exponent = if polynomial && hybrid {
            include_str!("../src/verify_hybrid_poly.rs.in").to_owned()
        } else if polynomial {
            verify_polynomial()
        } else {
            include_str!("../src/softmax_fine.rs.in")
                .replace("    done.swap(tag + 1);", "")
                .replace("    if !first { zero.wait(tag + 1); }", "")
        };
        // The polynomial takes unscaled scores and clamps at -80
        // after multiplying by 1/sqrt(128). The quadratic takes log2.
        let mask = if polynomial { "-910f32" } else { "-116f32" };
        let constants = include_str!("../src/peak_pipe_exp.rs.in")
            .split("// Two independent")
            .next()
            .unwrap();
        let kernel = include_str!("../src/verify_fine.rs.in").replace("// INSERT_FINE", &exponent);
        before(
            &mut hw,
            "#[inline(never)]\npub fn block_exp(rows:",
            &format!("{constants}{kernel}\n"),
        );
        hw = hw.replace(
            "let short = fmt >> 31 == 0;",
            "let short = fmt >> 31 == 0; let last_key = fmt & (1 << 30) != 0;",
        );
        hw = hw
            .replace(
                "block_exp(if short {16} else {64});",
                "if short {block_exp(16);} else {verify_exp(first,last_key);}",
            )
            .replace(
                "mask,(-1e30f32).to_bits()",
                &format!("mask,(if short {{-1e30f32}} else {{{mask}}}).to_bits()"),
            )
            .replace(
                "mask,0); }",
                "mask,0); } if !short { pack_faces(0x3d000,64,64); }",
            );
    }
    if hybrid {
        // Use the same fixed reference for the 16-row tail and 64-row prefix.
        // This also eliminates online PV rescaling from the SWA path.
        let start = hw.find("                if short && false {").unwrap();
        let stop = start + hw[start..].find("                    op(0xa6010005);\n                    op(0xa5000004);\n                    drain();").unwrap();
        hw.replace_range(start..stop, "                {\n");
        let start = hw
            .find("                    if mask!=64 { mask_decode(if short")
            .unwrap();
        let stop = start + hw[start..].find("                op(0xa4000008);").unwrap();
        hw.replace_range(
            start..stop,
            r#"
                    let n = height * 8;
                    if mask!=64 { mask_decode(n, mask,(-910f32).to_bits()); }
                    verify_exp(first,last_key,n);
                    if mask!=64 { mask_decode(n, mask,0); }
                    pack_faces(0x3d000,n,64);
                } else {
                    op(0x5e803c00);
                    cfg(13, 16384);
                    fence();
                    op(0x5480000f);
                    for i in 0..height * 8 {
                        op(0x50840000 + i * 4);
                        op(0x41000000 + u32::from(i + 1 == height * 8));
                    }
                }
                drain();
"#,
        );
        hw = hw
            .replace(
                "fn verify_exp(first: bool, last: bool)",
                "fn verify_exp(first: bool, last: bool, rows:u32)",
            )
            .replace("let rows = 64;\n    let bank = 0;", "let bank = 0;")
            .replace("if !short || false {", "if true {");
    }
    hw
}

// Specialize only the full-tile verifier. The shared parallel images keep their L1 layout.
fn tree32(mut v: String) -> String {
    let start = v.find("                    if pitch == 32 {").unwrap();
    let stop = start
        + v[start..]
            .find("\n                }\n                op(0xa2ff8010);")
            .unwrap();
    v.replace_range(start..stop,r#"
        // Record the 15 common MVMULs once per group. The last
        // instruction alone advances fidelity or retires the bank.
        if k==0 && p==0 {
            op(0x040000f3);
            unsafe {crate::tt_bare::tensix_seq!(0x26004000u32,0x26004020u32,0x26004040u32,0x26008060u32,0x26004008u32,0x26004028u32,0x26004048u32,0x26008068u32,0x26004010u32,0x26004030u32,0x26004050u32,0x26008070u32,0x26004018u32,0x26004038u32,0x26004058u32);
        }
        } else {op(0x040000f0);}
        op(0x2600c078);
        if phases==3 {op(0x040000f0);op(0x2600c078);}
        op(0x040000f0);
        op(if p+1==panels*8 && k==3 {0x26c0c078}else{0x2680c078});
    "#);
    let end = v.find("// Each slot includes a local synthetic").unwrap();
    let mut panel = v.split_off(end);
    for (from, to) in [
        ("let b=16u32;", "let b=32u32;"),
        ("0xd6100000,256", "0xd6100000,512"),
        (
            "(t%16)*512",
            "((if t<64 {t} else if t<92 {t-60} else {t-56})%32)*512",
        ),
        ("t<16 {io(t,R", "t<32 {io(t,R"),
        ("if b<=8 {8u32}else{16u32}", "32u32"),
        ("if b<=8 {8}else{16}", "32"),
        ("if b<=8 {2048} else {4096}", "8192"),
        ("13*if b<=8 {8192}else{16384}", "13*32768"),
        ("n == 39 * 16384", "n == 39 * 32768"),
        ("0x88000", "0x60000"),
        ("0xbc000", "0x48000"),
        ("0xc0000", "0xc8000"),
        ("const W: u32 = 0x80000", "const W: u32 = 0xd2000"),
        ("W+j*4096", "W+j*10240"),
        ("W+4096", "W+10240"),
        ("batch_chunk(b)", "40u32"),
        (
            "batch_owner(c, rows, group, strips)",
            "c+rows*(group/(40*strips))",
        ),
        ("0x80000 + t * 64", "0x46000 + t * 64"),
        ("reduce(0x80000", "reduce(0x46000"),
        ("let best = 0x70000", "let best = 0x44000"),
        ("0x50000", "0x48000"),
        (
            "0x70000 + (s + r - 1) * 16384",
            "0x54000 + (s + r - 1) * 8192",
        ),
        ("0x70000 + (s+r-1)*16384", "0x54000 + (s+r-1)*8192"),
        ("0x48000 + r * 16384", "0x48000 + r * 8192"),
        ("0x48000 + s * 16384", "0x48000 + s * 8192"),
        ("0x48000+r*16384", "0x48000+r*8192"),
        ("0x48000+s*16384", "0x48000+s*8192"),
        ("0x48000 + pair * 32768", "0x48000 + pair * 16384"),
        ("load_inputs(g,g+16384", "load_inputs(g,g+8192"),
        (" * slices + c / 64) * 16384", " * slices + c / 64) * 8192"),
        (
            "pos<=192 && t%4==0 && t/32 < pos.div_ceil(64)",
            "pos<=64 && t%4==0 && t<64",
        ),
        (
            "packed_bank(l,t/16%2,t/32),packed_kv(l,t/32),0xd4000",
            "packed_bank(l,t/32,0),packed_kv(l,0),0xd8000",
        ),
    ] {
        assert!(v.contains(from), "missing Tree32 specialization {from}");
        v = v.replace(from, to);
    }
    // Pack the two 16-row halves at a 32-row face stride.
    panel = panel
        .replace("pitch*32", "16*32")
        .replace("0..pitch {", "0..16 {")
        .replace("r+1 == pitch", "r+1 == 16");
    let a = panel.find("    assert!(0x70000 + 13").unwrap();
    let b = panel.find("    if BATCH_STREAM").unwrap();
    panel.replace_range(
        a..b,
        r#"
    // Projection and attention are separate barrier-delimited lifetimes.
    // The 13 packed slices land on tile 119. Only tiles 0..7 have
    // attention rows while packing. Publication follows their last read.
    assert!(0x1cc00 + 32*16 <= 0x1d000);
    assert!(0x1f000 + 52*64 <= 0x20000);
    assert!(0x30000 + 32*2048 <= 0x40000);
    assert!(0x40000 + 32*256 <= 0x44000);
    assert!(0x44000 + 32*64 <= 0x46000);
    assert!(0x46000 + 120*64 <= 0x48000);
    assert!(0x48000 + 32768 <= 0x58000);
    assert!(0x48000 + 12*8192 <= 0x60000);
    assert!(0x60000 + 13*32768 <= 0xc8000);
    assert!(0xc8000 + 34816 <= 0xd2000);
    assert!(0xd2000 + 2*10240 <= 0xd8000);
    assert!(0xd8000 + 17408 <= 0xe0000);
    assert!(super::super::fpu_attn::END <= 0x58000);
    assert!(0x58000 + 32*2048 <= 0x70000);
    assert!(0x70000 + 32*2048 <= 0x80000);
    assert!(0x80000 + 32*4 <= 0xc8000);
    assert!(0x158000 + 3*10240 <= 0x160000);
"#,
    );
    v + &panel
}

fn eight_attention() -> (&'static str, &'static str) {
    include_str!("../src/verify_eight.rs.in")
        .split_once("// Standalone FP32 verifier\n")
        .unwrap()
}

// Insert private KV appends after the IO barrier and before matrix_run.
// Only single-node jobs own mutable keys. Packed jobs use a common upper
// bound, so they compute visibility as if there were just one query.
fn hybrid_prefix(mut prefix: String, long: bool) -> String {
    let start = if long {
        prefix
            .find("                let base = j.first + i * 64;\n                // On global")
            .unwrap()
    } else {
        prefix
            .find("                // For a tree query only")
            .unwrap()
    };
    let stop = prefix[start..]
        .find("                let mask = (")
        .unwrap()
        + start;
    prefix.replace_range(start..stop, include_str!("../src/verify_append.rs.in"));
    if long {
        prefix = prefix
            .replace(
                "valid.start * 128 + valid.end",
                "visible.start * 128 + visible.end",
            )
            .replace(
                "let visible = j.visible(0, base);",
                "let mut bounds = j; bounds.tokens=1; let visible = bounds.visible(0,base);",
            );
    }
    prefix.push_str("\nmod hybrid {\n");
    prefix.push_str(
        include_str!("../src/kv_bfp4.rs")
            .split_once("/// One of four")
            .unwrap()
            .0,
    );
    prefix.push_str("\n}\n");
    if long {
        // A speculative node near the context limit may cross into a
        // fresh global panel. Skip GDDR for panels initialized in L1.
        prefix = prefix.replace("if tile == root {", "if j.tokens == 1 && block * 64 >= j.address && (block < 32 || j.layer % 4 == 3) {} else if tile == root {");
        let start = prefix
            .find("                    if packed && VERIFY_FINE {")
            .unwrap();
        let stop = start
            + prefix[start..]
                .find("                for half in 0..2 {")
                .unwrap();
        prefix.replace_range(start..stop, r#"
                    if i + 1 == j.blocks {
                        for r in 0..rows {
                            let row = &mut *(STATE as *mut Row).add(r as usize);
                            row.max = 0.;
                            row.sum = (0xffbdd000u32 as *const f32).add(16 * r as usize).read_volatile();
                        }
                    }
                }
"#);
        prefix = prefix
            .replace("VERIFY_FINE && packed && i + 1", "i + 1")
            .replace("if packed { i != 0 } else { i == 0 }", "i != 0")
            .replace("hw::spill::<true>();", "");
    } else {
        prefix=prefix.replace("SCORES + mask * 16","if mask==64 {SCORES} else {SCORES+16}")
                .replace("if H == 4 { block_state(16); }",r#"
                if H == 4 {
                    if mask==64 {block_state(16);} else {
                        softmax::<true>(j,base,region(SCORES+16,4096),region(STATE,16),region(STATE+768,64));
                    }
                }
"#);
    }
    prefix
}

// Keep each width's projection and distribution code. Hybrid gives each
// node a private packed tail and uses slot one for the shared global prefix.
fn hybrid_attention(mut block: String, rows: u32, long: bool) -> String {
    let (ranks, stride) = if rows == 8 { (7, 2048) } else { (3, 4096) };
    let start = block.find("    if rank < parts {").unwrap();
    let stop = block[start..]
        .find(if rows == 8 {
            "        rendezvous();\n        if H == 0 && t >= 8 {"
        } else {
            "        rendezvous();\n        if H == 0 {\n            // Split at four-head"
        })
        .unwrap()
        + start;
    let mut body = include_str!("../src/verify_hybrid.rs.in")
        .replace("LONG", &long.to_string())
        .replace("RANKS", &ranks.to_string())
        .replace("NODES", &rows.to_string())
        .replace("HEADS", &(64 / rows).to_string())
        .replace("STRIDE", &stride.to_string());
    if long {
        body = body.replace("// INSERT_GLOBAL", &format!(
            "if packed {{ team.sync(); packed_global::<H, WIDTH, {rows}>(team, l, pos, first, end); }}"
        )).replace("DECODE", "f::decode_shared::<H,DefaultCache>");
        let global = include_str!("../src/packed_global.rs.in")
            .replace("pos.div_ceil(64)", "pos / 64")
            .replace(
                "f::MERGE + (h - first)",
                &format!("f::MERGE + {stride} + (h - first)"),
            )
            .replace("f::MERGE_STATS + s * 768", "f::MERGE_STATS + 192 + s * 768")
            .replace(
                "f::decode::<H, true, DefaultCache>",
                "f::decode_shared::<H,DefaultCache>",
            );
        block.push_str(&global);
    } else {
        body = body.replace("DECODE", "f::decode::<H,true,DefaultCache>");
    }
    block.replace_range(start..stop, &body);
    // Disable the BFP8-only quartet prefetch.
    block.replace("pos <= 192", "false")
}

pub(super) fn assemble(
    ring: &Path,
    dir: &Path,
    eight: &Path,
    trace: bool,
    extra: &str,
    kernels: &mut String,
) {
    for (name, rows) in [
        ("verify_eight", 8),
        ("verify_eight_fp32", 8),
        ("verify_sixteen_fp32", 16),
        ("verify_eight_bfp4", 8),
        ("verify_sixteen", 16),
        ("verify_thirtytwo", 32),
        ("verify_eight_head", 8),
        ("verify_sixteen_head", 16),
        ("verify_eight_long", 8),
        ("verify_eight_bfp4_long", 8),
        ("verify_sixteen_long", 16),
        ("verify_sixteen_bfp4_long", 16),
        ("verify_sixteen_bfp4", 16),
    ] {
        let long = name.ends_with("_long");
        let head = name.ends_with("_head");
        let fp32 = name.ends_with("_fp32");
        if (long || head || fp32) && trace {
            continue;
        }
        let verify = dir.join(name);
        fs::create_dir_all(&verify).unwrap();
        let base = if rows == 8 { eight } else { dir };
        let mut v = fs::read_to_string(base.join("engine.rs")).unwrap();
        if rows >= 16 && !trace {
            before(&mut v, "        let head_only = WIDTH == 3", "let b=16u32;");
        }
        // Reuse the batch FPU mask and packer with shared prefix addresses.
        let batch = ring.join("batch/fpu_attn.rs");
        let prefix = fs::read_to_string(&batch)
            .unwrap()
            .replace(
                "stream_kv(j.bank, j.address, j.layer, block)",
                "packed_kv(j.layer, block)",
            )
            .replace("if TREE && j.first + i * 64", "if j.first + i * 64");
        assert!(
            prefix.contains("packed_kv(j.layer, block)")
                && prefix.contains("bounds.start += j.address")
        );
        // A resident verifier panel is immutable. Never write it back.
        let prefix = if rows >= 16 {
            prefix.replace("if j.leader == 1 {", "if false {")
        } else {
            prefix
        };
        let prefix = if rows == 32 {
            prefix.replace("0xd4000", "0xd8000")
        } else {
            prefix
        };
        let million = name.contains("_bfp4");
        let prefix = if million {
            // Preserve the three-slot BFP8 L1 stride. Only the
            // global layer transfer and matrix format shrink.
            prefix.replace(
                "packed_kv(j.layer, block), slot(i), 17408",
                "kv_address(true, j.layer, block), slot(i), bytes",
            )
        } else {
            prefix
        };
        let mode = env::var("MUSE_BUILD_VERIFY_FINE");
        // Both widths use 64 packed rows. Only the number of head
        // slices changes, so the polynomial has the same Dst footprint.
        // Default to the validated fixed-reference polynomial; allow
        // MUSE_BUILD_VERIFY_FINE=0|online to restore the legacy online path.
        let polynomial =
            long && (mode.is_err() || matches!(mode.as_deref(), Ok("poly" | "")));
        let fine = polynomial || (!million && rows == 8 && mode.as_deref() == Ok("1"));
        let prefix = if long {
            long_attention(prefix, fine, polynomial)
        } else {
            prefix
        };
        // Keep the online suffix when legacy online long kernels or tracing are used.
        let append = million && !trace && (!long || polynomial);
        let prefix = if append {
            hybrid_prefix(prefix, long)
        } else {
            prefix
        };
        fs::write(verify.join("fpu_attn.rs"), prefix).unwrap();
        let block = if fp32 {
            eight_attention().1.replace("NODES", &format!("{rows}u32"))
        } else if rows == 32 {
            include_str!("../src/verify_thirtytwo.rs.in").to_owned()
        } else if rows >= 16 {
            include_str!("../src/verify_sixteen.rs.in").to_owned()
        } else {
            eight_attention().0.to_owned()
        };
        let mut block = block;
        if append {
            block = hybrid_attention(block, rows, long);
        } else if million && rows == 16 {
            block = block.replace("pos <= 192", "false");
            let start = block.find("            // A node sees").unwrap();
            let stop = block[start..]
                .find("        }\n        rendezvous();")
                .unwrap()
                + start;
            block.replace_range(
                start..stop,
                include_str!("../src/verify_hybrid_suffix.rs.in"),
            );
            block = block.replace(
                "f::MERGE + (i - first) * 512",
                "f::MERGE + 3 * 4096 + (i - first) * 512",
            );
        }
        if long && !append {
            block = block.replace("let short = pos <= 24 || unsafe { (0x1cc0c as *const u32).read_volatile() == 2 };", "let short = false;")
                        .replace("pos <= 192", "false")
                        .replace("if rank < parts {", &format!("let packed=l%4==3; let parts=if packed {{1}} else {{parts}}; if packed {{packed_global::<H,WIDTH,{rows}>(team,l,pos,first,end);}} else if rank < parts {{"));
            let i = block.find("// Pull only").unwrap();
            block = format!(
                "{}{}\n{}",
                &block[..i],
                block[i..].replacen("if H == 0 {", "if H == 0 && !packed {", 1),
                include_str!("../src/packed_global.rs.in")
            );
            if rows == 16 {
                // Reuse the verifier transfer routine to leave mailbox
                // space for the shared-panel handshakes.
                let start = block
                    .find("            // At most six independent reads.")
                    .unwrap();
                let stop = start
                    + block[start..]
                        .find("        }\n        rendezvous();")
                        .unwrap();
                block.replace_range(
                    start..stop,
                    r#"
            for i in 0..parts {
                let peer = root + 32 * i;
                transfer(t, f::MERGE + i * 4096, peer, f::OUT + first * 512, size, false, One);
                transfer(t, f::MERGE_STATS + i * 192, peer, f::STATE, 192, false, One);
            }
"#,
                );
            }
            let heads = 64 / rows;
            block=block.replace("f::decode::<H, true, DefaultCache>(", "f::decode_shared::<H,DefaultCache>(")
                        .replace("for h in first..end {",&format!("for h in first..end {{ let stat=if packed {{h/{heads}*64+owner*{heads}+h%{heads}}} else {{h}};"))
                        .replace(" + h * 12, 3)", " + stat * 12, 3)");
        }
        before(&mut v, "pub(crate) fn independent<", &block);
        v=v.replace("0x1e000","0x1f000").replace("independent::<H, WIDTH>(&mut team, b, l, pos, a & (1<<29) != 0)","verify_attention::<H,WIDTH>(&mut team,l,pos)")
                    .replace("if t < b {\n                        io(t, 0x1c800, INPUT + b * HIDDEN + t * 512, 512, false)", "{io(t,0x1cc00,0xd6100000,128,false);io(t,0x1c800,INPUT+b*HIDDEN+(t%8)*512,512,false)")
                    .replace("!post || i == 207","!post || i == 207 || matches!(i,7|55|103|151|199)")
                    .replace("if p==3 && l+1==layers {team.sync();}", "if p==3 && l+1==layers {team.sync();} if p==3 && matches!(l,1|13|25|37|49){team.sync();if h==0 && t<8 {io(t,R,0xd6900000+(l/12*64+t)*HIDDEN,HIDDEN,true);}}");
        if rows >= 16 {
            v = v
                .replace("0xd6100000,128", "0xd6100000,256")
                .replace("(t%8)*512", "(t%16)*512")
                .replace("t<8 {io(t,R", "t<16 {io(t,R");
        }
        assert!(
            v.contains("verify_attention::<H")
                && v.contains("0xd6100000")
                && v.contains("0xd6900000")
        );
        // The next launch can consume native BFP4. Retire SrcA on
        // each tile's final vocabulary group, including the short banks.
        // Tree verification reads shared packed panels. Skip independent-stream prefetch.
        let a = v.find("if H==0 && groups==17 && t<2*b").unwrap();
        let b = v.find("// The norm buffers sit above").unwrap();
        v.replace_range(
            a..b,
            if fp32 {
                // The dedicated stripe readers cover the entire prefix.
                ""
            } else if rows >= 16 {
                r#"if H==0 && groups==17 {
                let pos=unsafe{(0x1c180 as *const u32).read_volatile()};
                if pos<=192 && t%4==0 && t/32 < pos.div_ceil(64) {
                    let l=(w-weights(0,0))/LAYER_BYTES;
                    stream_io(t, packed_bank(l,t/16%2,t/32),packed_kv(l,t/32),0xd4000,BLOCK,false);
                }
            }
            "#
            } else {
                r#"if H==0 && groups==17 && t<16 {
                let pos=unsafe{(0x1c180 as *const u32).read_volatile()};
                if pos<=24 {
                    let l=(w-weights(0,0))/LAYER_BYTES;
                    let (bank, addr)=att::address(l,0);
                    stream_io(t,bank,addr,0xd4000,pos*2048,false);
                }
            }
            "#
            },
        );
        let direct = v.find("mod direct_panel {").unwrap();
        let panel = v[direct..].replace("if HEAD {", "if HEAD || mode & 4096 != 0 {");
        v.truncate(direct);
        v = v.replace(
            "256 * (j >= 15) as u32,",
            "256 * (j >= 15) as u32 + 4096 * (j+15 >= (3157+7-t%8)/8) as u32,",
        );
        v.push_str(&panel);
        let tensor = ring.join("batch/hw_nvfp4.rs");
        let variant = if long || million {
            let private = verify.join("hw_nvfp4.rs");
            let mut hw = fs::read_to_string(&tensor).unwrap();
            if long {
                hw = long_matrix(hw, fine, polynomial, append);
            }
            if append && !long {
                let a=hw.find("if panels == 8 {\n                    drain();\n                    let mask=").unwrap();
                let b = a + hw[a..].find("} else if SHORT && panels == 4").unwrap();
                hw.replace_range(
                    a..b,
                    "if panels==8 && y==0x54000 { drain(); block_exp(16); ",
                );
            }
            if million {
                // Direct-panel QKV leaves TRISC1's fidelity counter advanced.
                // LoFi never reaches the HiFi final MVMUL (modifier 0),
                // so reset fidelity alone on entry to each attention stream.
                let setup = "                    0xb20b0000,";
                assert_eq!(hw.matches(setup).count(), 1);
                hw = hw.replace(setup, "                    0x37000008, 0xb20b0000,");
            }
            fs::write(&private, hw).unwrap();
            private
        } else if rows == 32 {
            v = tree32(v);
            let private = verify.join("hw_nvfp4.rs");
            // Each GateUp side has 32x64 FP32 values. Normalization
            // partitions the 104 strips into 40, 40 and 24. Reserve
            // three 2560-element slots in Dst for x, weight and residual.
            let hw = fs::read_to_string(&tensor)
                .unwrap()
                .replace(
                    "4096 } else { 1024 };",
                    "4096 } else if r==1 {2048} else {2560};",
                )
                .replace("0x7013e000 + 64 + a", "0x7013e000 + 160 + a")
                .replace("0x7023e000 + 128 + a", "0x7023e000 + 320 + a");
            fs::write(&private, hw).unwrap();
            private
        } else {
            tensor.clone()
        };
        // Only the tree variants need confidence. Preserve the independent
        // batch head and its timing return values.
        let inbox = if rows == 32 { "0x46000" } else { "0x80000" };
        let reduce = format!("reduce({inbox}, 120).1");
        assert!(v.contains(&reduce));
        let best = if rows == 32 { "0x44000" } else { "0x70000" };
        v = v.replace("let head_only = WIDTH == 3 || !LONG && !is_prefill && a >> 30 & 1 != 0;", "let head_only=false;")
                    .replace("a >> 27 & 1 != 0", "false")
                    .replace("if H == 0 {\n                return attention_time;", &format!("if H==4 {{return unsafe{{({best} as *const u32).read_volatile()}};}} if H == 0 {{ return attention_time;"))
                    .replace("b: u32, dump: bool) -> u32 {", "b: u32, dump: bool) -> (u32,u32) {")
                    .replace("ring_head::<H,WIDTH>(&mut team,b,logits)", "ring_head::<H,WIDTH>(&mut team,b,false)")
                    .replace("let mut top = (p.read_volatile(), p.add(1).read_volatile());",
                             "let mut top = (p.read_volatile(), p.add(1).read_volatile()); let mut second=p.add(2).read_volatile();")
                    .replace("top = top.max(batch_best(bits, g * 64 + i));", "let x=batch_best(bits,g*64+i); if x>top {second=top.0;top=x;} else {second=second.max(x.0);}")
                    .replace("p.add(1).write_volatile(top.1);","p.add(1).write_volatile(top.1);p.add(2).write_volatile(second);")
                    .replace(&reduce, &include_str!("../src/margin_reduce.rs.in").replace("INBOX",inbox))
                    .replace("attention_time=token;", "attention_time=token.0;total=token.1;");
        if million {
            // Width is fixed. Low twenty bits now carry position.
            // FP32 short KV aliases the million-token pool.
            v = v
                        .replace(
                            "const MILLION: bool = false;",
                            "const MILLION: bool = true;",
                        )
                        .replace("unpack_1m(a).0", "a & 0xfffff")
                        .replace("let short = pos <= 24 || unsafe { (0x1cc0c as *const u32).read_volatile() == 2 };", "let short = false;")
                        .replace("if pos<=24 {", "if false {");
        }
        if million && rows == 16 {
            v = v.replace("if pos<=192", "if false");
        }
        if append {
            // Sum the same 26 partials in channel order as single-token decode.
            // A worker owns two or four 256-channel strips. Their partials
            // all fit in its existing cache line.
            v = v.replace("ops::small_inverse(", "ops::inverse_rms(")
              .replace("data(sums + t * 64, 1)[0] = ops::sum_sq_slice(data(if post { y } else { r }, n));", r#"
                for part in 0..n/256 {
                    data(sums+t*64+part*4,1)[0]=ops::sum_sq_slice(data((if post {y} else {r})+part*1024,256));
                }
"#)
              .replace("sum = ops::add(sum, data(sums + j * 64, 1)[0]);", r#"
                    for part in 0..(chunk/4).min(26-j/b*(chunk/4)) {
                        sum=ops::add(sum,data(sums+j*64+part*4,1)[0]);
                    }
"#);
        }
        if long || append {
            v = long_engine(v);
        }
        if head {
            // The residual survives in L1. Only stream vocabulary panels.
            v = v
                .replace(
                    "for l in 0..52 {\n                for p in 0..4 {",
                    "for l in 0..0 {\n                for p in 0..4 {",
                )
                .replace("let head_only=false;", "let head_only=true;")
                .replace("let owners = if t < width {", "let owners = if false {")
                .replace(
                    "ring_head::<H,WIDTH>(&mut team,b,false)",
                    "ring_head::<H,WIDTH>(&mut team,b,a==2)",
                );
            let i=v.find("            if h == 0 {\n                if WIDTH == 2 {\n                    {io(t,0x1cc00").unwrap();
            let j = v[i..]
                .find("            let width = if is_prefill")
                .unwrap()
                + i;
            v.replace_range(i..j, "");
            assert!(v.contains("for l in 0..0"));
        }
        fs::write(verify.join("engine.rs"), v).unwrap();
        let extra = if long {
            extra
                .replace("inline_threshold = 40", "inline_threshold = 0")
                .replace("unroll_threshold = 12", "unroll_threshold = 0")
        } else {
            extra.to_owned()
        };
        let extra = if long && fine && !million {
            let path = verify.join("ondevice_ops.rs");
            let mut ops = read("ondevice_ops").replace(
                "gated(x, Some(gate), None, denom, false)",
                "verify_gate(x, gate, denom)",
            );
            ops.push_str(include_str!("../src/verify_gate.rs.in"));
            fs::write(&path, ops).unwrap();
            assert!(extra.contains("src/ondevice_ops.rs"));
            extra.replace("src/ondevice_ops.rs", path.to_str().unwrap())
        } else {
            extra
        };
        kernels.push_str(
            &extra
                .replace(tensor.to_str().unwrap(), variant.to_str().unwrap())
                .replace("pub mod eight_decode", &format!("pub mod {name}"))
                .replace(
                    batch.to_str().unwrap(),
                    verify.join("fpu_attn.rs").to_str().unwrap(),
                )
                .replace(
                    eight.join("engine.rs").to_str().unwrap(),
                    verify.join("engine.rs").to_str().unwrap(),
                ),
        );
    }
}
