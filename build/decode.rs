use super::{dflash, patch::*, verify, xray};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
// Specialize only the small resident images. In particular prefill_2d
// has no room for even one extra instruction.
pub(super) fn window_engine(mut s: String) -> String {
    let a = s.find("        let xbase = |i: u32|").unwrap();
    let b = s[a..].find("        // 512 tokens leave room").unwrap() + a;
    s.replace_range(a..b, include_str!("../src/window.rs.in"));
    // Keep the face stride consistent through staging, SFPU gate output
    // and both short and variable-height matrix unpackers.
    for (from, to) in [
        (
            "if WIDTH == 24 { b.max(16)",
            "if matches!(WIDTH, 2 | 24) || WIDTH==3 && b<=32 { b.max(16)",
        ),
        (
            "0xb0000 + t % 8 * 8192, 8192",
            "0xb0000 + t % 8 * pitch * 128, pitch * 128",
        ),
        (
            "true,\n                                6,",
            "true,\n                                6 | pitch << 8,",
        ),
        (
            "(if hi == 4 { 6 } else { 7 })",
            "(if hi == 4 { 6 } else { 7 }) | pitch << 8",
        ),
        ("6 | (if b <= 32", "6 | pitch << 8 | (if b <= 32"),
    ] {
        assert_eq!(s.matches(from).count(), 1, "{from}");
        s = s.replace(from, to);
    }
    s = s.replace(
        "if matches!(WIDTH, 2 | 3 | 24) { b } else { span }",
        "if WIDTH == 2 || WIDTH==3 && b<=32 { b.max(16) } else if matches!(WIDTH,3|24) { b } else { span }",
    );
    let scatter = s
        .find("            if H == 0 && t < b {\n                for i in 0..count")
        .unwrap();
    let end = scatter
        + s[scatter..]
            .find("        } else if H == 0 && t < owners")
            .unwrap();
    s.replace_range(scatter..end, include_str!("../src/stage_scatter.rs.in"));
    before(
        &mut s,
        "        if WIDTH >= 256\n            && (if WIDTH == 513",
        include_str!("../src/stage_compact.rs.in"),
    );
    // Route centered norm output directly to the 512-channel owners.
    // The caller synchronizes before stage_x. Post-norm still updates R.
    let old = "if h == 0 && t != owner && (!post || i == 207)";
    assert_eq!(s.matches(old).count(), 1);
    s = s.replace(
        old,
        "if WIDTH == 2 && !FUSED && h == 0 && !post {
        let mut strip = start;
        while strip < start + n / 64 {
            let end = (strip | 7).wrapping_add(1).min(start + n / 64);
            send(t, Y + strip * 256, strip / 8,
                0x30000 + owner * 2048 + strip % 8 * 256, (end - strip) * 256);
            strip = end;
        }
    } else if h == 0 && t != owner && (!post || i == 207)",
    );
    // Head accumulators and local candidate lists are below X. Keep
    // the first multicast live for all five vocabulary stripes.
    let old = "if H == 1 {\n                multicast(0)\n            }\n            team.sync();";
    assert_eq!(s.matches(old).count(), 1);
    s = s.replace(
        old,
        "if !(WIDTH == 3 && compact && w != weights(52, 0)) {
        if H == 1 { multicast(0) }
        team.sync();
    }",
    );
    // The paired projection already packs SFPU SwiGLU into the
    // next compact window. Parallel decode can consume it like tree verify.
    for (old, new) in [
        (
            "let tree_pair = WIDTH == 2 && RING_READ;",
            "let tree_pair = WIDTH == 2;",
        ),
        (
            "else if !(MATRIX && b >= 256) || p != 3 {",
            "else if !(WIDTH == 2 || MATRIX && b >= 256) || p != 3 {",
        ),
        (
            "batch_element::<H, WIDTH, SPECIAL>(&mut team, b, l * 4 + p, p == 2)",
            "if p != 2 || SPECIAL {batch_element::<H, WIDTH, SPECIAL>(&mut team, b, l * 4 + p, p == 2)}",
        ),
    ] {
        assert_eq!(s.matches(old).count(), 1, "{old}");
        s = s.replace(old, new);
    }
    let old = "if !big && i + 1 < k {\n                        multicast(i + 1)";
    assert_eq!(s.matches(old).count(), 1);
    s = s.replace(
        old,
        "if i % window_k == 0 && i + window_k < k { multicast(i + window_k)",
    );
    let old = "team.sync();\n                if big && i + 1 < k {";
    assert_eq!(s.matches(old).count(), 1);
    s = s.replace(
        old,
        "if (i+1)%window_k==0 || i+1==k {team.sync();} if big && i + 1 < k {",
    );
    let a = s
        .find("            for i in 0..k {\n                if H == 1 {")
        .unwrap();
    s.insert_str(a, &format!("{} {{", include_str!("../src/balanced.rs.in")));
    before(&mut s, "            if tree_pair && paired {", "}");
    s.push_str("\nmod direct_panel {\n");
    s.push_str(include_str!("../src/direct_panel.rs"));
    s.push_str(include_str!("../src/compact_pack.rs.in"));
    s.push_str("\n}\n");
    s
}
// Only install this specialization in parallel decode and FP32 small
// verification. Other images retain their original hart and NoC assignments.
fn ring_engine(mut s: String, trace: bool) -> String {
    let mut code = include_str!("../src/ring.rs.in").to_owned();
    if trace {
        code = code.replace("// RING_PHASE", "mark(0,l,3+p);");
        s = s
            .replace("H==0 && WIDTH==1", "H==0 && matches!(WIDTH,1|2)")
            .replace("WIDTH==1 && self.h==0", "matches!(WIDTH,1|2) && self.h==0");
    }
    if trace {
        code = code.replace("// RING_HEAD", "mark(0,52,10);");
        before(&mut s, "        let head_only = WIDTH == 3", "let b=16u32;");
        s = s
            .replace(
                "fn clock() -> u32 {\n        crate::tt_bare::rdcycle()",
                "fn clock() -> u32 { 0",
            )
            .replace("let ts=clock();", "let ts=crate::tt_bare::rdcycle();");
    }
    let start = s
        .find("            if WIDTH == 2 && H == 0 && t < b {")
        .unwrap();
    let end = start + s[start..].find("            if WIDTH == 3 {").unwrap();
    s.replace_range(
        start..end,
        r#"
            if WIDTH==2 {
                let start=clock();
                let token=ring_head::<H,WIDTH>(&mut team,b,logits);
                if H==4 {total=clock().wrapping_sub(start);}
                if H==0 && t>0 {attention_time=token;}
            }
"#,
    );
    before(&mut s, "    fn join() {", &code);
    before(
        &mut s,
        "        if WIDTH != 1 {\n            return core_run",
        r#"
        if WIDTH==2 && a!=0 {
            begin_ring::<H,true>(t,true);
            if H==0 {
                join();
                return counter(0x1b580).load();
            }
            return if H==1 {
                core_run::<0,WIDTH,MATRIX,LONG,SPECIAL,C>(t,a)
            } else {core_run::<H,WIDTH,MATRIX,LONG,SPECIAL,C>(t,a)};
        }
"#,
    );
    s = s
        .replace(
            "if b > 1 {\n                        team.sync();",
            "if b > 1 && p%2==0 {\n                        team.sync();",
        )
        .replace(
            "#[inline(always)]\nfn direct_cfg",
            "#[inline(never)]\nfn direct_cfg",
        )
        .replace("if WIDTH == 1 { 4 }", "if matches!(WIDTH,1|2) { 4 }")
        .replace("local_gate::<0>()", "local_gate::<2>()")
        .replace(
            "if WIDTH == 1 || matches!",
            "if matches!(WIDTH,1|2) || matches!",
        )
        .replace(
            "if WIDTH == 1 {\n                tt::transfers_on",
            "if matches!(WIDTH,1|2) {\n                tt::transfers_on",
        )
        .replace("if write { One } else { Zero }", "One")
        .replace("if down { 20 }", "if WIDTH==2 {13} else if down {20}")
        .replace(
            "(if down { 0xb8000 } else { 0xf0000 }) + i % (2 * window_k) * bytes",
            "0xd0000 + i % window_k * bytes",
        )
        .replace("0xf0000 + t * bytes", "0xd0000 + t * bytes")
        .replace("if H == 1 { multicast(0) }", "if H == 0 { multicast(0) }")
        .replace(
            "sem(0x1d080), sem(0x1d0c0), 4)",
            "sem(0x1b680), sem(0x1b6c0), 3)",
        )
        .replace("h == is_prefill as u32", "h == 0")
        .replace(
            "if is_prefill {\n                                total += dt",
            "if WIDTH!=2 && is_prefill {\n                                total += dt",
        )
        .replace(
            "if WIDTH == 1 {\n            if H == 0 {\n                counter",
            "if matches!(WIDTH,1|2) {\n            if H == 0 {\n                counter",
        );
    s
}
fn batch_math(ring: &std::path::Path, narrow: &std::path::Path, mut attention: String) {
    // Only batch decode has a common visibility interval for all 16
    // rows. QK stays in Dst. Encode [lo,hi) in the unused pack address.

    let a = attention
        .find("            // Two reads in flight plus")
        .unwrap();
    let b = a + attention[a..].find("        } else if H == 0 {").unwrap();
    attention.replace_range(
        a..b,
        r#"
            for i in 0..j.blocks {
                if j.leader == 0 {
                    let block = j.first / 64 + i;
                    batch_io(tile, packed_bank(j.layer, group, block),
                        stream_kv(j.bank, j.address, j.layer, block), slot(i), 17408, false);
                }
                io.wait();
                // Single-block attention reads the resident panel. The
                // coordinator can persist it while the TRISCs consume it.
                // The caller rendezvous fences both users before reuse.
                if j.leader == 1 {
                    let block = j.first / 64;
                    batch_io(tile, packed_bank(j.layer, group, block),
                        stream_kv(j.bank, j.address, j.layer, block), slot(i), 17408, true);
                }
            }
"#,
    );
    fs::create_dir_all(ring.join("batch")).unwrap();
    let a = attention.find("                let full = H == 4").unwrap();
    let b = a + attention[a..]
        .find("                super::hw_nvfp4::matrix_run")
        .unwrap();
    attention.replace_range(
        a..b,
        r#"
                let visible = bounds.visible(0, j.first+i*64);
                let mask = (visible.start*128+visible.end) as u32;
"#,
    );
    attention = attention.replace(
        "if full { SCORES } else { SCORES + 16 }",
        "SCORES + mask * 16",
    );
    let a = attention
        .find("                if H == 4 && full {")
        .unwrap();
    let b = a + attention[a..]
        .find("                if H == 4 && i > 0")
        .unwrap();
    attention.replace_range(a..b, "if H == 4 { block_state(16); }\n");
    let mut tensor = fs::read_to_string(narrow.join("hw_nvfp4.rs")).unwrap();
    before(
        &mut tensor,
        "    // Matrix order interleaves four 8x16 faces.",
        include_str!("../src/edge_mask.rs.in"),
    );
    let a = tensor
        .find("if (!SHORT || y == 0x54000) && panels == 8 {")
        .unwrap();
    let b = a + tensor[a..].find("} else if SHORT && panels == 4").unwrap();
    tensor.replace_range(
        a..b,
        r#"if panels == 8 {
                    drain();
                    let mask=(y-0x54000)/16;
                    if mask!=64 { mask_decode(mask,(-1e30f32).to_bits()); }
                    block_exp(16);
                    if mask!=64 { mask_decode(mask,0); }
                "#,
    );
    before(
        &mut tensor,
        "    // Matrix order interleaves four 8x16 faces.",
        include_str!("../src/gate_sfpu.rs.in"),
    );
    tensor = tensor.replace(
        "pack_p, run, run_at, silu,",
        "pack_p, run, run_at, sigmoid, silu,",
    );
    let start = tensor
        .find("    pub fn load_pair(g: u32, up: u32) {")
        .unwrap();
    let end = start + tensor[start..].find("    pub fn silu(").unwrap();
    tensor.replace_range(
        start..end,
        concat!(
            include_str!("../src/batch_load.rs.in"),
            "#[inline(never)]\n"
        ),
    );
    tensor = tensor.replace(
        "pack_p, run, run_at, sigmoid,",
        "pack_p, run, run_at, load_inputs, normalize, sigmoid,",
    );
    // Only 16 x 64 results are live in a parallel GateUp product.
    let a = tensor.find("pub fn silu_rows(").unwrap();
    let b = a + tensor[a..].find("fn record_exp(").unwrap();
    let gate = tensor[a..b].replace(
        "for a in (0..256).step_by(2)",
        "for a in (0..rows.max(8)*4).step_by(2)",
    );
    tensor.replace_range(a..b, &gate);
    fs::write(ring.join("batch/hw_nvfp4.rs"), tensor).unwrap();
    attention=attention.replace("if TREE && i >= local_blocks {\n                tree_window", "if BATCH && j.leader==1 {0xd4000} else if TREE && i >= local_blocks {\n                tree_window");
    let a = attention
        .find("                for (r, row) in region::<f32>(Q + group")
        .unwrap();
    let b = a + attention[a..]
        .find("                region::<Row>(STATE, 16)")
        .unwrap();
    attention.replace_range(
        a..b,
        r#"
                // Pack only the active 16 rows, keeping the 64-row face stride.
                for r in 0..16 {
                    for f in 0..8 {
                        crate::tt_bare::trisc2::rvv::pack_bf16_rne(
                            region(Q+group*8192+r*512+f*64,16),
                            region(LEFT+f*2048+r*32,16));
                    }
                }
"#,
    );
    attention = attention.replace("region::<f32>(OUT, 2048).fill(0.);", "");
    let a = attention
        .find("                for half in 0..if BATCH { core::hint::black_box(2)")
        .unwrap();
    let b = a + attention[a..].find("\n            }").unwrap();
    attention.replace_range(
        a..b,
        r#"
                for half in 0..2 {
                    for r in 0..16 {
                        crate::user::ondevice_ops::rvv::untilize_4x16_f32(
                            RESULT+half*8192+r/8*2048+r%8*64,OUT+r*512+half*256);
                    }
                }"#,
    );
    fs::write(ring.join("batch/fpu_attn.rs"), attention).unwrap();
}

// Specialize the two ring consumers together. The 32-node verifier
// keeps the smaller ring and the three-window Down fallback.
fn stream_engine(mut src: String, verify: bool) -> String {
    after(
        &mut src,
        "fn transfer(t: u32, a: u32, p: u32, d: u32, n: u32, write: bool, noc: tt::Noc) {",
        include_str!("../src/request.rs.in"),
    );
    let a = src.find("    pub fn send(t: u32, a: u32,").unwrap();
    let b = a + src[a..].find("\n    }").unwrap() + 6;
    src.replace_range(a..b, include_str!("../src/batch_send.rs.in"));
    if verify {
        // N=32 still needs three windows. For N<=16, place
        // the fused gate product in the same layout as batch.
        src=src.replace("if WIDTH==2 {13} else if down {20}", "if down {39} else if WIDTH==2 {13}")
                        .replace("0xd0000 + i % window_k * bytes","(if down {0x88000} else {0xd0000}) + i % window_k * bytes")
                        .replace("if !compact || k > 13", "if !compact || k > 13 && !down")
                        .replace("pair * 13 + t / 8, 0xb0000 + t % 8 * pitch * 128","if pitch==16 {0} else {pair*13+t/8}, if pitch==16 {0x88000 + ((pair * 13 + t / 8)*8 + t % 8)*2048} else {0xb0000 + t%8*pitch*128}")
                        .replace("let batch = super::direct_panel::BATCH_STREAM;", "let batch = down;");
    }
    if !verify {
        src = src.replace(
            "pub const BATCH_STREAM: bool = false;",
            "pub const BATCH_STREAM: bool = true;",
        );

        // Matrix output uses groups of eight. Packed inputs use the live
        // row count, including the four-row specialization below.
        src = src
            .replace(
                "let length = pitch * 256;",
                "let length = if b<=8 {2048} else {4096};",
            )
            .replace(
                "silu_rows(0x30000, s[5], s[6], b.max(16))",
                "silu_rows(0x30000, s[5], s[6], if b<=8 {8}else{16})",
            );
        // Route each gate strip directly to its two-row Down band.
        src = src
            .replace(
                "if WIDTH==2 {13} else if down {20}",
                "if WIDTH==2 {k} else if down {20}",
            )
            .replace(
                "0xd0000 + i % window_k * bytes",
                "0x88000 + i * bytes",
            )
            .replace("if !compact || k > 13", "if !compact")
            .replace(
                "pair * 13 + t / 8, 0xb0000 + t % 8 * pitch * 128",
                "(pair*13+t/8)/8*24+23, 0x88000 + (((pair * 13 + t / 8)%8)*8 + t % 8) * pitch * 128",
            )
            .replace(
                "if b > 1 && p%2==0 {\n                        team.sync();\n                    }",
                "",
            )
            .replace(
                "if is_prefill || (p == 3 && (trace || tap || l + 1 == layers)) {",
                "if p==3 && l+1==layers {",
            );
        // Fuse the root's data broadcast and barrier release.
        let a = src.find("fn publish(&mut self").unwrap();
        let a = a + src[a..].find("q.notify(One, Peer::new(t / 12").unwrap();
        let b = a + src[a..].find("                    })").unwrap();
        src.replace_range(a..b, include_str!("../src/grid_publish.rs.in"));
        let a = src.find("fn stage_x<").unwrap();
        let b = a + src[a..].find("fn prefill<").unwrap();
        let end = src[..b].rfind("        team.sync();").unwrap();
        src.replace_range(end..end + "        team.sync();".len(), "");
        src=src.replace("if H == 0 { multicast(0) }\n        team.sync();","team.publish(xbase(0),k*bytes);")
                        .replace("if H == 0 && t == 0 {\n        broadcast(0xd0000, 13 * 16384);\n    }\n    team.sync();","team.publish(0xd0000,13*16384);")

                        .replace("                team.sync();\n                continue;\n            }\n            if paired {","                continue;\n            }\n            if paired {");
        src = src.replace(
            "hw_nvfp4::load_pair(g, g + 16384);",
            "hw_nvfp4::load_inputs(g,g+16384,1);",
        );
        src = src
            .replace("tile_x(0xb0000+c*32", "tile_x(0xbc000+c*32")
            .replace("send(t, 0xb0000, 0, 0xd0000", "send(t, 0xbc000, 0, 0xd0000")
            .replace("0xd0000 + t * bytes", "0x88000 + t * bytes")
            .replace(
                "team.publish(0xd0000,13*16384)",
                "team.publish(0x88000,13*16384)",
            )
            .replace(
                "                0xd0000,\n                y,",
                "                0x88000,\n                y,",
            );
        // Batch products use only HiFi2 or HiFi3. Avoid the
        // opaque phase loop and a call per 64-row transfer.
        src = src.replace(
            "#[inline(never)]\nfn moves()",
            "#[inline(always)]\nfn moves()",
        );
        let a = src
            .find("for _ in 1..core::hint::black_box(phases) {")
            .unwrap();
        let b = a + src[a..].find("\n                            }").unwrap();
        let step = &src[a..b];
        let body = step.split_once('{').unwrap().1;
        let fixed = format!("if phases==3 {{{body} }} {body};");
        src.replace_range(a..b + "\n                            }".len(), &fixed);
        src=src.replace("let mut p=first;",r#"
                        // The QKV TRISCs can start immediately. NCRISC has the first
                        // panel group to fetch the current KV block into private L1.
                        if H==0 && groups==17 && t<2*b {
                            let pos=unsafe{(0x1c180 as *const u32).read_volatile()};
                            let l=(w-weights(0,0))/LAYER_BYTES;
                            if pos%64!=0 || (l%4!=3 && pos>=2048) {
                                stream_io(t,packed_bank(l,t/b,pos/64),stream_kv(b,t%b,l,pos/64),0xd4000,BLOCK,false);
                            }
                        }
                        // The norm buffers sit above both partial inboxes.
                        if H==0 && groups==13 {
                            let post=(w-weights(0,0))/LAYER_BYTES*4 + if down {3} else {1};
                            let chunk=batch_chunk(b);
                            let strip=t/b*chunk;
                            let n=chunk.min(104u32.saturating_sub(strip))*256;
                            if n!=0 {
                                for j in 0..2 {
                                    if post+j<208 {
                                        io(t,W+j*4096,META+0x10000+(post+j)*HIDDEN+strip*256,n,false);
                                    }
                                }
                            }
                        }
                        let mut p=first;"#)
                        .replace("io(t, W, META + 0x10000 + i * HIDDEN + off, n * 4, false);", "if i==0 {io(t,W+4096,META+0x10000+off,n*4,false);}");
        // The layer descriptors are contiguous on each bank.
        // BRISC owns both synthetic pages, including startup.
        let a=src.find("                    } else if is_prefill {\n                        for base in [0x10000, 0x15000]").unwrap();
        let b = a + src[a..]
            .find("\n                    }\n                }")
            .unwrap();
        src.replace_range(
            a..b,
            "                    } else if is_prefill {(0x1c180 as *mut u32).write_volatile(pos);io(t,0x1e000,META+512,52*64,false);",
        );
        src=src.replace("access::<WIDTH>(t, S, META + 512 + l * 64, 64, false);","unsafe {core::ptr::copy_nonoverlapping((0x1e000+l*64) as *const u32,S as *mut u32,16);}");
        src = src.replace(
            "independent::<H, WIDTH>(&mut team, b, l, pos)",
            "independent::<H, WIDTH>(&mut team, b, l, pos, a & (1<<29) != 0)",
        );
        // GateUp sends have completed before the following Down
        // publish. The other projections scatter to peer tiles.
        src=src.replace("                    team.sync();\n                    if h == 0 {\n                        total += clock().wrapping_sub(start);","                    if p!=2 {team.sync();}\n                    if h == 0 {\n                        total += clock().wrapping_sub(start);")
                        .replace("if p==3 && l+1==layers {\n                        team.sync()\n                    } else {\n                        local_gate::<WIDTH>().wait();\n                    }","if p==3 && l+1==layers {team.sync();}")
                        .replace("                local_gate::<WIDTH>().wait();\n                for p in 0..4 {","                for p in 0..4 {");
        // Matrix rows are independent. Only the first b rows are
        // consumed, so unused staging rows need no clearing. The preceding
        // mesh sync already fences the live rows (including attention).
        let pad = src.find("// Pad only the unused token rows").unwrap();
        let pack = pad + src[pad..].find("for c in (0..span).step_by(16)").unwrap();
        src.replace_range(pad..pack, "// Begin compact batch packing.\n");
        // NCRISC sends the previous gate product while TRISC0 loads the
        // next pair. The post-load rendezvous protects the pack buffer.
        // Down's publish already fences the final send.
        let send = src.find("send(t, 0x30000, (pair*13+t/8)").unwrap();
        let done = send + src[send..].find("rendezvous();").unwrap();
        src.replace_range(done..done + "rendezvous();".len(), "");
        // At most eight rows need only the first half of Dst. The replay
        // length and SrcB face stride are specialized together below.
        src = src
            .replace(
                "load_pair(staging(c), staging(c+8))",
                "load_pair(staging(c), if b<=8 {0}else{staging(c+8)})",
            )
            .replace(
                "tile_x(0xbc000+c*32, span)",
                "tile_x(0xbc000+c*32, span, b)",
            )
            .replace(
                "tile_x(0xb0000, if WIDE { 64 } else { 16 })",
                "tile_x(0xb0000, if WIDE { 64 } else { 16 },16)",
            )
            .replace(
                "pub fn tile_x(dst: u32, pitch: u32)",
                "pub fn tile_x(dst: u32, pitch: u32,b:u32)",
            )
            .replace(
                "for i in 1..64 {\n        op(0xb2010000 + i*8);",
                "for i in 1..if b<=8 {32}else{64} {\n        op(0xb2010000 + i*8);",
            );
        // QKV scales are applied on each head owner.
        src = src.replace(
            "} else if !(MATRIX && b >= 256) || p != 2 {",
            "} else if WIDTH!=2 {",
        );
        let na = src.find("fn batch_element<").unwrap();
        let nb = na + src[na..].find("fn parallel_norm").unwrap();
        let mut norm=src[na..nb].replace("if h == 0 && t != 0 {", "if h==2 {hw_nvfp4::load_inputs(if post {y} else {r},if post {W} else {W+4096},r);} if h == 0 && t != 0 {");
        let a=norm.find("                if post {\n                    ops::apply_post_norm_residual_slice").unwrap();
        let b = a + norm[a..]
            .find("            }\n            rendezvous();")
            .unwrap();
        norm.replace_range(
            a..b,
            "hw_nvfp4::normalize(if post {r} else {y},n,inv,post);\n",
        );
        src.replace_range(na..nb, &norm);
        let a = src.find("    pub(crate) fn independent<").unwrap();
        let b = a + src[a..].find("\n    }").unwrap() + 6;
        src.replace_range(a..b, include_str!("../src/batch_attention.rs.in"));
        src = src
            .replace("!(WIDTH == 2 && count == 13)", "WIDTH != 2")
            .replace(
                "if WIDTH == 24 { 0x50000 } else { 0x30000 }",
                "if count==8 {0x58000} else {0x30000}",
            )
            .replace(
                "team.sync();\n        let span = if WIDTH == 2",
                "if count!=8 && t<count && H==2 {let ready=counter(0x1b880);ready.wait(if b<=4 {2*b}else{b});ready.swap(0);}\n        let span = if WIDTH == 2",
            );
    }

    if !verify {
        src = src
            .replace(
                "send(t, 0xbc000, 0, 0x88000",
                "send(t, 0xbc000, 119, 0x88000",
            )
            .replace(
                "h == 0 && t != 0 {\n                send(t, sums + t * 64, 0,",
                "h == 0 && t != 119 {\n                send(t, sums + t * 64, 119,",
            );
        let a = src.find("let mut p=first;").unwrap();
        let b = a + src[a..]
            .find("                    }\n                    team.sync();")
            .unwrap();
        src.replace_range(
            a..b + "                    }\n                    team.sync();".len(),
            "grid_project::<H>(t,count,k,length,pitch);\n                    }",
        );
        before(
            &mut src,
            "    // K panel i owns",
            include_str!("../src/grid.rs.in"),
        );
    }
    if !verify {
        // A norm sender owns four strips at B=4, so each 8-strip slice
        // expects two arrivals per stream. The final head sends a whole
        // slice per stream and contributes both credits in that case.
        // Attention already synchronizes before its eight slices are packed.
        // The gate path is fused in prefill, so omit the scalar fallback.
        src = src.replace("strip) * 256);\n            strip = end;", "strip) * 256); arrive(t,strip/8,0x1b880);\n            strip = end;")
            .replace("i, 0x30000 + t * 2048, 2048);", "i, 0x30000 + t * 2048, 2048); arrive(t,i,0x1b880); if b<=4 { arrive(t,i,0x1b880); }")
            .replace("l * 4 + p, p == 2)}", "l * 4 + p, false)}")
            .replace("if gate {\n            if n != 0", "if false {\n            if n != 0")
            .replace("let workers = tt::Barrier::new(counter(0x1b680), counter(0x1b6c0), 3).unwrap();", "let workers = panel_workers();")
            .replace("b.max(16)", "(if b<=8 {8u32}else{16u32})")
            .replace("ops::norm(y, data(W, 6656), kind);", "let inv=ops::small_inverse(ops::sum_sq_slice(y),6656,kind); ops::apply_norm_slice(y,data(W,6656),inv,kind);")
            .replace("ops::norm(data(addr, 128), &[], Norm::Scaleless);", "small_norm(addr,128);")
            .replace("op(0x04000203);\n            for r in 0..16", "op(0x04000003 + pitch*32);\n            for r in 0..16")
            .replace("op(0x04000200);\n        }\n    }\n    drain();\n    cfg(13,16384)", "op(0x04000000 + pitch*32);\n        }\n    }\n    drain();\n    cfg(13,16384)")
            .replace("k == 39 && pitch == 16", "k == 39")
            .replace("team.publish(0x88000,13*16384)", "team.publish(0x88000,13*if b<=8 {8192}else{16384})")
            .replace("                y,\n                16,\n                13,", "                y,\n                if b<=8 {8}else{16},\n                13,")
            .replace("for r in 0..16 {\n                op(0x50840000", "for r in 0..pitch {\n                op(0x50840000")
            .replace("u32::from(r == 15)", "u32::from(r+1 == pitch)");
    }
    src
}

// Specialize a private B8 copy only. The verifier still derives its
// engine from the unchanged eight-row source.
fn batch_moments(mut src: String) -> String {
    let start = src
        .find("    #[inline(never)]\n    pub(crate) fn batch_element<")
        .unwrap();
    let end = start + src[start..].find("fn parallel_norm").unwrap();
    let mut body = src[start..end].to_owned();
    let a = body.find("                let mut sum = 0.;").unwrap();
    let b = body.find("hw_nvfp4::normalize(").unwrap();
    body.replace_range(
        a..b,
        "let inv = factors(sums + owner*64, b*64, workers/b, i, sums+7936);\n",
    );
    for (old, new) in [
        (
            "data(sums + t * 64, 1)[0] = ops::sum_sq_slice(data(if post { y } else { r }, n));",
            "if post { moments(r,y,n,sums+t*64) } else if i==0 { data(sums+t*64,1)[0]=ops::sum_sq_slice(data(r,n)) }",
        ),
        (
            "if h == 0 && t != 119 {",
            "if (post || i==0) && h == 0 && t != 119 {",
        ),
        (
            "team.publish(sums, workers * 64);",
            "if post || i==0 { team.publish(sums,workers*64); } else if n!=0 { rendezvous(); }",
        ),
    ] {
        assert_eq!(body.matches(old).count(), 1);
        body = body.replace(old, new);
    }
    src.replace_range(start..end, &body);
    src.insert_str(start, include_str!("../src/batch_moments.rs.in"));
    src
}

pub(super) fn window(out: &Path, kernels: &mut String) -> (String, String) {
    println!("cargo:rerun-if-changed=src/compact_pack.rs.in");
    println!("cargo:rerun-if-changed=src/stage_compact.rs.in");
    println!("cargo:rerun-if-changed=src/stage_scatter.rs.in");
    println!("cargo:rerun-if-changed=src/window.rs.in");
    println!("cargo:rerun-if-changed=src/balanced.rs.in");
    println!("cargo:rerun-if-changed=src/grid.rs.in");
    println!("cargo:rerun-if-changed=src/grid_publish.rs.in");
    println!("cargo:rerun-if-changed=src/direct_panel.rs");
    let narrow = out.join("window");
    fs::create_dir_all(&narrow).unwrap();
    let hw = read("hw_nvfp4")
        .replace(
            "if SHORT && fmt > 255",
            "if (SHORT || TRIM) && fmt & 0xff00 != 0",
        )
        .replace(
            "panels << 16 | (fmt >> 8)",
            "panels << 16 | (fmt >> 8 & 255)",
        )
        // Only SwiGLU feeds the compact X unpacker. Attention P is
        // consumed by PV with a fixed 64-row pitch, even for 16 queries.
        .replace(
            "fn pack_faces(dst: u32, rows: u32)",
            "fn pack_faces(dst: u32, rows: u32, pitch: u32)",
        )
        .replace("(dst + face * 2048)", "(dst + face * pitch * 32)")
        .replace("pack_faces(0x3d000, rows)", "pack_faces(0x3d000, rows, 64)")
        .replace("pack_faces(dst, rows)", "pack_faces(dst, rows, rows)")
        .replace("if matches!(WIDTH, 2 | 3 | 256) {", "if WIDTH == 256 {")
        .replace(
            "} else if FAST {",
            "} else if FAST || matches!(WIDTH, 2 | 3) {",
        );
    // A shared face pitch silently breaks the first full attention block.
    assert_eq!(hw.matches("pack_faces(0x3d000, rows, 64)").count(), 1);
    assert_eq!(hw.matches("pack_faces(dst, rows, rows)").count(), 1);
    assert_eq!(hw.matches("dst + face * pitch * 32").count(), 1);
    fs::write(narrow.join("hw_nvfp4.rs"), &hw).unwrap();
    let engine = window_engine(read("engine"));
    fs::write(narrow.join("engine.rs"), &engine).unwrap();
    let small = read("window_kernels");
    // The existing standard parallel images decode the width as 8 or
    // 16. Isolate the four-stream specialization so the 8/16 images and
    // the variable-width verifier head retain their measured binaries.
    let four = narrow.join("four");
    fs::create_dir_all(&four).unwrap();
    let width = "} else if a & (16 << 18) != 0 {";
    assert_eq!(engine.matches(width).count(), 1);
    fs::write(
        four.join("engine.rs"),
        engine.replace(
            width,
            "} else if a & (4 << 18) != 0 { 4 } else if a & (16 << 18) != 0 {",
        ),
    )
    .unwrap();
    let end = small.rfind("pub mod verify_small {").unwrap();
    let end = small[..end].rfind("#[tt_bare::tile(").unwrap();
    *kernels += &small[..end]
        .replace("pub mod parallel_", "pub mod four_")
        .replace("src/engine.rs", four.join("engine.rs").to_str().unwrap())
        .replace(
            "src/hw_nvfp4.rs",
            narrow.join("hw_nvfp4.rs").to_str().unwrap(),
        );

    dflash::resident(&narrow, kernels, &engine, &small);
    (hw, small)
}

pub(super) fn parallel(out: &Path, kernels: &mut String) {
    let narrow = out.join("window");
    let four = narrow.join("four");
    for name in [
        "ring",
        "request",
        "edge_mask",
        "gate_sfpu",
        "batch_attention",
        "batch_send",
        "batch_load",
    ] {
        println!("cargo:rerun-if-changed=src/{name}.rs.in");
    }
    let ring = out.join("ring");
    fs::create_dir_all(&ring).unwrap();
    fs::write(ring.join("fpu_attn.rs"), read("fpu_attn")).unwrap();
    batch_math(&ring, &narrow, read("fpu_attn"));
    for name in [
        "parallel_decode",
        "four_decode",
        "verify_small",
        "parallel_decode_trace",
        "verify_small_trace",
    ] {
        let trace = name.ends_with("_trace");
        let dir = ring.join(name);
        fs::create_dir_all(&dir).unwrap();
        let end = kernels.find(&format!("pub mod {name} {{")).unwrap();
        let start = kernels[..end].rfind("#[tt_bare::tile(").unwrap();
        let mut attrs = kernels[start..end]
            .replace(
                "src/fpu_attn.rs",
                ring.join(if name.starts_with("verify") {
                    "fpu_attn.rs"
                } else {
                    "batch/fpu_attn.rs"
                })
                .to_str()
                .unwrap(),
            )
            .replace("opt = \"3\"", "opt = \"z\"");
        if trace {
            attrs = attrs
                .replace(
                    "opt=\"z\"",
                    "opt=\"z\",inline_threshold=40,unroll_threshold=0",
                )
                .replace(
                    out.join("measured/hw_nvfp4.rs").to_str().unwrap(),
                    narrow.join("hw_nvfp4.rs").to_str().unwrap(),
                );
            let original = out.join("perfetto.rs");
            let mut device = fs::read_to_string(&original)
                .unwrap()
                .replace("rendezvous", "finish_ring")
                .replace(
                    "Team::<0> { t, h, epoch: 0 }.sync();",
                    "if h!=0 {Team::<2> {t,h:if h==1 {0}else{h},epoch:0}.sync();} finish_ring();",
                )
                .replace("if h == 0 {", "if h == 1 {");
            let a = device.find("            // Sample the first").unwrap();
            let b = device.find("            let total = &mut").unwrap();
            device.replace_range(a..b, "");
            fs::write(dir.join("perfetto.rs"), device).unwrap();
            attrs = attrs.replace(
                original.to_str().unwrap(),
                dir.join("perfetto.rs").to_str().unwrap(),
            );
        }
        if !name.starts_with("verify") {
            attrs = attrs.replace(
                narrow.join("hw_nvfp4.rs").to_str().unwrap(),
                ring.join("batch/hw_nvfp4.rs").to_str().unwrap(),
            );
        }
        let base = if trace {
            out.join("measured")
        } else if name == "four_decode" {
            four.clone()
        } else {
            narrow.clone()
        };
        let old = base.join("engine.rs");
        let engine = ring_engine(fs::read_to_string(&old).unwrap(), trace);
        fs::write(dir.join("engine.rs"), {
            let mut src = stream_engine(engine, name.starts_with("verify"));
            if name == "four_decode" {
                // Host dispatches this image only for four streams.
                before(
                    &mut src,
                    "        let head_only = WIDTH == 3",
                    "let b=4u32;",
                );
                src = src
                    .replace("(if b<=8 {8u32}else{16u32})", "4u32")
                    .replace("13*if b<=8 {8192}else{16384}", "13*4096")
                    .replace(
                        "if b<=8 {8}else{16},\n                13,",
                        "4,\n                13,",
                    )
                    .replace(
                        "silu_rows(0x30000, s[5], s[6], if b<=8 {8}else{16})",
                        "silu_rows(0x30000, s[5], s[6], 4)",
                    );
            }
            if trace && !name.starts_with("verify") {
                src = src.replace(
                    "#[inline(always)]\nfn moves()",
                    "#[inline(never)]\nfn moves()",
                );
            }
            if matches!(name, "parallel_decode" | "four_decode")
                && env::var_os("MUSE_XRAY").is_some()
            {
                xray::math(&ring, &dir, &mut attrs);
                src = xray::instrument(src);
            }
            src
        })
        .unwrap();
        attrs = attrs.replace(
            old.to_str().unwrap(),
            dir.join("engine.rs").to_str().unwrap(),
        );
        if name.starts_with("verify") {
            let old = if trace {
                out.join("verify_tree.rs")
            } else {
                PathBuf::from("src/verify_tree.rs")
            };
            fs::write(
                dir.join("verify_tree.rs"),
                verify::ring_verify(fs::read_to_string(&old).unwrap(), trace),
            )
            .unwrap();
            attrs = attrs.replace(
                old.to_str().unwrap(),
                dir.join("verify_tree.rs").to_str().unwrap(),
            );
        }
        kernels.replace_range(start..end, &attrs);
        if matches!(name, "parallel_decode" | "parallel_decode_trace") {
            let mut script = fs::read_to_string(dir.join("engine.rs")).unwrap();
            let eight = dir.join("eight");
            fs::create_dir_all(&eight).unwrap();
            if trace {
                script = script.replace("let b=16u32;", "let b=8u32;");
            } else {
                before(
                    &mut script,
                    "        let head_only = WIDTH == 3",
                    "let b=8u32;",
                );
            }
            let a = script.find("                    if pitch == 32 {").unwrap();
            let b = a + script[a..]
                .find("\n                }\n                op(0xa2ff8010);")
                .unwrap();
            script.replace_range(a..b, include_str!("../src/eight_matrix.rs.in"));
            script = script.replace("pack_rows::<16, 0>()", "pack_rows::<8, 0>()");
            fs::write(eight.join("engine.rs"), script).unwrap();
            let end = start + kernels[start..].find("\n}").unwrap() + 2;
            let extra = kernels[start..end]
                .replace("pub mod parallel_decode", "pub mod eight_decode")
                .replace(
                    dir.join("engine.rs").to_str().unwrap(),
                    eight.join("engine.rs").to_str().unwrap(),
                );
            if !trace && env::var("MUSE_BUILD_B8_MOMENTS").as_deref() == Ok("1") {
                let private = eight.join("moments");
                fs::create_dir_all(&private).unwrap();
                let original = eight.join("engine.rs");
                let engine = private.join("engine.rs");
                fs::write(
                    &engine,
                    batch_moments(fs::read_to_string(&original).unwrap()),
                )
                .unwrap();
                kernels.push_str(
                    &extra
                        .replace(original.to_str().unwrap(), engine.to_str().unwrap())
                        .replace("unroll_threshold = 12", "unroll_threshold = 0"),
                );
            } else {
                kernels.push_str(&extra);
            }

            verify::assemble(&ring, &dir, &eight, trace, &extra, kernels);
        }
    }
}
