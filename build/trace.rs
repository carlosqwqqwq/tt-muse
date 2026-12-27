use super::decode::window_engine;
use super::{dflash::draft_ring, patch::*};
use std::{fs, path::Path};

pub(super) fn assemble(out: &Path, kernels: &mut String, hw: String, window_kernels: &str) {
    for name in ["engine", "verify_tree", "dflash_resident"] {
        let mut s = read(name);
        assert_eq!(
            s.matches("epoch: 0").count(),
            if name == "dflash_resident" { 2 } else { 1 }
        );
        s = s.replace("epoch: 0", "epoch: 1");
        match name {
            "engine" => {
                after(
                    &mut s,
                    "loaded.swap(first + 1);\n                        }\n                    }",
                    "mark(0,stage/4,if head {10}else{3+p});",
                );
                after(
                    &mut s,
                    "let mut team = Team::<WIDTH> { t, h, epoch: 1 };",
                    "let ph=if H==0 && WIDTH==1 {1}else{H};",
                );
                after(
                    &mut s,
                    "for l in layer.saturating_sub(1)..layers {",
                    "if l==0 {mark(ph,l,0);}",
                );
                after(
                    &mut s,
                    "if b > 1 {\n                        team.sync();\n                    }",
                    "if WIDTH!=512 && p%2==0 {mark(ph,l,1);}",
                );
                after(
                    &mut s,
                    "stage_x::<H, MATRIX, WIDTH>(&mut team, b, k / 512)\n                    }",
                    "if WIDTH!=512 || SPECIAL {mark(ph,l,2);}",
                );
                after(
                    &mut s,
                    "direct::<H>(t, arg, &mut serial)",
                    ";mark(ph,l,3+p);",
                );
                after(
                    &mut s,
                    "start += mc\n                        }\n                    }",
                    "if WIDTH!=1 {mark(ph,l,3+p);}",
                );
                // Sample the first QKV panel in layers 0..4. Leave headroom
                // above the 989 ordinary phase records per physical hart.
                after(
                    &mut s,
                    "let index = i * ((groups + 14 - t / 8) / 15) + j / 15;",
                    "let sample=WIDTH==2 && index==0 && w<weights(4,0) && (w-weights(0,0))%LAYER_BYTES==0; let layer=(w-weights(0,0))/LAYER_BYTES; if sample {mark(H,layer,3);}",
                );
                after(
                    &mut s,
                    "loc(base + 2048, 18432),\n                                            )\n                                            .ok()\n                                            .unwrap();\n                                        q.wait(e).ok().unwrap();",
                    "if sample {mark(H,layer,21);}",
                );
                before(
                    &mut s,
                    "if matches!(WIDTH, 2 | 3) && (!RING_READ",
                    "if sample {mark(H,layer,22);}",
                );
                after(
                    &mut s,
                    "                                slices,\n                                true,\n                                bfp,\n                            );\n                        }",
                    "if sample {mark(H,layer,23);}",
                );
                after(
                    &mut s,
                    "if WIDTH!=1 {mark(ph,l,3+p);}\n                    team.sync();",
                    "mark(ph,l,12);",
                );
                before(
                    &mut s,
                    "if p == 0 {\n                        if h == 2 {",
                    "mark(ph,l,if p==2 {8}else{9});",
                );
                before(
                    &mut s,
                    "if h == is_prefill as u32 {\n                            let",
                    "mark(ph,l,7);",
                );
                after(
                    &mut s,
                    "if trace || tap {\n                    team.sync();\n                }",
                    "if tap {mark(ph,l,11);}",
                );
                after(&mut s, "if !is_prefill && logits {", "mark(ph,52,0);");
                after(
                    &mut s,
                    "if h == 4 {\n                    total += clock().wrapping_sub(start);\n                }\n            }\n        }\n        team.sync();",
                    "if WIDTH==1 && logits {mark(ph,52,10);}",
                );
                s.push_str("\nuse super::perfetto::device::mark;\n");
            }
            "verify_tree" => {
                after(
                    &mut s,
                    "team.sync();\n    for l in 0..52 {",
                    "if l==0 {mark(H,l,0);}",
                );
                after(
                    &mut s,
                    "norm::<H, 0>(t, l * 4 + p, Norm::Centered, Y, R);\n            }\n            team.sync();",
                    "if p%2==0 {mark(H,l,1);}",
                );
                after(
                    &mut s,
                    "stage_x::<H, true, WIDTH>(&mut team, n, k / 512);\n            }",
                    "mark(H,l,2);",
                );
                after(
                    &mut s,
                    "WIDTH == 2 || a >> 29 & 1 != 0,\n            );",
                    "mark(H,l,3+p);",
                );
                before(&mut s, "if WIDTH == 2 && p != 0 {", "mark(H,l,12);");
                before(
                    &mut s,
                    "if p == 0 {\n                if FORMAT",
                    "mark(H,l,if p==2 {8}else{9});",
                );
                after(
                    &mut s,
                    "packed::<H, WIDTH, super::kv_bfp4::Million>(&mut team, pos, n, l);\n                }",
                    "mark(H,l,7);",
                );
                after(
                    &mut s,
                    "TREE_TAPS + (l / 12 * 64 + t) * HIDDEN, HIDDEN, true);\n        }",
                    "if matches!(l,1|13|25|37|49){mark(H,l,11);}",
                );
                s.push_str("\nuse super::perfetto::device::mark;\n");
            }
            _ => {
                s = s
                    .replace(
                        "pub fn run<const H: u32>",
                        "pub fn run<const H: u32, const NATIVE: bool>",
                    )
                    .replace(
                        "let native = a >> 28 & 3;",
                        "let native = if NATIVE {2 | (a>>28 & 1)} else {0};",
                    );
                s = s
                    .replace(
                        "fn proj<const H: u32>",
                        "fn proj<const H: u32, const NATIVE: bool>",
                    )
                    .replace("if native != 0 && index != 0", "if NATIVE && index != 0")
                    .replace("proj::<H>", "proj::<H, NATIVE>")
                    .replace("dynamic::<H, true>", "dynamic::<H, NATIVE>");
                before(&mut s, "for l in 0..5 {", "mark(H,0,14);");
                before(&mut s, "if !seed {\n        if t < 16 {", "mark(H,5,0);");
                after(
                    &mut s,
                    "dp::convolution::<H>(t, 10 + 16 * (native != 0) as u32);\n        }\n    }\n    team.sync();",
                    "mark(H,5,24);",
                );
                for boundary in [
                    "gqa::<H>(&mut team, l, pos, added, true, width);",
                    "gqa::<H>(&mut team, l, pos, added, false, width);",
                    "conv::<H>(&mut team, base + 2 * ROW, true);",
                ] {
                    before(&mut s, boundary, "mark(H,l,15);");
                }
                before(
                    &mut s,
                    "conv::<H>(&mut team, base, false);",
                    "mark(H,l,20);",
                );
                after(
                    &mut s,
                    "gqa::<H>(&mut team, l, pos, added, true, width);",
                    "mark(H,l,17);",
                );
                after(
                    &mut s,
                    "conv::<H>(&mut team, base, false);",
                    "mark(H,l,16);",
                );
                after(
                    &mut s,
                    "gqa::<H>(&mut team, l, pos, added, false, width);",
                    "mark(H,l,17);",
                );
                after(
                    &mut s,
                    "conv::<H>(&mut team, base + 2 * ROW, true);",
                    "mark(H,l,16);",
                );
                after(
                    &mut s,
                    "send(t, 0xe9000 + row * 128, row, 0x30000 + t * 128, 128);\n        }\n    }",
                    "mark(H,5,18);",
                );
                s = s.replace(
                    "use super::{",
                    "use super::perfetto::device::mark;\nuse super::{",
                );
            }
        }
        if name == "engine" {
            for large in [true, false] {
                let mut measured = if large {
                    s.clone()
                } else {
                    window_engine(s.clone())
                };
                // WIDTH=1 remaps physical NCRISC to coordinator zero.
                after(
                    &mut measured,
                    "fn publish(&mut self, a: u32, n: u32) {",
                    "let ts=clock();",
                );
                before(
                    &mut measured,
                    "\n        }\n    }\n    #[inline(never)]\n    pub(crate) fn scale",
                    "super::super::perfetto::device::accumulate(if WIDTH==1 && self.h==0 {1}else{self.h},0,ts);",
                );
                timed(&mut measured, "workers.wait()", "H", 1);
                timed(&mut measured, "consumed.wait(n + 1 - SLOTS)", "0", 6);
                timed(&mut measured, "counter(0x1b500).wait(*serial)", "2", 6);
                timed(
                    &mut measured,
                    "q.wait(pending[first as usize % DEPTH].take().unwrap())\n                                .unwrap()",
                    "0",
                    7,
                );
                let a = measured.find("pub(crate) fn prefill<").unwrap();
                let b = measured.find("pub fn scatter_rows").unwrap();
                let mut part = measured[a..b].to_owned();
                timed(&mut part, "q.wait(e).ok().unwrap()", "0", 7);
                timed(&mut part, "q.wait(e).unwrap()", "0", 7);
                measured.replace_range(a..b, &part);
                if large {
                    fs::create_dir_all(out.join("large")).unwrap();
                    fs::write(out.join("large/engine.rs"), measured).unwrap();
                    fs::write(
                        out.join("large/hw_nvfp4.rs"),
                        panel_timers(read("hw_nvfp4")),
                    )
                    .unwrap();
                    continue;
                }
                fs::create_dir_all(out.join("measured")).unwrap();
                fs::write(out.join("measured/engine.rs"), &measured).unwrap();
                fs::write(out.join("measured/hw_nvfp4.rs"), panel_timers(hw.clone())).unwrap();
                // In this image only, every prefill call comes from a native
                // resident projection. Avoid linking the NVFP4 expansion code.
                fs::create_dir_all(out.join("native")).unwrap();
                let key = "(WIDTH == 0 || WIDTH == 3) && RING_READ && matches!(hi, 0 | 4)";
                assert_eq!(s.matches(key).count(), 1);
                fs::write(
                    out.join("native/engine.rs"),
                    draft_ring(measured.replace(key, "true")),
                )
                .unwrap();
            }
        }
        fs::write(out.join(format!("{name}.rs")), s).unwrap();
    }
    // Keep CPU-only changes out of the device source hash as well.
    let shared = read("perfetto");
    let device = shared
        .split_once("#[cfg(not(target_arch = \"riscv32\"))]")
        .unwrap()
        .0;
    fs::write(out.join("perfetto.rs"), device).unwrap();
    // Each of the five residual slots has 6144 unused bytes after HIDDEN.
    // Preserve the wire stride so host readback needs no repacking.
    let wide = out.join("wide");
    fs::create_dir_all(&wide).unwrap();
    let baseline = fs::read_to_string(out.join("engine.rs"))
        .unwrap()
        .replace("let tap = !matches!", "let tap = false && !matches!")
        .replace("a & (1 << 18) != 0", "false");
    fs::write(wide.join("engine.rs"), baseline).unwrap();
    let layout = device
        .replace("8192;", "6144;")
        .replace("52 * 19 + 10", "52 * 13 + 10")
        .replace("0x176000", "0x15e800")
        .replace(
            "R + 120 * 1024 <= L1 && L1 + TILE",
            "R + 26624 == L1 && L1 + 4 * 32768 + STRIDE",
        )
        .replace("h * STRIDE", "h * 32768")
        .replace(
            "stream_io(t, t % 8, BASE + t / 8 * TILE, L1, TILE, true);",
            "for j in 0..5 { stream_io(t,t%8,BASE+t/8*40960+j*8192,L1+j*32768,STRIDE,true); }",
        );
    fs::write(wide.join("perfetto.rs"), layout).unwrap();
    let mut pc = read("pc_decode").replace("epoch: 0", "epoch: 1");
    after(
        &mut pc,
        "let p = plan.p;",
        "super::super::perfetto::device::mark(h,step/4,if step==start {0}else if p==1 {7}else if p==3 {8}else{9});",
    );
    before(
        &mut pc,
        "let proj_start = clock();",
        "super::super::perfetto::device::mark(h,step/4,2);",
    );
    before(
        &mut pc,
        "team.sync();\n            let post = clock();",
        "super::super::perfetto::device::mark(h,step/4,if HEAD {10}else{3+p});",
    );
    after(
        &mut pc,
        "let post = clock();",
        "super::super::perfetto::device::mark(h,step/4,12);",
    );
    for key in [
        "counter(ready(n)).wait(n + 1)",
        "counter(0x11100).wait(n + 1)",
        "counter(credit(r, s)).wait(s + 1)",
    ] {
        timed(&mut pc, key, "h", 6);
    }
    timed(&mut pc, "workers.wait()", "h", 1);
    fs::write(out.join("pc_decode.rs"), pc).unwrap();
    let mut src = read("kernels") + window_kernels;
    // Wrap the standalone draft head and both passes of its reducer without
    // changing the selected algorithm or the reducer's early returns.
    let hw = read("dflash_hw");
    let body = hw
        .split_once("pub fn draft_topk(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    fs::write(
        out.join("topk.rs"),
        format!("use super::tt; pub fn run({body}\n}}"),
    )
    .unwrap();
    let common = src
        .split_once("pub mod dflash_resident {")
        .unwrap()
        .0
        .rsplit_once("#[tt_bare::tile(")
        .unwrap()
        .1
        .to_owned();
    for name in ["lm_head", "topk"] {
        src += &format!("#[tt_bare::tile({common}pub mod {name} {{\n");
        for (h, role) in ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
            .iter()
            .enumerate()
        {
            let call = if name == "topk" {
                format!("topk::run(t,{h},a)")
            } else {
                format!("dflash_projection::run::<{h}>(t,a)")
            };
            src += &format!("#[{role}] fn r{h}(t:u32,a:u32)->u32 {{\n        {call}\n    }}\n");
        }
        src += "\n}\n";
    }
    for (name, tag) in [
        ("topk", 19),
        ("lm_head", 18),
        ("pc_decode", 0),
        ("pc_head", 0),
        ("resident_wide", 0),
        ("prefill_long_layer", 0),
        ("prefill_long_expand", 25),
        ("forward", 12),
        ("long", 12),
        ("resident_decode_image", 12),
        ("decode_bfp4_1m", 12),
        ("parallel_decode", 12),
        ("parallel_head", 10),
        ("full_decode", 12),
        ("full_head", 10),
        ("verify_tree", 12),
        ("verify_small", 12),
        ("verify_large", 12),
        ("verify_packed1", 12),
        ("verify_packed2", 12),
        ("tree_commit", 13),
        ("dflash_resident", 15),
        ("dflash_nv", 15),
        ("dflash_head_topk", 19),
    ] {
        let module = if name == "dflash_nv" {
            "dflash_resident"
        } else {
            name
        };
        let (prefix, body) = src.split_once(&format!("pub mod {module} {{")).unwrap();
        let attrs = prefix.rsplit_once("#[tt_bare::tile(").unwrap().1;
        *kernels += &format!(
            "#[tt_bare::tile(opt=\"z\",lto=true,relax=true,module={:?},\n",
            (if matches!(name, "resident_wide" | "prefill_long_layer") {
                wide.as_path()
            } else {
                out
            })
            .join("perfetto.rs")
        );
        let modules = &attrs[attrs.find("module =").unwrap()..];
        let mut modules = modules.to_owned();
        for m in ["pc_decode", "engine", "verify_tree", "dflash_resident"] {
            modules = modules.replace(
                &format!("src/{m}.rs"),
                out.join(if m == "engine" && name == "dflash_resident" {
                    "native/engine.rs".to_owned()
                } else {
                    format!("{m}.rs")
                })
                .to_str()
                .unwrap(),
            );
        }
        if matches!(
            name,
            "resident_decode_image"
                | "parallel_decode"
                | "parallel_head"
                | "verify_small"
                | "verify_tree"
                | "dflash_resident"
                | "dflash_head_topk"
        ) {
            modules = modules
                .replace(
                    out.join("engine.rs").to_str().unwrap(),
                    out.join("measured/engine.rs").to_str().unwrap(),
                )
                .replace(
                    "src/hw_nvfp4.rs",
                    out.join("measured/hw_nvfp4.rs").to_str().unwrap(),
                );
        }
        if matches!(name, "verify_large" | "full_decode" | "full_head") {
            modules = modules
                .replace(
                    out.join("engine.rs").to_str().unwrap(),
                    out.join("large/engine.rs").to_str().unwrap(),
                )
                .replace(
                    "src/hw_nvfp4.rs",
                    out.join("large/hw_nvfp4.rs").to_str().unwrap(),
                );
        }
        if name == "resident_wide" {
            modules = modules.replace(
                out.join("engine.rs").to_str().unwrap(),
                wide.join("engine.rs").to_str().unwrap(),
            );
            modules.insert_str(0, "inline_threshold=60,");
        }
        if name == "topk" {
            *kernels += &format!("module={:?},", out.join("topk.rs"));
        }
        *kernels += &modules;
        *kernels += &format!("pub mod {}_trace {{\n", name.trim_end_matches("_image"));
        let mut h = 0;
        for line in body.split_once("\n}").unwrap().0.lines() {
            if line.starts_with("        ") && (line.contains("::<") || line.contains("topk::run"))
            {
                let line = if module == "dflash_resident" {
                    line.replace(">(t, a)", &format!(",{}>(t, a)", name != "dflash_nv"))
                } else {
                    line.to_owned()
                };
                let standalone = matches!(
                    name,
                    "prefill_long_expand" | "topk" | "lm_head" | "tree_commit"
                );
                *kernels += &format!(
                    "perfetto::device::begin::<true>(t,{h});let result={line};perfetto::device::flush_all_harts::<true>(t,{h},{tag},{standalone});result\n"
                );
                h += 1;
            } else {
                *kernels += line;
                kernels.push('\n');
            }
        }
        assert_eq!(h, 5);
        *kernels += "}\n";
    }
}
