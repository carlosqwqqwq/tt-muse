// Build reference and selected projection images only in the roof example.
// The selected pair reads the same specialized sources as full prefill.
fn projection_roof(out: &std::path::Path, specialized: bool, local_glu: bool, proj: bool) {
    let mut source = format!("const LOCAL_GLU: bool = {local_glu};\n");
    for selected in [false, true] {
        let suffix = if selected { "selected" } else { "baseline" };
        let dir = if specialized && selected {
            out.join("prefill_sfpu")
        } else {
            PathBuf::from("src")
        };
        for long in [true, false] {
            let name = if long { "long" } else { "short" };
            source.push_str(
                "#[tt_bare::tile(opt = \"z\", relax = true, lto = true, inline_threshold = 60,\n",
            );
            for module in [
                "schedule",
                "projection_schedule", "peak_embed", "peak_vec", "peak_x", "peak_wire",
                "ondevice_ops",
                "ondevice_attn",
                "hw_nvfp4",
                "fpu_attn",
                "prefill_v2",
                "engine",
                "projection",
            ] {
                let path = match module {
                    "hw_nvfp4" if proj && selected && long => out.join("prefill_stream/hw_nvfp4.rs"),
                    "engine" | "hw_nvfp4" | "fpu_attn" => dir.join(format!("{module}.rs")),
                    "projection" => PathBuf::from("examples/probes/projection.rs"),
                    _ => PathBuf::from(format!("src/{module}.rs")),
                };
                source.push_str(&format!("module = {:?},\n", path.to_str().unwrap()));
            }
            source.push_str(&format!(")] pub mod {name}_{suffix} {{\n"));
            for (h, role) in ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
                .iter()
                .enumerate()
            {
                source.push_str(&format!("#[{role}] fn r{h}(t:u32,a:u32)->u32 {{ projection::run::<{h},{long},{}>(t,a) }}\n", selected && local_glu));
            }
            source.push_str("}\n");
        }
    }
    let head=source.find("#[tt_bare::tile(").unwrap();
    let prologue=&source[..head];
    let at=source.find("pub mod long_selected").unwrap();
    let start=source[..at].rfind("#[tt_bare::tile(").unwrap();
    let end=at+source[at..].find("\n}").unwrap()+2;
    let reference=&source[start..end];
    let a=source.find("pub mod long_baseline").unwrap();
    let a0=source[..a].rfind("#[tt_bare::tile(").unwrap();
    let a1=a+source[a..].find("\n}").unwrap()+2;
    let mut silu=format!("{}\n{}",source[a0..a1].replace("long_baseline","silu_reference"),reference.replace("long_selected","silu_selected"))
        .replace("examples/probes/projection.rs","examples/probes/silu.rs")
        .replace("projection::run","silu::run");
    for flag in ["true","false"] {
        silu=silu.replace(&format!(",true,{flag}>(t,a)"),">(t,a)");
    }
    fs::write(out.join("silu_roof.rs"),silu).unwrap();
    let mut torus=source[start..at].replace("module = \"examples/probes/projection.rs\",",
        "module = \"examples/probes/torus_plan.rs\", module = \"examples/probes/torus.rs\",");
    let hw = if proj {
        out.join("prefill_stream/hw_nvfp4.rs")
    } else if specialized {
        out.join("prefill_sfpu/hw_nvfp4.rs")
    } else {
        PathBuf::from("src/hw_nvfp4.rs")
    };
    torus=torus.replace(hw.to_str().unwrap(),torus_hw(&hw,&out.join("torus_hw")).to_str().unwrap());
    torus.push_str("pub mod glu_grid {\n");
    for (h,role) in ["brisc","ncrisc","trisc0","trisc1","trisc2"].iter().enumerate() {
        torus.push_str(&format!("    #[{role}] fn r{h}(t:u32,a:u32)->u32{{torus::run::<{h}>(t,a)}}\n"));
    }
    torus.push_str("}\n");
    fs::write(out.join("glu_grid.rs"),format!("{prologue}{reference}\n{torus}")).unwrap();
    fs::write(out.join("projection_roof.rs"), source).unwrap();
}

// Only the torus example selects the shared-X, rotating-W program.
// The order of output columns may rotate. The K order never changes.
fn torus_hw(path:&std::path::Path,dir:&std::path::Path)->std::path::PathBuf {
    let mut hw=fs::read_to_string(path).unwrap();
    let a=hw.find("    pub fn matrix_panels<").unwrap();
    let b=a+hw[a..].find("    // TRISC0 unpacks").unwrap();
    let mut body=hw[a..b].to_string();
    before(&mut body,"        let fmt = fmt & 255;","        let seq=(fmt>>16)&255; let row=fmt>>24;\n");
    let a2=body.find("                if SHARED && s != 0 {").unwrap();
    let b2=a2+body[a2..].find("                }").unwrap()+17;
    body.replace_range(a2..b2,r#"                if SHARED {
                    let hop=(row+8-part)%8;
                    super::super::torus::await_panel(seq,hop);
                    configure(76,super::super::torus_plan::w(seq,hop)/16-1);
                }"#);
    assert!(body.contains("            let y = y + s * 16384;"));
    body=body.replace("            let y = y + s * 16384;",r#"            let part=if SHARED { (row.min(slices-1)+slices-s)%slices } else { s };
            let y = y + part * 16384;"#);
    hw.replace_range(a..b,&body);
    fs::create_dir_all(dir).unwrap();
    let next=dir.join("hw_nvfp4.rs");
    fs::write(&next,hw).unwrap();
    next
}
