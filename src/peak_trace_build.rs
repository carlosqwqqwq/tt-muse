// Build both the normal and instrumented image from the same specialized
// source. Trace records occupy 6144 B of otherwise unused residual padding
// per hart. The host wire format keeps the original 8192 B stride.
use super::{before,after};
use std::{fs, path::Path};

fn instrument(mut src: String) -> String {
    let import="    use super::super::projection_schedule::*;";
    after(&mut src,import,"\n    use super::super::perfetto::device::mark as pm;");
    // The first mesh barrier is executed by perfetto::device::begin.
    // Residual prefetch can only have occurred after a real first chunk.
    assert_eq!(src.matches("let mut epoch=0;").count(),1);
    src=src.replace("let mut epoch=0;", "let mut epoch=1;")
        .replace("stream!=0 && *epoch!=0","stream!=0 && *epoch!=1");
    before(&mut src,"            for l in layer.saturating_sub(1)..layers {",
        "            pm(h,layer.saturating_sub(1),0);\n");
    before(&mut src,"                    start = if h == 3 { clock() } else { 0 };",
        "                    if p&1==0 {pm(h,l,1);}\n");
    before(&mut src,"                    start = if h == 0 { clock() } else { 0 };",
        "                    if p!=3 {pm(h,l,2);}\n");
    after(&mut src,"start += mc\n                        }\n                    }\n                    team.sync();",
        "\n                    pm(h,l,3+p);");
    before(&mut src,"                    if trace && (l == 28 || l == 35) && p == 1 {",
        "                    if p!=2 {pm(h,l,9);}\n");
    before(&mut src,"                        if h == is_prefill as u32 {\n                            let dt",
        "                        pm(h,l,7);\n");
    after(&mut src,"                if trace || tap {\n                    team.sync();\n                }",
        "\n                if tap {pm(h,l,11);}");
    src
}

fn span(kernels:&str, module:&str) -> std::ops::Range<usize> {
    let i=kernels.find(&format!("pub mod {module} {{")).unwrap();
    let start=kernels[..i].rfind("#[tt_bare::tile(").unwrap();
    start..i+kernels[i..].find("\n}").unwrap()+2
}

pub fn wide(out:&Path,kernels:&mut String,name:&str,engine:&Path,image:&str) {
    let dir=out.join("peak_trace").join(name);
    fs::create_dir_all(&dir).unwrap();
    let path=dir.join("engine.rs");
    let mut src = fs::read_to_string(engine).unwrap();
    if name == "resident_wide" {
        // Trace metadata leaves too little room for a separate 4x4
        // multicast. Run the full final wave for this diagnostic image.
        src = src.replace("let single = b == 1;", "let single = false;");
    }
    fs::write(&path,instrument(src)).unwrap();
    let module=format!("{name}_trace");
    let mut code=image.replace(engine.to_str().unwrap(),path.to_str().unwrap())
        .replace(&format!("pub mod {name} {{"),&format!("pub mod {module} {{"))
        .replace("#[tt_bare::tile(", &format!("#[tt_bare::tile(module={:?},",out.join("wide/perfetto.rs")));
    for h in 0..5 {
        let old=format!("engine::run::<{h},");
        assert_eq!(code.matches(&old).count(),1);
        let i=code.find(&old).unwrap();
        let j=i+code[i..].find('\n').unwrap();
        let body=format!(r#"perfetto::device::begin::<true>(t,{h});
        let result={};
        perfetto::device::flush_all_harts::<true>(t,{h},12,false);
        result"#,&code[i..j]);
        code.replace_range(i..j,&body);
    }
    if name=="prefill_seed_layer" {
        kernels.push_str(&code);
        kernels.push('\n');
    } else {
        let r=span(kernels,&module);
        kernels.replace_range(r,&code);
    }
}

pub fn expansion(out:&Path,kernels:&mut String) {
    let r=span(kernels,"prefill_long_expand_trace");
    let original=&kernels[r.clone()];
    assert_eq!(original.matches("prefill_v2::layer::<").count(),5);
    let code=original.replace("src/hw_nvfp4.rs",out.join("peak_layer/hw_nvfp4.rs").to_str().unwrap())
        .replace("#[tt_bare::tile(", "#[tt_bare::tile(module=\"src/peak_layer.rs\",")
        .replace("prefill_v2::layer::<","peak_layer::run::<")
        .replace(">(t, a);perfetto::device::flush",">(t, a | (2<<14));perfetto::device::flush");
    assert_eq!(code.matches("a | (2<<14)").count(),5);
    kernels.replace_range(r,&code);
}
