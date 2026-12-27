//! Optional replacement for the regular and million-context resident
//! 512-row images. Keep the long and seed images on the original engine.
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub fn policy(assist: bool, optimized: bool) -> u32 {
    println!("cargo:rerun-if-changed=src/peak_assist_build.rs");
    println!("cargo:rerun-if-changed=src/projection_rate.rs");
    println!("cargo:rerun-if-changed=src/projection_rate.rs.in");
    println!("cargo:rustc-check-cfg=cfg(muse_assist_rate)");
    let default = if optimized && assist { 5 } else { 0 };
    let rate = rate("MUSE_BUILD_ASSIST_RATE", default, assist);
    if rate != 0 {
        println!("cargo:rustc-cfg=muse_assist_rate");
    }
    rate
}

// A separate override permits a million-only ABBA comparison.
pub fn rate(key: &str, default: u32, assist: bool) -> u32 {
    println!("cargo:rerun-if-env-changed={key}");
    let value = env::var(key)
        .map_or(default, |v| v.parse::<u32>().expect("integer ASSIST_RATE"));
    assert!(
        value <= 5 && (value == 0 || assist),
        "{key}=1..5 requires the parallel expansion path"
    );
    value
}

fn one(s: &mut String, old: &str, new: &str) {
    assert_eq!(s.matches(old).count(), 1, "resident expansion hook {old}");
    *s = s.replacen(old, new, 1);
}

pub fn build(out: &Path, original: &Path, image: &mut String, rate: u32) -> PathBuf {
    let dir = out.join("prefill_rate");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("engine.rs");
    let mut e = fs::read_to_string(original).unwrap();
    engine(&mut e, rate);
    fs::write(&path, e).unwrap();
    one(image, original.to_str().unwrap(), path.to_str().unwrap());
    path
}

pub fn engine(e: &mut String, rate: u32) {
    let marker = "    const ASSIST_EXPAND: bool = true;";
    one(
        e,
        marker,
        &format!("{marker}\n{}", include_str!("projection_rate.rs")),
    );
    let provider = "        let provider = t >= 106 && t < 119;";
    one(
        e,
        provider,
        &format!("{provider}\n        let cadence=Cadence::new({rate},hi,bfp);"),
    );
    let a = e
        .find("    // A helper never owns a live X source or either relay.")
        .unwrap();
    let z = a + e[a..].find("    // Long QKV holds two K panels").unwrap();
    e.replace_range(a..z, include_str!("projection_rate.rs.in"));
    for (from, to) in [
        (
            "assist_feed(t, w, k, paired, workers);",
            "assist_feed(cadence,t, w, k, paired, workers);",
        ),
        (
            "assist_dma(t, w, k, paired, workers, bfp);",
            "assist_dma(cadence,t, w, k, paired, workers, bfp);",
        ),
        ("assist_count(k * steps)", "cadence.jobs(k * steps)"),
        ("assist_slot(job)", "Cadence::slot(job)"),
        (
            "            for i in 0..if RING_READ { 0 } else { k } {",
            "            let mut reader=Reader::new(t);\n            for i in 0..if RING_READ { 0 } else { k } {",
        ),
        (
            "let remote = assist && assist_remote(t, index);",
            "let remote=assist && reader.next(cadence,index);",
        ),
        (
            "let right = if remote { 0x30000 } else { 0x40000 };",
            "let right=reader.right();",
        ),
    ] {
        one(e, from, to);
    }
}

pub fn probe(out: &Path) {
    let s = fs::read_to_string(out.join("projection_roof.rs")).unwrap();
    let a = s.find("pub mod short_selected {").unwrap();
    let start = s[..a].rfind("#[tt_bare::tile(").unwrap();
    let end = a + s[a..].find("\n}").unwrap() + 2;
    let mut code = s[start..end].to_string();
    one(&mut code, "short_selected", "assist_selected");
    one(
        &mut code,
        "prefill_sfpu/engine.rs",
        "prefill_rate/engine.rs",
    );
    fs::write(out.join("assist_roof.rs"), code).unwrap();
}
