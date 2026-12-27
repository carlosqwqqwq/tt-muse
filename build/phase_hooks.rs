// Build-time instrumentation of the two full 512-row images. Retain the
// generated image's own data path. Each hart timestamps inside the unused
// 6144-byte tail of its residual slot. No cross-hart clock subtraction.
use super::{before, after};

pub fn instrument(engine: &mut String) {
    let entry = if engine.contains("fn prefill_projection<") { "always" } else { "never" };
    before(engine, &format!("    #[inline({entry})]\n    pub(crate) fn prefill<"), r#"
    #[inline(always)]
    fn stamp(h: u32, l: u32, tag: u32) {
        if h != 0 { return }
        const _: () = assert!(HIDDEN + 52*29*4 <= 32768);
        let dst = R + HIDDEN + h * 32768 + (l*29+tag)*4;
        unsafe { (dst as *mut u32).write_volatile(clock()) }
    }
"#);
    after(engine, "let mut start = if h == 2 { clock() } else { 0 };",
          "stamp(h,l,0);");
    before(engine, "start = if h == 3 { clock() } else { 0 };",
           "stamp(h,l,p*6+1);");
    before(engine, "start = if h == 0 { clock() } else { 0 };",
           "stamp(h,l,p*6+2);");
    after(engine, "start += mc\n                        }\n                    }\n                    team.sync();",
          "stamp(h,l,p*6+4);");
    before(engine, "if trace && (l == 28 || l == 35) && p == 1 {",
           "stamp(h,l,p*6+5);");
    before(engine, "if h == is_prefill as u32 {\n                            let dt",
           "stamp(h,l,6);");
    after(engine, "if trace || tap {\n                    team.sync();\n                }",
          "stamp(h,l,24);");
    // In the final layer of an intermediate call the only live output
    // is K/V. Stamp the pruned stages with the end of its append.
    let skip="if kv_only { break; }";
    if engine.contains(skip) {
        *engine=engine.replace(skip,r#"if kv_only {
            if h==0 {
                let last=R+HIDDEN+(l*29+6)*4;
                unsafe {
                    let t=(last as *const u32).read_volatile();
                    for i in 1..=22 { ((last+i*4) as *mut u32).write_volatile(t); }
                }
            }
            break;
        }"#);
    }
    // No attention at the other three projection boundaries.
    after(engine, "for p in 0..4 {\n                    let (rows, k) = shape(p << 26);",
          "if p>=2 {stamp(h,l,p*6);}");
    let anchor = if engine.contains("if tree_pair && paired {") {
        "if tree_pair && paired {"
    } else {
        "if paired {\n                // Both products"
    };
    before(engine, anchor, r#"
            let layer_id = (w-BASE)/LAYER_BYTES;
            stamp(H,layer_id, if paired {
                if window==0 {15} else {24+2*window}
            } else if k==8 {9} else if k==39 {21} else {3});
"#);
    let key = "team.sync();\n                continue;\n            }";
    assert_eq!(engine.matches(key).count(),1);
    let i = engine.find(key).unwrap() + "team.sync();".len();
    engine.insert_str(i, "if window < 2 {stamp(H,layer_id,25+window*2);}");
    // In this diagnostic image only, detailed stamps replace the CLI
    // roll-up. Do not include the ordinary counters again.
    *engine = engine.replace("fn clock() -> u32 {\n        crate::tt_bare::rdcycle()", "fn clock() -> u32 { 0")
        .replace("write_volatile(clock())", "write_volatile(crate::tt_bare::rdcycle())");
}
