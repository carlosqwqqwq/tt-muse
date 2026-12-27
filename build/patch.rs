use std::fs;

pub(super) fn after(s: &mut String, key: &str, code: &str) {
    assert_eq!(
        s.matches(key).count(),
        1,
        "ambiguous or missing trace hook {key}"
    );
    s.insert_str(s.find(key).unwrap() + key.len(), code);
}
pub(super) fn before(s: &mut String, key: &str, code: &str) {
    assert_eq!(
        s.matches(key).count(),
        1,
        "ambiguous or missing trace hook {key}"
    );
    s.insert_str(s.find(key).unwrap(), code);
}
// Time nested waits separately. Phase events remain contiguous even when
// the inner loop processes thousands of panels per hart.
pub(super) fn timed(src: &mut String, key: &str, h: &str, index: usize) {
    assert!(src.contains(key), "missing timing hook {key}");
    *src=src.replace(key,&format!("{{let ts=crate::tt_bare::rdcycle(); {key}; super::super::perfetto::device::accumulate({h},{index},ts);}}"));
}
pub(super) fn panel_timers(mut src: String) -> String {
    for (key, idx) in [("pub fn matrix_panels<", 5), ("pub fn expand<", 4)] {
        let start = src.find(key).unwrap();
        let start = start + src[start..].find(") {").unwrap() + 3;
        let end = start + src[start..].find("\n    }").unwrap();
        let mut body = src[start..end].to_owned();
        timed(&mut body, "gate.wait()", "H", idx - 2);
        if idx == 4 {
            for wait in [
                "sem(4).wait(p - 2)",
                "sem(3).wait(p - 1)",
                "sem(2).wait(p + 1)",
                "sem(3).wait(p + 1)",
            ] {
                timed(&mut body, wait, "H", 2);
            }
        }
        src.replace_range(start..end,&format!("let begin=crate::tt_bare::rdcycle();{body} super::super::perfetto::device::accumulate(H,{idx},begin);"));
    }
    src
}

pub(super) fn read(name: &str) -> String {
    println!("cargo:rerun-if-changed=src/{name}.rs");
    fs::read_to_string(format!("src/{name}.rs")).unwrap()
}
