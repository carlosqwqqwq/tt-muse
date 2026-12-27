//! Single occupied prefill, restored for direct comparisons with B=1.
//! Run under the shared device lock. See docs/results/RESULTS_SPRINT16_DECODE_MTP.md.
use tt_muse::{
    dflash::Mode,
    dflash_hw::{Options, Session},
    json,
    p150a::Card,
    safetensors::{Store, default_assistant_dir, default_model_dir},
};
use std::time::Instant;
#[path = "../src/classes.rs"]
mod classes;
#[path = "../src/tokenizer.rs"]
#[allow(dead_code)]
mod tokenizer;
fn main() {
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    assert!(matches!(n, 16384 | 65536));
    let dir = default_model_dir();
    let tok = tokenizer::Tokenizer::load(&dir);
    let source = concat!(
        include_str!("../src/engine.rs"),
        include_str!("../src/p150a.rs"),
        include_str!("../src/dflash_hw.rs"),
        include_str!("../src/dflash_cpu.rs"),
        include_str!("../src/fpu_attn.rs")
    );
    // Pin the actual bytes across worktrees when comparing occupied runs.
    let fixture = std::env::var_os("MUSE_OCCUPIED_SOURCE")
        .map(|path| std::fs::read_to_string(path).unwrap());
    let ids = tok.encode(fixture.as_deref().unwrap_or(source));
    let prompt = &ids[..n];
    let store = Store::open(&dir);
    let m = store.model();
    let mut c = Card::load(&m);
    let mut session = Session::open(
        Options {
            dir: default_assistant_dir(),
            mode: Mode::Expected(7),
            temp: Some(0.5),
            ..Default::default()
        },
        &m,
    );
    session.attach(&mut c, &m);
    assert!(c.configure_taps(true, n));
    c.greedy = true;
    let start = Instant::now();
    let (used, _) = c.long_prefix(&m, prompt);
    if used < n {
        c.prefill_prompt(&m, &prompt[used..], false);
    }
    let first = c.token.unwrap();
    eprintln!(
        "context={n} prefill_seconds={:.4}",
        start.elapsed().as_secs_f64()
    );
    let checkpoint = c.snapshot();
    c.taps = false;
    let mut reference = vec![first];
    let start = Instant::now();
    for i in 0..63 {
        c.decode_step(&m, reference[i], false);
        reference.push(c.token.unwrap());
    }
    eprintln!(
        "plain_tok_s={:.4} ids={reference:?}",
        63. / start.elapsed().as_secs_f64()
    );
    c.restore(&checkpoint);
    let mut ids = vec![first];
    let start = Instant::now();
    for i in 0..63 {
        session.decode(&mut c, &m, ids[i]);
        ids.push(c.token.unwrap());
    }
    let elapsed = start.elapsed().as_secs_f64();
    session.finish();
    session.report();
    let same = reference.iter().zip(&ids).filter(|(x, y)| x == y).count();
    eprintln!(
        "tree_tok_s={:.4} matches={same}/64 ids={ids:?}",
        63. / elapsed
    );
}
