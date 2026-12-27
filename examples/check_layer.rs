use tt_muse::{
    cpu_ref::compare,
    p150a::Card,
    safetensors::{Store, default_model_dir},
};
fn main() {
    let s = Store::open(&default_model_dir());
    let m = s.model();
    let mut c = Card::load(&m);
    let ids: Vec<_> = (1..=512).collect();
    let mut run = |flag: &str| {
        // Single-threaded example. All loader workers have returned.
        unsafe {
            std::env::set_var("MUSE_PREFILL_V2", flag);
        }
        c.reset();
        let z = c.batch(&m, &ids, true, false, true);
        eprintln!("{flag}: {:?}", &z[..4]);
        z
    };
    let x = run("0");
    let y = run("1");
    let (max_abs, cosine) = compare(&x, &y);
    println!("max_abs={max_abs} cosine={cosine}");
    assert!(cosine >= 0.999);
}
