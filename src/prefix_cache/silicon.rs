//! Run serially with an exclusive card and the production assistant settings.
use super::*;
use crate::{
    p150a::Card,
    safetensors::{Store, default_assistant_dir, default_model_dir},
    server::P150,
    tokenizer::Tokenizer,
};
use tt_muse::dflash_hw::{Options, Session};
use std::cell::RefCell;

type Cache = PrefixCache<<P150<'static> as InferenceEngine>::Checkpoint>;
struct Run {
    ids: Vec<usize>,
    reused: usize,
    ttft: f64,
}
fn turn(e: &P150<'_>, d: &mut Card, c: &mut Cache, ids: &[usize], mtp: bool, count: usize) -> Run {
    let start = Instant::now();
    let reused = c.begin(e, d, ids, mtp, false);
    let mut end = c.boundary(ids).unwrap_or(ids.len());
    loop {
        let pos = c.tokens.len();
        e.prepare_prefill(d, mtp, pos, end);
        let offset = if end - pos >= 2048 {
            pos + e.long_prefix(d, &ids[pos..end], true).0
        } else {
            pos
        };
        if offset < end {
            d.prefill_prompt(e.model, &ids[offset..end], false);
        }
        c.tokens.extend_from_slice(&ids[pos..end]);
        c.save(e, d);
        if end == ids.len() {
            break;
        }
        end = ids.len();
    }
    c.generated_from(ids.len());
    let ttft = start.elapsed().as_secs_f64() * 1e3;
    let mut out = vec![d.token.unwrap()];
    // A zero count requests exactly one complete committed path.
    for _ in 1..if count == 0 { 18 } else { count } {
        let anchor = *out.last().unwrap();
        e.decode(d, anchor, true);
        c.tokens.push(anchor);
        out.push(d.token.unwrap());
        if count == 0 && e.assistant.borrow().as_ref().unwrap().unconsumed(d) == 0 {
            break;
        }
    }
    let count = out.len();
    c.finish(e, d);
    eprintln!(
        "turn n={} mtp={mtp} reused={reused} clean={} ttft={ttft:.3} count={count}",
        ids.len(),
        c.live_len() > 0
    );
    Run {
        ids: out,
        reused,
        ttft,
    }
}

#[test]
#[ignore = "exclusive P150a"]
fn prefix_silicon() {
    let mut failures = vec![];
    let dir = default_model_dir();
    let store = Store::open(&dir);
    let model = store.model();
    let selected =
        |name: &str| !std::env::var("S12_CASES").is_ok_and(|s| !s.split(',').any(|v| v == name));
    for million in [false, true] {
        if million && !selected("million") {
            continue;
        }
        let e = P150 {
            assistant: RefCell::new(Some(Session::open(
                Options {
                    dir: default_assistant_dir(),
                    mode: tt_muse::dflash::Mode::Expected(7),
                    ..Default::default()
                },
                &model,
            ))),
            store: &store,
            model: &model,
            tokenizer: Tokenizer::load(&dir),
            million,
        };
        let list=e.tokenizer.encode("Continue this list through item 100, one per line:\nitem 001: active\nitem 002: active\nitem 003: active\nitem 004: active\n");
        let prompt = |n: usize| {
            let mut ids = vec![e.tokenizer.encode(" text")[0]; n - list.len()];
            ids.extend_from_slice(&list);
            ids
        };

        let mut d = e.load();
        for (name, n, mtp, first, strict) in [
            ("short-plain", 128, false, 64, false),
            ("short-mtp", 128, true, 64, false),
            ("short-clean", 20, true, 0, true),
            ("short-stop", 20, true, 2, false),
            ("short-live", 20, true, 2, true),
            ("packed-plain", 4096, false, 64, false),
            ("packed-mtp", 4096, true, 64, false),
            ("packed-clean", 4096, true, 0, true),
            ("packed-stop", 4096, true, 2, false),
            ("packed-live", 4096, true, 2, true),
            ("append-plain", 4096, false, 64, false),
            ("append-mtp", 4096, true, 64, false),
            ("system", 1280, true, 8, false),
            ("partial", 2113, true, 8, false),
            ("million", 2049, true, 8, false),
        ] {
            if million != (name == "million") || !selected(name) {
                continue;
            }
            eprintln!("case {name}");
            let mut c = Cache::from_env();
            let mut a = if n < list.len() {
                list[list.len() - n..].to_vec()
            } else {
                prompt(n)
            };
            if name == "system" {
                a[1023] = 200008;
            }
            let r = turn(&e, &mut d, &mut c, &a, mtp, first);
            if first == 0 || n == 20 {
                assert!(c.live_len() > 0);
            }
            if n == 4096 && first == 2 {
                assert_eq!(c.live_len(), 0);
            }
            let mut b = a.clone();
            if strict {
                b.extend_from_slice(&r.ids);
            }
            if name == "system" {
                b.truncate(1024);
            }
            let mut suffix = prompt(if name.starts_with("append-") {
                4096
            } else if first == 64 || name == "system" {
                256
            } else {
                64
            });
            suffix[0] = 42;
            if name == "short-clean" {
                suffix.truncate(8);
            }
            b.extend(suffix);
            let count = if first == 64 { 64 } else { 8 };
            let hit = turn(&e, &mut d, &mut c, &b, mtp, count);
            if name == "short-clean" {
                // Replaying this prompt cannot use the just-generated suffix.
                // Restore the prior generation checkpoint, including PENDING.
                let replay = turn(&e, &mut d, &mut c, &b, mtp, count);
                assert_eq!(replay.reused, hit.reused);
                assert_eq!(replay.ids, hit.ids);
            }
            let fresh = turn(&e, &mut d, &mut Cache::from_env(), &b, mtp, count);
            let exact = hit
                .ids
                .iter()
                .zip(&fresh.ids)
                .filter(|(a, b)| a == b)
                .count();
            eprintln!(
                "{name} cached={} ttft_ms={:.3} fresh_ms={:.3} exact={exact}/{count}",
                hit.reused, hit.ttft, fresh.ttft
            );
            let expected = if name == "system" {
                1024
            } else if strict && (first == 0 || n == 20) {
                n + r.ids.len() - 1
            } else {
                n
            };
            if exact != count || hit.reused != expected {
                failures.push(name);
            }
        }
        if !million && selected("mixed") {
            let mut c = Cache::from_env();
            let mut a = prompt(128);
            turn(&e, &mut d, &mut c, &a, true, 2);
            a.extend(prompt(64));
            let reused = c.begin(&e, &mut d, &a, false, false);
            assert_eq!(reused, 128);
            e.prepare_prefill(&mut d, false, reused, a.len());
            let logits = d.prefill_prompt(&model, &a[reused..], true);
            c.tokens.extend_from_slice(&a[reused..]);
            c.save(&e, &mut d);
            c.generated_from(a.len());
            let params = crate::sampler::SamplingParams {
                temperature: 0.7,
                seed: Some(12),
                ..Default::default()
            };
            let mut sampler = crate::sampler::Sampler::new(&params, &a);
            let id = sampler.sample(&logits);
            assert!(matches!(
                e.decode(&mut d, id, false),
                crate::server::Prediction::Logits(_)
            ));
            c.tokens.push(id);
            c.finish(&e, &mut d);
            eprintln!("sampled cached={reused} id={id}");
            a.extend(prompt(64));
            assert_eq!(turn(&e, &mut d, &mut c, &a, true, 4).reused, 128);
            assert_eq!(turn(&e, &mut d, &mut c, &a, true, 4).reused, 128);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Cancel after a partial packed panel and retry on a different branch.
/// This specifically checks that the previous generation's incomplete
/// exponent group and the still-visible rows of the SWA ring survive.
#[test]
#[ignore = "exclusive P150a"]
fn prefix_tail_cancel() {
    let dir = default_model_dir();
    let store = Store::open(&dir);
    let model = store.model();
    let e = P150 {
        assistant: RefCell::new(None),
        store: &store,
        model: &model,
        tokenizer: Tokenizer::load(&dir),
        million: std::env::var("MUSE_KV").as_deref() == Ok("bfp4"),
    };
    let mut d = e.load();
    let mut c = Cache::from_env();
    let pos = 2049;
    let mut prompt: Vec<_> = (0..pos).map(|i| 37 + i % 217).collect();
    turn(&e, &mut d, &mut c, &prompt, false, 1);
    let mut branch = prompt.clone();
    branch.extend([512; 95]);
    prompt.extend([513; 95]);
    let replay = |d: &mut Card, c: &mut Cache, ids: &[usize], rows: usize| {
        let selected = c.begin(&e, d, ids, false, false);
        assert_eq!(selected, pos);
        e.prepare_prefill(d, false, pos, ids.len());
        let logits = d.prefill_prompt(&model, &ids[pos..pos + rows], true);
        c.tokens.extend_from_slice(&ids[pos..pos + rows]);
        c.finish(&e, d);
        assert_eq!(c.live_len(), 0);
        logits
    };
    let expected = replay(&mut d, &mut c, &prompt, 95);
    let _ = replay(&mut d, &mut c, &branch, 63);
    let retried = replay(&mut d, &mut c, &prompt, 95);
    assert!(expected.len() == crate::safetensors::V && expected.iter().all(|v| v.is_finite()));
    assert!(
        expected
            .iter()
            .zip(&retried)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
}
