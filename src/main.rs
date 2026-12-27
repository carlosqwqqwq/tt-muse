mod plan;
mod classes;
use tt_muse::{cpu_ref, json, p150a, perfetto, safetensors};
mod tokenizer;
use cpu_ref::{Backend, Cpu, Decoder, compare};
use safetensors::{CTX, Store, default_model_dir};
use std::{path::PathBuf, time::Instant};
mod chat_template;
mod sampler;
mod server;
mod prefix_cache;
use sampler::{Sampler, SamplingParams};
fn chat_prompt(text: &str, level: &str) -> String {
    let req = json::J::parse(&format!(
        r#"{{"messages":[{{"role":"user","content":{}}}]}}"#,
        json::quote(text)
    ));
    chat_template::render(&req, &server::date(), level, &Default::default())
        .unwrap()
        .0
}
fn guard_margin(value: &str) -> Option<f32> {
    value
        .parse::<f32>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 0.)
}

fn resolve_kv(explicit: Option<&str>, batch: usize) -> (String, bool) {
    let raw = explicit.unwrap_or(if batch == 1 { "bfp4" } else { "bfp8" });
    match raw {
        "bfp8" => ("bfp8".into(), false),
        "bfp4" | "hybrid" => ("bfp4".into(), true),
        _ => panic!("--kv / MUSE_KV must be bfp4, hybrid, or bfp8"),
    }
}

fn sibling_assistant_dir(model_dir: &std::path::Path) -> Option<PathBuf> {
    let name = model_dir.file_name()?;
    let mut out = name.to_os_string();
    out.push("-assistant");
    Some(model_dir.with_file_name(out))
}

fn resolve_assistant_dir(
    model_dir: &std::path::Path,
    explicit: Option<PathBuf>,
    disabled: bool,
    env_dir: Option<&std::ffi::OsStr>,
    allow_auto: bool,
) -> Option<PathBuf> {
    if disabled {
        return None;
    }
    if explicit.is_some() {
        return explicit;
    }
    if !allow_auto {
        return None;
    }
    if let Some(raw) = env_dir {
        let s = raw.to_string_lossy();
        if s.is_empty() || matches!(s.as_ref(), "0" | "none" | "off") {
            return None;
        }
        return Some(PathBuf::from(raw));
    }
    sibling_assistant_dir(model_dir).filter(|p| p.join("config.json").is_file())
}

#[test]
fn resolve_kv_defaults_to_hybrid_for_single_stream() {
    assert_eq!(resolve_kv(None, 1), ("bfp4".into(), true));
    assert_eq!(resolve_kv(None, 8), ("bfp8".into(), false));
    assert_eq!(resolve_kv(Some("bfp8"), 1), ("bfp8".into(), false));
    assert_eq!(resolve_kv(Some("hybrid"), 1), ("bfp4".into(), true));
    assert_eq!(resolve_kv(Some("bfp4"), 1), ("bfp4".into(), true));
}

#[test]
fn resolve_assistant_auto_discovers_sibling_and_honors_opt_out() {
    use std::path::Path;
    assert_eq!(
        sibling_assistant_dir(Path::new("/models/Muse-Glimmer-1.5-30B-NVFP4")),
        Some(PathBuf::from("/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"))
    );
    assert_eq!(
        sibling_assistant_dir(Path::new("/models/Muse-Glimmer-1.5-30B-NVFP4/")),
        Some(PathBuf::from("/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"))
    );
    assert_eq!(
        sibling_assistant_dir(Path::new("Muse-Glimmer-1.5-30B-NVFP4")),
        Some(PathBuf::from("Muse-Glimmer-1.5-30B-NVFP4-assistant"))
    );
    let root = std::env::temp_dir().join(format!("tt_muse_ast_test_{}", std::process::id()));
    let model = root.join("Muse-Test");
    let ast = root.join("Muse-Test-assistant");
    std::fs::create_dir_all(&ast).unwrap();
    std::fs::write(ast.join("config.json"), b"{}").unwrap();
    assert_eq!(
        resolve_assistant_dir(&model, None, false, None, true),
        Some(ast.clone())
    );
    assert_eq!(resolve_assistant_dir(&model, None, true, None, true), None);
    assert_eq!(resolve_assistant_dir(&model, None, false, None, false), None);
    for off in ["", "0", "none", "off"] {
        assert_eq!(
            resolve_assistant_dir(&model, None, false, Some(off.as_ref()), true),
            None
        );
    }
    assert_eq!(
        resolve_assistant_dir(&model, None, false, Some("/custom/ast".as_ref()), true),
        Some(PathBuf::from("/custom/ast"))
    );
    assert_eq!(
        resolve_assistant_dir(&model, Some(PathBuf::from("/explicit")), false, None, false),
        Some(PathBuf::from("/explicit"))
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn guard_margin_cli() {
    for bad in ["-1", "NaN", "inf", "garbage", ""] {
        assert_eq!(guard_margin(bad), None);
    }
    assert_eq!(guard_margin("0"), Some(0.));
    assert_eq!(guard_margin("0.05"), Some(0.05));
}

fn main() {
    use tt_muse::{
        dflash::Mode,
        dflash_hw::{Options, Session},
    };
    let mut opts = Options::default();
    let mut explicit_assistant = None;
    let mut no_assistant = false;
    let mut budget = 15;
    let mut tree_args = false;
    let mut dir = default_model_dir();
    let mut images = vec![];
    let mut prompt = None;
    let mut batch = 1usize;
    let mut prompts = None;
    let mut count = 1usize;
    let (mut plan, mut verify, mut bench, mut device, mut cpu, mut chat) =
        (false, false, false, false, false, false);
    let mut greedy = false;
    let mut check_flash = false;
    let mut context = None;
    let mut parity = false;
    let mut params = SamplingParams::default();
    let mut level = "medium".to_string();
    let mut serve = None;
    let mut kv = std::env::var("MUSE_KV").ok();
    let mut trace_path = std::env::var_os("MUSE_PERFETTO").map(PathBuf::from);
    let mut trace_steps = 4usize;
    let mut args = std::env::args().skip(1).peekable();
    while let Some(a) = args.next() {
        let mut next = || args.next().expect("missing option value");
        tree_args |= a.starts_with("--tree-")
            || matches!(
                a.as_str(),
                "--beam-width" | "--verify-guard" | "--verify-guard-margin"
            );
        match a.as_str() {
            "--trace-perfetto" => trace_path = Some(next().into()),
            "--perfetto-steps" => trace_steps = next().parse().expect("invalid --perfetto-steps"),
            "--assistant" => {
                explicit_assistant = Some(PathBuf::from(next()));
                device = true;
            }
            "--no-assistant" => no_assistant = true,
            "--kv-bfp4" => kv = Some("bfp4".into()),
            "--verify-guard-margin" => {
                opts.guard_margin =
                    Some(guard_margin(&next()).expect("expected a finite nonnegative margin"));
            }
            "--verify-guard" => opts.guard = true,
            "--tree-mode" => {
                opts.mode = match next().as_str() {
                    "linear" => Mode::Linear(15),
                    "dynamic" => Mode::Dynamic,
                    "expected" => Mode::Expected(15),
                    "chain32" => Mode::Chain32,
                    _ => panic!("invalid tree mode"),
                }
            }
            "--tree-budget" => {
                budget = next().parse().unwrap();
                assert!(matches!(budget, 7 | 15 | 31 | 63));
            }
            "--tree-temp" => {
                let temp = next().parse().unwrap();
                assert!((0.05..=2.0).contains(&temp));
                opts.temp = Some(temp);
            }
            "--beam-width" => assert_eq!(next(), "16"),
            "--tree-calib" => {
                opts.calibrate = match next().as_str() {
                    "on" => true,
                    "off" => false,
                    _ => panic!("--tree-calib expects on or off"),
                }
            }
            "--tree-calib-log" => opts.log = Some(next().into()),
            "--verify-flash" => {
                device = true;
                check_flash = true;
            }
            "--bench-context" => {
                context = Some(next().parse::<usize>().unwrap());
                device = true;
                greedy = true;
            }
            "--parity" => {
                device = true;
                parity = true;
            }
            "--kv" => kv = Some(next()),
            "--model" => dir = next().into(),
            "--image" => images.push(next()),
            "--prompt" => prompt = Some(next()),
            "--batch" | "--parallel" => {
                batch = next().parse().unwrap();
                device = true;
                greedy = true
            }
            "--prompts" => prompts = Some(next()),
            "--serve" => {
                serve = Some(
                    args.next_if(|x| !x.starts_with('-'))
                        .unwrap_or_else(|| "127.0.0.1:8000".into()),
                )
            }
            "--max-tokens" => {
                count = next().parse().unwrap();
                params.max_tokens = count
            }
            "--top-k" => params.top_k = next().parse().unwrap(),
            "--top-p" => params.top_p = next().parse().unwrap(),
            "--min-p" => params.min_p = next().parse().unwrap(),
            "--repeat-penalty" => params.repetition_penalty = next().parse().unwrap(),
            "--presence-penalty" => params.presence_penalty = next().parse().unwrap(),
            "--frequency-penalty" => params.frequency_penalty = next().parse().unwrap(),
            "--seed" => params.seed = Some(next().parse().unwrap()),
            "--stop" => params.stop.push(next()),
            "--reasoning-effort" => level = next(),
            "--temp" => params.temperature = next().parse().unwrap(),
            "--greedy" => {
                greedy = true;
                params.temperature = 0.
            }
            "--plan-only" => plan = true,
            "--cpu-ref" => cpu = true,
            "--device" => device = true,
            "--bench" => bench = true,
            "--verify-layer0" => verify = true,
            "--chat" => chat = true,
            "--help" => {
                println!(
                    "tt-muse [--model DIR] [--assistant DIR | --no-assistant] [--tree-mode dynamic|expected|linear|chain32] [--tree-budget 7|15|31|63] [--tree-temp 0.05..2.0] [--beam-width 16] [--tree-calib on|off] [--tree-calib-log PATH] [--verify-guard | --verify-guard-margin GAP] [--kv bfp4|hybrid|bfp8 (default: bfp4 hybrid for single-stream, bfp8 for --batch)] [--device (default) | --cpu-ref | --plan-only | --serve ADDR] [--image PATH] [--reasoning-effort low|medium|high|xhigh] [--prompt TEXT] [--batch 1|2|4|8|16|32 (alias --parallel)] [--prompts P1|P2|...] [--chat] [--max-tokens N] [--greedy | --temp T] [--verify-layer0 | --parity] [--bench] [--bench-context N] [--verify-flash] [--trace-perfetto PATH --perfetto-steps N]"
                );
                return;
            }
            _ => panic!("unknown option {a}"),
        }
    }
    assert!(
        !(no_assistant && explicit_assistant.is_some()),
        "cannot combine --assistant and --no-assistant"
    );
    if !cpu && !plan && serve.is_none() && !verify {
        device = true;
    }
    if matches!(opts.mode, Mode::Expected(_)) {
        opts.mode = Mode::Expected(budget);
    } else if matches!(opts.mode, Mode::Linear(_)) {
        assert!(matches!(budget, 7 | 15), "linear requires budget 7 or 15");
        opts.mode = Mode::Linear(budget);
    }
    let allow_auto_assistant = (serve.is_some() || device)
        && batch == 1
        && !cpu
        && !plan
        && !verify
        && !parity
        && !check_flash
        && context.is_none();
    let assistant = resolve_assistant_dir(
        &dir,
        explicit_assistant,
        no_assistant,
        std::env::var_os("MUSE_ASSISTANT_DIR").as_deref(),
        allow_auto_assistant,
    )
    .map(|path| {
        opts.dir = path;
        opts
    });
    assert!(
        !tree_args || assistant.is_some(),
        "tree options require --assistant"
    );
    if assistant.is_some() {
        assert_eq!(batch, 1);
        greedy = params.fast();
    }
    assert!(!(device && cpu) && params.valid() && chat_template::effort(&level).is_ok());
    assert!(
        images.is_empty()
            || ((device || cpu)
                && batch == 1
                && !plan
                && !verify
                && !parity
                && !check_flash
                && context.is_none()),
        "--image requires single-stream --device or --cpu-ref generation"
    );
    let (kv, million) = resolve_kv(kv.as_deref(), batch);
    assert!(!million || batch == 1, "1M KV requires one stream");
    let limit = if million {
        tt_muse::schedule::CTX_1M as usize
    } else {
        CTX
    };
    let store = Store::open(&dir);
    let model = store.model();
    if let Some(addr) = serve {
        assert!(batch == 1 && !cpu);
        let listener = std::net::TcpListener::bind(&addr).expect("bind failed");
        let dflash = assistant
            .as_ref()
            .map(|o| {
                format!(
                    "{} ({})",
                    tt_muse::dflash_hw::runtime_summary(o.mode),
                    o.dir.display()
                )
            })
            .unwrap_or_else(|| "off".into());
        eprintln!(
            "Muse HTTP listening on {addr} (kv={kv}, max_context={limit}, wide={}, dflash={dflash})",
            p150a::wide_mode_name()
        );
        server::serve(
            listener,
            server::P150 {
                assistant: std::cell::RefCell::new(assistant.map(|o| Session::open(o, &model))),
                store: &store,
                model: &model,
                tokenizer: tokenizer::Tokenizer::load(&dir),
                million,
            },
            kv,
            limit,
            params,
            level,
        );
        return;
    }
    if plan {
        plan::report(&model, &kv, million, limit);
        return;
    }
    if batch != 1 {
        assert!(prompt.is_none(), "use --prompts for multiple streams");
        assert!(
            matches!(batch, 2 | 4 | 8 | 16 | 32)
                && !cpu
                && !check_flash
                && !verify
                && params.temperature == 0.
        );
        let t = tokenizer::Tokenizer::load(&dir);
        let suite = "The capital of France is|日本の首都は|In Rust, a mutable reference allows|Write a Python function that computes the greatest common divisor of two integers.\n|京都の春に咲く花といえば|The first ten prime numbers are|Explain why a matrix transpose changes memory access patterns.|水が凍る温度は摂氏|Once upon a time in a small fishing village|SELECT name FROM users WHERE|機械学習における過学習を防ぐ方法は|The derivative of sin(x) is|A haiku about winter snow:\n|富士山の標高は|HTTP status code 404 means|Translate into Japanese: Good morning.";
        let mut rows = prompts
            .as_deref()
            .unwrap_or(suite)
            .split('|')
            .take(if prompts.is_some() { usize::MAX } else { batch })
            .map(|p| {
                let text = if chat {
                    chat_prompt(p, &level)
                } else {
                    p.to_owned()
                };
                t.encode(&text)
            })
            .collect::<Vec<_>>();
        if batch == 32 && prompts.is_none() {
            rows.extend_from_within(..);
        }
        assert_eq!(rows.len(), batch);
        if let Some(n) = context {
            assert!(n > 0 && n <= 262144 / batch);
            for p in &mut rows {
                *p = p.iter().copied().cycle().take(n).collect()
            }
        }
        let mut c = p150a::Card::load(&model);
        if let Some(path) = trace_path {
            assert!(
                matches!(batch, 8 | 16)
                    || batch == 32 && std::env::var("MUSE_PC_DECODE").as_deref() == Ok("1"),
                "parallel tracing requires B=8/16 or PC B=32"
            );
            perfetto::start(path).unwrap();
        }
        let results = c.parallel_traced(&model, &rows, count, parity, trace_steps);
        perfetto::finish().unwrap();
        for (s, out) in results.iter().enumerate() {
            println!(
                "stream={s} pos={} ids={out:?} text={:?}",
                rows[s].len(),
                t.decode(out)
            );
        }
        return;
    }
    let mut prompt = prompt.unwrap_or_else(|| "Hello".to_owned());
    if let Some(p) = prompts {
        assert!(!p.contains('|'));
        prompt = p
    }
    if chat {
        prompt = chat_prompt(&prompt, &level);
    }
    let t = tokenizer::Tokenizer::load(&dir);
    let mut card = device.then(|| p150a::Card::load_with_kv(&model, million));
    let mut features = vec![];
    let mut image_ids = vec![];
    for path in images {
        let now = Instant::now();
        let y = match card.as_mut() {
            Some(c) => tt_muse::vision::encode_device(c, &store, &path),
            None => tt_muse::vision::encode(&store, &path),
        }
        .expect("image encoding failed");
        let n = y.len() / safetensors::H;
        eprintln!("vision tokens={n} elapsed={:?}", now.elapsed());
        image_ids.extend(t.encode("<|image_start|>"));
        image_ids.extend(std::iter::repeat_n(tt_muse::vision::PATCH, n));
        image_ids.extend(t.encode("<|image_end|>"));
        features.push(y);
    }
    let mut ids = t.encode(&prompt);
    let mut rows = vec![];
    if !features.is_empty() {
        let at = if chat {
            let prefix = prompt.split_once("<|start|>user<|message|>").unwrap().0;
            t.encode(prefix).len() + t.encode("<|start|>user<|message|>").len()
        } else {
            0
        };
        rows = image_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| **id == tt_muse::vision::PATCH)
            .map(|(i, _)| i + at)
            .zip(features.iter().flat_map(|y| y.chunks(safetensors::H)))
            .collect();
        ids.splice(at..at, image_ids);
    }
    if ids.is_empty() {
        ids.push(200000)
    }
    assert!(ids.len() <= limit && count <= limit - ids.len());
    if bench {
        eprintln!("prompt_tokens={}", ids.len());
    }
    if check_flash {
        card.as_mut().unwrap().verify_flash();
        return;
    }
    if let Some(n) = context {
        let c = card.as_mut().unwrap();
        c.greedy = true;
        if let Some(opts) = assistant {
            let mut session = Session::open(opts, &model);
            session.attach(c, &model);
            c.bench_tree_context(&model, n, count, &mut session);
        } else {
            c.bench_context(&model, n, count);
        }
        return;
    }
    let mut host = Cpu::new(verify);
    if parity {
        let c = card.as_mut().unwrap();

        let mut z = vec![];
        eprintln!("ids={:?}", &ids[..128.min(ids.len())]);
        let mut seq = vec![];
        for (i, &id) in ids.iter().enumerate() {
            z = c.batch(&model, &[id], i + 1 == ids.len(), true, false);
            seq.push((0..54).map(|l| c.trace(l, 0)).collect::<Vec<_>>());
        }
        c.reset();
        let mut y = vec![];
        let mut min = 1f32;
        let mut at98 = 1f32;
        let size = if ids.len() == 256 && std::env::var_os("MUSE_SPLIT").is_none() {
            256
        } else {
            128
        };
        for (chunk, tokens) in ids.chunks(size).enumerate() {
            let offset = chunk * size;
            y = c.batch(
                &model,
                tokens,
                offset + tokens.len() == ids.len(),
                true,
                false,
            );
            for l in 0..52 {
                let mut worst = 1f32;
                for (i, v) in seq[offset..offset + tokens.len()].iter().enumerate() {
                    if matches!((l, offset + i), (35, 209) | (28, 38)) {
                        let slot = 52 + usize::from(l == 35);
                        let a = c.trace(slot, i);
                        let r = c.trace(l - 1, i);
                        let y = c.trace(l, i);
                        let delta = |x: &[f32], y: &[f32]| {
                            x.iter().zip(y).map(|(x, y)| x - y).collect::<Vec<_>>()
                        };
                        for (name, x, z) in [
                            ("input", v[l - 1].clone(), r.clone()),
                            ("attention", delta(&v[slot], &v[l - 1]), delta(&a, &r)),
                            ("post_attention", v[slot].clone(), a.clone()),
                            ("mlp", delta(&v[l], &v[slot]), delta(&y, &a)),
                            ("output", v[l].clone(), y),
                        ] {
                            let norm = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>().sqrt();
                            println!(
                                "pos={} {name} seq={} pre={} error={} cos={}",
                                offset + i,
                                norm(&x),
                                norm(&z),
                                norm(&delta(&x, &z)),
                                compare(&x, &z).1
                            );
                        }
                    }
                    let score = compare(&v[l], &c.trace(l, i)).1;
                    if offset + i == 98 {
                        at98 = at98.min(score)
                    }
                    if score < 0.9995 {
                        println!("bad layer={l} pos={} cos={score}", offset + i);
                    }
                    worst = worst.min(score);
                }
                println!("chunk={chunk} layer={l} min_cos={worst:.7}");
                min = min.min(worst);
            }
        }
        if ids.len() > 98 {
            println!("position98_min={at98:.8}");
        }
        let a = Sampler::new(&SamplingParams::default(), &[]).sample(&z);
        let b = Sampler::new(&SamplingParams::default(), &[]).sample(&y);
        println!("tokens={} min={min} top1={a}/{b}", ids.len());
        assert!(min >= 0.9995 && a == b);
        return;
    }
    let b: &mut dyn Backend = &mut host;
    if verify {
        let mut a = Decoder::new(1, 128);
        let mut d = Decoder::new(1, 128);
        let mut refs = vec![];
        let mut reference = Cpu::new(false);
        for (i, &id) in ids.iter().enumerate() {
            let x = a.step(&model, id, &mut reference, false);
            let y = if let Some(c) = &mut card {
                c.batch(&model, &[id], false, true, true);
                c.trace(0, 0)
            } else {
                d.step(&model, id, b, false)
            };
            let (diff, cos) = compare(&x, &y);
            println!(
                "layer0 backend={} pos={i} max_abs={diff:.8} cosine={cos:.15}",
                if device { "device" } else { "packed-host" }
            );
            assert!(cos >= 0.9999);
            refs.push(x);
        }
        if let Some(c) = &mut card {
            c.reset();
            for (chunk, tokens) in ids.chunks(128).enumerate() {
                c.batch(&model, tokens, false, true, true);
                for i in 0..tokens.len() {
                    let (diff, cos) = compare(&refs[chunk * 128 + i], &c.trace(0, i));
                    println!(
                        "layer0 prefill chunk={chunk} pos={i} max_abs={diff:.8} cosine={cos:.9}"
                    );
                    assert!(cos >= 0.9999);
                }
            }
        }
        return;
    }
    let mut session = assistant
        .filter(|_| greedy && card.as_mut().unwrap().configure_taps(true, ids.len()))
        .map(|o| Session::open(o, &model));

    if let Some(s) = &mut session {
        s.attach(card.as_mut().unwrap(), &model);
        s.index_prompt(&ids);
    }
    let mut d = Decoder::new(52, 128);
    if let Some(c) = &mut card {
        c.greedy = greedy && params.fast() && std::env::var_os("MUSE_LOGIT_MARGIN").is_none();
    }
    let mut z = vec![];
    if let Some(path) = trace_path {
        perfetto::start(path).expect("create Perfetto trace");
    }
    let prefill = perfetto::timestamp();
    let start = Instant::now();
    let mut offset = 0;
    if let Some(c) = &mut card
        && rows.is_empty()
    {
        (offset, z) = c.long_prefix(&model, &ids);
    }
    while offset < ids.len() {
        let chunk_size = if device && offset + 512 <= ids.len() {
            512
        } else if device && offset + 256 <= ids.len() {
            256
        } else if device {
            128
        } else {
            64
        };
        let end = (offset + chunk_size).min(ids.len());
        let pair = &ids[offset..end];
        offset = end;
        let last = end == ids.len();
        z = if let Some(c) = &mut card {
            c.prefill_with_vision_embeddings(&model, pair, last, &rows)
        } else {
            d.batch_with_vision(&model, pair, b, last, &rows)
        };
    }
    perfetto::elapsed("prefill", prefill);
    perfetto::after_prefill();
    let pre = start.elapsed().as_secs_f32();
    if let Some(path) = std::env::var_os("MUSE_REFERENCE_LOGITS") {
        assert!(!z.is_empty(), "reference logits require host selection");
        if std::path::Path::new(&path).exists() {
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(bytes.len(), z.len() * 4);
            let reference: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&x| f32::from_le_bytes(x))
                .collect();
            let (error, cosine) = compare(&reference, &z);
            eprintln!("logits cosine={cosine:.9} max_abs={error:.9}");
        } else {
            let bytes: Vec<_> = z.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(path, bytes).unwrap();
        }
    }
    if bench && let Some(c) = &mut card {
        c.report("prefill", pre);
    }
    let mut output = String::new();
    let mut decoder = sampler::Utf8StreamDecoder::default();
    let mut stop = sampler::StopBuffer::new(&params.stop);
    let mut rng = Sampler::new(&params, &ids);
    let start = Instant::now();
    let mut steps = 0;
    let mut captured = 0;
    for i in 0..count {
        if !z.is_empty() && std::env::var_os("MUSE_LOGIT_MARGIN").is_some() {
            let mut best = [(f32::NEG_INFINITY, 0); 2];
            for (id, &v) in z.iter().enumerate() {
                if v > best[1].0 {
                    best[1] = (v, id);
                    if v > best[0].0 {
                        best.swap(0, 1);
                    }
                }
            }
            eprintln!("index={i} top={best:?} margin={}", best[0].0 - best[1].0);
        }
        let id = card
            .as_ref()
            .and_then(|c| c.token)
            .unwrap_or_else(|| rng.sample(&z));
        if matches!(id, 200001 | 200008) {
            break;
        }
        output += &stop.push(&decoder.push(t.bytes(id)));
        if stop.stopped {
            break;
        }
        rng.observe(id);
        if bench {
            eprintln!(
                "token {i} id={id} elapsed={:.4}",
                start.elapsed().as_secs_f32()
            );
        }
        if i + 1 < count {
            let step = perfetto::timestamp();
            z = if let Some(c) = &mut card {
                if let Some(ref mut session) = session {
                    session.decode(c, &model, id);
                    vec![]
                } else if params.candidates() {
                    c.candidate_step(&model, id, |v| rng.shortlist(v))
                } else {
                    c.batch(&model, &[id], true, false, false)
                }
            } else {
                d.step(&model, id, b, true)
            };
            steps += 1;
            if step.is_some() {
                captured += usize::from(perfetto::has_launches());
                perfetto::step(step).expect("write Perfetto step");
                if trace_steps != 0 && captured == trace_steps {
                    perfetto::finish().expect("finish Perfetto trace");
                }
            }
        }
    }
    perfetto::finish().expect("finish Perfetto trace");
    let dec = start.elapsed().as_secs_f32();
    if let Some(mut s) = session {
        s.finish();
        s.report();
    }
    if bench
        && steps > 0
        && let Some(c) = &mut card
    {
        c.report("decode", dec);
    }
    println!("{output}{}", stop.flush());
    if bench {
        eprintln!(
            "prefill_tok/s={:.4} decode_tok/s={} amortized_ms/layer={:.4}",
            ids.len() as f32 / pre,
            if steps > 0 {
                format!("{:.4}", steps as f32 / dec)
            } else {
                "n/a".into()
            },
            (pre + dec) * 1000. / ((ids.len() + steps) * 52) as f32
        );
    }
}
