//! Shared-tree verification, direct path commit and optional serial guard.
//! Projection order and attention reduction can differ from target B=1.
//! Set MUSE_DFLASH_GUARD=1 to commit only serially checked predictions.
use crate::{
    dflash::*,
    dflash_cpu::{Assistant, Context},
    p150a::Card,
    safetensors::Model,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
#[derive(Default, Clone)]
pub struct Options {
    pub dir: PathBuf,
    pub mode: Mode,
    pub temp: Option<f64>,
    pub log: Option<PathBuf>,
    pub guard: bool,
    pub guard_margin: Option<f32>,
    pub calibrate: bool,
}
impl Options {
    fn apply_guard_policy(&mut self, force: bool, lookup: bool) {
        // Lookup defaults to serial KV. A margin explicitly opts into
        // speculative KV, unless the caller also requested full checks.
        self.guard |= force
            || (lookup && matches!(self.mode, Mode::Expected(7 | 15)) && self.guard_margin.is_none());
    }
}

#[test]
fn lookup_defaults_to_serial_unless_margin_requested() {
    for budget in [7, 15] {
        let mut options = Options {
            mode: Mode::Expected(budget),
            ..Options::default()
        };
        options.apply_guard_policy(false, false);
        assert!(!options.guard);
        options.apply_guard_policy(false, true);
        assert!(options.guard);
        options.guard_margin = Some(0.05);
        options.apply_guard_policy(false, true);
        assert!(options.guard);
        options.guard = false;
        options.apply_guard_policy(false, true);
        assert!(!options.guard);
        options.apply_guard_policy(true, true);
        assert!(options.guard);
    }
}

fn target_gap(first: u32, second: u32, scale: f32) -> f32 {
    let logit = |k: u32| f32::from_bits(if k >> 31 == 0 { !k } else { k ^ (1 << 31) }) * scale;
    let mut pair = [logit(first), logit(second)];
    crate::ondevice_ops::softcap_logits(&mut pair);
    pair[0] - pair[1]
}
fn check_mask(path: &[usize], margins: &[f32], threshold: f32) -> u64 {
    path.iter().enumerate().fold(0, |mask, (i, &node)| {
        mask | ((needs_check(margins[node], threshold) as u64) << i)
    })
}
#[test]
fn guard_uses_path_order_and_target_logit_units() {
    let key = |x: f32| crate::schedule::batch_best(x.to_bits(), 0).0;
    let gap = target_gap(key(2.), key(-2.), 0.5);
    assert!((gap - 40. * (0.19611613_f32 / 20.).tanh()).abs() < 1e-5);
    assert_eq!(target_gap(key(3.), key(3.), 0.5), 0.);
    assert_eq!(check_mask(&[0, 3, 2], &[1., 0., 0.03, 0.02], 0.05), 6);
}
fn needs_check(margin: f32, threshold: f32) -> bool {
    !margin.is_finite() || margin < threshold
}
#[test]
fn selective_guard_boundary() {
    assert!(needs_check(0.00176, 0.05));
    assert!(needs_check(f32::NAN, 0.05));
    assert!(!needs_check(0.05, 0.05));
    assert!(!needs_check(0.1, 0.05));
}
const INITIAL: Costs = Costs {
    draft_ms: 37.,
    search_ms: 0.5,
    // Direct NVFP4 P150a warm EN width probes, including the verification head.
    verify_ms: [30.781, 33.467, 46.2913, 69.9629, 193.56],
};
// Sprint 9b four-prompt draft means and warm verifier timings.
// Fixed B=8 alone uses the seven-position draft. Dynamic pays the full
// B=32 candidate search and updates that common cost after every step.
const NATIVE_MS: [[f64; 3]; 3] = [
    // draft, search, verify
    [10.474, 0.220, 32.1],
    [10.594, 0.468, 35.2],
    [10.594, 0.487, 46.4],
];
fn fast_native() -> bool {
    native_head() && !head8() && !fc8() && std::env::var_os("MUSE_VERIFY_SMALL").is_none()
}
fn initial_costs() -> Costs {
    if fast_native() {
        let [small, medium, full] = NATIVE_MS;
        return Costs {
            draft_ms: full[0],
            search_ms: full[1],
            verify_ms: [
                INITIAL.verify_ms[0],
                small[2],
                medium[2],
                full[2],
                INITIAL.verify_ms[4],
            ],
        };
    }
    Costs {
        draft_ms: if native_head() {
            26.
        } else if native() {
            29.
        } else {
            INITIAL.draft_ms
        },
        ..INITIAL
    }
}
// Warm long-window estimates from the P150a. Use the cheaper native
// width as the initial probe, then judge complete cycles by observed
// emissions. Once plain wins, stop staging draft history until reset.
fn plain_estimate(pos: usize, million: bool) -> f64 {
    let (limit, ms) = if million {
        (1048512., 59.56)
    } else {
        (262080., 44.94)
    };
    30.5 + (ms - 30.5) * (pos as f64 / limit).min(1.)
}

fn hybrid_verify_ms(pos: usize) -> [f64; 2] {
    let blocks = pos as f64 / 65536.;
    let poly = matches!(option_env!("MUSE_BUILD_VERIFY_FINE"), None | Some("" | "poly"));
    if poly {
        [38. + 3.6 * blocks, 42. + 7.1 * blocks]
    } else {
        [39. + 5.8 * blocks, 44. + 11.6 * blocks]
    }
}

fn long_plain(pos: usize, million: bool, draft: f64, observed: Option<f64>) -> bool {
    let verify = if million {
        hybrid_verify_ms(pos)[0]
    } else {
        36. + pos as f64 * 0.00019
    };
    // On cold million-token synthetic prompts the narrow tree emitted
    // only 1.42 tokens/cycle. Prefer Plain there until reset.
    let emissions = if million && pos >= 786432 { 1.5 } else { 2.3 };
    let cycle_per_token = observed.unwrap_or((draft + verify) / emissions);
    pos >= 2048 && cycle_per_token >= plain_estimate(pos, million)
}

#[test]
fn dynamic_plain_before_draft() {
    assert!(!long_plain(512, false, 11., Some(90.)));
    assert!(!long_plain(16384, false, 11., None));
    assert!(long_plain(1048512, true, 11., None));
    assert!(!long_plain(1048512, true, 11., Some(50.)));
    assert!(long_plain(65536, false, 11., Some(45.)));
}
// Compare total time with total emissions. Averaging per-tree ratios
// overweights misses, especially the first tree after a long prefill.
#[derive(Default)]
struct LongCycles {
    ms: f64,
    tokens: f64,
    samples: usize,
}

impl LongCycles {
    fn observe(&mut self, ms: f64, tokens: usize) {
        self.ms = 0.9 * self.ms + ms;
        self.tokens = 0.9 * self.tokens + tokens as f64;
        self.samples += 1;
    }

    fn ms_per_token(&self) -> Option<f64> {
        (self.samples >= 8).then(|| self.ms / self.tokens)
    }
}

#[test]
fn long_policy_waits_for_multiple_trees() {
    let mut rate = LongCycles::default();
    for _ in 0..4 {
        rate.observe(60., 1);
        assert!(rate.ms_per_token().is_none());
        rate.observe(60., 4);
    }
    assert!(rate.ms_per_token().unwrap() < 25.);
    for _ in 0..16 {
        rate.observe(60., 1);
    }
    assert!(rate.ms_per_token().unwrap() > 40.);
}

pub struct Session {
    lookup: Option<crate::ngram::Lookup>,
    cycles: LongCycles,
    plain_until_reset: bool,
    costs: Costs,
    skip: usize,
    losses: usize,
    speed: f64,
    assistant: Assistant,
    options: Options,
    log: Option<BufWriter<File>>,
    ctx: Context,
    active: Option<Tree>,
    proposed: Vec<usize>,
    verify_ms: f64,
    verified: usize,
    commit_ms: f64,
    direct: bool,
    checks: u64,
    divergences: usize,
    visited: Vec<usize>,
    steps: usize,
    hits: usize,
    predicted: f64,
    budgets: [usize; 5],
    draft_ms: f64,
    search_ms: f64,
    target_ms: f64,
    queries: usize,
}
pub struct SessionSnapshot {
    ctx: Context,
    image: crate::checkpoint::Image,
    tail: crate::checkpoint::DraftTail,
}
impl SessionSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.ctx.host_bytes() + self.image.bytes() + self.tail.bytes()
    }
}
impl Session {
    pub fn prepare_continuation(&mut self, c: &mut Card, reused: usize, prompt_len: usize) {
        self.reset_policy();
        assert_eq!(reused, c.pos);
        if prompt_len - reused >= 2048 {
            self.ctx = Context::default();
            self.ctx.pos = prompt_len - 2048;
            c.pending_taps.clear();
        } else {
            assert_eq!(
                self.ctx.pos + self.ctx.resident_rows + c.pending_taps_rows(),
                reused
            );
            Assistant::flush_staged(&mut c.device, &mut self.ctx, &mut c.pending_taps);
            assert_eq!(self.ctx.pos + c.pending_taps_rows(), reused);
        }
    }
    // Run the same seed-only launches as forward before taking a checkpoint.
    // This bounds saved unprojected history to 48 rows on the resident path.
    pub fn seed_history(&mut self, c: &mut Card) {
        if c.pending_taps.is_empty() {
            return;
        }
        if c.pending_taps_rows() > 2048 {
            self.ctx = Context::default();
            self.ctx.pos = c.pos - 2048;
            c.pending_taps
                .drain(..c.pending_taps.len() - 2048 * 5 * crate::safetensors::H);
        }
        if *self
            .ctx
            .on_card
            .get_or_insert_with(|| std::env::var("MUSE_DFLASH_RESIDENT").as_deref() != Ok("0"))
        {
            let consumed = Assistant::seed_history(&mut c.device, &mut self.ctx, &c.pending_taps);
            c.pending_taps.drain(..consumed);
        }
    }
    pub fn snapshot(&mut self, c: &mut Card) -> SessionSnapshot {
        assert!(self.active.is_none());
        assert_eq!(
            self.ctx.pos + self.ctx.resident_rows + c.pending_taps_rows(),
            c.pos
        );
        let mut regions = crate::checkpoint::Regions::default();
        use crate::dflash_resident::{CACHE, PENDING};
        let mut tail = crate::checkpoint::DraftTail::default();
        if self.ctx.on_card == Some(true) {
            let mut rows = self.ctx.pos.min(2048) as u32;
            if native() && !rows.is_multiple_of(64) {
                tail = crate::checkpoint::DraftTail::read(c, self.ctx.pos);
                rows -= rows % 64;
            }
            for bank in 0..8 {
                for layer in 0..5 {
                    let base = CACHE + layer * 1048576;
                    // Token pairs are K0,K1,V0,V1. Skip the unused K1.
                    regions.add(bank, base, rows / 2 * 1024 + rows % 2 * 256);
                    if !rows.is_multiple_of(2) {
                        regions.add(bank, base + rows / 2 * 1024 + 512, 256);
                    }
                }
            }
        }
        if self.ctx.resident_rows > 0 {
            for i in 0..65 {
                regions.add(i % 13 % 8, PENDING + i * 65536, 65536);
            }
        }
        SessionSnapshot {
            ctx: self.ctx.clone(),
            image: regions.read(c),
            tail,
        }
    }
    pub fn restore(&mut self, c: &mut Card, snap: &SessionSnapshot) {
        self.reset();
        self.ctx.clone_from(&snap.ctx);
        snap.image.restore(c);
        snap.tail.restore(c, self.ctx.pos);
        assert_eq!(
            self.ctx.pos + self.ctx.resident_rows + c.pending_taps_rows(),
            c.pos
        );
    }
    pub fn unconsumed(&self, c: &Card) -> usize {
        if self.direct && self.active.is_some() {
            self.ctx.resident_rows - (c.pos - self.ctx.pos)
        } else {
            0
        }
    }
    pub fn finish_turn(&mut self, c: &mut Card) -> bool {
        // visited includes the next proposed child. Only c.pos counts consumed
        // inputs. commit writes PENDING in accepted path order, anchor first.
        let extra = self.unconsumed(c);
        let clean = extra == 0 || (!c.million && c.packed_prefix == 0);
        if extra != 0 {
            self.ctx.resident_rows -= extra;
            self.visited.truncate(self.ctx.resident_rows);
        }
        // Dynamic plain fallback stops capturing taps. Its target is reusable
        // for sampling, but the next draft must use an earlier synced prefix.
        if self.plain_until_reset {
            c.taps = false;
            c.pending_taps.clear();
        }
        self.finish();
        self.proposed.clear();
        self.visited.clear();
        self.plain_until_reset = false;
        self.direct = false;
        clean
    }

    pub fn open(mut options: Options, m: &Model<'_>) -> Self {
        options.apply_guard_policy(
            std::env::var("MUSE_DFLASH_GUARD").as_deref() == Ok("1"),
            std::env::var("MUSE_NGRAM").as_deref() == Ok("1"),
        );
        if options.guard {
            eprintln!("DFlash draft with B=1 correctness guard.");
        } else if let Some(gap) = options.guard_margin {
            eprintln!(
                "Selective B=1 checks below {gap}. Speculative KV can still change greedy output."
            );
        } else {
            eprintln!(
                "Experimental DFlash draft. Direct commits can diverge from B=1. Use --verify-guard for exact greedy output."
            );
        }
        let assistant = Assistant::open(&options.dir, m, true);
        let log = options.log.as_ref().map(|p| {
            let mut w = BufWriter::new(File::create_new(p).expect("create fresh calibration log"));
            writeln!(w, "{HEADER}").unwrap();
            w
        });
        Self {
            lookup: None,
            cycles: LongCycles::default(),
            plain_until_reset: false,
            costs: initial_costs(),
            skip: 0,
            losses: 0,
            speed: 1.,
            assistant,
            options,
            log,
            ctx: Context::default(),
            active: None,
            proposed: vec![],
            verify_ms: 0.,
            verified: 0,
            direct: false,
            checks: 0,
            commit_ms: 0.,
            divergences: 0,
            visited: vec![],
            steps: 0,
            hits: 0,
            predicted: 0.,
            budgets: [0; 5],
            draft_ms: 0.,
            search_ms: 0.,
            target_ms: 0.,
            queries: 0,
        }
    }
    pub fn attach(&mut self, c: &mut Card, m: &Model<'_>) {
        self.assistant.attach(&mut c.device, m);
    }
    pub fn finish(&mut self) {
        if let Some(tree) = self.active.take()
            && let Some(log) = &mut self.log
        {
            tree.log(log, self.steps, &self.visited).unwrap();
            log.flush().unwrap();
        }
    }
    pub fn reset(&mut self) {
        self.finish();
        self.ctx = Context::default();
        self.reset_policy();
    }
    pub fn index_prompt(&mut self, ids: &[usize]) {
        self.lookup = (matches!(self.options.mode, Mode::Expected(7 | 15))
            && std::env::var("MUSE_NGRAM").as_deref() == Ok("1")
            && std::env::var("MUSE_DFLASH_RESIDENT").as_deref() != Ok("0")
            && std::env::var_os("MUSE_TREE_PROFILE").is_none())
            .then(|| crate::ngram::Lookup::new(ids));
    }
    fn reset_policy(&mut self) {
        self.lookup = None;
        self.skip = 0;
        self.losses = 0;
        self.speed = 1.;
        self.costs = initial_costs();
        self.cycles = LongCycles::default();
        self.plain_until_reset = false;
        self.verified = 0;
        self.direct = false;
        self.commit_ms = 0.;
        self.divergences = 0;
        self.verify_ms = 0.;
        self.active = None;
        self.steps = 0;
        self.hits = 0;
        self.predicted = 0.;
        self.budgets = [0; 5];
        self.draft_ms = 0.;
        self.search_ms = 0.;
        self.target_ms = 0.;
        self.queries = 0;
    }
    pub fn stats(&self) -> (&'static str, f64) {
        let name = match self.options.mode {
            Mode::Linear(_) => "linear",
            Mode::Expected(_) => "expected",
            Mode::Chain32 => "chain32",
            Mode::Dynamic => "dynamic",
        };
        (name, self.hits as f64 / self.steps.max(1) as f64)
    }
    pub fn report(&self) {
        if let Some(index) = &self.lookup {
            eprintln!("ngram_hits={}", index.hits);
        }
        let n = self.steps.max(1) as f64;
        eprintln!(
            "commit_ms={:.4}",
            self.commit_ms / self.verified.max(1) as f64
        );
        eprintln!(
            "serial_checks={} parallel_steps={} verify_ms={:.4} guard_mismatches={}",
            self.queries,
            self.verified,
            self.verify_ms / self.verified.max(1) as f64,
            self.divergences
        );
        eprintln!(
            "reference steps={} accepted_drafts_avg={:.4} predicted={:.4} budgets[0,7,15,31,63]={:?} draft_ms={:.3} search_ms={:.3} serial_target_ms/token={:.3}",
            self.steps,
            self.stats().1,
            self.predicted / n,
            self.budgets,
            self.draft_ms / n,
            self.search_ms / n,
            self.target_ms / self.queries.max(1) as f64
        );
    }
    pub fn decode(&mut self, c: &mut Card, m: &Model<'_>, anchor: usize) {
        if let Some(index) = &mut self.lookup {
            index.push(anchor);
        }
        if self.active.is_none() {
            let dynamic_long = self.options.mode == Mode::Dynamic && c.pos >= 2048;
            if dynamic_long
                && long_plain(
                    c.pos,
                    c.million,
                    self.costs.draft_ms + self.costs.search_ms,
                    self.cycles.ms_per_token(),
                )
            {
                self.plain_until_reset = true;
            }
            if self.options.mode == Mode::Dynamic && (self.plain_until_reset || self.skip > 0) {
                crate::perfetto::count("tree_budget", 0.);
                crate::perfetto::count("accepted_drafts", 0.);
                self.skip = self.skip.saturating_sub(1);
                let start = Instant::now();
                let taps = c.taps;
                if self.plain_until_reset {
                    c.taps = false;
                }
                c.decode_step(m, anchor, false);
                c.taps = taps;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                self.costs.verify_ms[0] = 0.8 * self.costs.verify_ms[0] + 0.2 * ms;
                self.target_ms += ms;
                self.queries += 1;
                self.budgets[0] += 1;
                self.steps += 1;
                return;
            }
            let added = self.ctx.resident_rows + c.pending_taps_rows();
            // Standalone CLI and benchmark prefills may start with only the final window.
            if self.ctx.pos == 0 && self.ctx.on_card.is_none() && added == 2048 {
                self.ctx.pos = c.pos - added;
            }
            assert_eq!(self.ctx.pos + added, c.pos);
            let start = Instant::now();
            let proposal = match (&mut self.lookup, self.options.mode) {
                (Some(index), Mode::Expected(b)) => index.propose(b + 1),
                _ => None,
            };
            let costs = self.costs;
            let (tree, draft_ms, search_ms) = if let Some(tree) = proposal {
                let search = start.elapsed().as_secs_f64() * 1000.;
                // A serial guard keeps taps in host memory. On a run of
                // hits the next miss can project them together, without
                // any assistant dispatch here. Bound the backlog to one
                // sliding window. The direct benchmark uses PENDING for
                // commits and must drain it before the verifier runs.
                let seed = Instant::now();
                if self.options.guard {
                    if c.pending_taps_rows() > 2048 {
                        let expired = c.pending_taps_rows() - 2048;
                        c.pending_taps.drain(..expired * 5 * crate::safetensors::H);
                        self.ctx = Context::default();
                        self.ctx.pos = c.pos - 2048;
                    }
                } else {
                    self.seed_history(c);
                    Assistant::flush_staged(&mut c.device, &mut self.ctx, &mut c.pending_taps);
                    Assistant::seed_tail(&mut c.device, &mut self.ctx, &mut c.pending_taps);
                    assert_eq!(self.ctx.pos, c.pos);
                }
                let ms = seed.elapsed().as_secs_f64() * 1000.;
                self.draft_ms += ms;
                self.search_ms += search;
                (tree, ms, search)
            } else {
                let draft = crate::perfetto::timestamp();
                let linear = matches!(self.options.mode, Mode::Linear(_));
                self.ctx.short_head = matches!(self.options.mode, Mode::Linear(7) | Mode::Expected(7))
                    && std::env::var_os("MUSE_TREE_PROFILE").is_none();
                let depth = if self.ctx.short_head { 7 } else { L };
                let d = self.assistant.forward(
                    Some(&mut c.device),
                    m,
                    &mut self.ctx,
                    &c.pending_taps,
                    anchor,
                );
                crate::perfetto::elapsed("dflash_draft", draft);
                c.pending_taps.clear();
                let draft_ms = start.elapsed().as_secs_f64() * 1000.;
                let start = Instant::now();
                let search = crate::perfetto::timestamp();
                let table = self.assistant.limited_table(
                    &d,
                    anchor,
                    self.options.temp.unwrap_or(0.35),
                    depth,
                    linear,
                );
                let mut pool = beam_depth(anchor, &d.ids, &table, linear, depth);
                if self.options.mode == Mode::Chain32 {
                    pool.chain_first(beam_search(anchor, &d.ids, &table, true));
                } else if matches!(self.options.mode, Mode::Dynamic | Mode::Expected(31 | 63)) {
                    pool.preserve_chain(beam_search(anchor, &d.ids, &table, true));
                }
                if self.options.calibrate {
                    pool.calibrate();
                }
                crate::perfetto::elapsed("beam_search", search);
                let search_ms = start.elapsed().as_secs_f64() * 1000.;
                self.draft_ms += draft_ms;
                self.search_ms += search_ms;
                // Step zero also seeds the prompt history.
                if self.steps != 0 {
                    self.costs.draft_ms = 0.8 * self.costs.draft_ms + 0.2 * draft_ms;
                }
                self.costs.search_ms = 0.8 * self.costs.search_ms + 0.2 * search_ms;
                if dynamic_long && c.million && self.verified == 0 {
                    self.costs.verify_ms[1..=2].copy_from_slice(&hybrid_verify_ms(c.pos));
                }
                let costs = self.costs;
                if self.steps == 0 && !linear && std::env::var_os("MUSE_TREE_PROFILE").is_some() {
                    for n in [8, 16, 32, 64].repeat(3) {
                        let sample = Tree(pool.0[..n].to_vec());
                        let t = Instant::now();
                        let result = verify_tree(c, m, &sample).0;
                        let ms = t.elapsed().as_secs_f64() * 1000.;
                        eprintln!(
                            "verify N={n} ms={ms:.4} root={} acceptance={:?}",
                            result[0],
                            sample.accept_tree(&result)
                        );
                    }
                }
                let fast_dynamic =
                    self.options.mode == Mode::Dynamic && fast_native() && c.tree_format() != 2;
                let hybrid_dynamic = c.million && fast_native() && self.options.mode == Mode::Dynamic;
                let mode = if dynamic_long || hybrid_dynamic {
                    Mode::Expected(if self.verified == 0 {
                        7
                    } else {
                        let gain = |idx: usize| {
                            (1. + pool.expected(BUDGETS[idx]))
                                / (costs.draft_ms + costs.search_ms + costs.verify_ms[idx])
                        };
                        if gain(2) > gain(1) { 15 } else { 7 }
                    })
                } else if fast_dynamic {
                    Mode::Expected(pool.choose_fast(costs))
                } else {
                    self.options.mode
                };
                let mut tree = build_tree_expected(pool, mode, costs);
                if !dynamic_long && !fast_dynamic && self.options.mode == Mode::Dynamic {
                    if self.speed < 0.75 {
                        tree.0.truncate(1);
                        self.speed = 1.;
                    }
                    if tree.0.len() == 1 {
                        self.losses = (self.losses + 1).min(4);
                        self.skip = 8 << self.losses;
                    } else {
                        self.losses = 0;
                    }
                }
                (tree, draft_ms, search_ms)
            };
            let b = tree.0.len() - 1;
            crate::perfetto::count("tree_budget", b as f64);
            let previous = (self.verify_ms, self.commit_ms);
            self.proposed.clear();
            self.direct = false;
            if b > 0 && std::env::var_os("MUSE_DFLASH_SERIAL").is_none() {
                let start = Instant::now();
                let (predictions, margins) = verify_tree(c, m, &tree);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                self.verify_ms += ms;
                let idx = BUDGETS.iter().position(|&v| v == b).unwrap();
                self.costs.verify_ms[idx] = 0.8 * costs.verify_ms[idx] + 0.2 * ms;
                self.verified += 1;
                let (mut path, mut bonus) = tree.accept_tree(&predictions);
                if std::env::var_os("MUSE_GAP_LOG").is_some() {
                    for (i, &node) in path.iter().enumerate() {
                        eprintln!("gap pos={} value={}", c.pos + i, margins[node]);
                    }
                }
                self.checks = 0;
                let mut count = path.len().min(c.limit() - c.pos);
                if !self.options.guard
                    && let Some(threshold) = self.options.guard_margin
                {
                    self.checks = check_mask(&path[..count], &margins, threshold);
                    // Packed appends rebase exponents for the entire group.
                    // Don't write speculative future rows across a check.
                    if self.checks != 0 && !c.uses_fp32_decode(c.pos + count) {
                        count = count.min(self.checks.trailing_zeros() as usize + 1);
                    }
                }
                if path.len() > count {
                    path.truncate(count);
                    bonus = predictions[*path.last().unwrap()];
                }
                self.speed = 0.7 * self.speed
                    + 0.3 * path.len() as f64 * costs.verify_ms[0]
                        / (costs.draft_ms + search_ms + ms);
                if !self.options.guard {
                    let start = Instant::now();
                    let mut indices = [0u8; 64];
                    for (dst, &node) in indices.as_chunks_mut::<4>().0.iter_mut().zip(&path) {
                        *dst = (node as u32).to_le_bytes();
                    }
                    let upload = crate::perfetto::timestamp();
                    unsafe {
                        c.device
                            .write_memory(Memory::Gddr(0), META_TREE as usize, &indices)
                            .unwrap();
                    }
                    crate::perfetto::elapsed("pcie_upload", upload);
                    let format = c.tree_format();
                    let arg = c.pos as u32 | (path.len() as u32) << 20 | format << 28;
                    if format != 0 {
                        c.packed_prefix = c.pos + path.len();
                    }
                    crate::perfetto::launch(
                        &mut c.device,
                        "tree_commit",
                        |d| crate::kernels::tree_commit(d, &[arg; 120]).unwrap(),
                        |d| crate::kernels::tree_commit_trace(d, &[arg; 120]).unwrap(),
                    );
                    self.ctx.resident_rows = path.len();
                    self.direct = true;
                    self.commit_ms += start.elapsed().as_secs_f64() * 1000.;
                }
                if dynamic_long {
                    let warm_draft = if self.steps == 0 {
                        costs.draft_ms
                    } else {
                        draft_ms
                    };
                    self.cycles.observe(
                        warm_draft + search_ms + ms + self.commit_ms - previous.1,
                        path.len(),
                    );
                }
                self.proposed
                    .extend(path.into_iter().skip(1).map(|i| tree.0[i].token));
                self.proposed.push(bonus);
            }
            if std::env::var_os("MUSE_DFLASH_STEP_TIMES").is_some() {
                eprintln!(
                    "tree_step={} pos={} draft_ms={draft_ms:.4} search_ms={search_ms:.4} budget={b} verify_ms={:.4} commit_ms={:.4}",
                    self.steps,
                    c.pos,
                    self.verify_ms - previous.0,
                    self.commit_ms - previous.1
                );
            }
            self.predicted += tree.expected(b);
            self.budgets[BUDGETS.iter().position(|x| *x == b).unwrap()] += 1;
            self.visited.clear();
            self.visited.push(0);
            crate::perfetto::count("accepted_drafts", 0.);
            self.steps += 1;
            self.active = Some(tree);
        }
        let tree = self.active.as_ref().unwrap();
        let current = *self.visited.last().unwrap();
        assert_eq!(tree.0[current].token, anchor);
        let start = Instant::now();
        let check = self.direct && self.checks & (1 << (self.visited.len() - 1)) != 0;
        if check && c.packed_prefix != 0 {
            c.packed_prefix = c.pos;
        }
        if self.direct && !check {
            c.token = Some(self.proposed[self.visited.len() - 1]);
            c.pos += 1;
        } else {
            let taps = c.taps;
            if check {
                c.taps = false;
            }
            c.decode_step(m, anchor, false);
            c.taps = taps;
            // FP32 serial decode replaced this row. Repack from
            // that history before another packed verifier reads it.
            if check && c.uses_fp32_decode(c.pos) {
                c.packed_prefix = 0;
            }
            self.target_ms += start.elapsed().as_secs_f64() * 1000.;
            self.queries += 1;
        }
        let next_id = c.token.unwrap();
        let agrees = self.proposed.is_empty() || self.proposed[self.visited.len() - 1] == next_id;
        if !agrees {
            if check {
                // Discard suffix taps along with the unvisited KV rows.
                self.ctx.resident_rows = self.visited.len();
            }
            self.divergences += 1;
        }
        if agrees
            && (!self.direct || self.visited.len() < self.proposed.len())
            && let Some(next) = tree.child(current, next_id)
        {
            self.hits += 1;
            self.visited.push(next);
            crate::perfetto::count("accepted_drafts", (self.visited.len() - 1) as f64);
        } else {
            if let Some(index) = &mut self.lookup {
                index.feedback(self.visited.len() - 1);
            }
            self.finish();
        }
    }
}

use crate::{
    dflash_projection::*,
    hw_nvfp4::{pack_hw_nvfp4, scale_table, transpose_decode},
    nvfp4::Matrix,
    schedule,
};
use tt_bare::{Device, Memory, matrix::Tile};
include!("draft_layout.rs.in");
const PANEL: usize = 18432;
fn env_enabled(raw: Option<&str>, default: bool) -> bool {
    match raw {
        None => default,
        Some("0" | "false" | "off") => false,
        Some(_) => true,
    }
}
pub(crate) fn draft_head_mode(raw: Option<&str>) -> &'static str {
    match raw {
        None | Some("bfp4") => "bfp4",
        Some("bfp8") => "bfp8",
        Some("host" | "fp32" | "0" | "off") => "host",
        Some(_) => panic!("MUSE_DFLASH_HEAD must be bfp4, bfp8, or host"),
    }
}
pub(crate) fn native() -> bool {
    env_enabled(std::env::var("MUSE_DFLASH_NATIVE").ok().as_deref(), true)
        && env_enabled(std::env::var("MUSE_DFLASH_RESIDENT").ok().as_deref(), true)
}
pub(crate) fn native_head() -> bool {
    native()
        && matches!(
            draft_head_mode(std::env::var("MUSE_DFLASH_HEAD").ok().as_deref()),
            "bfp4" | "bfp8"
        )
}
fn body8() -> bool {
    native() && cfg!(muse_draft_body8)
}
fn fc8() -> bool {
    !body8() && native() && std::env::var("MUSE_DFLASH_FC").as_deref() == Ok("bfp8")
}
fn head8() -> bool {
    native() && draft_head_mode(std::env::var("MUSE_DFLASH_HEAD").ok().as_deref()) == "bfp8"
}
pub fn runtime_summary(mode: Mode) -> String {
    let tree = match mode {
        Mode::Dynamic => "dynamic".to_string(),
        Mode::Expected(b) => format!("expected({b})"),
        Mode::Linear(b) => format!("linear({b})"),
        Mode::Chain32 => "chain32".to_string(),
    };
    let draft = if native() {
        format!(
            "native-{}",
            draft_head_mode(std::env::var("MUSE_DFLASH_HEAD").ok().as_deref())
        )
    } else {
        "host".to_string()
    };
    let packed = env_enabled(std::env::var("MUSE_VERIFY_PACKED").ok().as_deref(), true)
        && !env_enabled(std::env::var("MUSE_VERIFY_LEGACY").ok().as_deref(), false);
    let share = env_enabled(std::env::var("MUSE_SHARE_KV").ok().as_deref(), true);
    format!(
        "{tree}/{draft}{}{}",
        if packed { "/packed" } else { "" },
        if share { "/share-kv" } else { "" }
    )
}

#[test]
fn dflash_runtime_defaults_are_optimal_and_opt_out_works() {
    assert!(env_enabled(None, true));
    assert!(env_enabled(Some("1"), true));
    assert!(!env_enabled(Some("0"), true));
    assert!(!env_enabled(Some("off"), true));
    assert!(!env_enabled(Some("false"), true));
    assert!(!env_enabled(None, false));
    assert!(env_enabled(Some("1"), false));
    assert_eq!(draft_head_mode(None), "bfp4");
    assert_eq!(draft_head_mode(Some("bfp4")), "bfp4");
    assert_eq!(draft_head_mode(Some("bfp8")), "bfp8");
    assert_eq!(draft_head_mode(Some("host")), "host");
    assert_eq!(draft_head_mode(Some("fp32")), "host");
    assert_eq!(draft_head_mode(Some("0")), "host");
}
pub(crate) fn draft_flags() -> u32 {
    (native() as u32) << 29 | (fc8() as u32) << 28
}
// In units of 2^(e-129), the largest unscaled E4M3 x FP4 product is
// in [4,7.5] for a nonzero group. A coarser grid cannot improve nearest
// rounding. Two halvings would clip that maximum to 1.75, costing at
// least 2.25^2 compared with at most 16 * 0.5^2 for the original grid.
fn mse_exp(x: &[f32; 16], e: u8) -> u8 {
    if e == 1 {
        return e;
    }
    let scale = f32::from_bits((256 - u32::from(e)) << 23);
    let mut delta = [0.; 4];
    let mut wider = [0.; 4];
    for group in x.as_chunks::<4>().0 {
        for i in 0..4 {
            let a = group[i].abs() * scale;
            // Add at unit (half-unit) spacing for vectorizable ties-to-even.
            let whole = (a + 8_388_608.) - 8_388_608.;
            let half = (a + 4_194_304.) - 4_194_304.;
            // BF16 convolutions can exceed 7.5 and favor the next grid.
            let double = (a + 16_777_216.) - 16_777_216.;
            let wide = a - double;
            let coarse = a - if whole > 7. { 7. } else { whole };
            let fine = a - if half > 3.5 { 3.5 } else { half };
            delta[i] += fine * fine - coarse * coarse;
            wider[i] += wide * wide - coarse * coarse;
        }
    }
    let narrow = delta.iter().sum::<f32>();
    if wider.iter().sum::<f32>() < narrow.min(0.) {
        e + 1
    } else {
        e - u8::from(narrow < 0.)
    }
}

// A product is either zero or at least 2^-10. Thus e=1 denotes
// an all-zero group. At 2^23, one ULP is exactly one magnitude code.
fn pack_group(x: &[f32; 16], e: u8, dst: &mut [u8]) {
    if e == 1 {
        dst.fill(0);
        return;
    }
    let scale = f32::from_bits((256 - u32::from(e)) << 23);
    let q = x.map(|v| {
        let mag = ((v.abs() * scale + 8_388_608.).to_bits() - 8_388_608f32.to_bits()).min(7);
        if mag == 0 {
            0
        } else {
            (mag | ((v.to_bits() >> 28) & 8)) as u8
        }
    });
    for (out, pair) in dst.iter_mut().zip(q.as_chunks::<2>().0) {
        *out = pair[0] | (pair[1] << 4);
    }
}

#[test]
fn native_mse_rounding() {
    let mut rng = 0x55aa_1234u32;
    let lut = crate::nvfp4::lut();
    let mut lowered = 0;
    for i in 0..100_000 {
        let x = std::array::from_fn(|j| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = lut[if i < 2032 {
                i
            } else {
                (rng >> 12) as usize % 2032
            }];
            if i < 2032 && j > 0 { 0. } else { v }
        });
        let e = x
            .iter()
            .map(|x| (x.to_bits() >> 23) as u8)
            .max()
            .unwrap()
            .max(1);
        let chosen = mse_exp(&x, e);
        lowered += usize::from(chosen < e);
        let mut bytes = [0; 8];
        pack_group(&x, chosen, &mut bytes);
        for (j, &v) in x.iter().enumerate() {
            assert_eq!(
                (bytes[j / 2] >> (4 * (j % 2))) & 15,
                crate::kv_bfp4::quant(v, u32::from(chosen))
            );
        }
        let error = |exp: u8| {
            let unit = 2f64.powi(i32::from(exp) - 129);
            x.iter()
                .map(|v| {
                    let a = f64::from(v.abs());
                    (a - (a / unit).round_ties_even().min(7.) * unit).powi(2)
                })
                .sum::<f64>()
        };
        for candidate in e.saturating_sub(3).max(1)..=e + 1 {
            assert!(
                error(chosen) <= error(candidate) + 1e-12,
                "{chosen} {candidate} {x:?}"
            );
        }
    }
    assert!(lowered > 0);
}

// One 512 x 64 RHS. All exponents precede the payload. A shared
// exponent spans sixteen output channels at the same K coordinate.
fn pack_rhs(dst: &mut [u8], mse: bool, value: impl Fn(usize, usize) -> f32) {
    let (exp, payload) = dst.split_at_mut(2048);
    for (i, e) in exp.iter_mut().enumerate() {
        let k = i / 64 * 16 + i % 16;
        let row = i / 16 % 4 * 16;
        let x: [f32; 16] = std::array::from_fn(|j| value(row + j, k));
        *e = x
            .iter()
            .map(|v| (v.to_bits() >> 23) as u8)
            .max()
            .unwrap()
            .max(1);
        if payload.len() == 32768 {
            // NVFP4 x E4M3 products are exactly representable in f32.
            let scale = f32::from_bits((260 - u32::from((*e).max(6))) << 23);
            for (o, v) in payload[i * 16..i * 16 + 16].iter_mut().zip(x) {
                let mag = (v.abs() * scale).round_ties_even().min(127.) as u8;
                *o = if mag == 0 {
                    0
                } else {
                    mag | ((v.to_bits() >> 24) as u8 & 128)
                };
            }
            continue;
        }
        if mse && *e >= 3 {
            *e = mse_exp(&x, *e);
            pack_group(&x, *e, &mut payload[i * 8..i * 8 + 8]);
            continue;
        }
        for (o, pair) in payload[i * 8..i * 8 + 8]
            .iter_mut()
            .zip(x.as_chunks::<2>().0)
        {
            *o = crate::kv_bfp4::quant(pair[0], *e as u32)
                | crate::kv_bfp4::quant(pair[1], *e as u32) << 4;
        }
    }
}
const _: () = {
    assert!(CONV + 38 * 13 * 65536 <= draft_head(1).1);
    assert!(BASE == schedule::DRAFT_BASE);
    assert!(BASE + 395 * 13 * schedule::PANEL8 <= schedule::KV_1M);
    assert!(schedule::KV_1M + schedule::BANK_1M <= crate::dflash_projection::FC8);
    assert!(crate::dflash_projection::CONV8 + 33 * 13 * schedule::PANEL8 <= 0xa0c00000);
    assert!(0x400000 + 1781 * schedule::PANEL8 <= 67108864);
    assert!(CONV + 38 * 13 * 18432 <= schedule::DRAFT_HIGH);
    assert!(schedule::DRAFT_HIGH + (845u32 * 8).div_ceil(7) * schedule::PANEL8 <= draft_head(1).1);
    assert!(
        schedule::DRAFT_HIGH + (395u32 * 13 * 8).div_ceil(7) * schedule::PANEL8
            <= crate::verify_tree::TREE_OUT
    );
    assert!(HEAD == schedule::BASE + 52 * schedule::LAYER_BYTES);
    assert!(HEAD + 395 * 13 * 18432 <= BASE);
    assert!(BASE + PANELS * 18432 <= schedule::KV_1M);
    assert!(schedule::KV_1M + schedule::BANK_1M <= schedule::PACKED);
    assert!(schedule::ACTIVATIONS + 26 * 65536 <= draft_head(0).1);
    assert!(draft_head(0).1 + schedule::DRAFT_SHARD <= 4_000_000_000);
    assert!(schedule::PACKED + schedule::PACKED_BANK_BYTES <= schedule::RING);
    assert!(schedule::TRACE + 5 * 512 * schedule::HIDDEN <= X);
    assert!(X + 13 * 65536 <= Y && Y + 395 * 16384 <= schedule::COMPACT);
};

pub(crate) struct Projection {
    cols: usize,
    rows: usize,
    pub(crate) scale: f32,
    start: u32,
    pub(crate) normal: bool,
}
impl Projection {
    pub fn head(m: Matrix<'_>) -> Self {
        Self {
            cols: m.cols,
            rows: m.rows(),
            scale: m.global,
            start: 1 << 31,
            normal: !m.scales.iter().any(|s| matches!(s & 127, 1..=7)),
        }
    }
    pub fn pack(m: Matrix<'_>, banks: &mut [Vec<u8>; 8]) -> Self {
        let mut p = Self::head(m);
        p.start = (banks[0].len() / PANEL) as u32;
        let native = native();
        assert!(
            !(fc8() && head8()),
            "select at most one BFP8 sensitivity probe"
        );
        let high = body8() && m.rows() != 202048
            || fc8() && m.cols == 33280
            || head8() && m.rows() == 202048;
        let bytes = if high {
            schedule::PANEL8 as usize
        } else {
            PANEL
        };
        let mse = std::env::var("MUSE_DFLASH_BFP4_MSE").as_deref() == Ok("1");
        let groups = m.rows().div_ceil(512);
        let lut = &crate::nvfp4::lut();
        let width = m.cols.min(6656);
        assert!(m.cols.is_multiple_of(width));
        std::thread::scope(|scope| {
            for (bank, buf) in banks.iter_mut().enumerate() {
                scope.spawn(move || {
                    let offset = buf.len();
                    buf.resize(offset + groups * (m.cols / 512) * bytes, 0);
                    for (i, page) in buf[offset..].chunks_exact_mut(bytes).enumerate() {
                        let g = i / (width / 512);
                        let row = (g % groups * 8 + bank) * 64;
                        let col = g / groups * width + i * 512 % width;
                        if native {
                            if row < m.rows() {
                                pack_rhs(page, mse, |j, k| {
                                    let idx = (row + j) * m.cols + col + k;
                                    let code = m.data[idx / 2] >> (4 * (idx & 1)) & 15;
                                    lut[m.scales[idx / 16] as usize * 16 + code as usize]
                                });
                            }
                        } else {
                            pack_hw_nvfp4(m, row, col, page);
                            transpose_decode(page);
                        }
                    }
                });
            }
        });
        p
    }
    pub fn apply(&self, d: &mut Device, x: &[f32], resident: usize) -> Vec<f32> {
        let n = if resident == 0 {
            x.len() / self.cols
        } else {
            assert!(
                x.is_empty()
                    && resident <= 16
                    && (self.start == 1 << 31 || self.cols == 5 * 6656 && self.start == 0)
            );
            resident
        };
        let mut result = if self.start == 1 << 31 {
            vec![]
        } else {
            vec![0.; n * self.rows]
        };
        let width = self.cols.min(6656);
        let groups = self.rows.div_ceil(512);
        let mut input = vec![0u8; if resident == 0 { 65536 } else { 0 }];
        // The fused head only downloads its winners. Avoid allocating
        // 395 dense output pages on every resident draft.
        let mut buf = vec![0; if self.start == 1 << 31 { 0 } else { groups * 16384 }];
        for batch in (0..n).step_by(64) {
            let b = (n - batch).min(64);
            for part in 0..self.cols / width {
                for page in 0..if resident == 0 { width / 512 } else { 0 } {
                    for j in 0..b {
                        let offset = (batch + j) * self.cols + part * width + page * 512;
                        for (i, v) in x[offset..offset + 512].iter().enumerate() {
                            let dst = (i / 16 * 1024 + j * 16 + i % 16) * 2;
                            let u = v.to_bits();
                            input[dst..dst + 2].copy_from_slice(
                                &(((u + 32767 + ((u >> 16) & 1)) >> 16) as u16).to_le_bytes(),
                            );
                        }
                    }
                    unsafe {
                        d.write_memory(Memory::Gddr(page % 8), X as usize + page * 65536, &input)
                            .unwrap();
                    }
                }
                let arg = (self.start + (part * groups * (width / 512)) as u32)
                    | ((width / 512) as u32) << 14
                    | (groups as u32) << 20
                    | (self.normal as u32) << 29
                    | ((resident != 0 && self.start == 0) as u32) << 30;
                let fused = self.start == 1 << 31
                    && (native() || std::env::var("MUSE_DFLASH_FUSED_HEAD").as_deref() == Ok("1"));
                if fused {
                    let mode = if head8() {
                        4
                    } else if native_head() {
                        0
                    } else if native() {
                        1
                    } else {
                        2
                    };
                    let mode = mode | if n == 7 { 8 } else { 0 };
                    crate::perfetto::launch(
                        d,
                        "lm_head_topk",
                        |d| crate::kernels::dflash_head_topk(d, &[mode; 120]).unwrap(),
                        |d| crate::kernels::dflash_head_topk_trace(d, &[mode; 120]).unwrap(),
                    );
                } else if self.start != 1 << 31 {
                    dflash_draft(d, &[arg; 120]).unwrap();
                } else {
                    crate::perfetto::launch(
                        d,
                        "lm_head",
                        |d| dflash_draft(d, &[arg; 120]).unwrap(),
                        |d| crate::kernels::lm_head_trace(d, &[arg; 120]).unwrap(),
                    );
                }
                if self.start == 1 << 31 {
                    assert!(matches!(n, 7 | 15));
                    if !fused {
                        crate::perfetto::launch(
                            d,
                            "topk",
                            |d| draft_topk(d, &[0; 120]).unwrap(),
                            |d| crate::kernels::topk_trace(d, &[0; 120]).unwrap(),
                        );
                        crate::perfetto::launch(
                            d,
                            "topk",
                            |d| draft_topk(d, &[1; 120]).unwrap(),
                            |d| crate::kernels::topk_trace(d, &[1; 120]).unwrap(),
                        );
                    }
                    let download = crate::perfetto::timestamp();
                    let mut winners = [0u8; 1920];
                    unsafe {
                        d.read_memory(Memory::Gddr(0), 0xd6008000, &mut winners[..n * 128])
                            .unwrap();
                    }

                    crate::perfetto::elapsed("pcie_download", download);
                    for pair in winners[..n * 128].as_chunks::<8>().0 {
                        let key = u32::from_le_bytes(pair[..4].try_into().unwrap());
                        let id = u32::from_le_bytes(pair[4..].try_into().unwrap()) as usize;
                        let bits = if key >> 31 == 0 {
                            !key
                        } else {
                            key ^ 0x80000000
                        };
                        let score = f32::from_bits(bits) * self.scale;
                        assert!(
                            score.is_finite() && id < 202048,
                            "invalid draft candidate {id} {bits:x}"
                        );
                        result.extend([id as f32, score]);
                    }
                    return result;
                }
                let mut dma = d.prepare_host_dma(0, 1 << 20).unwrap();
                for bank in 0..8 {
                    let count = (self.rows / 64 + 7 - bank) / 8;
                    let len = ((count - 1) * 8 + b.div_ceil(8)) * 2048;
                    unsafe {
                        dma.download_into(
                            tt_bare::dataflow::Dram::new(bank as u32, Y, len as u32).unwrap(),
                            &mut buf[..len],
                            tt_bare::dataflow::Noc::Zero,
                        )
                        .unwrap();
                    }
                    for (g, page) in buf[..count * 16384]
                        .as_chunks::<16384>()
                        .0
                        .iter()
                        .enumerate()
                    {
                        let words = page.as_chunks::<4>().0;
                        for j in 0..b {
                            let start = (batch + j) * self.rows + (g * 8 + bank) * 64;
                            for (r, y) in result[start..start + 64].iter_mut().enumerate() {
                                *y += f32::from_le_bytes(
                                    words[Tile::output_index(j as u32, r as u32)],
                                ) * self.scale;
                            }
                        }
                    }
                }
            }
        }
        result
    }
}
pub(crate) fn prepare(d: &mut Device, banks: &mut [Vec<u8>; 8], convs: &mut [Vec<u8>; 8]) {
    if banks[0].is_empty() {
        return;
    }
    for (bank, data) in convs.iter_mut().enumerate() {
        let addr = if body8() {
            crate::dflash_projection::CONV8
        } else {
            conv_base(bank as u32)
        };
        for (i, chunk) in data.chunks(1 << 20).enumerate() {
            unsafe {
                d.write_memory(
                    Memory::Gddr(bank),
                    addr as usize + (i << 20),
                    chunk,
                )
                .unwrap();
            }
        }
        *data = vec![];
    }
    // Keep the first 4 MiB of each global FP32 allocation for short
    // history (16K tokens, well above the 1024-token crossover). The
    // final five tails are also above the entire million-token pool.
    if body8() {
        let bytes = schedule::PANEL8 as usize;
        for (bank, data) in banks.iter_mut().enumerate() {
            for layer in 0..6 {
                let (start, count, addr) = if layer == 0 {
                    (0, 845, crate::dflash_projection::FC8)
                } else {
                    (
                        845 + (layer - 1) * 1781,
                        1781,
                        schedule::cache_base(31 + layer as u32 * 4) + 0x400000,
                    )
                };
                for (j, chunk) in data[start * bytes..(start + count) * bytes]
                    .chunks(1 << 20)
                    .enumerate()
                {
                    unsafe {
                        d.write_memory(Memory::Gddr(bank), addr as usize + (j << 20), chunk)
                            .unwrap();
                    }
                }
            }
            data.drain(..PANELS as usize * bytes);
            if head8() {
                assert_eq!(data.len(), 395 * 13 * bytes);
                for (j, chunk) in data.chunks(1 << 20).enumerate() {
                    unsafe {
                        d.write_memory(Memory::Gddr(bank), BASE as usize + (j << 20), chunk).unwrap();
                    }
                }
                *data = Vec::new();
            }
        }
    }
    // A single sensitivity probe in a BFP4 build uses the seven non-trace banks.
    // Stream one physical bank at a time, retaining no duplicate in VRAM.
    if fc8() || head8() && !body8() {
        let pages = if fc8() { 845 } else { 395 * 13 };
        let bytes = schedule::PANEL8 as usize;
        let offset = if fc8() {
            0
        } else {
            PANELS as usize * PANEL
        };
        for b in 0..7 {
            let mut buf = Vec::with_capacity((pages * 8usize).div_ceil(7) * bytes);
            for i in (b..pages * 8).step_by(7) {
                let p = offset + i / 8 * bytes;
                buf.extend_from_slice(&banks[i % 8][p..p + bytes]);
            }
            for (j, c) in buf.chunks(1 << 20).enumerate() {
                unsafe {
                    d.write_memory(
                        Memory::Gddr(b + 1),
                        schedule::DRAFT_HIGH as usize + (j << 20),
                        c,
                    )
                    .unwrap();
                }
            }
        }
        for data in banks.iter_mut() {
            data.drain(offset..offset + pages * bytes);
        }
    }
    let skip = if body8() {
        PANELS as usize * PANEL
    } else if fc8() {
        845 * PANEL
    } else {
        0
    };
    for (bank, data) in banks.iter_mut().enumerate() {
        if data.is_empty() {
            continue;
        }
        if native_head() && !head8() {
            let head = data.split_off(PANELS as usize * PANEL - skip);
            assert_eq!(head.len(), 395 * 13 * PANEL);
            for (i, chunk) in head.chunks(1 << 20).enumerate() {
                unsafe {
                    d.write_memory(
                        Memory::Gddr(draft_head(bank as u32).0 as usize),
                        draft_head(bank as u32).1 as usize + (i << 20),
                        chunk,
                    )
                    .unwrap();
                }
            }
        }
        assert_eq!(data.len() + skip, PANELS as usize * PANEL);
        for (i, chunk) in data.chunks(1 << 20).enumerate() {
            unsafe {
                d.write_memory(Memory::Gddr(bank), BASE as usize + skip + (i << 20), chunk)
                    .unwrap();
            }
        }
        *data = vec![];
    }
    for t in 0..120 {
        unsafe {
            d.write_memory(Memory::L1(t), 0x1b000, &[0; 1152]).unwrap();
            d.write_memory(Memory::L1(t), 0x1ea00, &scale_table())
                .unwrap();
        }
    }
}

// One sorted list per position and worker, then one worker per position.
// Two launches provide a grid barrier between producers and reducers.
#[tt_bare::kernel]
pub fn draft_topk(tile: u32, hart: u32, merge: u32) -> u32 {
    if hart != 0 || (merge != 0 && tile >= 15) {
        return 0;
    }
    let local = |a, n| tt::Local::new(a, n).unwrap();
    let dram = |b, a, n| tt::Dram::new(b, a, n).unwrap();
    let partial = 0xd6000000;
    unsafe {
        let data = core::slice::from_raw_parts_mut(0x30000 as *mut u32, 15 * 32);
        data.fill(0);
        let page = |index: usize| (0x20000 as *const u32).add(index).read_volatile();
        let mut insert = |row: usize, key: u32, id: u32| {
            let list = &mut data[row * 32..][..32];
            if key < list[30] || (key == list[30] && id >= list[31]) {
                return;
            }
            let mut i = 30;
            while i > 0 && (key > list[i - 2] || (key == list[i - 2] && id < list[i - 1])) {
                list[i] = list[i - 2];
                list[i + 1] = list[i - 1];
                i -= 2;
            }
            list[i] = key;
            list[i + 1] = id;
        };
        tt::transfers_on(tile, tt::Noc::Zero, |q| {
            if merge == 0 {
                let mut g = tile;
                while g < 3157 {
                    let e = q
                        .read(
                            tt::Noc::Zero,
                            dram(g % 8, 0xd5400000 + g / 8 * 16384, 4096),
                            local(0x20000, 4096),
                        )
                        .unwrap();
                    q.wait(e).unwrap();
                    for row in 0..15 {
                        for col in 0..64 {
                            let x = page(row / 8 * 512 + col / 16 * 128 + row % 8 * 16 + col % 16);
                            let key = if x >> 31 != 0 { !x } else { x ^ 0x80000000 };
                            insert(row, key, g * 64 + col as u32);
                        }
                    }
                    g += 120;
                }
            } else {
                for b in 0..8 {
                    let e = q
                        .read(
                            tt::Noc::Zero,
                            dram(b, partial + tile * 1920, 1920),
                            local(0x20000, 1920),
                        )
                        .unwrap();
                    q.wait(e).unwrap();
                    for i in 0..240 {
                        insert(0, page(2 * i), page(2 * i + 1));
                    }
                }
            }
        });
        tt::transfers_on(tile, tt::Noc::One, |q| {
            for row in 0..if merge == 0 { 15 } else { 1 } {
                let dst = if merge == 0 {
                    dram(tile % 8, partial + row * 1920 + tile / 8 * 128, 128)
                } else {
                    dram(0, partial + 32768 + tile * 128, 128)
                };
                let e = q
                    .write(tt::Noc::One, local(0x30000 + row * 128, 128), dst)
                    .unwrap();
                q.wait(e).unwrap();
            }
        });
    }
    tile
}

pub(crate) fn pack_conv(banks: &mut [Vec<u8>; 8], id: usize, w: &[f32]) {
    let mse = std::env::var("MUSE_DFLASH_BFP4_MSE").as_deref() == Ok("1");
    for t in 0..if id == 10 { 4 } else { 26 } {
        let g = id * 26 + t;
        let (index, group) = conv_strip(g as u32, native());
        let bank = &mut banks[index as usize];
        if native() {
            let bytes = if body8() { schedule::PANEL8 as usize } else { PANEL };
            assert_eq!(bank.len(), group as usize * 13 * bytes);
            for p in 0..13 {
                let start = bank.len();
                bank.resize(start + bytes, 0);
                pack_rhs(&mut bank[start..], mse, |j, k| {
                    w[(t * 64 + j) * 6656 + p * 512 + k]
                });
            }
            continue;
        }
        assert_eq!(bank.len(), g / 7 * 13 * 65536);
        let start = bank.len();
        bank.resize(start + 13 * 65536, 0);
        for j in 0..64 {
            for i in 0..6656 {
                let index = start + 2 * (i / 16 * 1024 + j / 16 * 256 + i % 16 * 16 + j % 16);
                bank[index..index + 2]
                    .copy_from_slice(&w[(t * 64 + j) * 6656 + i].to_le_bytes()[2..]);
            }
        }
    }
}
pub(crate) fn conv_apply(d: &mut Device, id: u32, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), 16 * 6656);
    let mut input = [0; 65536];
    for page in 0..13 {
        for j in 0..16 {
            let off = j * 6656 + page * 512;
            for (i, v) in x[off..off + 512].iter().enumerate() {
                let dst = (i / 16 * 1024 + j * 16 + i % 16) * 2;
                let u = v.to_bits();
                input[dst..dst + 2]
                    .copy_from_slice(&(((u + 32767 + ((u >> 16) & 1)) >> 16) as u16).to_le_bytes());
            }
        }
        unsafe {
            d.write_memory(Memory::Gddr(page % 8), X as usize + page * 65536, &input)
                .unwrap();
        }
    }
    dflash_conv(d, &[id; 120]).unwrap();
    let mut buf = vec![0; 26 * 4096];
    let mut dma = d.prepare_host_dma(0, 1 << 20).unwrap();
    unsafe {
        dma.download_into(
            tt_bare::dataflow::Dram::new(0, Y, 26 * 4096).unwrap(),
            &mut buf,
            tt_bare::dataflow::Noc::Zero,
        )
        .unwrap();
    }
    let mut out = vec![0.; 16 * 1664];
    for (i, y) in out.iter_mut().enumerate() {
        let off =
            (i % 1664 / 64 * 1024 + Tile::output_index((i / 1664) as u32, (i % 64) as u32)) * 4;
        *y = f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    }
    out
}

use crate::verify_tree::{META_TREE, TREE_KV, TREE_OUT, TREE_TAPS};
const _: () = {
    assert!(Y + 395 * 16384 <= 0xd6000000);
    assert!(0xd6000000 + 120 * 512 <= META_TREE && META_TREE + 1024 <= TREE_KV);
    assert!(TREE_KV + 52 * 64 * 2048 <= TREE_TAPS);
    assert!(TREE_TAPS + 5 * 64 * schedule::HIDDEN <= TREE_OUT);
    assert!(CONV + 38 * 13 * 65536 <= TREE_OUT);
    assert!(schedule::TRACE + 53 * schedule::TRACE_ROWS * schedule::HIDDEN <= TREE_OUT);
    assert!(TREE_OUT + 65 * 65536 <= schedule::COMPACT);
};
fn verify_tree(c: &mut Card, m: &Model<'_>, tree: &Tree) -> (Vec<usize>, Vec<f32>) {
    let packed = c.pos >= 2048
        && env_enabled(std::env::var("MUSE_VERIFY_PACKED").ok().as_deref(), true)
        && !env_enabled(std::env::var("MUSE_VERIFY_LEGACY").ok().as_deref(), false);
    verify_tree_path(c, m, tree, packed)
}
fn verify_tree_path(
    c: &mut Card,
    m: &Model<'_>,
    tree: &Tree,
    packed: bool,
) -> (Vec<usize>, Vec<f32>) {
    verify_panels(
        c,
        m,
        tree,
        packed,
        env_enabled(std::env::var("MUSE_SHARE_KV").ok().as_deref(), true),
    )
}
fn verify_panels(
    c: &mut Card,
    m: &Model<'_>,
    tree: &Tree,
    packed: bool,
    share: bool,
) -> (Vec<usize>, Vec<f32>) {
    let n = tree.0.len();
    assert!(matches!(n, 8 | 16 | 32 | 64));
    let fast = matches!(n, 8 | 16 | 32)
        && (c.tree_format() != 2 || n <= 16)
        && std::env::var_os("MUSE_VERIFY_SMALL").is_none();
    let fp32 = fast && env_enabled(std::env::var("MUSE_VERIFY_FP32").ok().as_deref(), true);
    let online = fp32 && n == 8 && (1..=128).contains(&c.pos) && c.tree_format() == 0;
    // B=16 seeds packed KV immediately. Tree commit also maintains the
    // FP32 mirror, so we can switch after the first complete 64-key panel.
    let mirror = fp32 && n == 16 && (65..=128).contains(&c.pos)
        && c.uses_fp32_decode(c.pos) && crate::perfetto::timestamp().is_none();
    if fast && !online && (n >= 16 || c.pos > 24) && c.tree_format() == 0 {
        crate::kernels::seed(&mut c.device, &[c.pos as u32; 120]).unwrap();
        c.packed_prefix = c.pos;
    }
    c.prepare_tree_prefix();
    let format = c.tree_format();
    let ids: Vec<_> = tree.0.iter().map(|r| r.token).collect();
    let mut x = crate::p150a::embedding_bytes(m.m[0], &ids, &crate::nvfp4::lut());

    if fast {
        for node in &tree.0 {
            let pos = (c.pos + node.depth) as f32;
            let sc = crate::ondevice_attn::divisors()
                .map(|d| crate::ondevice_attn::sincos(crate::ondevice_ops::div(pos, d)));
            for v in sc.map(|v| v.0).into_iter().chain(sc.map(|v| v.1)) {
                x.extend(v.to_le_bytes());
            }
        }
    }
    let mut meta = [0; 1024];
    for ((row, node), mask) in meta
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(&tree.0)
        .zip(tree.mask())
    {
        row[..4].copy_from_slice(&(node.depth as u32).to_le_bytes());
        row[4..12].copy_from_slice(&mask.to_le_bytes());
    }
    if online {
        meta[12] = 2;
    } else if packed && fast && n <= 16 && share {
        meta[12] = 1;
    }
    let d = &mut c.device;
    let upload = crate::perfetto::timestamp();
    unsafe {
        d.write_memory(Memory::Gddr(0), schedule::INPUT as usize, &x)
            .unwrap();
        d.write_memory(Memory::Gddr(0), META_TREE as usize, &meta)
            .unwrap();
    }
    crate::perfetto::elapsed("pcie_upload", upload);
    use crate::kernels::*;
    if fast {
        crate::perfetto::set_batch(n);
        let args = [c.pos as u32 | (n as u32) << 18; 120];

        let head = if mirror {
            verify_sixteen_fp32(d, &args).unwrap()
        } else if online && crate::perfetto::timestamp().is_none() {
            verify_eight_fp32(d, &args).unwrap()
        } else if format == 2 && n == 16 {
            let args = [c.pos as u32 | (1 << 24) | (16 << 18); 120];
            crate::perfetto::launch(
                d,
                "verify_sixteen_bfp4",
                |d| {
                    if packed {
                        verify_sixteen_bfp4_long(d, &args).unwrap();
                        verify_sixteen_head(d, &[1; 120]).unwrap()
                    } else {
                        verify_sixteen_bfp4(d, &args).unwrap();
                        verify_sixteen_head(d, &[1; 120]).unwrap()
                    }
                },
                |d| verify_sixteen_bfp4_trace(d, &args).unwrap(),
            )
        } else if format == 2 {
            let args = [c.pos as u32 | (1 << 24); 120];
            crate::perfetto::launch(
                d,
                "verify_eight_bfp4",
                |d| {
                    if packed {
                        verify_eight_bfp4_long(d, &args).unwrap();
                        verify_eight_head(d, &[1; 120]).unwrap()
                    } else {
                        verify_eight_bfp4(d, &args).unwrap();
                        verify_eight_head(d, &[1; 120]).unwrap()
                    }
                },
                |d| verify_eight_bfp4_trace(d, &args).unwrap(),
            )
        } else if n == 32 {
            crate::perfetto::launch(
                d,
                "verify_thirtytwo",
                |d| verify_thirtytwo(d, &args).unwrap(),
                |d| verify_thirtytwo_trace(d, &args).unwrap(),
            )
        } else if n == 16 {
            crate::perfetto::launch(
                d,
                "verify_sixteen",
                |d| {
                    if packed {
                        verify_sixteen_long(d, &args).unwrap();
                        verify_sixteen_head(d, &[1; 120]).unwrap()
                    } else {
                        verify_sixteen(d, &args).unwrap()
                    }
                },
                |d| verify_sixteen_trace(d, &args).unwrap(),
            )
        } else {
            crate::perfetto::launch(
                d,
                "verify_eight",
                |d| {
                    if packed {
                        verify_eight_long(d, &args).unwrap();
                        verify_eight_head(d, &[1; 120]).unwrap()
                    } else {
                        verify_eight(d, &args).unwrap()
                    }
                },
                |d| verify_eight_trace(d, &args).unwrap(),
            )
        };
        let gaps = head[1..=n]
            .iter()
            .map(|r| target_gap(r[0], r[4], m.m[1].global))
            .collect();
        return (
            head[1..=n]
                .iter()
                .map(|row| {
                    assert!(row[1] < 202048);
                    row[1] as usize
                })
                .collect(),
            gaps,
        );
    }
    let verify = if format == 2 {
        verify_packed2
    } else if format == 1 {
        crate::kernels::verify_packed1
    } else if n <= 16 || std::env::var("MUSE_TREE_BFP8").as_deref() != Ok("0") {
        if n == 64 {
            verify_large
        } else {
            crate::kernels::verify_small
        }
    } else {
        crate::kernels::verify_tree
    };
    let profiled = if format == 2 {
        verify_packed2_trace
    } else if format == 1 {
        verify_packed1_trace
    } else if n <= 16 || std::env::var("MUSE_TREE_BFP8").as_deref() != Ok("0") {
        if n == 64 {
            verify_large_trace
        } else {
            verify_small_trace
        }
    } else {
        crate::kernels::verify_tree_trace
    };
    let wide = crate::p150a::wide_mode_name() == "B";
    crate::perfetto::set_batch(n);
    let args = [c.pos as u32 | (n as u32) << 20 | (wide as u32) << 29; 120];
    crate::perfetto::launch(
        d,
        "verify_tree",
        |d| verify(d, &args).unwrap(),
        |d| profiled(d, &args).unwrap(),
    );
    let arg = 1 << 31 | (n as u32) << 18;
    let head = crate::perfetto::launch(
        d,
        "verify_head",
        |d| parallel_head(d, &[arg; 120]).unwrap(),
        |d| parallel_head_trace(d, &[arg; 120]).unwrap(),
    );
    (
        head[1..=n]
            .iter()
            .map(|row| {
                let id = row[1] as usize;
                assert!(id < 202048);
                id
            })
            .collect(),
        vec![f32::NAN; n],
    )
}

#[test]
fn native_rhs_layout() {
    for (bytes, mse) in [(PANEL, false), (PANEL, true), (schedule::PANEL8 as usize, true)] {
        let mut page = vec![0; bytes];
        let v = |r: usize, k: usize| {
            let scale = if (k + r / 16).is_multiple_of(2) {
                1.
            } else {
                2.
            };
            scale * [1., -0.5, 0.25, -0.25][(r + k) % 4]
        };
        pack_rhs(&mut page, mse, v);
        for k in 0..512 {
            for r in 0..64 {
                let i = k / 16 * 1024 + r / 16 * 256 + k % 16 * 16 + r % 16;
                let (x, sign, bits) = if bytes == PANEL {
                    ((page[2048 + i / 2] >> (4 * (i % 2))) & 15, 8, 2)
                } else {
                    (page[2048 + i], 128, 6)
                };
                let value = (x & (sign - 1)) as f32 * if x & sign == 0 { 1. } else { -1. };
                assert_eq!(value * 2f32.powi(page[i / 16] as i32 - 127 - bits), v(r, k));
            }
        }
    }
}

#[test]
fn vram_non_overlap() {
    const {
        assert!(schedule::PACKED + schedule::PACKED_BANK_BYTES <= CONV_ZERO);
        assert!(CONV_ZERO + 33 * 13 * 18432 <= schedule::RING);
    }
    // Native BFP8 uses the unused parts of FP32 layer allocations
    // 31, 35, ... 51. Packed history and target weights remain disjoint.
    let mut start = crate::dflash_projection::FC8;
    for i in 0..6 {
        let layer = 31 + 4 * i;
        let base = schedule::cache_base(layer);
        if i > 0 {
            start = base + 0x400000;
        }
        let pages = if i == 0 { 845 + 33 * 13 } else { 1781 };
        assert!(start >= base + 0x400000);
        assert!(start >= schedule::KV_1M + schedule::BANK_1M);
        assert!(start + pages * schedule::PANEL8 <= base + 67108864);
        assert!(base + 67108864 <= schedule::PACKED);
    }
    let mut striped = [0; 8];
    for g in 0..264 {
        let (bank, group) = conv_strip(g, true);
        assert_eq!(striped[bank as usize], group);
        striped[bank as usize] += 1;
    }
    assert_eq!(striped, [33; 8]);
    for bank in 0..8 {
        let (physical, start) = draft_head(bank);
        assert_eq!(physical, bank);
        if bank != 0 {
            assert!(start >= CONV + 38 * 13 * 65536 && start + schedule::DRAFT_SHARD <= TREE_OUT);
        }
        for other in 0..bank {
            let (p, a) = draft_head(other);
            assert!(p != physical || a.abs_diff(start) >= schedule::DRAFT_SHARD);
        }
    }
    let region = crate::perfetto::BASE..crate::perfetto::BASE + crate::perfetto::BANK_BYTES;
    assert!(schedule::WAVE + schedule::BLOCK <= region.start && region.end <= schedule::BASE);
    assert_eq!(region.len(), 600 * 1024);
    let fc = TREE_OUT..TREE_OUT + 65 * 65536;
    let conv_end = CONV + 38 * 13 * 65536;
    assert!(conv_end <= fc.start && fc.end <= schedule::COMPACT);
    let weights = crate::fast_loader::BYTES;
    assert_eq!(weights, 14_911_064_064);
    let linear = PANELS as usize * 8 * PANEL;
    assert_eq!(linear, 1_437_696_000);
    // Include the four selector strips after the 260 convolution strips.
    let conv = 264 * 13 * 65536;
    let small = (crate::dflash_resident::OUT - crate::dflash_resident::PARAM) as usize;
    assert!(small < 2 * 1024 * 1024);
    let cache = 5 * 2048 * 1024 * 2 * 2;
    assert_eq!(cache, 40 * 1024 * 1024);
    let replicas = 5 * 8 * (crate::dflash_resident::ROW as usize - 4096);
    let persistent = weights + linear + conv + small + replicas + cache + 8 * 5_629_952;
    for bytes in [schedule::BANK_1M, schedule::PACKED_BANK_BYTES] {
        assert!(persistent + 8 * (bytes as usize) < 20_700_000_000);
        let total =
            persistent - conv + 264 * 13 * PANEL + 395 * 13 * PANEL * 8 + 8 * bytes as usize;
        assert!(total + 395 * 13 * 8 * (schedule::PANEL8 as usize - PANEL) < 22_500_000_000);
    }
    let mut seen = [0usize; 7];
    for g in 0..264 {
        assert_eq!(seen[g % 7], g / 7);
        seen[g % 7] += 1;
    }
    assert_eq!(seen.iter().sum::<usize>() * 13 * 65536, conv);
}

#[cfg(test)]
mod hardware_checks {
    use super::*;
    use crate::safetensors::{Store, default_assistant_dir, default_model_dir};
    #[test]
    #[ignore = "exclusive P150a, local checkpoints and pinned source fixtures"]
    fn hybrid_matrix() {
        let store = Store::open(&default_model_dir());
        let m = store.model();
        let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
        let mut c = Card::load_with_kv(&m, true);
        c.greedy = true;
        let mut s = Session::open(
            Options {
                dir: default_assistant_dir(),
                temp: Some(0.5),
                ..Default::default()
            },
            &m,
        );
        assert!(!s.options.guard && s.options.guard_margin.is_none());
        s.attach(&mut c, &m);
        let modes = [Mode::Expected(7), Mode::Expected(15), Mode::Dynamic];
        let root = std::path::PathBuf::from(std::env::var_os("HYBRID_FIXTURES").unwrap());
        for case in std::env::var("HYBRID_CASES").unwrap().split(',') {
            let (name, length) = case.split_once('/').unwrap();
            let n: usize = length.parse().unwrap();
            if name == "synthetic" {
                c.bench_context(&m, n, 64);
                for mode in modes {
                    s.reset();
                    s.options.mode = mode;
                    c.bench_tree_context(&m, n, 64, &mut s);
                }
                continue;
            }
            let ids = tok.encode(&std::fs::read_to_string(root.join(name)).unwrap());
            let prompt = &ids[..n];
            c.reset();
            assert!(c.configure_taps(true, n));
            let (used, _) = c.long_prefix(&m, prompt);
            if used < n {
                c.prefill_prompt(&m, &prompt[used..], false);
            }
            let first = c.token.unwrap();
            let cp = c.snapshot();
            c.taps = false;
            let mut reference = vec![first];
            let start = Instant::now();
            for i in 0..63 {
                c.decode_step(&m, reference[i], false);
                reference.push(c.token.unwrap());
            }
            eprintln!(
                "case={case} plain_tok_s={:.4} ids={reference:?}",
                63. / start.elapsed().as_secs_f64()
            );
            for mode in modes {
                s.reset();
                s.options.mode = mode;
                c.restore(&cp);
                let mut ids = vec![first];
                let start = Instant::now();
                for i in 0..63 {
                    s.decode(&mut c, &m, ids[i]);
                    ids.push(c.token.unwrap());
                }
                let elapsed = start.elapsed().as_secs_f64();
                s.finish();
                s.report();
                let same = reference.iter().zip(&ids).filter(|(x, y)| x == y).count();
                let prefix = reference
                    .iter()
                    .zip(&ids)
                    .take_while(|(x, y)| x == y)
                    .count();
                eprintln!(
                    "case={case} tree_tok_s={:.4} matches={same}/64 prefix={prefix} ids={ids:?}",
                    63. / elapsed
                );
                assert_eq!(s.checks, 0);
                if mode != Mode::Dynamic {
                    assert_eq!(s.queries, 0);
                }
                if std::env::var_os("HYBRID_REQUIRE_EXACT").is_some() {
                    assert_eq!(reference, ids);
                }
            }
        }
    }

    fn compare_logits(a: &[f32], b: &[f32]) -> (f64, usize) {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.;
        let mut aa = 0.;
        let mut bb = 0.;
        let mut exact = 0;
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite());
            exact += usize::from(x.to_bits() == y.to_bits());
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            aa += x * x;
            bb += y * y;
        }
        (dot / (aa * bb).sqrt(), exact)
    }

    #[test]
    #[ignore = "exclusive P150a and local checkpoints"]
    fn shared_panel_parity() {
        use crate::safetensors::V;
        let store = Store::open(&default_model_dir());
        let m = store.model();
        for million in [false, true] {
            let mut c = Card::load_with_kv(&m, million);
            c.greedy = true;
            let positions: &[usize] = if million { &[16384, 65536, 262080, 1048512] } else { &[16384, 65536, 262080] };
            c.seed_dummy_prefix(positions[0]);
            for &pos in positions {
                c.pos = pos;
                c.packed_prefix = pos;
                for n in [8usize, 16] {
                    let tree = Tree((0..n).map(|i| Node::proposal(100+i, i.saturating_sub(1)/2, (i+1).ilog2() as usize)).collect());
                    let head = if n == 8 { crate::kernels::verify_eight_head }
                               else { crate::kernels::verify_sixteen_head };
                    let mut run = |share| {
                        let start = Instant::now();
                        let ids = verify_panels(&mut c, &m, &tree, true, share).0;
                        let ms = start.elapsed().as_secs_f64()*1000.;
                        head(&mut c.device, &[2;120]).unwrap();
                        let logits = c.read(schedule::LOGITS, n*V);
                        (ms, ids, logits)
                    };
                    let (baseline, ids, logits) = run(false);
                    let (shared, got, values) = run(true);
                    let (cos, same) = compare_logits(&logits, &values);
                    eprintln!("pos={pos} n={n} baseline={baseline:.4} shared={shared:.4} cos={cos:.9} exact={same}/{}", n*V);
                    assert_eq!(got, ids);
                    assert_eq!(same, n*V);
                }
            }
            c.bench_context(&m, *positions.last().unwrap(), 64);
        }
    }
    #[test]
    #[ignore = "exclusive P150a and local checkpoints"]
    fn packed_global_parity() {
        use crate::safetensors::V;
        let store = Store::open(&default_model_dir());
        let m = store.model();
        let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
        let ids: Vec<_> = tok
            .encode(include_str!("../tests/fixtures/code4096.txt"))
            .into_iter()
            .cycle()
            .take(16384)
            .collect();
        let mut failures = 0;
        for million in [false, true] {
            let mut c = Card::load_with_kv(&m, million);
            for pos in [2048, 2049, 2065, 2111, 4096, 16384] {
                c.prefill_prompt(&m, &ids[c.pos..pos], false);
                let mut p = [0.01; K];
                p[0] = 0.85;
                let pool = beam_search(
                    c.token.unwrap(),
                    &std::array::from_fn(|i| std::array::from_fn(|j| ids[256 + i * K + j])),
                    &[[p; K]; L],
                    false,
                );
                for n in [8, 16] {
                    let tree = Tree(pool.0[..n].to_vec());
                    let mut run = |packed| {
                        let predictions = verify_tree_path(&mut c, &m, &tree, packed).0;
                        // Both verifiers leave their final residual in R. Replay
                        // the same native head with its raw logit dump enabled.
                        let head = if n == 8 {
                            crate::kernels::verify_eight_head
                        } else {
                            crate::kernels::verify_sixteen_head
                        };
                        let result = head(&mut c.device, &[2; 120]).unwrap();
                        let logits = c.read(schedule::LOGITS, n * V);
                        for (i, row) in logits.as_chunks::<V>().0.iter().enumerate() {
                            assert_eq!(result[1 + i][1] as usize, predictions[i]);
                            let best = row
                                .iter()
                                .enumerate()
                                .max_by_key(|&(j, x)| schedule::batch_best(x.to_bits(), j as u32))
                                .unwrap()
                                .0;
                            assert_eq!(best, predictions[i]);
                        }
                        (predictions, logits)
                    };
                    let (a, x) = run(false);
                    let (b, y) = run(true);
                    let mut worst = 1f64;
                    let mut exact = 0;
                    for (u, v) in x.as_chunks::<V>().0.iter().zip(y.as_chunks::<V>().0.iter()) {
                        let (cos, k) = compare_logits(u, v);
                        assert!(cos.is_finite());
                        worst = worst.min(cos);
                        exact += k;
                    }
                    let matches = a.iter().zip(&b).filter(|(u, v)| u == v).count();
                    eprintln!(
                        "million={million} pos={pos} n={n} cos={worst:.9} raw={exact}/{} ids={matches}/{n} reference={a:?} packed={b:?}",
                        n * V
                    );
                    failures += usize::from(worst < 0.9999 || a != b);
                }
            }
        }
        assert_eq!(failures, 0);
    }
    /// Compare MUSE_VERIFY_LEGACY=1 and MUSE_VERIFY_PACKED=1 with MUSE_DFLASH_STEP_TIMES=1.
    #[test]
    #[ignore = "exclusive P150a and local checkpoints"]
    fn long_mtp_bench() {
        let store = Store::open(&default_model_dir());
        let m = store.model();
        let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
        let mut session = Session::open(
            Options {
                dir: default_assistant_dir(),
                ..Default::default()
            },
            &m,
        );
        let suite = std::env::var("S11_SUITE").unwrap_or_else(|_| "synthetic,real,short".into());
        for million in [true, false] {
            if million && !suite.contains("tail") && !suite.contains("synthetic") {
                continue;
            }
            if !million && suite == "tail" {
                continue;
            }
            let mut c = Card::load_with_kv(&m, million);
            session.attach(&mut c, &m);
            c.greedy = true;
            if suite.contains("synthetic") {
                for (pos, b) in [
                    (1048512, 7),
                    (262080, 7),
                    (262080, 15),
                    (65536, 7),
                    (65536, 15),
                    (16384, 7),
                    (16384, 15),
                ] {
                    if (pos > 262144) != million {
                        continue;
                    }
                    eprintln!("sample=zero-{pos}-{b}");
                    session.reset();
                    session.options.mode = Mode::Expected(b);
                    session.options.temp = (b == 7).then_some(0.5);
                    c.bench_tree_context(&m, pos, 64, &mut session);
                }
            }
            let mut sample = |name: &str, ids: &[usize], n: usize, b: usize| {
                c.reset();
                session.reset();
                session.options.mode = Mode::Expected(b);
                session.options.temp = (b == 7).then_some(0.5);
                if million {
                    c.seed_empty_window(1048512 - ids.len());
                }
                assert!(c.configure_taps(true, c.pos + ids.len()));
                eprintln!("sample={name}-{}-{b}", ids.len());
                if million {
                    // A single 512-row prefill at the end of the million-token
                    // window exceeds the device launch timeout. Keep each
                    // launch bounded and include zero history in the draft.
                    c.pending_taps
                        .resize((2048 - ids.len()) * 5 * crate::safetensors::H, 0.);
                    for &id in ids {
                        c.decode_step(&m, id, false);
                    }
                    assert_eq!(c.pos, 1048512);
                } else {
                    let (offset, _) = c.long_prefix(&m, ids);
                    if offset < ids.len() {
                        c.prefill_prompt(&m, &ids[offset..], false);
                    }
                }
                let start = Instant::now();
                let mut generated = vec![c.token.unwrap()];
                for _ in 1..n {
                    let id = c.token.unwrap();
                    session.decode(&mut c, &m, id);
                    generated.push(c.token.unwrap());
                }
                let sec = start.elapsed().as_secs_f64();
                session.finish();
                session.report();
                eprintln!("ids={generated:?} decode_tok/s={:.4}", (n - 1) as f64 / sec);
            };
            if million {
                if suite.contains("tail") {
                    let ids = tok.encode(include_str!("../tests/fixtures/EN512.txt"));
                    assert_eq!(ids.len(), 512);
                    sample("zero-prefix-EN", &ids, 64, 7);
                }
                continue;
            }
            if suite.contains("short") {
                for (name, text) in CASES[..4].iter().copied().chain([
                    ("EN512", include_str!("../tests/fixtures/EN512.txt")),
                    ("code512", include_str!("../tests/fixtures/code512.txt")),
                ]) {
                    let ids = tok.encode(text);
                    for b in [7, 15] {
                        sample(name, &ids, 128, b);
                    }
                }
            }
            if suite.contains("real") {
                let english = include_str!("../tests/fixtures/en_corpus.txt");
                let code = concat!(include_str!("p150a.rs"), include_str!("engine.rs"));
                for (name, text) in [("EN", english), ("code", code)] {
                    let tokens = tok.encode(text);
                    for len in [4096, 16384] {
                        for b in [7, 15] {
                            sample(name, &tokens[..len], 64, b);
                        }
                    }
                }
            }
        }
    }
    const CASES: [(&str, &str); 5] = [
        (
            "EN",
            "Explain how a CPU cache works and why memory locality matters.",
        ),
        (
            "JA",
            "日本語で、コンピューターの仕組みを詳しく説明してください。",
        ),
        (
            "code",
            "Write a complete Python implementation of a binary search tree with insert, delete, traversal and unit tests.\nclass Node:",
        ),
        (
            "math",
            "Explain the proof of the Pythagorean theorem in detail, then derive the law of cosines with examples.",
        ),
        (
            "repeat",
            "Continue this list through item 100, one per line:\nitem 001: active\nitem 002: active\nitem 003: active\nitem 004: active\n",
        ),
    ];
    /// Load the two checkpoints once. Each sample resets both caches and
    /// re-prefills from the prompt, including after an unfinished tree.
    #[test]
    #[ignore = "exclusive P150a and local checkpoints"]
    fn d3_silicon_matrix() {
        let store = Store::open(&default_model_dir());
        let m = store.model();
        let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
        let mut c = Card::load_with_kv(&m, std::env::var_os("D3_HYBRID").is_some());
        let mut session = Session::open(
            Options {
                dir: default_assistant_dir(),
                ..Default::default()
            },
            &m,
        );
        session.attach(&mut c, &m);
        let modes = std::env::var("D3_MODES").unwrap_or_else(|_| "31".into());
        for spec in modes.split(',') {
            let mode = spec.strip_prefix('m').unwrap_or(spec);
            session.options.guard_margin = (spec != mode).then(|| {
                std::env::var("D3_MARGIN")
                    .unwrap_or_else(|_| "0.05".into())
                    .parse()
                    .unwrap()
            });
            let cases = [
                ("edit", include_str!("../tests/fixtures/edit.txt")),
                ("diff", include_str!("../tests/fixtures/diff.txt")),
                ("quote", include_str!("../tests/fixtures/quote.txt")),
                ("EN512", include_str!("../tests/fixtures/EN512.txt")),
                ("code512", include_str!("../tests/fixtures/code512.txt")),
                ("code4096", include_str!("../tests/fixtures/code4096.txt")),
            ];
            let practical = std::env::var_os("D3_PRACTICAL").is_some();
            let probe = mode != "plain" && mode.starts_with(['p', 'q']);
            let guard = mode.starts_with(['g', 'q']);
            session.options.guard = guard;
            session.options.calibrate = mode == "dynamic";
            session.options.temp = match mode {
                "tuned7" | "gtuned7" | "t50" | "e50" | "chain50" => Some(0.5),
                "t40" => Some(0.4),
                "e70" | "chain70" => Some(0.7),
                _ => None,
            };
            session.options.mode = match mode {
                "linear7" | "glinear7" => Mode::Linear(7),
                "tuned7" | "gtuned7" => Mode::Expected(7),
                "dynamic" => Mode::Dynamic,
                "t40" | "t50" => Mode::Expected(15),
                "e50" | "e70" => Mode::Expected(31),
                "chain50" | "chain70" => Mode::Chain32,
                "linear" => Mode::Linear(15),
                "plain" => Mode::Expected(0),
                _ => Mode::Expected(mode.trim_start_matches(['g', 'p', 'q']).parse().unwrap()),
            };
            for &(name, prompt) in CASES.iter().chain(&cases) {
                let lookup_case = matches!(name, "edit" | "diff" | "quote");
                if lookup_case && (!practical || std::env::var_os("D3_CASES").is_none()) {
                    continue;
                }
                if practical {
                    if std::env::var("D3_CASES").is_ok_and(|v| !v.split(',').any(|x| x == name))
                        || name == "repeat"
                        || (guard && (name.ends_with("512") || name.ends_with("4096")))
                    {
                        continue;
                    }
                } else if name.ends_with("512") || name.ends_with("4096") {
                    continue;
                }
                if probe
                    && !std::env::var("D3_PROBE_CASES")
                        .unwrap_or_else(|_| "EN".into())
                        .split(',')
                        .any(|case| case == name)
                {
                    continue;
                }
                let n = if lookup_case {
                    64
                } else if name.ends_with("4096") {
                    12
                } else if probe {
                    48
                } else {
                    128
                };
                session.reset();
                c.reset();
                let prompt = tok.encode(prompt);
                assert_eq!(
                    c.configure_taps(mode != "plain", prompt.len()),
                    mode != "plain"
                );
                session.index_prompt(&prompt);
                eprintln!("sample={name}-{spec} prompt_tokens={}", prompt.len());
                let pre = Instant::now();
                c.greedy = true;
                let (offset, _) = c.long_prefix(&m, &prompt);
                if offset < prompt.len() {
                    c.prefill_prompt(&m, &prompt[offset..], false);
                }
                let pre = pre.elapsed().as_secs_f64();
                let mut ids = Vec::with_capacity(n);
                let start = Instant::now();
                for i in 0..n {
                    let id = c.token.unwrap();
                    ids.push(id);
                    if i + 1 < n {
                        if mode == "plain" {
                            c.decode_step(&m, id, false);
                        } else {
                            session.decode(&mut c, &m, id);
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                session.finish();
                session.report();
                eprintln!("ids={ids:?}");
                eprintln!(
                    "prefill_tok/s={:.4} decode_tok/s={:.4}",
                    prompt.len() as f64 / pre,
                    (n - 1) as f64 / elapsed
                );
                if !practical && (mode == "plain" || guard) {
                    assert_eq!(ids, &reference(name)[..n]);
                }
            }
        }
    }
    fn reference(name: &str) -> Vec<usize> {
        include_str!("../tests/fixtures/tokens.csv")
            .lines()
            .find(|s| s.starts_with(&format!("{name},plain,")))
            .unwrap()
            .split(',')
            .skip(2)
            .map(|s| s.parse().unwrap())
            .collect()
    }
    #[test]
    #[ignore = "exclusive P150a and local checkpoints"]
    fn temperature_sweep() {
        let store = Store::open(&default_model_dir());
        let m = store.model();
        let mut c = Card::load(&m);
        let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
        let mut assistant = Assistant::open(&default_assistant_dir(), &m, true);
        for (name, prompt) in CASES {
            let ids = reference(name);
            let mut total = [[(0usize, 0f64); 5]; 3];
            for offset in (0..=96).step_by(16) {
                c.reset();
                let mut prefix = tok.encode(prompt);
                prefix.extend_from_slice(&ids[..offset]);
                // reset() clears the capture bit. Every replay needs fresh taps.
                assert!(c.configure_taps(true, prefix.len()));
                c.prefill_prompt(&m, &prefix, false);
                let anchor = ids[offset];
                let d = assistant.forward(
                    Some(&mut c.device),
                    &m,
                    &mut Context::default(),
                    &c.pending_taps,
                    anchor,
                );
                for (k, temp) in [0.25, 0.35, 0.5, 0.7, 1.].into_iter().enumerate() {
                    let q = assistant.table(&d, anchor, temp);
                    let mut tree = beam_search(anchor, &d.ids, &q, false);
                    tree.preserve_chain(beam_search(anchor, &d.ids, &q, true));
                    // preserve_chain keeps the first 16 nodes intact.
                    for (bucket, width) in total.iter_mut().zip([8, 16, 32]) {
                        let mut node = 0;
                        for &next in &ids[offset + 1..] {
                            let Some(i) = tree.child(node, next).filter(|&i| i < width) else {
                                break;
                            };
                            node = i;
                        }
                        bucket[k].0 += tree.0[node].depth;
                        bucket[k].1 += tree.expected(width - 1);
                    }
                }
            }
            eprintln!("sweep {name} {total:?}");
        }
    }
    #[test]
    #[ignore = "exclusive P150a and local checkpoints"]
    fn tree_continuity() {
        let store = Store::open(&default_model_dir());
        let m = store.model();
        let mut c = Card::load(&m);
        let tok = crate::tokenizer::Tokenizer::load(&default_model_dir());
        let mut session = Session::open(
            Options {
                mode: Mode::Expected(31),
                dir: default_assistant_dir(),
                ..Default::default()
            },
            &m,
        );
        let ids = reference("repeat");
        c.taps = true;
        c.prefill_prompt(&m, &tok.encode(CASES[4].1), false);
        assert_eq!(tok.bytes(ids[0]), b"item");
        assert_eq!(c.pos, 36);
        let start = c.pos;
        let mut i = 0;
        while i < 100 || session.active.is_some() {
            assert_eq!(c.token, Some(ids[i]));
            session.decode(&mut c, &m, ids[i]);
            i += 1;
        }
        assert!(session.direct);
        assert_eq!(c.pos, start + i);
        assert_eq!(c.token, Some(ids[i]));
        eprintln!("committed {i} inputs");
        for _ in 0..8 {
            c.decode_step(&m, ids[i], false);
            i += 1;
            assert_eq!(c.token, Some(ids[i]));
        }
    }
}
