//! Only compiled into the library test binary. The ARC samples come
//! through the already open descriptor. No second driver client or
//! control requests. A separate table identifies the exact launches.
use std::{cell::RefCell, fmt::Write, fs, path::Path, time::Duration};
use tt_bare::{Device, LaunchStats};

type WorkerTimes = [[u32; 5]; 120];
struct Mark {
    job: &'static str,
    layer: u32,
    pos: usize,
    tokens: usize,
    stats: LaunchStats,
    cycles: Option<Box<WorkerTimes>>,
}

thread_local! {
    static MARKS:RefCell<Option<(usize,Vec<Mark>)>> = const { RefCell::new(None) };
}

pub(crate) fn start(d: &mut Device) {
    d.start_update_trace(Duration::from_millis(10), 250_000)
        .unwrap();
    MARKS.set(Some((d.traffic().probes, Vec::new())));
}

pub(crate) fn record(
    d: &Device,
    job: &'static str,
    layer: u32,
    pos: usize,
    tokens: usize,
    cycles: Option<&WorkerTimes>,
) {
    record_stats(
        d.last_launch(),
        d.traffic().probes,
        job,
        layer,
        pos,
        tokens,
        cycles,
    );
}

pub(crate) fn record_stats(
    stats: LaunchStats,
    probes: usize,
    job: &'static str,
    layer: u32,
    pos: usize,
    tokens: usize,
    cycles: Option<&WorkerTimes>,
) {
    MARKS.with_borrow_mut(|list| {
        if let Some((seen, list)) = list {
            // tt_bare may launch BRISC route probes before the actual job.
            // They advance the ARC launch counter. Their time is already
            // included in the parent setup and must not be charged twice.
            assert!(probes >= *seen);
            for _ in *seen..probes {
                list.push(Mark {
                    job: "setup_probe",
                    layer,
                    pos,
                    tokens: 0,
                    stats: LaunchStats::default(),
                    cycles: None,
                });
            }
            *seen = probes;
            list.push(Mark {
                job,
                layer,
                pos,
                tokens,
                stats,
                cycles: cycles.map(|v| Box::new(*v)),
            });
        }
    });
}

fn summary(data: &WorkerTimes, idx: usize, high: bool) -> (u64, u64, u64, usize) {
    let mut counts: [(u64, usize); 120] = std::array::from_fn(|t| {
        let high = if high && idx == 1 {
            u64::from(data[t][4]) << 32
        } else {
            0
        };
        (high + u64::from(data[t][idx]), t)
    });
    counts.sort_unstable();
    (
        counts[0].0,
        (counts[59].0 + counts[60].0) / 2,
        counts[119].0,
        counts[119].1,
    )
}

pub(crate) fn finish(d: &mut Device, path: &Path) {
    let data = d.finish_trace().unwrap();
    let (seen, marks) = MARKS.take().unwrap();
    assert_eq!(seen, d.traffic().probes);
    // Keep raw ARC samples even when attribution fails. Never publish a
    // launch table for an incomplete or misaligned trace.
    fs::write(path, data.csv()).unwrap();
    assert_eq!(data.dropped, 0, "incomplete telemetry");
    assert_eq!(
        data.samples.last().unwrap().launch,
        marks.len(),
        "unlabeled launch"
    );
    let mut tags = String::from(
        "launch,job,layer,pos,tokens,setup_ns,code_ns,args_ns,release_ns,signal_ns,wait_ns,counters_ns,reset_ns",
    );
    for key in ["projection", "attn", "norm", "x"] {
        for agg in ["min", "median", "max", "last_tile"] {
            write!(tags, ",{key}_{agg}").unwrap();
        }
    }
    tags.push('\n');
    for (i, m) in marks.into_iter().enumerate() {
        let s = m.stats;
        write!(
            tags,
            "{},{},{},{},{}",
            i + 1,
            m.job,
            m.layer,
            m.pos,
            m.tokens
        )
        .unwrap();
        for dt in [
            s.setup,
            s.code,
            s.arguments,
            s.release,
            s.signal,
            s.wait,
            s.counters,
            s.reset,
        ] {
            write!(tags, ",{}", dt.as_nanos()).unwrap();
        }
        if let Some(times) = m.cycles {
            for idx in 0..4 {
                let (lo, mid, hi, tile) = summary(&times, idx, m.job == "million");
                write!(tags, ",{lo},{mid},{hi},{tile}").unwrap();
            }
        } else {
            tags.push_str(&",".repeat(16));
        }
        tags.push('\n');
    }
    fs::write(path.with_extension("launch.csv"), tags).unwrap();
}

#[test]
fn route_probes_have_launch_ids_but_are_already_charged_to_setup() {
    MARKS.set(Some((11, Vec::new())));
    record_stats(LaunchStats::default(), 12, "million", 52, 4096, 512, None);
    record_stats(LaunchStats::default(), 14, "head", 52, 4607, 1, None);
    record_stats(LaunchStats::default(), 14, "logits_dma", 52, 4607, 1, None);
    let (seen, marks) = MARKS.take().unwrap();
    assert_eq!(seen, 14);
    assert_eq!(
        marks.iter().map(|m| m.job).collect::<Vec<_>>(),
        [
            "setup_probe",
            "million",
            "setup_probe",
            "setup_probe",
            "head",
            "logits_dma"
        ]
    );
    for m in marks.iter().filter(|m| m.job == "setup_probe") {
        assert_eq!(m.tokens, 0);
        assert_eq!(m.stats.wait, Duration::ZERO);
        assert!(m.cycles.is_none());
    }
}

#[test]
fn tile_ids_and_high_words_stay_on_their_original_workers() {
    let mut t = std::array::from_fn(|i| [0, i as u32, 0, 0, 0]);
    t[3][4] = 1;
    assert_eq!(summary(&t, 1, false), (0, 59, 119, 119));
    assert_eq!(summary(&t, 1, true), (0, 60, 2u64.pow(32) + 3, 3));
    assert_eq!(summary(&t, 0, true).2, 0);
}
