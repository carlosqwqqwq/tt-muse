use super::peak_metrics::Work;
use super::*;
use crate::{json::quote, schedule};
use std::{
    cell::RefCell,
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};
use tt_bare::{Device, Memory};
const _: () =
    assert!(schedule::WAVE + schedule::BLOCK <= BASE && BASE + BANK_BYTES <= schedule::BASE);
const HART: [&str; 5] = ["BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"];
const TAG: [&str; 35] = [
    "Setup",
    "Norm",
    "StageX",
    "Proj QKV",
    "Proj O",
    "Proj GateUp",
    "Proj Down",
    "Attention",
    "SwiGLU",
    "Scale/Residual",
    "Head",
    "Taps",
    "Sync/Barrier",
    "Commit",
    "FC",
    "Projection",
    "Conv",
    "Attention",
    "LM Head",
    "TopK",
    "Norm/Dynamic",
    "QKV first DRAM read",
    "QKV first expand",
    "QKV first matmul",
    "Selector",
    "Expand-Producer",
    "Panel setup",
    "Mesh",
    "Worker Barrier",
    "Expand Gate",
    "Matrix Gate",
    "Expand",
    "Matrix",
    "Ring Wait",
    "Read Wait",
];

fn ns(us: f64) -> u64 {
    (us * 1000.).round() as u64
}
fn sanitize(events: &mut [Event]) {
    events.sort_by_key(|e| (e.ts, std::cmp::Reverse(e.dur)));
    let mut tracks = std::collections::HashMap::<_, Vec<u64>>::new();
    for e in events {
        if e.dur == 0 {
            continue;
        }
        let stack = tracks.entry(e.track).or_default();
        while stack.last().is_some_and(|&end| end <= e.ts) {
            stack.pop();
        }
        if let Some(&end) = stack.last() {
            e.dur = e.dur.min(end - e.ts);
        }
        stack.push(e.ts + e.dur);
    }
}
fn identity(t: usize, kernel: &str) -> (usize, usize, usize, String) {
    if kernel.starts_with("pc_") {
        let group = t / 60 * 12 + t % 12;
        let i = group / 3;
        let bank = (i & 1) | ((i & 2) << 1) | ((i & 4) >> 1);
        let rank = group % 3;
        let role = t / 12 % 5;
        if role == 2 {
            return (
                bank,
                rank,
                96 + bank * 3 + rank,
                format!("CONSUMER · Bank {bank} · Group {rank}"),
            );
        }
        let lane = rank + 3 * (role - usize::from(role > 2));
        return (
            bank,
            lane,
            bank * 12 + lane,
            format!("PRODUCER · Bank {bank} · Lane {lane}"),
        );
    }
    let mut role = format!("Bank{}·L{:02}", t % 8, t / 8);
    if is_wide(kernel) || kernel == "prefill_long_expand" {
        let owners = if t < 32 { 5 } else { 4 };
        let attn = if cfg!(muse_peak_profiled) {
            "Attn ×3"
        } else if t < 96 {
            if t % 6 < 4 { "Attn ×3" } else { "Attn ×2" }
        } else {
            "Proj / KV"
        };
        role += &format!(" · X-Owner ×{owners} · {attn}");
        if kernel.starts_with("prefill_") {
            role += " · Expand-Producer / Layer-Consumer";
        }
    }
    (t % 8, t / 8, t, role)
}
const METRICS: [&str; 5] = [
    "Active Compute (%)",
    "NVFP4 Expand / PACR (%)",
    "Mesh & Barrier Stall (%)",
    "DRAM / Ring Wait (%)",
    "Active Transfer (%)",
];
fn phase(tag: u32, direct: bool, producer: bool) -> (&'static str, &'static str, usize) {
    match tag {
        12 => ("STALL: Mesh Sync", "terrible", 2),
        28 => ("STALL: Worker Barrier", "bad", 2),
        29 => ("STALL: Expand / PACR", "bad", 2),
        30 => ("STALL: Matrix Gate", "bad", 2),
        33 | 34 => ("STALL: DRAM / Ring Wait", "rail_idle", 3),
        22 | 25 => ("ACTIVE: NVFP4 Expand / PACR", "yellow", 1),
        3..=6 | 10 if producer => ("ACTIVE: NVFP4 Expand / PACR", "yellow", 1),
        3..=6 | 10 if direct => ("ACTIVE: SFPU DirectDot", "olive", 0),
        3..=6 | 10 | 14 | 15 | 18 | 23 => ("ACTIVE: FPU Matrix", "good", 0),
        8 => ("ACTIVE: SFPU SwiGLU", "olive", 0),
        7 | 17 => ("ACTIVE: Attention", "thread_state_running", 0),
        1 | 9 | 16 | 20 => ("ACTIVE: Norm / Conv", "thread_state_running", 0),
        21 => ("ACTIVE: DRAM Read (NoC0)", "rail_load", 4),
        2 | 11 => ("ACTIVE: NoC1 Xfer", "rail_load", 4),
        _ => ("Setup / Other", "generic_work", 5),
    }
}
struct Event {
    track: (usize, usize),
    ts: u64,
    dur: u64,
    body: String,
}
struct Launch {
    start: f64,
    end: f64,
    kernel: String,
    pos: u32,
    batch: u64,
    stride: usize,
    data: Vec<u8>,
}
fn is_wide(kernel: &str) -> bool {
    matches!(
        kernel,
        "resident_wide" | "prefill_long_layer" | "prefill_seed_layer"
    )
}
fn invalid_trace() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid or overflowing device trace",
    )
}
impl Launch {
    fn new(
        mut data: Vec<u8>,
        start: f64,
        end: f64,
        kernel: &str,
        pos: u32,
        batch: u64,
    ) -> io::Result<Self> {
        if data.len() != BANK_BYTES as usize * 8
            || !(0.0..(u32::MAX as f64 / 1350.)).contains(&(end - start))
        {
            return Err(invalid_trace());
        }
        // A layer launch typically fills only a few percent of the
        // static per-hart buffer. Retain the eight totals at its end.
        let wire = STRIDE as usize;
        let width = if is_wide(kernel) { 6144 } else { wire };
        let mut stride = 0;
        for slot in data.chunks_exact(wire) {
            let n = u32::from_le_bytes(slot[..4].try_into().unwrap()) as usize;
            if n == 0 || n > width / 8 - 5 {
                return Err(invalid_trace());
            }
            stride = stride.max((n + 5) * 8);
        }
        if stride != wire {
            for slot in 0..600 {
                let src = slot * wire;
                let dst = slot * stride;
                data.copy_within(src..src + stride - 32, dst);
                data.copy_within(src + width - 32..src + width, dst + stride - 32);
            }
            data.truncate(stride * 600);
            data.shrink_to_fit();
        }
        Ok(Self {
            start,
            end,
            kernel: kernel.into(),
            pos,
            batch,
            stride,
            data,
        })
    }
}
pub struct PerfettoTracer {
    out: BufWriter<File>,
    origin: Instant,
    pending: Vec<Event>,
    launches: Vec<Launch>,
    device: bool,
    batch: u64,
    expansion: u32,
    named: bool,
}
impl PerfettoTracer {
    pub fn new(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(path)?);
        write!(out, "{{\"traceEvents\":[")?;
        let mut first = true;
        let mut meta = |pid: usize,
                        tid: usize,
                        kind: &str,
                        name: String,
                        index: usize|
         -> io::Result<()> {
            if !first {
                write!(out, ",")?
            }
            first = false;
            write!(
                out,
                r#"{{"ph":"M","pid":{pid},"tid":{tid},"name":"{kind}_name","args":{{"name":{}}}}},{{"ph":"M","pid":{pid},"tid":{tid},"name":"{kind}_sort_index","args":{{"sort_index":{index}}}}}"#,
                quote(&name)
            )
        };
        meta(
            0,
            0,
            "process",
            "00 · Overview & Roofline Counters".into(),
            0,
        )?;
        meta(0, 0, "thread", "Host · Pipeline".into(), 0)?;
        meta(0, 1, "thread", "Host · PCIe DMA".into(), 1)?;

        meta(
            1,
            0,
            "process",
            "01 · P150a 120 Tiles — Role & Active/Stall View".into(),
            1,
        )?;
        for r in 0..10 {
            meta(
                2 + r,
                0,
                "process",
                format!(
                    "{:02} · Row {r} — 5 Harts (BRISC/NCRISC/TRISC0/TRISC1/TRISC2)",
                    2 + r
                ),
                2 + r,
            )?;
            for c in 0..12 {
                let t = r * 12 + c;

                for (h, name) in HART.iter().enumerate() {
                    meta(
                        2 + r,
                        c * 8 + h,
                        "thread",
                        format!("T{t:03} {name}"),
                        c * 8 + h,
                    )?;
                }
            }
        }
        Ok(Self {
            out,
            origin: Instant::now(),
            pending: vec![],
            launches: vec![],
            device: false,
            batch: 16,
            expansion: 0,
            named: false,
        })
    }
    fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64() * 1e6
    }
    pub fn span(&mut self, name: &str, cat: &str, ts: f64, dur: f64, args: &[(&str, &str)]) {
        assert!(ts.is_finite() && dur.is_finite() && dur >= 0.);
        let args = args
            .iter()
            .map(|(k, v)| format!("{}:{}", quote(k), quote(v)))
            .collect::<Vec<_>>()
            .join(",");
        let tid = usize::from(name.starts_with("pcie_"));
        self.pending.push(Event {
            track: (0, tid),
            ts: ns(ts),
            dur: ns(ts + dur) - ns(ts),
            body: format!(
                r#""pid":0,"tid":{tid},"ph":"X","name":{},"cat":{},"args":{{{args}}}"#,
                quote(name),
                quote(cat)
            ),
        });
    }
    pub fn counter(&mut self, name: &str, ts: f64, value: f64) {
        assert!(ts.is_finite() && value.is_finite());
        self.pending.push(Event {
            track: (0, 0),
            ts: ns(ts),
            dur: 0,
            body: format!(
                r#""pid":0,"tid":0,"ph":"C","name":{},"args":{{"value":{value}}}"#,
                quote(name)
            ),
        });
    }
    pub fn ingest_device_trace(
        &mut self,
        d: &mut Device,
        start: f64,
        end: f64,
        kernel: &str,
    ) -> io::Result<()> {
        self.ingest_device_trace_at(d, start, end, kernel, 0)
    }
    fn ingest_device_trace_at(
        &mut self,
        d: &mut Device,
        start: f64,
        end: f64,
        kernel: &str,
        pos: u32,
    ) -> io::Result<()> {
        let mut buf = vec![0; BANK_BYTES as usize * 8];
        let download = self.now();
        for (bank, data) in buf
            .as_chunks_mut::<{ BANK_BYTES as usize }>()
            .0
            .iter_mut()
            .enumerate()
        {
            unsafe { d.read_memory(Memory::Gddr(bank), BASE as usize, data) }
                .map_err(|e| io::Error::other(format!("{e:?}")))?;
        }
        self.span(
            "pcie_download",
            "trace",
            download,
            self.now() - download,
            &[("kernel", kernel)],
        );
        // Download before the next launch reuses the banks. Keep the
        // much more expensive JSON expansion outside draft/verify timing.
        self.launches
            .push(Launch::new(buf, start, end, kernel, pos, self.batch)?);
        Ok(())
    }
    #[cfg(test)]
    fn parse(&mut self, buf: &[u8], start: f64, end: f64, kernel: &str) -> io::Result<()> {
        self.parse_launch(&Launch::new(
            buf.to_vec(),
            start,
            end,
            kernel,
            0,
            self.batch,
        )?)
    }
    fn parse_launch(&mut self, launch: &Launch) -> io::Result<()> {
        let (start, end) = (launch.start, launch.end);
        let kernel = launch.kernel.as_str();
        let buf = launch.data.as_slice();
        let invalid = invalid_trace;
        // The first launch determines the physical layout. Later launches
        // can change jobs, recorded per slice without renaming tracks.
        if !self.named {
            for t in 0..120 {
                let (_, _, index, role) = identity(t, kernel);
                write!(
                    self.out,
                    r#",{{"ph":"M","pid":1,"tid":{t},"name":"thread_name","args":{{"name":"Tile {t:03} [{role}]"}}}},{{"ph":"M","pid":1,"tid":{t},"name":"thread_sort_index","args":{{"sort_index":{index}}}}}"#
                )?;
            }
            self.named = true;
        }
        let pc = kernel.starts_with("pc_");
        let decode = kernel.contains("decode") && !pc && kernel != "parallel_decode";
        let wide = is_wide(kernel);
        let peak = wide && cfg!(muse_peak_profiled);
        let expand = kernel == "prefill_long_expand";
        let batch = if wide {
            512
        } else if decode || expand {
            1
        } else {
            launch.batch
        };
        let mut samples = vec![[0u32; 6]; ((end - start) / 100.).ceil() as usize + 1];
        let mut layers =
            std::collections::BTreeMap::<(u32, u32), (f64, f64, [u64; 8], u64)>::new();
        let mut last = start;
        let origin = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let mut range = (0, 0);
        for slot in buf.chunks_exact(launch.stride) {
            let delta =
                u32::from_le_bytes(slot[4..8].try_into().unwrap()).wrapping_sub(origin) as i32;
            range = (range.0.min(delta), range.1.max(delta));
        }
        self.counter(
            "barrier_t0_range_cycles",
            start,
            range.1 as f64 - range.0 as f64,
        );
        let cat = quote(kernel);
        for (slot, data) in buf.chunks_exact(launch.stride).enumerate() {
            let t = slot / 75 + (slot / 5 % 15) * 8;
            let h = slot % 5;
            let word = |x: &[u8]| u32::from_le_bytes(x[..4].try_into().unwrap());
            let mut chunk_start = launch.pos;
            let (bank, lane, index, base) = identity(t, kernel);
            let producer = pc && index < 96;
            let coord = if pc { 1 } else { usize::from(decode) };
            let n = word(data);
            if n == 0 || n > data.len() as u32 / 8 - 5 {
                return Err(invalid());
            }
            let mut draft_proj = 0;
            let mut prev = 0;
            for (idx, bytes) in data[8..]
                .as_chunks::<8>()
                .0
                .iter()
                .take(n as usize)
                .enumerate()
            {
                let (rel, cycles, l, tag) = TraceRec {
                    start_rel: word(bytes),
                    packed: word(&bytes[4..]),
                }
                .unpack();
                if peak && tag == 0 && idx != 0 {
                    chunk_start += 512;
                }
                let cycles = if wide {
                    let next = (idx + 1 < n as usize).then(|| word(&data[8 * (idx + 2)..]));
                    peak_metrics::duration(rel, cycles, next).ok_or_else(invalid)?
                } else {
                    if cycles == MASK * 16 {
                        return Err(invalid());
                    }
                    cycles
                };
                let ts = start + rel as f64 / 1350.;
                let dur = cycles as f64 / 1350.;
                if rel < prev || ts + dur > end + 0.02 {
                    return Err(invalid());
                }
                prev = rel;
                let label = TAG.get(tag as usize).ok_or_else(invalid)?;
                let stage = match tag {
                    7 if matches!(
                        kernel,
                        "verify_tree"
                            | "verify_eight"
                            | "verify_eight_bfp4"
                            | "verify_sixteen_bfp4"
                            | "verify_sixteen"
                            | "verify_thirtytwo"
                    ) =>
                    {
                        format!("Layer {l} Tree Attention")
                    }
                    14..=20 if l < 5 => format!("DFlash Layer {l} {label}"),
                    1..=9 | 11 | 21..=23 if l < 52 => format!("Layer {l} {label}"),
                    _ => label.to_string(),
                };
                // These describe the hart's responsibility during a
                // measured phase. Phase time includes waits for peers.
                let role = match tag {
                    22 => ["Expand sync", "", "Unpack", "LUT/Expand", "PACR"][h],
                    23 => ["Matmul sync", "", "Unpack", "FPU", "PACR"][h],
                    3..=6 | 10 | 15 | 18 => [
                        "DRAM Read",
                        "NoC1 Write/Bcast",
                        "Unpack/Expand",
                        "FPU/SFPU Compute",
                        "Pack/Reduce",
                    ][h],
                    2 | 11 if h == usize::from(decode) => "Publish/X",
                    1 | 7..=9 | 17 if h == 4 => "RVV Attn/Norm",
                    _ => "",
                };
                let detail = if role.is_empty() {
                    stage.clone()
                } else {
                    format!("{role} · {stage}")
                };
                let mut fields = String::new();
                if idx == 0 {
                    for (key, v) in [
                        "mesh",
                        "workers",
                        "expand_wait",
                        "matrix_wait",
                        "expand",
                        "matrix",
                        "direct_wait",
                        "read_wait",
                    ]
                    .into_iter()
                    .zip(data[data.len() - 32..].as_chunks::<4>().0)
                    {
                        fields.push_str(&format!(r#""{key}_cycles":{},"#, word(v)));
                    }
                }
                let (mut title, mut color, mut class) = phase(tag, decode, producer);
                let previous = if idx > 0 {
                    word(&data[8 * idx + 4..]) >> 26
                } else {
                    0
                };
                let work = if peak {
                    Work::norm_input(t as u32, tag, previous, cfg!(muse_post_w))
                } else {
                    None
                }
                .or_else(|| match tag {
                    3..=6 if peak => Some(Work::projection(
                        t as u32,
                        tag,
                        kernel == "prefill_long_layer",
                        kernel == "prefill_seed_layer",
                        cfg!(muse_peak_assist),
                    )),
                    7 if peak => {
                        let next = (idx + 1 < n as usize)
                            .then(|| word(&data[8 * (idx + 2) + 4..]) >> 26);
                        Some(Work::attention(
                            t as u32,
                            l,
                            chunk_start,
                            peak_metrics::only_kv(l, next),
                        ))
                    }
                    25 if expand => Some(Work::expansion(t as u32, cfg!(muse_stream_expand))),
                    _ => None,
                });
                let job = match (tag, work) {
                    (_, Some(w)) => {
                        match w.role {
                            "Idle" => (title, color, class) = ("Idle-Lane", "rail_idle", 5),
                            "Expansion helper" => {
                                (title, color, class) = phase(25, false, false)
                            }
                            "X relay" => (title, color, class) = phase(2, false, false),
                            "Post-norm broadcast" => {
                                (title, color, class) = phase(2, false, false)
                            }
                            _ => {}
                        }
                        w.role
                    }
                    (tag, None) => match tag {
                        25 => "Expand-Producer",
                        3..=6 if kernel == "prefill_long_layer" => "Layer-Consumer",
                        3..=6 if pc => {
                            if producer {
                                "PRODUCER"
                            } else {
                                "CONSUMER"
                            }
                        }
                        3 => "QKV-SplitK",
                        5 => "GateUp-All120",
                        8 if t < 104 => "SFPU-104",
                        8 => {
                            title = "Idle-Lane";
                            color = "rail_idle";
                            class = 5;
                            "Idle-Lane"
                        }
                        7 if wide && t >= 96
                            || kernel == "verify_tree"
                                && t >= 120 / (batch as usize) * (batch as usize) =>
                        {
                            title = "Idle-Lane";
                            color = "rail_idle";
                            class = 5;
                            "Idle-Lane"
                        }
                        7 => "Attn-HeadGroup",
                        _ => label,
                    },
                };
                let mut volume = 0u64;
                let mut flops = 0u64;
                let mut payload_bank = bank;
                if let Some(w) = work {
                    volume = w.bytes.iter().sum();
                    flops = w.flops;
                    if let Some(i) = w.bytes.iter().position(|&v| v != 0) {
                        payload_bank = i;
                    }
                    if h == coord && volume > w.bytes[payload_bank] {
                        fields.push_str(&format!(r#""bank_bytes":{:?},"#, w.bytes));
                    }
                } else if kernel == "dflash_resident" && l < 5 && matches!(tag, 14 | 15) {
                    // Five FC shards. Each draft layer has Q + KV, O,
                    // then a combined gate/up and three down shards.
                    let groups = |n: u64| (n + 14 - lane as u64) / 15;
                    let panels = if tag == 14 {
                        5 * groups(13) * 13
                    } else {
                        draft_proj += 1;
                        match (draft_proj - 1) % 3 {
                            0 if crate::dflash_hw::native() => groups(12) * 13,
                            0 => (groups(8) + groups(4)) * 13,
                            1 => groups(13) * 8,
                            _ => (groups(78) + 3 * groups(13)) * 13,
                        }
                    };
                    volume = panels * 18432;
                    // FC and KV also see a variable number of committed rows.
                    if tag == 15 {
                        flops = panels * 65536 * 16;
                    }
                } else if tag == 18 && kernel == "lm_head_topk" {
                    let groups = if bank < 5 { 395 } else { 394 };
                    let panels = (groups + 14 - lane as u64) / 15 * 13;
                    volume = panels * 18432;
                    flops = panels * 65536 * 15;
                    if crate::dflash_hw::native_head() {
                        payload_bank = schedule::draft_head(bank as u32).0 as usize;
                    }
                } else if (3..=6).contains(&tag) || tag == 10 {
                    let panels = {
                        let p = if tag == 10 { 4 } else { tag - 3 };
                        let (rows, k) = schedule::shape(p << 26);
                        let groups = (rows / 64 + 7 - bank as u32) / 8;
                        let lane = lane as u32;
                        if pc {
                            if producer {
                                (groups * (k / 512) + 11 - lane) / 12
                            } else {
                                0
                            }
                        } else if decode {
                            let bound = |n| schedule::boundary(n, groups, k / 512, p == 4);
                            bound(lane + 1) - bound(lane)
                        } else {
                            (groups + 14 - lane) / 15 * (k / 512)
                        }
                    };
                    let panel = if kernel == "prefill_long_layer" {
                        schedule::PANEL8
                    } else {
                        18432
                    };
                    volume = u64::from(panels * panel);
                    flops = u64::from(panels) * 65536 * batch;
                } else if tag == 7 && t < 8 {
                    // Logical K+V payload, excluding cache rereads and padding.
                    volume = batch * 2048 / 8;
                }
                if h == coord && cycles > 0 {
                    last = last.max(ts + dur);
                    let first = rel.div_ceil(135000) as usize;
                    let limit = (u64::from(rel) + u64::from(cycles)).div_ceil(135000) as usize;
                    for sample in &mut samples[first..limit] {
                        sample[class] += 1;
                    }
                    if volume > 0 || flops > 0 {
                        let key = (chunk_start, if expand { self.expansion } else { l });
                        let window = layers.entry(key).or_insert((ts, ts + dur, [0; 8], 0));
                        window.0 = window.0.min(ts);
                        window.1 = window.1.max(ts + dur);
                        if let Some(w) = work {
                            for (dst, n) in window.2.iter_mut().zip(w.bytes) {
                                *dst += n;
                            }
                        } else {
                            window.2[payload_bank] += volume;
                        }
                        window.3 += flops;
                    }
                }
                if tag == 25 && h == 1 && !cfg!(muse_stream_expand) {
                    title = "Idle-Lane";
                    color = "rail_idle";
                    class = 5;
                }
                // Per-hart subtracks overlap the tile track. Attribute
                // payload to its coordinator only, and aggregate once.
                if work.is_some() && h != coord {
                    volume = 0;
                    flops = 0;
                }
                if peak || expand {
                    let issued = if h == coord {
                        work.map_or(flops, |w| w.issued)
                    } else {
                        0
                    };
                    fields.push_str(&format!(r#""chunk_start":{chunk_start},"flops":{flops},"issued_flops":{issued},"#));
                }
                let active = if matches!(class, 0 | 1 | 4) { dur } else { 0. };
                let stall = if matches!(class, 2 | 3) { dur } else { 0. };
                let gb = volume as f64 / dur.max(0.001) / 1000.;
                let tf = flops as f64 / dur.max(0.001) / 1e6;
                let layer = if expand { self.expansion } else { l };
                let mut push = |pid: usize, tid: usize, name: &str| {
                    if cycles == 0 {
                        return;
                    }
                    self.pending.push(Event{track:(pid,tid),ts:ns(ts),dur:ns(ts+dur)-ns(ts),
                    body:format!(r#""pid":{pid},"tid":{tid},"ph":"X","name":"{title} · {name}","cat":{cat},"cname":"{color}","args":{{{fields}"layer":{layer},"stage":"{label}","tile_role":"{base} · {job}","bank":{payload_bank},"lane":{lane},"row":{},"col":{},"bytes":{volume},"gb_s":{gb:.3},"tflops":{tf:.4},"active_us":{active:.3},"stall_us":{stall:.3},"util_pct":{}}}"#,t/12,t%12,if active>0.{100}else{0})});
                };
                if h == coord {
                    push(1, t, &stage)
                }
                push(2 + t / 12, t % 12 * 8 + h, &detail);
            }
        }
        if expand {
            self.expansion += 1;
        }
        for (i, v) in samples.iter().enumerate() {
            let ts = start + i as f64 * 100.;
            if ts >= last {
                break;
            }
            self.activity(ts, v);
        }
        self.activity(last, &[0; 6]);
        for (a, b, vol, f) in layers.values() {
            let us = b - a;
            for (ts, scale) in [(*a, 1. / us), (*b, 0.)] {
                self.counter(
                    "DRAM Bandwidth (GB/s)",
                    ts,
                    vol.iter().sum::<u64>() as f64 * scale / 1000.,
                );
                self.counter("Effective TFLOP/s", ts, *f as f64 * scale / 1e6);
                for (i, bytes) in vol.iter().enumerate() {
                    self.counter(
                        &format!("Bank {i} Bandwidth (GB/s)"),
                        ts,
                        *bytes as f64 * scale / 1000.,
                    );
                }
            }
        }
        Ok(())
    }
    fn activity(&mut self, ts: f64, v: &[u32; 6]) {
        self.counter(
            "Active Tensix Tiles (0..120)",
            ts,
            (v[0] + v[1] + v[4]) as f64,
        );
        for (name, n) in METRICS.iter().zip(v) {
            self.counter(name, ts, *n as f64 * 100. / 120.);
        }
    }
    fn drain(&mut self) -> io::Result<()> {
        // Device launches are serial. Merge host spans in timestamp
        // order, keeping only one launch's expanded JSON in memory.
        let mut host = std::mem::take(&mut self.pending);
        sanitize(&mut host);
        let mut host = host.into_iter().peekable();
        for launch in std::mem::take(&mut self.launches) {
            self.parse_launch(&launch)?;
            while host.peek().is_some_and(|e| e.ts <= ns(launch.end)) {
                self.pending.push(host.next().unwrap());
            }
            self.emit()?;
        }
        self.pending.extend(host);
        self.emit()
    }
    fn emit(&mut self) -> io::Result<()> {
        sanitize(&mut self.pending);
        for e in self.pending.drain(..) {
            writeln!(
                self.out,
                r#",{{{},"ts":{}.{:03},"dur":{}.{:03}}}"#,
                e.body,
                e.ts / 1000,
                e.ts % 1000,
                e.dur / 1000,
                e.dur % 1000
            )?;
        }
        Ok(())
    }
    pub fn finish(mut self) -> io::Result<()> {
        self.drain()?;
        self.out.write_all(b"]}\n")?;
        self.out.flush()
    }
}

thread_local! {static ACTIVE:RefCell<Option<PerfettoTracer>>=const{RefCell::new(None)};}
pub fn start(path: impl AsRef<Path>) -> io::Result<()> {
    ACTIVE.set(Some(PerfettoTracer::new(path)?));
    Ok(())
}
pub fn finish() -> io::Result<()> {
    if let Some(t) = ACTIVE.take() {
        t.finish()?
    }
    Ok(())
}
pub fn set_batch(n: usize) {
    ACTIVE.with_borrow_mut(|t| {
        if let Some(t) = t {
            t.batch = n as u64
        }
    });
}
pub fn after_prefill() {
    ACTIVE.with_borrow_mut(|t| {
        if let Some(t) = t {
            t.device = true
        }
    });
}
pub fn timestamp() -> Option<f64> {
    ACTIVE.with_borrow(|t| t.as_ref().map(PerfettoTracer::now))
}
pub fn elapsed(name: &str, start: Option<f64>) {
    if let Some(start) = start {
        ACTIVE.with_borrow_mut(|t| {
            if let Some(t) = t {
                t.span(name, "pipeline", start, t.now() - start, &[])
            }
        });
    }
}
pub fn count(name: &str, value: f64) {
    ACTIVE.with_borrow_mut(|t| {
        if let Some(t) = t {
            t.counter(name, t.now(), value)
        }
    });
}
/// A committed speculative token may be consumed without any new launch.
pub fn has_launches() -> bool {
    ACTIVE.with_borrow(|t| t.as_ref().is_some_and(|t| !t.launches.is_empty()))
}
pub fn step(start: Option<f64>) -> io::Result<()> {
    ACTIVE.with_borrow_mut(|t| {
        if let (Some(t), Some(start)) = (t, start) {
            let end = t.now();
            t.span("decode_step", "pipeline", start, end - start, &[]);
            t.counter("step_tok_s", end, 1e6 / (end - start).max(0.001));
            t.drain()?;
        }
        Ok(())
    })
}
pub(crate) fn launch<R>(
    d: &mut Device,
    name: &str,
    normal: impl FnOnce(&mut Device) -> R,
    profiled: impl FnOnce(&mut Device) -> R,
) -> R {
    launch_at(d, name, 0, normal, profiled)
}
pub(crate) fn launch_at<R>(
    d: &mut Device,
    name: &str,
    pos: u32,
    normal: impl FnOnce(&mut Device) -> R,
    profiled: impl FnOnce(&mut Device) -> R,
) -> R {
    ACTIVE.with_borrow_mut(|active| {
        let Some(t) = active
            .as_mut()
            .filter(|t| t.device || is_wide(name) || name.starts_with("prefill_long_"))
        else {
            return normal(d);
        };
        let start = t.now();
        let result = profiled(d);
        let end = t.now();
        t.span(name, "kernel", start, end - start, &[]);
        t.ingest_device_trace_at(d, start, end, name, pos)
            .expect("Perfetto trace download");
        result
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::J;
    use std::{collections::HashSet, fs};
    #[test]
    fn session_stops_recording_after_finish() {
        let path =
            std::env::temp_dir().join(format!("muse-session-{}.json", std::process::id()));
        assert!(timestamp().is_none());
        start(&path).unwrap();
        let pre = timestamp();
        elapsed("prefill", pre);
        after_prefill();
        for _ in 0..2 {
            let begin = timestamp();
            count("accepted_drafts", 1.);
            step(begin).unwrap();
        }
        finish().unwrap();
        assert!(timestamp().is_none());
        step(timestamp()).unwrap();
        finish().unwrap();
        let j = J::parse(&fs::read_to_string(&path).unwrap());
        fs::remove_file(path).unwrap();
        let names: Vec<_> = j["traceEvents"]
            .arr()
            .iter()
            .filter(|e| e["ph"].s() != "M")
            .map(|e| e["name"].s())
            .collect();
        assert_eq!(
            names,
            [
                "prefill",
                "decode_step",
                "accepted_drafts",
                "step_tok_s",
                "decode_step",
                "accepted_drafts",
                "step_tok_s"
            ]
        );
    }
    #[test]
    fn pc_roles_follow_routing() {
        for b in 0..8 {
            for lane in 0..12 {
                let t = crate::pc_decode::producer(b, lane);
                let (bank, l, index, _) = identity(t as usize, "pc_decode");
                assert_eq!(
                    (bank, l, index),
                    (b as usize, lane as usize, (12 * b + lane) as usize)
                );
            }
            for rank in 0..3 {
                let t = crate::pc_decode::tile(b, rank, 2);
                assert_eq!(
                    identity(t as usize, "pc_head").2,
                    (96 + 3 * b + rank) as usize
                );
            }
        }
    }
    #[test]
    fn partial_crossings() {
        let mut events =
            [(5, 20), (1, 11), (1, 20), (12, 12), (21, 1)].map(|(ts, dur)| Event {
                ts,
                dur,
                track: (1, 0),
                body: String::new(),
            });
        sanitize(&mut events);
        assert_eq!(
            events.map(|e| (e.ts, e.dur)),
            [(1, 20), (1, 11), (5, 7), (12, 9), (21, 1)]
        );
    }
    #[test]
    fn packed_clock() {
        for l in 0..64 {
            for tag in 0..64 {
                let rec = TraceRec::record(u32::MAX - 50, u32::MAX - 12, 19, l, tag);
                assert_eq!(rec.unpack(), (38, 32, l, tag));
                assert_eq!(
                    TraceRec::record(u32::MAX, 4, 3, l, tag).unpack(),
                    (5, MASK * 16, l, tag)
                );
            }
        }
    }
    #[test]
    #[cfg(muse_peak_profiled)]
    fn long_trace_is_complete_and_keeps_only_live_records() {
        let path = std::env::temp_dir().join(format!("muse-long-{}.json", std::process::id()));
        let mut t = PerfettoTracer::new(&path).unwrap();
        let mut buf = vec![0u8; 8 * BANK_BYTES as usize];
        for (slot, data) in buf.as_chunks_mut::<{ STRIDE as usize }>().0.iter_mut().enumerate() {
            data[..4].copy_from_slice(&6u32.to_le_bytes());
            data[6112..6116].copy_from_slice(&(slot as u32).to_le_bytes());
            let mut start = 0;
            for (i, (tag, dt)) in [
                (0, 127),
                (7, 18_010_099),
                (0, 33),
                (3, 30_010),
                (7, 18_010_120),
                (12, 160),
            ]
            .into_iter()
            .enumerate()
            {
                let v = TraceRec::record(0, start, start + dt, 3, tag);
                let off = 8 + 8 * i;
                data[off..off + 4].copy_from_slice(&v.start_rel.to_le_bytes());
                data[off + 4..off + 8].copy_from_slice(&v.packed.to_le_bytes());
                start += dt;
            }
        }
        for i in 0..2 {
            let a = 30000. * i as f64;
            let item = Launch::new(
                buf.clone(),
                a,
                a + 29000.,
                "prefill_long_layer",
                65536 + i * 1024,
                512,
            )
            .unwrap();
            assert_eq!(item.data.len(), 600 * (40 + 8 * 6));
            assert_eq!(item.data[item.stride + item.stride - 32], 1);
            t.launches.push(item);
            t.span("launch", "kernel", a, 29000., &[]);
        }
        t.span("prefill", "host", 0., 60000., &[]);
        t.finish().unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(!raw.contains("Attn ×2"));
        assert!(!raw.contains("QKV-SplitK"));
        let trace = J::parse(&raw);
        let mut prev = 0.;
        let mut positions = vec![];
        let mut per_tile = [0usize; 120];
        for e in trace["traceEvents"].arr() {
            if e["ph"].s() == "M" {
                continue;
            }
            let ts = e["ts"].s().parse::<f64>().unwrap();
            assert!(ts >= prev);
            prev = ts;
            if e["pid"].n() == 1 && e["name"].s().contains("Attention") {
                let tile = e["tid"].n();
                per_tile[tile] += 1;
                if tile == 0 {
                    positions.push(e["args"]["chunk_start"].n());
                }
                assert!(e["dur"].s().parse::<f64>().unwrap() > 13000.);
                assert!(e["args"]["issued_flops"].n() >= e["args"]["flops"].n());
                assert!(e["args"]["flops"].n() > 0);
                assert!(!e["name"].s().contains("Idle"));
            }
        }
        assert_eq!(positions, [65536, 66048, 66560, 67072]);
        assert_eq!(per_tile, [4; 120]);
    }
    #[test]
    fn mesh_round_trip() {
        let path = std::env::temp_dir().join(format!("muse-mesh-{}.json", std::process::id()));
        let mut t = PerfettoTracer::new(&path).unwrap();
        let mut buf = vec![0; 8 * BANK_BYTES as usize];
        assert!(t.parse(&buf, 0., 1., "verify_tree").is_err());
        buf[..4].copy_from_slice(&(CAP + 1).to_le_bytes());
        assert!(t.parse(&buf, 0., 1., "verify_tree").is_err());
        for tile in 0..120u32 {
            for h in 0..5 {
                let off = ((tile % 8) * BANK_BYTES + tile / 8 * TILE + h * STRIDE) as usize;
                let data = &mut buf[off..off + STRIDE as usize];
                data[..4].copy_from_slice(&52u32.to_le_bytes());
                for l in 0..52 {
                    let start = l * 1350 + tile * 5 + h;
                    let r = TraceRec::record(0, start, start + 320, l, 3);
                    let a = 8 + l as usize * 8;
                    data[a..a + 4].copy_from_slice(&r.start_rel.to_le_bytes());
                    data[a + 4..a + 8].copy_from_slice(&r.packed.to_le_bytes());
                }
            }
        }
        t.parse(&buf, 100., 153., "verify_tree").unwrap();
        t.span("a\"b", "host", 0., 1., &[("k", "\n")]);
        t.counter("tree_budget", 3., 15.);
        t.finish().unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        eprintln!("synthetic mesh bytes={}", raw.len());
        let j = J::parse(&raw);
        let mut names = HashSet::new();
        let mut prev = 0.;
        let mut spans = 0;
        for e in j["traceEvents"].arr() {
            if e["name"].s() == "thread_name" {
                names.insert((e["pid"].n(), e["tid"].n(), e["args"]["name"].s().to_owned()));
            }
            if e["ph"].s() == "M" {
                continue;
            }
            let ts = e["ts"].s().parse::<f64>().unwrap();
            assert!(ts >= prev && e["dur"].s().parse::<f64>().unwrap() >= 0.);
            prev = ts;
            let pid = e["pid"].n();
            let tid = e["tid"].n();
            if pid != 0 {
                spans += 1;
                let key = if pid == 1 {
                    tid * 5
                } else {
                    ((pid - 2) * 12 + tid / 8) * 5 + tid % 8
                };
                assert!(((ts - 100.).fract() * 1350. - key as f64).abs() < 0.7);
            }
        }
        assert_eq!(spans, 720 * 52);
        assert_eq!(names.len(), 722);
        for t in 0..120 {
            assert!(names.contains(&(
                1,
                t,
                format!("Tile {t:03} [{}]", identity(t, "verify_tree").3)
            )));
            for (h, name) in HART.iter().enumerate() {
                assert!(names.contains(&(
                    2 + t / 12,
                    t % 12 * 8 + h,
                    format!("T{t:03} {name}")
                )));
            }
        }
    }
}
