pub use crate::checkpoint::CardCheckpoint;
use crate::{
    fast_loader, kernels,
    safetensors::{H, Model, V},
    schedule::*,
};
use std::time::Instant;
use tt_bare::{Device, Memory};
#[cfg(test)]
#[path = "peak_power.rs"]
pub(crate) mod power;
#[cfg(muse_compressed_prompt)]
#[path = "peak_embed.rs"]
mod embed;

fn prompt_flag(compressed: bool) -> u32 {
    #[cfg(muse_compressed_prompt)]
    if compressed {
        return embed::FLAG;
    }
    debug_assert!(!compressed);
    0
}

#[path = "peak_pace.rs"]
mod pace;
#[path = "peak_policy.rs"]
mod policy;
#[path = "peak_host.rs"]
mod host_read;
// Both the striped and reference X layouts use the same 64-slot window.
#[allow(dead_code)] // The device also includes the row pipeline descriptors.
#[path = "peak_stripe.rs"]
mod stripe;
pub struct Card {
    pub(crate) device: Device,
    pub(crate) million: bool,
    pub(crate) vision_resident: bool,
    #[cfg(muse_peak_million)]
    peak_million: bool,
    embedding_lut: Vec<f32>,
    prefill_buffer: Vec<u8>,
    tail_kernel: TailKernel,
    pub(crate) pos: usize,
    pub(crate) packed_prefix: usize,
    pub(crate) compact_prefix: usize,
    times: [u64; 5],
    calls: usize,
    reused_chunks: usize,
    expansion: std::time::Duration,
    pub taps: bool,
    pub(crate) tap_start: usize,
    pub(crate) pending_taps: Vec<f32>,
    pub greedy: bool,
    defer_download: bool,
    pub token: Option<usize>,
    upload: std::time::Duration,
    pacer: Option<pace::Pacer>,
}
fn crossover() -> usize {
    match std::env::var("MUSE_CROSSOVER").as_deref() {
        Ok("1") => 1,
        Ok("256") => 256,
        Ok("512") => 512,
        Ok("1024") => 1024,
        _ => 768,
    }
}
// Only the old Perfetto image has the unstriped, expanded input ABI.
fn legacy_prefill_trace() -> bool {
    !cfg!(muse_peak_profiled) && crate::perfetto::timestamp().is_some()
}

fn v2_enabled() -> bool {
    std::env::var("MUSE_PREFILL_V2").as_deref() == Ok("1")
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum TailKernel {
    Reference,
    Sfpu,
}
impl TailKernel {
    fn configured() -> Self {
        match std::env::var("MUSE_PREFILL_TAIL").as_deref() {
            Ok("sfpu") => Self::Sfpu,
            Err(_) if cfg!(muse_peak) => Self::Sfpu,
            Err(_) => Self::Reference,
            Ok("serial") => Self::Reference,
            _ => panic!("MUSE_PREFILL_TAIL must be serial or sfpu"),
        }
    }
}
fn fidelity() -> u32 {
    match std::env::var("MUSE_MLP").as_deref() {
        Ok("M1") => 1,
        Ok("M2") => 2,
        Ok("H3") => 0,
        Ok("H") | Err(_) => 3,
        Ok(_) => panic!("MUSE_MLP must be H, H3, M1 or M2"),
    }
}
pub fn resolve_wide(raw: Option<&str>) -> &'static str {
    match raw {
        None | Some("B") => "B",
        Some("A") => "A",
        Some("baseline" | "0" | "off") => "baseline",
        Some(_) => panic!("MUSE_WIDE must be B, A, or baseline"),
    }
}
pub fn wide_mode_name() -> &'static str {
    resolve_wide(std::env::var("MUSE_WIDE").ok().as_deref())
}
fn wide_mode(fidelity: u32) -> u32 {
    match wide_mode_name() {
        "baseline" => fidelity << 29,
        "A" => (1 << 18) | (1 << 29),
        "B" => (1 << 18) | (2 << 29),
        _ => unreachable!(),
    }
}

#[test]
fn wide_mode_defaults_to_b_and_supports_opt_out() {
    assert_eq!(resolve_wide(None), "B");
    assert_eq!(resolve_wide(Some("B")), "B");
    assert_eq!(resolve_wide(Some("A")), "A");
    assert_eq!(resolve_wide(Some("baseline")), "baseline");
    assert_eq!(resolve_wide(Some("0")), "baseline");
    assert_eq!(resolve_wide(Some("off")), "baseline");
}
fn million_mode(fidelity: u32) -> u32 {
    let mode = wide_mode(fidelity);
    (mode & (3 << 29)) | if mode & (1 << 18) != 0 { BFP_PROJ_1M } else { 0 }
}

impl Card {
    fn million_wide(&self) -> bool {
        #[cfg(muse_peak_million)]
        { self.peak_million && !v2_enabled() }
        #[cfg(not(muse_peak_million))]
        { false }
    }

    /// Only the last window of a prompt can affect the next draft. The
    /// optional 2D prefill image has no mailbox space for a tap path.
    pub fn configure_taps(&mut self, enable: bool, prompt_len: usize) -> bool {
        self.configure_taps_range(enable, 0, prompt_len)
    }
    fn compressed_prompt(&self) -> bool {
        cfg!(muse_compressed_prompt) && !self.million && !v2_enabled()
            && std::env::var("MUSE_PREFILL_EMBED").as_deref()!=Ok("0")
            && !legacy_prefill_trace()
    }
    fn prefill_dma(&self) -> bool {
        policy::enabled(cfg!(muse_peak), std::env::var("MUSE_PREFILL_DMA").ok().as_deref())
            && self.device.host_dma_capacity().is_some_and(|n| n >= host_read::CAP)
    }

    fn prefill_logits(&mut self) -> Vec<f32> {
        if !self.prefill_dma() {
            return self.read(LOGITS,V);
        }
        let download = crate::perfetto::timestamp();
        let mut result = vec![0.; V];
        host_read::download(&mut self.device, LOGITS, V, 1, &mut result, 1,
            #[cfg(test)]
            |_, count, stats, probes| power::record_stats(stats, probes, "logits_dma", 52, self.pos-1, count, None),
        );
        crate::perfetto::elapsed("pcie_download", download);
        result
    }

    // Preserve the row-major [token, layer, channel] DFlash history.
    // Reading one whole layer at a time avoids a separate BAR transaction
    // for each of up to 10,240 retained tap rows.
    fn prefill_tap(&mut self, address: u32, dst: usize, rows: usize) {
        if rows==0 { return }
        let download = crate::perfetto::timestamp();
        if self.prefill_dma() {
            host_read::download(&mut self.device, address, H, rows, &mut self.pending_taps[dst..], 5,
                #[cfg(test)]
                |first, count, stats, probes| {
                    let layer = 1 + 12 * (dst / H % 5) as u32;
                    let pos = self.tap_start + dst / (5 * H) + first;
                    power::record_stats(stats, probes, "tap_dma", layer, pos, count, None);
                },
            );
            crate::perfetto::elapsed("pcie_download", download);
        } else {
            let values = self.read(address, rows*H);
            for (j,values) in values.as_chunks::<H>().0.iter().enumerate() {
                let begin = dst + j*5*H;
                self.pending_taps[begin..begin+H].copy_from_slice(values);
            }
        }
    }

    pub fn pending_taps_rows(&self) -> usize {
        self.pending_taps.len() / (5 * H)
    }
    pub fn configure_taps_range(&mut self, enable: bool, reused: usize, prompt_len: usize) -> bool {
        self.tap_start = reused.max(prompt_len.saturating_sub(2048));
        self.taps = enable && (self.million || !v2_enabled() || prompt_len - reused < 512);
        if !self.taps || prompt_len - reused >= 2048 {
            self.pending_taps.clear();
        }
        self.taps
    }

    /// Consume complete 512-token chunks. A partial tail stays on batch().
    pub fn long_prefix(&mut self, m: &Model<'_>, ids: &[usize]) -> (usize, Vec<f32>) {
        let base = self.pos;
        let wide = wide_mode_name();
        let optimized = cfg!(all(muse_peak, muse_seed_layer))
            && (!self.million || self.million_wide());
        let v2 = v2_enabled();
        if base != 0 && (!policy::can_append(optimized, Some(wide), v2, base, self.packed_prefix)
            || legacy_prefill_trace() || (self.taps && self.tap_start < base))
        {
            return (0, vec![]);
        }
        if !policy::long(
            optimized,
            Some(wide),
            self.million,
            v2,
            ids.len(),
            std::env::var("MUSE_PREFILL_LONG").ok().as_deref(),
        ) {
            return (0, vec![]);
        }
        assert!(ids.len() <= self.limit() - base);
        let n = ids.len() / 512 * 512;
        let mode = if self.million { million_mode(fidelity()) } else { wide_mode(fidelity()) };
        if self.taps {
            self.pending_taps
                .resize((base+n).saturating_sub(self.tap_start) * 5 * H, 0.);
        }
        #[cfg(muse_grouped_long)]
        let limit = std::env::var("MUSE_PREFILL_GROUP").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
        let compressed=self.compressed_prompt();
        if let Some(pacer) = &mut self.pacer { pacer.begin_prompt(); }
        for (window, part) in ids[..n].chunks(LONG_CHUNKS as usize * 512).enumerate() {
            let window_start = base + window * LONG_CHUNKS as usize * 512;
            let start = Instant::now();
            for (i, chunk) in part.as_chunks::<512>().0.iter().enumerate() {
                let slot = stripe::x_slot((window_start + i * 512) as u32);
                #[cfg(muse_compressed_prompt)]
                if compressed {
                    embed::pack(m.m[0],chunk,&self.embedding_lut,&mut self.prefill_buffer,8);
                    let n=embed::chunk_bytes(8) as usize;
                    for (bank,buf) in self.prefill_buffer[..8*n].chunks_exact(n).enumerate() {
                        unsafe {
                            self.device.write_memory(Memory::Gddr(bank),(X_LONG+slot*64*HIDDEN) as usize,buf).unwrap()
                        }
                    }
                    continue;
                }
                // Use the same bank order for the ordinary and measured kernels.
                #[cfg(muse_striped_x)]
                if !legacy_prefill_trace() {
                    let ordered = stripe::bank_order(chunk);
                    prefill_embeddings(m.m[0], &ordered, &self.embedding_lut, &mut self.prefill_buffer);
                    for (bank, buf) in self.prefill_buffer.as_chunks::<{ 64 * HIDDEN as usize }>().0.iter().enumerate() {
                        let (_, idx) = stripe::bank_row(slot, bank as u32);
                        unsafe {
                            self.device.write_memory(
                                Memory::Gddr(bank),
                                (X_LONG + idx * HIDDEN) as usize,
                                buf,
                            ).unwrap()
                        }
                    }
                    continue;
                }
                prefill_embeddings(m.m[0], chunk, &self.embedding_lut, &mut self.prefill_buffer);
                let (bank, addr) = long_x(slot);
                unsafe {
                    self.device
                        .write_memory(
                            Memory::Gddr(bank as usize),
                            addr as usize,
                            &self.prefill_buffer,
                        )
                        .unwrap()
                }
            }
            self.upload += start.elapsed();
            #[cfg(muse_seed_layer)]
            let seed=part.len()>512 && !legacy_prefill_trace() &&
                std::env::var("MUSE_PREFILL_SEED").as_deref()!=Ok("0");
            #[cfg(not(muse_seed_layer))]
            let seed=false;
            for l in 0..52 {
                // Seed expands O/FFN during their products, so it cannot
                // exit after KV. Expand separately on the terminal layer.
                let seed = seed && (l != 51 || !cfg!(muse_grouped_long));
                if !seed {
                let expand_start = Instant::now();
                crate::perfetto::launch(
                    &mut self.device,
                    "prefill_long_expand",
                    |d| {
                        #[cfg(muse_stream_expand)]
                        {
                            // Twelve workers per bank, direct NoC paths to
                            // the two closest GDDR ports. See peak_layer.
                            kernels::prefill_stream_expand(d,&[l | (2<<14);120]).unwrap()
                        }
                        #[cfg(not(muse_stream_expand))]
                        kernels::prefill_long_expand(d, &[l; 120]).unwrap()
                    },
                    |d| kernels::prefill_long_expand_trace(d, &[l; 120]).unwrap(),
                );
                self.expansion += expand_start.elapsed();
                #[cfg(test)]
                power::record(&self.device,"expand",l,window_start,0,None);
                }
                let mut i = 0;
                while i < part.len()/512 {
                    let pos = window_start + i * 512;
                    #[cfg(muse_grouped_long)]
                    let count = stripe::group_width(pos as u32,(part.len()/512-i) as u32,
                        (self.taps && matches!(l,1 | 13 | 25 | 37 | 49))
                            || legacy_prefill_trace() || cfg!(muse_phase_profile),limit) as usize;
                    #[cfg(not(muse_grouped_long))]
                    let count = 1;
                    let count = if seed && i==0 {1}else{count};
                    let last = l == 51 && pos + count * 512 == base + ids.len();
                    let capture = self.taps
                        && pos + 512 > self.tap_start
                        && matches!(l, 1 | 13 | 25 | 37 | 49);
                    let arg = if self.million {
                        layer_arg_1m(pos as u32, count as u32, l, capture, last, mode)
                    } else { mode
                        | pos as u32
                        | (count as u32 - 1)
                        | ((l + 1) << 19)
                        | prompt_flag(compressed && l==0)
                        | ((last as u32) << 27)
                        | ((capture as u32) << 25) };
                    #[cfg(all(muse_peak_million, muse_seed_layer))]
                    let hybrid = if self.million {
                        let image = if seed && i == 0 {
                            kernels::prefill_seed_layer_1m_image()
                        } else {
                            #[cfg(muse_global_exp)]
                            if l % 4 == 3 {
                                kernels::prefill_global_1m_image()
                            } else {
                                kernels::prefill_long_layer_1m_image()
                            }
                            #[cfg(not(muse_global_exp))]
                            kernels::prefill_long_layer_1m_image()
                        };
                        let mut job = unsafe {
                            self.device.prepare_kernel(tt_bare::Tiles::ALL, image).unwrap()
                        };
                        Some(job.run_with_timeout(&[arg; 120], host_read::million_timeout(pos)).unwrap())
                    } else { None };
                    #[cfg(not(all(muse_peak_million, muse_seed_layer)))]
                    let hybrid = None;
                    let mut status = hybrid.unwrap_or_else(|| crate::perfetto::launch_at(
                        &mut self.device,
                        if seed && i == 0 { "prefill_seed_layer" } else { "prefill_long_layer" },
                        pos as u32,
                        |d| {
                            #[cfg(muse_seed_layer)]
                            if seed && i==0 {return kernels::prefill_seed_layer(d,&[arg;120]).unwrap();}
                            kernels::prefill_long_layer(d, &[arg; 120]).unwrap()
                        },
                        |d| {
                            #[cfg(all(muse_seed_layer,muse_peak_profiled))]
                            if seed && i==0 {return kernels::prefill_seed_layer_trace(d,&[arg;120]).unwrap();}
                            kernels::prefill_long_layer_trace(d, &[arg; 120]).unwrap()
                        },
                    ));
                    if self.million {
                        self.times[1] += host_read::take_attention_high(&mut status[0]);
                    }
                    #[cfg(test)]
                    power::record(&self.device,if seed && i == 0 {"seed"} else {"layer"},
                                  l,pos,count*512,Some(&status));
                    #[cfg(muse_phase_profile)]
                    if matches!(l,0 | 3 | 48 | 51) && (i==0 || i==part.len()/512-1) {
                        self.phase_dump(pos,l as usize,1);
                    }
                    if capture {
                        let index = l / 12;
                        let first = self.tap_start.saturating_sub(pos);
                        let dst = ((pos + first - self.tap_start) * 5 + index as usize) * H;
                        self.prefill_tap(TRACE+(index*512+first as u32)*HIDDEN,dst,512-first);
                    }
                    for (s, v) in self.times.iter_mut().zip(status[0]) {
                        *s += v as u64;
                    }
                    i+=count;
                    if self.pacer.is_some() && (i < part.len()/512 || l != 51 || window_start + part.len() < base + n) {
                        pace::Pacer::between_launches(&mut self.pacer);
                    }
                }
            }
            self.calls += part.len() / 512;
            // One compressed weight pass per window, not per chunk.
            self.reused_chunks += part.len() / 512 - 1;
        }
        self.pos = base + n;
        self.packed_prefix = base + n;
        self.token = None;
        if n != ids.len() {
            return (n, vec![]);
        }
        let greedy = if self.greedy {
            assert!(m.m[1].global.is_finite() && m.m[1].global != 0.);
            1 << 31 | ((m.m[1].global < 0.) as u32) << 29
        } else {
            0
        };
        let head = kernels::forward(&mut self.device, &[greedy | 1 << 30 | 1 << 27; 120]).unwrap();
        #[cfg(test)]
        power::record(&self.device,"head",52,base+n-1,1,None);
        self.times[4] += head[0][4] as u64;
        self.token = self.greedy.then_some(head[119][1] as usize);
        (
            n,
            if self.greedy {
                vec![]
            } else {
                self.prefill_logits()
            },
        )
    }

    pub fn load(m: &Model<'_>) -> Self {
        Self::load_with_kv(m, false)
    }
    pub(crate) fn uses_fp32_decode(&self, end: usize) -> bool {
        !self.million && end <= crossover() && std::env::var_os("MUSE_BF16_KV").is_none()
    }
    pub(crate) fn tree_format(&self) -> u32 {
        if self.million {
            2
        } else if self.pos > 256 || self.pos >= crossover() || self.packed_prefix != 0 {
            1
        } else {
            0
        }
    }
    pub(crate) fn prepare_tree_prefix(&mut self) {
        if self.tree_format() == 1 && self.packed_prefix != self.pos {
            assert!(self.pos < 1152);
            kernels::seed(&mut self.device, &[self.pos as u32; 120]).unwrap();
            self.packed_prefix = self.pos;
        }
    }
    pub(crate) fn limit(&self) -> usize {
        if self.million {
            CTX_1M as usize
        } else {
            crate::safetensors::CTX
        }
    }
    pub fn load_with_kv(m: &Model<'_>, million: bool) -> Self {
        let mut device = Device::open().unwrap();
        let start = Instant::now();
        unsafe {
            fast_loader::load(&mut device, m).unwrap();
        }
        eprintln!("load_s={:.4}", start.elapsed().as_secs_f32());

        device.set_kernel_reuse(true);
        // Initialize persistent mesh barriers and leave short Decode resident.
        kernels::forward(&mut device, &[0; 120]).unwrap();
        Self {
            device,
            million,
            vision_resident: false,
            #[cfg(muse_peak_million)]
            peak_million: million && policy::enabled(
                cfg!(muse_peak), std::env::var("MUSE_PREFILL_1M").ok().as_deref(),
            ),
            embedding_lut: crate::nvfp4::lut(),
            // Reuse one host upload buffer across wide Prefill chunks.
            prefill_buffer: vec![0xff; 512 * H * 4],
            tail_kernel: TailKernel::configured(),
            pos: 0,
            packed_prefix: 0,
            compact_prefix: 0,
            times: [0; 5],
            calls: 0,
            reused_chunks: 0,
            expansion: Default::default(),
            taps: false,
            tap_start: 0,
            pending_taps: vec![],
            greedy: false,
            defer_download: false,
            token: None,
            upload: Default::default(),
            pacer: pace::Pacer::enabled(),
        }
    }
    pub(crate) fn read(&mut self, a: u32, n: usize) -> Vec<f32> {
        let download = crate::perfetto::timestamp();
        let mut buf = vec![0; 4 * n];
        unsafe {
            self.device
                .read_memory(Memory::Gddr(0), a as usize, &mut buf)
                .unwrap();
        }
        crate::perfetto::elapsed("pcie_download", download);
        buf.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }
    pub fn trace(&mut self, l: usize, i: usize) -> Vec<f32> {
        self.read(TRACE + (l * TRACE_ROWS as usize + i) as u32 * HIDDEN, H)
    }
    /// Repeat a distinct panel per bank. The CPU folds equal rows by
    /// multiplicity so even the full-context reference stays inexpensive.
    pub fn verify_flash(&mut self) {
        use crate::{cpu_ref::compare, fpu_attn::append8};
        let mut seed = 3987u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 24) as i32 - 128) as f32 / 64.
        };
        let mut panels = vec![0u8; 8 * 17408];
        let kv: Vec<f32> = (0..8 * 64 * 256).map(|_| sample()).collect();
        for (bank, panel) in panels.as_chunks_mut::<17408>().0.iter_mut().enumerate() {
            for r in 0..64 {
                let i = (bank * 64 + r) * 256;
                append8(panel, r, &kv[i..i + 128], &kv[i + 128..i + 256]);
            }
        }
        let mut decoded = kv.clone();
        if self.million {
            for bank in 0..8 {
                let mut panel = [0; BLOCK_BFP4 as usize];
                for r in 0..64 {
                    let i = (bank * 64 + r) * 256;
                    crate::kv_bfp4::append4(&mut panel, r, &kv[i..i + 128], &kv[i + 128..i + 256]);
                }
                crate::kv_bfp4::unpack_panel(&panel, &mut decoded[bank * 16384..][..16384]);
                panels.extend(panel);
            }
        }
        self.seed_panels(&panels);
        let x: Vec<f32> = (0..8192).map(|_| sample()).collect();
        unsafe {
            self.device
                .write_memory(
                    Memory::Gddr(0),
                    INPUT as usize,
                    &x.iter()
                        .copied()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
        }
        let mut passed = true;
        for phases in [2, 1] {
            for pos in [512u32, 4096, 32768, 262140, 1048572] {
                if pos as usize >= self.limit() {
                    continue;
                }
                for l in [2, 3] {
                    let four = self.million && l == 3;
                    if four && phases != 1 {
                        continue;
                    }
                    let mut original_cos = 1f32;
                    let a = if self.million {
                        check_arg_1m(pos, l, phases)
                    } else {
                        pos | l << 18 | (phases - 1) << 29
                    };
                    let launch = if self.million {
                        kernels::step_attention_bfp4
                    } else {
                        kernels::step_attention
                    };
                    launch(&mut self.device, &[a; 120]).unwrap();
                    let start = std::time::Instant::now();
                    for _ in 0..32 {
                        launch(&mut self.device, &[a; 120]).unwrap();
                    }
                    let us = start.elapsed().as_secs_f32() * 1e6 / 32.;
                    println!("warm_launch_us={us:.3} phases={phases} layer={l} pos={pos}");
                    let got = self.read(LOGITS, 4096);
                    let mut worst = 1f32;
                    let mut max_abs = 0f32;
                    for h in 0..32 {
                        let reference = |kv: &[f32]| {
                            let q = &x[h * 128..h * 128 + 128];
                            let first = if l == 3 { 0 } else { pos.saturating_sub(2047) };
                            let mut scores = Vec::new();
                            for p in first..=(first + 255).min(pos) {
                                let bank = packed_bank(l, h as u32 / 16, p / 64);
                                let i = (bank * 64 + p % 64) as usize * 256;
                                let score = q
                                    .iter()
                                    .zip(&kv[i..i + 128])
                                    .map(|(a, b)| a * b)
                                    .sum::<f32>()
                                    / 128f32.sqrt();
                                scores.push((score, 1 + (pos - p) / 256, i));
                            }
                            let m = scores.iter().map(|s| s.0).fold(f32::NEG_INFINITY, f32::max);
                            let mut out = [0f32; 128];
                            let mut sum = 0.;
                            for (s, n, i) in scores {
                                let w = (s - m).exp() * n as f32;
                                sum += w;
                                for (j, v) in out.iter_mut().enumerate() {
                                    *v += w * kv[i + 128 + j];
                                }
                            }
                            for (j, v) in out.iter_mut().enumerate() {
                                *v /= sum * (1. + (-x[4096 + h * 128 + j]).exp());
                            }
                            out
                        };
                        let out = if four {
                            let original = reference(&kv);
                            original_cos = original_cos
                                .min(compare(&original, &got[h * 128..h * 128 + 128]).1);
                            reference(&decoded)
                        } else {
                            reference(&kv)
                        };
                        let (err, cos) = compare(&out, &got[h * 128..h * 128 + 128]);
                        max_abs = max_abs.max(err);
                        assert!(cos.is_finite());
                        worst = worst.min(cos);
                    }
                    println!(
                        "{} phases={phases} layer={l} pos={pos} min_head_cos={worst:.8} max_abs={max_abs:.8}",
                        if four {
                            "BFP4 (FP32 on decoded KV)"
                        } else {
                            "BFP8"
                        }
                    );
                    if four {
                        println!("BFP4 vs original FP32 min_head_cos={original_cos:.8}");
                    }
                    let ok = if four {
                        worst >= 0.995 && max_abs < 0.05
                    } else {
                        worst >= 0.9999 && max_abs < 0.02
                    };
                    // Always measure the experimental BFP8 LoFi path. Production
                    // uses two phases for BFP8 (including SWA) and one for BFP4.
                    let production = kv_matrix(kv_bytes(self.million, l), ATTENTION_PHASES).1;
                    if phases == production || std::env::var_os("MUSE_VERIFY_ALL_PHASES").is_some()
                    {
                        passed &= ok;
                    } else if !ok {
                        eprintln!(
                            "diagnostic BFP8 LoFi outside production tolerance at layer={l} pos={pos}"
                        );
                    }
                }
            }
        }
        assert!(passed);
        println!("PASS flash attention at production fidelity");
    }
    fn seed_bytes(&self) -> usize {
        8 * (BLOCK + if self.million { BLOCK_BFP4 } else { 0 }) as usize
    }
    fn seed_panels(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.seed_bytes());
        unsafe {
            self.device
                .write_memory(Memory::Gddr(0), INPUT as usize, bytes)
                .unwrap();
        }
        let launch = if self.million {
            kernels::seed_bfp4_1m
        } else {
            kernels::seed
        };
        launch(&mut self.device, &[1 << 31; 120]).unwrap();
    }
    #[cfg(test)]
    pub(crate) fn seed_dummy_prefix(&mut self, n: usize) -> Vec<u8> {
        assert_eq!(self.pos, 0);
        assert!(n > 0 && n < self.limit() && n.is_multiple_of(64));
        // Reuse the nonzero, per-bank packed KV used by the independent
        // tail and million correctness checks. No past token was evaluated.
        let panels = tail_tests::history_seed(self.million);
        self.seed_panels(&panels);
        self.pos = n;
        self.packed_prefix = n;
        panels
    }
    #[cfg(test)]
    pub(crate) fn seed_empty_window(&mut self, n: usize) {
        assert!(self.million && n < self.limit() && n.is_multiple_of(64));
        self.seed_panels(&vec![0; self.seed_bytes()]);
        self.pos = n;
        self.packed_prefix = n;
    }
    /// Measure decode on a synthetic zero KV window. Start with the
    /// last 2048 zero taps, matching the draft sliding attention window.
    pub fn bench_tree_context(
        &mut self,
        m: &Model<'_>,
        n: usize,
        count: usize,
        session: &mut crate::dflash_hw::Session,
    ) {
        assert!(n >= 2048 && n < self.limit() && count > 0 && count <= self.limit() - n);
        self.reset();
        assert!(self.configure_taps(true, n));
        self.seed_panels(&vec![0; self.seed_bytes()]);
        self.pos = n;
        self.packed_prefix = n;
        self.pending_taps.resize(2048 * 5 * H, 0.);
        let mut id = 200000;
        let start = Instant::now();
        for _ in 0..count {
            session.decode(self, m, id);
            id = self.token.unwrap();
            assert!(id < V);
        }
        let sec = start.elapsed().as_secs_f64();
        session.finish();
        session.report();
        assert_eq!(self.pos, n + count);
        println!(
            "context={n} steps={count} decode_tok/s={:.4} ms/step={:.4}",
            count as f64 / sec,
            sec * 1000. / count as f64
        );
    }
    pub fn bench_context(&mut self, m: &Model<'_>, n: usize, count: usize) {
        assert!(n > 0 && n < self.limit() && count > 0);
        let mut elapsed = std::time::Duration::ZERO;
        let mut left = count;
        while left > 0 {
            self.reset();
            let mut id = 200000;
            if n < 256 {
                for _ in 0..n {
                    self.batch(m, &[id], true, false, false);
                    id = self.token.unwrap();
                }
                self.times = [0; 5];
                self.calls = 0;
                self.reused_chunks = 0;
                self.expansion = Default::default();
                self.upload = Default::default();
            } else {
                if !self.million && n < crossover() {
                    kernels::seed(&mut self.device, &[1 << 30 | n as u32; 120]).unwrap();
                } else {
                    self.seed_panels(&vec![0; self.seed_bytes()]);
                }
                self.pos = n;
                self.packed_prefix = n;
            }
            let steps = left.min(self.limit() - n);
            let start = Instant::now();
            for _ in 0..steps {
                self.batch(m, &[id], true, false, false);
                id = self.token.unwrap();
            }
            elapsed += start.elapsed();
            left -= steps;
        }
        let sec = elapsed.as_secs_f32();
        self.report("decode", sec);
        println!(
            "context={n} steps={count} decode_tok/s={:.4} ms/step={:.4}",
            count as f32 / sec,
            sec * 1000. / count as f32
        );
    }
    pub fn reset(&mut self) {
        self.taps = false;
        self.tap_start = 0;
        self.pending_taps.clear();
        self.pos = 0;
        self.packed_prefix = 0;
        self.compact_prefix = 0;
        self.token = None;
    }

    /// Width of the next cancellable B=1 prefill chunk, including continuations.
    pub fn prefill_width(pos: usize, remaining: usize) -> usize {
        Self::prefill_width_for(pos, remaining, TailKernel::configured())
    }
    fn prefill_width_for(pos: usize, remaining: usize, kernel: TailKernel) -> usize {
        let width = if !pos.is_multiple_of(64) {
            64 - pos % 64
        } else if pos < 256 && (pos != 0 || remaining < 512) {
            // Keep the first two short chunks in FP32. A fresh 256-wide
            // packed launch rounds differently from an extension at 128.
            128
        } else if remaining >= 512 {
            512
        } else if remaining >= 256 {
            256
        } else {
            128
        };
        let width = remaining.min(width);
        // A packed serial tail can yield back to the server between direct
        // launches. Fold a short leading alignment into the same group only
        // when no further 128/256/512-wide launch would be displaced.
        if kernel == TailKernel::Sfpu && width < 128 && pos >= crossover() {
            let available = if remaining <= 128 { remaining } else { width };
            return crate::prefill_tail::sfpu_tail_width(pos, available, 0);
        }
        width
    }

    /// Append a prompt suffix. With device argmax the prediction is in self.token.
    pub fn prefill_prompt(&mut self, m: &Model<'_>, ids: &[usize], need_logits: bool) -> Vec<f32> {
        self.greedy = !need_logits;
        if self.pos != 0 && ids.len() >= 2048 {
            let (consumed, logits) = self.long_prefix(m, ids);
            if consumed == ids.len() {
                return logits;
            }
            return self.prefill_rows(m, &ids[consumed..], true, &[]);
        }
        self.prefill_rows(m, ids, true, &[])
    }

    fn prefill_rows(
        &mut self,
        m: &Model<'_>,
        mut ids: &[usize],
        logits: bool,
        rows: &[(usize, &[f32])],
    ) -> Vec<f32> {
        assert!(!ids.is_empty() && ids.len() <= self.limit() - self.pos);
        loop {
            let width = Self::prefill_width_for(self.pos, ids.len(), self.tail_kernel);
            let (chunk, rest) = ids.split_at(width);
            let z = self.batch_inner(m, chunk, logits && rest.is_empty(), false, false, rows);
            #[cfg(test)]
            if self.million && self.pos.is_multiple_of(16384)
                && let Some(path) = std::env::var_os("PEAK_PROGRESS")
            {
                use std::io::Write;
                let mut log = std::fs::OpenOptions::new().append(true).create(true).open(path).unwrap();
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
                writeln!(log, "{} {} {:?}", now.as_nanos(), self.pos, self.times).unwrap();
            }
            if rest.is_empty() {
                return z;
            }
            ids = rest;
        }
    }

    /// The callback may decline without advancing the RNG. Full logits
    /// remain available until the next decode, including on list overflow.
    pub fn candidate_step(
        &mut self,
        m: &Model<'_>,
        token: usize,
        select: impl FnOnce(Vec<(usize, f64)>) -> Option<usize>,
    ) -> Vec<f32> {
        self.defer_download = true;
        self.decode_step(m, token, true);
        self.defer_download = false;
        kernels::candidates(&mut self.device, &[1; 120]).unwrap();
        let row = self.read(INPUT, 1792);
        let count = row[0].to_bits() as usize;
        let check = std::env::var_os("MUSE_SAMPLE_CHECK").is_some();
        let full = check.then(|| self.read(LOGITS, V));
        if (1..=888).contains(&count) && row[1].is_finite() && row[1] >= 1. {
            let pairs: Vec<_> = row[16..16 + count * 2].as_chunks::<2>().0.iter()
                .map(|p| (p[0].to_bits() as usize, p[1] as f64))
                .collect();
            if let Some(z) = &full {
                let peak = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = z.iter().map(|&x| ((x as f64) - peak as f64).exp()).sum();
                assert_eq!(peak, row[2]);
                assert!((sum - row[1] as f64).abs() < sum * 0.0001);
                let expected: Vec<_> = z.iter().enumerate()
                    .filter(|&(_, x)| *x - peak >= -7.)
                    .map(|(i, &x)| (i, x as f64)).collect();
                assert_eq!(pairs, expected);
                eprintln!("candidates={count} device_sum={} reference_sum={sum}", row[1]);
            }
            self.token = select(pairs);
        }
        if self.token.is_some() { return vec![]; }
        if check { eprintln!("candidate fallback count={count}"); }
        full.unwrap_or_else(|| self.read(LOGITS, V))
    }

    /// Consume one sampled token and predict its successor.
    pub fn decode_step(&mut self, m: &Model<'_>, token: usize, need_logits: bool) -> Vec<f32> {
        self.greedy = !need_logits;
        self.batch(m, &[token], true, false, false)
    }

    pub fn batch(
        &mut self,
        m: &Model<'_>,
        ids: &[usize],
        logits: bool,
        trace: bool,
        one: bool,
    ) -> Vec<f32> {
        self.batch_inner(m, ids, logits, trace, one, &[])
    }
    /// Override patch rows at absolute sequence positions, including across
    /// internal chunk splits. Other positions use normal text lookup.
    pub fn prefill_with_vision_embeddings(
        &mut self,
        m: &Model<'_>,
        ids: &[usize],
        logits: bool,
        rows: &[(usize, &[f32])],
    ) -> Vec<f32> {
        self.batch_inner(m, ids, logits, false, false, rows)
    }
    fn batch_inner(
        &mut self,
        m: &Model<'_>,
        ids: &[usize],
        logits: bool,
        trace: bool,
        one: bool,
        rows: &[(usize, &[f32])],
    ) -> Vec<f32> {
        // Only replace jobs whose established implementation iterates
        // Decode. In the 1M pool a longer aligned job is first split into
        // whole 128-row images and a final short suffix.
        let n = ids.len();
        let aligned = self.pos.is_multiple_of(64);
        let serial = n > 1
            && !trace
            && !one
            && if self.million {
                !aligned || n < 128
            } else {
                self.pos >= 256.min(crossover())
                    && (!aligned || !matches!(n, 128 | 256 | 512))
                    && (self.pos >= crossover() || std::env::var_os("MUSE_BF16_KV").is_none())
            };
        let tail = if serial {
            self.tail_kernel
        } else {
            TailKernel::Reference
        };
        if n > 128 && !trace && !one {
            assert!(n <= self.limit() - self.pos);
            let short = !self.million && self.pos < 256.min(crossover());
            let wide = aligned && self.packed_prefix == self.pos && matches!(n, 256 | 512);
            if short && !wide {
                return self.prefill_rows(m, ids, logits, rows);
            }
        }
        // FP32 short history aliases the 1M pool. Use packed KV from token zero.
        if self.million {
            assert!(!ids.is_empty() && ids.len() <= self.limit() - self.pos);
            #[cfg(muse_peak_million)]
            let quad = self.peak_million && n == 256 && self.packed_prefix == self.pos;
            #[cfg(not(muse_peak_million))]
            let quad = false;
            if tail == TailKernel::Reference
                && ids.len() > 1
                && (trace || one || !aligned || (!quad && !matches!(ids.len(), 128 | 512)))
            {
                let mut out = vec![];
                for (i, chunk) in ids.chunks(128).enumerate() {
                    let last = logits && (i + 1) * 128 >= ids.len();
                    if !trace
                        && !one
                        && (self.tail_kernel != TailKernel::Reference
                            || (chunk.len() == 128 && self.pos.is_multiple_of(64)))
                    {
                        out = self.batch_inner(m, chunk, last, false, false, rows);
                    } else {
                        for (j, id) in chunk.iter().enumerate() {
                            out = self.batch_inner(
                                m,
                                std::slice::from_ref(id),
                                last && j + 1 == chunk.len(),
                                trace,
                                one,
                                rows,
                            );
                        }
                    }
                }
                return out;
            }
        } else if self.pos >= 256.min(crossover())
            && (ids.len() > 1 || self.pos >= crossover())
            && !one
            && !trace
        {
            if self.packed_prefix != self.pos {
                assert!(self.pos < 1152);
                kernels::seed(&mut self.device, &[self.pos as u32; 120]).unwrap();
                self.packed_prefix = self.pos;
            }
            if tail == TailKernel::Reference
                && ids.len() > 1
                && (!self.pos.is_multiple_of(64) || !matches!(ids.len(), 128 | 256 | 512))
            {
                let mut z = vec![];
                for (i, &id) in ids.iter().enumerate() {
                    z = self.batch_inner(
                        m,
                        &[id],
                        logits && i + 1 == ids.len(),
                        false,
                        false,
                        rows,
                    );
                }
                return z;
            }
        }
        if tail == TailKernel::Sfpu {
            let mut rest = ids;
            let mut z = vec![];
            while !rest.is_empty() {
                let cross = if self.million { 0 } else { crossover() };
                let width = crate::prefill_tail::sfpu_tail_width(self.pos, rest.len(), cross);
                let (chunk, next) = rest.split_at(width);
                let last = logits && next.is_empty();
                if width == 1 {
                    z = self.batch_inner(m, chunk, last, false, false, rows);
                } else {
                    if self.pos >= cross && self.packed_prefix != self.pos {
                        assert!(!self.million && self.pos < 1152);
                        kernels::seed(&mut self.device, &[self.pos as u32; 120]).unwrap();
                        self.packed_prefix = self.pos;
                    }
                    z = self.launch_batch(m, chunk, last, false, false, rows, tail);
                }
                rest = next;
            }
            return z;
        }
        self.launch_batch(m, ids, logits, trace, one, rows, tail)
    }
    #[allow(clippy::too_many_arguments)]
    fn launch_batch(
        &mut self,
        m: &Model<'_>,
        ids: &[usize],
        logits: bool,
        trace: bool,
        one: bool,
        rows: &[(usize, &[f32])],
        tail: TailKernel,
    ) -> Vec<f32> {
        let big = ids.len() == 512 && !trace;
        let wide = (big
            || ids.len() == 256
            || (ids.len() == 128
                && (self.million
                    || self.pos >= 256
                    || std::env::var_os("MUSE_WIDE128").is_some())))
            && self.pos.is_multiple_of(64)
            && self.pos == self.packed_prefix;
        assert!(((1..=128).contains(&ids.len()) || wide) && self.pos + ids.len() <= self.limit());
        let mut narrow;
        let compressed=big && !one && rows.is_empty() && self.compressed_prompt();
        #[cfg(muse_compressed_prompt)]
        if compressed {
            embed::pack(m.m[0],ids,&self.embedding_lut,&mut self.prefill_buffer,1);
        }
        let x = if compressed {
            #[cfg(muse_compressed_prompt)]
            let n=embed::chunk_bytes(1) as usize;
            #[cfg(not(muse_compressed_prompt))]
            let n=0;
            &mut self.prefill_buffer[..n]
        } else if ids.len() >= 256 {
            let dst = &mut self.prefill_buffer[..ids.len() * H * 4];
            prefill_embeddings(m.m[0], ids, &self.embedding_lut, dst);
            &mut dst[..]
        } else {
            narrow = embedding_bytes(m.m[0], ids, &self.embedding_lut);
            &mut narrow[..]
        };
        if !compressed {splice(x, ids, self.pos, rows);}
        let upload = crate::perfetto::timestamp();
        let start = Instant::now();
        unsafe {
            self.device
                .write_memory(
                    Memory::Gddr(0),
                    (if big { WIDE_INPUT } else { INPUT }) as usize,
                    x,
                )
                .unwrap();
        }
        crate::perfetto::elapsed("pcie_upload", upload);
        self.upload += start.elapsed();
        let mode = if self.greedy && logits && !trace && !one {
            assert!(m.m[1].global.is_finite() && m.m[1].global != 0.);
            1 << 31 | ((m.m[1].global < 0.) as u32) << 29
        } else {
            0
        };
        // Fixed-width 1M images reserve bits 0..19 for position and bit 24
        // for a nonzero launch at position zero. Zero initializes barriers.
        let position = if self.million {
            resident_arg_1m(self.pos as u32)
        } else {
            self.pos as u32 | ((ids.len() as u32 & 127) << 18) | ((ids.len() == 128) as u32) << 28
        };
        assert!(
            !(self.taps && big && v2_enabled() && !self.million),
            "DFlash taps unavailable with MUSE_PREFILL_V2=1"
        );
        let narrow_trace = self.taps && !wide && tail == TailKernel::Reference && ids.len() > 1;
        let arg = position
            | prompt_flag(compressed)
            | ((one || (self.taps && !narrow_trace)) as u32) << 25
            | ((trace || narrow_trace || one) as u32) << 26
            | (logits as u32) << 27;
        let fresh = self.tail_kernel == TailKernel::Sfpu
            && !self.million
            && !wide
            && !trace
            && !one
            && self.pos < 256.min(crossover())
            && (2..=128).contains(&ids.len());
        let resident = self.tail_kernel == TailKernel::Sfpu
            && wide
            && !self.million
            && !trace
            && !one
            && matches!(ids.len(), 128 | 256);
        let mut status = if ids.len() == 1 {
            if self.million {
                self.packed_prefix = self.pos + 1;
                crate::perfetto::launch(
                    &mut self.device,
                    "decode_bfp4_1m",
                    |d| crate::kernels::decode_bfp4_1m(d, &[arg | mode; 120]).unwrap(),
                    |d| crate::kernels::decode_bfp4_1m_trace(d, &[arg | mode; 120]).unwrap(),
                )
            } else if self.pos >= crossover() && !trace && !one && self.packed_prefix == self.pos {
                self.packed_prefix += 1;
                crate::perfetto::launch(
                    &mut self.device,
                    "resident_decode",
                    |d| crate::kernels::resident_decode_image(d, &[arg | mode; 120]).unwrap(),
                    |d| crate::kernels::resident_decode_trace(d, &[arg | mode; 120]).unwrap(),
                )
            } else if (128..1152).contains(&self.pos)
                && !one
                && !trace
                && std::env::var_os("MUSE_BF16_KV").is_some()
            {
                if self.compact_prefix != self.pos {
                    kernels::compact(&mut self.device, &[self.pos as u32; 120]).unwrap();
                }
                self.compact_prefix = self.pos + 1;
                crate::perfetto::launch(
                    &mut self.device,
                    "long_decode",
                    |d| kernels::long(d, &[arg | mode; 120]).unwrap(),
                    |d| kernels::long_trace(d, &[arg | mode; 120]).unwrap(),
                )
            } else {
                crate::perfetto::launch(
                    &mut self.device,
                    "decode",
                    |d| crate::kernels::forward(d, &[arg | mode; 120]).unwrap(),
                    |d| crate::kernels::forward_trace(d, &[arg | mode; 120]).unwrap(),
                )
            }
        } else {
            let fidelity = fidelity();
            if tail == TailKernel::Sfpu {
                let a = (self.pos as u32)
                    | ((ids.len() as u32 - 1) << 20)
                    | ((logits as u32) << 27)
                    | ((self.taps as u32) << 28);
                let packed = self.million || self.pos >= crossover();
                let launch = if self.million {
                    kernels::tail_sfpu_1m
                } else if packed {
                    kernels::tail_sfpu_bfp8
                } else {
                    kernels::tail_sfpu_short
                };
                let begin = crate::perfetto::timestamp();
                let result = launch(&mut self.device, &[a; 120]).unwrap();
                crate::perfetto::elapsed("tail_sfpu", begin);
                if packed {
                    self.packed_prefix = self.pos + ids.len();
                }
                result
            } else if wide {
                if !one {
                    self.packed_prefix = self.pos + ids.len();
                }
                // Fixed widths ignore the encoded batch size. Bit 31 (1M) or 18 selects
                // on-chip BFP8 weights independently of the MLP phase count.
                let mode = if self.million && ids.len() == 512 && self.million_wide() {
                    million_mode(fidelity)
                } else if self.million {
                    fidelity << 29
                } else {
                    wide_mode(fidelity) | if big && v2_enabled() { 1 << 28 } else { 0 }
                };
                let launch = match ids.len() {
                    #[cfg(muse_peak_million)]
                    128 if self.million && self.peak_million => kernels::peak_million_pair,
                    128 if self.million => kernels::prefill_bfp4_1m,
                    #[cfg(muse_peak_million)]
                    256 if self.million && self.peak_million => kernels::peak_million_quad,
                    #[cfg(muse_peak_million)]
                    512 if self.million && self.peak_million && mode & BFP_PROJ_1M == 0 => kernels::peak_million_wide_h,
                    #[cfg(muse_peak_million)]
                    512 if self.million && self.peak_million => kernels::peak_million_wide,
                    512 if self.million => kernels::prefill_bfp4_1m_wide,
                    128 if resident => kernels::tail_pair,
                    256 if resident => kernels::tail_quad,
                    128 => kernels::resident_pair,
                    256 => kernels::resident_quad,
                    512 if v2_enabled() => kernels::prefill_2d,
                    512 => kernels::resident_wide,
                    _ => unreachable!(),
                };
                // Zero is a barrier-initialization command. An H3 first
                // chunk without a head, taps or compression otherwise
                // encodes as zero. Fixed resident widths ignore bit 24.
                let arg = if arg | mode == 0 { 1 << 24 } else { arg };
                if self.million && self.pos >= 65536 {
                    let image = match ids.len() {
                        #[cfg(muse_peak_million)]
                        128 if self.peak_million => kernels::peak_million_pair_image(),
                        128 => kernels::prefill_bfp4_1m_image(),
                        #[cfg(muse_peak_million)]
                        256 if self.peak_million => kernels::peak_million_quad_image(),
                        #[cfg(muse_peak_million)]
                        512 if self.peak_million && mode & BFP_PROJ_1M == 0 => kernels::peak_million_wide_h_image(),
                        #[cfg(muse_peak_million)]
                        512 if self.peak_million => kernels::peak_million_wide_image(),
                        512 => kernels::prefill_bfp4_1m_wide_image(),
                        _ => unreachable!(),
                    };
                    // Same tt_bare-generated mailbox, code, tiles and argument.
                    // The image is invoked once, after all uploads completed.
                    let mut job = unsafe {
                        self.device.prepare_kernel(tt_bare::Tiles::ALL, image).unwrap()
                    };
                    job.run_with_timeout(&[arg | mode; 120], host_read::million_timeout(self.pos)).unwrap()
                } else if ids.len() == 512
                    && (cfg!(muse_peak_profiled) || (!self.taps && mode & (1 << 18) == 0))
                    && !self.million
                    && !v2_enabled()
                {
                    crate::perfetto::launch_at(
                        &mut self.device,
                        "resident_wide",
                        self.pos as u32,
                        |d| launch(d, &[arg | mode; 120]).unwrap(),
                        |d| kernels::resident_wide_trace(d, &[arg | mode; 120]).unwrap(),
                    )
                } else {
                    launch(&mut self.device, &[arg | mode; 120]).unwrap()
                }
            } else if fresh {
                kernels::tail_prefill(&mut self.device, &[arg | fidelity << 29; 120]).unwrap()
            } else {
                kernels::matrix_prefill(&mut self.device, &[arg | fidelity << 29; 120]).unwrap()
            }
        };
        #[cfg(test)]
        power::record(&self.device,if self.million && wide {"million"} else {"batch"},
            52,self.pos,ids.len(),Some(&status));
        #[cfg(muse_phase_profile)]
        if big && !v2_enabled() && !self.million && self.pos==0 {
            self.phase_dump(self.pos,0,52);
        }
        #[cfg(test)]
        if resident || fresh || tail != TailKernel::Reference {
            tail_tests::record_tiles(&status);
        }
        if self.million && wide {
            self.times[1] += host_read::take_attention_high(&mut status[0]);
        }
        if logits && ids.len() > 1 {
            let head =
                kernels::forward(&mut self.device, &[mode | (1 << 30) | (1 << 27); 120]).unwrap();
            status[119][1] = head[119][1];
            status[0][4] = head[0][4];
            #[cfg(test)]
            power::record(&self.device,"head",52,self.pos+ids.len()-1,1,None);
        }
        for (s, v) in self.times.iter_mut().zip(status[0]) {
            *s += v as u64;
        }
        self.calls += 1;
        if self.taps && ids.len()>1 {
            let first = self.tap_start.saturating_sub(self.pos).min(ids.len());
            let n=ids.len()-first;
            let base=self.pending_taps.len();
            self.pending_taps.resize(base+n*5*H,0.);
            for (i,l) in [1,13,25,37,49].into_iter().enumerate() {
                let index=if narrow_trace { l*TRACE_ROWS } else { i as u32*512 };
                self.prefill_tap(TRACE+(index+first as u32)*HIDDEN,base+i*H,n);
            }
        } else if self.taps {
            for row in self.tap_start.saturating_sub(self.pos)..ids.len() {
                for (i, l) in [1, 13, 25, 37, 49].into_iter().enumerate() {
                    let off = if narrow_trace {
                        l * TRACE_ROWS
                    } else {
                        i as u32 * 512
                    };
                    let values = self.read(TRACE + (off + row as u32) * HIDDEN, H);
                    self.pending_taps.extend(values);
                }
            }
        }
        self.pos += ids.len();
        self.token = (mode != 0).then_some(status[119][1] as usize);
        if logits && mode == 0 && !self.defer_download {
            if ids.len() > 1 && !trace && !one { self.prefill_logits() } else { self.read(LOGITS, V) }
        } else {
            vec![]
        }
    }
    /// Prefill each prompt separately, then run simultaneous greedy Decode steps.
    /// Returns the Prefill prediction followed by exactly steps predictions per stream.
    pub fn parallel(
        &mut self,
        m: &Model<'_>,
        prompts: &[Vec<usize>],
        steps: usize,
        verify: bool,
    ) -> Vec<Vec<usize>> {
        self.parallel_traced(m, prompts, steps, verify, 0)
    }
    pub fn parallel_traced(
        &mut self,
        m: &Model<'_>,
        prompts: &[Vec<usize>],
        steps: usize,
        verify: bool,
        limit: usize,
    ) -> Vec<Vec<usize>> {
        assert!(!self.million);
        let b = prompts.len();
        crate::perfetto::set_batch(b);
        let pc = b >= 4 && std::env::var("MUSE_PC_DECODE").as_deref() == Ok("1");
        assert!(matches!(b, 2 | 4 | 8 | 16 | 32) && steps > 0);
        assert!(b != 32 || pc, "B=32 requires MUSE_PC_DECODE=1");
        let wide = pc && wide_mode_name() == "B";
        assert!(
            prompts
                .iter()
                .all(|p| !p.is_empty() && p.len() <= 262144 / b && steps <= 262144 / b - p.len())
        );
        assert!(m.m[1].global > 0.);
        let old = self.greedy;
        let mut outputs = Vec::new();
        let mut refs = Vec::new();
        for (s, p) in prompts.iter().enumerate() {
            self.reset();
            self.greedy = true;
            while self.pos < p.len() {
                let n = p.len() - self.pos;
                let size = if n >= 512 {
                    512
                } else if n >= 256 {
                    256
                } else {
                    n.min(128)
                };
                self.batch(m, &p[self.pos..self.pos + size], size == n, false, false);
            }
            let first = self.token.unwrap();
            outputs.push(vec![first]);
            if self.packed_prefix != p.len() {
                assert!(p.len() < 1152);
                kernels::seed(&mut self.device, &[p.len() as u32; 120]).unwrap();
            }
            let arg = seed_arg(b as u32, s as u32, p.len() as u32);
            kernels::seed(&mut self.device, &[arg; 120]).unwrap();
            if verify {
                let mut ids = vec![first];
                let mut full = vec![];
                for i in 0..steps {
                    self.greedy = b == 32 || i != 0;
                    let z = self.batch(m, &ids[i..], true, false, false);
                    let id = self.token.unwrap_or_else(|| {
                        z.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0
                    });
                    if i == 0 {
                        full = z
                    }
                    ids.push(id);
                }
                refs.push((ids, full));
            }
        }
        self.calls = 0;
        self.reused_chunks = 0;
        self.expansion = Default::default();
        self.times = [0; 5];
        self.upload = Default::default();
        let mut elapsed = std::time::Duration::ZERO;
        let mut cos = vec![f32::NAN; b];
        crate::perfetto::after_prefill();
        for i in 0..steps {
            let step = crate::perfetto::timestamp();
            let start = Instant::now();
            let ids = outputs.iter().map(|v| v[i]).collect::<Vec<_>>();
            let mut x = embedding_bytes(m.m[0], &ids, &self.embedding_lut);
            let div = crate::ondevice_attn::divisors();
            for p in prompts {
                let sc = div.map(|d| {
                    crate::ondevice_attn::sincos(crate::ondevice_ops::div((p.len() + i) as f32, d))
                });
                for v in sc.map(|v| v.0).into_iter().chain(sc.map(|v| v.1)) {
                    x.extend(v.to_le_bytes())
                }
            }
            let upload = Instant::now();
            unsafe {
                self.device
                    .write_memory(Memory::Gddr(0), INPUT as usize, &x)
                    .unwrap()
            }
            self.upload += upload.elapsed();
            let dump = verify && i == 0 && b <= 16;
            // Mesh epochs must match even when only one stream crosses a
            // KV block boundary. Bit 29 lets all tiles skip both merge
            // barriers together. Older callers default to the full path.
            let single_block =
                !pc && matches!(b, 4 | 8 | 16) && prompts.iter().all(|p| p.len() + i < 64);
            let args: [u32; 120] = std::array::from_fn(|t| {
                (prompts[t % b].len() + i) as u32
                    | (b as u32) << 18
                    | (dump as u32) << 27
                    | (wide as u32) << 28
                    | (single_block as u32) << 29
            });
            let mut status = crate::perfetto::launch(
                &mut self.device,
                if pc { "pc_decode" } else { "parallel_decode" },
                |d| {
                    (if pc {
                        kernels::pc_decode
                    } else if b == 4 {
                        kernels::four_decode
                    } else if b == 8 {
                        kernels::eight_decode
                    } else if b <= 4 {
                        kernels::fused_decode
                    } else {
                        kernels::parallel_decode
                    })(d, &args)
                    .unwrap()
                },
                |d| {
                    (if pc {
                        kernels::pc_decode_trace
                    } else if b == 8 {
                        kernels::eight_decode_trace
                    } else {
                        kernels::parallel_decode_trace
                    })(d, &args)
                    .unwrap()
                },
            );
            if option_env!("MUSE_XRAY").is_some() && !pc && matches!(b, 4 | 8 | 16) && i == 4 {
                for tile in 0..120 {
                    let mut bytes = [0u8; 80];
                    unsafe {
                        self.device
                            .read_memory(Memory::L1(tile), 0x1f000, &mut bytes)
                            .unwrap();
                    }
                    eprintln!(
                        "xray {tile} {:?}",
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(u32::from_le_bytes)
                            .collect::<Vec<_>>()
                    );
                }
            }
            let head = if !pc && b >= 4 {
                status
            } else {
                crate::perfetto::launch(
                    &mut self.device,
                    if pc { "pc_head" } else { "parallel_head" },
                    |d| {
                        (if pc {
                            kernels::pc_head
                        } else if b == 4 {
                            kernels::four_head
                        } else if b <= 4 {
                            kernels::fused_head
                        } else {
                            kernels::parallel_head
                        })(d, &args)
                        .unwrap()
                    },
                    |d| {
                        (if pc {
                            kernels::pc_head_trace
                        } else {
                            kernels::parallel_head_trace
                        })(d, &args)
                        .unwrap()
                    },
                )
            };
            if step.is_some() {
                crate::perfetto::step(step).unwrap();
                if i + 1 == limit {
                    crate::perfetto::finish().unwrap();
                }
            }
            status[0][4] = head[0][4];
            for (s, out) in outputs.iter_mut().enumerate() {
                let id = head[s + 1][1] as usize;
                assert!(id < V);
                out.push(id);
            }
            elapsed += start.elapsed();
            self.calls += 1;
            for (v, c) in self.times.iter_mut().zip(status[0]) {
                *v += c as u64
            }
            if dump {
                for s in 0..b {
                    let mut z = self.read(LOGITS + (s * V * 4) as u32, V);
                    let id = z
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0;
                    assert_eq!(outputs[s][1], id);
                    for v in &mut z {
                        *v *= m.m[1].global
                    }
                    crate::ondevice_ops::softcap_logits(&mut z);
                    cos[s] = crate::cpu_ref::compare(&refs[s].1, &z).1;
                }
            }
        }
        let sec = elapsed.as_secs_f32();
        self.report("decode", sec);
        let rate = steps as f32 / sec;
        println!(
            "batch={b} steps={steps} stream_tok_s={rate:.4} aggregate_tok_s={:.4} ms_step={:.4} speedup={:.3} useful_TFLOPS={:.3}",
            rate * b as f32,
            1000. / rate,
            rate * b as f32 / 10.94,
            rate * b as f32 * fast_loader::BYTES as f32 * 32. / 9e12
        );
        if verify {
            for s in 0..b {
                let exact = refs[s].0[1..]
                    .iter()
                    .zip(&outputs[s][1..])
                    .filter(|(x, y)| x == y)
                    .count();
                println!(
                    "stream={s} pos={} exact={exact}/{steps} cosine={} reference={:?}",
                    prompts[s].len(),
                    cos[s],
                    refs[s].0
                );
            }
        }
        self.reset();
        self.greedy = old;
        self.token = None;
        outputs
    }
    pub fn report(&mut self, name: &str, sec: f32) {
        if self.calls == 0 {
            return;
        }
        eprintln!(
            "{name} calls={} cycles/call={:?} compressed_GB/s={:.3}",
            self.calls,
            self.times.map(|v| v / self.calls as u64),
            (if name == "decode" {
                self.calls * fast_loader::BYTES
            } else {
                fast_loader::BYTES
                    + (self.calls - 1 - self.reused_chunks) * LAYER_BYTES as usize * 52 * 8
            }) as f32
                / 1e9
                / sec
        );
        if !self.expansion.is_zero() {
            eprintln!(
                "{name} long_expand_us={:.3} reused_chunks={}",
                self.expansion.as_secs_f64() * 1e6,
                self.reused_chunks
            );
        }
        let calls = if name == "decode" {
            self.calls as f32
        } else {
            1.
        };
        let us = self.times.map(|cycles| cycles as f32 / (1350. * calls));
        eprintln!(
            "{name} us/layer projection={:.3} attention={:.3} norm_swiglu_res={:.3} x={:.3} head_us={:.3}",
            us[0] / 52.,
            us[1] / 52.,
            us[2] / 52.,
            us[3] / 52.,
            us[4]
        );
        let stats = self.device.last_launch();
        eprintln!(
            "last_setup_us={} signal_us={} code_us={} ai_mhz={:?}",
            stats.setup.as_micros(),
            stats.signal.as_micros(),
            stats.code.as_micros(),
            self.device.telemetry().map(|v| v.ai_mhz)
        );
        eprintln!(
            "{name} embedding_upload_us/call={:.3}",
            self.upload.as_secs_f32() * 1e6 / self.calls as f32
        );
        self.upload = Default::default();
        self.times = [0; 5];
        self.calls = 0;
        self.reused_chunks = 0;
        self.expansion = Default::default();
    }
}
#[cfg(test)]
pub(crate) fn normalize_heads(p: &mut [Vec<f32>]) {
    let mut max = [f32::NEG_INFINITY; 32];
    let mut sums = [0f32; 32];
    for (i, &x) in p.iter().flatten().enumerate() {
        max[i % 32] = max[i % 32].max(x)
    }
    for (i, x) in p.iter_mut().flatten().enumerate() {
        *x = (*x - max[i % 32]).exp();
        sums[i % 32] += *x
    }
    for (i, x) in p.iter_mut().flatten().enumerate() {
        *x /= sums[i % 32]
    }
}

// Each scale selects 16 possible FP4 products. Keep the final global
// multiply in FP32 after the local product, exactly as in Matrix::values.
pub(crate) fn embedding_bytes(m: crate::nvfp4::Matrix<'_>, ids: &[usize], lut: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(ids.len() * m.cols * 4);
    for &id in ids {
        for (block, scale) in m.blocks(id) {
            let table = &lut[scale as usize * 16..][..16];
            for &pair in block {
                bytes.extend_from_slice(&(table[(pair & 15) as usize] * m.global).to_le_bytes());
                bytes.extend_from_slice(&(table[(pair >> 4) as usize] * m.global).to_le_bytes());
            }
        }
    }
    bytes
}

// Decode keeps its small serial conversion. Prefill workers write disjoint
// rows of the host input buffer. The 4096-entry codebook preserves the
// original product order, including the final global scale multiplication.
#[inline(never)]
fn prefill_embeddings(m: crate::nvfp4::Matrix<'_>, ids: &[usize], lut: &[f32], bytes: &mut [u8]) {
    let table = lut
        .iter()
        .map(|&x| (x * m.global).to_le_bytes())
        .collect::<Vec<_>>();
    let row = m.cols * 4;
    assert_eq!(bytes.len(), ids.len() * row);
    let chunk = ids.len().div_ceil(8);
    std::thread::scope(|scope| {
        for (dst, part) in bytes.chunks_mut(chunk * row).zip(ids.chunks(chunk)) {
            let lut = &table;
            scope.spawn(move || {
                for (out, &id) in dst.chunks_exact_mut(row).zip(part) {
                    for (face, (block, scale)) in
                        out.as_chunks_mut::<64>().0.iter_mut().zip(m.blocks(id))
                    {
                        let values = &lut[scale as usize * 16..][..16];
                        for (pair, &x) in face.as_chunks_mut::<8>().0.iter_mut().zip(block) {
                            pair[..4].copy_from_slice(&values[(x & 15) as usize]);
                            pair[4..].copy_from_slice(&values[(x >> 4) as usize]);
                        }
                    }
                }
            });
        }
    });
}

#[test]
fn embedding_products_match_scalar_bytes() {
    use crate::nvfp4::{Matrix, lut};
    let data: Vec<_> = (0..256)
        .flat_map(|_| [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe])
        .collect();
    let scales: Vec<_> = (0..=255).collect();
    for global in [0.00317, -1.5] {
        let m = Matrix {
            data: &data,
            scales: &scales,
            global,
            cols: 2048,
        };
        let ids = [1, 0, 1];
        let expected: Vec<_> = ids
            .iter()
            .flat_map(|&i| m.values(i))
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(embedding_bytes(m, &ids, &lut()), expected);
        let mut wide = vec![255; expected.len() * 87];
        prefill_embeddings(m, &ids.repeat(87), &lut(), &mut wide);
        assert_eq!(wide, expected.repeat(87));
    }
}

fn splice(bytes: &mut [u8], ids: &[usize], base: usize, rows: &[(usize, &[f32])]) {
    for &(pos, row) in rows {
        if !(base..base + ids.len()).contains(&pos) {
            continue;
        }
        let i = pos - base;
        assert_eq!(ids[i], crate::vision::PATCH);
        assert_eq!(row.len(), H);
        for (d, v) in bytes[i * H * 4..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(row)
        {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
}
#[test]
fn splice_across_chunks() {
    let row = vec![1.25; H];
    let mut b = vec![0; H * 8];
    splice(
        &mut b,
        &[42, crate::vision::PATCH],
        128,
        &[(127, &row), (129, &row), (130, &row)],
    );
    assert!(b[..H * 4].iter().all(|&v| v == 0));
    assert!(
        b[H * 4..]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == 1.25f32.to_le_bytes())
    );
}

#[cfg(muse_phase_profile)]
impl Card {
    fn phase_dump(&mut self, pos: usize, first: usize, count: usize) {
        use std::io::Write;
        let Some(dir) = std::env::var_os("MUSE_PHASE_DIR") else {return};
        let path = std::path::Path::new(&dir).join(format!("phases-{pos}-{first}-{count}.bin"));
        let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut bytes = vec![0; count*29*4];
        for tile in 0..120 {
            for hart in 0..1 {
                unsafe {
                    self.device.read_memory(Memory::L1(tile),0x15e800+hart*32768+first*29*4,&mut bytes).unwrap();
                }
                file.write_all(&bytes).unwrap();
            }
        }
        file.flush().unwrap();
    }
}

#[cfg(test)]
mod tail_tests;

#[cfg(all(test, muse_peak_million))]
mod million_tests;
