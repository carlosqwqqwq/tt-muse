//! Host accounting for the optimized 512-row schedule. Import the actual
//! placement functions. Bytes count GDDR payload, excluding NoC packet
//! headers, inter-worker copies, and L1 reads by the local compute pipeline.
#[allow(dead_code)]
#[path = "peak_attn_layout.rs.in"]
mod attention;
#[allow(dead_code)]
#[path = "peak_layer.rs"]
mod expansion;
#[allow(dead_code)]
#[path = "projection_schedule.rs"]
mod projection;

const MAX: u32 = ((1 << 20) - 1) * 16;

/// Adjacent records share an exact endpoint. In particular a Global
/// attention interval at high positions can exceed the 20-bit duration
/// field. Check the encoded value and recover the complete count. Each
/// launch including the entire group is shorter than one u32 wrap.
pub fn duration(rel: u32, rounded: u32, next: Option<u32>) -> Option<u32> {
    if let Some(next) = next {
        let exact = next.checked_sub(rel)?;
        return ((exact & !15).min(MAX) == rounded).then_some(exact);
    }
    (rounded < MAX).then_some(rounded)
}

/// A full attention record is followed by the O input (tag 2). A KV-only
/// record goes straight to the next chunk (0) or launch fence (12).
/// The seed launch executes O on every layer, even at a nonfinal position.
pub fn only_kv(layer: u32, next_tag: Option<u32>) -> bool {
    layer == 51 && matches!(next_tag, Some(0 | 12))
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Work {
    pub bytes: [u64; 8],
    pub flops: u64,
    pub issued: u64,
    pub role: &'static str,
}

impl Work {
    /// Unprefetched rows are read on all workers from eight banks
    /// holding identical copies. The 0x150000 variant moves both post
    /// reads into t104's otherwise idle O or Down scatter interval.
    pub fn norm_input(t: u32, tag: u32, prev: u32, early: bool) -> Option<Self> {
        let role = match tag {
            1 => "Pre-norm",
            9 if !early && matches!(prev, 4 | 6) => "Post-norm",
            4 | 6 if early && projection::norm_sender(t, tag - 3) => "Post-norm broadcast",
            _ => return None,
        };
        let mut job = Self {
            role,
            ..Self::default()
        };
        job.bytes[(t % 8) as usize] = 6656 * 4;
        Some(job)
    }

    pub fn projection(t: u32, tag: u32, ring: bool, seed: bool, assist: bool) -> Self {
        use projection::*;
        let mut w = Self::default();
        let panel = if seed {
            18432 + 34816
        } else if ring {
            34816
        } else {
            18432
        };
        if tag == 3 {
            let supplier = t >= X_CONSUMERS;
            let extra = if t < HELPERS { EXTRA } else { 0 };
            w.role = if supplier {
                "QKV source"
            } else if extra > 0 {
                "QKV + extra rows"
            } else {
                "QKV"
            };
            w.bytes[(t % 8) as usize] = if supplier { 26 } else { 13 } * panel;
            w.flops = 2 * 64 * 64 * u64::from(8 + extra) * 6656;
        } else {
            let (visits, windows, name) = match tag {
                4 => (8, 1, "O"),
                5 => (26, 3, "Gate + Up + SiLU"),
                6 => (39, 1, "Down"),
                _ => unreachable!(),
            };
            let assisted = assist && !ring && !seed;
            if t < X_CONSUMERS {
                w.role = name;
                let own = (0..visits)
                    .filter(|&v| !assisted || !assist_remote(t, v))
                    .count();
                w.bytes[local_group(t) as usize % 8] = panel * own as u64 * windows;
                w.flops = 2 * 512 * 64 * 512 * u64::from(visits) * windows;
            } else if assisted && (106..119).contains(&t) {
                w.role = "Expansion helper";
                for job in 0..assist_count(visits) {
                    let owner = local_group(assist_owner(t, job));
                    w.bytes[(owner % 8) as usize] += panel * windows;
                }
            } else if (t == RELAY_A || t == RELAY_B) && !(tag == 6 && ring) {
                w.role = "X relay";
            } else {
                w.role = "Idle";
            }
        }
        w.issued = w.flops;
        w
    }

    pub fn expansion(t: u32, streamed: bool) -> Self {
        let mut w = Self::default();
        let (bank, lane, width, _) = expansion::route(t, if streamed { 2 } else { 0 });
        if lane < width {
            w.role = "Layer expansion";
            w.bytes[bank as usize] =
                u64::from(expansion::steps(lane, 1846, 1, width)) * (18432 + 34816);
        } else {
            w.role = "Idle";
        }
        w
    }

    /// Useful pairs follow the model's causal mask. Executed pairs
    /// include the two partially masked panels at a full SWA window.
    pub fn attention(t: u32, layer: u32, pos: u32, append_only: bool) -> Self {
        let mut w = Self::default();
        let global = layer % 4 == 3;
        let rank = t / 12 * 6 + t % 6;
        let group = t % 12 / 6;
        let begin = pos / 64;
        let bank = |group: u32, b: u32| ((layer + group + 2 * b) % 8) as usize;
        w.role = if global {
            "Global · 3 waves"
        } else {
            "SWA · 3 waves"
        };
        // Immutable panels for this chunk are first read from L1.
        // Their GDDR copies are written once by the sixteen owners.
        if t < 16 {
            w.bytes[bank(t % 2, begin + t / 2)] += 17408;
        }
        if append_only {
            w.role = "KV append";
            return w;
        }
        for wave in 0..3 {
            let (block, _, within, rows) = attention::assignment(wave, rank);
            let key = begin + block;
            let panels = if global { key + 1 } else { (key + 1).min(33) };
            w.issued += u64::from(rows) * u64::from(panels) * 64 * 4 * 128;
            for i in 0..rows {
                let keys = key * 64 + (within + i) % 64 + 1;
                w.flops += u64::from(if global { keys } else { keys.min(2048) }) * 4 * 128;
            }
            if rank == 0 {
                let first = if global {
                    0
                } else {
                    (begin + attention::first_block(wave)).saturating_sub(32)
                };
                for b in first..begin {
                    w.bytes[bank(group, b)] += 17408;
                }
            }
        }
        w
    }
}
