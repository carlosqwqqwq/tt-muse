//! Saved positions refer to one token chain. Rolling back drops descendants
//! before another branch can overwrite their immutable global KV blocks.
use crate::server::InferenceEngine;
use std::time::Instant;

struct Saved<C> {
    pos: usize,
    assistant: bool,
    state: C,
}
#[derive(Default)]
enum Phase {
    #[default]
    Invalid,
    Prefill,
    Generation {
        prompt: usize,
    },
    Ready {
        assistant: bool,
    },
}

pub struct PrefixCache<C> {
    pub tokens: Vec<usize>,
    phase: Phase,
    saved: Vec<Saved<C>>,
    capacity: usize,
    log: bool,
    vision: bool,
}
impl<C> PrefixCache<C> {
    pub fn from_env() -> Self {
        let mut cache = Self::new(
            std::env::var("MUSE_KV_CHECKPOINTS")
                .map_or(8, |v| v.parse().expect("invalid MUSE_KV_CHECKPOINTS")),
        );
        cache.log = std::env::var("MUSE_CACHE_LOG").as_deref() == Ok("1");
        cache
    }
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            tokens: vec![],
            phase: Phase::Invalid,
            saved: vec![],
            capacity,
            log: false,
            vision: false,
        }
    }
    pub fn live_len(&self) -> usize {
        if matches!(self.phase, Phase::Ready { .. }) {
            self.tokens.len()
        } else {
            0
        }
    }
    fn select<E: InferenceEngine<Checkpoint = C>>(
        &mut self,
        e: &E,
        d: &mut E::Device,
        ids: &[usize],
        want: bool,
    ) -> usize {
        // Leave the final token for a new prediction, including on retries.
        let common = self
            .tokens
            .iter()
            .zip(ids)
            .take(ids.len().saturating_sub(1))
            .take_while(|(a, b)| a == b)
            .count();
        if common == 0 {
            return 0;
        }
        if let Phase::Ready { assistant } = self.phase {
            if common == self.tokens.len() && (!want || assistant) {
                return common;
            }
            if !want && self.capacity != 0 && e.truncate_fp32(d, common) {
                return common;
            }
        }
        let best = self
            .saved
            .iter()
            .enumerate()
            .filter(|(_, s)| s.pos <= common && (!want || s.assistant))
            .max_by_key(|(_, s)| s.pos);
        let Some((i, s)) = best else {
            return 0;
        };
        let start = Instant::now();
        e.restore(d, &s.state);
        let pos = s.pos;
        if self.log {
            eprintln!(
                "cache restore pos={pos} ms={:.3}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        let hit = self.saved.remove(i);
        self.saved.push(hit);
        pos
    }
    pub fn begin<E: InferenceEngine<Checkpoint = C>>(
        &mut self,
        e: &E,
        d: &mut E::Device,
        ids: &[usize],
        want: bool,
        vision: bool,
    ) -> usize {
        let reused = if vision {
            0
        } else {
            self.select(e, d, ids, want)
        };
        if reused == 0 {
            e.reset(d);
        }
        self.tokens.truncate(reused);
        self.saved.retain(|s| s.pos <= reused);
        self.phase = Phase::Prefill;
        self.vision = vision;
        reused
    }
    pub fn boundary(&self, ids: &[usize]) -> Option<usize> {
        if self.capacity == 0 || self.vision || !self.tokens.is_empty() {
            return None;
        }
        // Muse uses 200008 for <|eot|> and 200001 for <|end_of_text|>.
        let end = ids.iter().position(|&id| matches!(id, 200001 | 200008))? + 1;
        (end >= 128 && end + 32 < ids.len()).then_some(end)
    }
    pub fn save<E: InferenceEngine<Checkpoint = C>>(&mut self, e: &E, d: &mut E::Device) {
        e.seed_history(d);
        if self.capacity == 0 || self.vision {
            return;
        }
        let start = Instant::now();
        let pos = self.tokens.len();
        self.saved.retain(|s| s.pos != pos);
        if self.saved.len() == self.capacity {
            self.saved.remove(0);
        }
        let assistant = e.assistant_synced(d);
        let state = e.snapshot(d, assistant);
        self.saved.push(Saved {
            pos,
            assistant,
            state,
        });
        // CPU fallback retains FP32 history and can consume several times
        // the native footprint. Keep the newest entry even at capacity one.
        let budget = self.capacity.saturating_mul(84 << 20);
        let mut bytes: usize = self
            .saved
            .iter()
            .map(|s| E::checkpoint_bytes(&s.state))
            .sum();
        while self.saved.len() > 1 && bytes > budget {
            bytes -= E::checkpoint_bytes(&self.saved.remove(0).state);
        }
        if self.log {
            eprintln!(
                "cache snapshot pos={pos} assistant={assistant} retained_bytes={bytes} ms={:.3}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
    pub fn generated_from(&mut self, prompt: usize) {
        assert_eq!(prompt, self.tokens.len());
        self.phase = Phase::Generation { prompt };
    }
    // Called on every socket exit. A cancelled prefill may not yet have
    // reached tap_start, so only completed checkpoints remain reusable.
    pub fn finish<E: InferenceEngine<Checkpoint = C>>(&mut self, e: &E, d: &mut E::Device) {
        if !matches!(self.phase, Phase::Prefill | Phase::Generation { .. }) {
            return;
        }
        let phase = std::mem::take(&mut self.phase);
        if e.finish_turn(d)
            && !self.vision
            && let Phase::Generation { prompt } = phase
        {
            self.phase = Phase::Ready {
                assistant: e.assistant_synced(d),
            };
            if self.tokens.len() > prompt {
                self.save(e, d);
            }
        }
    }
}
#[cfg(test)]
mod silicon;
#[test]
fn system_boundary() {
    let cache = PrefixCache::<()>::new(8);
    for (end, n, expected) in [(127, 200, None), (128, 160, None), (128, 161, Some(128))] {
        for token in [200001, 200008] {
            let mut ids = vec![0; n];
            ids[end - 1] = token;
            assert_eq!(cache.boundary(&ids), expected);
        }
    }
}
