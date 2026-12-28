use super::Result;
use crate::{
    chat_template::ImageInput, p150a::Card, safetensors::Model, sampler::Sampler,
    tokenizer::Tokenizer,
};
use std::time::Instant;

pub enum Prediction {
    Token(usize),
    Logits(Vec<f32>),
}
// Keep MMIO handles local to the inference worker. Only configuration crosses threads.
pub trait InferenceEngine: Send {
    type Device;
    type Checkpoint;
    fn checkpoint_bytes(cp: &Self::Checkpoint) -> usize {
        std::mem::size_of_val(cp)
    }
    fn has_assistant(&self) -> bool;
    fn index_prompt(&self, _: &[usize]) {}
    fn assistant_synced(&self, d: &Self::Device) -> bool;
    fn seed_history(&self, _: &mut Self::Device) {}
    fn snapshot(&self, d: &mut Self::Device, with_assistant: bool) -> Self::Checkpoint;
    fn restore(&self, d: &mut Self::Device, cp: &Self::Checkpoint);
    fn truncate_fp32(&self, d: &mut Self::Device, pos: usize) -> bool;
    fn prepare_prefill(
        &self,
        d: &mut Self::Device,
        want_mtp: bool,
        reused: usize,
        prompt_len: usize,
    );
    fn finish_turn(&self, d: &mut Self::Device) -> bool;
    fn timings(&self, _d: &Self::Device) -> (&'static str, f64) {
        ("off", 0.)
    }
    fn decode(&self, d: &mut Self::Device, id: usize, fast: bool) -> Prediction {
        self.step(d, &[id], true, fast, &[])
    }
    fn sampled(&self, d: &mut Self::Device, id: usize, _: &mut Sampler<'_>) -> Prediction {
        self.decode(d, id, false)
    }
    fn load(&self) -> Self::Device;
    fn long_prefix(
        &self,
        _d: &mut Self::Device,
        _ids: &[usize],
        _fast: bool,
    ) -> (usize, Option<Prediction>) {
        (0, None)
    }
    fn encode(
        &self,
        card: &mut Self::Device,
        prompt: &str,
        images: &[ImageInput],
        rows: &mut Vec<(usize, Vec<f32>)>,
    ) -> Result<Vec<usize>>;
    fn bytes(&self, id: usize) -> &[u8];
    fn reset(&self, d: &mut Self::Device);
    fn step(
        &self,
        d: &mut Self::Device,
        ids: &[usize],
        last: bool,
        fast: bool,
        rows: &[(usize, &[f32])],
    ) -> Prediction;
}
pub struct P150<'a> {
    pub assistant: std::cell::RefCell<Option<tt_muse::dflash_hw::Session>>,
    pub store: &'a crate::safetensors::Store,
    pub model: &'a Model<'a>,
    pub tokenizer: Tokenizer,
    pub million: bool,
}
impl InferenceEngine for P150<'_> {
    type Device = Card;
    type Checkpoint = (
        crate::p150a::CardCheckpoint,
        Option<tt_muse::dflash_hw::SessionSnapshot>,
    );
    fn checkpoint_bytes(cp: &Self::Checkpoint) -> usize {
        cp.0.host_bytes() + cp.1.as_ref().map_or(0, |s| s.host_bytes())
    }
    fn index_prompt(&self, ids: &[usize]) {
        if let Some(s) = self.assistant.borrow_mut().as_mut() {
            s.index_prompt(ids);
        }
    }
    fn has_assistant(&self) -> bool {
        self.assistant.borrow().is_some()
    }
    fn assistant_synced(&self, d: &Card) -> bool {
        d.taps
    }
    fn seed_history(&self, d: &mut Card) {
        if d.taps {
            self.assistant
                .borrow_mut()
                .as_mut()
                .unwrap()
                .seed_history(d);
        }
    }
    fn snapshot(&self, d: &mut Card, with_assistant: bool) -> Self::Checkpoint {
        let session = with_assistant.then(|| {
            let mut assistant = self.assistant.borrow_mut();
            let s = assistant.as_mut().unwrap();
            s.snapshot(d)
        });
        (d.snapshot(), session)
    }
    fn restore(&self, d: &mut Card, cp: &Self::Checkpoint) {
        d.restore(&cp.0);
        if let Some(snap) = &cp.1 {
            self.assistant
                .borrow_mut()
                .as_mut()
                .unwrap()
                .restore(d, snap);
        }
    }
    fn truncate_fp32(&self, d: &mut Card, pos: usize) -> bool {
        d.truncate_fp32(pos)
    }
    fn prepare_prefill(&self, d: &mut Card, want: bool, reused: usize, n: usize) {
        if d.configure_taps_range(want, reused, n) {
            let mut assistant = self.assistant.borrow_mut();
            let s = assistant.as_mut().unwrap();
            s.prepare_continuation(d, reused, n);
        }
    }
    fn finish_turn(&self, d: &mut Card) -> bool {
        !d.taps || self.assistant.borrow_mut().as_mut().unwrap().finish_turn(d)
    }
    fn timings(&self, d: &Card) -> (&'static str, f64) {
        if d.taps {
            self.assistant.borrow().as_ref().unwrap().stats()
        } else {
            ("off", 0.)
        }
    }
    fn decode(&self, d: &mut Card, id: usize, fast: bool) -> Prediction {
        if d.taps {
            self.assistant
                .borrow_mut()
                .as_mut()
                .unwrap()
                .decode(d, self.model, id);
            Prediction::Token(d.token.unwrap())
        } else {
            self.step(d, &[id], true, fast, &[])
        }
    }
    fn long_prefix(&self, d: &mut Card, ids: &[usize], fast: bool) -> (usize, Option<Prediction>) {
        d.greedy = fast;
        let (n, z) = d.long_prefix(self.model, ids);
        (
            n,
            (n == ids.len()).then(|| d.token.map_or(Prediction::Logits(z), Prediction::Token)),
        )
    }
    fn sampled(&self, d: &mut Card, id: usize, sampler: &mut Sampler<'_>) -> Prediction {
        let z = d.candidate_step(self.model, id, |v| sampler.shortlist(v));
        d.token.map_or(Prediction::Logits(z), Prediction::Token)
    }
    fn load(&self) -> Card {
        let mut c = Card::load_with_kv(self.model, self.million);
        tt_muse::vision::preload_device(&mut c, self.store);
        if let Some(s) = self.assistant.borrow_mut().as_mut() {
            s.attach(&mut c, self.model);
        }
        c
    }
    fn encode(
        &self,
        card: &mut Self::Device,
        p: &str,
        images: &[ImageInput],
        rows: &mut Vec<(usize, Vec<f32>)>,
    ) -> Result<Vec<usize>> {
        use tt_muse::vision;
        if images.is_empty() {
            return Ok(self.tokenizer.encode(p));
        }
        let mut parts = p.split("<|patch|>");
        let mut ids = self.tokenizer.encode(parts.next().unwrap());
        for img in images {
            let tail = parts.next().ok_or("missing image marker")?;
            let now = Instant::now();
            let features = vision::encode_bytes_device(card, self.store, &img.bytes)
                .map_err(|_| "invalid image")?;
            eprintln!(
                "vision {} tokens={} elapsed={:?}",
                img.mime,
                features.len() / crate::safetensors::H,
                now.elapsed()
            );
            ids.extend(self.tokenizer.encode("<|image_start|>"));
            for row in features.as_chunks::<{ crate::safetensors::H }>().0 {
                rows.push((ids.len(), row.to_vec()));
                ids.push(vision::PATCH);
            }
            ids.extend(self.tokenizer.encode("<|image_end|>"));
            ids.extend(self.tokenizer.encode(tail));
        }
        if parts.next().is_some() {
            return Err("unexpected image marker");
        }
        Ok(ids)
    }
    fn bytes(&self, id: usize) -> &[u8] {
        self.tokenizer.bytes(id)
    }
    fn reset(&self, d: &mut Card) {
        if let Some(s) = self.assistant.borrow_mut().as_mut() {
            s.reset();
        }
        d.reset()
    }
    fn step(
        &self,
        d: &mut Card,
        ids: &[usize],
        last: bool,
        fast: bool,
        rows: &[(usize, &[f32])],
    ) -> Prediction {
        let z = if !rows.is_empty() {
            d.greedy = fast;
            d.prefill_with_vision_embeddings(self.model, ids, last, rows)
        } else if !last {
            d.batch(self.model, ids, false, false, false)
        } else if let [id] = ids {
            d.decode_step(self.model, *id, !fast)
        } else {
            d.prefill_prompt(self.model, ids, !fast)
        };
        d.token.map_or(Prediction::Logits(z), Prediction::Token)
    }
}
