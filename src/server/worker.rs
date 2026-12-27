use super::{
    CORS, Config, InferenceEngine, J, JSON, Job, MODEL, Prediction, Result, SamplingParams, Socket,
    date, error, http::reply, route,
};
use crate::{
    chat_template::{self as chat, Event, StreamParser, Tools},
    json::quote,
    p150a::Card,
    prefix_cache::PrefixCache,
    sampler::{Sampler, StopBuffer, Utf8StreamDecoder},
};
use std::{
    io::{self, Write},
    sync::{Arc, atomic::Ordering::Relaxed, mpsc},
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn params(j: &J, defaults: &SamplingParams) -> Result<SamplingParams> {
    let mut p = defaults.clone();
    macro_rules! field {
        ($k:ident) => {
            if let Some(v) = j.get(stringify!($k))
                && *v != J::Null
            {
                let J::N(n) = v else {
                    return Err(stringify!($k));
                };
                p.$k = n.parse().map_err(|_| stringify!($k))?;
            }
        };
    }
    field!(temperature);
    field!(top_k);
    field!(top_p);
    field!(min_p);
    field!(presence_penalty);
    field!(frequency_penalty);
    field!(repetition_penalty);
    field!(max_tokens);
    if let Some(v) = j.get("max_completion_tokens") {
        p.max_tokens = v.s().parse().map_err(|_| "invalid max_completion_tokens")?
    }
    if let Some(v) = j.get("seed")
        && *v != J::Null
    {
        p.seed = Some(v.s().parse().map_err(|_| "invalid seed")?)
    }
    match &j["stop"] {
        J::Null => (),
        J::S(s) => p.stop = vec![s.clone()],
        J::A(v) => {
            p.stop = v
                .iter()
                .map(|x| x.text().map(str::to_owned).ok_or("invalid stop"))
                .collect::<Result<_>>()?
        }
        _ => return Err("invalid stop"),
    }
    if !p.valid() || p.max_tokens == 0 {
        return Err("invalid sampling parameters");
    }
    Ok(p)
}

struct Output<'a> {
    s: &'a mut Socket,
    meta: String,
    stream: bool,
    raw: bool,
    content: String,
    reason: String,
    calls: Vec<String>,
    request_id: u128,
}
impl Output<'_> {
    fn chunk(&mut self, fields: &str, finish: &str, extra: &str) -> io::Result<()> {
        let choice = if self.raw {
            fields.to_string()
        } else {
            format!("\"delta\":{{{fields}}}")
        };
        self.s.write_all(format!(
            "data: {{{},\"choices\":[{{\"index\":0,{choice},\"finish_reason\":{finish}}}]{extra}}}\n\n",
            self.meta
        ).as_bytes())
    }
    fn event(&mut self, event: Event) -> io::Result<()> {
        let fields = match event {
            Event::Content(t) => {
                self.content += &t;
                format!(
                    "\"{}\":{}",
                    if self.raw { "text" } else { "content" },
                    quote(&t)
                )
            }
            Event::Reasoning(t) => {
                self.reason += &t;
                format!("\"reasoning_content\":{}", quote(&t))
            }
            Event::ToolCall {
                index,
                id,
                name,
                arguments_json,
            } => {
                let body = format!(
                    r#""id":{},"type":"function","function":{{"name":{},"arguments":{}}}"#,
                    quote(&format!("{id}_{}", self.request_id)),
                    quote(&name),
                    quote(&arguments_json)
                );
                self.calls.push(format!("{{{body}}}"));
                format!("\"tool_calls\":[{{\"index\":{index},{body}}}]")
            }
        };
        if self.stream {
            self.chunk(&fields, "null", "")?
        }
        Ok(())
    }
    fn finish(&mut self, finish: &str, extra: &str) -> io::Result<()> {
        let reason = quote(if self.calls.is_empty() {
            finish
        } else {
            "tool_calls"
        });
        if self.stream {
            self.chunk(if self.raw { "\"text\":\"\"" } else { "" }, &reason, extra)?;
            return self.s.write_all(b"data: [DONE]\n\n");
        }
        let mut answer = quote(&self.content);
        let fields = if self.raw {
            format!("\"text\":{answer}")
        } else {
            let mut fields = String::new();
            if !self.reason.is_empty() {
                fields += &format!(",\"reasoning_content\":{}", quote(&self.reason))
            }
            if !self.calls.is_empty() {
                if self.content.is_empty() {
                    answer = "null".into()
                }
                fields += &format!(",\"tool_calls\":[{}]", self.calls.join(","))
            }
            format!("\"message\":{{\"role\":\"assistant\",\"content\":{answer}{fields}}}")
        };
        reply(
            self.s,
            "200 OK",
            JSON,
            &format!(
                "{{{},\"choices\":[{{\"index\":0,{fields},\"finish_reason\":{reason}}}]{extra}}}",
                self.meta
            ),
        )
    }
}
struct Worker<E: InferenceEngine> {
    engine: E,
    device: E::Device,
    cache: PrefixCache<E::Checkpoint>,
}
impl<E: InferenceEngine> Worker<E> {
    fn run(&mut self, job: &mut Job, c: &Config) -> Result<()> {
        let result = self.respond(job, c);
        self.cache.finish(&self.engine, &mut self.device);
        c.cached.store(self.cache.live_len(), Relaxed);
        result
    }
    fn respond(&mut self, job: &mut Job, c: &Config) -> Result<()> {
        if !job.socket.connected() {
            return Ok(());
        }
        let req = &job.req;
        if !matches!(req["stream"], J::Null | J::Bool(_)) {
            return Err("stream must be boolean");
        }
        if !matches!(req["reasoning_effort"], J::Null | J::S(_)) {
            return Err("invalid reasoning_effort");
        }
        let raw = job.raw;
        let p = params(req, &c.defaults)?;
        let tools = if raw {
            Tools::default()
        } else {
            Tools::new(req)?
        };
        let (prompt, images) = if raw {
            (
                req["prompt"].text().ok_or("expected string prompt")?.into(),
                vec![],
            )
        } else {
            chat::render(
                req,
                &date(),
                req["reasoning_effort"].text().unwrap_or(&c.level),
                &tools,
            )?
        };
        let mut rows = vec![];
        let mut ids = self
            .engine
            .encode(&mut self.device, &prompt, &images, &mut rows)?;
        if ids.is_empty() {
            ids.push(200000)
        }
        let n = ids.len();
        if n > c.limit || p.max_tokens > c.limit - n {
            return Err("context length exceeded");
        }
        let stream = req["stream"] == J::Bool(true);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let (kind, object) = if raw {
            ("cmpl", "text_completion")
        } else if stream {
            ("chatcmpl", "chat.completion.chunk")
        } else {
            ("chatcmpl", "chat.completion")
        };
        let meta = format!(
            r#""id":"{kind}-{}","object":"{object}","created":{},"model":"{MODEL}""#,
            now.as_nanos(),
            now.as_secs()
        );
        let mut out = Output {
            s: &mut job.socket,
            meta,
            stream,
            raw,
            content: String::new(),
            reason: String::new(),
            calls: vec![],
            request_id: now.as_nanos(),
        };
        macro_rules! send {
            ($op:expr) => {
                if $op.is_err() {
                    return Ok(());
                }
            };
        }
        if !out.s.connected() {
            return Ok(());
        }
        if stream {
            send!(write!(
                out.s,
                "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n\r\n"
            ));
            if !raw {
                send!(out.chunk("\"role\":\"assistant\"", "null", ""))
            }
        }
        let mut parser = StreamParser::new(&tools);
        if tools.forced.is_some() {
            parser.push(prompt.rsplit_once("<|start|>assistant").unwrap().1);
        }
        let mut sampler = Sampler::new(&p, &ids);
        let mut decoder = Utf8StreamDecoder::default();
        let mut stop = StopBuffer::new(&p.stop);
        let cache = &mut self.cache;
        let mut want = p.fast() && self.engine.has_assistant();
        let reused = cache.begin(
            &self.engine,
            &mut self.device,
            &ids,
            want,
            !images.is_empty(),
        );
        c.cached.store(reused, Relaxed);
        let pre = Instant::now();
        let mut limit = cache.boundary(&ids).unwrap_or(n);
        let mut prediction = 'prefill: loop {
            self.engine
                .prepare_prefill(&mut self.device, want, cache.tokens.len(), limit);
            let base = cache.tokens.len();
            if images.is_empty() && limit - base >= 2048 {
                if !out.s.connected() {
                    return Ok(());
                }
                // The engine accepts only compatible packed continuations.
                // A declined suffix consumes zero rows and falls through to
                // the ordinary batches with the existing checkpoint intact.
                let suffix = &ids[base..limit];
                let (consumed, pred) = self.engine.long_prefix(&mut self.device, suffix, p.fast());
                cache.tokens.extend_from_slice(&suffix[..consumed]);
                c.cached.store(base + consumed, Relaxed);
                if limit == n
                    && let Some(pred) = pred
                {
                    break 'prefill pred;
                }
            }
            while cache.tokens.len() < limit {
                if !out.s.connected() {
                    return Ok(());
                }
                let pos = cache.tokens.len();
                let end = pos + Card::prefill_width(pos, limit - pos);
                let chunk: Vec<_> = rows
                    .iter()
                    .filter(|(i, _)| (pos..end).contains(i))
                    .map(|(i, r)| (*i, r.as_slice()))
                    .collect();
                let pred =
                    self.engine
                        .step(&mut self.device, &ids[pos..end], end == n, p.fast(), &chunk);
                cache.tokens.extend_from_slice(&ids[pos..end]);
                c.cached.store(end, Relaxed);
                if end == n {
                    break 'prefill pred;
                }
            }
            cache.save(&self.engine, &mut self.device);
            // A V2 system prefill may have disabled captures.
            want &= self.engine.assistant_synced(&self.device);
            limit = n;
        };
        cache.save(&self.engine, &mut self.device);
        cache.generated_from(n);
        if want {
            self.engine.index_prompt(&ids);
        }
        let pre_sec = pre.elapsed().as_secs_f64().max(1e-9);
        let start = job.start;
        let live = stream && !raw && req["stream_options"]["include_timings"] == J::Bool(true);
        let stats = |first: Instant, count: usize, (mode, avg): (&str, f64)| {
            format!(
                r#","usage":{{"prompt_tokens":{n},"completion_tokens":{count},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{reused}}}}},"timings":{{"tree_mode":"{mode}","acceptance_avg":{avg:.4},"ttft_ms":{:.3},"prefill_tok_s":{:.3},"decode_tok_s":{:.3},"prompt_tokens":{n},"completion_tokens":{count}}}"#,
                n + count,
                first.duration_since(start).as_secs_f64() * 1000.,
                (n - reused) as f64 / pre_sec,
                (count - 1) as f64 / first.elapsed().as_secs_f64().max(1e-9)
            )
        };
        let mut first = Instant::now();
        let mut count = 0;
        let mut finish = "length";
        for i in 0..p.max_tokens {
            let id = match prediction {
                Prediction::Token(t) => t,
                Prediction::Logits(ref z) => sampler.sample(z),
            };
            if i == 0 {
                first = Instant::now()
            }
            count += 1;
            if live && i.is_multiple_of(8) {
                send!(out.chunk(
                    "",
                    "null",
                    &stats(first, count, self.engine.timings(&self.device))
                ))
            }
            if matches!(id, 200001 | 200008) {
                finish = "stop";
                break;
            }
            let text = stop.push(&decoder.push(self.engine.bytes(id)));
            if !text.is_empty() {
                if raw {
                    send!(out.event(Event::Content(text)))
                } else {
                    for event in parser.push(&text) {
                        send!(out.event(event))
                    }
                }
            }
            if stop.stopped {
                finish = "stop";
                break;
            }
            if i + 1 == p.max_tokens {
                break;
            }
            if !out.s.connected() {
                return Ok(());
            }
            sampler.observe(id);
            prediction = if p.candidates() {
                self.engine.sampled(&mut self.device, id, &mut sampler)
            } else {
                self.engine.decode(&mut self.device, id, p.fast())
            };
            cache.tokens.push(id);
            c.cached.store(cache.tokens.len(), Relaxed)
        }
        let tail = stop.flush();
        if !raw {
            for event in parser.push(&tail).into_iter().chain(parser.finish()) {
                send!(out.event(event))
            }
        } else if !tail.is_empty() {
            send!(out.event(Event::Content(tail)))
        }
        let extra = stats(first, count, self.engine.timings(&self.device));
        send!(out.finish(finish, &extra));
        Ok(())
    }
}

pub(super) fn dispatch<E: InferenceEngine>(
    sockets: impl IntoIterator<Item = Socket>,
    engine: E,
    config: Config,
) {
    let c = Arc::new(config);

    let (tx, rx) = mpsc::sync_channel::<Job>(16);
    thread::scope(|scope| {
        let (ready, loaded) = mpsc::sync_channel(0);
        let config = c.clone();
        scope.spawn(move || {
            let mut worker = Worker {
                device: engine.load(),
                engine,
                cache: PrefixCache::from_env(),
            };
            ready.send(()).unwrap();
            for mut job in rx {
                if let Err(msg) = worker.run(&mut job, &config) {
                    error(&mut job.socket, "400 Bad Request", msg)
                }
            }
        });
        // Only report healthy once the device and model are ready.
        loaded.recv().expect("engine initialization failed");
        for socket in sockets {
            let tx = tx.clone();
            let c = c.clone();
            thread::spawn(move || {
                let _ = route(socket, &c, tx);
            });
        }
        drop(tx)
    })
}
