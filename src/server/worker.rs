use super::{
    CORS, Config, InferenceEngine, J, JSON, Job, Kind, MODEL, Prediction, Result, SamplingParams,
    Socket,
    anthropic::{AnthropicOutput, translate_request},
    anthropic_error, date, error,
    http::reply,
    route,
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
    if let Some(v) = j.get("max_completion_tokens")
        && *v != J::Null
    {
        p.max_tokens = v.s().parse().map_err(|_| "invalid max_completion_tokens")?
    }
    if let Some(v) = j.get("n")
        && *v != J::Null
    {
        let n: usize = v.s().parse().map_err(|_| "invalid n")?;
        if n != 1 {
            return Err("only n=1 is supported");
        }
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
    include_usage: bool,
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
            if self.include_usage && !self.raw {
                self.s
                    .write_all(format!("data: {{{},\"choices\":[]{extra}}}\n\n", self.meta).as_bytes())?;
            }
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

enum Sink<'a> {
    OpenAi(Output<'a>),
    Anthropic(AnthropicOutput<'a>),
}

impl Sink<'_> {
    fn connected(&self) -> bool {
        match self {
            Self::OpenAi(o) => o.s.connected(),
            Self::Anthropic(a) => a.s.connected(),
        }
    }
    fn event(&mut self, ev: Event) -> io::Result<()> {
        match self {
            Self::OpenAi(o) => o.event(ev),
            Self::Anthropic(a) => a.event(ev),
        }
    }
}

struct Worker<E: InferenceEngine> {
    engine: E,
    device: E::Device,
    cache: PrefixCache<E::Checkpoint>,
}
impl<E: InferenceEngine> Worker<E> {
    fn run(&mut self, job: &mut Job, c: &Config) -> Result<()> {
        if job.kind == Kind::AnthropicCountTokens {
            return self.count_tokens(job, c);
        }
        let result = self.respond(job, c);
        self.cache.finish(&self.engine, &mut self.device);
        c.cached.store(self.cache.live_len(), Relaxed);
        result
    }

    fn count_tokens(&mut self, job: &mut Job, c: &Config) -> Result<()> {
        if !job.socket.connected() {
            return Ok(());
        }
        let tr = translate_request(&job.req, &c.level, c.defaults.max_tokens)?;
        let tools = Tools::new(&tr.req)?;
        let (prompt, images) = chat::render(&tr.req, &date(), &tr.effort, &tools)?;
        let mut rows = vec![];
        let mut ids = self
            .engine
            .encode(&mut self.device, &prompt, &images, &mut rows)?;
        if ids.is_empty() {
            ids.push(200000);
        }
        let _ = reply(
            &mut job.socket,
            "200 OK",
            JSON,
            &format!(r#"{{"input_tokens":{}}}"#, ids.len()),
        );
        Ok(())
    }

    fn respond(&mut self, job: &mut Job, c: &Config) -> Result<()> {
        if !job.socket.connected() {
            return Ok(());
        }
        let kind = job.kind;
        let translated;
        let (req, resp_model, effort_level): (&J, String, String) = if kind == Kind::AnthropicMessages
        {
            translated = translate_request(&job.req, &c.level, c.defaults.max_tokens)?;
            (&translated.req, translated.model, translated.effort)
        } else {
            if !matches!(job.req["reasoning_effort"], J::Null | J::S(_)) {
                return Err("invalid reasoning_effort");
            }
            let m = job.req["model"]
                .text()
                .filter(|s| !s.is_empty())
                .unwrap_or(MODEL)
                .to_string();
            let lv = job.req["reasoning_effort"]
                .text()
                .unwrap_or(&c.level)
                .to_string();
            (&job.req, m, lv)
        };
        if !matches!(req["stream"], J::Null | J::Bool(_)) {
            return Err("stream must be boolean");
        }
        let raw = kind == Kind::OpenAiCompletion;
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
            chat::render(req, &date(), &effort_level, &tools)?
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

        let mut sink = if kind == Kind::AnthropicMessages {
            Sink::Anthropic(AnthropicOutput::new(
                &mut job.socket,
                resp_model,
                stream,
                n,
                reused,
                now.as_nanos(),
            ))
        } else {
            let (prefix, object) = if raw {
                ("cmpl", "text_completion")
            } else if stream {
                ("chatcmpl", "chat.completion.chunk")
            } else {
                ("chatcmpl", "chat.completion")
            };
            let meta = format!(
                r#""id":"{prefix}-{}","object":"{object}","created":{},"model":{}"#,
                now.as_nanos(),
                now.as_secs(),
                quote(&resp_model)
            );
            Sink::OpenAi(Output {
                s: &mut job.socket,
                meta,
                stream,
                raw,
                include_usage: req["stream_options"]["include_usage"] == J::Bool(true),
                content: String::new(),
                reason: String::new(),
                calls: vec![],
                request_id: now.as_nanos(),
            })
        };

        macro_rules! send {
            ($op:expr) => {
                if $op.is_err() {
                    return Ok(());
                }
            };
        }
        if !sink.connected() {
            return Ok(());
        }
        if stream {
            match &mut sink {
                Sink::OpenAi(out) => {
                    send!(write!(
                        out.s,
                        "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n\r\n"
                    ));
                    if !raw {
                        send!(out.chunk("\"role\":\"assistant\"", "null", ""))
                    }
                }
                Sink::Anthropic(out) => {
                    send!(out.start_stream());
                }
            }
        }
        let mut parser = StreamParser::new(&tools);
        if tools.forced.is_some() {
            parser.push(prompt.rsplit_once("<|start|>assistant").unwrap().1);
        }
        let mut sampler = Sampler::new(&p, &ids);
        let mut decoder = Utf8StreamDecoder::default();
        let mut stop = StopBuffer::new(&p.stop);
        let pre = Instant::now();
        let mut limit = cache.boundary(&ids).unwrap_or(n);
        let mut prediction = 'prefill: loop {
            self.engine
                .prepare_prefill(&mut self.device, want, cache.tokens.len(), limit);
            let base = cache.tokens.len();
            if images.is_empty() && limit - base >= 2048 {
                if !sink.connected() {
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
                if !sink.connected() {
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
        let live = stream
            && kind == Kind::OpenAiChat
            && req["stream_options"]["include_timings"] == J::Bool(true);
        let stats = |first: Instant, count: usize, (mode, avg): (&str, f64)| {
            format!(
                r#","usage":{{"prompt_tokens":{n},"completion_tokens":{count},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{reused}}}}},"timings":{{"tree_mode":"{mode}","acceptance_avg":{avg:.4},"ttft_ms":{:.3},"prefill_tok_s":{:.3},"decode_tok_s":{:.3},"prompt_tokens":{n},"completion_tokens":{count}}}"#,
                n + count,
                first.duration_since(start).as_secs_f64() * 1000.,
                (n - reused) as f64 / pre_sec,
                count.saturating_sub(1) as f64 / first.elapsed().as_secs_f64().max(1e-9)
            )
        };
        let mut first = Instant::now();
        let mut count = 0;
        let mut finish = "length";
        let mut anthropic_reason = "max_tokens";
        for i in 0..p.max_tokens {
            let id = match prediction {
                Prediction::Token(t) => t,
                Prediction::Logits(ref z) => sampler.sample(z),
            };
            if i == 0 {
                first = Instant::now()
            }
            count += 1;
            if live
                && i.is_multiple_of(8)
                && let Sink::OpenAi(out) = &mut sink
            {
                send!(out.chunk(
                    "",
                    "null",
                    &stats(first, count, self.engine.timings(&self.device))
                ))
            }
            if matches!(id, 200001 | 200008) {
                finish = "stop";
                anthropic_reason = "end_turn";
                break;
            }
            let text = stop.push(&decoder.push(self.engine.bytes(id)));
            if !text.is_empty() {
                if raw {
                    send!(sink.event(Event::Content(text)))
                } else {
                    for event in parser.push(&text) {
                        send!(sink.event(event))
                    }
                }
            }
            if stop.stopped {
                finish = "stop";
                anthropic_reason = "stop_sequence";
                break;
            }
            if i + 1 == p.max_tokens {
                break;
            }
            if !sink.connected() {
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
                send!(sink.event(event))
            }
        } else if !tail.is_empty() {
            send!(sink.event(Event::Content(tail)))
        }
        match &mut sink {
            Sink::OpenAi(out) => {
                let extra = stats(first, count, self.engine.timings(&self.device));
                send!(out.finish(finish, &extra));
            }
            Sink::Anthropic(out) => {
                send!(out.finish(anthropic_reason, stop.matched, count));
            }
        }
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
                    if job.kind.is_anthropic() {
                        anthropic_error(&mut job.socket, "400 Bad Request", msg)
                    } else {
                        error(&mut job.socket, "400 Bad Request", msg)
                    }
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
