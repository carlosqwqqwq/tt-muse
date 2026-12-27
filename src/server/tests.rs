use super::http::Wire;
use super::*;
use crate::chat_template::{self as chat, ImageInput, Tools};
use crate::prefix_cache::PrefixCache;
use std::net::SocketAddr;
use std::{
    io::{self, Read, Write},
    net::TcpStream,
    sync::{Arc, atomic::Ordering::Relaxed, mpsc},
    thread,
};
struct MockEngine {
    script: Vec<u8>,
    steps: Arc<AtomicUsize>,
    delay: bool,
    bytes: [[u8; 1]; 256],
}
#[derive(Clone, Copy, Default)]
struct MockDevice {
    pos: usize,
    assistant: bool,
    dirty: bool,
}
impl InferenceEngine for MockEngine {
    type Device = MockDevice;
    type Checkpoint = MockDevice;
    fn has_assistant(&self) -> bool {
        true
    }
    fn assistant_synced(&self, d: &MockDevice) -> bool {
        d.assistant
    }
    fn snapshot(&self, d: &mut MockDevice, with: bool) -> MockDevice {
        assert_eq!(with, d.assistant);
        *d
    }
    fn restore(&self, d: &mut MockDevice, cp: &MockDevice) {
        *d = *cp;
    }
    fn truncate_fp32(&self, d: &mut MockDevice, pos: usize) -> bool {
        assert!(pos <= d.pos);
        d.pos = pos;
        true
    }
    fn prepare_prefill(&self, d: &mut MockDevice, want: bool, reused: usize, _: usize) {
        assert_eq!(d.pos, reused);
        assert!(!want || reused == 0 || d.assistant);
        d.assistant = want;
    }
    fn finish_turn(&self, d: &mut MockDevice) -> bool {
        !d.dirty
    }
    fn load(&self) -> MockDevice {
        MockDevice::default()
    }
    fn long_prefix(
        &self,
        d: &mut MockDevice,
        ids: &[usize],
        fast: bool,
    ) -> (usize, Option<Prediction>) {
        // Exercise a full 512-row suffix and the fallback independently
        // of the production kernel's shape and precision checks.
        if d.pos == 0 || !d.pos.is_multiple_of(512) {
            return (0, None);
        }
        let count = ids.len() / 512 * 512;
        let complete = count == ids.len();
        let z = self.step(d, &ids[..count], complete, fast, &[]);
        (count, complete.then_some(z))
    }
    fn encode(
        &self,
        _: &mut Self::Device,
        p: &str,
        images: &[ImageInput],
        _rows: &mut Vec<(usize, Vec<f32>)>,
    ) -> Result<Vec<usize>> {
        if images.iter().any(|img| img.bytes == b"a") {
            return Err("invalid image");
        }
        Ok(p.bytes().map(usize::from).collect())
    }
    fn bytes(&self, id: usize) -> &[u8] {
        &self.bytes[id]
    }
    fn reset(&self, d: &mut MockDevice) {
        *d = MockDevice::default()
    }
    fn step(
        &self,
        d: &mut MockDevice,
        ids: &[usize],
        last: bool,
        fast: bool,
        _rows: &[(usize, &[f32])],
    ) -> Prediction {
        self.steps.fetch_add(1, Relaxed);
        if self.delay {
            thread::sleep(Duration::from_millis(5))
        }
        d.pos += ids.len();
        let id = if last {
            self.script
                .get((d.pos - 1) % self.script.len())
                .copied()
                .unwrap() as usize
        } else {
            0
        };
        if fast {
            Prediction::Token(id)
        } else {
            let mut z = vec![-100.; 256];
            z[id] = 10.;
            Prediction::Logits(z)
        }
    }
}
// A full-duplex byte stream for sandboxes that prohibit socket operations.
struct Pipe {
    tx: mpsc::Sender<Vec<u8>>,
    rx: mpsc::Receiver<Vec<u8>>,
    pending: io::Cursor<Vec<u8>>,
}
impl Pipe {
    fn pair() -> (Self, Self) {
        let (a, b) = mpsc::channel();
        let (c, d) = mpsc::channel();
        (
            Self {
                tx: a,
                rx: d,
                pending: Default::default(),
            },
            Self {
                tx: c,
                rx: b,
                pending: Default::default(),
            },
        )
    }
}
impl Read for Pipe {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        if b.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.pending.read(b)?;
            if n > 0 {
                return Ok(n);
            }
            match self.rx.recv_timeout(Duration::from_secs(4)) {
                Ok(v) => self.pending = io::Cursor::new(v),
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(0),
                Err(_) => return Err(io::ErrorKind::TimedOut.into()),
            }
        }
    }
}
impl Write for Pipe {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.tx
            .send(b.to_vec())
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Wire for Pipe {
    fn connected(&self) -> bool {
        !matches!(self.rx.try_recv(), Err(mpsc::TryRecvError::Disconnected))
    }
}
enum Endpoint {
    Tcp(SocketAddr),
    Local(mpsc::Sender<Socket>),
}
fn start(script: impl AsRef<[u8]>, delay: bool) -> (Endpoint, Arc<AtomicUsize>) {
    let steps = Arc::new(AtomicUsize::new(0));
    let m = MockEngine {
        script: script.as_ref().to_vec(),
        steps: steps.clone(),
        delay,
        bytes: std::array::from_fn(|i| [i as u8]),
    };
    let addr = match TcpListener::bind("127.0.0.1:0") {
        Ok(listener) => {
            let addr = listener.local_addr().unwrap();
            thread::spawn(move || {
                serve(
                    listener,
                    m,
                    "bfp8".into(),
                    262144,
                    Default::default(),
                    "medium".into(),
                )
            });
            Endpoint::Tcp(addr)
        }
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            eprintln!("TCP bind denied, exercising HTTP over in-memory duplex streams");
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                dispatch(
                    rx,
                    m,
                    Config {
                        kv: "bfp8".into(),
                        limit: 262144,
                        defaults: Default::default(),
                        level: "medium".into(),
                        assistant: true,
                        cached: AtomicUsize::new(0),
                    },
                )
            });
            Endpoint::Local(tx)
        }
        Err(e) => panic!("{e}"),
    };
    (addr, steps)
}
fn request(addr: &Endpoint, path: &str, body: &str) -> Socket {
    let timeout = Some(Duration::from_secs(4));
    let mut s: Socket = match addr {
        Endpoint::Tcp(a) => {
            let s = TcpStream::connect(a).unwrap();
            s.set_read_timeout(timeout).unwrap();
            Box::new(s)
        }
        Endpoint::Local(tx) => {
            let (a, b) = Pipe::pair();
            tx.send(Box::new(b)).unwrap();
            Box::new(a)
        }
    };
    let method = if path == "*" {
        "OPTIONS"
    } else if body.is_empty() {
        "GET"
    } else {
        "POST"
    };
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s
}
fn get(addr: &Endpoint, path: &str, body: &str) -> String {
    let mut out = String::new();
    request(addr, path, body).read_to_string(&mut out).unwrap();
    assert!(out.contains("Access-Control-Allow-Origin: *"));
    assert!(out.starts_with("HTTP/1.1 2"), "{out}");
    out.split_once("\r\n\r\n").unwrap().1.into()
}
const CHAT: &str = "/v1/chat/completions";
const RAW: &str = "/v1/completions";
fn scripted(script: &str, stream: bool) -> String {
    let req = J::parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
    let n = chat::render(&req, &date(), "medium", &Tools::default())
        .unwrap()
        .0
        .len();
    let mut bytes = script.as_bytes().to_vec();
    bytes.rotate_right((n - 1) % script.len());
    let (addr, _) = start(bytes, false);
    get(
        &addr,
        CHAT,
        &format!(
            r#"{{"messages":{},"stop":"STOP","stream":{stream},"temperature":0.8,"seed":1}}"#,
            req["messages"]
        ),
    )
}
#[test]
fn long_cached_prompt_submits_only_the_new_tokens() {
    let (addr, steps) = start("x", false);
    let send = |n: usize, before: usize| {
        let prompt = "s".repeat(n);
        let body = format!(r#"{{"prompt":"{prompt}","max_tokens":1}}"#);
        let j = J::parse(&get(&addr, RAW, &body));
        assert_eq!(j["choices"].arr()[0]["text"].s(), "x");
        assert_eq!(
            j["usage"]["prompt_tokens_details"]["cached_tokens"].n(),
            before
        );
    };
    send(4096, 0);
    let cold = steps.load(Relaxed);
    send(8192, 4096);
    assert_eq!(steps.load(Relaxed) - cold, 1);
    send(16384, 8192);
    assert_eq!(steps.load(Relaxed) - cold, 2);
    // A partial suffix still needs the last row's prediction. The
    // following unaligned checkpoint must survive a declined prefix.
    send(20481, 16384);
    assert_eq!(steps.load(Relaxed) - cold, 4);
    send(24576, 20481);
    assert!(steps.load(Relaxed) - cold > 5);
}
#[test]
fn routes_and_cache() {
    let (addr, _) = start("a", false);
    assert!(get(&addr, "/", "").contains("Muse"));
    get(&addr, "*", "");
    let health = J::parse(&get(&addr, "/health", ""));
    assert_eq!(health["status"].s(), "ok");
    assert_eq!(health["wide_mode"].s(), crate::p150a::wide_mode_name());
    assert_eq!(health["assistant"], J::Bool(true));
    assert_eq!(
        J::parse(&get(&addr, "/v1/models", ""))["data"].arr()[0]["id"].s(),
        MODEL
    );
    for (prompt, reuse) in [("x", 0), ("xaB", 2), ("z", 0)] {
        let j = J::parse(&get(
            &addr,
            RAW,
            &format!(r#"{{"prompt":"{prompt}","max_tokens":2}}"#),
        ));
        assert_eq!(j["choices"].arr()[0]["text"].s(), "aa");
        assert_eq!(
            j["usage"]["prompt_tokens_details"]["cached_tokens"].n(),
            reuse
        );
    }
    assert!(
        get(
            &addr,
            RAW,
            r#"{"prompt":"raw","stream":true,"max_tokens":1}"#
        )
        .ends_with("data: [DONE]\n\n")
    );
}
#[test]
fn channels() {
    let script = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>東京STOP...";
    let j = J::parse(&scripted(script, false));
    let m = &j["choices"].arr()[0]["message"];
    assert_eq!(m["content"].s(), "東京");
    assert_eq!(m["reasoning_content"].s(), "plan");
    assert!(j["timings"].get("ttft_ms").is_some());
    let s = scripted(script, true);
    assert!(s.ends_with("data: [DONE]\n\n"));
    let mut content = String::new();
    let mut reason = String::new();
    for line in s.split("\n\n").take_while(|x| !x.contains("[DONE]")) {
        let j = J::parse(line.strip_prefix("data: ").unwrap());
        let d = &j["choices"].arr()[0]["delta"];
        content += d["content"].s();
        reason += d["reasoning_content"].s()
    }
    assert_eq!((content, reason), ("東京".into(), "plan".into()))
}
#[test]
fn tool() {
    let script = r#" to=f<|message|><atem:function_calls><atem:invoke name="f"><atem:parameter name="n">3</atem:parameter></atem:invoke></atem:function_calls>STOP"#;
    let j = J::parse(&scripted(script, false));
    let choice = &j["choices"].arr()[0];
    assert_eq!(choice["finish_reason"].s(), "tool_calls");
    assert_eq!(
        choice["message"]["tool_calls"].arr()[0]["function"]["arguments"].s(),
        r#"{"n":3}"#
    );
    let s = scripted(script, true);
    assert!(s.contains("\"tool_calls\":["));
    assert!(!s.contains("<atem:"));
}
#[test]
fn disconnect() {
    let (addr, steps) = start("x", true);
    let mut s = request(
        &addr,
        RAW,
        r#"{"prompt":"a","max_tokens":1000,"stream":true}"#,
    );
    let mut buf = [0; 64];
    s.read_exact(&mut buf).unwrap();
    drop(s);
    let next = get(&addr, RAW, r#"{"prompt":"b","max_tokens":1}"#);
    assert!(next.contains("length"));
    assert!(steps.load(Relaxed) < 50)
}

#[test]
fn chat_continuation() {
    let script = " to=user<|message|>Hi";
    let req = J::parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
    let n = chat::render(&req, &date(), "medium", &Tools::default())
        .unwrap()
        .0
        .len();
    let mut bytes = script.as_bytes().to_vec();
    bytes.rotate_right((n - 1) % script.len());
    let (addr, _) = start(bytes, false);
    let j = J::parse(&get(
        &addr,
        CHAT,
        &format!(
            r#"{{"messages":{},"max_tokens":{}}}"#,
            req["messages"],
            script.len()
        ),
    ));
    assert_eq!(j["choices"].arr()[0]["message"]["content"].s(), "Hi");
    let j = J::parse(&get(
        &addr,
        CHAT,
        r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hi"},{"role":"user","content":"next"}],"max_tokens":1}"#,
    ));
    assert_eq!(
        j["usage"]["prompt_tokens_details"]["cached_tokens"].n(),
        n + script.len() - 1
    );
}
#[test]
fn cache_chain_dirty_cancel_eviction_and_vision() {
    let e = MockEngine {
        script: vec![1],
        steps: Default::default(),
        delay: false,
        bytes: [[0]; 256],
    };
    let mut d = e.load();
    let mut c = PrefixCache::new(3);
    let ids = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(c.begin(&e, &mut d, &ids, true, false), 0);
    e.prepare_prefill(&mut d, true, 0, 8);
    for n in [1, 2, 3, 4, 4] {
        d.pos = n;
        c.tokens = ids[..n].to_vec();
        c.save(&e, &mut d);
    }
    c.generated_from(4);
    c.tokens.push(5);
    d.pos = 5;
    d.dirty = true;
    c.finish(&e, &mut d);
    assert_eq!(c.live_len(), 0);
    assert_eq!(c.begin(&e, &mut d, &ids, true, false), 4);
    assert!(!d.dirty);
    // Cancel partway through the next prefill. Only saved rows survive.
    d.pos = 6;
    c.tokens.extend([5, 6]);
    c.finish(&e, &mut d);
    assert_eq!(c.begin(&e, &mut d, &ids, true, false), 4);
    assert_eq!(c.begin(&e, &mut d, &ids[..4], true, false), 3);
    assert_eq!(c.begin(&e, &mut d, &ids[..3], true, false), 2);
    assert_eq!(c.begin(&e, &mut d, &ids[..2], true, false), 0);
    c.tokens = vec![1, 2, 3];
    d.pos = 3;
    c.save(&e, &mut d);
    c.generated_from(3);
    c.finish(&e, &mut d);
    assert_eq!(c.begin(&e, &mut d, &ids, false, true), 0);
    assert_eq!(c.begin(&e, &mut d, &ids, false, false), 0);
}
#[test]
fn disabled_checkpoints_allow_only_strict_continuation() {
    let e = MockEngine {
        script: vec![1],
        steps: Default::default(),
        delay: false,
        bytes: [[0]; 256],
    };
    let mut d = e.load();
    let mut c = PrefixCache::new(0);
    for (n, expected) in [(3, 0), (5, 3), (5, 0), (4, 0)] {
        let ids = vec![1; n];
        assert_eq!(c.begin(&e, &mut d, &ids, false, false), expected);
        c.tokens = ids;
        d.pos = n;
        c.save(&e, &mut d);
        c.generated_from(n);
        c.finish(&e, &mut d);
    }
}
#[test]
fn http_mixed_modes_and_equal_prompt() {
    let (addr, _) = start("a", false);
    for (prompt, temp, cached) in [
        ("hello", 0, 0),
        ("helloa!", 1, 6),
        ("helloa!?", 0, 6),
        ("helloa!?", 1, 7),
        ("helloa!", 0, 6),
    ] {
        let j = J::parse(&get(
            &addr,
            RAW,
            &format!(r#"{{"prompt":"{prompt}","temperature":{temp},"max_tokens":2}}"#),
        ));
        assert_eq!(
            j["usage"]["prompt_tokens_details"]["cached_tokens"].n(),
            cached
        );
    }
}
#[test]
fn chat_sse_tool_rollback_and_vision() {
    let (addr, _) = start("r", false);
    let req = |tail: &str, stream: bool| {
        format!(
            r#"{{"tools":[{{"type":"function","function":{{"name":"read"}}}}],"messages":[{{"role":"user","content":"inspect"}}{tail}],"stream":{stream},"max_tokens":8}}"#
        )
    };
    let first = J::parse(&get(&addr, CHAT, &req("", false)));
    let n = first["usage"]["prompt_tokens"].n();
    assert!(n > 0);
    let tail = r#",{"role":"assistant","tool_calls":[{"id":"t","function":{"name":"read","arguments":"{}"}}]},{"role":"tool","tool_call_id":"t","content":"ok"}"#;
    let s = get(&addr, CHAT, &req(tail, true));
    let end = s
        .lines()
        .filter_map(|line| line.strip_prefix("data: {"))
        .next_back()
        .unwrap();
    let j = J::parse(&format!("{{{end}"));
    assert_eq!(j["usage"]["prompt_tokens_details"]["cached_tokens"].n(), n);
    let vision = r#",{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,Yg=="}}]}"#;
    for next in [vision, tail] {
        let j = J::parse(&get(&addr, CHAT, &req(next, false)));
        assert!(j["usage"]["prompt_tokens"].n() > 0);
        assert_eq!(j["usage"]["prompt_tokens_details"]["cached_tokens"].n(), 0);
    }
}
#[test]
fn bad_requests() {
    let (addr, steps) = start("a", false);
    for body in [
        "{",
        r#"{"temperature":-1}"#,
        r#"{"messages":[]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}]}]}"#,
    ] {
        let mut out = String::new();
        request(&addr, CHAT, body).read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 400"));
        assert!(
            J::parse(out.split_once("\r\n\r\n").unwrap().1)["error"]["message"]
                .text()
                .is_some()
        )
    }
    assert_eq!(steps.load(Relaxed), 0)
}

const ANTHROPIC: &str = "/v1/messages";
const ANTHROPIC_COUNT: &str = "/v1/messages/count_tokens";

fn send_raw_http(addr: &Endpoint, raw_http: &str) -> String {
    let timeout = Some(Duration::from_secs(4));
    let mut s: Socket = match addr {
        Endpoint::Tcp(a) => {
            let s = TcpStream::connect(a).unwrap();
            s.set_read_timeout(timeout).unwrap();
            Box::new(s)
        }
        Endpoint::Local(tx) => {
            let (a, b) = Pipe::pair();
            tx.send(Box::new(b)).unwrap();
            Box::new(a)
        }
    };
    s.write_all(raw_http.as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn openai_compat_extensions_and_chunked_body() {
    let (addr, _) = start("a", false);
    // Single model retrieval (200 & 404)
    let m = J::parse(&get(&addr, &format!("/v1/models/{MODEL}"), ""));
    assert_eq!(m["id"].s(), MODEL);
    let nf = send_raw_http(&addr, "GET /v1/models/nonexistent HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(nf.starts_with("HTTP/1.1 404"));
    assert_eq!(
        J::parse(nf.split_once("\r\n\r\n").unwrap().1)["error"]["type"].s(),
        "not_found_error"
    );

    // CORS headers allow Anthropic SDK headers too
    let opt = send_raw_http(&addr, "OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(opt.starts_with("HTTP/1.1 204"));
    assert!(opt.contains("x-api-key"));
    assert!(opt.contains("anthropic-version"));

    // max_completion_tokens: null, n: 1, response_format: json_object, model echo, stream_options.include_usage
    let body = r#"{"model":"custom-model","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"max_completion_tokens":null,"n":1,"response_format":{"type":"json_object"},"stream":true,"stream_options":{"include_usage":true}}"#;
    let sse = get(&addr, CHAT, body);
    assert!(sse.contains(r#""model":"custom-model""#));
    assert!(sse.contains(r#""choices":[],"usage""#));
    assert!(sse.ends_with("data: [DONE]\n\n"));

    // n > 1 rejected cleanly
    let mut bad_n = String::new();
    request(
        &addr,
        CHAT,
        r#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#,
    )
    .read_to_string(&mut bad_n)
    .unwrap();
    assert!(bad_n.starts_with("HTTP/1.1 400"));

    // Transfer-Encoding: chunked POST body
    let payload = r#"{"prompt":"hi","max_tokens":1}"#;
    let chunked = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        payload.len(),
        payload
    );
    let resp = send_raw_http(&addr, &chunked);
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    let j = J::parse(resp.split_once("\r\n\r\n").unwrap().1);
    assert_eq!(j["choices"].arr()[0]["text"].s(), "a");
}

#[test]
fn anthropic_messages_sync_and_stream() {
    let script = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Hello!END...";
    let req_body = r#"{"model":"claude-sonnet-4-5","max_tokens":256,"system":[{"type":"text","text":"Be concise.","cache_control":{"type":"ephemeral"}}],"thinking":{"type":"enabled","budget_tokens":4096},"stop_sequences":["END"],"messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}]}"#;
    let tr = super::anthropic::translate_request(&J::parse(req_body), "medium", 256).unwrap();
    let n = chat::render(&tr.req, &date(), &tr.effort, &Tools::default())
        .unwrap()
        .0
        .len();
    let mut bytes = script.as_bytes().to_vec();
    bytes.rotate_right((n - 1) % script.len());
    let (addr, _) = start(bytes, false);

    // 1. count_tokens returns exact token count without mutating cache
    let cnt = J::parse(&get(&addr, ANTHROPIC_COUNT, req_body));
    assert_eq!(cnt["input_tokens"].n(), n);

    // 2. Non-streaming /v1/messages
    let resp = J::parse(&get(&addr, ANTHROPIC, req_body));
    assert_eq!(resp["type"].s(), "message");
    assert_eq!(resp["role"].s(), "assistant");
    assert_eq!(resp["model"].s(), "claude-sonnet-4-5");
    assert_eq!(resp["stop_reason"].s(), "stop_sequence");
    assert_eq!(resp["stop_sequence"].s(), "END");
    let blocks = resp["content"].arr();
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0]["type"].s(), "thinking");
    assert_eq!(blocks[0]["thinking"].s(), "plan");
    assert_eq!(blocks[1]["type"].s(), "text");
    assert_eq!(blocks[1]["text"].s(), "Hello!");
    assert_eq!(resp["usage"]["input_tokens"].n(), n);
    assert!(resp["usage"]["output_tokens"].n() > 0);

    // 3. Streaming /v1/messages
    let stream_body = req_body.replacen('{', r#"{"stream":true,"#, 1);
    let sse = get(&addr, ANTHROPIC, &stream_body);
    assert!(sse.contains("event: message_start\n"));
    assert!(sse.contains("event: ping\n"));
    assert!(sse.contains(r#""type":"thinking_delta""#));
    assert!(sse.contains(r#""type":"text_delta""#));
    assert!(sse.contains("event: content_block_stop\n"));
    assert!(sse.contains("event: message_delta\n"));
    assert!(sse.contains(r#""stop_reason":"stop_sequence""#));
    assert!(sse.contains(r#""stop_sequence":"END""#));
    assert!(sse.contains("event: message_stop\n"));
    let mut thinking = String::new();
    let mut text = String::new();
    for frame in sse.split("\n\n") {
        if let Some(line) = frame.lines().find(|l| l.starts_with("data: ")) {
            let j = J::parse(&line[6..]);
            match j["delta"]["type"].s() {
                "thinking_delta" => thinking += j["delta"]["thinking"].s(),
                "text_delta" => text += j["delta"]["text"].s(),
                _ => (),
            }
        }
    }
    assert_eq!((thinking, text), ("plan".into(), "Hello!".into()));
}

#[test]
fn anthropic_tool_use_vision_and_errors() {
    let script = r#" to=calc<|message|><atem:function_calls><atem:invoke name="calc"><atem:parameter name="x">42</atem:parameter></atem:invoke></atem:function_calls>STOP"#;
    let base_req = r#"{"model":"muse","max_tokens":256,"stop_sequences":["STOP"],"tools":[{"name":"calc","description":"Compute","input_schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}],"tool_choice":{"type":"auto"},"messages":[{"role":"user","content":"Compute 42"}]}"#;
    let tr = super::anthropic::translate_request(&J::parse(base_req), "medium", 256).unwrap();
    let tools = Tools::new(&tr.req).unwrap();
    let n = chat::render(&tr.req, &date(), &tr.effort, &tools)
        .unwrap()
        .0
        .len();
    let mut bytes = script.as_bytes().to_vec();
    bytes.rotate_right((n - 1) % script.len());
    let (addr, _) = start(bytes, false);

    // Non-streaming tool_use
    let resp = J::parse(&get(&addr, ANTHROPIC, base_req));
    assert_eq!(resp["stop_reason"].s(), "tool_use");
    let tu = &resp["content"].arr()[0];
    assert_eq!(tu["type"].s(), "tool_use");
    assert_eq!(tu["name"].s(), "calc");
    assert_eq!(tu["input"]["x"].n(), 42);
    assert!(tu["id"].s().starts_with("toolu_"));

    // Streaming tool_use
    let stream_req = base_req.replacen('{', r#"{"stream":true,"#, 1);
    let sse = get(&addr, ANTHROPIC, &stream_req);
    assert!(sse.contains(r#""type":"tool_use""#));
    assert!(sse.contains(r#""type":"input_json_delta""#));
    assert!(sse.contains(r#""stop_reason":"tool_use""#));

    // Multi-turn tool_result + trailing user text + base64 image block
    let follow_up = r#"{"model":"muse","max_tokens":4,"tools":[{"name":"calc","description":"Compute","input_schema":{"type":"object","properties":{"x":{"type":"integer"}}}}],"messages":[{"role":"user","content":"Compute 42"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"calc","input":{"x":42}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"84"},{"type":"text","text":"Now check this image"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"Yg=="}}]}]}"#;
    let fresp = J::parse(&get(&addr, ANTHROPIC, follow_up));
    assert_eq!(fresp["type"].s(), "message");
    assert!(fresp["usage"]["input_tokens"].n() > 0);

    // Anthropic error envelope
    let mut bad = String::new();
    request(&addr, ANTHROPIC, r#"{"messages":[]}"#)
        .read_to_string(&mut bad)
        .unwrap();
    assert!(bad.starts_with("HTTP/1.1 400"));
    let ej = J::parse(bad.split_once("\r\n\r\n").unwrap().1);
    assert_eq!(ej["type"].s(), "error");
    assert_eq!(ej["error"]["type"].s(), "invalid_request_error");
}

#[test]
fn webui_contains_math_table_ime_pdf_tool_and_history_support() {
    let (addr, _) = start("a", false);
    let html = get(&addr, "/", "");
    assert!(html.contains("katex"));
    assert!(html.contains("pdfjs-dist"));
    assert!(html.contains("pdfImgRange"));
    assert!(html.contains("data-pdf-preset=\"all\""));
    assert!(html.contains("compositionstart"));
    assert!(html.contains("compositionend"));
    assert!(html.contains("table-wrap"));
    assert!(html.contains("tool-card"));
    assert!(html.contains("indexedDB"));
    assert!(html.contains("/^(#{1,6})\\s+(.*)$/"));
}

#[test]
fn openai_multi_image_request_is_accepted() {
    let (addr, _) = start("ok", false);
    let body = r#"{"model":"muse","max_tokens":8,"messages":[{"role":"user","content":[{"type":"text","text":"compare"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,/9j/4AAQSkZJRg=="}}]}]}"#;
    let resp = get(&addr, CHAT, body);
    let j = J::parse(&resp);
    assert!(!j["choices"].arr()[0]["message"]["content"].s().is_empty());
}
