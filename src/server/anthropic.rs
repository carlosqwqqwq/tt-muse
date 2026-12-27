//! Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) compatibility layer.
use super::{CORS, J, JSON, MODEL, Result, Socket, http::reply};
use crate::{chat_template::Event, json::quote};
use std::{
    collections::HashMap,
    io::{self, Write},
};

fn obj(pairs: Vec<(&str, J)>) -> J {
    let mut m = HashMap::with_capacity(pairs.len());
    let mut keys = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        let key = k.to_string();
        if m.insert(key.clone(), v).is_none() {
            keys.push(key);
        }
    }
    J::O(m, keys)
}

fn text_content(v: &J) -> Result<String> {
    match v {
        J::S(s) => Ok(s.clone()),
        J::Null => Ok(String::new()),
        J::A(blocks) => {
            let mut out = String::new();
            for b in blocks {
                match b["type"].s() {
                    "text" => {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out += b["text"].text().ok_or("missing text block content")?;
                    }
                    "image" => {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out += "[image]";
                    }
                    _ => return Err("unsupported block inside tool_result or system"),
                }
            }
            Ok(out)
        }
        _ => Err("invalid content"),
    }
}

fn anthropic_image_part(b: &J) -> Result<J> {
    let src = &b["source"];
    let url = match src["type"].s() {
        "base64" => {
            let mime = src["media_type"]
                .text()
                .filter(|s| s.starts_with("image/"))
                .ok_or("invalid image media_type")?;
            let data = src["data"]
                .text()
                .filter(|s| !s.is_empty())
                .ok_or("missing base64 image data")?;
            format!("data:{mime};base64,{data}")
        }
        "url" => src["url"]
            .text()
            .filter(|s| s.starts_with("data:image/"))
            .ok_or("only data:image/... URLs are supported")?
            .to_string(),
        _ => return Err("unsupported image source type"),
    };
    Ok(obj(vec![
        ("type", J::S("image_url".into())),
        ("image_url", obj(vec![("url", J::S(url))])),
    ]))
}

pub(super) struct TranslatedAnthropic {
    pub req: J,
    pub model: String,
    pub effort: String,
}

/// Translate an Anthropic Messages API request into the internal OpenAI-shaped
/// JSON expected by [`crate::chat_template::render`] and `params()`.
pub(super) fn translate_request(
    req: &J,
    default_level: &str,
    default_max_tokens: usize,
) -> Result<TranslatedAnthropic> {
    let model = req["model"]
        .text()
        .filter(|s| !s.is_empty())
        .unwrap_or(MODEL)
        .to_string();

    // Map Anthropic thinking configuration to Muse Glimmer reasoning_effort.
    let effort = match &req["thinking"] {
        J::Null => default_level.to_string(),
        J::O(..) => match req["thinking"]["type"].s() {
            "disabled" => "low".into(),
            "adaptive" => default_level.into(),
            "enabled" => {
                let budget = req["thinking"]["budget_tokens"]
                    .s()
                    .parse::<usize>()
                    .unwrap_or(4096);
                match budget {
                    0..=1024 => "low".into(),
                    1025..=4096 => "medium".into(),
                    4097..=16384 => "high".into(),
                    _ => "xhigh".into(),
                }
            }
            _ => return Err("invalid thinking.type"),
        },
        _ => return Err("invalid thinking"),
    };

    let mut messages = Vec::new();
    match &req["system"] {
        J::Null => (),
        J::S(s) if !s.is_empty() => {
            messages.push(obj(vec![
                ("role", J::S("system".into())),
                ("content", J::S(s.clone())),
            ]));
        }
        J::S(_) => (),
        J::A(_) => {
            let sys = text_content(&req["system"])?;
            if !sys.is_empty() {
                messages.push(obj(vec![
                    ("role", J::S("system".into())),
                    ("content", J::S(sys)),
                ]));
            }
        }
        _ => return Err("invalid system prompt"),
    }

    let J::A(src_msgs) = &req["messages"] else {
        return Err("messages required");
    };
    if src_msgs.is_empty() {
        return Err("messages required");
    }

    for m in src_msgs {
        match m["role"].s() {
            "user" => match &m["content"] {
                J::S(s) => {
                    messages.push(obj(vec![
                        ("role", J::S("user".into())),
                        ("content", J::S(s.clone())),
                    ]));
                }
                J::A(blocks) => {
                    let mut user_parts: Vec<J> = Vec::new();
                    let flush_user = |parts: &mut Vec<J>, out: &mut Vec<J>| {
                        if !parts.is_empty() {
                            out.push(obj(vec![
                                ("role", J::S("user".into())),
                                ("content", J::A(std::mem::take(parts))),
                            ]));
                        }
                    };
                    for b in blocks {
                        match b["type"].s() {
                            "text" => {
                                let t = b["text"].text().ok_or("missing text")?;
                                user_parts.push(obj(vec![
                                    ("type", J::S("text".into())),
                                    ("text", J::S(t.into())),
                                ]));
                            }
                            "image" => {
                                user_parts.push(anthropic_image_part(b)?);
                            }
                            "document" => {
                                let src = &b["source"];
                                if src["type"].s() == "text" {
                                    let t = src["data"].text().ok_or("missing document text")?;
                                    user_parts.push(obj(vec![
                                        ("type", J::S("text".into())),
                                        ("text", J::S(t.into())),
                                    ]));
                                } else {
                                    return Err("only text document blocks are supported");
                                }
                            }
                            "tool_result" => {
                                flush_user(&mut user_parts, &mut messages);
                                let id = b["tool_use_id"]
                                    .text()
                                    .filter(|s| !s.is_empty())
                                    .ok_or("missing tool_use_id")?;
                                let mut body = text_content(&b["content"])?;
                                if b["is_error"] == J::Bool(true) && !body.starts_with("Error:") {
                                    body = format!("Error: {body}");
                                }
                                messages.push(obj(vec![
                                    ("role", J::S("tool".into())),
                                    ("tool_call_id", J::S(id.into())),
                                    ("content", J::S(body)),
                                ]));
                            }
                            _ => return Err("unsupported user content block"),
                        }
                    }
                    flush_user(&mut user_parts, &mut messages);
                }
                _ => return Err("invalid user content"),
            },
            "assistant" => match &m["content"] {
                J::S(s) => {
                    messages.push(obj(vec![
                        ("role", J::S("assistant".into())),
                        ("content", J::S(s.clone())),
                    ]));
                }
                J::A(blocks) => {
                    let mut text = String::new();
                    let mut thinking = String::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        match b["type"].s() {
                            "text" => {
                                text += b["text"].text().ok_or("missing assistant text")?;
                            }
                            "thinking" => {
                                thinking += b["thinking"].s();
                            }
                            "redacted_thinking" => (),
                            "tool_use" => {
                                let id = b["id"]
                                    .text()
                                    .filter(|s| !s.is_empty())
                                    .ok_or("missing tool_use id")?;
                                let name = b["name"]
                                    .text()
                                    .filter(|s| !s.is_empty())
                                    .ok_or("missing tool_use name")?;
                                let input = match &b["input"] {
                                    J::Null => J::O(HashMap::new(), vec![]),
                                    o @ J::O(..) => o.clone(),
                                    _ => return Err("tool_use input must be an object"),
                                };
                                tool_calls.push(obj(vec![
                                    ("id", J::S(id.into())),
                                    ("type", J::S("function".into())),
                                    (
                                        "function",
                                        obj(vec![("name", J::S(name.into())), ("arguments", input)]),
                                    ),
                                ]));
                            }
                            _ => return Err("unsupported assistant content block"),
                        }
                    }
                    let mut fields = vec![
                        ("role", J::S("assistant".into())),
                        ("content", J::S(text)),
                    ];
                    if !thinking.is_empty() {
                        fields.push(("reasoning_content", J::S(thinking)));
                    }
                    if !tool_calls.is_empty() {
                        fields.push(("tool_calls", J::A(tool_calls)));
                    }
                    messages.push(obj(fields));
                }
                _ => return Err("invalid assistant content"),
            },
            _ => return Err("invalid message role"),
        }
    }

    let mut out_fields = vec![("messages", J::A(messages))];

    // Forward sampling & control fields.
    if let Some(v) = req.get("max_tokens")
        && *v != J::Null
    {
        out_fields.push(("max_tokens", v.clone()));
    } else {
        out_fields.push(("max_tokens", J::N(default_max_tokens.to_string())));
    }
    for k in ["temperature", "top_p", "top_k", "stream"] {
        if let Some(v) = req.get(k)
            && *v != J::Null
        {
            out_fields.push((k, v.clone()));
        }
    }
    if let Some(v) = req.get("stop_sequences")
        && *v != J::Null
    {
        out_fields.push(("stop", v.clone()));
    }

    // Translate Anthropic tools -> OpenAI function tools.
    if let Some(v) = req.get("tools")
        && *v != J::Null
    {
        let J::A(arr) = v else {
            return Err("tools must be an array");
        };
        let mut oai_tools = Vec::with_capacity(arr.len());
        for t in arr {
            let name = t["name"]
                .text()
                .filter(|s| !s.is_empty())
                .ok_or("missing tool name")?;
            let desc = t["description"].s();
            let schema = match &t["input_schema"] {
                J::Null => J::O(HashMap::new(), vec![]),
                o @ J::O(..) => o.clone(),
                _ => return Err("tool input_schema must be an object"),
            };
            oai_tools.push(obj(vec![
                ("type", J::S("function".into())),
                (
                    "function",
                    obj(vec![
                        ("name", J::S(name.into())),
                        ("description", J::S(desc.into())),
                        ("parameters", schema),
                    ]),
                ),
            ]));
        }
        out_fields.push(("tools", J::A(oai_tools)));
    }

    if let Some(tc) = req.get("tool_choice")
        && *tc != J::Null
    {
        let mapped = match tc["type"].s() {
            "auto" => J::S("auto".into()),
            "any" => J::S("required".into()),
            "none" => J::S("none".into()),
            "tool" => {
                let n = tc["name"]
                    .text()
                    .filter(|s| !s.is_empty())
                    .ok_or("missing tool_choice.name")?;
                obj(vec![
                    ("type", J::S("function".into())),
                    ("function", obj(vec![("name", J::S(n.into()))])),
                ])
            }
            _ => return Err("invalid tool_choice"),
        };
        out_fields.push(("tool_choice", mapped));
    }

    Ok(TranslatedAnthropic {
        req: obj(out_fields),
        model,
        effort,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking,
    Text,
}

pub(super) struct AnthropicOutput<'a> {
    pub s: &'a mut Socket,
    pub msg_id: String,
    pub model: String,
    pub stream: bool,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub request_id: u128,
    active: ActiveBlock,
    next_index: usize,
    thinking: String,
    text: String,
    tool_blocks: Vec<String>,
}

impl<'a> AnthropicOutput<'a> {
    pub fn new(
        s: &'a mut Socket,
        model: String,
        stream: bool,
        input_tokens: usize,
        cached_tokens: usize,
        request_id: u128,
    ) -> Self {
        Self {
            s,
            msg_id: format!("msg_{request_id}"),
            model,
            stream,
            input_tokens,
            cached_tokens,
            request_id,
            active: ActiveBlock::None,
            next_index: 0,
            thinking: String::new(),
            text: String::new(),
            tool_blocks: Vec::new(),
        }
    }

    fn sse(&mut self, event: &str, data: &str) -> io::Result<()> {
        write!(self.s, "event: {event}\ndata: {data}\n\n")
    }

    pub fn start_stream(&mut self) -> io::Result<()> {
        write!(
            self.s,
            "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n\r\n"
        )?;
        let msg = format!(
            r#"{{"type":"message_start","message":{{"id":{},"type":"message","role":"assistant","content":[],"model":{},"stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{},"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":{}}}}}}}"#,
            quote(&self.msg_id),
            quote(&self.model),
            self.input_tokens,
            self.cached_tokens,
        );
        self.sse("message_start", &msg)?;
        self.sse("ping", r#"{"type":"ping"}"#)
    }

    fn close_active(&mut self) -> io::Result<()> {
        if self.active != ActiveBlock::None {
            if self.stream {
                let idx = self.next_index - 1;
                self.sse(
                    "content_block_stop",
                    &format!(r#"{{"type":"content_block_stop","index":{idx}}}"#),
                )?;
            }
            self.active = ActiveBlock::None;
        }
        Ok(())
    }

    pub fn event(&mut self, ev: Event) -> io::Result<()> {
        match ev {
            Event::Reasoning(t) => {
                self.thinking += &t;
                if self.stream {
                    if self.active != ActiveBlock::Thinking {
                        self.close_active()?;
                        let idx = self.next_index;
                        self.next_index += 1;
                        self.active = ActiveBlock::Thinking;
                        self.sse(
                            "content_block_start",
                            &format!(
                                r#"{{"type":"content_block_start","index":{idx},"content_block":{{"type":"thinking","thinking":""}}}}"#
                            ),
                        )?;
                    }
                    let idx = self.next_index - 1;
                    self.sse(
                        "content_block_delta",
                        &format!(
                            r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"thinking_delta","thinking":{}}}}}"#,
                            quote(&t)
                        ),
                    )?;
                }
            }
            Event::Content(t) => {
                self.text += &t;
                if self.stream {
                    if self.active != ActiveBlock::Text {
                        self.close_active()?;
                        let idx = self.next_index;
                        self.next_index += 1;
                        self.active = ActiveBlock::Text;
                        self.sse(
                            "content_block_start",
                            &format!(
                                r#"{{"type":"content_block_start","index":{idx},"content_block":{{"type":"text","text":""}}}}"#
                            ),
                        )?;
                    }
                    let idx = self.next_index - 1;
                    self.sse(
                        "content_block_delta",
                        &format!(
                            r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"text_delta","text":{}}}}}"#,
                            quote(&t)
                        ),
                    )?;
                }
            }
            Event::ToolCall {
                id,
                name,
                arguments_json,
                ..
            } => {
                let tool_id = format!("toolu_{id}_{}", self.request_id);
                let input_obj = match J::try_parse(&arguments_json) {
                    Some(v @ J::O(..)) => v.to_string(),
                    _ => "{}".into(),
                };
                self.tool_blocks.push(format!(
                    r#"{{"type":"tool_use","id":{},"name":{},"input":{input_obj}}}"#,
                    quote(&tool_id),
                    quote(&name)
                ));
                if self.stream {
                    self.close_active()?;
                    let idx = self.next_index;
                    self.next_index += 1;
                    self.sse(
                        "content_block_start",
                        &format!(
                            r#"{{"type":"content_block_start","index":{idx},"content_block":{{"type":"tool_use","id":{},"name":{},"input":{{}}}}}}"#,
                            quote(&tool_id),
                            quote(&name)
                        ),
                    )?;
                    self.sse(
                        "content_block_delta",
                        &format!(
                            r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"input_json_delta","partial_json":{}}}}}"#,
                            quote(&arguments_json)
                        ),
                    )?;
                    self.sse(
                        "content_block_stop",
                        &format!(r#"{{"type":"content_block_stop","index":{idx}}}"#),
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn finish(
        &mut self,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        output_tokens: usize,
    ) -> io::Result<()> {
        let final_reason = if !self.tool_blocks.is_empty() {
            "tool_use"
        } else {
            stop_reason
        };
        let stop_seq_json = stop_sequence.map_or_else(|| "null".to_string(), quote);
        if self.stream {
            self.close_active()?;
            self.sse(
                "message_delta",
                &format!(
                    r#"{{"type":"message_delta","delta":{{"stop_reason":{},"stop_sequence":{stop_seq_json}}},"usage":{{"output_tokens":{output_tokens}}}}}"#,
                    quote(final_reason)
                ),
            )?;
            return self.sse("message_stop", r#"{"type":"message_stop"}"#);
        }
        let mut blocks = Vec::new();
        if !self.thinking.is_empty() {
            blocks.push(format!(
                r#"{{"type":"thinking","thinking":{}}}"#,
                quote(&self.thinking)
            ));
        }
        if !self.text.is_empty() || self.tool_blocks.is_empty() {
            blocks.push(format!(
                r#"{{"type":"text","text":{}}}"#,
                quote(&self.text)
            ));
        }
        blocks.extend(self.tool_blocks.iter().cloned());
        let body = format!(
            r#"{{"id":{},"type":"message","role":"assistant","model":{},"content":[{}],"stop_reason":{},"stop_sequence":{stop_seq_json},"usage":{{"input_tokens":{},"output_tokens":{output_tokens},"cache_creation_input_tokens":0,"cache_read_input_tokens":{}}}}}"#,
            quote(&self.msg_id),
            quote(&self.model),
            blocks.join(","),
            quote(final_reason),
            self.input_tokens,
            self.cached_tokens,
        );
        reply(self.s, "200 OK", JSON, &body)
    }
}
