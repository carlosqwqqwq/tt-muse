// Fixed training instructions from Muse Glimmer 1.5 chat_template.jinja.
const INTRO: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
"#;
const EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;
use crate::json::{J, quote};
type Result<T> = std::result::Result<T, &'static str>;
fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}
fn header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}
fn attr(s: &str) -> String {
    header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
fn unescape(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}
pub struct ImageInput {
    pub mime: String,
    pub bytes: Vec<u8>,
}
fn image(s: &str) -> Option<ImageInput> {
    let (mime, data) = s.strip_prefix("data:")?.split_once(";base64,")?;
    if !mime.starts_with("image/") || data.is_empty() || !data.len().is_multiple_of(4) {
        return None;
    }
    let mut bytes = vec![];
    let mut bits = 0;
    let mut acc = 0u32;
    for c in data.trim_end_matches('=').bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((acc >> bits) as u8)
        }
    }
    if bytes.is_empty()
        || bits > 4
        || data.len() - data.trim_end_matches('=').len() != bits / 2
        || acc & ((1 << bits) - 1) != 0
    {
        return None;
    }
    Some(ImageInput {
        mime: mime.into(),
        bytes,
    })
}
fn content(v: &J, images: &mut Vec<ImageInput>) -> Result<String> {
    match v {
        J::S(s) => Ok(esc(s)),
        J::Null => Ok(String::new()),
        J::A(parts) => {
            let mut out = String::new();
            for p in parts {
                match p["type"].s() {
                    "text" | "input_text" | "output_text" => {
                        out += &esc(p["text"].text().ok_or("missing text")?)
                    }
                    "image" | "input_image" | "image_url" => {
                        let u = &p["image_url"];
                        let url = u
                            .text()
                            .or(u["url"].text())
                            .or(p["image"].text())
                            .unwrap_or("");
                        images.push(image(url).ok_or("expected data:image/...;base64,...")?);
                        out += "<|patch|>"
                    }
                    "video" | "input_video" | "video_url" => out += "<|video|>",
                    _ => return Err("unknown content part"),
                }
            }
            Ok(out)
        }
        _ => Err("invalid content"),
    }
}
pub fn effort(s: &str) -> Result<u16> {
    match s {
        "low" => Ok(8),
        "medium" => Ok(32),
        "high" => Ok(256),
        "xhigh" => Ok(512),
        _ => Err("invalid reasoning_effort"),
    }
}
fn function(t: &J) -> &J {
    t.get("function").unwrap_or(t)
}
fn name(f: &J) -> Result<&str> {
    f["name"]
        .text()
        .filter(|s| !s.is_empty())
        .ok_or("missing function name")
}
fn schema(n: &str, f: &J) -> Result<String> {
    let d = f["description"].s();
    let fields = if f["defer_loading"] == J::Bool(true) {
        format!(
            r#""description": {}, "defer_loading": true"#,
            quote(&format!(
                "{d} [deferred: use tool_search to load full schema]"
            ))
        )
    } else {
        let p = &f["parameters"];
        let params = match p {
            J::Null => None,
            J::O(m, _) if m.is_empty() => None,
            J::O(m, _) => {
                let mut s = p.to_string();
                if !m.contains_key("additionalProperties") {
                    s.pop();
                    s.push_str(", \"additionalProperties\": false}")
                }
                Some(s)
            }
            _ => return Err("parameters must be an object"),
        }
        .unwrap_or_else(|| {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into()
        });
        format!(r#""description": {}, "parameters": {params}"#, quote(d))
    };
    Ok(esc(&format!("\n{{\"name\": {}, {fields}}}", quote(n))))
}
#[derive(Default)]
pub struct Tools {
    functions: Vec<(String, J)>,
    defs: String,
    recipients: Vec<String>,
    pub forced: Option<String>,
    pub disabled: bool,
}
impl Tools {
    pub fn new(req: &J) -> Result<Self> {
        let mut out = Self::default();
        let choice = &req["tool_choice"];
        let selected = match choice.text() {
            Some("none") => {
                out.disabled = true;
                return Ok(out);
            }
            Some("auto") => None,
            Some("required") => {
                out.forced = Some(String::new());
                None
            }
            None if *choice == J::Null => None,
            None if choice["type"].s() == "function" => {
                let n = name(function(choice))?;
                out.forced = Some(n.into());
                Some(n)
            }
            _ => return Err("invalid tool_choice"),
        };
        if !matches!(req["tools"], J::Null | J::A(_)) {
            return Err("tools must be an array");
        }
        let mut meta = String::new();
        let mut lines = String::new();
        let mut loose = false;
        for t in req["tools"].arr() {
            if t["type"].s() == "namespace" {
                let ns = name(t)?;
                let deferred = t["defer_loading"] == J::Bool(true);
                let mut desc = t["description"].s().to_owned();
                if deferred {
                    if !desc.is_empty() {
                        desc.push(' ')
                    }
                    desc += "[deferred: use tool_search to discover functions]"
                }
                let flag = if deferred {
                    ", \"has_deferred_functions\": true"
                } else {
                    ""
                };
                meta += &esc(&format!(
                    "\n{{\"name\": {}, \"description\": {}{flag}}}",
                    quote(ns),
                    quote(&desc)
                ));
                out.recipients.push(format!("{}.*", header(ns)));
                let members = t["tools"].arr();
                let mixed = members
                    .iter()
                    .any(|m| function(m)["defer_loading"] != J::Bool(false));
                for m in members {
                    let f = function(m);
                    let n = format!("{ns}.{}", name(f)?);
                    if selected.is_some_and(|s| s != n) {
                        continue;
                    }
                    if !deferred || (mixed && f["defer_loading"] == J::Bool(false)) {
                        lines += &schema(&n, f)?
                    }
                    out.functions.push((n, f.clone()))
                }
            } else {
                let f = function(t);
                let n = name(f)?;
                if selected.is_some_and(|s| s != n) {
                    continue;
                }
                if !loose {
                    meta += "\n{\"name\": \"\", \"description\": \"\"}";
                    out.recipients
                        .push(format!("[func_name] (e.g., {})", header(n)));
                    loose = true
                }
                lines += &schema(n, f)?;
                out.functions.push((n.into(), f.clone()))
            }
        }
        if out.forced.is_some() && out.functions.is_empty() {
            return Err("tool_choice requires a matching tool");
        }
        out.recipients.sort();
        out.recipients.dedup();
        if !meta.is_empty() {
            out.defs =
                format!("{INTRO}// Tool metadata{meta}\n// Function schemas{lines}{EXAMPLES}")
        }
        Ok(out)
    }
}
pub fn render(
    req: &J,
    date: &str,
    level: &str,
    tools: &Tools,
) -> Result<(String, Vec<ImageInput>)> {
    let strength = effort(level)?;
    let mut images = vec![];
    let messages = req["messages"].arr();
    let mut rest = messages;
    let first = messages.first().ok_or("messages required")?;
    let mut sys = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if !date.is_empty() {
        sys.push(format!("Current date: {date}."))
    }
    let mut explicit = false;
    if matches!(first["role"].s(), "system" | "developer") {
        let s = content(&first["content"], &mut images)?
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        explicit = s.to_lowercase().contains("reasoning strength:");
        if !s.is_empty() {
            sys.push(s)
        }
        rest = &messages[1..]
    }
    let mut recipients = String::new();
    let mut extra = "";
    if !tools.defs.is_empty() {
        sys.push(tools.defs.clone());
        for n in &tools.recipients {
            recipients += &format!("\"{n}\", ")
        }
        extra = "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    let rf = &req["response_format"];
    if rf["type"].s() == "json_schema" && matches!(rf["json_schema"]["schema"], J::O(..)) {
        sys.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}",esc(&rf["json_schema"]["schema"].to_string())))
    } else if rf["type"].s() == "json_object" {
        sys.push("In your final response to the user's latest message, respond with a single valid JSON object only.".into())
    }
    if !explicit {
        sys.push(format!("Reasoning strength: {strength}."))
    }
    sys.push(format!(r#"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
{extra}- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", {recipients}"user"."#));
    let mut out = format!(
        "<|begin_of_text|><|start|>system<|message|>{}<|eot|>",
        sys.join("\n\n")
    );
    for (i, m) in rest.iter().enumerate() {
        let body = content(&m["content"], &mut images)?;
        match m["role"].s() {
            role @ ("system" | "developer" | "user") => {
                out += &format!("<|start|>{role}<|message|>");
                if role == "user"
                    && m["render_timestamp"] == J::Bool(true)
                    && !m["timestamp"].s().is_empty()
                {
                    out += &format!("[{}] ", header(m["timestamp"].s()))
                }
                out += &body;
                out += "<|eot|>"
            }
            "tool" => {
                let id = m["tool_call_id"].s();
                let mut n = m["name"].s();
                if n.is_empty() && !id.is_empty() {
                    n = messages
                        .iter()
                        .flat_map(|x| x["tool_calls"].arr())
                        .rfind(|x| x["id"].s() == id)
                        .map_or(id, |x| x["function"]["name"].s())
                }
                if n.is_empty() {
                    return Err("missing tool name or id");
                }
                out += &format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{body}\n</tool_output><|eot|>",
                    header(n),
                    attr(n)
                )
            }
            "assistant" => {
                let r = m["reasoning_content"]
                    .text()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(m["reasoning"].s());
                if !r.is_empty() {
                    out += &format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(r))
                }
                let calls = m["tool_calls"].arr();
                if calls.is_empty() {
                    if !body.is_empty() || r.is_empty() {
                        let n = m["recipient"]
                            .text()
                            .filter(|s| !s.is_empty())
                            .unwrap_or("user");
                        let end = n == "user"
                            || (!matches!(n, "self" | "commentary")
                                && m["end_turn"] == J::Bool(true));
                        out += &format!("<|start|>assistant to={}<|message|>{body}", header(n));
                        out += if end { "<|eot|>" } else { "<|eom|>" }
                    }
                } else {
                    if !body.is_empty() {
                        out += &format!("<|start|>assistant to=commentary<|message|>{body}<|eom|>")
                    }
                    for (j, tc) in calls.iter().enumerate() {
                        let f = function(tc);
                        let n = name(f)?;
                        out += &format!(
                            "<|start|>assistant to={}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                            header(n),
                            attr(n)
                        );
                        let parsed;
                        let mut a = &f["arguments"];
                        if let J::S(s) = a {
                            parsed = if s.trim().is_empty() {
                                J::O(Default::default(), vec![])
                            } else {
                                J::try_parse(s).ok_or("invalid arguments JSON")?
                            };
                            a = &parsed
                        } else if *a == J::Null {
                            parsed = J::O(Default::default(), vec![]);
                            a = &parsed
                        }
                        let J::O(map, keys) = a else {
                            return Err("expected arguments object");
                        };
                        for k in keys {
                            let v = &map[k];
                            let value = match v {
                                J::S(s) => esc(s),
                                _ => esc(&v.to_string()),
                            };
                            out += &format!(
                                "<atem:parameter name=\"{}\">{value}</atem:parameter>\n",
                                attr(k)
                            )
                        }
                        out += "</atem:invoke>\n</atem:function_calls>";
                        out += if j + 1 < calls.len()
                            || rest
                                .get(i + 1)
                                .is_some_and(|x| x["role"].s() == "assistant")
                        {
                            "<|eom|>"
                        } else {
                            "<|eot|>"
                        }
                    }
                }
            }
            _ => return Err("invalid role"),
        }
    }
    out += "<|start|>assistant";
    // Jinja has no tool_choice variable. Constrain the generated recipient prefix.
    if let Some(n) = &tools.forced {
        out += " to=";
        out += &header(if n.is_empty() { "tool" } else { n });
        out += "<|message|>";
        out += "<atem:function_calls>\n<atem:invoke name=\"";
        if !n.is_empty() {
            out += &attr(n);
            out += "\">\n"
        }
    }
    Ok((out, images))
}
#[derive(Debug, PartialEq)]
pub enum Event {
    Content(String),
    Reasoning(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments_json: String,
    },
}
const OPEN: &str = "<atem:function_calls>";
const CLOSE: &str = "</atem:function_calls>";
fn tag(s: &mut &str, prefix: &str) -> Option<String> {
    let (name, tail) = s.trim_start().strip_prefix(prefix)?.split_once("\">")?;
    *s = tail;
    Some(unescape(name))
}
fn calls(mut s: &str, tools: &Tools, offset: usize) -> Option<Vec<Event>> {
    let mut events = vec![];
    while !s.trim().is_empty() {
        let name = tag(&mut s, "<atem:invoke name=\"")?;
        let schema = tools.functions.iter().find(|x| x.0 == name);
        if name.is_empty()
            || tools
                .forced
                .as_ref()
                .is_some_and(|n| schema.is_none() || (!n.is_empty() && *n != name))
        {
            return None;
        }
        let mut args = vec![];
        while !s.trim_start().starts_with("</atem:invoke>") {
            let key = tag(&mut s, "<atem:parameter name=\"")?;
            let (body, tail) = s.split_once("</atem:parameter>")?;
            s = tail;
            let val = unescape(body);
            let ty = schema
                .map(|x| x.1["parameters"]["properties"][&key]["type"].s())
                .unwrap_or("");
            let json = if ty == "string" {
                quote(&val)
            } else {
                J::try_parse(&val).map_or_else(|| quote(&val), |v| v.to_string())
            };
            args.push(format!("{}:{json}", quote(&key)));
        }
        s = s.trim_start().strip_prefix("</atem:invoke>")?;
        let index = offset + events.len();
        events.push(Event::ToolCall {
            index,
            id: format!("call_{index}"),
            name,
            arguments_json: format!("{{{}}}", args.join(",")),
        })
    }
    (!events.is_empty()).then_some(events)
}
pub struct StreamParser<'a> {
    tools: &'a Tools,
    buf: String,
    header: bool,
    private: bool,
    block: Option<String>,
    index: usize,
    done: bool,
}
impl<'a> StreamParser<'a> {
    pub fn new(tools: &'a Tools) -> Self {
        Self {
            tools,
            buf: String::new(),
            header: true,
            private: false,
            block: None,
            index: 0,
            done: false,
        }
    }
    fn text(&self, s: String) -> Event {
        if self.private {
            Event::Reasoning(s)
        } else {
            Event::Content(s)
        }
    }
    pub fn push(&mut self, s: &str) -> Vec<Event> {
        let mut out = vec![];
        if self.done {
            return out;
        }
        self.buf.push_str(s);
        while !self.buf.is_empty() {
            if let Some(block) = &mut self.block {
                let Some((body, tail)) = self.buf.split_once(CLOSE) else {
                    // Retain only the potential closing tag in the scan buffer.
                    let i = self
                        .buf
                        .rfind('<')
                        .filter(|&i| CLOSE.starts_with(&self.buf[i..]))
                        .unwrap_or(self.buf.len());
                    block.extend(self.buf.drain(..i));
                    break;
                };
                block.push_str(body);
                let body = self.block.take().unwrap();
                self.buf = tail.into();
                if let Some(events) = calls(&body, self.tools, self.index) {
                    self.index += events.len();
                    out.extend(events)
                } else if self.tools.forced.is_none() {
                    out.push(self.text(format!("{OPEN}{body}{CLOSE}")))
                }
                continue;
            }
            if self.header {
                let h = self.buf.trim_start();
                if ["<|start|>assistant", "assistant to=", "to=", "<|message|>"]
                    .iter()
                    .any(|x| x.starts_with(h))
                {
                    break;
                }
                if h.starts_with("to=")
                    || h.starts_with("<|start|>assistant")
                    || h.starts_with("assistant to=")
                    || h.starts_with("<|message|>")
                {
                    let Some((prefix, tail)) = h.split_once("<|message|>") else {
                        break;
                    };
                    self.private = prefix.ends_with("to=self");
                    self.buf = tail.into();
                    self.header = false;
                    continue;
                }
                self.header = false
            }
            let markers = [
                "<|eom|>",
                "<|eot|>",
                "<|end_of_text|>",
                "<|start|>assistant",
                OPEN,
            ];
            let active = if self.private || self.tools.disabled {
                &markers[..4]
            } else {
                &markers[..]
            };
            let cut = self
                .buf
                .match_indices('<')
                .find(|(i, _)| {
                    let tail = &self.buf[*i..];
                    active
                        .iter()
                        .any(|m| tail.starts_with(m) || m.starts_with(tail))
                })
                .map_or(self.buf.len(), |x| x.0);
            if cut > 0 {
                let text = self.buf.drain(..cut).collect();
                out.push(self.text(text));
                continue;
            }
            let Some(m) = active.iter().find(|m| self.buf.starts_with(**m)) else {
                break;
            };
            if *m != markers[3] {
                self.buf.drain(..m.len());
            }
            match *m {
                OPEN => self.block = Some(String::new()),
                "<|eom|>" | "<|start|>assistant" => {
                    self.header = true;
                    self.private = false
                }
                _ => {
                    self.done = true;
                    self.buf.clear();
                    break;
                }
            }
        }
        out
    }
    pub fn finish(&mut self) -> Vec<Event> {
        if self.block.is_some()
            || self.buf.is_empty()
            || self.buf.starts_with("<|")
            || self.buf.trim_start().starts_with("to=")
        {
            return vec![];
        }
        let s = std::mem::take(&mut self.buf);
        vec![self.text(s)]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn template() {
        let req = J::parse(
            r#"{"messages":[{"role":"developer","content":"Reasoning effort: 8."},{"role":"user","content":[{"type":"text","text":"<|x"},{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}]},{"role":"assistant","reasoning_content":"r","tool_calls":[{"id":"1","function":{"name":"f","arguments":"{\"a\":true}"}}]},{"role":"tool","tool_call_id":"1","content":"ok"}],"tools":[{"type":"function","function":{"name":"f"}}]}"#,
        );
        let (p, images) = render(&req, "", "medium", &Tools::new(&req).unwrap()).unwrap();
        assert_eq!(images[0].bytes, b"a");
        assert_eq!(p.matches("Reasoning strength:").count(), 1);
        assert!(p.contains("Reasoning strength: 8.\n\nIn this environment"));
        assert!(p.contains(r#"{"name": "f", "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}"#));
        assert!(p.ends_with("<|start|>user<|message|>< |x<|patch|><|eot|><|start|>assistant to=self<|message|>r<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|><|start|>tool f<|message|><tool_output name=\"f\">\nok\n</tool_output><|eot|><|start|>assistant"));
    }
    #[test]
    fn split() {
        let req = J::parse(
            r#"{"tools":[{"function":{"name":"f","parameters":{"properties":{"x":{"type":"string"}}}}}]}"#,
        );
        let tools = Tools::new(&req).unwrap();
        let mut parser = StreamParser::new(&tools);
        let invoke = r#"<atem:invoke name="f"><atem:parameter name="x">123</atem:parameter><atem:parameter name="a&amp;b">[true,2]</atem:parameter></atem:invoke>"#;
        let s = format!(
            " to=self<|message|>r<|eom|><|start|>assistant to=user<|message|>日<|eom|><|start|>assistant to=f<|message|>{OPEN}{invoke}{invoke}{CLOSE}<|eom|><|start|>assistant to=f<|message|>{OPEN}{invoke}{CLOSE}<|eot|>"
        );
        let events: Vec<_> = s
            .chars()
            .flat_map(|c| parser.push(&c.to_string()))
            .collect();
        assert_eq!(events[0], Event::Reasoning("r".into()));
        assert_eq!(events[1], Event::Content("日".into()));
        assert_eq!(events.len(), 5);
        for (i, e) in events[2..].iter().enumerate() {
            assert_eq!(
                *e,
                Event::ToolCall {
                    index: i,
                    id: format!("call_{i}"),
                    name: "f".into(),
                    arguments_json: r#"{"x":"123","a&b":[true, 2]}"#.into()
                }
            )
        }
    }

    #[test]
    fn golden() {
        let req = J::parse(r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        for (level, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
            let actual = render(&req, "2026-12-22", level, &Tools::default())
                .unwrap()
                .0;
            let expected =
                crate::tokenizer::chat("Hi", "2026-12-22").replace("512.", &format!("{strength}."));
            assert_eq!(actual, expected)
        }
    }
    #[test]
    fn choices() {
        for (choice, suffix) in [
            (r#""required""#, "f\">\n"),
            (r#"{"type":"function","function":{"name":"f"}}"#, ""),
        ] {
            let j = J::parse(&format!(
                r#"{{"tool_choice":{choice},"messages":[{{"role":"user","content":"Hi"}}],"tools":[{{"function":{{"name":"f"}}}}]}}"#
            ));
            let t = Tools::new(&j).unwrap();
            let p = render(&j, "", "low", &t).unwrap().0;
            let mut parser = StreamParser::new(&t);
            assert!(
                parser
                    .push(p.rsplit_once("<|start|>assistant").unwrap().1)
                    .is_empty()
            );
            let events = parser.push(&format!("{suffix}</atem:invoke>\n</atem:function_calls>"));
            assert!(matches!(events.as_slice(),[Event::ToolCall{name,..}] if name=="f"));
        }
        let j = J::parse(
            r#"{"tool_choice":"none","messages":[{"role":"user","content":"Hi"}],"tools":[{"function":{"name":"f"}}]}"#,
        );
        let t = Tools::new(&j).unwrap();
        assert!(!render(&j, "", "low", &t).unwrap().0.contains(OPEN));
        let mut parser = StreamParser::new(&t);
        assert_eq!(
            parser.push("plain text"),
            vec![Event::Content("plain text".into())]
        );
    }
}
