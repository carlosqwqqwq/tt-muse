use super::{CORS, Config, J, JSON, Job, Kind, MODEL};
use crate::json::quote;
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{atomic::Ordering::Relaxed, mpsc},
    time::Instant,
};

const MAX_BODY: usize = 128 * 1024 * 1024;

pub(super) trait Wire: Read + Write + Send {
    fn connected(&self) -> bool;
}
pub(super) type Socket = Box<dyn Wire>;
impl Wire for TcpStream {
    fn connected(&self) -> bool {
        if self.set_nonblocking(true).is_err() {
            return false;
        }
        let r = self.peek(&mut [0]);
        let _ = self.set_nonblocking(false);
        matches!(r, Ok(1..)) || r.is_err_and(|e| e.kind() == io::ErrorKind::WouldBlock)
    }
}
pub(super) fn reply(s: &mut Socket, status: &str, ty: &str, body: &str) -> io::Result<()> {
    write!(
        s,
        "HTTP/1.1 {status}\r\n{CORS}Content-Type: {ty}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}
pub(super) fn error(s: &mut Socket, status: &str, msg: &str) {
    let err_type = if status.starts_with("503") {
        "server_error"
    } else if status.starts_with("404") {
        "not_found_error"
    } else {
        "invalid_request_error"
    };
    let _ = reply(
        s,
        status,
        JSON,
        &format!(
            r#"{{"error":{{"message":{},"type":{},"param":null,"code":null}}}}"#,
            quote(msg),
            quote(err_type)
        ),
    );
}
pub(super) fn anthropic_error(s: &mut Socket, status: &str, msg: &str) {
    let err_type = if status.starts_with("503") {
        "overloaded_error"
    } else if status.starts_with("404") {
        "not_found_error"
    } else {
        "invalid_request_error"
    };
    let _ = reply(
        s,
        status,
        JSON,
        &format!(
            r#"{{"type":"error","error":{{"type":{},"message":{}}}}}"#,
            quote(err_type),
            quote(msg)
        ),
    );
}

fn read_chunked<R: BufRead>(reader: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let size_str = line.trim().split(';').next().unwrap_or("");
        let Ok(size) = usize::from_str_radix(size_str, 16) else {
            return Ok(None);
        };
        if size == 0 {
            // Drain trailing headers until empty line.
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 || line.trim().is_empty() {
                    break;
                }
            }
            return Ok(Some(out));
        }
        if out.len().saturating_add(size) > MAX_BODY {
            return Ok(None);
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if crlf != *b"\r\n" {
            return Ok(None);
        }
    }
}

fn model_json() -> String {
    format!(r#"{{"id":"{MODEL}","object":"model","created":0,"owned_by":"meta"}}"#)
}

pub(super) fn route(mut s: Socket, c: &Config, tx: mpsc::SyncSender<Job>) -> io::Result<()> {
    let mut reader = BufReader::new(&mut s);
    let mut header = String::new();
    loop {
        let i = header.len();
        let n = (&mut reader).take(16385).read_line(&mut header)?;
        if n == 0 || header.len() > 16384 {
            return Ok(());
        }
        if header[i..].trim().is_empty() {
            break;
        }
    }
    let mut lines = header.lines();
    let mut parts = lines.next().unwrap_or("").split_whitespace();
    let method = parts.next();
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("");
    let headers: Vec<(&str, &str)> = lines.filter_map(|l| l.split_once(':')).collect();

    let send_err = |sock: &mut Socket, kind: Option<Kind>, status: &str, msg: &str| {
        if kind.is_some_and(Kind::is_anthropic) {
            anthropic_error(sock, status, msg)
        } else {
            error(sock, status, msg)
        }
    };

    match (method, path) {
        (Some("OPTIONS"), _) => reply(&mut s, "204 No Content", JSON, ""),
        (Some("GET"), "/") => reply(
            &mut s,
            "200 OK",
            "text/html; charset=utf-8",
            include_str!("../webui.html"),
        ),
        (Some("GET"), "/health") => reply(
            &mut s,
            "200 OK",
            JSON,
            &format!(
                r#"{{"status":"ok","model":"{MODEL}","kv_mode":"{}","max_context":{},"cached_tokens":{},"wide_mode":{},"assistant":{},"apis":["openai","anthropic"]}}"#,
                c.kv,
                c.limit,
                c.cached.load(Relaxed),
                quote(crate::p150a::wide_mode_name()),
                c.assistant
            ),
        ),
        (Some("GET"), "/v1/models") => reply(
            &mut s,
            "200 OK",
            JSON,
            &format!(r#"{{"object":"list","data":[{}]}}"#, model_json()),
        ),
        (Some("GET"), p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            if id == MODEL {
                reply(&mut s, "200 OK", JSON, &model_json())
            } else {
                error(&mut s, "404 Not Found", "model not found");
                Ok(())
            }
        }
        (
            Some("POST"),
            "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/messages"
            | "/v1/messages/count_tokens",
        ) => {
            let kind = match path {
                "/v1/completions" => Kind::OpenAiCompletion,
                "/v1/messages" => Kind::AnthropicMessages,
                "/v1/messages/count_tokens" => Kind::AnthropicCountTokens,
                _ => Kind::OpenAiChat,
            };
            let start = Instant::now();
            let is_chunked = headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            });
            let body = if is_chunked {
                match read_chunked(&mut reader)? {
                    Some(b) if !b.is_empty() => b,
                    _ => {
                        send_err(&mut s, Some(kind), "400 Bad Request", "invalid chunked body");
                        return Ok(());
                    }
                }
            } else {
                let len = headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                    .and_then(|(_, v)| v.trim().parse::<usize>().ok());
                let Some(n @ 1..=MAX_BODY) = len else {
                    send_err(
                        &mut s,
                        Some(kind),
                        "400 Bad Request",
                        "expected Content-Length up to 64 MiB",
                    );
                    return Ok(());
                };
                let mut b = vec![0; n];
                reader.read_exact(&mut b)?;
                b
            };
            let Some(req) = std::str::from_utf8(&body).ok().and_then(J::try_parse) else {
                send_err(&mut s, Some(kind), "400 Bad Request", "invalid JSON");
                return Ok(());
            };
            if let Err(mpsc::TrySendError::Full(mut e) | mpsc::TrySendError::Disconnected(mut e)) =
                tx.try_send(Job {
                    socket: s,
                    kind,
                    req,
                    start,
                })
            {
                send_err(
                    &mut e.socket,
                    Some(kind),
                    "503 Service Unavailable",
                    "inference queue full",
                )
            }
            Ok(())
        }
        _ => {
            let k = path
                .starts_with("/v1/messages")
                .then_some(Kind::AnthropicMessages);
            send_err(&mut s, k, "404 Not Found", "unknown endpoint");
            Ok(())
        }
    }
}
