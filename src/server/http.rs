use super::{CORS, Config, J, JSON, Job, MODEL};
use crate::json::quote;
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{atomic::Ordering::Relaxed, mpsc},
    time::Instant,
};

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
    let _ = reply(
        s,
        status,
        JSON,
        &format!(
            r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
            quote(msg)
        ),
    );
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
                r#"{{"status":"ok","model":"{MODEL}","kv_mode":"{}","max_context":{},"cached_tokens":{},"wide_mode":{}}}"#,
                c.kv,
                c.limit,
                c.cached.load(Relaxed),
                quote(&std::env::var("MUSE_WIDE").unwrap_or_else(|_| "baseline".into()))
            ),
        ),
        (Some("GET"), "/v1/models") => reply(
            &mut s,
            "200 OK",
            JSON,
            &format!(
                r#"{{"object":"list","data":[{{"id":"{MODEL}","object":"model","created":0,"owned_by":"meta"}}]}}"#
            ),
        ),
        (Some("POST"), "/v1/chat/completions" | "/v1/completions") => {
            let start = Instant::now();
            let len = lines
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse::<usize>().ok());
            let Some(n @ 1..=16777216) = len else {
                error(
                    &mut s,
                    "400 Bad Request",
                    "expected Content-Length up to 16 MiB",
                );
                return Ok(());
            };
            let mut body = vec![0; n];
            reader.read_exact(&mut body)?;
            let Some(req) = std::str::from_utf8(&body).ok().and_then(J::try_parse) else {
                error(&mut s, "400 Bad Request", "invalid JSON");
                return Ok(());
            };
            if let Err(mpsc::TrySendError::Full(mut e) | mpsc::TrySendError::Disconnected(mut e)) =
                tx.try_send(Job {
                    socket: s,
                    raw: path == "/v1/completions",
                    req,
                    start,
                })
            {
                error(
                    &mut e.socket,
                    "503 Service Unavailable",
                    "inference queue full",
                )
            }
            Ok(())
        }
        _ => {
            error(&mut s, "404 Not Found", "unknown endpoint");
            Ok(())
        }
    }
}
