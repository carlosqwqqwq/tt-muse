mod anthropic;
mod engine;
mod http;
#[cfg(test)]
mod tests;
mod worker;

use crate::{json::J, sampler::SamplingParams};
pub use engine::{InferenceEngine, P150, Prediction};
use http::{Socket, anthropic_error, error, route};
use std::{
    net::TcpListener,
    sync::atomic::AtomicUsize,
    time::{Duration, Instant},
};
use worker::dispatch;

const MODEL: &str = "muse-glimmer-1.5-30b-nvfp4";
const JSON: &str = "application/json";
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n";
type Result<T> = std::result::Result<T, &'static str>;

pub fn date() -> String {
    std::process::Command::new("date")
        .arg("+%F")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default()
}

struct Config {
    kv: String,
    limit: usize,
    defaults: SamplingParams,
    level: String,
    assistant: bool,
    cached: AtomicUsize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    OpenAiChat,
    OpenAiCompletion,
    AnthropicMessages,
    AnthropicCountTokens,
}

impl Kind {
    pub(super) fn is_anthropic(self) -> bool {
        matches!(self, Self::AnthropicMessages | Self::AnthropicCountTokens)
    }
}

struct Job {
    socket: Socket,
    kind: Kind,
    req: J,
    start: Instant,
}

pub fn serve<E: InferenceEngine>(
    listener: TcpListener,
    engine: E,
    kv: String,
    limit: usize,
    defaults: SamplingParams,
    level: String,
) {
    let sockets = listener.incoming().filter_map(|r| {
        let s = r.ok()?;
        s.set_read_timeout(Some(Duration::from_secs(60))).ok()?;
        s.set_write_timeout(Some(Duration::from_secs(60))).ok()?;
        s.set_nodelay(true).ok()?;

        Some(Box::new(s) as Socket)
    });
    let assistant = engine.has_assistant();
    dispatch(
        sockets,
        engine,
        Config {
            kv,
            limit,
            defaults,
            level,
            assistant,
            cached: AtomicUsize::new(0),
        },
    )
}
