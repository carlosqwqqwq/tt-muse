//! Optional clock feedback at completed layer-major launches. No device
//! requests are outstanding here, so a sleep actually idles the card.
use std::time::{Duration, Instant};

const CLOCK: &str = "/sys/class/tenstorrent/tenstorrent!0/tt_aiclk";

pub(super) struct Pacer {
    began: Instant,
    sampled: Instant,
    previous: Option<u32>,
}

fn delay(busy: f64, previous: Option<u32>, mhz: u32) -> Duration {
    let drop = previous.unwrap_or(mhz).saturating_sub(mhz);
    let projected = mhz as f64 - 0.8 * drop as f64 / busy;
    Duration::from_secs_f64((busy * 3.0 * (860.0 - projected) / 860.0).clamp(0., 0.3))
}

impl Pacer {
    pub(super) fn enabled() -> Option<Self> {
        (std::env::var("MUSE_PREFILL_PACE").as_deref() == Ok("1")).then(|| {
            let now = Instant::now();
            Self {
                began: now,
                sampled: now,
                previous: None,
            }
        })
    }

    pub(super) fn begin_prompt(&mut self) {
        let now = Instant::now();
        if now - self.sampled >= Duration::from_secs(1) {
            self.began = now;
            self.previous = None;
        }
        self.sampled = now;
    }

    pub(super) fn between_launches(state: &mut Option<Self>) {
        let Some(pacer) = state else { return };
        let now = Instant::now();
        let busy = (now - pacer.sampled).as_secs_f64();
        // Protect short cold prompts.
        if busy < 0.15 {
            return;
        }
        pacer.sampled = now;
        let Some(mhz) = std::fs::read_to_string(CLOCK)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|v| (800..=1500).contains(v))
        else {
            *state = None;
            return;
        };
        let previous = pacer.previous.replace(mhz);
        if now - pacer.began < Duration::from_secs(3) {
            return;
        }
        let rest = delay(busy, previous, mhz);
        if !rest.is_zero() {
            std::thread::sleep(rest);
            pacer.sampled = Instant::now();
            pacer.previous = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_feedback() {
        assert!(delay(0.2, Some(1350), 1300).is_zero());
        assert!(delay(0.2, Some(800), 1000).is_zero());
        assert_eq!(delay(0.2, Some(1350), 900), Duration::from_millis(300));
        assert!(delay(0.2, None, 800) > Duration::ZERO);
        assert!(delay(0.2, None, 860).is_zero());
    }
}
