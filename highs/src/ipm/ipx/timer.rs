//! Port of `highs/ipm/ipx/timer.cc`, `timer.h`.

use std::sync::OnceLock;
use std::time::Instant;

/// steady_clock::now() in seconds.
fn read() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

#[derive(Debug, Clone)]
pub struct Timer {
    t0_: f64,
    pub offset_: f64,
}

impl Timer {
    pub fn new(offset: f64) -> Self {
        let mut t = Timer { t0_: 0.0, offset_: offset };
        t.reset(true);
        t
    }
    pub fn elapsed(&self) -> f64 {
        read() - self.t0_
    }
    pub fn reset(&mut self, first: bool) {
        if !first {
            self.offset_ -= self.t0_;
        }
        self.t0_ = read();
        if !first {
            self.offset_ += self.t0_;
        }
    }
}

impl Default for Timer {
    fn default() -> Self {
        Timer::new(0.0)
    }
}
