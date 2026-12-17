//! Port of `highs/parallel/HighsRaceTimer.h`, for `double` (the C++
//! template's only use) as the bits of an `AtomicU64`.

use std::sync::atomic::{AtomicU64, Ordering};

pub struct HighsRaceTimer {
    limit: AtomicU64,
}

impl Default for HighsRaceTimer {
    fn default() -> Self {
        HighsRaceTimer { limit: AtomicU64::new(f64::MAX.to_bits()) }
    }
}

impl HighsRaceTimer {
    pub fn decrease_limit(&self, new_limit: f64) {
        let mut current = self.limit.load(Ordering::Relaxed);
        while f64::from_bits(current) > new_limit {
            match self.limit.compare_exchange_weak(current, new_limit.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(c) => current = c,
            }
        }
    }

    pub fn limit_reached(&self, current_time: f64) -> bool {
        current_time > f64::from_bits(self.limit.load(Ordering::Relaxed))
    }
}
