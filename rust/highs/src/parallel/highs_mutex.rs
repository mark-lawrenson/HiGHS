//! Port of `highs/parallel/HighsMutex.h`.
//!
//! The C++ spins, then yields to the scheduler, then sleeps until the owner
//! wakes it. Which thread gets the lock first never changes a result with
//! one thread, so this port spins and then yields the thread.

use std::sync::atomic::{AtomicU32, Ordering};

use super::highs_scheduler_constants::HighsSchedulerConstants;
use super::highs_spin_mutex::HighsSpinMutex;

#[derive(Default)]
pub struct HighsMutex {
    state: AtomicU32,
}

impl HighsMutex {
    pub fn try_lock(&self) -> bool {
        self.state.compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }

    pub fn lock(&self) {
        if self.try_lock() {
            return;
        }
        for _ in 0..HighsSchedulerConstants::kNumSpinTries {
            if self.state.load(Ordering::Relaxed) == 0 && self.try_lock() {
                return;
            }
            HighsSpinMutex::yield_processor();
        }
        loop {
            if self.state.load(Ordering::Relaxed) == 0 && self.try_lock() {
                return;
            }
            std::thread::yield_now();
        }
    }

    pub fn unlock(&self) {
        self.state.store(0, Ordering::Release);
    }
}
