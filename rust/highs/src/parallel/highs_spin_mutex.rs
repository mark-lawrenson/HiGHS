//! Port of `highs/parallel/HighsSpinMutex.h`.

use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Default)]
pub struct HighsSpinMutex {
    flag: AtomicBool,
}

impl HighsSpinMutex {
    pub fn yield_processor() {
        std::hint::spin_loop();
    }

    pub fn try_lock(&self) -> bool {
        !self.flag.swap(true, Ordering::Acquire)
    }

    pub fn lock(&self) {
        loop {
            if !self.flag.swap(true, Ordering::Acquire) {
                return;
            }
            while self.flag.load(Ordering::Relaxed) {
                Self::yield_processor();
            }
        }
    }

    pub fn unlock(&self) {
        self.flag.store(false, Ordering::Release);
    }
}
