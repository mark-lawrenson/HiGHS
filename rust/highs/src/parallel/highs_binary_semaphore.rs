//! Port of `highs/parallel/HighsBinarySemaphore.h`: a flag that `release`
//! sets and `acquire` waits for and clears.

use std::sync::{Condvar, Mutex};

#[derive(Default)]
pub struct HighsBinarySemaphore {
    count: Mutex<bool>,
    condvar: Condvar,
}

impl HighsBinarySemaphore {
    pub fn new(init: bool) -> Self {
        HighsBinarySemaphore { count: Mutex::new(init), condvar: Condvar::new() }
    }

    pub fn release(&self) {
        *self.count.lock().unwrap() = true;
        self.condvar.notify_one();
    }

    pub fn try_acquire(&self) -> bool {
        std::mem::replace(&mut *self.count.lock().unwrap(), false)
    }

    pub fn acquire(&self) {
        let mut c = self.count.lock().unwrap();
        while !*c {
            c = self.condvar.wait(c).unwrap();
        }
        *c = false;
    }
}
