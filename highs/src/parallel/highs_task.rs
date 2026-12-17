//! A worker and the owner at `sync` race to take the same closure. Only the
//! group and its Rayon scope ever hold a reference to the borrowed job.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::highs_task_executor::HighsTaskExecutor;

#[derive(Debug)]
pub struct Interrupt;

pub struct HighsTask<'a> {
    pub(super) cancelled: Arc<AtomicBool>,
    func: Mutex<Option<Box<dyn FnOnce() + Send + 'a>>>,
    result: Mutex<Option<std::thread::Result<()>>>,
    done: Condvar,
}

impl<'a> HighsTask<'a> {
    pub(super) fn new(f: impl FnOnce() + Send + 'a) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            func: Mutex::new(Some(Box::new(f))),
            result: Mutex::new(None),
            done: Condvar::new(),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn is_finished(&self) -> bool {
        self.result.lock().unwrap().is_some()
    }

    pub(super) fn run_inline(&self) {
        let f = self.func.lock().unwrap().take().unwrap();
        // Overflow jobs run immediately, even propagating panics at spawn.
        // Their matching sync is a no-op, including during unwinding.
        *self.result.lock().unwrap() = Some(Ok(()));
        f();
    }

    pub(super) fn run_stolen(&self) {
        let Some(f) = self.func.lock().unwrap().take() else { return };
        let worker = HighsTaskExecutor::get_this_worker_deque();
        let previous = worker.set_root_task(Some(self.cancelled.clone()));
        let result = catch_unwind(AssertUnwindSafe(move || {
            if !self.is_cancelled() { f(); }
        }));
        worker.set_root_task(previous);
        *self.result.lock().unwrap() = Some(result);
        self.done.notify_one();
    }

    pub(super) fn sync(&self) {
        let local = self.func.lock().unwrap().take();
        if let Some(f) = local {
            if !self.is_cancelled() { f(); }
            return;
        }
        let mut result = self.result.lock().unwrap();
        while result.is_none() {
            if rayon_core::current_thread_index().is_some() {
                // Nested joins must let the remaining pool threads make progress.
                drop(result);
                rayon_core::yield_now();
                result = self.result.lock().unwrap();
            } else {
                result = self.done.wait(result).unwrap();
            }
        }
        let outcome = result.take().unwrap();
        drop(result);
        if let Err(payload) = outcome {
            if !payload.is::<Interrupt>() { resume_unwind(payload); }
        }
    }
}
