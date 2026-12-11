//! Port of `highs/parallel/HighsTask.h`.
//!
//! A task holds its function until it runs. Its state says whether it was
//! cancelled, whether a thief took it (and which worker), and whether it has
//! finished; an owner that waits for a stolen task blocks on `done`. A panic
//! in a stolen task other than an `Interrupt` is kept and resumed by the
//! owner when it syncs, where the C++ would terminate.

use std::any::Any;
use std::sync::atomic::{AtomicI32, AtomicU8, Ordering};
use std::sync::{Condvar, Mutex};

/// `HighsTask::Interrupt`: the unwinding payload of a cancelled task, raised
/// by `HighsSplitDeque::check_interrupt` with `std::panic::resume_unwind`, so
/// that no panic message is printed
#[derive(Debug)]
pub struct Interrupt;

pub(crate) type TaskFn = Box<dyn FnOnce() + Send + 'static>;

const K_CANCEL_FLAG: u8 = 1;
const K_FINISHED_FLAG: u8 = 2;

pub struct HighsTask {
    state: AtomicU8,
    stealer: AtomicI32,
    func: Mutex<Option<TaskFn>>,
    done: Mutex<bool>,
    done_cv: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl HighsTask {
    pub(crate) fn new(f: TaskFn) -> Self {
        HighsTask {
            state: AtomicU8::new(0),
            stealer: AtomicI32::new(-1),
            func: Mutex::new(Some(f)),
            done: Mutex::new(false),
            done_cv: Condvar::new(),
            panic: Mutex::new(None),
        }
    }

    pub fn cancel(&self) {
        self.state.fetch_or(K_CANCEL_FLAG, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.state.load(Ordering::Acquire) & K_CANCEL_FLAG != 0
    }

    pub fn is_finished(&self) -> bool {
        self.state.load(Ordering::Acquire) & K_FINISHED_FLAG != 0
    }

    /// Runs the function unless the task was cancelled: `HighsTask::run()`
    pub(crate) fn run(&self) {
        let f = self.func.lock().unwrap().take();
        if !self.is_cancelled() {
            if let Some(f) = f {
                f();
            }
        }
    }

    pub(crate) fn set_stealer(&self, stealer: i32) {
        self.stealer.store(stealer, Ordering::Release);
    }

    pub(crate) fn stealer(&self) -> i32 {
        self.stealer.load(Ordering::Acquire)
    }

    pub(crate) fn mark_finished(&self) {
        let mut done = self.done.lock().unwrap();
        self.state.fetch_or(K_FINISHED_FLAG, Ordering::Release);
        *done = true;
        self.done_cv.notify_all();
    }

    pub(crate) fn wait_finished(&self) {
        let mut done = self.done.lock().unwrap();
        while !*done {
            done = self.done_cv.wait(done).unwrap();
        }
    }

    pub(crate) fn store_panic(&self, p: Box<dyn Any + Send>) {
        *self.panic.lock().unwrap() = Some(p);
    }

    pub(crate) fn take_panic(&self) -> Option<Box<dyn Any + Send>> {
        self.panic.lock().unwrap().take()
    }
}
