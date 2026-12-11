//! Port of `highs/parallel/HighsParallel.h`.
//!
//! `TaskGroup<'a>` spawns tasks that may borrow anything that lives for
//! `'a`: like the C++ destructor, dropping the group cancels the tasks not
//! yet started and waits for all of them. A group must therefore be dropped,
//! not leaked with `std::mem::forget`.
//!
//! The free `spawn` borrows the same way but has no group to wait for it,
//! so it is `unsafe`: the caller must `sync` it before its borrows end, as
//! the C++ callers do.

use std::marker::PhantomData;

use super::highs_split_deque::{HighsSplitDeque, Status};
use super::highs_task_executor::HighsTaskExecutor;
use crate::util::highs_int::HighsInt;

pub use super::highs_mutex::HighsMutex as Mutex;
pub use super::highs_task_executor::available_core_count;

/// `initialize_scheduler(numThreads)`: 0 means one thread per physical core
/// (the C++ default argument)
pub fn initialize_scheduler(mut num_threads: i32) {
    if num_threads == 0 && !HighsTaskExecutor::is_running() {
        num_threads = available_core_count() as i32;
    }
    HighsTaskExecutor::initialize(num_threads);
}

pub fn num_threads() -> HighsInt {
    HighsTaskExecutor::get_this_worker_deque().get_num_workers()
}

pub fn thread_num() -> HighsInt {
    HighsTaskExecutor::get_this_worker_deque().get_owner_id()
}

/// `spawn(f)` on this thread's deque.
///
/// # Safety
/// The task must be popped by `sync` before anything `f` borrows ends.
pub unsafe fn spawn<'a, F: FnOnce() + Send + 'a>(f: F) {
    unsafe { HighsTaskExecutor::get_this_worker_deque().push(Box::new(f)) }
}

/// `sync(localDeque)`: runs the newest task, or waits for it if it was stolen
pub fn sync_deque(local_deque: &HighsSplitDeque) {
    match local_deque.pop() {
        Status::Empty => debug_assert!(false, "sync on an empty deque"),
        Status::Overflown => {}
        Status::Stolen(task) => HighsTaskExecutor::sync_stolen_task(local_deque, &task),
        Status::Work(task) => task.run(),
    }
}

pub fn sync() {
    sync_deque(&HighsTaskExecutor::get_this_worker_deque());
}

pub struct TaskGroup<'a> {
    worker_deque: std::sync::Arc<HighsSplitDeque>,
    deque_head: i32,
    _borrows: PhantomData<std::cell::Cell<&'a ()>>,
}

impl Default for TaskGroup<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> TaskGroup<'a> {
    pub fn new() -> Self {
        let worker_deque = HighsTaskExecutor::get_this_worker_deque();
        let deque_head = worker_deque.get_current_head();
        TaskGroup { worker_deque, deque_head, _borrows: PhantomData }
    }

    pub fn spawn<F: FnOnce() + Send + 'a>(&self, f: F) {
        // SAFETY: drop waits for every task of the group
        unsafe { self.worker_deque.push(Box::new(f)) }
    }

    pub fn sync(&self) {
        debug_assert!(self.worker_deque.get_current_head() > self.deque_head);
        sync_deque(&self.worker_deque);
    }

    pub fn task_wait(&self) {
        while self.worker_deque.get_current_head() > self.deque_head {
            sync_deque(&self.worker_deque);
        }
    }

    pub fn cancel(&self) {
        for i in self.deque_head..self.worker_deque.get_current_head() {
            self.worker_deque.cancel_task(i);
        }
    }
}

impl Drop for TaskGroup<'_> {
    fn drop(&mut self) {
        self.cancel();
        let prev_root = self.worker_deque.set_root_task(None);
        self.task_wait();
        self.worker_deque.set_root_task(prev_root);
        // an Interrupt while already unwinding would abort
        if !std::thread::panicking() {
            self.worker_deque.check_interrupt();
        }
    }
}

/// `for_each(start, end, f, grainSize = 1)`
pub fn for_each<F: Fn(HighsInt, HighsInt) + Sync>(start: HighsInt, end: HighsInt, f: &F, grain_size: HighsInt) {
    let mut end = end;
    if end - start <= grain_size {
        f(start, end);
    } else {
        let tg = TaskGroup::new();
        loop {
            let split = (start + end) >> 1;
            let split_end = end;
            tg.spawn(move || for_each(split, split_end, f, grain_size));
            end = split;
            if end - start <= grain_size {
                break;
            }
        }
        f(start, end);
        tg.task_wait();
    }
}
