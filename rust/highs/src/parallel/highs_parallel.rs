//! Port of `highs/parallel/HighsParallel.h`.
//!
//! Owned groups accept only self-contained tasks. Borrowing tasks run in
//! `TaskGroup::scope`, which keeps ownership of the group until all tasks finish.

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

/// `sync(localDeque)`: runs the newest task, or waits for it if it was stolen
fn sync_deque(local_deque: &HighsSplitDeque) {
    match local_deque.pop() {
        Status::Empty => debug_assert!(false, "sync on an empty deque"),
        Status::Overflown => {}
        Status::Stolen(task) => HighsTaskExecutor::sync_stolen_task(local_deque, &task),
        Status::Work(task) => task.run(),
    }
}

pub struct TaskGroup<'a> {
    worker_deque: std::sync::Arc<HighsSplitDeque>,
    deque_head: i32,
    // Only the owning worker may push or pop. Keep the task lifetime invariant.
    _borrows: PhantomData<std::rc::Rc<std::cell::Cell<&'a ()>>>,
}

impl Default for TaskGroup<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskGroup<'static> {
    pub fn new() -> Self {
        Self::on_current_worker()
    }
}

impl<'a> TaskGroup<'a> {
    fn on_current_worker() -> Self {
        let worker_deque = HighsTaskExecutor::get_this_worker_deque();
        let deque_head = worker_deque.get_current_head();
        TaskGroup { worker_deque, deque_head, _borrows: PhantomData }
    }

    /// Wait for all work before returning, cancelling pending tasks on unwind.
    /// The caller cannot forget the group or borrow data local to `body`.
    ///
    /// ```compile_fail
    /// use highs::parallel::highs_parallel::TaskGroup;
    /// TaskGroup::scope(|group| {
    ///     let local = String::from("temporary");
    ///     group.spawn(|| println!("{local}"));
    /// });
    /// ```
    pub fn scope<R>(body: impl FnOnce(&Self) -> R) -> R {
        let group = Self::on_current_worker();
        let result = body(&group);
        group.task_wait();
        result
    }

    pub fn spawn<F: FnOnce() + Send + 'a>(&self, f: F) {
        // An outer group can have synced its own tasks during this scope.
        // Never enqueue below the point that this group drains to.
        assert!(self.worker_deque.get_current_head() >= self.deque_head);
        // SAFETY: Only scope constructs non-static groups and it never hands
        // ownership to the caller. Drop drains the deque even during unwind.
        unsafe { self.worker_deque.push(Box::new(f)) }
    }

    pub fn sync(&self) {
        assert!(self.worker_deque.get_current_head() > self.deque_head);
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
        // A stolen task may already have panicked. Drain all siblings before
        // propagating a panic, so none can still access borrowed data.
        let mut panic = None;
        while self.worker_deque.get_current_head() > self.deque_head {
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.sync())) {
                panic.get_or_insert(payload);
            }
        }
        self.worker_deque.set_root_task(prev_root);
        // an Interrupt while already unwinding would abort
        if !std::thread::panicking() {
            if let Some(payload) = panic {
                std::panic::resume_unwind(payload);
            }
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
        TaskGroup::scope(|tg| {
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
        });
    }
}
