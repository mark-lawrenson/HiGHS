//! Port of `highs/parallel/HighsParallel.h`.
//!
//! Owned groups accept only self-contained tasks. Borrowing tasks run in
//! `TaskGroup::scope`, which keeps ownership of the group until all tasks finish.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;

use super::highs_split_deque::HighsSplitDeque;
use super::highs_task::HighsTask;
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
    HighsTaskExecutor::get_this_worker_deque().get_num_workers() as HighsInt
}

pub fn thread_num() -> HighsInt {
    HighsTaskExecutor::get_this_worker_deque().get_owner_id() as HighsInt
}

pub struct TaskGroup<'a> {
    worker_deque: Arc<HighsSplitDeque>,
    tasks: RefCell<Vec<Arc<HighsTask<'a>>>>,
    // Only the owning worker may push or pop.
    _owner: PhantomData<std::rc::Rc<()>>,
}

/// Only `TaskGroup::scope` owns this group. The lifetime is invariant so a
/// shorter reborrow cannot enqueue work that expires before the scope ends.
pub struct ScopedTaskGroup<'pool, 'a> {
    group: TaskGroup<'a>,
    scope: Option<&'pool rayon_core::ScopeFifo<'a>>,
}

impl<'a> std::ops::Deref for ScopedTaskGroup<'_, 'a> {
    type Target = TaskGroup<'a>;

    fn deref(&self) -> &TaskGroup<'a> {
        &self.group
    }
}

impl<'a> ScopedTaskGroup<'_, 'a> {
    pub fn spawn<F: FnOnce() + Send + 'a>(&self, f: F) {
        if let (Some(task), Some(scope)) = (self.group.push(f), self.scope)
            && let Some(executor) = self.worker_deque.executor.upgrade()
            && let Some(permit) = executor.reserve_worker()
        {
            scope.spawn_fifo(move |_| {
                task.run_stolen();
                drop(permit);
            });
        }
    }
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
    pub fn scope<'a, R>(body: impl FnOnce(&ScopedTaskGroup<'_, 'a>) -> R) -> R {
        let group = TaskGroup::on_current_worker();
        let executor = group.worker_deque.executor.upgrade();
        let run = |scope: Option<&rayon_core::ScopeFifo<'a>>| {
            let group = ScopedTaskGroup { group, scope };
            let result = body(&group);
            group.task_wait();
            result
        };
        match executor.as_ref().and_then(|e| e.pool.as_ref()) {
            Some(pool) => pool.in_place_scope_fifo(|scope| run(Some(scope))),
            None => run(None),
        }
    }

    /// An owned group can be forgotten, so its tasks must own their inputs.
    ///
    /// ```compile_fail
    /// use highs::parallel::highs_parallel::TaskGroup;
    /// let local = String::from("temporary");
    /// let group = TaskGroup::new();
    /// group.spawn(|| println!("{local}"));
    /// std::mem::forget(group);
    /// ```
    pub fn spawn<F: FnOnce() + Send + 'static>(&self, f: F) {
        if let Some(task) = self.push(f)
            && let Some(executor) = self.worker_deque.executor.upgrade()
            && let Some(pool) = &executor.pool
            && let Some(permit) = executor.reserve_worker()
        {
            pool.spawn_fifo(move || {
                task.run_stolen();
                drop(permit);
            });
        }
    }
}

impl<'a> TaskGroup<'a> {
    fn on_current_worker() -> Self {
        Self { worker_deque: HighsTaskExecutor::get_this_worker_deque(), tasks: RefCell::default(), _owner: PhantomData }
    }

    fn push(&self, f: impl FnOnce() + Send + 'a) -> Option<Arc<HighsTask<'a>>> {
        let task = Arc::new(HighsTask::new(f));
        let queued = self.worker_deque.push(task.cancelled.clone());
        self.tasks.borrow_mut().push(task.clone());
        if !queued {
            task.run_inline();
            return None;
        }
        Some(task)
    }

    pub fn sync(&self) {
        let task = self.tasks.borrow_mut().pop().expect("sync on an empty task group");
        self.worker_deque.pop(&task.cancelled);
        task.sync();
    }

    pub fn task_wait(&self) {
        while !self.tasks.borrow().is_empty() {
            self.sync();
        }
    }

    pub fn cancel(&self) {
        for task in self.tasks.borrow().iter() {
            task.cancel();
        }
    }
}

impl Drop for TaskGroup<'_> {
    fn drop(&mut self) {
        self.cancel();
        let prev_root = self.worker_deque.set_root_task(None);
        // A stolen task may already have panicked. Drain all siblings before
        // propagating a panic, so none can still access borrowed data.
        // Even a panic payload's destructor can panic. Defer dropping any
        // additional payloads until the last borrowed task has finished.
        let mut panics = Vec::new();
        while !self.tasks.get_mut().is_empty() {
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.sync())) {
                panics.push(payload);
            }
        }
        self.worker_deque.set_root_task(prev_root);
        // an Interrupt while already unwinding would abort
        if !std::thread::panicking() {
            if let Some(payload) = panics.into_iter().next() {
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
