//! Port of `highs/parallel/HighsSplitDeque.h`.
//!
//! The C++ deque is lock-free: the owner pushes and pops at the head, and
//! thieves take the oldest task through a split point. This port keeps those
//! semantics with a mutex per deque:
//!
//! - `head` counts the tasks pushed and not yet popped, including those run
//!   directly because the array of `kTaskArraySize` tasks was full;
//! - `tasks[..tail]` have been stolen, `tasks[tail..]` can still be stolen;
//! - the owner pops the newest task: it runs it if no thief took it, and
//!   otherwise waits for the thief, stealing back from it meanwhile.
//!
//! With one worker nothing is stolen, so tasks run exactly when and in the
//! order they do in the C++: at `sync`, newest first, or at `spawn` when the
//! array is full.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Mutex, Weak};

use super::highs_scheduler_constants::HighsSchedulerConstants;
use super::highs_task::{HighsTask, Interrupt, TaskFn};
use super::highs_task_executor::HighsTaskExecutor;

const K_TASK_ARRAY_SIZE: usize = HighsSchedulerConstants::kTaskArraySize;

struct DequeState {
    tasks: Vec<Arc<HighsTask>>,
    head: usize,
    tail: usize,
    root_task: Option<Arc<HighsTask>>,
}

pub enum Status {
    Empty,
    Stolen(Arc<HighsTask>),
    Work(Arc<HighsTask>),
    Overflown,
}

pub struct HighsSplitDeque {
    owner_id: i32,
    num_workers: i32,
    executor: Weak<HighsTaskExecutor>,
    state: Mutex<DequeState>,
}

impl HighsSplitDeque {
    pub(crate) fn new(executor: Weak<HighsTaskExecutor>, owner_id: i32, num_workers: i32) -> Self {
        HighsSplitDeque {
            owner_id,
            num_workers,
            executor,
            state: Mutex::new(DequeState { tasks: Vec::new(), head: 0, tail: 0, root_task: None }),
        }
    }

    pub fn get_owner_id(&self) -> i32 {
        self.owner_id
    }

    pub fn get_num_workers(&self) -> i32 {
        self.num_workers
    }

    pub fn get_current_head(&self) -> i32 {
        self.state.lock().unwrap().head as i32
    }

    /// If the task this worker runs for a thief was cancelled, unwinds it
    /// with `Interrupt`
    pub fn check_interrupt(&self) {
        let mut s = self.state.lock().unwrap();
        if s.root_task.as_ref().is_some_and(|t| t.is_cancelled()) {
            s.root_task = None;
            drop(s);
            resume_unwind(Box::new(Interrupt));
        }
    }

    pub fn cancel_task(&self, task_index: i32) {
        let s = self.state.lock().unwrap();
        debug_assert!(task_index >= 0 && (task_index as usize) < s.head);
        // Tasks beyond the array were run when they were spawned
        if let Some(t) = s.tasks.get(task_index as usize) {
            t.cancel();
        }
    }

    pub(crate) fn set_root_task(&self, new_root: Option<Arc<HighsTask>>) -> Option<Arc<HighsTask>> {
        std::mem::replace(&mut self.state.lock().unwrap().root_task, new_root)
    }

    /// `push`. Safety: the caller must pop the task (`sync`) before anything
    /// `f` borrows goes out of scope.
    pub(crate) unsafe fn push<'a>(&self, f: Box<dyn FnOnce() + Send + 'a>) {
        // SAFETY: the caller guarantees the borrow outlives the task
        let f: TaskFn = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, TaskFn>(f) };
        let mut s = self.state.lock().unwrap();
        if s.head >= K_TASK_ARRAY_SIZE {
            // the task array is full: run the task directly
            s.head += 1;
            drop(s);
            f();
            return;
        }
        s.tasks.push(Arc::new(HighsTask::new(f)));
        s.head += 1;
        drop(s);
        if self.num_workers > 1 {
            if let Some(executor) = self.executor.upgrade() {
                executor.notify_new_task();
            }
        }
    }

    pub(super) fn pop(&self) -> Status {
        let mut s = self.state.lock().unwrap();
        if s.head == 0 {
            return Status::Empty;
        }
        if s.head > K_TASK_ARRAY_SIZE {
            // the task was run when it was spawned
            s.head -= 1;
            return Status::Overflown;
        }
        let i = s.head - 1;
        if i < s.tail {
            return Status::Stolen(s.tasks[i].clone());
        }
        s.head -= 1;
        Status::Work(s.tasks.pop().unwrap())
    }

    /// Removes the stolen task at the head once it is finished
    pub(super) fn pop_stolen(&self) {
        let mut s = self.state.lock().unwrap();
        s.tasks.pop();
        s.head -= 1;
        s.tail = s.tail.min(s.head);
    }

    /// Takes the oldest task that has not been stolen, for worker `thief`
    pub(crate) fn steal(&self, thief: i32) -> Option<Arc<HighsTask>> {
        let mut s = self.state.lock().unwrap();
        if s.tail < s.tasks.len() {
            let t = s.tasks[s.tail].clone();
            s.tail += 1;
            t.set_stealer(thief);
            Some(t)
        } else {
            None
        }
    }

    /// Runs a task taken from another worker, as the root of this worker's
    /// tasks until it finishes
    pub(super) fn run_stolen_task(&self, task: Arc<HighsTask>) {
        let prev_root_task = self.set_root_task(Some(task.clone()));
        let current_head = self.state.lock().unwrap().head;
        let result = catch_unwind(AssertUnwindSafe(|| task.run()));
        if let Err(payload) = result {
            if payload.is::<Interrupt>() {
                // unwind: cancel all subtasks of the stolen task and remove
                // them from the deque
                {
                    let s = self.state.lock().unwrap();
                    for t in s.tasks.iter().skip(current_head) {
                        t.cancel();
                    }
                }
                while self.get_current_head() as usize != current_head {
                    match self.pop() {
                        Status::Stolen(t) => {
                            t.wait_finished();
                            self.pop_stolen();
                        }
                        Status::Empty => unreachable!(),
                        _ => {}
                    }
                }
            } else {
                task.store_panic(payload);
            }
        }
        self.set_root_task(prev_root_task);
        task.mark_finished();
    }

    /// Steals from the worker that took `task` until the task is finished or
    /// that worker has nothing left; returns whether the task is finished
    pub(super) fn leapfrog_stolen_task(&self, task: &HighsTask) -> bool {
        if task.is_finished() {
            return true;
        }
        if !task.is_cancelled() {
            if let Some(executor) = self.executor.upgrade() {
                let stealer = executor.worker(task.stealer());
                while !task.is_finished() {
                    match stealer.steal(self.owner_id) {
                        Some(t) => self.run_stolen_task(t),
                        None => break,
                    }
                }
            }
        }
        task.is_finished()
    }

    pub fn get_worker_by_id(&self, id: i32) -> Arc<HighsSplitDeque> {
        self.executor.upgrade().expect("HighsSplitDeque: executor gone").worker(id)
    }

    /// `yield`: lets another thread run
    pub fn yield_now(&self) {
        std::thread::yield_now();
    }
}
