//! Worker-local cancellation slots. The owning group keeps the actual jobs
//! on its lifetime-bound stack; Rayon handles stealing between workers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::highs_scheduler_constants::HighsSchedulerConstants;
use super::highs_task::Interrupt;
use super::highs_task_executor::HighsTaskExecutor;

pub struct HighsSplitDeque {
    owner_id: i32,
    num_workers: i32,
    pub(super) executor: Weak<HighsTaskExecutor>,
    slots: Mutex<Vec<Arc<AtomicBool>>>,
    root: Mutex<Option<Arc<AtomicBool>>>,
}

impl HighsSplitDeque {
    pub(super) fn new(executor: Weak<HighsTaskExecutor>, owner_id: i32, num_workers: i32) -> Self {
        Self { owner_id, num_workers, executor, slots: Mutex::default(), root: Mutex::default() }
    }

    pub fn get_owner_id(&self) -> i32 { self.owner_id }
    pub fn get_num_workers(&self) -> i32 { self.num_workers }
    pub fn get_current_head(&self) -> i32 { self.slots.lock().unwrap().len() as i32 }

    pub fn check_interrupt(&self) {
        let mut root = self.root.lock().unwrap();
        if root.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)) {
            *root = None;
            drop(root);
            std::panic::resume_unwind(Box::new(Interrupt));
        }
    }

    pub fn cancel_task(&self, index: i32) {
        if let Some(flag) = self.slots.lock().unwrap().get(index as usize) {
            flag.store(true, Ordering::Release);
        }
    }

    pub(super) fn set_root_task(&self, root: Option<Arc<AtomicBool>>) -> Option<Arc<AtomicBool>> {
        std::mem::replace(&mut *self.root.lock().unwrap(), root)
    }

    pub(super) fn push(&self, flag: Arc<AtomicBool>) -> bool {
        let mut slots = self.slots.lock().unwrap();
        slots.push(flag);
        slots.len() <= HighsSchedulerConstants::kTaskArraySize
    }

    pub(super) fn pop(&self, flag: &Arc<AtomicBool>) {
        let mut slots = self.slots.lock().unwrap();
        let index = slots.iter().rposition(|s| Arc::ptr_eq(s, flag)).unwrap();
        slots.remove(index);
    }

    pub fn get_worker_by_id(&self, id: i32) -> Arc<HighsSplitDeque> {
        self.executor.upgrade().expect("HighsSplitDeque: executor gone").worker(id)
    }

    pub fn yield_now(&self) { std::thread::yield_now(); }
}
