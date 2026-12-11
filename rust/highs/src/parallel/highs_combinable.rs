//! Port of `highs/parallel/HighsCombinable.h`: one copy of a value per
//! worker of this thread's scheduler, made on first use by that worker.

use std::cell::UnsafeCell;

use super::highs_task_executor::HighsTaskExecutor;

pub struct HighsCombinable<T, F: Fn() -> T = fn() -> T> {
    construct: F,
    thread_copies: Vec<UnsafeCell<Option<T>>>,
}

// SAFETY: each worker only touches the copy at its own id
unsafe impl<T: Send, F: Fn() -> T + Sync> Sync for HighsCombinable<T, F> {}

impl<T: Default> Default for HighsCombinable<T> {
    fn default() -> Self {
        Self::new(T::default)
    }
}

impl<T, F: Fn() -> T> HighsCombinable<T, F> {
    pub fn new(construct: F) -> Self {
        let num_threads = HighsTaskExecutor::get_num_worker_threads();
        HighsCombinable { construct, thread_copies: (0..num_threads).map(|_| UnsafeCell::new(None)).collect() }
    }

    pub fn clear(&mut self) {
        for c in &mut self.thread_copies {
            *c.get_mut() = None;
        }
    }

    /// The copy of the calling worker
    #[allow(clippy::mut_from_ref)]
    pub fn local(&self) -> &mut T {
        let thread_id = HighsTaskExecutor::get_this_worker_deque().get_owner_id() as usize;
        // SAFETY: only this worker uses this slot, and not reentrantly
        let slot = unsafe { &mut *self.thread_copies[thread_id].get() };
        slot.get_or_insert_with(&self.construct)
    }

    pub fn combine_each<C: FnMut(&mut T)>(&mut self, mut combine: C) {
        for c in &mut self.thread_copies {
            if let Some(d) = c.get_mut() {
                combine(d);
            }
        }
    }

    /// As in the C++, this combines the first two copies only. The copies it
    /// moves from stay initialized (the C++ moved-from objects, here
    /// `T::default()`), so a later `combine_each` still visits them.
    pub fn combine<C: FnMut(T, T) -> T>(&mut self, mut combine: C) -> T
    where
        T: Default,
    {
        let mut combined = T::default();
        let n = self.thread_copies.len();
        let mut i = 0;
        while i < n {
            if let Some(d) = self.thread_copies[i].get_mut().as_mut().map(std::mem::take) {
                combined = d;
                break;
            }
            i += 1;
        }
        i += 1;
        while i < n {
            if let Some(d) = self.thread_copies[i].get_mut().as_mut().map(std::mem::take) {
                combined = combine(combined, d);
                break;
            }
            i += 1;
        }
        combined
    }
}

pub fn make_highs_combinable<U, F: Fn() -> U>(construct: F) -> HighsCombinable<U, F> {
    HighsCombinable::new(construct)
}
