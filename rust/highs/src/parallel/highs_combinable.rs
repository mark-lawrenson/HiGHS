//! Port of `highs/parallel/HighsCombinable.h`: one copy of a value per
//! worker of this thread's scheduler, made on first use by that worker.

#![forbid(unsafe_code)]

use std::sync::Mutex;

use super::highs_task_executor::HighsTaskExecutor;

pub struct HighsCombinable<T, F: Fn() -> T = fn() -> T> {
    construct: F,
    thread_copies: Vec<Mutex<Option<T>>>,
}

impl<T: Default> Default for HighsCombinable<T> {
    fn default() -> Self {
        Self::new(T::default)
    }
}

impl<T, F: Fn() -> T> HighsCombinable<T, F> {
    pub fn new(construct: F) -> Self {
        let num_threads = HighsTaskExecutor::get_num_worker_threads();
        HighsCombinable { construct, thread_copies: (0..num_threads).map(|_| Mutex::new(None)).collect() }
    }

    pub fn clear(&mut self) {
        for c in &mut self.thread_copies {
            *c = Mutex::new(None);
        }
    }

    /// Borrow this worker's copy. Nested tasks can run on the same worker,
    /// so reject overlapping access rather than waiting on our own lock.
    pub fn with_local<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let thread_id = HighsTaskExecutor::get_this_worker_deque().get_owner_id() as usize;
        let mut slot = self.thread_copies[thread_id].try_lock().expect("worker copy unavailable");
        f(slot.get_or_insert_with(&self.construct))
    }

    pub fn combine_each<C: FnMut(&mut T)>(&mut self, mut combine: C) {
        for c in &mut self.thread_copies {
            if let Some(d) = c.get_mut().unwrap() {
                combine(d);
            }
        }
    }

    /// As in the C++, this combines the first two copies only. The copies it
    /// moves from stay initialized (the C++ moved-from objects, here
    /// `T::default()`), so a later `combine_each` still visits them.
    pub fn combine<C: FnMut(T, T) -> T>(&mut self, combine: C) -> T
    where
        T: Default,
    {
        self.thread_copies.iter_mut()
            .filter_map(|slot| slot.get_mut().unwrap().as_mut())
            .take(2)
            .map(std::mem::take)
            .reduce(combine)
            .unwrap_or_default()
    }
}

pub fn make_highs_combinable<U, F: Fn() -> U>(construct: F) -> HighsCombinable<U, F> {
    HighsCombinable::new(construct)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_access_cannot_alias_a_worker_copy() {
        HighsTaskExecutor::initialize(1);
        let mut copies = HighsCombinable::new(|| 7);
        copies.with_local(|value| {
            *value += 2;
            assert!(std::panic::catch_unwind(|| copies.with_local(|_| ())).is_err());
        });
        assert_eq!(copies.combine(|a, b| a + b), 9);
        copies.clear();
        assert_eq!(copies.with_local(|value| *value), 7);
        HighsTaskExecutor::shutdown(true);
    }
}
