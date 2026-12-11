//! Port of `highs/parallel/HighsCacheAlign.h`.
//!
//! The C++ allocates the scheduler's shared data on cache lines of their own
//! so that threads do not share lines. Here `CacheAligned<T>` gives a value
//! that alignment; the allocation helpers are not needed.

use super::highs_scheduler_constants::HighsSchedulerConstants;

/// A value aligned to its own cache line
#[repr(align(64))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheAligned<T>(pub T);

pub const fn alignment() -> usize {
    HighsSchedulerConstants::kCacheLineSize
}

impl<T> std::ops::Deref for CacheAligned<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CacheAligned<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}
