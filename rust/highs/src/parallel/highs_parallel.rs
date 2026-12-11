//! Port of `highs/parallel/HighsParallel.h`.

// Placeholder declared by mip-core so that its types compile; util owns this
// file and replaces it with the real TaskGroup and functions.
#[derive(Default)]
pub struct TaskGroup {}

pub fn num_threads() -> crate::util::highs_int::HighsInt {
    todo!("highs::parallel::num_threads")
}
