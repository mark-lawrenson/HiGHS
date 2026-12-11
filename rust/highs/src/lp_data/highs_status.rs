//! Port of `highs/lp_data/HighsStatus.cpp`, `highs/lp_data/HighsStatus.h`.

// Declared by util so that HighsSparseMatrix compiles; api owns this file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HighsStatus {
    kError = -1,
    kOk = 0,
    kWarning = 1,
}
