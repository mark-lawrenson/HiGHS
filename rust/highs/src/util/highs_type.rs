//! Port of `highs/util/HighsType.h`.
pub use crate::util::highs_int::{HighsInt, HighsUInt};

/// `vector<bool>` is not thread-safe, so HiGHS uses `vector<HighsBool>`.
pub type HighsBool = u8;
