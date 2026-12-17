//! Port of `highs/util/HighsInt.h`.

/// `HighsInt` is `int` in the default C++ build and `int64_t` with `HIGHSINT64`
/// (the `highsint64` feature).
#[cfg(not(feature = "highsint64"))]
pub type HighsInt = i32;
#[cfg(feature = "highsint64")]
pub type HighsInt = i64;
/// `HighsUInt` is `unsigned int` in the default C++ build and `uint64_t` with `HIGHSINT64`.
#[cfg(not(feature = "highsint64"))]
pub type HighsUInt = u32;
#[cfg(feature = "highsint64")]
pub type HighsUInt = u64;
