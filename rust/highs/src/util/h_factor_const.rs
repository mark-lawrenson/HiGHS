//! Port of `highs/util/HFactorConst.h`.

// Pivot limits added by the api thread for HighsOptions; the factor thread owns this file.
/// Limits and default value of pivoting threshold
pub const kMinPivotThreshold: f64 = 8e-4;
pub const kDefaultPivotThreshold: f64 = 0.1;
pub const kPivotThresholdChangeFactor: f64 = 5.0;
pub const kMaxPivotThreshold: f64 = 0.5;
/// Limits and default value of minimum absolute pivot
pub const kMinPivotTolerance: f64 = 0.0;
pub const kDefaultPivotTolerance: f64 = 1e-10;
pub const kMaxPivotTolerance: f64 = 1.0;
