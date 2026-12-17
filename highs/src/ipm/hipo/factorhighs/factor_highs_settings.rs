//! Port of `highs/ipm/hipo/factorhighs/FactorHighsSettings.h`.
//! HIPO_COLLECT_EXPENSIVE_DATA is off and HIPO_TIMING_LEVEL is 0, as in the
//! C++ default; the code behind them is not ported.
use crate::ipm::hipo::auxiliary::int_config::Int;

pub const HIPO_TIMING_LEVEL: i32 = 0;

// ===========================================================================
// PARAMETERS
// ===========================================================================

pub const kBlockSize: Int = 128;

// supernode amalgamation
pub const kStartThreshRelax: Int = 256;
pub const kUpperRatioRelax: f64 = 0.02;
pub const kLowerRatioRelax: f64 = 0.01;
pub const kMaxIterRelax: Int = 20;
pub const kSnSizeRelax: Int = 16;
pub const kSpopsWeightSn: f64 = 50.0;

// dense factorisation
pub const kAlphaBK: f64 = 0.01; //(sqrt(17.0) + 1.0) / 8.0;
pub const kBlockGrainSize: Int = 1;
pub const kBlockParallelThreshold: Int = 5;
pub const kMinConsecutiveSums: Int = 1;

// regularisation
pub const kDynamicDiagCoeff: f64 = 1e-24;

// parallel solve
pub const kLargeTaskRelativeThresh: f64 = 0.01;
pub const kLargeTaskAbsoluteThres: f64 = 1e3;
pub const kParallelDiagTargetNumTasks: f64 = 32.0;

#[derive(Clone, Copy, Default, Debug)]
pub struct Regul {
    pub primal: f64,
    pub dual: f64,
}
