//! Port of `highs/ipm/hipo/ipm/Parameters.h`.
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};

// parameters for termination
pub const kMaxIterDefault: Int = 200;
pub const kIpmTolDefault: f64 = 1e-8;
pub const kMaxBadIter: Int = 5;
pub const kDivergeTol: f64 = 1e3;
pub const kRayResidualTol: f64 = 1e-6;

// parameters for correctors
pub const kGammaCorrector: f64 = 0.1;
pub const kSigmaAffine: f64 = 0.01;
pub const kMaxCorrectors: Int = 10;
pub const kMccIncreaseAlpha: f64 = 0.1;
pub const kMccIncreaseMin: f64 = 0.1;
pub const kSmallProduct: f64 = 1e-3;
pub const kLargeProduct: f64 = 1e3;

// parameters for choice of AS or NE
pub const kSystemSpopsWeight: f64 = 30.0;
pub const kSystemRatioOpsThresh: f64 = 10.0;
pub const kSystemRatioSnThresh: f64 = 1.5;
pub const kSystemSymbNzMult: f64 = 5.0;
// how many times cheaper metis may make a system than amd, when amd alone
// decides between the systems
pub const kStagedOrderingMargin: f64 = 2.0;

// parameters for choice of parallelism
pub const kParallelLargeFlopsThresh: f64 = 1e7;
pub const kParallelLargeSpeedupThresh: f64 = 1.0;
pub const kParallelLargeSnThresh: f64 = 20.0;
pub const kParallelSmallSnThresh: f64 = 5.0;
pub const kParallelMinNumberSn: Int = 10;
pub const kParallelLargeStorageGB: f64 = 20.0;
pub const kParallelMaxTreeDepth: f64 = 1000.0;

// parameters for choice of ordering
pub const kOrderingFlopsThresh: f64 = 1.2;

// parameters for choice of factorisation
pub const kUplookFlopsThresh: f64 = 1e6;
pub const kUplookNzPerColLower: f64 = 10.0;
pub const kUplookNzPerColUpper: f64 = 25.0;
pub const kUplookSpopsRatioLower: f64 = 20.0;
pub const kUplookSpopsRatioUpper: f64 = 100.0;

// parameters for uplooking factorisation
pub const kUplookTimeCheckWork: Int64 = 10000000;

// parameters for skipping AS or NE
pub const kSkipSystemNzBoundsRatio: f64 = 50.0;

// margins over the serial storage of the factorisation when checking memory
pub const kMemoryMarginSerial: f64 = 1.2;
pub const kMemoryMarginParallelTree: f64 = 2.5;
// Below this many bytes required, memory is not checked
pub const kMemoryCheckMinBytes: f64 = 256.0 * 1024.0 * 1024.0;

// parameters for iterative refinement
pub const kRefineMaxIter: Int = 3;
pub const kRefineTol: f64 = 1e-12;

// parameters for scaling
pub const kScalingSmallCoeff: f64 = 1e-4;
pub const kScalingLargeCoeff: f64 = 1e4;
pub const kScalingSmallBoundDiff: f64 = 1e-3;

// parameters for free variables
pub const kFreeVarsInitialBound: f64 = 1e4;
pub const kFreeVarsCloseRatio: f64 = 0.5;

// parameters for parallel NE
pub const kParallelNEStructTasks: Int = 50; // 32 < . <= 64
pub const kParallelNEValuesTasks: Int = 100; // 64 < . <= 128
pub const kParallelNEnzPerColThresh: Int = 10;
pub const kParallelNEnzPerRowThresh: Int = 30;
pub const kParallelNEsizeThresh: Int = 10000;

// parameters for parallel solve
pub const kParallelSolveMinSize: f64 = 1e4;
pub const kParallelForwardMinSpeedup: f64 = 2.0;
pub const kParallelBackwardMinSpeedup: f64 = 1.2;

/// static regularisation
#[derive(Clone, Copy, Debug)]
pub struct Regularisation {
    pub primal: f64,
    pub dual: f64,
}

impl Default for Regularisation {
    fn default() -> Self {
        Regularisation { primal: 1e-12, dual: 1e-10 }
    }
}
