//! Port of `highs/qpsolver/qpconst.hpp`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpSolverStatus {
    OK,
    NOTPOSITIVDEFINITE,
    DEGENERATE,
    kError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QpModelStatus {
    #[default]
    kNotset, // 0
    kUndetermined,
    kOptimal,
    kUnbounded,
    kInfeasible,
    kIterationLimit,
    kTimeLimit,
    kLargeNullspace,
    kNonConvex,
    kInterrupt,
    kError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BasisStatus {
    #[default]
    kInactive = 0,
    kActiveAtLower = 1,
    kActiveAtUpper,
    kInactiveInBasis,
}
