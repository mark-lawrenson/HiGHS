//! Port of `highs/simplex/SimplexConst.h`.
//!
//! The C++ unscoped enums are used as `HighsInt` throughout the simplex, so they are
//! integer constants here; the `enum class`es are Rust enums.
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SimplexAlgorithm {
    #[default]
    kNone = 0,
    kPrimal,
    kDual,
}

// enum SimplexStrategy
pub const kSimplexStrategyMin: HighsInt = 0;
pub const kSimplexStrategyChoose: HighsInt = kSimplexStrategyMin; // 0
pub const kSimplexStrategyDual: HighsInt = 1;
pub const kSimplexStrategyDualPlain: HighsInt = kSimplexStrategyDual; // 1
pub const kSimplexStrategyDualTasks: HighsInt = 2;
pub const kSimplexStrategyDualMulti: HighsInt = 3;
pub const kSimplexStrategyPrimal: HighsInt = 4;
pub const kSimplexStrategyMax: HighsInt = kSimplexStrategyPrimal;
pub const kSimplexStrategyNum: HighsInt = 5;

// enum SimplexUnscaledSolutionStrategy
pub const kSimplexUnscaledSolutionStrategyMin: HighsInt = 0;
pub const kSimplexUnscaledSolutionStrategyNone: HighsInt = kSimplexUnscaledSolutionStrategyMin;
pub const kSimplexUnscaledSolutionStrategyRefine: HighsInt = 1;
pub const kSimplexUnscaledSolutionStrategyDirect: HighsInt = 2;
pub const kSimplexUnscaledSolutionStrategyMax: HighsInt = kSimplexUnscaledSolutionStrategyDirect;
pub const kSimplexUnscaledSolutionStrategyNum: HighsInt = 3;

// enum SimplexSolvePhase
pub const kSolvePhaseMin: HighsInt = -3;
pub const kSolvePhaseError: HighsInt = kSolvePhaseMin; // -3
pub const kSolvePhaseExit: HighsInt = -2;
pub const kSolvePhaseUnknown: HighsInt = -1;
pub const kSolvePhaseOptimal: HighsInt = 0;
pub const kSolvePhase1: HighsInt = 1;
pub const kSolvePhase2: HighsInt = 2;
pub const kSolvePhasePrimalInfeasibleCleanup: HighsInt = 3;
pub const kSolvePhaseOptimalCleanup: HighsInt = 4;
pub const kSolvePhaseTabooBasis: HighsInt = 5;
pub const kSolvePhaseMax: HighsInt = kSolvePhaseTabooBasis;

// enum SimplexCrashStrategy
pub const kSimplexCrashStrategyMin: HighsInt = 0;
pub const kSimplexCrashStrategyOff: HighsInt = kSimplexCrashStrategyMin;
pub const kSimplexCrashStrategyLtssfK: HighsInt = 1;
pub const kSimplexCrashStrategyLtssf: HighsInt = kSimplexCrashStrategyLtssfK;
pub const kSimplexCrashStrategyBixby: HighsInt = 2;
pub const kSimplexCrashStrategyLtssfPri: HighsInt = 3;
pub const kSimplexCrashStrategyLtsfK: HighsInt = 4;
pub const kSimplexCrashStrategyLtsfPri: HighsInt = 5;
pub const kSimplexCrashStrategyLtsf: HighsInt = 6;
pub const kSimplexCrashStrategyBixbyNoNonzeroColCosts: HighsInt = 7;
pub const kSimplexCrashStrategyBasic: HighsInt = 8;
pub const kSimplexCrashStrategyTestSing: HighsInt = 9;
pub const kSimplexCrashStrategyMax: HighsInt = kSimplexCrashStrategyTestSing;

// enum SimplexEdgeWeightStrategy
pub const kSimplexEdgeWeightStrategyMin: HighsInt = -1;
pub const kSimplexEdgeWeightStrategyChoose: HighsInt = kSimplexEdgeWeightStrategyMin;
pub const kSimplexEdgeWeightStrategyDantzig: HighsInt = 0;
pub const kSimplexEdgeWeightStrategyDevex: HighsInt = 1;
pub const kSimplexEdgeWeightStrategySteepestEdge: HighsInt = 2;
pub const kSimplexEdgeWeightStrategyMax: HighsInt = kSimplexEdgeWeightStrategySteepestEdge;

// enum SimplexPriceStrategy
pub const kSimplexPriceStrategyMin: HighsInt = 0;
pub const kSimplexPriceStrategyCol: HighsInt = kSimplexPriceStrategyMin;
pub const kSimplexPriceStrategyRow: HighsInt = 1;
pub const kSimplexPriceStrategyRowSwitch: HighsInt = 2;
pub const kSimplexPriceStrategyRowSwitchColSwitch: HighsInt = 3;
pub const kSimplexPriceStrategyMax: HighsInt = kSimplexPriceStrategyRowSwitchColSwitch;

// enum SimplexPivotalRowRefinementStrategy
pub const kSimplexInfeasibilityProofRefinementMin: HighsInt = 0;
pub const kSimplexInfeasibilityProofRefinementNo: HighsInt = kSimplexInfeasibilityProofRefinementMin;
pub const kSimplexInfeasibilityProofRefinementUnscaledLp: HighsInt = 1;
pub const kSimplexInfeasibilityProofRefinementAlsoScaledLp: HighsInt = 2;
pub const kSimplexInfeasibilityProofRefinementMax: HighsInt = kSimplexInfeasibilityProofRefinementAlsoScaledLp;

// enum SimplexPrimalCorrectionStrategy
pub const kSimplexPrimalCorrectionStrategyNone: HighsInt = 0;
pub const kSimplexPrimalCorrectionStrategyInRebuild: HighsInt = 1;
pub const kSimplexPrimalCorrectionStrategyAlways: HighsInt = 2;

// enum RebuildReason
pub const kRebuildReasonCleanup: HighsInt = -1;
pub const kRebuildReasonNo: HighsInt = 0;
pub const kRebuildReasonUpdateLimitReached: HighsInt = 1;
pub const kRebuildReasonSyntheticClockSaysInvert: HighsInt = 2;
pub const kRebuildReasonPossiblyOptimal: HighsInt = 3;
pub const kRebuildReasonPossiblyPhase1Feasible: HighsInt = 4;
pub const kRebuildReasonPossiblyPrimalUnbounded: HighsInt = 5;
pub const kRebuildReasonPossiblyDualUnbounded: HighsInt = 6;
pub const kRebuildReasonPossiblySingularBasis: HighsInt = 7;
pub const kRebuildReasonPrimalInfeasibleInPrimalSimplex: HighsInt = 8;
pub const kRebuildReasonChooseColumnFail: HighsInt = 9;
pub const kRebuildReasonForceRefactor: HighsInt = 10;
pub const kRebuildReasonExcessivePrimalValue: HighsInt = 11;
pub const kRebuildReasonCount: HighsInt = 12;

// enum SimplexNlaOperation
pub const kSimplexNlaNull: HighsInt = -1;
pub const kSimplexNlaBtranFull: HighsInt = 0;
pub const kSimplexNlaPriceFull: HighsInt = 1;
pub const kSimplexNlaBtranBasicFeasibilityChange: HighsInt = 2;
pub const kSimplexNlaPriceBasicFeasibilityChange: HighsInt = 3;
pub const kSimplexNlaBtranEp: HighsInt = 4;
pub const kSimplexNlaPriceAp: HighsInt = 5;
pub const kSimplexNlaFtran: HighsInt = 6;
pub const kSimplexNlaFtranBfrt: HighsInt = 7;
pub const kSimplexNlaFtranDse: HighsInt = 8;
pub const kSimplexNlaBtranPse: HighsInt = 9;
pub const kNumSimplexNlaOperation: HighsInt = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EdgeWeightMode {
    #[default]
    kDantzig = 0,
    kDevex,
    kSteepestEdge,
    kCount,
}

pub const kDualTasksMinConcurrency: HighsInt = 3;
pub const kDualMultiMinConcurrency: HighsInt = 1; // 2;

// Simplex nonbasicFlag status for columns and rows.
pub const kNonbasicFlagTrue: i8 = 1; // Nonbasic
pub const kNonbasicFlagFalse: i8 = 0; // Basic
pub const kIllegalFlagValue: i8 = -99;

// Simplex nonbasicMove status for columns and rows.
pub const kNonbasicMoveUp: i8 = 1; // Free to move (only) up
pub const kNonbasicMoveDn: i8 = -1; // Free to move (only) down
pub const kNonbasicMoveZe: i8 = 0; // Fixed or free to move up and down
pub const kIllegalMoveValue: i8 = -99;

// Threshold for accepting updated DSE weight
pub const kAcceptDseWeightThreshold: f64 = 0.25;

pub const kMinDualSteepestEdgeWeight: f64 = 1e-4;

pub const kNoRowSought: HighsInt = -2;
pub const kNoRowChosen: HighsInt = -1;

pub const kNoRayIndex: HighsInt = -1;
pub const kNoRaySign: HighsInt = 0;

pub const kDebugMipNodeDualFeasible: bool = false;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpAction {
    kScale = 0,
    kNewCosts,
    kNewBounds,
    kNewBasis,
    kNewCols,
    kNewRows,
    kDelCols,
    kDelNonbasicCols,
    kDelRows,
    kDelRowsBasisOk,
    kScaledCol,
    kScaledRow,
    kBacktracking,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BadBasisChangeReason {
    #[default]
    kAll = 0,
    kSingular,
    kCycling,
    kFailedInfeasibilityProof,
}

pub const kAllowedNumBadDevexWeight: HighsInt = 3;
pub const kBadDevexWeightFactor: f64 = 3.0;
