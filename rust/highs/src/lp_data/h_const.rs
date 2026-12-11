//! Port of `highs/lp_data/HConst.h`.
//!
//! A C++ `enum class` is a Rust `#[repr]` enum with the same variant names and values.
//! An unscoped C++ enum, which the C++ uses as an integer, is a type alias of
//! `HighsInt` (or the C++ underlying type) and one `pub const` per enumerator.

use crate::util::highs_int::HighsInt;

pub const kHighsCopyrightStatement: &str = "Copyright (c) 2026 under MIT licence terms";

pub const kHighsSize_tInf: usize = usize::MAX;
pub const kHighsIInf: HighsInt = HighsInt::MAX;
pub const kHighsIInf32: i32 = i32::MAX;
pub const kHighsInf: f64 = f64::INFINITY;
pub const kHighsUndefined: f64 = kHighsInf;
pub const kHighsTiny: f64 = 1e-14;
/// std::ldexp(1, -52)
pub const kHighsMacheps: f64 = f64::EPSILON;
/// 2^52: doubles of larger magnitude cannot represent fractional parts
pub const kHighsInvMacheps: f64 = 1.0 / kHighsMacheps;
pub const kHighsZero: f64 = 1e-50;
pub const kHighsOffString: &str = "off";
pub const kHighsChooseString: &str = "choose";
pub const kHighsOnString: &str = "on";
pub const kHighsSparseString: &str = "sparse";
pub const kHighsPartialString: &str = "partial";
pub const kHighsMaxStringLength: HighsInt = 512;
pub const kSimplexConcurrencyLimit: HighsInt = 8;
pub const kRunningAverageMultiplier: f64 = 0.05;

pub const kExcessivelySmallObjectiveCoefficient: f64 = 1e-4;
pub const kExcessivelyLargeObjectiveCoefficient: f64 = 1e6;
pub const kExcessivelySmallBoundValue: f64 = 1e-4;
pub const kExcessivelyLargeBoundValue: f64 = 1e6;
pub const kExcessivelyLargeIntegerBoundValue: f64 = 1e5;

pub const kNoThreadInstance: HighsInt = -1;
pub const kAllowDeveloperAssert: bool = false;
pub const kExtendInvertWhenAddingRows: bool = false;
pub const kSimplexCallbackFrequencyDefault: HighsInt = 100;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsLogType {
    kInfo = 1,
    kDetailed,
    kVerbose,
    kWarning,
    kError,
}

pub type SimplexScaleStrategy = HighsInt;
pub const kSimplexScaleStrategyMin: HighsInt = 0;
pub const kSimplexScaleStrategyOff: HighsInt = kSimplexScaleStrategyMin;
pub const kSimplexScaleStrategyChoose: HighsInt = 1;
pub const kSimplexScaleStrategyEquilibration: HighsInt = 2;
pub const kSimplexScaleStrategyForcedEquilibration: HighsInt = 3;
pub const kSimplexScaleStrategyMaxValue: HighsInt = 4;
pub const kSimplexScaleStrategyMaxValue015: HighsInt = kSimplexScaleStrategyMaxValue;
pub const kSimplexScaleStrategyMaxValue0157: HighsInt = kSimplexScaleStrategyMaxValue;
pub const kSimplexScaleStrategyMax: HighsInt = kSimplexScaleStrategyMaxValue;

pub type HighsDebugLevel = HighsInt;
pub const kHighsDebugLevelNone: HighsInt = 0;
pub const kHighsDebugLevelCheap: HighsInt = 1;
pub const kHighsDebugLevelCostly: HighsInt = 2;
pub const kHighsDebugLevelExpensive: HighsInt = 3;
pub const kHighsDebugLevelMin: HighsInt = kHighsDebugLevelNone;
pub const kHighsDebugLevelMax: HighsInt = kHighsDebugLevelExpensive;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsDebugStatus {
    kNotChecked = -1,
    kOk,
    kSmallError,
    kWarning,
    kLargeError,
    kError,
    kExcessiveError,
    kLogicalError,
}

pub type HighsAnalysisLevel = HighsInt;
pub const kHighsAnalysisLevelNone: HighsInt = 0;
pub const kHighsAnalysisLevelModelData: HighsInt = 1;
pub const kHighsAnalysisLevelSolverSummaryData: HighsInt = 2;
pub const kHighsAnalysisLevelSolverRuntimeData: HighsInt = 4;
pub const kHighsAnalysisLevelSolverTime: HighsInt = 8;
pub const kHighsAnalysisLevelNlaData: HighsInt = 16;
pub const kHighsAnalysisLevelNlaTime: HighsInt = 32;
pub const kHighsAnalysisLevelMipData: HighsInt = 64;
pub const kHighsAnalysisLevelMipTime: HighsInt = 128;
pub const kHighsAnalysisLevelPresolveTime: HighsInt = 256;
pub const kHighsAnalysisLevelMin: HighsInt = kHighsAnalysisLevelNone;
pub const kHighsAnalysisLevelMax: HighsInt = kHighsAnalysisLevelModelData
    + kHighsAnalysisLevelSolverSummaryData
    + kHighsAnalysisLevelSolverRuntimeData
    + kHighsAnalysisLevelSolverTime
    + kHighsAnalysisLevelNlaData
    + kHighsAnalysisLevelNlaTime
    + kHighsAnalysisLevelMipData
    + kHighsAnalysisLevelMipTime
    + kHighsAnalysisLevelPresolveTime;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsVarType {
    #[default]
    kContinuous = 0,
    kInteger = 1,
    kSemiContinuous = 2,
    kSemiInteger = 3,
    kImplicitInteger = 4,
}

impl HighsVarType {
    /// The C++ `static_cast<HighsVarType>(i)`; None where the C++ value is not an enumerator.
    pub fn from_int(i: HighsInt) -> Option<HighsVarType> {
        Some(match i {
            0 => HighsVarType::kContinuous,
            1 => HighsVarType::kInteger,
            2 => HighsVarType::kSemiContinuous,
            3 => HighsVarType::kSemiInteger,
            4 => HighsVarType::kImplicitInteger,
            _ => return None,
        })
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsOptionType {
    kBool = 0,
    kInt,
    kDouble,
    kString,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsInfoType {
    kInt64 = -1,
    kInt = 1,
    kDouble,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsRunDataType {
    kInt64 = -1,
    kInt = 1,
    kDouble,
}

pub type OptionOffChooseOn = HighsInt;
pub const kHighsOptionOff: HighsInt = -1;
pub const kHighsOptionChoose: HighsInt = 0;
pub const kHighsOptionOn: HighsInt = 1;

pub type IpxDualizeStrategy = HighsInt;
pub const kIpxDualizeStrategyOff: HighsInt = kHighsOptionOff;
pub const kIpxDualizeStrategyChoose: HighsInt = kHighsOptionChoose;
pub const kIpxDualizeStrategyOn: HighsInt = kHighsOptionOn;
pub const kIpxDualizeStrategyLukas: HighsInt = 2;
pub const kIpxDualizeStrategyFilippo: HighsInt = 3;
pub const kIpxDualizeStrategyMin: HighsInt = kIpxDualizeStrategyOff;
pub const kIpxDualizeStrategyMax: HighsInt = kIpxDualizeStrategyFilippo;

/// SCIP/HiGHS Objective sense
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjSense {
    #[default]
    kMinimize = 1,
    kMaximize = -1,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MatrixFormat {
    #[default]
    kColwise = 1,
    kRowwise,
    kRowwisePartitioned,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HessianFormat {
    #[default]
    kTriangular = 1,
    kSquare,
}

pub type SolutionStatus = HighsInt;
pub const kSolutionStatusNone: HighsInt = 0;
pub const kSolutionStatusInfeasible: HighsInt = 1;
pub const kSolutionStatusFeasible: HighsInt = 2;
pub const kSolutionStatusMin: HighsInt = kSolutionStatusNone;
pub const kSolutionStatusMax: HighsInt = kSolutionStatusFeasible;

pub type BasisValidity = HighsInt;
pub const kBasisValidityInvalid: HighsInt = 0;
pub const kBasisValidityValid: HighsInt = 1;
pub const kBasisValidityMin: HighsInt = kBasisValidityInvalid;
pub const kBasisValidityMax: HighsInt = kBasisValidityValid;

pub type CentringStatus = HighsInt;
pub const kCentringStatusNone: HighsInt = 0;
pub const kCentringStatusFailed: HighsInt = 1;
pub const kCentringStatusSuccess: HighsInt = 2;
pub const kCentringStatusMin: HighsInt = kCentringStatusNone;
pub const kCentringStatusMax: HighsInt = kCentringStatusSuccess;

/// Deprecated
pub const kHighsBasisFileV1: &str = "v1";
pub const kHighsBasisFileV2: &str = "v2";

pub type SolutionStyle = HighsInt;
pub const kSolutionStyleOldRaw: HighsInt = -1;
pub const kSolutionStyleRaw: HighsInt = 0;
pub const kSolutionStylePretty: HighsInt = 1;
pub const kSolutionStyleGlpsolRaw: HighsInt = 2;
pub const kSolutionStyleGlpsolPretty: HighsInt = 3;
pub const kSolutionStyleSparse: HighsInt = 4;
pub const kSolutionStylePartial: HighsInt = 5;
pub const kSolutionStyleMin: HighsInt = kSolutionStyleOldRaw;
pub const kSolutionStyleMax: HighsInt = kSolutionStylePartial;

pub type GlpsolCostRowLocation = HighsInt;
pub const kGlpsolCostRowLocationLast: HighsInt = -2;
pub const kGlpsolCostRowLocationNone: HighsInt = -1;
pub const kGlpsolCostRowLocationNoneIfEmpty: HighsInt = 0;
pub const kGlpsolCostRowLocationMin: HighsInt = kGlpsolCostRowLocationLast;

pub const kHighsFilenameDefault: &str = "";
pub const kHighsMinimalColNamePrefix: &str = "c";
pub const kHighsMinimalrowNamePrefix: &str = "r";
pub const kHighsUniqueColNamePrefix: &str = "c_ekk";
pub const kHighsUniquerowNamePrefix: &str = "r_ekk";

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsPresolveStatus {
    #[default]
    kNotPresolved = -1,
    kNotReduced,
    kInfeasible,
    kUnboundedOrInfeasible,
    kReduced,
    kReducedToEmpty,
    kTimeout,
    kNullError,
    kOptionsError,
    kNotSet,
    kOutOfMemory,
    kException,
    kMatrixValueError,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsPostsolveStatus {
    kNotPresolved = -1,
    kNoPrimalSolutionError,
    kSolutionRecovered,
    kBasisError,
}

/// NB Add new status values to the end so that int cast of status values is unchanged.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsModelStatus {
    #[default]
    kNotset = 0,
    kLoadError,
    kModelError,
    kPresolveError,
    kSolveError,
    kPostsolveError,
    kModelEmpty,
    kOptimal,
    kInfeasible,
    kUnboundedOrInfeasible,
    kUnbounded,
    kObjectiveBound,
    kObjectiveTarget,
    kTimeLimit,
    kIterationLimit,
    kUnknown,
    kSolutionLimit,
    kInterrupt,
    kMemoryLimit,
    kHighsInterrupt,
}

impl HighsModelStatus {
    pub const kMin: HighsModelStatus = HighsModelStatus::kNotset;
    pub const kMax: HighsModelStatus = HighsModelStatus::kHighsInterrupt;

    /// The C++ `static_cast<HighsModelStatus>(i)`; None outside [kMin, kMax].
    pub fn from_int(i: HighsInt) -> Option<HighsModelStatus> {
        use HighsModelStatus::*;
        const ALL: [HighsModelStatus; 20] = [
            kNotset, kLoadError, kModelError, kPresolveError, kSolveError, kPostsolveError,
            kModelEmpty, kOptimal, kInfeasible, kUnboundedOrInfeasible, kUnbounded,
            kObjectiveBound, kObjectiveTarget, kTimeLimit, kIterationLimit, kUnknown,
            kSolutionLimit, kInterrupt, kMemoryLimit, kHighsInterrupt,
        ];
        if i < 0 { None } else { ALL.get(i as usize).copied() }
    }
}

pub type HighsCallbackType = i32;
pub const kCallbackMin: i32 = 0;
pub const kCallbackLogging: i32 = kCallbackMin;
pub const kCallbackSimplexInterrupt: i32 = 1;
pub const kCallbackIpmInterrupt: i32 = 2;
pub const kCallbackMipSolution: i32 = 3;
pub const kCallbackMipImprovingSolution: i32 = 4;
pub const kCallbackMipLogging: i32 = 5;
pub const kCallbackMipInterrupt: i32 = 6;
pub const kCallbackMipGetCutPool: i32 = 7;
pub const kCallbackMipDefineLazyConstraints: i32 = 8;
pub const kCallbackMipUserSolution: i32 = 9;
pub const kCallbackQpFirstFeasiblePoint: i32 = 10;
pub const kCallbackQpInterrupt: i32 = 11;
pub const kCallbackPdlpInterrupt: i32 = 12;
pub const kCallbackMax: i32 = kCallbackPdlpInterrupt;
pub const kNumCallbackType: i32 = 13;

/// SCIP/CPLEX-like HiGHS basis status for columns and rows.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsBasisStatus {
    /// (slack) variable is at its lower bound [including fixed variables]
    #[default]
    kLower = 0,
    /// (slack) variable is basic
    kBasic,
    /// (slack) variable is at its upper bound
    kUpper,
    /// free variable is nonbasic and set to zero
    kZero,
    /// nonbasic with no specific bound information
    kNonbasic,
}

impl HighsBasisStatus {
    /// The C++ `static_cast<HighsBasisStatus>(i)`; None outside the enumerators.
    pub fn from_int(i: HighsInt) -> Option<HighsBasisStatus> {
        Some(match i {
            0 => HighsBasisStatus::kLower,
            1 => HighsBasisStatus::kBasic,
            2 => HighsBasisStatus::kUpper,
            3 => HighsBasisStatus::kZero,
            4 => HighsBasisStatus::kNonbasic,
            _ => return None,
        })
    }
}

/// Types of presolve modes
pub type PresolveMode = u8;
pub const kPresolveModeMin: u8 = 0;
pub const kPresolveModeDefault: u8 = kPresolveModeMin;
pub const kPresolveModeInitialSweep: u8 = 1;
pub const kPresolveModeLight: u8 = 2;
pub const kPresolveModeFull: u8 = 3;
pub const kPresolveModeMax: u8 = kPresolveModeFull;

/// Types of presolve rules
pub type PresolveRuleType = i32;
pub const kPresolveRuleIllegal: i32 = -1;
pub const kPresolveRuleMin: i32 = 0;
pub const kPresolveRuleEmptyRow: i32 = kPresolveRuleMin;
pub const kPresolveRuleSingletonRow: i32 = 1;
pub const kPresolveRuleRedundantRow: i32 = 2;
pub const kPresolveRuleEmptyCol: i32 = 3;
pub const kPresolveRuleFixedCol: i32 = 4;
pub const kPresolveRuleDominatedCol: i32 = 5;
pub const kPresolveRuleForcingRow: i32 = 6;
pub const kPresolveRuleForcingCol: i32 = 7;
pub const kPresolveRuleFreeColSubstitution: i32 = 8;
pub const kPresolveRuleDoubletonEquation: i32 = 9;
pub const kPresolveRuleDependentEquations: i32 = 10;
pub const kPresolveRuleDependentFreeCols: i32 = 11;
pub const kPresolveRuleAggregator: i32 = 12;
pub const kPresolveRuleParallelRowsAndCols: i32 = 13;
pub const kPresolveRuleSparsify: i32 = 14;
pub const kPresolveRuleProbing: i32 = 15;
pub const kPresolveRuleEnumeration: i32 = 16;
pub const kPresolveRuleDualFixing: i32 = 17;
pub const kPresolveRuleZeroCostSingleton: i32 = 18;
pub const kPresolveRuleColStuffing: i32 = 19;
pub const kPresolveRuleDualFixProbing: i32 = 20;
pub const kPresolveRuleInitialSweep: i32 = 21;
pub const kPresolveRuleFourierMotzkin: i32 = 22;
pub const kPresolveRuleWeaklyDominatedCol: i32 = 23;
pub const kPresolveRuleMax: i32 = kPresolveRuleWeaklyDominatedCol;
pub const kPresolveRuleLastAllowOff: i32 = kPresolveRuleMax;
pub const kPresolveRuleCount: i32 = 24;

pub type IisStrategy = i32;
pub const kIisStrategyMin: i32 = 0;
pub const kIisStrategyLight: i32 = kIisStrategyMin;
pub const kIisStrategyFromRay: i32 = 1;
pub const kIisStrategyFromLp: i32 = 2;
pub const kIisStrategyIrreducible: i32 = 4;
pub const kIisStrategyColPriority: i32 = 8;
pub const kIisStrategyRelaxation: i32 = 16;
pub const kIisStrategyDefault: i32 = kIisStrategyLight;
pub const kIisStrategyMax: i32 = kIisStrategyFromRay
    + kIisStrategyFromLp
    + kIisStrategyIrreducible
    + kIisStrategyColPriority
    + kIisStrategyRelaxation;

pub type IisStatus = i32;
pub const kIisStatusMin: i32 = -1;
pub const kIisStatusNotInConflict: i32 = kIisStatusMin;
pub const kIisStatusMaybeInConflict: i32 = 0;
pub const kIisStatusInConflict: i32 = 1;
pub const kIisStatusMax: i32 = kIisStatusInConflict;

pub type HessianOracleCallType = i32;
pub const kHessianOracleCallTypeMin: i32 = 0;
pub const kHessianOracleCallTypeEntry: i32 = kHessianOracleCallTypeMin;
pub const kHessianOracleCallTypeColumn: i32 = 1;
pub const kHessianOracleCallTypeProduct: i32 = 2;
pub const kHessianOracleCallTypeMax: i32 = kHessianOracleCallTypeProduct;

pub type MipChooseSubMipRecord = i32;
pub const kMipRecord: i32 = -1;
pub const kChooseRecord: i32 = 0;
pub const kSubMipRecord: i32 = 1;

pub type PresolveSolvePostsolveIndex = i32;
pub const kPresolveTime: i32 = 0;
pub const kSolveTime: i32 = 1;
pub const kPostsolveTime: i32 = 2;
pub const kToPresolveSolvePostsolve: i32 = 3;

pub type SubSolverIndex = i32;
pub const kFromSubSolver: i32 = kToPresolveSolvePostsolve;
pub const kSubSolverMip: i32 = kFromSubSolver;
pub const kSubSolverDuSimplexBasis: i32 = kFromSubSolver + 1;
pub const kSubSolverDuSimplexNoBasis: i32 = kFromSubSolver + 2;
pub const kSubSolverPrSimplexBasis: i32 = kFromSubSolver + 3;
pub const kSubSolverPrSimplexNoBasis: i32 = kFromSubSolver + 4;
pub const kSubSolverHipo: i32 = kFromSubSolver + 5;
pub const kSubSolverIpx: i32 = kFromSubSolver + 6;
pub const kSubSolverHipoAc: i32 = kFromSubSolver + 7;
pub const kSubSolverIpxAc: i32 = kFromSubSolver + 8;
pub const kSubSolverPdlp: i32 = kFromSubSolver + 9;
pub const kSubSolverQpAsm: i32 = kFromSubSolver + 10;
pub const kSubSolverSubMip: i32 = kFromSubSolver + 11;
pub const kLastSubSolver: i32 = kSubSolverSubMip;
pub const kToSubSolver: i32 = kLastSubSolver + 1;

/// Minimum and default KKT tolerance
pub const kMinimumKktTolerance: f64 = 1e-10;
pub const kDefaultKktTolerance: f64 = 1e-7;

/// Minimum and default MIP tolerance
pub const kMinimumMipTolerance: f64 = 1e-10;
pub const kDefaultMipTolerance: f64 = 1e-6;

/// Minimum and default IPM optimality tolerance
pub const kMinimumIpmTolerance: f64 = 1e-12;
pub const kDefaultIpmTolerance: f64 = 1e-1 * kDefaultKktTolerance;

/// Default QP Hessian regularization value
pub const kHessianRegularizationValue: f64 = 1e-7;

/// Default and max allowed power-of-two matrix scale factor
pub const kDefaultAllowedMatrixPow2Scale: HighsInt = 20;
pub const kMaxAllowedMatrixPow2Scale: HighsInt = 30;

/// Illegal values of num/max/sum infeasibility
pub const kHighsIllegalInfeasibilityMeasure: f64 = kHighsInf;
pub const kHighsIllegalInfeasibilityCount: HighsInt = -1;

/// Illegal values of num/max/sum residual
pub const kHighsIllegalResidualMeasure: f64 = kHighsInf;
pub const kHighsIllegalResidualCount: HighsInt = -1;

/// Illegal values for HighsError
pub const kHighsIllegalErrorValue: f64 = kHighsInf;
pub const kHighsIllegalErrorIndex: HighsInt = -1;

/// Illegal values for complementarity violations
pub const kHighsIllegalComplementarityViolation: f64 = kHighsInf;
pub const kHighsIllegalComplementarityCount: HighsInt = -1;

pub const kHighsIllegalDoubleMeasure: f64 = -kHighsInf;
pub const kHighsIllegalIntMeasure: HighsInt = -1;

/// Tolerance on asymmetry in square Hessians
pub const kSquareHessianAsymmetryTolerance: f64 = 1e-10;

/// Maximum upper bound on semi-variables
pub const kMaxSemiVariableUpper: f64 = 1e5;

/// Limit on primal values being realistic
pub const kExcessivePrimalValue: f64 = 1e25;

/// Tolerance values for highsDoubleToString
pub const kModelValueToStringTolerance: f64 = 1e-15;
pub const kRangingValueToStringTolerance: f64 = 1e-13;
pub const kHighsSolutionValueToStringTolerance: f64 = 1e-13;
pub const kGlpsolSolutionValueToStringTolerance: f64 = 1e-12;

/// Termination link in linked lists
pub const kNoLink: HighsInt = -1;

pub const kPivotIllegal: i8 = -1;
pub const kPivotLogical: i8 = 0;
pub const kPivotUnit: i8 = 1;
pub const kPivotRowSingleton: i8 = 2;
pub const kPivotColSingleton: i8 = 3;
pub const kPivotMarkowitz: i8 = 4;

/// For converting general LPs to form for PDLP (non-conforming names for cuPDLP-C)
pub type ConstraintType = HighsInt;
pub const EQ: HighsInt = 0;
pub const LEQ: HighsInt = 1;
pub const GEQ: HighsInt = 2;
pub const BOUND: HighsInt = 3;
pub const FREE: HighsInt = 4;

/// Mask for switching off PDLP features
pub type PdlpFeaturesOff = HighsInt;
pub const kPdlpAllFeaturesOn: HighsInt = 0;
pub const kPdlpScalingOff: HighsInt = 1;
pub const kPdlpRestartOff: HighsInt = 2;
pub const kPdlpAdaptiveStepSizeOff: HighsInt = 4;
pub const kPdlpAllFeaturesOff: HighsInt = kPdlpScalingOff + kPdlpRestartOff + kPdlpAdaptiveStepSizeOff;

pub type PdlpScalingBit = HighsInt;
pub const kPdlpScalingMin: HighsInt = 0;
pub const kPdlpScalingRuiz: HighsInt = 1;
pub const kPdlpScalingL2: HighsInt = 2;
pub const kPdlpScalingPC: HighsInt = 4;
pub const kPdlpScalingMax: HighsInt = kPdlpScalingRuiz + kPdlpScalingL2 + kPdlpScalingPC;

pub type PdlpStepSizeStrategy = HighsInt;
pub const kPdlpStepSizeStrategyFixed: HighsInt = 0;
pub const kPdlpStepSizeStrategyMin: HighsInt = kPdlpStepSizeStrategyFixed;
pub const kPdlpStepSizeStrategyAdaptive: HighsInt = 1;
pub const kPdlpStepSizeStrategyMalitskyPock: HighsInt = 2;
pub const kPdlpStepSizeStrategyPid: HighsInt = 3;
pub const kPdlpStepSizeStrategyMax: HighsInt = kPdlpStepSizeStrategyPid;

pub type PdlpRestartStrategy = HighsInt;
pub const kPdlpRestartStrategyOff: HighsInt = 0;
pub const kPdlpRestartStrategyMin: HighsInt = kPdlpRestartStrategyOff;
pub const kPdlpRestartStrategyFixed: HighsInt = 1;
pub const kPdlpRestartStrategyAdaptive: HighsInt = 2;
pub const kPdlpRestartStrategyHalpern: HighsInt = 3;
pub const kPdlpRestartStrategyMax: HighsInt = kPdlpRestartStrategyHalpern;

/// `namespace hipo` of HConst.h
pub mod hipo {
    #[repr(i32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum ParallelTechnique {
        kAnalyse = 0,
        kOrderNE,
        kOrderAS,
        kNEStruct,
        kNEValues,
        kTree,
        kNode,
        kForwardSolve,
        kDiagonalSolve,
        kBackwardSolve,
        kCount,
    }
    impl ParallelTechnique {
        pub const kMin: ParallelTechnique = ParallelTechnique::kAnalyse;
        pub const kMaxSum: i32 = (1 << ParallelTechnique::kCount as i32) - 1;
    }
}
