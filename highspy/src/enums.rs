//! The enums of `highspy._core` and `highspy._core.simplex_constants` (reference lines
//! 1002-1131 and 1662-1811), and the module constants.
//!
//! Each pybind11 enum `X` is `PyX` here: a simple `#[pyclass]` enum whose variants are
//! the Python names with the C++ values. Where C++ gives two names one value (e.g.
//! `kIisStrategyMin` and `kIisStrategyLight`), the first is the variant and the later is
//! an alias: a class attribute and a Rust associated const naming the same member, whose
//! `.name` is the first name, as in pybind11.
//!
//! Every `PyX` has `value() -> i32`, `from_value(i32) -> Option<PyX>`, `From<PyX> for
//! i32` and `TryFrom<i32>` (ValueError); those with a Rust enum have `From` both ways.

use highs::lp_data::h_const as hc;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTypeMethods};

macro_rules! py_enum {
    (
        $ty:ident, $pyname:literal, $module:literal,
        variants { $($v:ident = $val:expr),* $(,)? }
        aliases { $($a:ident = $t:ident),* $(,)? }
        members [ $($m:ident),* $(,)? ]
    ) => {
        #[pyclass(name = $pyname, module = $module, eq, eq_int, from_py_object)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(i32)]
        #[allow(non_camel_case_types)]
        pub enum $ty {
            $($v = $val),*
        }

        #[allow(non_upper_case_globals)]
        impl $ty {
            /// The names of `__members__`, in the order of the reference's `.value` calls.
            pub const MEMBERS: &'static [&'static str] = &[$(stringify!($m)),*];
            /// (alias, member) pairs: class attributes set by `register`.
            pub const ALIASES: &'static [(&'static str, &'static str)] =
                &[$((stringify!($a), stringify!($t))),*];
            $(pub const $a: $ty = $ty::$t;)*

            pub fn value(self) -> i32 {
                self as i32
            }

            pub fn from_value(v: i32) -> Option<Self> {
                $(if v == ($val) { return Some(Self::$v); })*
                None
            }

            pub fn variant_name(self) -> &'static str {
                match self {
                    $(Self::$v => stringify!($v)),*
                }
            }
        }

        impl From<$ty> for i32 {
            fn from(x: $ty) -> i32 {
                x.value()
            }
        }

        impl TryFrom<i32> for $ty {
            type Error = PyErr;
            fn try_from(v: i32) -> PyResult<Self> {
                Self::from_value(v).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "{} has no member of value {}",
                        $pyname, v
                    ))
                })
            }
        }

        #[pymethods]
        impl $ty {
            #[new]
            fn py_new(value: i32) -> PyResult<Self> {
                Self::try_from(value)
            }

            #[getter(name)]
            fn py_name(&self) -> &'static str {
                self.variant_name()
            }

            #[getter(value)]
            fn py_value(&self) -> i32 {
                self.value()
            }

            fn __index__(&self) -> i32 {
                self.value()
            }

            fn __hash__(&self) -> isize {
                self.value() as isize
            }

            fn __repr__(&self) -> String {
                format!("<{}.{}: {}>", $pyname, self.variant_name(), self.value())
            }

            fn __str__(&self) -> String {
                format!("{}.{}", $pyname, self.variant_name())
            }

            // No __setstate__: members are shared objects, and setting the state of one
            // would change that member everywhere. Pickling is not supported.
            fn __getstate__(&self) -> i32 {
                self.value()
            }
        }
    };
}

/// `From` both ways between a `PyX` and the Rust solver's enum of the same variants.
macro_rules! convert {
    ($py:ident, $rust:path, [$($v:ident),* $(,)?]) => {
        impl From<$rust> for $py {
            fn from(x: $rust) -> Self {
                use $rust as R;
                match x {
                    $(R::$v => $py::$v),*
                }
            }
        }
        impl From<$py> for $rust {
            fn from(x: $py) -> Self {
                use $rust as R;
                match x {
                    $($py::$v => R::$v),*
                }
            }
        }
    };
}

// ---- highspy._core ----------------------------------------------------------------

py_enum!(PyObjSense, "ObjSense", "highspy._core",
    variants { kMinimize = 1, kMaximize = -1 }
    aliases {}
    members [kMinimize, kMaximize]);
convert!(PyObjSense, hc::ObjSense, [kMinimize, kMaximize]);

py_enum!(PyMatrixFormat, "MatrixFormat", "highspy._core",
    variants { kColwise = 1, kRowwise = 2, kRowwisePartitioned = 3 }
    aliases {}
    members [kColwise, kRowwise, kRowwisePartitioned]);
convert!(PyMatrixFormat, hc::MatrixFormat, [kColwise, kRowwise, kRowwisePartitioned]);

py_enum!(PyHessianFormat, "HessianFormat", "highspy._core",
    variants { kTriangular = 1, kSquare = 2 }
    aliases {}
    members [kTriangular, kSquare]);
convert!(PyHessianFormat, hc::HessianFormat, [kTriangular, kSquare]);

py_enum!(PySolutionStatus, "SolutionStatus", "highspy._core",
    variants {
        kSolutionStatusNone = hc::kSolutionStatusNone,
        kSolutionStatusInfeasible = hc::kSolutionStatusInfeasible,
        kSolutionStatusFeasible = hc::kSolutionStatusFeasible,
    }
    aliases {}
    members [kSolutionStatusNone, kSolutionStatusInfeasible, kSolutionStatusFeasible]);

py_enum!(PyBasisValidity, "BasisValidity", "highspy._core",
    variants {
        kBasisValidityInvalid = hc::kBasisValidityInvalid,
        kBasisValidityValid = hc::kBasisValidityValid,
    }
    aliases {}
    members [kBasisValidityInvalid, kBasisValidityValid]);

py_enum!(PyHighsModelStatus, "HighsModelStatus", "highspy._core",
    variants {
        kNotset = 0, kLoadError = 1, kModelError = 2, kPresolveError = 3, kSolveError = 4,
        kPostsolveError = 5, kModelEmpty = 6, kOptimal = 7, kInfeasible = 8,
        kUnboundedOrInfeasible = 9, kUnbounded = 10, kObjectiveBound = 11,
        kObjectiveTarget = 12, kTimeLimit = 13, kIterationLimit = 14, kUnknown = 15,
        kSolutionLimit = 16, kInterrupt = 17, kMemoryLimit = 18, kHighsInterrupt = 19,
    }
    aliases {}
    members [kNotset, kLoadError, kModelError, kPresolveError, kSolveError, kPostsolveError,
        kModelEmpty, kOptimal, kInfeasible, kUnboundedOrInfeasible, kUnbounded,
        kObjectiveBound, kObjectiveTarget, kTimeLimit, kIterationLimit, kUnknown,
        kSolutionLimit, kInterrupt, kMemoryLimit, kHighsInterrupt]);
convert!(PyHighsModelStatus, hc::HighsModelStatus, [kNotset, kLoadError, kModelError,
    kPresolveError, kSolveError, kPostsolveError, kModelEmpty, kOptimal, kInfeasible,
    kUnboundedOrInfeasible, kUnbounded, kObjectiveBound, kObjectiveTarget, kTimeLimit,
    kIterationLimit, kUnknown, kSolutionLimit, kInterrupt, kMemoryLimit, kHighsInterrupt]);

// The reference binds the first nine; the last four are values the solver can hold
// (C++ has them too), kept here so the conversion is total. They are class
// attributes but not in `__members__`.
py_enum!(PyHighsPresolveStatus, "HighsPresolveStatus", "highspy._core",
    variants {
        kNotPresolved = -1, kNotReduced = 0, kInfeasible = 1, kUnboundedOrInfeasible = 2,
        kReduced = 3, kReducedToEmpty = 4, kTimeout = 5, kNullError = 6, kOptionsError = 7,
        kNotSet = 8, kOutOfMemory = 9, kException = 10, kMatrixValueError = 11,
    }
    aliases {}
    members [kNotPresolved, kNotReduced, kInfeasible, kUnboundedOrInfeasible, kReduced,
        kReducedToEmpty, kTimeout, kNullError, kOptionsError]);
convert!(PyHighsPresolveStatus, hc::HighsPresolveStatus, [kNotPresolved, kNotReduced,
    kInfeasible, kUnboundedOrInfeasible, kReduced, kReducedToEmpty, kTimeout, kNullError,
    kOptionsError, kNotSet, kOutOfMemory, kException, kMatrixValueError]);

py_enum!(PyHighsBasisStatus, "HighsBasisStatus", "highspy._core",
    variants { kLower = 0, kBasic = 1, kUpper = 2, kZero = 3, kNonbasic = 4 }
    aliases {}
    members [kLower, kBasic, kUpper, kZero, kNonbasic]);
convert!(PyHighsBasisStatus, hc::HighsBasisStatus, [kLower, kBasic, kUpper, kZero, kNonbasic]);

py_enum!(PyHighsVarType, "HighsVarType", "highspy._core",
    variants {
        kContinuous = 0, kInteger = 1, kSemiContinuous = 2, kSemiInteger = 3,
        kImplicitInteger = 4,
    }
    aliases {}
    members [kContinuous, kInteger, kSemiContinuous, kSemiInteger, kImplicitInteger]);
convert!(PyHighsVarType, hc::HighsVarType, [kContinuous, kInteger, kSemiContinuous,
    kSemiInteger, kImplicitInteger]);

py_enum!(PyHighsOptionType, "HighsOptionType", "highspy._core",
    variants { kBool = 0, kInt = 1, kDouble = 2, kString = 3 }
    aliases {}
    members [kBool, kInt, kDouble, kString]);
convert!(PyHighsOptionType, hc::HighsOptionType, [kBool, kInt, kDouble, kString]);

py_enum!(PyHighsInfoType, "HighsInfoType", "highspy._core",
    variants { kInt64 = -1, kInt = 1, kDouble = 2 }
    aliases {}
    members [kInt64, kInt, kDouble]);
convert!(PyHighsInfoType, hc::HighsInfoType, [kInt64, kInt, kDouble]);

py_enum!(PyHighsStatus, "HighsStatus", "highspy._core",
    variants { kError = -1, kOk = 0, kWarning = 1 }
    aliases {}
    members [kError, kOk, kWarning]);
convert!(PyHighsStatus, highs::lp_data::highs_status::HighsStatus, [kError, kOk, kWarning]);

py_enum!(PyHighsLogType, "HighsLogType", "highspy._core",
    variants { kInfo = 1, kDetailed = 2, kVerbose = 3, kWarning = 4, kError = 5 }
    aliases {}
    members [kInfo, kDetailed, kVerbose, kWarning, kError]);
convert!(PyHighsLogType, hc::HighsLogType, [kInfo, kDetailed, kVerbose, kWarning, kError]);

py_enum!(PyIisStrategy, "IisStrategy", "highspy._core",
    variants {
        kIisStrategyMin = hc::kIisStrategyMin,
        kIisStrategyFromRay = hc::kIisStrategyFromRay,
        kIisStrategyFromLp = hc::kIisStrategyFromLp,
        kIisStrategyIrreducible = hc::kIisStrategyIrreducible,
        kIisStrategyColPriority = hc::kIisStrategyColPriority,
        kIisStrategyRelaxation = hc::kIisStrategyRelaxation,
        kIisStrategyMax = hc::kIisStrategyMax,
    }
    aliases { kIisStrategyLight = kIisStrategyMin }
    members [kIisStrategyMin, kIisStrategyLight, kIisStrategyFromRay, kIisStrategyFromLp,
        kIisStrategyIrreducible, kIisStrategyColPriority, kIisStrategyRelaxation,
        kIisStrategyMax]);

py_enum!(PyIisBoundStatus, "IisBoundStatus", "highspy._core",
    variants {
        kIisBoundStatusDropped = -1, kIisBoundStatusNull = 0, kIisBoundStatusFree = 1,
        kIisBoundStatusLower = 2, kIisBoundStatusUpper = 3, kIisBoundStatusBoxed = 4,
    }
    aliases {}
    members [kIisBoundStatusDropped, kIisBoundStatusNull, kIisBoundStatusFree,
        kIisBoundStatusLower, kIisBoundStatusUpper, kIisBoundStatusBoxed]);

py_enum!(PyIisStatus, "IisStatus", "highspy._core",
    variants {
        kIisStatusNotInConflict = hc::kIisStatusNotInConflict,
        kIisStatusMaybeInConflict = hc::kIisStatusMaybeInConflict,
        kIisStatusInConflict = hc::kIisStatusInConflict,
    }
    aliases {}
    members [kIisStatusNotInConflict, kIisStatusMaybeInConflict, kIisStatusInConflict]);

py_enum!(PyHighsDebugLevel, "HighsDebugLevel", "highspy._core",
    variants {
        kHighsDebugLevelNone = hc::kHighsDebugLevelNone,
        kHighsDebugLevelCheap = hc::kHighsDebugLevelCheap,
        kHighsDebugLevelCostly = hc::kHighsDebugLevelCostly,
        kHighsDebugLevelExpensive = hc::kHighsDebugLevelExpensive,
    }
    aliases {
        kHighsDebugLevelMin = kHighsDebugLevelNone,
        kHighsDebugLevelMax = kHighsDebugLevelExpensive,
    }
    members [kHighsDebugLevelNone, kHighsDebugLevelCheap, kHighsDebugLevelCostly,
        kHighsDebugLevelExpensive, kHighsDebugLevelMin, kHighsDebugLevelMax]);

// ---- highspy._core.simplex_constants ----------------------------------------------

mod simplex {
    use highs::simplex::simplex_const as sc;
    use pyo3::prelude::*;

    py_enum!(PySimplexStrategy, "SimplexStrategy", "highspy._core.simplex_constants",
        variants {
            kSimplexStrategyMin = sc::kSimplexStrategyMin,
            kSimplexStrategyDual = sc::kSimplexStrategyDual,
            kSimplexStrategyDualTasks = sc::kSimplexStrategyDualTasks,
            kSimplexStrategyDualMulti = sc::kSimplexStrategyDualMulti,
            kSimplexStrategyPrimal = sc::kSimplexStrategyPrimal,
            kSimplexStrategyNum = sc::kSimplexStrategyNum,
        }
        aliases {
            kSimplexStrategyChoose = kSimplexStrategyMin,
            kSimplexStrategyDualPlain = kSimplexStrategyDual,
            kSimplexStrategyMax = kSimplexStrategyPrimal,
        }
        members [kSimplexStrategyMin, kSimplexStrategyChoose, kSimplexStrategyDual,
            kSimplexStrategyDualPlain, kSimplexStrategyDualTasks, kSimplexStrategyDualMulti,
            kSimplexStrategyPrimal, kSimplexStrategyMax, kSimplexStrategyNum]);

    py_enum!(PySimplexUnscaledSolutionStrategy, "SimplexUnscaledSolutionStrategy",
        "highspy._core.simplex_constants",
        variants {
            kSimplexUnscaledSolutionStrategyMin = sc::kSimplexUnscaledSolutionStrategyMin,
            kSimplexUnscaledSolutionStrategyRefine = sc::kSimplexUnscaledSolutionStrategyRefine,
            kSimplexUnscaledSolutionStrategyDirect = sc::kSimplexUnscaledSolutionStrategyDirect,
            kSimplexUnscaledSolutionStrategyNum = sc::kSimplexUnscaledSolutionStrategyNum,
        }
        aliases {
            kSimplexUnscaledSolutionStrategyNone = kSimplexUnscaledSolutionStrategyMin,
            kSimplexUnscaledSolutionStrategyMax = kSimplexUnscaledSolutionStrategyDirect,
        }
        members [kSimplexUnscaledSolutionStrategyMin, kSimplexUnscaledSolutionStrategyNone,
            kSimplexUnscaledSolutionStrategyRefine, kSimplexUnscaledSolutionStrategyDirect,
            kSimplexUnscaledSolutionStrategyMax, kSimplexUnscaledSolutionStrategyNum]);

    py_enum!(PySimplexSolvePhase, "SimplexSolvePhase", "highspy._core.simplex_constants",
        variants {
            kSolvePhaseMin = sc::kSolvePhaseMin,
            kSolvePhaseExit = sc::kSolvePhaseExit,
            kSolvePhaseUnknown = sc::kSolvePhaseUnknown,
            kSolvePhaseOptimal = sc::kSolvePhaseOptimal,
            kSolvePhase1 = sc::kSolvePhase1,
            kSolvePhase2 = sc::kSolvePhase2,
            kSolvePhasePrimalInfeasibleCleanup = sc::kSolvePhasePrimalInfeasibleCleanup,
            kSolvePhaseOptimalCleanup = sc::kSolvePhaseOptimalCleanup,
            kSolvePhaseTabooBasis = sc::kSolvePhaseTabooBasis,
        }
        aliases {
            kSolvePhaseError = kSolvePhaseMin,
            kSolvePhaseMax = kSolvePhaseTabooBasis,
        }
        members [kSolvePhaseMin, kSolvePhaseError, kSolvePhaseExit, kSolvePhaseUnknown,
            kSolvePhaseOptimal, kSolvePhase1, kSolvePhase2, kSolvePhasePrimalInfeasibleCleanup,
            kSolvePhaseOptimalCleanup, kSolvePhaseTabooBasis, kSolvePhaseMax]);

    py_enum!(PySimplexEdgeWeightStrategy, "SimplexEdgeWeightStrategy",
        "highspy._core.simplex_constants",
        variants {
            kSimplexEdgeWeightStrategyMin = sc::kSimplexEdgeWeightStrategyMin,
            kSimplexEdgeWeightStrategyDantzig = sc::kSimplexEdgeWeightStrategyDantzig,
            kSimplexEdgeWeightStrategyDevex = sc::kSimplexEdgeWeightStrategyDevex,
            kSimplexEdgeWeightStrategySteepestEdge = sc::kSimplexEdgeWeightStrategySteepestEdge,
        }
        aliases {
            kSimplexEdgeWeightStrategyChoose = kSimplexEdgeWeightStrategyMin,
            kSimplexEdgeWeightStrategyMax = kSimplexEdgeWeightStrategySteepestEdge,
        }
        members [kSimplexEdgeWeightStrategyMin, kSimplexEdgeWeightStrategyChoose,
            kSimplexEdgeWeightStrategyDantzig, kSimplexEdgeWeightStrategyDevex,
            kSimplexEdgeWeightStrategySteepestEdge, kSimplexEdgeWeightStrategyMax]);

    py_enum!(PySimplexPriceStrategy, "SimplexPriceStrategy", "highspy._core.simplex_constants",
        variants {
            kSimplexPriceStrategyMin = sc::kSimplexPriceStrategyMin,
            kSimplexPriceStrategyRow = sc::kSimplexPriceStrategyRow,
            kSimplexPriceStrategyRowSwitch = sc::kSimplexPriceStrategyRowSwitch,
            kSimplexPriceStrategyRowSwitchColSwitch = sc::kSimplexPriceStrategyRowSwitchColSwitch,
        }
        aliases {
            kSimplexPriceStrategyCol = kSimplexPriceStrategyMin,
            kSimplexPriceStrategyMax = kSimplexPriceStrategyRowSwitchColSwitch,
        }
        members [kSimplexPriceStrategyMin, kSimplexPriceStrategyCol, kSimplexPriceStrategyRow,
            kSimplexPriceStrategyRowSwitch, kSimplexPriceStrategyRowSwitchColSwitch,
            kSimplexPriceStrategyMax]);

    py_enum!(PySimplexPivotalRowRefinementStrategy, "SimplexPivotalRowRefinementStrategy",
        "highspy._core.simplex_constants",
        variants {
            kSimplexInfeasibilityProofRefinementMin = sc::kSimplexInfeasibilityProofRefinementMin,
            kSimplexInfeasibilityProofRefinementUnscaledLp =
                sc::kSimplexInfeasibilityProofRefinementUnscaledLp,
            kSimplexInfeasibilityProofRefinementAlsoScaledLp =
                sc::kSimplexInfeasibilityProofRefinementAlsoScaledLp,
        }
        aliases {
            kSimplexInfeasibilityProofRefinementNo = kSimplexInfeasibilityProofRefinementMin,
            kSimplexInfeasibilityProofRefinementMax =
                kSimplexInfeasibilityProofRefinementAlsoScaledLp,
        }
        members [kSimplexInfeasibilityProofRefinementMin, kSimplexInfeasibilityProofRefinementNo,
            kSimplexInfeasibilityProofRefinementUnscaledLp,
            kSimplexInfeasibilityProofRefinementAlsoScaledLp,
            kSimplexInfeasibilityProofRefinementMax]);

    py_enum!(PySimplexPrimalCorrectionStrategy, "SimplexPrimalCorrectionStrategy",
        "highspy._core.simplex_constants",
        variants {
            kSimplexPrimalCorrectionStrategyNone = sc::kSimplexPrimalCorrectionStrategyNone,
            kSimplexPrimalCorrectionStrategyInRebuild =
                sc::kSimplexPrimalCorrectionStrategyInRebuild,
            kSimplexPrimalCorrectionStrategyAlways = sc::kSimplexPrimalCorrectionStrategyAlways,
        }
        aliases {}
        members [kSimplexPrimalCorrectionStrategyNone, kSimplexPrimalCorrectionStrategyInRebuild,
            kSimplexPrimalCorrectionStrategyAlways]);

    // kSimplexNlaPriceBasicFeasibilityChange (3) is commented out in the reference.
    py_enum!(PySimplexNlaOperation, "SimplexNlaOperation", "highspy._core.simplex_constants",
        variants {
            kSimplexNlaNull = sc::kSimplexNlaNull,
            kSimplexNlaBtranFull = sc::kSimplexNlaBtranFull,
            kSimplexNlaPriceFull = sc::kSimplexNlaPriceFull,
            kSimplexNlaBtranBasicFeasibilityChange = sc::kSimplexNlaBtranBasicFeasibilityChange,
            kSimplexNlaBtranEp = sc::kSimplexNlaBtranEp,
            kSimplexNlaPriceAp = sc::kSimplexNlaPriceAp,
            kSimplexNlaFtran = sc::kSimplexNlaFtran,
            kSimplexNlaFtranBfrt = sc::kSimplexNlaFtranBfrt,
            kSimplexNlaFtranDse = sc::kSimplexNlaFtranDse,
            kSimplexNlaBtranPse = sc::kSimplexNlaBtranPse,
            kNumSimplexNlaOperation = sc::kNumSimplexNlaOperation,
        }
        aliases {}
        members [kSimplexNlaNull, kSimplexNlaBtranFull, kSimplexNlaPriceFull,
            kSimplexNlaBtranBasicFeasibilityChange, kSimplexNlaBtranEp, kSimplexNlaPriceAp,
            kSimplexNlaFtran, kSimplexNlaFtranBfrt, kSimplexNlaFtranDse, kSimplexNlaBtranPse,
            kNumSimplexNlaOperation]);

    py_enum!(PyEdgeWeightMode, "EdgeWeightMode", "highspy._core.simplex_constants",
        variants { kDantzig = 0, kDevex = 1, kSteepestEdge = 2, kCount = 3 }
        aliases {}
        members [kDantzig, kDevex, kSteepestEdge, kCount]);
    convert!(PyEdgeWeightMode, sc::EdgeWeightMode, [kDantzig, kDevex, kSteepestEdge, kCount]);
}

pub use simplex::*;

/// Adds class `T` to `m`, gives it `__members__`, and with `export` puts every member
/// in `m` as well, as pybind11's `export_values()` does.
fn add_enum<'py, T: pyo3::PyTypeInfo>(
    m: &Bound<'py, PyModule>,
    members: &[&str],
    aliases: &[(&str, &str)],
    export: bool,
) -> PyResult<()> {
    let py = m.py();
    let cls = py.get_type::<T>();
    for (alias, target) in aliases {
        cls.setattr(*alias, cls.getattr(*target)?)?;
    }
    let dict = PyDict::new(py);
    for name in members {
        let member = cls.getattr(*name)?;
        if export {
            m.add(*name, &member)?;
        }
        dict.set_item(*name, member)?;
    }
    cls.setattr("__members__", dict)?;
    m.add(cls.name()?, &cls)?;
    Ok(())
}

#[pyfunction(name = "getExtrasLoadStatus")]
fn get_extras_load_status() -> String {
    highs::highs_api::highs_external_api::HighsExternalApi::get_load_status()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(get_extras_load_status, m)?)?;

    add_enum::<PyObjSense>(m, PyObjSense::MEMBERS, PyObjSense::ALIASES, false)?;
    add_enum::<PyMatrixFormat>(m, PyMatrixFormat::MEMBERS, PyMatrixFormat::ALIASES, false)?;
    add_enum::<PyHessianFormat>(m, PyHessianFormat::MEMBERS, PyHessianFormat::ALIASES, false)?;
    add_enum::<PySolutionStatus>(m, PySolutionStatus::MEMBERS, PySolutionStatus::ALIASES, true)?;
    add_enum::<PyBasisValidity>(m, PyBasisValidity::MEMBERS, PyBasisValidity::ALIASES, true)?;
    add_enum::<PyHighsModelStatus>(m, PyHighsModelStatus::MEMBERS, PyHighsModelStatus::ALIASES, false)?;
    add_enum::<PyHighsPresolveStatus>(m, PyHighsPresolveStatus::MEMBERS, PyHighsPresolveStatus::ALIASES, false)?;
    add_enum::<PyHighsBasisStatus>(m, PyHighsBasisStatus::MEMBERS, PyHighsBasisStatus::ALIASES, false)?;
    add_enum::<PyHighsVarType>(m, PyHighsVarType::MEMBERS, PyHighsVarType::ALIASES, false)?;
    add_enum::<PyHighsOptionType>(m, PyHighsOptionType::MEMBERS, PyHighsOptionType::ALIASES, false)?;
    add_enum::<PyHighsInfoType>(m, PyHighsInfoType::MEMBERS, PyHighsInfoType::ALIASES, false)?;
    add_enum::<PyHighsStatus>(m, PyHighsStatus::MEMBERS, PyHighsStatus::ALIASES, false)?;
    add_enum::<PyHighsLogType>(m, PyHighsLogType::MEMBERS, PyHighsLogType::ALIASES, false)?;
    add_enum::<PyIisStrategy>(m, PyIisStrategy::MEMBERS, PyIisStrategy::ALIASES, true)?;
    add_enum::<PyIisBoundStatus>(m, PyIisBoundStatus::MEMBERS, PyIisBoundStatus::ALIASES, true)?;
    add_enum::<PyIisStatus>(m, PyIisStatus::MEMBERS, PyIisStatus::ALIASES, true)?;
    add_enum::<PyHighsDebugLevel>(m, PyHighsDebugLevel::MEMBERS, PyHighsDebugLevel::ALIASES, true)?;

    m.add("kHighsInf", hc::kHighsInf)?;
    m.add("kHighsIInf", hc::kHighsIInf)?;
    m.add("kHighsUndefined", hc::kHighsUndefined)?;
    m.add("HIGHS_VERSION_MAJOR", highs::lp_data::highs::HIGHS_VERSION_MAJOR)?;
    m.add("HIGHS_VERSION_MINOR", highs::lp_data::highs::HIGHS_VERSION_MINOR)?;
    m.add("HIGHS_VERSION_PATCH", highs::lp_data::highs::HIGHS_VERSION_PATCH)?;

    let sub = PyModule::new(py, "highspy._core.simplex_constants")?;
    sub.setattr("__doc__", "Submodule for simplex constants")?;
    add_enum::<PySimplexStrategy>(&sub, PySimplexStrategy::MEMBERS, PySimplexStrategy::ALIASES, true)?;
    add_enum::<PySimplexUnscaledSolutionStrategy>(&sub, PySimplexUnscaledSolutionStrategy::MEMBERS, PySimplexUnscaledSolutionStrategy::ALIASES, true)?;
    add_enum::<PySimplexSolvePhase>(&sub, PySimplexSolvePhase::MEMBERS, PySimplexSolvePhase::ALIASES, true)?;
    add_enum::<PySimplexEdgeWeightStrategy>(&sub, PySimplexEdgeWeightStrategy::MEMBERS, PySimplexEdgeWeightStrategy::ALIASES, true)?;
    add_enum::<PySimplexPriceStrategy>(&sub, PySimplexPriceStrategy::MEMBERS, PySimplexPriceStrategy::ALIASES, true)?;
    add_enum::<PySimplexPivotalRowRefinementStrategy>(&sub, PySimplexPivotalRowRefinementStrategy::MEMBERS, PySimplexPivotalRowRefinementStrategy::ALIASES, true)?;
    add_enum::<PySimplexPrimalCorrectionStrategy>(&sub, PySimplexPrimalCorrectionStrategy::MEMBERS, PySimplexPrimalCorrectionStrategy::ALIASES, true)?;
    add_enum::<PySimplexNlaOperation>(&sub, PySimplexNlaOperation::MEMBERS, PySimplexNlaOperation::ALIASES, true)?;
    add_enum::<PyEdgeWeightMode>(&sub, PyEdgeWeightMode::MEMBERS, PyEdgeWeightMode::ALIASES, false)?;
    m.add("simplex_constants", &sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("highspy._core.simplex_constants", &sub)?;
    Ok(())
}
