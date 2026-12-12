//! Port of `highs/lp_data/HighsInfoDebug.cpp`, `highs/lp_data/HighsInfoDebug.h`.

use crate::io::highs_io::highs_log_dev;
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::lp_data::highs_info::{HighsInfo, InfoRecord};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;

pub fn debug_info(
    options: &HighsOptions,
    _lp: &HighsLp,
    basis: &HighsBasis,
    solution: &HighsSolution,
    info: &HighsInfo,
    model_status: HighsModelStatus,
) -> HighsDebugStatus {
    use HighsModelStatus::*;
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    match model_status {
        kNotset | kLoadError | kModelError | kPresolveError | kSolveError | kPostsolveError | kModelEmpty | kMemoryLimit => {
            debug_assert!(!solution.value_valid && !solution.dual_valid && !basis.valid);
            return debug_no_info(info);
        }
        kOptimal | kInfeasible | kUnbounded | kObjectiveBound | kObjectiveTarget | kUnboundedOrInfeasible | kTimeLimit
        | kIterationLimit | kSolutionLimit | kInterrupt | kHighsInterrupt | kUnknown => debug_assert!(info.valid),
    }
    for (side, valid, count, status) in [
        ("primal", solution.value_valid, info.num_primal_infeasibilities, info.primal_solution_status),
        ("dual", solution.dual_valid, info.num_dual_infeasibilities, info.dual_solution_status),
    ] {
        let message = if !valid {
            if status == kSolutionStatusNone {
                continue;
            }
            format!("Have no {side} solution but {side} status = {status}\n")
        } else if count < 0 {
            format!("Have {side} solution but num_{side}_infeasibilities = {count}\n")
        } else {
            let expected = if count == 0 { kSolutionStatusFeasible } else { kSolutionStatusInfeasible };
            if status == expected {
                continue;
            }
            let no = if count == 0 { "no " } else { "" };
            format!("Have {side} solution and {no}infeasibilities but {side} status = {status}\n")
        };
        highs_log_dev(&options.log_options, HighsLogType::kError, &message);
        return HighsDebugStatus::kLogicalError;
    }
    HighsDebugStatus::kOk
}

pub fn debug_no_info(info: &HighsInfo) -> HighsDebugStatus {
    let mut no_info = HighsInfo::new();
    no_info.invalidate();
    let mut error_found = false;
    for record in info.records.iter() {
        error_found |= match record {
            InfoRecord::Int64(r) => (r.value)(info) != (r.value)(&no_info),
            InfoRecord::Int(r) => (r.value)(info) != (r.value)(&no_info),
            InfoRecord::Double(r) => (r.value)(info) != (r.value)(&no_info),
        };
    }
    if error_found || info.valid != no_info.valid {
        HighsDebugStatus::kLogicalError
    } else {
        HighsDebugStatus::kOk
    }
}
