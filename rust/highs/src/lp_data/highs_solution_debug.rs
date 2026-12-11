//! Port of `highs/lp_data/HighsSolutionDebug.cpp`, `highs/lp_data/HighsSolutionDebug.h`.

pub fn debug_highs_basis_consistent(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &crate::lp_data::h_struct::HighsBasis,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus, HighsLogType};
    // Cheap analysis of a HiGHS basis, checking vector sizes, numbers
    // of basic/nonbasic variables
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    let mut return_status = HighsDebugStatus::kOk;
    if !basis.valid {
        return return_status;
    }
    let consistent = crate::lp_data::highs_solution::is_basis_consistent(lp, basis);
    if !consistent {
        crate::io::highs_io::highs_log_user(&options.log_options, HighsLogType::kError, "HiGHS basis inconsistency\n");
        debug_assert!(consistent);
        return_status = HighsDebugStatus::kLogicalError;
    }
    return_status
}

/// `debugHighsLpSolution`
pub fn debug_highs_lp_solution(
    message: &str,
    solver_object: &crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::h_const::HighsDebugStatus {
    // Called to check the unscaled model status and solution params
    let check_model_status_and_highs_info = true;
    // Define an empty Hessian
    let hessian = crate::model::highs_hessian::HighsHessian::default();
    debug_highs_solution(
        message,
        solver_object.options(),
        solver_object.lp(),
        &hessian,
        solver_object.solution(),
        solver_object.basis(),
        solver_object.model_status_,
        solver_object.highs_info(),
        check_model_status_and_highs_info,
    )
}

/// `debugHighsSolution` (the overload with a Hessian and a model status).
/// Added by api for solveLp; the body below the debug-level guard is
/// api-checks' to port.
#[allow(clippy::too_many_arguments)]
pub fn debug_highs_solution(
    message: &str,
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    hessian: &crate::model::highs_hessian::HighsHessian,
    solution: &crate::lp_data::h_struct::HighsSolution,
    basis: &crate::lp_data::h_struct::HighsBasis,
    model_status: crate::lp_data::h_const::HighsModelStatus,
    highs_info: &crate::lp_data::highs_info::HighsInfo,
    check_model_status_and_highs_info: bool,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus};
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    todo!()
}

/// Added by api for returnFromOptimizeModel.
pub fn debug_basis_right_size(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &crate::lp_data::h_struct::HighsBasis,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus, HighsLogType};
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    let mut return_status = HighsDebugStatus::kOk;
    let right_size = crate::lp_data::highs_solution::is_basis_right_size(lp, basis);
    if !right_size {
        crate::io::highs_io::highs_log_user(&options.log_options, HighsLogType::kError, "HiGHS basis size error\n");
        debug_assert!(right_size);
        return_status = HighsDebugStatus::kLogicalError;
    }
    return_status
}

/// Added by api for returnFromOptimizeModel.
pub fn debug_primal_solution_right_size(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    solution: &crate::lp_data::h_struct::HighsSolution,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus, HighsLogType};
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    let mut return_status = HighsDebugStatus::kOk;
    let right_size = crate::lp_data::highs_solution::is_primal_solution_right_size(lp, solution);
    if !right_size {
        crate::io::highs_io::highs_log_user(&options.log_options, HighsLogType::kError, "HiGHS primal solution size error\n");
        debug_assert!(right_size);
        return_status = HighsDebugStatus::kLogicalError;
    }
    return_status
}

/// Added by api for returnFromOptimizeModel.
pub fn debug_dual_solution_right_size(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    solution: &crate::lp_data::h_struct::HighsSolution,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus, HighsLogType};
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    let mut return_status = HighsDebugStatus::kOk;
    let right_size = crate::lp_data::highs_solution::is_dual_solution_right_size(lp, solution);
    if !right_size {
        crate::io::highs_io::highs_log_user(&options.log_options, HighsLogType::kError, "HiGHS dual solution size error\n");
        debug_assert!(right_size);
        return_status = HighsDebugStatus::kLogicalError;
    }
    return_status
}
