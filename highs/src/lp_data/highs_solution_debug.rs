//! Port of `highs/lp_data/HighsSolutionDebug.cpp`, `highs/lp_data/HighsSolutionDebug.h`.

use crate::io::highs_io::{c_format_g, highs_log_dev};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::lp_data::highs_debug::debug_worse_status;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_solution::*;
use crate::model::highs_model::HighsModel;
use crate::util::highs_utils::highs_relative_difference;
use crate::util::highs_int::HighsInt;

pub fn debug_highs_basis_consistent(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &crate::lp_data::h_struct::HighsBasis,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{HighsDebugStatus, HighsLogType, kHighsDebugLevelCheap};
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
        solver_object.options_,
        solver_object.lp_,
        &hessian,
        solver_object.solution_,
        solver_object.basis_,
        solver_object.model_status_,
        solver_object.highs_info_,
        check_model_status_and_highs_info,
    )
}

pub fn debug_highs_solution_model(
    message: &str,
    options: &HighsOptions,
    model: &HighsModel,
    solution: &HighsSolution,
    basis: &HighsBasis,
) -> HighsDebugStatus {
    let mut status = HighsModelStatus::kNotset;
    let mut info = HighsInfo::new();
    reset_model_status_and_highs_info_parts(&mut status, &mut info);
    debug_highs_solution(message, options, &model.lp_, &model.hessian_, solution, basis, status, &info, false)
}

pub fn debug_highs_solution_model_info(
    message: &str,
    options: &HighsOptions,
    model: &HighsModel,
    solution: &HighsSolution,
    basis: &HighsBasis,
    status: HighsModelStatus,
    info: &HighsInfo,
) -> HighsDebugStatus {
    debug_highs_solution(message, options, &model.lp_, &model.hessian_, solution, basis, status, info, true)
}

/// `debugHighsSolution` (the overload with a Hessian and a model status).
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
    use crate::lp_data::h_const::{HighsDebugStatus, kHighsDebugLevelCheap};
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    let mut local = HighsInfo::new();
    if check_model_status_and_highs_info {
        local.objective_function_value = if solution.value_valid {
            lp.objective_value(&solution.col_value) + hessian.objective_value(&solution.col_value)
        } else {
            0.0
        };
    }
    let mut errors = HighsPrimalDualErrors::default();
    let is_qp = hessian.dim_ > 0;
    let mut gradient = Vec::new();
    if is_qp {
        hessian.product(&solution.col_value, &mut gradient);
    } else {
        gradient.resize(lp.num_col_ as usize, 0.0);
    }
    for col in 0..lp.num_col_ as usize {
        gradient[col] += lp.col_cost_[col];
    }
    get_kkt_failures_inner(options, is_qp, lp, &gradient, solution, &mut local, true);
    get_primal_dual_basis_errors(options, lp, solution, basis, &mut errors);
    get_primal_dual_glpsol_errors(options, lp, &gradient, solution, &mut errors);
    let p = local.num_primal_infeasibilities;
    let d = local.num_dual_infeasibilities;
    let mut status = HighsModelStatus::kNotset;
    if check_model_status_and_highs_info {
        status = model_status;
        let comparison = debug_compare_highs_info(options, highs_info, &local);
        if comparison != HighsDebugStatus::kOk {
            return comparison;
        }
    } else if p == 0 && d == 0 {
        status = HighsModelStatus::kOptimal;
    }
    if check_model_status_and_highs_info && model_status == HighsModelStatus::kOptimal {
        for (side, n) in [("primal", p), ("dual", d)] {
            if n > 0 {
                highs_log_dev(
                    &options.log_options,
                    HighsLogType::kError,
                    &format!(
                        "debugHighsLpSolution: {n} {side} infeasibilities but model status is {}\n",
                        util_model_status_to_string(status)
                    ),
                );
            }
        }
        if p > 0 || d > 0 {
            return HighsDebugStatus::kLogicalError;
        }
    }
    let log = |s: &str| highs_log_dev(&options.log_options, HighsLogType::kInfo, s);
    log(&format!("\nHiGHS solution: {message}\n"));
    if p >= 0 || d >= 0 {
        log("Infeas:                ");
    }
    for (side, n, max, sum) in [
        ("Pr", p, local.max_primal_infeasibility, local.sum_primal_infeasibilities),
        ("Du", d, local.max_dual_infeasibility, local.sum_dual_infeasibilities),
    ] {
        if n >= 0 {
            log(&format!("{side} {n}(Max {}, Sum {}); ", c_format_g(max, 4), c_format_g(sum, 4)));
        }
    }
    log(&format!("Status: {}\n", util_model_status_to_string(status)));
    debug_analyse_primal_dual_errors(options, &errors)
}

fn error_level(value: f64) -> (HighsDebugStatus, HighsLogType, &'static str) {
    if value > 1e-12_f64.sqrt() {
        (HighsDebugStatus::kError, HighsLogType::kError, "Excessive")
    } else if value > 1e-12 {
        (HighsDebugStatus::kWarning, HighsLogType::kDetailed, "Large")
    } else {
        (HighsDebugStatus::kOk, HighsLogType::kVerbose, "")
    }
}

pub fn debug_analyse_primal_dual_errors(options: &HighsOptions, e: &HighsPrimalDualErrors) -> HighsDebugStatus {
    let mut result = HighsDebugStatus::kOk;
    // Each available check replaces the previous result in the C++.
    for (name, n, max, sum) in [
        (
            "Nonzero basic duals:",
            e.num_nonzero_basic_duals,
            e.max_nonzero_basic_dual,
            Some(e.sum_nonzero_basic_duals),
        ),
        (
            "Off-bound nonbasic values:",
            e.num_off_bound_nonbasic,
            e.max_off_bound_nonbasic,
            Some(e.sum_off_bound_nonbasic),
        ),
        (
            "Primal residual:",
            e.glpsol_num_primal_residual_errors,
            e.glpsol_max_primal_residual.absolute_value,
            None,
        ),
        (
            "Dual residual:",
            e.glpsol_num_dual_residual_errors,
            e.glpsol_max_dual_residual.absolute_value,
            None,
        ),
    ] {
        if n < 0 {
            continue;
        }
        let (status, mut level, adjective) = if sum.is_none() {
            error_level(max)
        } else if n > 0 {
            (HighsDebugStatus::kLogicalError, HighsLogType::kError, "Error")
        } else {
            (HighsDebugStatus::kOk, HighsLogType::kVerbose, "")
        };
        result = status;
        if options.highs_debug_level >= kHighsDebugLevelCostly {
            level = HighsLogType::kInfo;
        }
        let tail = sum.map_or_else(String::new, |s| format!("; sum = {:>9}", c_format_g(s, 4)));
        highs_log_dev(
            &options.log_options,
            level,
            &format!(
                "PrDuErrors : {adjective:<9} {name:<26} num = {n:7}; max = {:>9}{tail}\n",
                c_format_g(max, 4)
            ),
        );
    }
    result
}

pub fn debug_compare_highs_info(options: &HighsOptions, a: &HighsInfo, b: &HighsInfo) -> HighsDebugStatus {
    let double = |name: &str, x: f64, y: f64| {
        if x == y {
            return HighsDebugStatus::kOk;
        }
        let delta = highs_relative_difference(x, y);
        let (status, level, adjective) = error_level(delta);
        let adjective = if adjective.is_empty() { "OK" } else { adjective };
        highs_log_dev(
            &options.log_options,
            level,
            &format!(
                "SolutionPar:  {adjective:<9} relative difference of {:>9} for {name}\n",
                c_format_g(delta, 4)
            ),
        );
        status
    };
    let integer = |name: &str, x: HighsInt, y: HighsInt| {
        if x == y {
            return HighsDebugStatus::kOk;
        }
        highs_log_dev(
            &options.log_options,
            HighsLogType::kError,
            &format!("SolutionPar:  difference of {} for {name}\n", y.wrapping_sub(x)),
        );
        HighsDebugStatus::kLogicalError
    };
    let mut result = HighsDebugStatus::kOk;
    for check in [
        double("objective_function_value", a.objective_function_value, b.objective_function_value),
        integer("primal_status", a.primal_solution_status, b.primal_solution_status),
        integer("dual_status", a.dual_solution_status, b.dual_solution_status),
        integer(
            "num_primal_infeasibility",
            a.num_primal_infeasibilities,
            b.num_primal_infeasibilities,
        ),
        double(
            "sum_primal_infeasibility",
            a.sum_primal_infeasibilities,
            b.sum_primal_infeasibilities,
        ),
        double("max_primal_infeasibility", a.max_primal_infeasibility, b.max_primal_infeasibility),
        integer("num_dual_infeasibility", a.num_dual_infeasibilities, b.num_dual_infeasibilities),
        double("sum_dual_infeasibility", a.sum_dual_infeasibilities, b.sum_dual_infeasibilities),
        double("max_dual_infeasibility", a.max_dual_infeasibility, b.max_dual_infeasibility),
    ] {
        result = debug_worse_status(check, result);
    }
    result
}

/// Added by api for returnFromOptimizeModel.
pub fn debug_basis_right_size(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &crate::lp_data::h_struct::HighsBasis,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{HighsDebugStatus, HighsLogType, kHighsDebugLevelCheap};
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
    use crate::lp_data::h_const::{HighsDebugStatus, HighsLogType, kHighsDebugLevelCheap};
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
    use crate::lp_data::h_const::{HighsDebugStatus, HighsLogType, kHighsDebugLevelCheap};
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
