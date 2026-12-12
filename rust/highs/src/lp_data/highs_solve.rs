//! Port of `highs/lp_data/HighsSolve.cpp`, `highs/lp_data/HighsSolve.h`.

use crate::io::highs_io::{c_format_g, highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_lp_utils::assess_lp;
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::lp_data::highs_options::*;
use crate::lp_data::highs_solution::{
    is_solution_right_size, reset_model_status_and_highs_info, reset_model_status_and_highs_info_parts,
};
use crate::lp_data::highs_solution_debug::debug_highs_lp_solution;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::simplex::h_app::solve_lp_simplex;
use crate::util::highs_int::HighsInt;
use crate::util::highs_solver_select::{select_solver, use_solver_selection, HighsSolverSelect, SolverSelectStrategy};
use crate::util::highs_utils::highs_is_infinity;

/// `solveCatchCall`: the C++ turns a thrown exception into kMemoryLimit or
/// kSolveError. The Rust solvers do not throw, so this calls the solve.
pub fn solve_catch_call(
    _log_options: &HighsLogOptions,
    _solve_string: &str,
    _model_status: &mut HighsModelStatus,
    solve: impl FnOnce() -> HighsStatus,
) -> HighsStatus {
    solve()
}

fn solve_lp_with_selection(solver_object: &mut HighsLpSolverObject, message: &str) -> HighsStatus {
    let options = solver_object.options();
    let lp = solver_object.lp();
    let use_simplex = solver_object.basis().useful
        || (options.solver_select_require_basis && options.run_crossover == kHighsOffString)
        || lp.num_row_ == 0
        || lp.num_nz() == 0;
    let mut selected_solver = if use_simplex {
        HighsSolverSelect::kDualSimplex
    } else {
        select_solver(lp, SolverSelectStrategy::from_highs_int(options.solver_select_strategy))
    };
    if selected_solver == HighsSolverSelect::kHipo && !hipo_available() {
        selected_solver = HighsSolverSelect::kIpx;
    }
    let selected_ipm = selected_solver != HighsSolverSelect::kDualSimplex;
    // Restored on every return, as the C++ RestoreOptions destructor does
    let save_hipo_stop_if_no_memory = options.hipo_stop_if_no_memory;
    options.hipo_stop_if_no_memory = true;
    let solve_with = |solver_object: &mut HighsLpSolverObject, solver: &str| {
        solver_object.options().solver = solver.to_string();
        solve_lp(solver_object, message)
    };
    let selected_solver_string = match selected_solver {
        HighsSolverSelect::kIpx => kIpxString,
        HighsSolverSelect::kHipo => kHipoString,
        _ => kSimplexString,
    };
    if !use_simplex {
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "Solver selection (strategy {}) chose \"{}\"\n",
                options.solver_select_strategy, selected_solver_string
            ),
        );
    }
    let simplex_iteration_count = solver_object.highs_info().simplex_iteration_count;
    let mut status = solve_with(solver_object, selected_solver_string);
    if selected_solver == HighsSolverSelect::kHipo && solver_object.model_status_ == HighsModelStatus::kMemoryLimit {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            "Selected HiPO ran out of memory, so use IPX\n",
        );
        status = solve_with(solver_object, kIpxString);
    }
    let model_status = solver_object.model_status_;
    let undecided = (model_status == HighsModelStatus::kUnboundedOrInfeasible && !options.allow_unbounded_or_infeasible)
        || model_status == HighsModelStatus::kUnknown;
    let claim_needs_basis = options.solver_select_require_basis
        && (model_status == HighsModelStatus::kOptimal
            || model_status == HighsModelStatus::kInfeasible
            || model_status == HighsModelStatus::kUnbounded
            || model_status == HighsModelStatus::kUnboundedOrInfeasible);
    let optimal_needs_basis = options.run_crossover == kHighsOnString && model_status == HighsModelStatus::kOptimal;
    let solved_without_basis =
        undecided || (!solver_object.basis().valid && (claim_needs_basis || optimal_needs_basis));
    let used_ipm_budget =
        options.solver_select_require_basis && model_status == HighsModelStatus::kIterationLimit;
    let simplex_ran = solver_object.highs_info().simplex_iteration_count > simplex_iteration_count;
    if selected_ipm && !simplex_ran && (status == HighsStatus::kError || solved_without_basis || used_ipm_budget) {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            &format!(
                "Selected IPM ended with model status \"{}\" and {} basis, so use simplex\n",
                util_model_status_to_string(model_status),
                if solver_object.basis().valid { "a" } else { "no" }
            ),
        );
        status = solve_with(solver_object, kSimplexString);
    }
    let options = solver_object.options();
    options.solver = kHighsChooseString.to_string();
    options.hipo_stop_if_no_memory = save_hipo_stop_if_no_memory;
    status
}

/// `solveLp`: single function to solve the (scaled) LP according to
/// options. Uses solver_object.basis_ if it's valid, and the HEkk instance
/// if it has a valid basis
pub fn solve_lp(solver_object: &mut HighsLpSolverObject, message: &str) -> HighsStatus {
    let mut return_status = HighsStatus::kOk;
    let mut call_status;
    let options = solver_object.options();
    let profiling = solver_object.profiling_;

    if options.solver == kHighsChooseString
        && use_solver_selection(options.solver_select_strategy)
        && !options.run_centring
    {
        return solve_lp_with_selection(solver_object, message);
    }

    reset_model_status_and_highs_info(solver_object);
    highs_log_user(&options.log_options, HighsLogType::kInfo, &format!("{}\n", message));
    // Check that the model isn't empty
    if options.highs_debug_level > kHighsDebugLevelMin {
        call_status = assess_lp(solver_object.lp(), options);
        debug_assert!(call_status == HighsStatus::kOk);
        return_status = interpret_call_status(&options.log_options, call_status, return_status, "assessLp");
        if return_status == HighsStatus::kError {
            return return_status;
        }
    }
    // Use IPM if the solver option says so, or if centring is required
    let use_only_ipm = use_ipm(&options.solver) || options.run_centring;
    let use_hipo = use_hipo(options, kSolverString, solver_object.lp(), false);
    let use_ipx = use_only_ipm && !use_hipo;

    let simplex_solve = |solver_object: &mut HighsLpSolverObject| -> HighsStatus {
        let options = solver_object.options();
        let mut return_status = HighsStatus::kOk;
        let mut model_status = solver_object.model_status_;
        let call_status =
            solve_catch_call(&options.log_options, "Simplex", &mut model_status, || solve_lp_simplex(solver_object));
        return_status = interpret_call_status(&options.log_options, call_status, return_status, "solveLpSimplex");
        if return_status == HighsStatus::kError {
            return return_status;
        }
        if !is_solution_right_size(solver_object.lp(), solver_object.solution()) {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                "Inconsistent solution returned from solver\n",
            );
            return_status = HighsStatus::kError;
        }
        return_status
    };

    if solver_object.lp().num_row_ == 0 || solver_object.lp().num_nz() == 0 {
        // Unconstrained LP so solve directly
        call_status = solve_unconstrained_lp(solver_object);
        return_status = interpret_call_status(&options.log_options, call_status, return_status, "solveUnconstrainedLp");
        if return_status == HighsStatus::kError {
            return return_status;
        }
    } else if use_only_ipm || use_pdlp(&options.solver) {
        let mut model_status = solver_object.model_status_;
        if use_only_ipm {
            if use_hipo {
                call_status = solve_catch_call(&options.log_options, "HiPO(LP)", &mut model_status, || {
                    crate::ipm::ipx_wrapper::solve_lp_hipo(solver_object)
                });
                return_status = interpret_call_status(&options.log_options, call_status, return_status, "solveLpHipo");
            } else if use_ipx {
                call_status = solve_catch_call(&options.log_options, "IPX", &mut model_status, || {
                    crate::ipm::ipx_wrapper::solve_lp_ipx(solver_object)
                });
                return_status = interpret_call_status(&options.log_options, call_status, return_status, "solveLpIpx");
            }
        } else {
            // SAFETY: profiling_ is set by the Highs that builds the object
            if !profiling.is_null() {
                unsafe { (*profiling).start(kSubSolverPdlp, false) };
            }
            if options.solver == kPdlpString {
                call_status = solve_catch_call(&options.log_options, "cuPDLP-C", &mut model_status, || {
                    crate::pdlp::cupdlp_wrapper::solve_lp_cupdlp(solver_object)
                });
            } else {
                call_status = solve_catch_call(&options.log_options, "HiPDLP", &mut model_status, || {
                    crate::pdlp::hi_pdlp_wrapper::solve_lp_hi_pdlp(solver_object)
                });
            }
            if !profiling.is_null() {
                unsafe { (*profiling).stop(kSubSolverPdlp) };
            }
            return_status = interpret_call_status(&options.log_options, call_status, return_status, "solveLp-Pdlp");
        }
        if return_status == HighsStatus::kError {
            return return_status;
        }
        // IPM (and PDLP?) should always leave a valid primal solution
        debug_assert!(solver_object.solution().value_valid);
        if use_ipm(&options.solver) || options.run_centring {
            let unwelcome_ipx_status = solver_object.model_status_ == HighsModelStatus::kUnknown
                || (solver_object.model_status_ == HighsModelStatus::kUnboundedOrInfeasible
                    && !options.allow_unbounded_or_infeasible);
            if unwelcome_ipx_status {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Unwelcome IPX status of {}: basis is {}valid; solution is {}valid; run_crossover is \"{}\"\n",
                        util_model_status_to_string(solver_object.model_status_),
                        if solver_object.basis().valid { "" } else { "not " },
                        if solver_object.solution().value_valid { "" } else { "not " },
                        if options.run_centring { kHighsOffString.to_string() } else { options.run_crossover.clone() }
                    ),
                );
                let allow_simplex_cleanup = options.run_crossover != kHighsOffString && !options.run_centring;
                if allow_simplex_cleanup {
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        "IPM solution is imprecise, so clean up with simplex\n",
                    );
                    return_status = simplex_solve(solver_object);
                    if return_status == HighsStatus::kError {
                        return return_status;
                    }
                }
            }
        }
    } else {
        // Use Simplex
        return_status = simplex_solve(solver_object);
        if return_status == HighsStatus::kError {
            return return_status;
        }
    }
    // Analyse the HiGHS (basic) solution
    if debug_highs_lp_solution(message, solver_object) == HighsDebugStatus::kLogicalError {
        return_status = HighsStatus::kError;
    }
    return_status
}

/// `solveUnconstrainedLp(HighsLpSolverObject&)`
pub fn solve_unconstrained_lp(solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    let (options, lp, highs_info, solution, basis) = (
        solver_object.options(),
        solver_object.lp(),
        solver_object.highs_info(),
        solver_object.solution(),
        solver_object.basis(),
    );
    solve_unconstrained_lp_parts(options, lp, &mut solver_object.model_status_, highs_info, solution, basis)
}

/// `solveUnconstrainedLp(options, lp, model_status, highs_info, solution, basis)`
pub fn solve_unconstrained_lp_parts(
    options: &HighsOptions,
    lp: &HighsLp,
    model_status: &mut HighsModelStatus,
    highs_info: &mut HighsInfo,
    solution: &mut HighsSolution,
    basis: &mut HighsBasis,
) -> HighsStatus {
    // Aliase to model status and solution parameters
    reset_model_status_and_highs_info_parts(model_status, highs_info);

    // Check that the LP really is unconstrained!
    debug_assert!(lp.num_row_ == 0 || lp.num_nz() == 0);
    if lp.num_row_ > 0 && lp.num_nz() > 0 {
        return HighsStatus::kError;
    }

    highs_log_user(
        &options.log_options,
        HighsLogType::kInfo,
        &format!("Solving an unconstrained LP with {} columns\n", lp.num_col_),
    );
    let num_col = lp.num_col_ as usize;
    solution.col_value = vec![0.0; num_col];
    solution.col_dual = vec![0.0; num_col];
    basis.col_status = vec![HighsBasisStatus::kNonbasic; num_col];
    // No rows for primal solution, dual solution or basis
    solution.row_value.clear();
    solution.row_dual.clear();
    basis.row_status.clear();

    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let dual_feasibility_tolerance = options.dual_feasibility_tolerance;

    // Initialise the objective value calculation. Done using
    // HighsSolution so offset is vanilla
    let mut objective = lp.offset_;

    highs_info.num_primal_infeasibilities = 0;
    highs_info.max_primal_infeasibility = 0.0;
    highs_info.sum_primal_infeasibilities = 0.0;
    highs_info.num_dual_infeasibilities = 0;
    highs_info.max_dual_infeasibility = 0.0;
    highs_info.sum_dual_infeasibilities = 0.0;

    if lp.num_row_ > 0 {
        // Assign primal, dual and basis status for rows, checking for
        // infeasibility
        for i_row in 0..lp.num_row_ as usize {
            let mut primal_infeasibility = 0.0;
            let lower = lp.row_lower_[i_row];
            let upper = lp.row_upper_[i_row];
            if lower > primal_feasibility_tolerance {
                // Lower bound too large for zero activity
                primal_infeasibility = lower;
            } else if upper < -primal_feasibility_tolerance {
                // Upper bound too small for zero activity
                primal_infeasibility = -upper;
            }
            solution.row_value.push(0.0);
            solution.row_dual.push(0.0);
            basis.row_status.push(HighsBasisStatus::kBasic);
            if primal_infeasibility > primal_feasibility_tolerance {
                highs_info.num_primal_infeasibilities += 1;
            }
            highs_info.sum_primal_infeasibilities += primal_infeasibility;
            highs_info.max_primal_infeasibility = primal_infeasibility.max(highs_info.max_primal_infeasibility);
        }
    }

    let sense = lp.sense_ as HighsInt as f64;
    for i_col in 0..num_col {
        let cost = lp.col_cost_[i_col];
        let dual = sense * cost;
        let lower = lp.col_lower_[i_col];
        let upper = lp.col_upper_[i_col];
        let value;
        let mut primal_infeasibility = 0.0;
        let dual_infeasibility;
        let status;
        if lower > upper {
            // Inconsistent bounds, so set the variable to lower bound,
            // unless it's infinite. Otherwise set the variable to upper
            // bound, unless it's infinite. Otherwise set the variable to
            // zero.
            if highs_is_infinity(lower) {
                // Lower bound of +inf
                if highs_is_infinity(-upper) {
                    // Upper bound of -inf
                    value = 0.0;
                    status = HighsBasisStatus::kZero;
                    primal_infeasibility = kHighsInf;
                    dual_infeasibility = dual.abs();
                } else {
                    // Finite upper bound - since lower exceeds it
                    value = upper;
                    status = HighsBasisStatus::kUpper;
                    primal_infeasibility = lower - value;
                    dual_infeasibility = dual.max(0.0);
                }
            } else {
                // Finite lower bound
                value = lower;
                status = HighsBasisStatus::kLower;
                primal_infeasibility = value - upper;
                dual_infeasibility = (-dual).max(0.0);
            }
        } else if highs_is_infinity(-lower) && highs_is_infinity(upper) {
            // Free column: set to zero and record dual infeasiblility
            value = 0.0;
            status = HighsBasisStatus::kZero;
            dual_infeasibility = dual.abs();
        } else if dual >= dual_feasibility_tolerance {
            // Column with sufficiently positive dual
            if !highs_is_infinity(-lower) {
                // Set to this finite lower bound
                value = lower;
                status = HighsBasisStatus::kLower;
                dual_infeasibility = 0.0;
            } else {
                // Infinite lower bound so set to upper bound and record dual
                // infeasiblility
                value = upper;
                status = HighsBasisStatus::kUpper;
                dual_infeasibility = dual;
            }
        } else if dual <= -dual_feasibility_tolerance {
            // Column with sufficiently negative dual
            if !highs_is_infinity(upper) {
                // Set to this finite upper bound
                value = upper;
                status = HighsBasisStatus::kUpper;
                dual_infeasibility = 0.0;
            } else {
                // Infinite upper bound so set to lower bound and record dual
                // infeasiblility
                value = lower;
                status = HighsBasisStatus::kLower;
                dual_infeasibility = -dual;
            }
        } else {
            // Column with sufficiently small dual: set to lower bound (if
            // finite) otherwise upper bound
            if highs_is_infinity(-lower) {
                value = upper;
                status = HighsBasisStatus::kUpper;
            } else {
                value = lower;
                status = HighsBasisStatus::kLower;
            }
            dual_infeasibility = dual.abs();
        }
        debug_assert!(status != HighsBasisStatus::kNonbasic);
        debug_assert!(dual_infeasibility >= 0.0);
        solution.col_value[i_col] = value;
        solution.col_dual[i_col] = sense * dual;
        basis.col_status[i_col] = status;
        objective += value * cost;
        if primal_infeasibility > primal_feasibility_tolerance {
            highs_info.num_primal_infeasibilities += 1;
        }
        highs_info.sum_primal_infeasibilities += primal_infeasibility;
        highs_info.max_primal_infeasibility = primal_infeasibility.max(highs_info.max_primal_infeasibility);
        if dual_infeasibility > dual_feasibility_tolerance {
            highs_info.num_dual_infeasibilities += 1;
        }
        highs_info.sum_dual_infeasibilities += dual_infeasibility;
        highs_info.max_dual_infeasibility = dual_infeasibility.max(highs_info.max_dual_infeasibility);
    }
    highs_info.objective_function_value = objective;
    solution.value_valid = true;
    solution.dual_valid = true;
    basis.valid = true;
    basis.useful = true;
    highs_info.basis_validity = kBasisValidityValid;
    crate::simplex::h_simplex::set_solution_status(highs_info);
    if highs_info.num_primal_infeasibilities != 0 {
        // Primal infeasible
        *model_status = HighsModelStatus::kInfeasible;
    } else if highs_info.num_dual_infeasibilities != 0 {
        // Dual infeasible => primal unbounded for unconstrained LP
        *model_status = HighsModelStatus::kUnbounded;
    } else {
        *model_status = HighsModelStatus::kOptimal;
    }
    HighsStatus::kOk
}

/// `useHipo`
pub fn use_hipo(options: &HighsOptions, specific_solver_option: &str, _lp: &HighsLp, _logging: bool) -> bool {
    // specific_solver_option wll be "solver", "mip_lp_solver" or
    // "mip_ipm_solver" according to context
    debug_assert!(
        specific_solver_option == kSolverString
            || specific_solver_option == kMipLpSolverString
            || specific_solver_option == kMipIpmSolverString
    );
    let specific_solver_option_value: &str = if specific_solver_option == kSolverString {
        &options.solver
    } else if specific_solver_option == kMipLpSolverString {
        &options.mip_lp_solver
    } else {
        &options.mip_ipm_solver
    };
    // In the MIP solver there are situations where IPM must be used
    let force_ipm = specific_solver_option == kMipIpmSolverString;
    let mut use_hipo = false;
    if specific_solver_option_value == kIpxString {
        use_hipo = false;
    } else if specific_solver_option_value == kIpmString || specific_solver_option_value == kHipoString || force_ipm {
        use_hipo = hipo_available();
    }
    if options.run_centring {
        use_hipo = false;
    }
    use_hipo
}


/// Assuming that any user scaling in user_scale_data has been applied,
/// determine the model coefficient ranges, assess it for values
/// outside the [small, large] range, and give appropriate scaling
/// recommendations
pub fn assess_excessive_objective_bound_scaling(
    options: &HighsOptions,
    model: &crate::model::highs_model::HighsModel,
    user_scale_data: &mut crate::lp_data::h_struct::HighsUserScaleData,
) {
    use crate::lp_data::highs_solution::{fe, get_effective_costs, CppMinMax};
    let log_options = &options.log_options;
    let lp = &model.lp_;
    if lp.num_col_ == 0 || lp.num_row_ == 0 {
        return;
    }
    let effective_cost = get_effective_costs(lp, options);
    let user_cost_or_bound_scale = user_scale_data.user_objective_scale != 0 || user_scale_data.user_bound_scale != 0;
    let small_objective_coefficient = kExcessivelySmallObjectiveCoefficient;
    let large_objective_coefficient = kExcessivelyLargeObjectiveCoefficient;
    let small_bound = kExcessivelySmallBoundValue;
    let large_bound = kExcessivelyLargeBoundValue;
    let large_integer_bound = kExcessivelyLargeIntegerBoundValue;
    let mut message = String::new();
    if user_cost_or_bound_scale {
        if user_scale_data.user_objective_scale != 0 {
            message += &format!(" user_objective_scale option value of {}", user_scale_data.user_objective_scale);
        }
        if user_scale_data.user_bound_scale != 0 {
            if user_scale_data.user_objective_scale != 0 {
                message += " and";
            }
            message += &format!(" user_bound_scale option value of {}", user_scale_data.user_bound_scale);
        }
        highs_log_user(log_options, HighsLogType::kInfo, &format!("Assessing costs and bounds after applying{}\n", message));
    }
    // Assessing a finite nonzero
    let assess = |value: f64, min_value: &mut f64, max_value: &mut f64| {
        let abs_value = value.abs();
        if abs_value > 0.0 && abs_value < kHighsInf {
            *min_value = abs_value.min_cpp(*min_value);
            *max_value = abs_value.max_cpp(*max_value);
        }
    };
    let mut min_continuous_col_cost = kHighsInf;
    let mut min_noncontinuous_col_cost = kHighsInf;
    let mut max_continuous_col_cost = -kHighsInf;
    let mut max_noncontinuous_col_cost = -kHighsInf;
    let mut min_effective_continuous_col_cost = kHighsInf;
    let mut min_effective_noncontinuous_col_cost = kHighsInf;
    let mut max_effective_continuous_col_cost = -kHighsInf;
    let mut max_effective_noncontinuous_col_cost = -kHighsInf;
    let mut min_continuous_col_bound = kHighsInf;
    let mut min_noncontinuous_col_bound = kHighsInf;
    let mut max_continuous_col_bound = -kHighsInf;
    let mut max_noncontinuous_col_bound = -kHighsInf;
    let is_mip = !lp.integrality_.is_empty();
    let mut num_continuous_variable: HighsInt = 0;
    let mut num_noncontinuous_variable: HighsInt = 0;
    for i_col in 0..lp.num_col_ as usize {
        if is_mip && lp.integrality_[i_col] != HighsVarType::kContinuous {
            assess(lp.col_cost_[i_col], &mut min_noncontinuous_col_cost, &mut max_noncontinuous_col_cost);
            assess(effective_cost[i_col], &mut min_effective_noncontinuous_col_cost, &mut max_effective_noncontinuous_col_cost);
            assess(lp.col_lower_[i_col], &mut min_noncontinuous_col_bound, &mut max_noncontinuous_col_bound);
            assess(lp.col_upper_[i_col], &mut min_noncontinuous_col_bound, &mut max_noncontinuous_col_bound);
            num_noncontinuous_variable += 1;
        } else {
            assess(lp.col_cost_[i_col], &mut min_continuous_col_cost, &mut max_continuous_col_cost);
            assess(effective_cost[i_col], &mut min_effective_continuous_col_cost, &mut max_effective_continuous_col_cost);
            assess(lp.col_lower_[i_col], &mut min_continuous_col_bound, &mut max_continuous_col_bound);
            assess(lp.col_upper_[i_col], &mut min_continuous_col_bound, &mut max_continuous_col_bound);
            num_continuous_variable += 1;
        }
    }
    let mut min_col_cost = min_continuous_col_cost.min_cpp(min_noncontinuous_col_cost);
    let mut max_col_cost = max_continuous_col_cost.max_cpp(max_noncontinuous_col_cost);
    let mut min_effective_col_cost = min_effective_continuous_col_cost.min_cpp(min_effective_noncontinuous_col_cost);
    let mut max_effective_col_cost = max_effective_continuous_col_cost.max_cpp(max_effective_noncontinuous_col_cost);

    let mut min_matrix_value = kHighsInf;
    let mut max_matrix_value = -kHighsInf;
    let num_matrix_nz = lp.num_nz();
    for i_el in 0..num_matrix_nz as usize {
        assess(lp.a_matrix_.value_[i_el], &mut min_matrix_value, &mut max_matrix_value);
    }
    let mut min_row_bound = kHighsInf;
    let mut max_row_bound = -kHighsInf;
    for i_row in 0..lp.num_row_ as usize {
        assess(lp.row_lower_[i_row], &mut min_row_bound, &mut max_row_bound);
        assess(lp.row_upper_[i_row], &mut min_row_bound, &mut max_row_bound);
    }
    let mut min_continuous_hessian_value = kHighsInf;
    let mut max_continuous_hessian_value = -kHighsInf;
    let num_hessian_nz = model.hessian_.num_nz();
    for i_el in 0..num_hessian_nz as usize {
        assess(model.hessian_.value_[i_el], &mut min_continuous_hessian_value, &mut max_continuous_hessian_value);
    }
    let mut min_scalable_bound = min_continuous_col_bound.min_cpp(min_row_bound);
    let mut max_scalable_bound = max_continuous_col_bound.max_cpp(max_row_bound);
    if min_scalable_bound == kHighsInf {
        min_scalable_bound = 0.0;
    }
    if max_scalable_bound == -kHighsInf {
        max_scalable_bound = 0.0;
    }
    let _ = min_scalable_bound;
    if min_col_cost == kHighsInf {
        min_col_cost = 0.0;
    }
    if max_col_cost == -kHighsInf {
        max_col_cost = 0.0;
    }
    if min_effective_col_cost == kHighsInf {
        min_effective_col_cost = 0.0;
    }
    if max_effective_col_cost == -kHighsInf {
        max_effective_col_cost = 0.0;
    }
    if min_continuous_col_bound == kHighsInf {
        min_continuous_col_bound = 0.0;
    }
    if max_continuous_col_bound == -kHighsInf {
        max_continuous_col_bound = 0.0;
    }
    if min_noncontinuous_col_bound == kHighsInf {
        min_noncontinuous_col_bound = 0.0;
    }
    if max_noncontinuous_col_bound == -kHighsInf {
        max_noncontinuous_col_bound = 0.0;
    }
    if min_row_bound == kHighsInf {
        min_row_bound = 0.0;
    }
    if max_row_bound == -kHighsInf {
        max_row_bound = 0.0;
    }
    let mut min_hessian_value = min_continuous_hessian_value;
    let mut max_hessian_value = max_continuous_hessian_value;
    if min_hessian_value == kHighsInf {
        min_hessian_value = 0.0;
    }
    if max_hessian_value == -kHighsInf {
        max_hessian_value = 0.0;
    }
    let range = |a: f64, b: f64| format!("[{}, {}]", fe(a, 5, 0), fe(b, 5, 0));
    // Report on the coefficient ranges
    highs_log_user(log_options, HighsLogType::kInfo, "Coefficient ranges:\n");
    if num_matrix_nz != 0 {
        highs_log_user(log_options, HighsLogType::kInfo, &format!("  Matrix  {}\n", range(min_matrix_value, max_matrix_value)));
    }
    if lp.num_col_ != 0 {
        highs_log_user(log_options, HighsLogType::kInfo, &format!("  Cost    {}\n", range(min_col_cost, max_col_cost)));
        if min_effective_col_cost != min_col_cost || max_effective_col_cost != max_col_cost {
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!("  Cost    {} (effective)\n", range(min_effective_col_cost, max_effective_col_cost)),
            );
        }
        if num_hessian_nz != 0 {
            highs_log_user(log_options, HighsLogType::kInfo, &format!("  Hessian {}\n", range(min_hessian_value, max_hessian_value)));
        }
        if num_continuous_variable != 0 {
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "  Bound   {}{}\n",
                    range(min_continuous_col_bound, max_continuous_col_bound),
                    if num_noncontinuous_variable > 0 { " (continuous)" } else { "" }
                ),
            );
        }
        if num_noncontinuous_variable != 0 {
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "  Bound   {}{}\n",
                    range(min_noncontinuous_col_bound, max_noncontinuous_col_bound),
                    if num_continuous_variable > 0 { " (non-continuous)" } else { "" }
                ),
            );
        }
    }
    if lp.num_row_ != 0 {
        highs_log_user(log_options, HighsLogType::kInfo, &format!("  RHS     {}\n", range(min_row_bound, max_row_bound)));
    }
    debug_assert!(max_col_cost >= 0.0);
    debug_assert!(max_continuous_col_bound >= 0.0);
    debug_assert!(max_noncontinuous_col_bound >= 0.0);
    debug_assert!(max_row_bound >= 0.0);

    let problem = if user_cost_or_bound_scale { "User-scaled problem" } else { "Problem" };
    let warn = |text: String| highs_log_user(log_options, HighsLogType::kWarning, &text);

    if 0.0 < min_col_cost
        && min_col_cost < small_objective_coefficient
        && 0.0 < min_effective_col_cost
        && min_effective_col_cost < small_objective_coefficient
    {
        warn(format!("{} has some excessively small costs\n", problem));
    }
    if max_col_cost > large_objective_coefficient && max_effective_col_cost > large_objective_coefficient {
        warn(format!("{} has some excessively large costs\n", problem));
    }
    if 0.0 < min_effective_col_cost && min_effective_col_cost != min_col_cost && min_effective_col_cost < small_objective_coefficient {
        warn(format!("{} has some excessively small effective costs\n", problem));
    }
    if max_effective_col_cost != max_col_cost && max_effective_col_cost > large_objective_coefficient {
        warn(format!("{} has some excessively large effective costs\n", problem));
    }
    if 0.0 < min_hessian_value && min_hessian_value < small_objective_coefficient {
        warn(format!("{} has some excessively small Hessian values\n", problem));
    }
    if max_hessian_value > large_objective_coefficient {
        warn(format!("{} has some excessively large Hessian values\n", problem));
    }
    let on_cont = if is_mip { " continuous" } else { "" };
    if 0.0 < min_continuous_col_bound && min_continuous_col_bound < small_bound {
        warn(format!("{} has some excessively small bounds on{} variables\n", problem, on_cont));
    }
    if max_continuous_col_bound > large_bound {
        warn(format!("{} has some excessively large bounds on{} variables\n", problem, on_cont));
    }
    if 0.0 < min_noncontinuous_col_bound && min_noncontinuous_col_bound < small_bound {
        warn(format!("{} has some excessively small bounds on non-continuous variables\n", problem));
    }
    if max_noncontinuous_col_bound > large_integer_bound {
        warn(format!("{} has some excessively large bounds on non-continuous variables\n", problem));
    }
    if 0.0 < min_row_bound && min_row_bound < small_bound {
        warn(format!("{} has some excessively small bounds on constraints\n", problem));
    }
    if max_row_bound > large_bound {
        warn(format!("{} has some excessively large bounds on constraints\n", problem));
    }

    // Recommended user scaling values
    let suggest_scaling = |_min_value: f64, max_value: f64, small_value: f64, large_value: f64| -> f64 {
        let mut ratio = 1.0;
        if max_value > large_value {
            ratio = large_value / max_value;
        } else if 0.0 < max_value && max_value < small_value {
            ratio = small_value / max_value;
        }
        debug_assert!(ratio != 0.0);
        ratio
    };
    // Outward rounding of log
    let outer_rounded_log = |value: f64, base: HighsInt| -> HighsInt {
        debug_assert!(value > 0.0);
        debug_assert!(base == 2 || base == 10);
        if base == 2 {
            (if value < 1.0 { value.log2().floor() } else { value.log2().ceil() }) as HighsInt
        } else {
            (if value < 1.0 { value.log10().floor() } else { value.log10().ceil() }) as HighsInt
        }
    };
    let suggested_bound_scaling = suggest_scaling(min_scalable_bound, max_scalable_bound, small_bound, large_bound);
    let dl_user_bound_scale = outer_rounded_log(suggested_bound_scaling, 2);
    user_scale_data.suggested_user_bound_scale = user_scale_data.user_bound_scale + dl_user_bound_scale;
    let suggested_bound_scale_order_of_magnitude = outer_rounded_log(suggested_bound_scaling, 10);
    let suggested_user_bound_scale_value = 2.0f64.powf(user_scale_data.suggested_user_bound_scale as f64);
    min_effective_noncontinuous_col_cost *= suggested_user_bound_scale_value;
    max_effective_noncontinuous_col_cost *= suggested_user_bound_scale_value;
    min_hessian_value /= suggested_user_bound_scale_value;
    max_hessian_value /= suggested_user_bound_scale_value;
    let _ = min_hessian_value;

    min_effective_col_cost = min_effective_continuous_col_cost.min_cpp(min_effective_noncontinuous_col_cost);
    max_effective_col_cost = max_effective_continuous_col_cost.max_cpp(max_effective_noncontinuous_col_cost);
    let mut min_objective_coefficient = min_effective_col_cost.min_cpp(min_continuous_hessian_value);
    let mut max_objective_coefficient = max_effective_col_cost.max_cpp(max_continuous_hessian_value);
    if min_objective_coefficient == kHighsInf {
        min_objective_coefficient = 0.0;
    }
    if max_objective_coefficient == -kHighsInf {
        max_objective_coefficient = 0.0;
    }
    let suggested_objective_scaling = suggest_scaling(
        min_objective_coefficient,
        max_objective_coefficient,
        small_objective_coefficient,
        large_objective_coefficient,
    );
    let dl_user_objective_scale = outer_rounded_log(suggested_objective_scaling, 2);
    user_scale_data.suggested_user_objective_scale = user_scale_data.user_objective_scale + dl_user_objective_scale;
    let suggested_objective_scale_order_of_magnitude = outer_rounded_log(suggested_objective_scaling, 10);

    let mut warning_issued = false;
    let mut order_of_magnitude_message =
        suggested_objective_scale_order_of_magnitude != 0 && user_scale_data.user_objective_scale == 0;
    message.clear();
    if order_of_magnitude_message {
        message += &format!("   Consider scaling the objective by 1e{:+}", suggested_objective_scale_order_of_magnitude);
    }
    if dl_user_objective_scale != 0 {
        message += if !order_of_magnitude_message { "   Consider" } else { ", or" };
        message += &format!(" setting the user_objective_scale option to {}", user_scale_data.suggested_user_objective_scale);
    }
    if order_of_magnitude_message || dl_user_objective_scale != 0 {
        warn(format!("{}\n", message));
        warning_issued = true;
    }

    message.clear();
    order_of_magnitude_message = suggested_bound_scale_order_of_magnitude != 0 && user_scale_data.user_bound_scale == 0;
    if order_of_magnitude_message {
        message += &format!("   Consider scaling the    bounds by 1e{:+}", suggested_bound_scale_order_of_magnitude);
    }
    if dl_user_bound_scale != 0 {
        message += if !order_of_magnitude_message { "   Consider" } else { ", or" };
        message += &format!(" setting the user_bound_scale option to {}", user_scale_data.suggested_user_bound_scale);
    }
    if order_of_magnitude_message || dl_user_bound_scale != 0 {
        warn(format!("{}\n", message));
        warning_issued = true;
    }

    // Assess the relationship between extreme objective/bound values and
    // feasibility tolerances
    let use_mip_feasibility_tolerances = model.is_mip() && !options.solve_relaxation;
    let use_primal_feasibility_tolerance = if use_mip_feasibility_tolerances {
        options.get_mip_primal_feasibility_tolerance()
    } else {
        options.primal_feasibility_tolerance
    };
    let use_dual_feasibility_tolerance = if use_mip_feasibility_tolerances {
        options.get_mip_dual_feasibility_tolerance()
    } else {
        options.dual_feasibility_tolerance
    };
    let max_objective = max_effective_col_cost.max_cpp(max_hessian_value);
    let max_bound = max_continuous_col_bound.max_cpp(max_noncontinuous_col_bound.max_cpp(max_row_bound));
    let primal_ratio = max_bound / use_primal_feasibility_tolerance;
    let dual_ratio = max_objective / use_dual_feasibility_tolerance;
    let primal_fragile = primal_ratio > 1e-1 / kHighsMacheps;
    let dual_fragile = dual_ratio > 1e-1 / kHighsMacheps;
    let numerically_fragile = primal_fragile || dual_fragile;
    if numerically_fragile {
        let blanks = " ".repeat(problem.len());
        if primal_fragile {
            warn(format!(
                "{} has excessively large ratio ({}) between max variable or constraint bound ({}) and primal feasibility tolerance ({})\n",
                problem,
                c_format_g(primal_ratio, 1),
                c_format_g(max_bound, 1),
                c_format_g(use_primal_feasibility_tolerance, 1)
            ));
        }
        if dual_fragile {
            warn(format!(
                "{} has excessively large ratio ({}) between max objective coefficient ({}) and dual feasibility tolerance ({})\n",
                if primal_fragile { blanks.as_str() } else { problem },
                c_format_g(dual_ratio, 1),
                c_format_g(max_objective, 1),
                c_format_g(use_dual_feasibility_tolerance, 1)
            ));
        }
        warn("   Improve scaling and/or increase tolerance\n".to_string());
        warning_issued = true;
    }
    if warning_issued {
        warn(format!(
            "{} is badly scaled, {}which may compromise the speed, accuracy and reliability of solvers in HiGHS\n",
            problem,
            if numerically_fragile { "particularly relative to tolerances, " } else { "" }
        ));
    }
}

pub fn solve_qp(
    solver_object: &mut crate::lp_data::highs_qp_solver_object::HighsQpSolverObject,
    _message: &str,
) -> HighsStatus {
    use crate::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
    // SAFETY: Highs owns the model and options throughout this synchronous solve.
    let model = unsafe { &mut *solver_object.model_ };
    let options = unsafe { &*solver_object.options_ };
    debug_assert!(model.lp_.a_matrix_.is_colwise());
    let hessian = &mut model.hessian_;
    let dim = if hessian.dim_ > 0 {
        debug_assert!(hessian.format_ == HessianFormat::kTriangular && !hessian.is_oracle());
        hessian.dim_
    } else {
        debug_assert!(hessian.is_oracle() && hessian.oracle_.is_valid());
        hessian.oracle_.dim_
    };
    if dim != model.lp_.num_col_ {
        crate::io::highs_io::highs_log_dev(&options.log_options, HighsLogType::kError,
            &format!("Hessian dimension = {dim} is incompatible with matrix dimension = {}\n", model.lp_.num_col_));
        solver_object.model_status_ = HighsModelStatus::kModelError;
        // SAFETY: the solution is a distinct Highs member, as above.
        let solution = unsafe { &mut *solver_object.solution_ };
        solution.value_valid = false;
        solution.dual_valid = false;
        return HighsStatus::kError;
    }
    let hipo = (options.solver == kHipoString || options.solver == kIpmString)
        && HighsExternalApi::is_available::<highs_extras::hipo>();
    let oracle_call = if hipo && hessian.is_oracle() {
        hessian.form_from_oracle();
        hessian.oracle_.call_.take()
    } else {
        None
    };
    let (clock, name) = if hipo { (kSubSolverHipo, "HiPO(QP)") } else { (kSubSolverQpAsm, "active set QP solver") };
    let profiling = solver_object.profiling_;
    let log_options = options.log_options.clone();
    let mut model_status = solver_object.model_status_;
    // SAFETY: the calling Highs keeps its profiling object alive until solve_qp returns.
    if !profiling.is_null() {
        unsafe { (*profiling).start(clock, false) };
    }
    let status = solve_catch_call(&log_options, name, &mut model_status, || {
        if hipo {
            crate::ipm::ipx_wrapper::solve_qp_hipo(solver_object)
        } else {
            crate::qpsolver::qp_asm_wrapper::solve_qp_asm(solver_object)
        }
    });
    if !profiling.is_null() {
        unsafe { (*profiling).stop(clock) };
    }
    // SAFETY: reborrow the disjoint Highs members after the solver released them.
    let model = unsafe { &mut *solver_object.model_ };
    if hipo {
        model.hessian_.oracle_.call_ = oracle_call;
    }
    if status == HighsStatus::kError {
        return status;
    }
    let options = unsafe { &*solver_object.options_ };
    let solution = unsafe { &*solver_object.solution_ };
    let info = unsafe { &mut *solver_object.highs_info_ };
    info.objective_function_value = model.objective_value(&solution.col_value);
    crate::lp_data::highs_solution::get_qp_kkt_failures(options, model, solution, info);
    info.valid = true;
    if solver_object.model_status_ == HighsModelStatus::kOptimal {
        return check_optimality("QP", options, info, &mut solver_object.model_status_);
    }
    status
}

pub fn check_optimality(
    solver_type: &str,
    options: &HighsOptions,
    info: &HighsInfo,
    model_status: &mut HighsModelStatus,
) -> HighsStatus {
    debug_assert!(*model_status == HighsModelStatus::kOptimal);
    let g = |v: f64| c_format_g(v, 6);
    if info.num_primal_infeasibilities == 0 && info.num_dual_infeasibilities <= 0 {
        if info.num_semi_infeasibilities > 0 {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "{} solver claims optimality, but with num/max/sum {}/{}/{} semi-variable infeasibilities: consider solving with smaller mip_feasibility_tolerance\n",
                    solver_type,
                    info.num_semi_infeasibilities,
                    g(info.max_semi_infeasibility),
                    g(info.sum_semi_infeasibilities)
                ),
            );
            *model_status = HighsModelStatus::kSolveError;
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!("Setting model status to {}\n", util_model_status_to_string(*model_status)),
            );
            return HighsStatus::kError;
        }
        return HighsStatus::kOk;
    }
    *model_status = HighsModelStatus::kSolveError;
    let mut ss = format!(
        "{} solver claims optimality, but with num/max/sum primal({}/{}/{})",
        solver_type,
        info.num_primal_infeasibilities,
        g(info.max_primal_infeasibility),
        g(info.sum_primal_infeasibilities)
    );
    if info.num_dual_infeasibilities > 0 {
        ss += &format!(
            "and dual({}/{}/{})",
            info.num_dual_infeasibilities,
            g(info.max_dual_infeasibility),
            g(info.sum_dual_infeasibilities)
        );
    }
    ss += " infeasibilities\n";
    highs_log_user(&options.log_options, HighsLogType::kError, &ss);
    highs_log_user(
        &options.log_options,
        HighsLogType::kError,
        &format!("Setting model status to {}\n", util_model_status_to_string(*model_status)),
    );
    HighsStatus::kError
}

pub fn solve_mip(
    solver_object: &mut crate::lp_data::highs_mip_solver_object::HighsMipSolverObject,
    _message: &str,
) -> HighsStatus {
    use crate::mip::highs_mip_solver::HighsMipSolver;
    // SAFETY: see HighsMipSolverObject
    let lp = unsafe { &mut *solver_object.lp_ };
    let solution = unsafe { &mut *solver_object.solution_ };
    let saved_objective_and_solution = unsafe { &mut *solver_object.saved_objective_and_solution_ };
    let info = unsafe { &mut *solver_object.highs_info_ };
    let callback = unsafe { &mut *solver_object.callback_ };
    let options = unsafe { &mut *solver_object.options_ };
    let profiling = solver_object.profiling_;

    debug_assert!(lp.a_matrix_.format_ != crate::lp_data::h_const::MatrixFormat::kRowwise);
    let has_semi_variables = lp.has_semi_variables();
    let use_lp = if has_semi_variables {
        // Replace any semi-variables by a continuous/integer variable and
        // a (temporary) binary
        Some(crate::lp_data::highs_lp_utils::without_semi_variables(
            lp,
            solution,
            options.primal_feasibility_tolerance,
        ))
    } else {
        None
    };
    // The C++ resets objective_bound in a HighsUndoStack for the MIP solve
    let saved_objective_bound = options.objective_bound;
    let mut objective_bound_changed = false;
    if options.objective_bound < kHighsInf {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            "The objective_bound option is for the dual simplex solver, and is currently interpreted incorrectly in the MIP solver\n",
        );
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            &format!(
                "Resetting the objective_bound value of {} to the default of {} for the duration of the MIP solve\n",
                c_format_g(options.objective_bound, 6),
                c_format_g(kHighsInf, 6)
            ),
        );
        options.objective_bound = kHighsInf;
        objective_bound_changed = true;
    }
    let (solver_modelstatus, solver_solution_objective, solver_solution, solver_saved, node_count, dual_bound, gap,
        primal_dual_integral, total_lp_iterations, row_violation, bound_violation, integrality_violation) = {
        let mip: &HighsLp = match &use_lp {
            Some(l) => l,
            None => lp,
        };
        let mut solver = HighsMipSolver::new(callback, options, mip, solution, false, 0);
        if !profiling.is_null() {
            solver.set_profiling(profiling);
            // SAFETY: profiling is the caller's, alive for the solve
            unsafe { (*profiling).start(crate::lp_data::h_const::kSubSolverMip, false) };
        }
        let mut modelstatus = solver.modelstatus_;
        solve_catch_call(&options.log_options, "MIP solver", &mut modelstatus, || {
            solver.run();
            HighsStatus::kOk
        });
        if !profiling.is_null() {
            unsafe { (*profiling).stop(crate::lp_data::h_const::kSubSolverMip) };
        }
        (
            solver.modelstatus_,
            solver.solution_objective_,
            std::mem::take(&mut solver.solution_),
            std::mem::take(&mut solver.saved_objective_and_solution_),
            solver.node_count_,
            solver.dual_bound_,
            solver.gap_,
            solver.primal_dual_integral_,
            solver.total_lp_iterations_,
            solver.row_violation_,
            solver.bound_violation_,
            solver.integrality_violation_,
        )
    };
    if objective_bound_changed {
        options.objective_bound = saved_objective_bound;
    }
    let mut return_status = crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(solver_modelstatus);
    let mut model_status = solver_modelstatus;
    if solver_solution_objective != kHighsInf {
        solution.col_value = solver_solution;
        *saved_objective_and_solution = solver_saved;
        lp.a_matrix_.product_quad(&mut solution.row_value, &solution.col_value, 0);
        solution.value_valid = true;
    } else {
        solution.clear();
    }
    // Check that no modified upper bounds for semi-variables are active
    if solution.value_valid
        && crate::lp_data::highs_lp_utils::active_modified_upper_bounds(options, lp, &solution.col_value)
    {
        solution.value_valid = false;
        model_status = HighsModelStatus::kSolveError;
        return_status = HighsStatus::kError;
    }
    debug_assert!(!solution.dual_valid);
    let basis = HighsBasis::default();
    info.objective_function_value = solver_solution_objective;
    // Judge primal feasibility according to mip_feasibility_tolerance
    let saved_primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    options.primal_feasibility_tolerance = options.get_mip_primal_feasibility_tolerance();
    crate::lp_data::highs_solution::get_lp_kkt_failures(options, lp, solution, &basis, info, None, false);
    options.primal_feasibility_tolerance = saved_primal_feasibility_tolerance;
    info.mip_node_count = node_count;
    info.mip_dual_bound = dual_bound;
    info.mip_gap = gap;
    info.primal_dual_integral = primal_dual_integral;
    info.simplex_iteration_count =
        if total_lp_iterations > kHighsIInf as i64 { -1 } else { total_lp_iterations as HighsInt };
    info.valid = true;
    if model_status == HighsModelStatus::kOptimal {
        return_status = check_optimality("MIP", options, info, &mut model_status);
    }
    if solver_solution_objective != kHighsInf {
        let mip_max_bound_violation = if row_violation < bound_violation { bound_violation } else { row_violation };
        let delta_max_bound_violation = (mip_max_bound_violation - info.max_primal_infeasibility).abs();
        if delta_max_bound_violation > 1e-12 {
            crate::io::highs_io::highs_log_dev(
                &options.log_options,
                HighsLogType::kWarning,
                &format!(
                    "Inconsistent max bound violation: MIP solver ({:>10}); LP ({:>10}); Difference of {:>10}\n",
                    c_format_g(mip_max_bound_violation, 4),
                    c_format_g(info.max_primal_infeasibility, 4),
                    c_format_g(delta_max_bound_violation, 4)
                ),
            );
        }
        info.max_integrality_violation = integrality_violation;
        if info.max_integrality_violation > options.mip_feasibility_tolerance {
            info.primal_solution_status = kSolutionStatusInfeasible;
        }
    }
    solver_object.model_status_ = model_status;
    return_status
}
