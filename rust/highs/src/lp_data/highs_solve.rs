//! Port of `highs/lp_data/HighsSolve.cpp`, `highs/lp_data/HighsSolve.h`.

use crate::io::highs_io::{highs_log_user, HighsLogOptions};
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

