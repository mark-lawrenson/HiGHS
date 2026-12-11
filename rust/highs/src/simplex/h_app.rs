//! Port of `highs/simplex/HApp.h`.
//!
//! The C++ `HighsUndoStack` restores three values on leaving the unscaled
//! solve; here they are saved in locals and restored at the same point.

use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_lp_utils::{consider_scaling, unscale_solution};
use crate::lp_data::highs_model_utils::{highs_status_from_highs_model_status, util_model_status_to_string};
use crate::lp_data::highs_solution::{form_simplex_lp_basis_and_factor, refine_basis, reset_model_status_and_highs_info};
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::h_simplex::{get_unscaled_infeasibilities, set_solution_status};
use crate::simplex::simplex_const::*;
use crate::util::highs_int::HighsInt;

pub fn return_from_solve_lp_simplex(
    solver_object: &mut HighsLpSolverObject,
    mut return_status: HighsStatus,
) -> HighsStatus {
    let options = solver_object.options();
    let ekk_instance = solver_object.ekk_instance();
    let incumbent_lp = solver_object.lp();
    solver_object.highs_info().simplex_iteration_count = ekk_instance.iteration_count_;
    if !solver_object.profiling_.is_null() {
        // SAFETY: profiling_ points at the profiling of the Highs that built
        // solver_object, which outlives it.
        let profiling = unsafe { &mut *solver_object.profiling_ };
        if profiling.sub_solver_ {
            let mut profiling_clock: HighsInt = -1;
            let thread_record = profiling.get_highs_profiling_record(kChooseRecord);
            let start_time = &thread_record.start_time;
            if start_time[kSubSolverDuSimplexBasis as usize].is_sign_negative() {
                profiling_clock = kSubSolverDuSimplexBasis;
            }
            if start_time[kSubSolverDuSimplexNoBasis as usize].is_sign_negative() {
                profiling_clock = kSubSolverDuSimplexNoBasis;
            }
            if start_time[kSubSolverPrSimplexBasis as usize].is_sign_negative() {
                profiling_clock = kSubSolverPrSimplexBasis;
            }
            if start_time[kSubSolverPrSimplexNoBasis as usize].is_sign_negative() {
                profiling_clock = kSubSolverPrSimplexNoBasis;
            }
            profiling.stop(profiling_clock);
        }
    }
    debug_assert!(!incumbent_lp.is_moved_);
    debug_assert!(!incumbent_lp.is_scaled_);
    if return_status == HighsStatus::kError {
        ekk_instance.clear();
        return return_status;
    }
    debug_assert!(ekk_instance.status_.has_invert);
    debug_assert!(ekk_instance.status_.has_nla);
    ekk_instance.set_nla_pointers_for_lp_and_scale(incumbent_lp);
    debug_assert!(ekk_instance.debug_nla_scaling_ok(incumbent_lp));
    let alt_debug_level: HighsInt = -1;
    if ekk_instance.debug_nla_check_invert("HApp: returnFromSolveLpSimplex", alt_debug_level)
        == HighsDebugStatus::kError
    {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            "Error in basis matrix inverse after solving the LP\n",
        );
        return_status = HighsStatus::kError;
    }
    if solver_object.model_status_ == HighsModelStatus::kOptimal {
        let highs_info = solver_object.highs_info();
        highs_info.num_complementarity_violations = 0;
        highs_info.max_complementarity_violation = 0.0;
    }
    return_status
}

pub fn solve_lp_simplex(solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    let mut return_status = HighsStatus::kOk;
    let options = solver_object.options();
    let incumbent_lp = solver_object.lp();
    let solution = solver_object.solution();
    let mut scaled_model_status = HighsModelStatus::kUnknown;
    let highs_info = solver_object.highs_info();
    let basis = solver_object.basis();
    let ekk_instance = solver_object.ekk_instance();

    let retained_ekk_data_ok =
        ekk_instance.debug_retained_data_ok(incumbent_lp) != HighsDebugStatus::kLogicalError;
    if !retained_ekk_data_ok {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            "solveLpSimplex: Retained Ekk data not OK on entry\n",
        );
        debug_assert!(retained_ekk_data_ok);
        return_status = HighsStatus::kError;
    }
    if !solver_object.profiling_.is_null() {
        let profiling_clock = if options.simplex_strategy == kSimplexStrategyPrimal {
            if basis.valid {
                kSubSolverPrSimplexBasis
            } else {
                kSubSolverPrSimplexNoBasis
            }
        } else if basis.valid {
            kSubSolverDuSimplexBasis
        } else {
            kSubSolverDuSimplexNoBasis
        };
        debug_assert!(profiling_clock >= 0);
        // SAFETY: see return_from_solve_lp_simplex.
        unsafe { &mut *solver_object.profiling_ }.start(profiling_clock, false);
    }
    ekk_instance.iteration_count_ = highs_info.simplex_iteration_count;
    reset_model_status_and_highs_info(solver_object);
    ekk_instance.initialise_simplex_stats();

    let positive_num_row = incumbent_lp.num_row_ > 0;
    debug_assert!(positive_num_row);
    if !positive_num_row {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            &format!(
                "solveLpSimplex called for LP with non-positive ({}) number of constraints\n",
                incumbent_lp.num_row_
            ),
        );
        return return_from_solve_lp_simplex(solver_object, HighsStatus::kError);
    }
    debug_assert!(!incumbent_lp.is_scaled_);
    debug_assert!(!incumbent_lp.is_moved_);
    consider_scaling(options, incumbent_lp);
    let was_scaled = incumbent_lp.is_scaled_;
    if !ekk_instance.status_.has_basis && !basis.valid && basis.useful {
        debug_assert!(basis.col_status.len() == incumbent_lp.num_col_ as usize);
        debug_assert!(basis.row_status.len() == incumbent_lp.num_row_ as usize);
        let return_status = form_simplex_lp_basis_and_factor(solver_object, false);
        if return_status != HighsStatus::kOk {
            return return_from_solve_lp_simplex(solver_object, HighsStatus::kError);
        }
        refine_basis(incumbent_lp, solution, basis);
        basis.valid = true;
    }
    debug_assert!(incumbent_lp.is_scaled_ == was_scaled);
    ekk_instance.move_lp(solver_object);
    if !ekk_instance.status_.has_basis {
        if basis.valid {
            let call_status = ekk_instance.set_basis_from(basis);
            if call_status == HighsStatus::kError {
                incumbent_lp.move_back_lp_and_unapply_scaling(&mut ekk_instance.lp_);
                return return_from_solve_lp_simplex(solver_object, call_status);
            }
        } else {
            if options.simplex_dualize_strategy == kHighsOptionChoose
                || options.simplex_dualize_strategy == kHighsOptionOn
            {
                let mut dualize_lp = true;
                if options.simplex_dualize_strategy == kHighsOptionChoose
                    && incumbent_lp.num_row_ < 10 * incumbent_lp.num_col_
                {
                    dualize_lp = false;
                }
                if dualize_lp {
                    ekk_instance.dualize();
                }
            }
            if options.simplex_permute_strategy == kHighsOptionChoose
                || options.simplex_permute_strategy == kHighsOptionOn
            {
                ekk_instance.permute();
            }
        }
    }
    let mut num_unscaled_primal_infeasibilities: HighsInt = kHighsIllegalInfeasibilityCount;
    let mut solve_unscaled_lp = false;
    let mut solved_unscaled_lp = false;
    if !incumbent_lp.scale_.has_scaling {
        solve_unscaled_lp = true;
        return_status = ekk_instance.solve(false);
        solved_unscaled_lp = true;
        ekk_instance.unpermute();
        ekk_instance.undualize();
        debug_assert!(!ekk_instance.status_.is_permuted && !ekk_instance.status_.is_dualized);
        if options.cost_scale_factor != 0 {
            let cost_scale_factor = 2.0f64.powf(-(options.cost_scale_factor as f64));
            highs_log_dev(
                &options.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Objective = {:>11}\n",
                    c_format_g(cost_scale_factor * ekk_instance.info_.dual_objective_value, 4)
                ),
            );
            ekk_instance.model_status_ = HighsModelStatus::kNotset;
            return_status = HighsStatus::kError;
        }
    } else {
        let mut refine_solution = false;
        if options.simplex_unscaled_solution_strategy == kSimplexUnscaledSolutionStrategyNone
            || options.simplex_unscaled_solution_strategy == kSimplexUnscaledSolutionStrategyRefine
        {
            debug_assert!(incumbent_lp.scale_.has_scaling);
            debug_assert!(incumbent_lp.is_scaled_);
            return_status = ekk_instance.solve(false);
            ekk_instance.unpermute();
            ekk_instance.undualize();
            debug_assert!(!ekk_instance.status_.is_permuted && !ekk_instance.status_.is_dualized);
            if options.cost_scale_factor != 0 {
                let cost_scale_factor = 2.0f64.powf(-(options.cost_scale_factor as f64));
                highs_log_dev(
                    &options.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Objective = {:>11}\n",
                        c_format_g(cost_scale_factor * ekk_instance.info_.dual_objective_value, 4)
                    ),
                );
                ekk_instance.model_status_ = HighsModelStatus::kNotset;
                return_status = HighsStatus::kError;
            }
            if return_status == HighsStatus::kError {
                incumbent_lp.move_back_lp_and_unapply_scaling(&mut ekk_instance.lp_);
                return return_from_solve_lp_simplex(solver_object, return_status);
            }
            scaled_model_status = ekk_instance.model_status_;
            highs_info.objective_function_value = ekk_instance.info_.primal_objective_value;
            highs_info.simplex_iteration_count = ekk_instance.iteration_count_;
            *solution = ekk_instance.get_solution();
            *basis = ekk_instance.get_highs_basis(&ekk_instance.lp_);
            debug_assert!(basis.valid);
            highs_info.basis_validity = kBasisValidityValid;
            incumbent_lp.move_back_lp_and_unapply_scaling(&mut ekk_instance.lp_);
            ekk_instance.set_nla_pointers_for_lp_and_scale(incumbent_lp);
            unscale_solution(solution, &incumbent_lp.scale_);
            get_unscaled_infeasibilities(
                options,
                &incumbent_lp.scale_,
                &ekk_instance.basis_,
                &ekk_instance.info_,
                highs_info,
            );
            num_unscaled_primal_infeasibilities = highs_info.num_primal_infeasibilities;
            let num_unscaled_dual_infeasibilities = highs_info.num_dual_infeasibilities;
            let scaled_optimality_but_unscaled_infeasibilities = scaled_model_status == HighsModelStatus::kOptimal
                && (num_unscaled_primal_infeasibilities != 0 || num_unscaled_dual_infeasibilities != 0);
            let scaled_objective_target_but_unscaled_primal_infeasibilities = scaled_model_status
                == HighsModelStatus::kObjectiveTarget
                && highs_info.num_primal_infeasibilities > 0;
            let scaled_objective_bound_but_unscaled_dual_infeasibilities = scaled_model_status
                == HighsModelStatus::kObjectiveBound
                && highs_info.num_dual_infeasibilities > 0;
            if scaled_optimality_but_unscaled_infeasibilities
                || scaled_objective_target_but_unscaled_primal_infeasibilities
                || scaled_objective_bound_but_unscaled_dual_infeasibilities
            {
                highs_log_dev(
                    &options.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "After unscaling with status {}, have num/max/sum primal ({}/{}/{}) and dual ({}/{}/{}) unscaled infeasibilities\n",
                        util_model_status_to_string(scaled_model_status),
                        highs_info.num_primal_infeasibilities,
                        c_format_g(highs_info.max_primal_infeasibility, 6),
                        c_format_g(highs_info.sum_primal_infeasibilities, 6),
                        highs_info.num_dual_infeasibilities,
                        c_format_g(highs_info.max_dual_infeasibility, 6),
                        c_format_g(highs_info.sum_dual_infeasibilities, 6)
                    ),
                );
            }
            refine_solution = options.simplex_unscaled_solution_strategy == kSimplexUnscaledSolutionStrategyRefine
                && (scaled_optimality_but_unscaled_infeasibilities
                    || scaled_model_status == HighsModelStatus::kInfeasible
                    || scaled_model_status == HighsModelStatus::kUnboundedOrInfeasible
                    || scaled_model_status == HighsModelStatus::kUnbounded
                    || scaled_objective_bound_but_unscaled_dual_infeasibilities
                    || scaled_objective_target_but_unscaled_primal_infeasibilities
                    || scaled_model_status == HighsModelStatus::kUnknown);
            if !refine_solution {
                solver_object.model_status_ = scaled_model_status;
                return_status = highs_status_from_highs_model_status(solver_object.model_status_);
                return return_from_solve_lp_simplex(solver_object, return_status);
            }
        } else {
            debug_assert!(options.simplex_unscaled_solution_strategy == kSimplexUnscaledSolutionStrategyDirect);
            incumbent_lp.move_back_lp_and_unapply_scaling(&mut ekk_instance.lp_);
        }
        debug_assert!(
            options.simplex_unscaled_solution_strategy == kSimplexUnscaledSolutionStrategyDirect || refine_solution
        );
        debug_assert!(!incumbent_lp.is_moved_);
        debug_assert!(!incumbent_lp.is_scaled_);
        ekk_instance.move_lp(solver_object);
        solve_unscaled_lp = true;
        if scaled_model_status == HighsModelStatus::kInfeasible
            && ekk_instance.exit_algorithm_ == SimplexAlgorithm::kDual
        {
            debug_assert!(ekk_instance.dual_ray_record_.index != kNoRayIndex);
        }
        if scaled_model_status == HighsModelStatus::kInfeasible
            && ekk_instance.dual_ray_record_.index != kNoRayIndex
        {
            let ekk_lp: *const _ = &ekk_instance.lp_;
            // SAFETY: the NLA keeps a pointer to the LP, as in the C++.
            ekk_instance.set_nla_pointers_for_lp_and_scale(unsafe { &*ekk_lp });
            if ekk_instance.proof_of_primal_infeasibility() {
                solve_unscaled_lp = false;
            }
        }
        if solve_unscaled_lp {
            // HighsUndoStack: saved here, restored below where the C++ calls undo.reset()
            let saved_simplex_strategy = options.simplex_strategy;
            let saved_cost_perturbation_multiplier = options.dual_simplex_cost_perturbation_multiplier;
            let saved_dual_edge_weight_strategy = ekk_instance.info_.dual_edge_weight_strategy;
            if num_unscaled_primal_infeasibilities == 0
                || scaled_model_status == HighsModelStatus::kObjectiveTarget
            {
                options.simplex_strategy = kSimplexStrategyPrimal;
                if scaled_model_status == HighsModelStatus::kObjectiveTarget {
                    highs_log_dev(
                        &options.log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "solveLpSimplex: Calling primal simplex after scaled_model_status == HighsModelStatus::kObjectiveTarget: solve = {}; tick = {}; iter = {}\n",
                            ekk_instance.debug_solve_call_num_ as i32,
                            ekk_instance.debug_initial_build_synthetic_tick_ as i32,
                            ekk_instance.iteration_count_ as i32
                        ),
                    );
                }
            } else {
                debug_assert!(num_unscaled_primal_infeasibilities > 0);
                if options.simplex_strategy != kSimplexStrategyDual {
                    highs_log_dev(
                        &options.log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "Forcing change from {} to {}\n",
                            ekk_instance.simplex_strategy_to_string(options.simplex_strategy),
                            ekk_instance.simplex_strategy_to_string(kSimplexStrategyDual)
                        ),
                    );
                }
                options.simplex_strategy = kSimplexStrategyDual;
                if (ekk_instance.status_.has_basis || basis.valid)
                    && !ekk_instance.status_.has_dual_steepest_edge_weights
                {
                    ekk_instance.info_.dual_edge_weight_strategy = kSimplexEdgeWeightStrategyDevex;
                }
            }
            let force_phase1 = options.simplex_unscaled_solution_strategy == kSimplexUnscaledSolutionStrategyDirect
                || scaled_model_status == HighsModelStatus::kObjectiveTarget;
            let force_phase2 = options.simplex_unscaled_solution_strategy != kSimplexUnscaledSolutionStrategyDirect
                && scaled_model_status != HighsModelStatus::kObjectiveTarget;
            debug_assert!(force_phase2 == !force_phase1);
            return_status = ekk_instance.solve(force_phase2);
            solved_unscaled_lp = true;
            if scaled_model_status != HighsModelStatus::kObjectiveBound
                && ekk_instance.model_status_ == HighsModelStatus::kObjectiveBound
            {
                let objective_bound_refinement = ekk_instance.info_.num_dual_infeasibilities > 0;
                if objective_bound_refinement {
                    options.simplex_strategy = kSimplexStrategyPrimal;
                    return_status = ekk_instance.solve(force_phase2);
                }
            }
            // undo.reset(): restored in reverse order of saving
            ekk_instance.info_.dual_edge_weight_strategy = saved_dual_edge_weight_strategy;
            options.dual_simplex_cost_perturbation_multiplier = saved_cost_perturbation_multiplier;
            options.simplex_strategy = saved_simplex_strategy;
        }
    }
    if solved_unscaled_lp {
        scaled_model_status = ekk_instance.model_status_;
        highs_info.objective_function_value = ekk_instance.info_.primal_objective_value;
        highs_info.simplex_iteration_count = ekk_instance.iteration_count_;
        *solution = ekk_instance.get_solution();
        *basis = ekk_instance.get_highs_basis(&ekk_instance.lp_);
        debug_assert!(basis.valid);
        highs_info.basis_validity = kBasisValidityValid;
    }
    *incumbent_lp = crate::simplex::h_ekk::take_moved_lp(&mut ekk_instance.lp_);
    incumbent_lp.is_moved_ = false;
    ekk_instance.set_nla_pointers_for_lp_and_scale(incumbent_lp);
    if return_status == HighsStatus::kError {
        solver_object.model_status_ = scaled_model_status;
        return_status = highs_status_from_highs_model_status(solver_object.model_status_);
        debug_assert!(return_status == HighsStatus::kError);
        return return_from_solve_lp_simplex(solver_object, HighsStatus::kError);
    }
    if solved_unscaled_lp {
        debug_assert!(solve_unscaled_lp);
        let ekk_info = &ekk_instance.info_;
        highs_info.num_primal_infeasibilities = ekk_info.num_primal_infeasibilities;
        highs_info.max_primal_infeasibility = ekk_info.max_primal_infeasibility;
        highs_info.sum_primal_infeasibilities = ekk_info.sum_primal_infeasibilities;
        highs_info.num_dual_infeasibilities = ekk_info.num_dual_infeasibilities;
        highs_info.max_dual_infeasibility = ekk_info.max_dual_infeasibility;
        highs_info.sum_dual_infeasibilities = ekk_info.sum_dual_infeasibilities;
    } else {
        debug_assert!(!solve_unscaled_lp);
        debug_assert!(scaled_model_status == HighsModelStatus::kInfeasible);
    }
    set_solution_status(highs_info);
    solver_object.model_status_ = scaled_model_status;
    return_status = highs_status_from_highs_model_status(solver_object.model_status_);
    return_from_solve_lp_simplex(solver_object, return_status)
}
