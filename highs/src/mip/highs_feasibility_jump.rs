//! Port of `highs/mip/HighsFeasibilityJump.cpp`.
#![forbid(unsafe_code)]

use crate::io::highs_io::highs_log_user;
use crate::lp_data::h_const::{kHighsInf, HighsLogType, HighsModelStatus, HighsVarType};
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::feasibilityjump::{CallbackControlFlow, FJStatus, FeasibilityJumpSolver, RowType, VarType};
use crate::mip::highs_mip_solver_data::{kSolutionSourceFeasibilityJump, HighsMipSolverData};
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

impl HighsMipSolverData {
    #[cfg(feature = "highsint64")]
    pub fn feasibility_jump(&mut self, ms: &HighsMipSolver) -> HighsModelStatus {
        // TODO(BenChampion,9999-12-31): make FJ work with 64-bit HighsInt
        highs_log_user(
            &ms.options().log_options,
            HighsLogType::kInfo,
            "Feasibility Jump code isn't currently compatible with a 64-bit HighsInt: skipping Feasibility Jump\n",
        );
        HighsModelStatus::kNotset
    }

    #[cfg(not(feature = "highsint64"))]
    pub fn feasibility_jump(&mut self, ms: &HighsMipSolver) -> HighsModelStatus {
        let model = ms.model();
        let options = ms.options();
        let log_options = &options.log_options;
        let sense_multiplier = model.sense_ as i32 as f64;

        let mut found_integer_feasible_solution = false;
        let mut col_value: Vec<f64> = vec![0.0; model.num_col_ as usize];
        let mut objective_function_value: f64 = 0.0;

        let use_incumbent = !self.progress.incumbent.is_empty();

        // Configure Feasibility Jump and pass it the problem
        let mut solver = FeasibilityJumpSolver::new(
            options.random_seed,
            /* equalityTolerance = */ self.progress.epsilon,
            /* violationTolerance = */ self.progress.feastol,
            1.0,
        );

        for col in 0..model.num_col_ as usize {
            let mut lower = model.col_lower_[col];
            let mut upper = model.col_upper_[col];

            debug_assert!(
                model.integrality_[col] == HighsVarType::kContinuous
                    || model.integrality_[col] == HighsVarType::kInteger
                    || model.integrality_[col] == HighsVarType::kImplicitInteger
            );
            let fj_var_type;
            if model.integrality_[col] == HighsVarType::kContinuous {
                fj_var_type = VarType::Continuous;
            } else {
                fj_var_type = VarType::Integer;
                lower = (lower - self.progress.feastol).ceil();
                upper = (upper + self.progress.feastol).floor();
            }

            let legal_bounds =
                lower <= upper && lower < kHighsInf && upper > -kHighsInf && !lower.is_nan() && !upper.is_nan();
            if !legal_bounds {
                highs_log_user(
                    log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "HighsMipSolverData::feasibilityJump() has detected infeasible/illegal bounds [{}, {}] for column {}: MIP is infeasible\n",
                        lower, upper, col
                    ),
                );
                debug_assert!(legal_bounds);
                return HighsModelStatus::kInfeasible;
            }
            solver.add_var(fj_var_type, lower, upper, sense_multiplier * model.col_cost_[col]);

            let mut initial_assignment = 0.0;
            if use_incumbent && self.progress.incumbent[col].is_finite() {
                initial_assignment = max_f(lower, min_f(upper, self.progress.incumbent[col]));
            } else if lower.is_finite() {
                initial_assignment = lower;
            } else if upper.is_finite() {
                initial_assignment = upper;
            }
            col_value[col] = initial_assignment;
        }

        let mut a_matrix = HighsSparseMatrix::default();
        a_matrix.create_rowwise(&model.a_matrix_);

        for row in 0..model.num_row_ as usize {
            let has_finite_lower = model.row_lower_[row].is_finite();
            let has_finite_upper = model.row_upper_[row].is_finite();
            if has_finite_lower || has_finite_upper {
                let start = a_matrix.start_[row] as usize;
                let end = a_matrix.start_[row + 1] as usize;
                let row_num_nz = (end - start) as i32;
                let row_index = &a_matrix.index_[start..end];
                let row_value = &a_matrix.value_[start..end];
                if has_finite_lower {
                    solver.add_constraint(RowType::Gte, model.row_lower_[row], row_num_nz, row_index, row_value, 0);
                }
                if has_finite_upper {
                    solver.add_constraint(RowType::Lte, model.row_upper_[row], row_num_nz, row_index, row_value, 0);
                }
            }
        }

        let nnz: HighsInt = a_matrix.num_nz();
        let k_max_total_effort: usize = (nnz as usize) << 10;
        let k_max_effort_since_last_improvement: usize = (nnz as usize) << 8;

        // the solver copies the initial values before it calls the callback,
        // which may replace col_value
        let initial = col_value.clone();
        let offset = model.offset_;
        let limits = self.search_inputs();
        let mut fj_control_callback = |status: FJStatus| -> CallbackControlFlow {
            if let Some(solution) = status.solution {
                found_integer_feasible_solution = true;
                col_value = solution[..status.num_vars as usize].to_vec();
                objective_function_value = offset + sense_multiplier * status.solution_objective_value;
            }
            // The effort budget grows with the nonzeros, so a large model can
            // spend longer than the time limit here
            if status.effort_since_last_improvement > k_max_effort_since_last_improvement
                || status.total_effort > k_max_total_effort
                || limits.check_limits_message(ms, 0, "MIP feasibility jump")
            {
                CallbackControlFlow::Terminate
            } else {
                CallbackControlFlow::Continue
            }
        };

        solver.solve(Some(&initial), &mut fj_control_callback);
        let _ = objective_function_value;

        if found_integer_feasible_solution {
            // Initial assignments that violate integrality or column bounds can
            // lead to infeasible results, so check the point before publishing.
            if let Some(obj) = self.feasible_objective(ms, &col_value) {
                self.add_incumbent(ms, &col_value, obj, kSolutionSourceFeasibilityJump, true, false);
            }
        }
        HighsModelStatus::kNotset
    }
}
