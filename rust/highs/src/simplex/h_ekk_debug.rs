//! Port of `highs/simplex/HEkkDebug.cpp`.
use crate::io::highs_io::{c_format_g, highs_log_dev, kHighsLogDevLevelInfo, kHighsLogDevLevelVerbose};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::simplex::h_ekk::HEkk;
use crate::util::highs_int::HighsInt;

/// The C++ function statics are local to a solver here so simultaneous solves
/// cannot restore each other's options or compare unrelated duals.
#[derive(Default)]
pub struct DebugSaved {
    pub output_flag: bool,
    pub log_dev_level: HighsInt,
    pub highs_analysis_level: HighsInt,
    pub highs_debug_level: HighsInt,
    pub analyse_simplex_runtime_data: bool,
    pub time_analysis_level: HighsInt,
    pub previous_dual: Vec<f64>,
}

impl HEkk {
    pub fn debug_initialise(&mut self) {
        self.debug_solve_call_num_ += 1;
        self.debug_initial_build_synthetic_tick_ = self.build_synthetic_tick_ as HighsInt;
        let debug_from_solve_call_num: HighsInt = -12;
        let debug_num_solve: HighsInt = 3;
        let debug_to_solve_call_num = debug_from_solve_call_num + debug_num_solve - 1;
        let debug_build_synthetic_tick = 445560.0;
        if self.debug_solve_call_num_ < debug_from_solve_call_num {
            self.debug_solve_report_ = false;
        } else if self.debug_solve_call_num_ == debug_from_solve_call_num {
            self.debug_solve_report_ = self.build_synthetic_tick_ == debug_build_synthetic_tick;
        } else if self.debug_solve_call_num_ > debug_to_solve_call_num {
            self.debug_solve_report_ = false;
        }
        let time_from_solve_call_num: HighsInt = -1;
        let time_to_solve_call_num = time_from_solve_call_num;
        self.time_report_ =
            self.debug_solve_call_num_ >= time_from_solve_call_num && self.debug_solve_call_num_ <= time_to_solve_call_num;
        let debug_basis_id: HighsInt = -999;
        self.debug_basis_report_ = self.basis_.debug_id == debug_basis_id;
        if self.debug_solve_report_ {
            print!("HEkk::solve call {}\n", self.debug_solve_call_num_);
            self.debug_reporting(-1, kHighsLogDevLevelInfo);
            self.debug_reporting(0, kHighsLogDevLevelVerbose);
        }
        if self.time_report_ {
            self.time_reporting(-1);
            self.time_reporting(0);
        }
        if self.debug_basis_report_ {
            print!("HEkk::solve basis {}\n", debug_basis_id);
        }
    }

    pub fn debug_report_initial_basis(&self) {
        let log = &self.options().log_options;
        let info = &self.info_;
        let cols = self.lp_.num_col_ as usize;
        let rows = self.lp_.num_row_ as usize;
        let count = |label: &str, offset: usize, len: usize| {
            let (mut basic, mut lower, mut upper, mut fixed, mut free) = (0, 0, 0, 0, 0);
            for i in 0..len {
                let v = i + offset;
                if self.basis_.nonbasicFlag_[v] == 0 {
                    basic += 1;
                    continue;
                }
                if self.basis_.nonbasicMove_[v] > 0 {
                    lower += 1;
                } else if self.basis_.nonbasicMove_[v] < 0 {
                    upper += 1;
                } else if info.workLower_[v] == info.workUpper_[v] {
                    fixed += 1;
                } else {
                    free += 1;
                }
                if cols + rows < 25 {
                    highs_log_dev(log, HighsLogType::kInfo, &format!("{label} {i:3} [{:>11}, {:>11}, {:>11}] {lower:3} {upper:3} {fixed:3} {free:3}\n",
                        c_format_g(info.workLower_[v], 4), c_format_g(info.workValue_[v], 4), c_format_g(info.workUpper_[v], 4)));
                }
            }
            [lower + upper + fixed + free, lower, upper, fixed, free, basic]
        };
        let col = count("Col", 0, cols);
        let row = count("Row", cols, rows);
        let total: [HighsInt; 6] = std::array::from_fn(|i| col[i] + row[i]);
        debug_assert_eq!(total[5], self.lp_.num_row_);
        debug_assert_eq!(total[0], self.lp_.num_col_);
        let line = |[n, l, u, x, f, b]: [HighsInt; 6]| format!("{n:7} |{l:7}{u:7}{x:7}{f:7} |  {b:7}\n");
        highs_log_dev(log, HighsLogType::kInfo, &format!("For {cols} columns and {rows} rows\n   NonBasic |  Lower  Upper  Fixed   Free |    Basic\nCol {}Row {}----------------------------------------------------\n    {}", line(col), line(row), line(total)));
    }

    pub fn debug_reporting(&mut self, save_mod_recover: HighsInt, log_dev_level: HighsInt) {
        // SAFETY: the owning Highs lends HEkk its options for the solve.
        let options = unsafe { &mut *self.options_ };
        let saved = &mut self.debug_saved;
        if save_mod_recover == -1 {
            saved.output_flag = options.output_flag;
            saved.log_dev_level = options.log_dev_level;
            saved.highs_analysis_level = options.highs_analysis_level;
            saved.highs_debug_level = options.highs_debug_level;
            saved.analyse_simplex_runtime_data = self.analysis_.analyse_simplex_runtime_data;
            return;
        } else if save_mod_recover == 0 {
            options.output_flag = true;
            options.log_dev_level = log_dev_level;
            options.highs_analysis_level = kHighsAnalysisLevelSolverRuntimeData;
            options.highs_debug_level = kHighsDebugLevelCostly;
            if log_dev_level == kHighsLogDevLevelVerbose {
                self.analysis_.analyse_simplex_runtime_data = true;
            }
        } else {
            options.output_flag = saved.output_flag;
            options.log_dev_level = saved.log_dev_level;
            options.highs_analysis_level = saved.highs_analysis_level;
            options.highs_debug_level = saved.highs_debug_level;
            self.analysis_.analyse_simplex_runtime_data = saved.analyse_simplex_runtime_data;
        }
        options.set_log_options();
        self.analysis_.messaging(&options.log_options);
    }

    pub fn time_reporting(&mut self, save_mod_recover: HighsInt) {
        // SAFETY: the owning Highs lends HEkk its options for the solve.
        let options = unsafe { &mut *self.options_ };
        if save_mod_recover == -1 {
            self.debug_saved.time_analysis_level = options.highs_analysis_level;
        } else if save_mod_recover == 0 {
            if self.debug_saved.time_analysis_level & kHighsAnalysisLevelSolverTime == 0 {
                options.highs_analysis_level += kHighsAnalysisLevelSolverTime;
            }
        } else {
            options.highs_analysis_level = self.debug_saved.time_analysis_level;
            let report = crate::simplex::simplex_timer::SimplexTimer.report_simplex_inner_clock(&self.analysis_.thread_simplex_clocks[0], 20.0);
            self.analysis_.analyse_simplex_time = options.highs_analysis_level & kHighsAnalysisLevelSolverTime != 0;
            if report {
                let log = crate::io::highs_io::HighsLogOptions {
                    output_flag: true, log_to_console: true, log_dev_level: kHighsLogDevLevelVerbose, ..Default::default()
                };
                crate::simplex::h_simplex_report::report_simplex_phase_iterations(&log, self.iteration_count_, &mut self.info_, false);
            }
        }
    }

    pub fn debug_row_matrix(&self) -> HighsDebugStatus {
        // The row checks are commented out in HEkkDebug.cpp.
        HighsDebugStatus::kOk
    }

    pub fn debug_compute_dual(&mut self, initialise: bool) -> HighsDebugStatus {
        let info = &self.info_;
        if initialise {
            self.debug_saved.previous_dual.clone_from(&info.workDual_);
            return HighsDebugStatus::kOk;
        }
        let tol = self.options().dual_feasibility_tolerance;
        let prev = &mut self.debug_saved.previous_dual;
        let n = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        let mut basic = 0.0_f64;
        for &v in &self.basis_.basicIndex_[..self.lp_.num_row_ as usize] {
            basic = basic.max((info.workCost_[v as usize] + info.workShift_[v as usize]).abs());
        }
        let mut nonbasic = 0.0_f64;
        for v in 0..n {
            if self.basis_.nonbasicFlag_[v] != 0 {
                nonbasic = nonbasic.max((info.workCost_[v] + info.workShift_[v]).abs());
            }
        }
        let zero = (0.5 * (basic + nonbasic) * 1e-16).max(1e-16);
        let mut delta = vec![0.0; n];
        let (mut changes, mut signs) = (0, 0);
        for v in 0..n {
            if self.basis_.nonbasicFlag_[v] == 0 {
                prev[v] = 0.0;
                continue;
            }
            let new = info.workDual_[v];
            let diff = new - prev[v];
            if diff.abs() < zero { continue; }
            delta[v] = diff;
            if prev[v].abs() > tol && new.abs() > tol && prev[v] * new < 0.0 { signs += 1; }
            changes += 1;
        }
        if changes != 0 {
            println!("\nHEkk::debugComputeDual Iteration {}: Number of dual sign changes = {signs}", self.iteration_count_);
            println!("   |cB| = {}; |cN| = {}; zero delta dual = {}", c_format_g(basic, 6), c_format_g(nonbasic, 6), c_format_g(zero, 6));
            crate::util::highs_utils::analyse_vector_values(Some(&self.options().log_options), "Delta duals", n as HighsInt, &delta, false, "");
        }
        HighsDebugStatus::kOk
    }

    pub fn debug_simplex_dual_infeasible(&mut self, message: &str, force_report: bool) -> HighsDebugStatus {
        self.compute_simplex_dual_infeasible();
        let info = &self.info_;
        if info.num_dual_infeasibilities != 0 || force_report {
            println!("Iteration {:6}: {message} num / max / sum dual infeasibilities is {} / {} / {}", self.iteration_count_,
                info.num_dual_infeasibilities, c_format_g(info.max_dual_infeasibility, 6), c_format_g(info.sum_dual_infeasibilities, 6));
        }
        HighsDebugStatus::kOk
    }

    pub fn debug_nla_check_invert(&self, message: &str, alt_debug_level: HighsInt) -> HighsDebugStatus {
        debug_assert!(self.status_.has_nla);
        self.simplex_nla_.debug_check_invert(message, alt_debug_level)
    }

    pub fn debug_report_reinvert_on_numerical_trouble(
        &self,
        method_name: &str,
        numerical_trouble_measure: f64,
        alpha_from_col: f64,
        alpha_from_row: f64,
        numerical_trouble_tolerance: f64,
        reinvert: bool,
    ) {
        let options = self.options();
        if options.highs_debug_level < kHighsDebugLevelCheap {
            return;
        }
        let abs_alpha_from_col = alpha_from_col.abs();
        let abs_alpha_from_row = alpha_from_row.abs();
        let abs_alpha_diff = (abs_alpha_from_col - abs_alpha_from_row).abs();
        let numerical_trouble = numerical_trouble_measure > numerical_trouble_tolerance;
        let near_numerical_trouble = 10.0 * numerical_trouble_measure > numerical_trouble_tolerance;
        let wrong_sign = alpha_from_col * alpha_from_row <= 0.0;
        if !near_numerical_trouble && !wrong_sign {
            return;
        }
        let adjective = if numerical_trouble {
            "       exceeds"
        } else if near_numerical_trouble {
            "almost exceeds"
        } else {
            "clearly satisfies"
        };
        let g = |v: f64| format!("{:>11}", c_format_g(v, 4));
        highs_log_dev(
            &options.log_options,
            HighsLogType::kWarning,
            &format!(
                "{} ({}) [Iter {}; Update {}] Col: {}; Row: {}; Diff = {}: Measure {} {} {}\n",
                method_name,
                self.lp_.model_name_,
                self.iteration_count_,
                self.info_.update_count,
                g(abs_alpha_from_col),
                g(abs_alpha_from_row),
                g(abs_alpha_diff),
                g(numerical_trouble_measure),
                adjective,
                g(numerical_trouble_tolerance)
            ),
        );
        if wrong_sign {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kWarning,
                &format!("   Incompatible signs for Col: {} and Row: {}\n", g(alpha_from_col), g(alpha_from_row)),
            );
        }
        if (numerical_trouble || wrong_sign) && !reinvert {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kWarning,
                "   Numerical trouble or wrong sign and not reinverting\n",
            );
        }
    }

    pub fn debug_nla_scaling_ok(&self, lp: &HighsLp) -> bool {
        debug_assert!(self.status_.has_nla);
        let ok = if lp.scale_.has_scaling {
            std::ptr::eq(self.simplex_nla_.scale_, &lp.scale_)
        } else {
            self.simplex_nla_.scale_.is_null()
        };
        debug_assert!(ok);
        ok
    }

    pub fn debug_no_shifts_or_perturbations(&self) -> bool {
        let info = &self.info_;
        match self.model_status_ {
            HighsModelStatus::kOptimal => {
                !(info.costs_shifted || info.costs_perturbed || info.bounds_shifted || info.bounds_perturbed)
            }
            HighsModelStatus::kInfeasible => !(info.bounds_shifted || info.bounds_perturbed),
            HighsModelStatus::kUnboundedOrInfeasible => !(info.costs_shifted || info.costs_perturbed),
            _ => true,
        }
    }
}

// debugRetainedDataOk, which Highs::returnFromHighs calls, ported by the api
// thread with simplex's agreement.
impl HEkk {
    pub fn debug_retained_data_ok(&self, lp: &HighsLp) -> HighsDebugStatus {
        use crate::lp_data::highs_debug::debug_debug_to_highs_status;
        use crate::lp_data::highs_status::HighsStatus;
        if !self.status_.initialised_for_new_lp || self.options().highs_debug_level < kHighsDebugLevelCostly {
            return HighsDebugStatus::kNotChecked;
        }
        let mut return_status = HighsDebugStatus::kOk;
        let options = self.options();
        if self.status_.has_basis {
            let call_status = self.debug_basis_correct(Some(lp));
            let basis_correct = debug_debug_to_highs_status(call_status) != HighsStatus::kError;
            if !basis_correct {
                crate::io::highs_io::highs_log_dev(
                    &options.log_options,
                    HighsLogType::kError,
                    "Supposed to be a Simplex basis, but incorrect\n",
                );
                debug_assert!(basis_correct);
                return_status = HighsDebugStatus::kLogicalError;
            }
        }
        if self.status_.has_invert {
            let call_status = self.debug_nla_check_invert("HEkk::debugRetainedDataOk", -1);
            let invert_ok = debug_debug_to_highs_status(call_status) != HighsStatus::kError;
            if !invert_ok {
                crate::io::highs_io::highs_log_dev(
                    &options.log_options,
                    HighsLogType::kError,
                    "Supposed to be a simplex basis inverse, but too inaccurate\n",
                );
                debug_assert!(invert_ok);
                return_status = HighsDebugStatus::kLogicalError;
            }
        }
        return_status
    }

    /// `debugBasisCorrect` (HEkkDebug.cpp): simplex's to port; reached only at
    /// highs_debug_level >= kHighsDebugLevelCheap with a basis.
    pub fn debug_basis_correct(&self, lp: Option<&HighsLp>) -> HighsDebugStatus {
        let options = self.options();
        if options.highs_debug_level < kHighsDebugLevelCheap {
            return HighsDebugStatus::kNotChecked;
        }
        let mut return_status = HighsDebugStatus::kOk;
        let consistent = self.debug_basis_consistent() != HighsDebugStatus::kLogicalError;
        if !consistent {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kError,
                "Supposed to be a Simplex basis, but not consistent\n",
            );
            debug_assert!(consistent);
            return_status = HighsDebugStatus::kLogicalError;
        }
        if options.highs_debug_level < kHighsDebugLevelCostly {
            return return_status;
        }
        let correct_nonbasic_move = self.debug_nonbasic_move(lp) != HighsDebugStatus::kLogicalError;
        if !correct_nonbasic_move {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kError,
                "Supposed to be a Simplex basis, but nonbasicMove is incorrect\n",
            );
            debug_assert!(correct_nonbasic_move);
            return_status = HighsDebugStatus::kLogicalError;
        }
        return_status
    }

    pub fn debug_nonbasic_move(&self, pass_lp: Option<&HighsLp>) -> HighsDebugStatus {
        let options = self.options();
        if options.highs_debug_level < kHighsDebugLevelCostly {
            return HighsDebugStatus::kNotChecked;
        }
        let mut return_status = HighsDebugStatus::kOk;
        let basis = &self.basis_;
        let (mut n_free, mut n_lower, mut n_upper, mut n_boxed, mut n_fixed): (
            HighsInt,
            HighsInt,
            HighsInt,
            HighsInt,
            HighsInt,
        ) = (0, 0, 0, 0, 0);
        debug_assert!(pass_lp.is_some());
        let lp = pass_lp.unwrap_or(&self.lp_);
        let num_col = lp.num_col_ as usize;
        let num_tot = num_col + lp.num_row_ as usize;
        let right_size = basis.nonbasicMove_.len() == num_tot;
        if !right_size {
            highs_log_dev(&options.log_options, HighsLogType::kError, "nonbasicMove size error\n");
            debug_assert!(right_size);
            return_status = HighsDebugStatus::kLogicalError;
        }
        for i_var in 0..num_tot {
            if basis.nonbasicFlag_[i_var] == 0 {
                continue;
            }
            let (lower, upper) = if i_var < num_col {
                (lp.col_lower_[i_var], lp.col_upper_[i_var])
            } else {
                let i_row = i_var - num_col;
                (-lp.row_upper_[i_row], -lp.row_lower_[i_row])
            };
            let mv = basis.nonbasicMove_[i_var];
            if crate::util::highs_utils::highs_is_infinity(upper) {
                if crate::util::highs_utils::highs_is_infinity(-lower) {
                    if mv != 0 {
                        n_free += 1;
                    }
                } else if mv != crate::simplex::simplex_const::kNonbasicMoveUp {
                    n_lower += 1;
                }
            } else if crate::util::highs_utils::highs_is_infinity(-lower) {
                if mv != crate::simplex::simplex_const::kNonbasicMoveDn {
                    n_upper += 1;
                }
            } else if lower != upper {
                if mv == 0 {
                    n_boxed += 1;
                }
            } else if mv != 0 {
                n_fixed += 1;
            }
        }
        let num_errors = n_free + n_lower + n_upper + n_boxed + n_fixed;
        if num_errors != 0 {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "There are {} nonbasicMove errors: {} free; {} lower; {} upper; {} boxed; {} fixed\n",
                    num_errors, n_free, n_lower, n_upper, n_boxed, n_fixed
                ),
            );
            debug_assert!(num_errors == 0);
            return_status = HighsDebugStatus::kLogicalError;
        }
        return_status
    }
}

// The HEkkDebug methods HEkkPrimal and HEkkDual call, ported by factor with
// simplex's agreement, with the private helpers they need.
mod primal_facing {
    use super::*;
    use crate::lp_data::highs_model_utils::util_model_status_to_string;
    use crate::simplex::simplex_const::*;
    use crate::util::h_set::HSet;
    use crate::util::h_vector::HVector;
    use crate::util::highs_utils::highs_is_infinity;
    use std::cell::Cell;

    const ok_feasibility_difference: f64 = 1e-3;
    const large_basic_dual: f64 = 1e-12;
    const large_residual_error: f64 = 1e-12;
    const updated_dual_small_relative_error: f64 = 1e-12;
    const updated_dual_small_absolute_error: f64 = 1e-6;
    fn excessive_basic_dual() -> f64 {
        large_basic_dual.sqrt()
    }
    fn excessive_residual_error() -> f64 {
        large_residual_error.sqrt()
    }
    fn updated_dual_large_relative_error() -> f64 {
        updated_dual_small_relative_error.sqrt()
    }
    fn updated_dual_large_absolute_error() -> f64 {
        updated_dual_small_absolute_error.sqrt()
    }

    /// `debugWorseStatus`
    fn debug_worse_status(status0: HighsDebugStatus, status1: HighsDebugStatus) -> HighsDebugStatus {
        status0.max(status1)
    }

    /// `%9.4g`, `%10.4g` and so on
    fn gw(v: f64, width: usize) -> String {
        format!("{:>width$}", c_format_g(v, 4))
    }
    /// `%g`
    fn g(v: f64) -> String {
        c_format_g(v, 6)
    }

    thread_local! {
        // The C++ `static double`s of debugSimplex
        static MAX_MAX_BASIC_DUAL: Cell<f64> = const { Cell::new(0.0) };
        static MAX_MAX_PRIMAL_RESIDUAL: Cell<f64> = const { Cell::new(0.0) };
        static MAX_MAX_DUAL_RESIDUAL: Cell<f64> = const { Cell::new(0.0) };
    }

    impl HEkk {
        pub fn debug_simplex(
            &self,
            message: &str,
            algorithm: SimplexAlgorithm,
            phase: HighsInt,
            initialise: bool,
        ) -> HighsDebugStatus {
            let options = self.options();
            if options.highs_debug_level < kHighsDebugLevelCheap {
                return HighsDebugStatus::kNotChecked;
            }
            if initialise {
                MAX_MAX_BASIC_DUAL.with(|c| c.set(0.0));
                MAX_MAX_PRIMAL_RESIDUAL.with(|c| c.set(0.0));
                MAX_MAX_DUAL_RESIDUAL.with(|c| c.set(0.0));
                return HighsDebugStatus::kOk;
            }
            let mut return_status = HighsDebugStatus::kOk;
            let lp = &self.lp_;
            let info = &self.info_;
            let basis = &self.basis_;
            let lo = &options.log_options;
            let num_col = lp.num_col_;
            let num_row = lp.num_row_;
            let num_tot = (num_col + num_row) as usize;
            let iteration_count = self.iteration_count_;
            let mut value_adjective;
            let mut report_level;
            let err = |text: String| highs_log_dev(lo, HighsLogType::kError, &text);

            for i_var in 0..num_tot {
                let flag = basis.nonbasicFlag_[i_var];
                let flag_error = flag != kNonbasicFlagTrue && flag != kNonbasicFlagFalse;
                if flag_error {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Variable {i_var} has nonbasic flag = {flag}\n"
                    ));
                    debug_assert!(!flag_error);
                    return HighsDebugStatus::kLogicalError;
                }
            }
            let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
            let dual_feasibility_tolerance = options.dual_feasibility_tolerance;
            let mut num_dual_infeasibility: HighsInt = 0;
            let mut max_dual_infeasibility = 0.0f64;
            let mut sum_dual_infeasibility = 0.0;
            let mut num_primal_infeasibility: HighsInt = 0;
            let mut max_primal_infeasibility = 0.0f64;
            let mut sum_primal_infeasibility = 0.0;
            for i_var in 0..num_tot {
                if basis.nonbasicFlag_[i_var] == kNonbasicFlagFalse {
                    continue;
                }
                let dual = info.workDual_[i_var];
                let lower = info.workLower_[i_var];
                let upper = info.workUpper_[i_var];
                let value = info.workValue_[i_var];
                let mut primal_error = 0.0;
                let mut dual_infeasibility = 0.0;
                let move_;
                if lower == upper {
                    primal_error = (lower - value).abs();
                    move_ = kNonbasicMoveZe;
                } else if value == lower {
                    move_ = kNonbasicMoveUp;
                    dual_infeasibility = f64_max_c(-dual, 0.0);
                } else if value == upper {
                    move_ = kNonbasicMoveDn;
                    dual_infeasibility = f64_max_c(dual, 0.0);
                } else {
                    primal_error = value.abs();
                    move_ = kNonbasicMoveZe;
                    dual_infeasibility = dual.abs();
                }
                if dual_infeasibility > 0.0 {
                    if dual_infeasibility > dual_feasibility_tolerance {
                        num_dual_infeasibility += 1;
                    }
                    max_dual_infeasibility = f64_max_c(dual_infeasibility, max_dual_infeasibility);
                    sum_dual_infeasibility += dual_infeasibility;
                }
                if primal_error != 0.0 {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Nonbasic variable {i_var} has primal error = {} for [{}, {}, {}]\n",
                        g(primal_error), g(lower), g(value), g(upper)
                    ));
                    debug_assert!(primal_error == 0.0);
                    return HighsDebugStatus::kLogicalError;
                }
                if move_ != basis.nonbasicMove_[i_var] {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Nonbasic variable {i_var} has move error [{} <> {}] for [{}, {}, {}]\n",
                        move_, basis.nonbasicMove_[i_var], g(lower), g(value), g(upper)
                    ));
                    debug_assert!(false);
                    return HighsDebugStatus::kLogicalError;
                }
            }
            let mut max_basic_dual = 0.0f64;
            let base = info.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
            for i_row in 0..num_row as usize {
                let i_var = basis.basicIndex_[i_row] as usize;
                if basis.nonbasicFlag_[i_var] == kNonbasicFlagTrue {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Basic variable {i_var} has nonbasicFlag = {}\n",
                        basis.nonbasicFlag_[i_var]
                    ));
                    debug_assert!(false);
                    return HighsDebugStatus::kLogicalError;
                }
                if basis.nonbasicMove_[i_var] != 0 {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Basic variable {i_var} has nonbasicMove = {}\n",
                        basis.nonbasicMove_[i_var]
                    ));
                    debug_assert!(false);
                    return HighsDebugStatus::kLogicalError;
                }
                let work_lower = info.workLower_[i_var];
                let work_upper = info.workUpper_[i_var];
                let cost = info.workCost_[i_var];
                let dual = info.workDual_[i_var];
                let lower = info.baseLower_[i_row];
                let upper = info.baseUpper_[i_row];
                let value = info.baseValue_[i_row];
                if work_lower != lower || work_upper != upper {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Basic variable {i_var} (in row {i_row}) has baseBound [{}, {}] and workBound [{}, {}]\n",
                        g(lower), g(upper), g(work_lower), g(work_upper)
                    ));
                    debug_assert!(false);
                    return HighsDebugStatus::kLogicalError;
                }
                max_basic_dual = f64_max_c(dual.abs(), max_basic_dual);
                let mut bound_violated: HighsInt = 0;
                if value < lower - primal_feasibility_tolerance {
                    bound_violated = -1;
                } else if value > upper + primal_feasibility_tolerance {
                    bound_violated = 1;
                }
                if algorithm == SimplexAlgorithm::kPrimal && phase == 1 {
                    let mut primal_phase1_cost = bound_violated as f64;
                    if base != 0.0 {
                        primal_phase1_cost *= 1.0 + base * info.numTotRandomValue_[i_row];
                    }
                    if (cost - primal_phase1_cost).abs() != 0.0 {
                        err(format!(
                            "HEkk::debugSimplex - {message}: Iteration {iteration_count} Basic variable {i_var} (in row {i_row}) has primal phase 1 cost {} for [{}, {}, {}]\n",
                            g(cost), g(lower), g(value), g(upper)
                        ));
                        debug_assert!(false);
                        return HighsDebugStatus::kLogicalError;
                    }
                }
                if bound_violated == 0 {
                    continue;
                }
                let primal_infeasibility = if bound_violated < 0 { lower - value } else { value - upper };
                if primal_infeasibility > primal_feasibility_tolerance {
                    num_primal_infeasibility += 1;
                }
                max_primal_infeasibility = f64_max_c(primal_infeasibility, max_primal_infeasibility);
                sum_primal_infeasibility += primal_infeasibility;
            }
            if max_basic_dual > excessive_basic_dual() {
                value_adjective = "Excessive";
                report_level = HighsLogType::kInfo;
                return_status = debug_worse_status(HighsDebugStatus::kError, return_status);
            } else if max_basic_dual > large_basic_dual {
                value_adjective = "Large";
                report_level = HighsLogType::kDetailed;
                return_status = debug_worse_status(HighsDebugStatus::kWarning, return_status);
            } else {
                value_adjective = "OK";
                report_level = HighsLogType::kVerbose;
                return_status = debug_worse_status(HighsDebugStatus::kOk, return_status);
            }
            if max_basic_dual > 2.0 * MAX_MAX_BASIC_DUAL.with(|c| c.get()) {
                highs_log_dev(
                    lo,
                    report_level,
                    &format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} {:<9} max   basic dual = {}\n",
                        value_adjective,
                        gw(max_basic_dual, 9)
                    ),
                );
                MAX_MAX_BASIC_DUAL.with(|c| c.set(max_basic_dual));
            }
            let info_num_primal_infeasibility = info.num_primal_infeasibilities;
            if info_num_primal_infeasibility >= 0 && num_primal_infeasibility != info_num_primal_infeasibility {
                err(format!(
                    "HEkk::debugSimplex - {message}: Iteration {iteration_count} Should have {num_primal_infeasibility} not {info_num_primal_infeasibility} primal infeasibilities\n"
                ));
                debug_assert!(false);
                return HighsDebugStatus::kLogicalError;
            }
            let check_measure = |computed: f64, recorded: f64, what: &str| -> bool {
                if recorded != kHighsIllegalInfeasibilityMeasure
                    && (computed - recorded).abs() > ok_feasibility_difference
                {
                    err(format!(
                        "HEkk::debugSimplex - {message}: Iteration {iteration_count} Should have {} not {} {what}\n",
                        g(computed),
                        g(recorded)
                    ));
                    debug_assert!(false);
                    return false;
                }
                true
            };
            if !check_measure(max_primal_infeasibility, info.max_primal_infeasibility, "max primal infeasibility") {
                return HighsDebugStatus::kLogicalError;
            }
            if !check_measure(sum_primal_infeasibility, info.sum_primal_infeasibilities, "sum primal infeasibilities") {
                return HighsDebugStatus::kLogicalError;
            }
            let info_num_dual_infeasibility = info.num_dual_infeasibilities;
            if info_num_dual_infeasibility >= 0 && num_dual_infeasibility != info_num_dual_infeasibility {
                err(format!(
                    "HEkk::debugSimplex - {message}: Iteration {iteration_count} Should have {num_dual_infeasibility} not {info_num_dual_infeasibility} dual infeasibilities\n"
                ));
                debug_assert!(false);
                return HighsDebugStatus::kLogicalError;
            }
            if !check_measure(max_dual_infeasibility, info.max_dual_infeasibility, "max dual infeasibility") {
                return HighsDebugStatus::kLogicalError;
            }
            if !check_measure(sum_dual_infeasibility, info.sum_dual_infeasibilities, "sum dual infeasibilities") {
                return HighsDebugStatus::kLogicalError;
            }
            let require_primal_feasible = (algorithm == SimplexAlgorithm::kPrimal && (phase == 0 || phase == 2))
                || (algorithm == SimplexAlgorithm::kDual && phase == 0);
            if require_primal_feasible && num_primal_infeasibility > 0 {
                err(format!(
                    "HEkk::debugSimplex - {message}: Iteration {iteration_count} Should be primal feasible, but num / max / sum primal infeasibility is {num_primal_infeasibility} / {} / {}\n",
                    g(max_primal_infeasibility),
                    g(sum_primal_infeasibility)
                ));
                debug_assert!(false);
                return HighsDebugStatus::kLogicalError;
            }
            let require_dual_feasible_in_dual_simplex = algorithm == SimplexAlgorithm::kDual
                && self.status_.has_fresh_rebuild
                && self.info_.allow_cost_perturbation;
            if (require_dual_feasible_in_dual_simplex || phase == 0) && num_dual_infeasibility > 0 {
                err(format!(
                    "HEkk::debugSimplex - {message}: Iteration {iteration_count} Should be dual feasible, but num / max / sum dual infeasibility is {num_dual_infeasibility} / {} / {}; Phase = {phase}; status = {}\n",
                    g(max_dual_infeasibility),
                    g(sum_dual_infeasibility),
                    util_model_status_to_string(self.model_status_)
                ));
                debug_assert!(false);
                return HighsDebugStatus::kLogicalError;
            }

            if options.highs_debug_level < kHighsDebugLevelCostly {
                return return_status;
            }
            let mut primal_value = vec![0.0; num_tot];
            let mut dual_value = vec![0.0; num_tot];
            for i_var in 0..num_tot {
                primal_value[i_var] = info.workValue_[i_var];
                dual_value[i_var] = info.workDual_[i_var];
            }
            for i_row in 0..num_row as usize {
                let i_var = basis.basicIndex_[i_row] as usize;
                primal_value[i_var] = info.baseValue_[i_row];
                dual_value[i_var] = -info.workCost_[i_var];
            }
            let mut max_dual_residual = 0.0f64;
            let mut primal_activity = vec![0.0; num_row as usize];
            for i_col in 0..num_col as usize {
                let mut dual = info.workCost_[i_col];
                let value = primal_value[i_col];
                for i_el in lp.a_matrix_.start_[i_col] as usize..lp.a_matrix_.start_[i_col + 1] as usize {
                    let i_row = lp.a_matrix_.index_[i_el] as usize;
                    let i_var = num_col as usize + i_row;
                    let a_value = lp.a_matrix_.value_[i_el];
                    primal_activity[i_row] += value * a_value;
                    dual += dual_value[i_var] * a_value;
                }
                let dual_residual = (dual - info.workDual_[i_col]).abs();
                max_dual_residual = f64_max_c(dual_residual, max_dual_residual);
            }
            let mut max_primal_residual = 0.0f64;
            for i_row in 0..num_row as usize {
                let i_var = num_col as usize + i_row;
                let primal_residual = (primal_activity[i_row] + primal_value[i_var]).abs();
                max_primal_residual = f64_max_c(primal_residual, max_primal_residual);
            }
            for (residual, max_max, what) in [
                (max_primal_residual, &MAX_MAX_PRIMAL_RESIDUAL, "max primal residual"),
                (max_dual_residual, &MAX_MAX_DUAL_RESIDUAL, "max   dual residual"),
            ] {
                if residual > excessive_residual_error() {
                    value_adjective = "Excessive";
                    report_level = HighsLogType::kInfo;
                    return_status = debug_worse_status(HighsDebugStatus::kError, return_status);
                } else if residual > large_residual_error {
                    value_adjective = "Large";
                    report_level = HighsLogType::kDetailed;
                    return_status = debug_worse_status(HighsDebugStatus::kWarning, return_status);
                } else {
                    value_adjective = "OK";
                    report_level = HighsLogType::kVerbose;
                    return_status = debug_worse_status(HighsDebugStatus::kOk, return_status);
                }
                if residual > 2.0 * max_max.with(|c| c.get()) {
                    highs_log_dev(
                        lo,
                        report_level,
                        &format!(
                            "HEkk::debugSimplex - {message}: Iteration {iteration_count} {:<9} {what} = {}\n",
                            value_adjective,
                            gw(residual, 9)
                        ),
                    );
                    max_max.with(|c| c.set(residual));
                }
            }
            return_status
        }

        pub fn debug_updated_dual(&self, updated_dual: f64, computed_dual: f64) -> HighsDebugStatus {
            let options = self.options();
            if options.highs_debug_level < kHighsDebugLevelCheap {
                return HighsDebugStatus::kNotChecked;
            }
            let mut return_status = HighsDebugStatus::kOk;
            let updated_dual_absolute_error = (updated_dual - computed_dual).abs();
            let updated_dual_relative_error = updated_dual_absolute_error / f64_max_c(computed_dual.abs(), 1.0);
            let sign_error = updated_dual * computed_dual <= 0.0;
            let at_least_small_error = sign_error
                || updated_dual_absolute_error > updated_dual_small_absolute_error
                || updated_dual_relative_error > updated_dual_small_relative_error;
            if !at_least_small_error {
                return return_status;
            }
            let error_adjective;
            let mut report_level;
            if updated_dual_relative_error > updated_dual_large_relative_error()
                || updated_dual_absolute_error > updated_dual_large_absolute_error()
            {
                error_adjective = "Large";
                report_level = HighsLogType::kInfo;
                return_status = HighsDebugStatus::kLargeError;
            } else if updated_dual_relative_error > updated_dual_small_relative_error
                || updated_dual_absolute_error > updated_dual_small_absolute_error
            {
                error_adjective = "Small";
                report_level = HighsLogType::kDetailed;
                return_status = HighsDebugStatus::kSmallError;
            } else {
                error_adjective = "OK";
                report_level = HighsLogType::kVerbose;
                return_status = HighsDebugStatus::kOk;
            }
            if sign_error {
                report_level = HighsLogType::kInfo;
                return_status = HighsDebugStatus::kLargeError;
            }
            highs_log_dev(
                &options.log_options,
                report_level,
                &format!(
                    "UpdatedDual:  {:<9} absolute ({}) or relative ({}) error in updated dual value",
                    error_adjective,
                    gw(updated_dual_absolute_error, 9),
                    gw(updated_dual_relative_error, 9)
                ),
            );
            if sign_error {
                highs_log_dev(
                    &options.log_options,
                    report_level,
                    &format!(": Also sign error with ({}, {})\n", gw(updated_dual, 9), gw(computed_dual, 9)),
                );
            } else {
                highs_log_dev(&options.log_options, report_level, "\n");
            }
            return_status
        }

        pub fn debug_basis_consistent(&self) -> HighsDebugStatus {
            let options = self.options();
            if options.highs_debug_level < kHighsDebugLevelCheap {
                return HighsDebugStatus::kNotChecked;
            }
            let mut return_status = HighsDebugStatus::kOk;
            let lp = &self.lp_;
            let basis = &self.basis_;
            let lo = &options.log_options;
            if self.debug_nonbasic_flag_consistent() == HighsDebugStatus::kLogicalError {
                highs_log_dev(lo, HighsLogType::kError, "nonbasicFlag inconsistent\n");
                return_status = HighsDebugStatus::kLogicalError;
            }
            let right_size = basis.basicIndex_.len() as HighsInt == lp.num_row_;
            if !right_size {
                highs_log_dev(lo, HighsLogType::kError, "basicIndex size error\n");
                debug_assert!(right_size);
                return_status = HighsDebugStatus::kLogicalError;
            }
            let mut local_nonbasic_flag = basis.nonbasicFlag_.clone();
            for i_row in 0..lp.num_row_ as usize {
                let i_col = basis.basicIndex_[i_row];
                let flag = local_nonbasic_flag[i_col as usize];
                local_nonbasic_flag[i_col as usize] = -1;
                if flag != 0 {
                    if flag == kNonbasicFlagTrue {
                        highs_log_dev(
                            lo,
                            HighsLogType::kError,
                            &format!("Entry basicIndex_[{i_row}] = {i_col} is not basic\n"),
                        );
                    } else {
                        highs_log_dev(
                            lo,
                            HighsLogType::kError,
                            &format!("Entry basicIndex_[{i_row}] = {i_col} is already basic\n"),
                        );
                        debug_assert!(flag == -1);
                    }
                    debug_assert!(flag == 0);
                    return_status = HighsDebugStatus::kLogicalError;
                }
            }
            return_status
        }

        pub fn debug_nonbasic_flag_consistent(&self) -> HighsDebugStatus {
            let options = self.options();
            if options.highs_debug_level < kHighsDebugLevelCheap {
                return HighsDebugStatus::kNotChecked;
            }
            let mut return_status = HighsDebugStatus::kOk;
            let lp = &self.lp_;
            let basis = &self.basis_;
            let lo = &options.log_options;
            let num_tot = lp.num_col_ + lp.num_row_;
            let right_size = basis.nonbasicFlag_.len() as HighsInt == num_tot;
            if !right_size {
                highs_log_dev(lo, HighsLogType::kError, "nonbasicFlag size error\n");
                debug_assert!(right_size);
                return_status = HighsDebugStatus::kLogicalError;
            }
            let mut num_basic_variables: HighsInt = 0;
            for var in 0..num_tot as usize {
                if basis.nonbasicFlag_[var] == kNonbasicFlagFalse {
                    num_basic_variables += 1;
                } else {
                    debug_assert!(basis.nonbasicFlag_[var] == kNonbasicFlagTrue);
                }
            }
            if num_basic_variables != lp.num_row_ {
                highs_log_dev(
                    lo,
                    HighsLogType::kError,
                    &format!("nonbasicFlag has {}, not {} basic variables\n", num_basic_variables, lp.num_row_),
                );
                debug_assert!(false);
                return_status = HighsDebugStatus::kLogicalError;
            }
            return_status
        }

        pub fn debug_ok_for_solve(&self, algorithm: SimplexAlgorithm, phase: HighsInt) -> HighsDebugStatus {
            let options = self.options();
            if options.highs_debug_level < kHighsDebugLevelCheap {
                return HighsDebugStatus::kNotChecked;
            }
            let return_status = HighsDebugStatus::kOk;
            let status = &self.status_;
            let lo = &options.log_options;
            // Minimal check - just look at flags. This means we trust them!
            let ok = status.has_basis && status.has_ar_matrix && status.has_nla && status.has_invert;
            if !ok {
                let report = |flag: bool, name: &str| {
                    if !flag {
                        highs_log_dev(
                            lo,
                            HighsLogType::kError,
                            &format!("Not OK to solve since {name} = {}\n", flag as HighsInt),
                        );
                    }
                };
                report(status.has_basis, "status.has_basis");
                report(status.has_ar_matrix, "status.has_ar_matrix");
                report(status.has_nla, "status.has_nla");
                report(status.has_dual_steepest_edge_weights, "status.has_dual_steepest_edge_weights");
                report(status.has_invert, "status.has_invert");
            }
            if options.highs_debug_level < kHighsDebugLevelCostly {
                return return_status;
            }
            // Basis and data check
            if self.debug_basis_consistent() == HighsDebugStatus::kLogicalError {
                return HighsDebugStatus::kLogicalError;
            }
            // Check work cost, lower, upper and range
            if !self.debug_work_arrays_ok(algorithm, phase) {
                return HighsDebugStatus::kLogicalError;
            }
            let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
            for var in 0..num_tot {
                if self.basis_.nonbasicFlag_[var as usize] != 0 && !self.debug_one_nonbasic_move_vs_work_arrays_ok(var) {
                    return HighsDebugStatus::kLogicalError;
                }
            }
            return_status
        }

        pub fn debug_work_arrays_ok(&self, algorithm: SimplexAlgorithm, phase: HighsInt) -> bool {
            let lp = &self.lp_;
            let info = &self.info_;
            let lo = &self.options().log_options;
            let mut ok = true;
            let dual_phase1 = algorithm == SimplexAlgorithm::kDual && phase == 1;
            let primal_phase1 = algorithm == SimplexAlgorithm::kPrimal && phase == 1;
            let err = |text: String| highs_log_dev(lo, HighsLogType::kError, &text);
            if !(dual_phase1 || info.bounds_perturbed) {
                for col in 0..lp.num_col_ as usize {
                    let var = col;
                    if !highs_is_infinity(-info.workLower_[var]) {
                        let lp_lower = info.workLower_[var];
                        ok = lp_lower == lp.col_lower_[col];
                        if !ok {
                            err(format!(
                                "For col {col}, info.workLower_ should be {} but is {}\n",
                                g(lp.col_lower_[col]),
                                g(lp_lower)
                            ));
                            return ok;
                        }
                    }
                    if !highs_is_infinity(info.workUpper_[var]) {
                        let lp_upper = info.workUpper_[var];
                        ok = lp_upper == lp.col_upper_[col];
                        if !ok {
                            err(format!(
                                "For col {col}, info.workUpper_ should be {} but is {}\n",
                                g(lp.col_upper_[col]),
                                g(lp_upper)
                            ));
                            return ok;
                        }
                    }
                }
                for row in 0..lp.num_row_ as usize {
                    let var = lp.num_col_ as usize + row;
                    if !highs_is_infinity(-info.workLower_[var]) {
                        let lp_lower = info.workLower_[var];
                        ok = lp_lower == -lp.row_upper_[row];
                        if !ok {
                            err(format!(
                                "For row {row}, info.workLower_ should be {} but is {}\n",
                                g(-lp.row_upper_[row]),
                                g(lp_lower)
                            ));
                            return ok;
                        }
                    }
                    if !highs_is_infinity(info.workUpper_[var]) {
                        let lp_upper = info.workUpper_[var];
                        ok = lp_upper == -lp.row_lower_[row];
                        if !ok {
                            err(format!(
                                "For row {row}, info.workUpper_ should be {} but is {}\n",
                                g(-lp.row_lower_[row]),
                                g(lp_upper)
                            ));
                            return ok;
                        }
                    }
                }
                let num_tot = (lp.num_col_ + lp.num_row_) as usize;
                for var in 0..num_tot {
                    ok = info.workRange_[var] == (info.workUpper_[var] - info.workLower_[var]);
                    if !ok {
                        err(format!(
                            "For variable {var}, info.workRange_ should be {} = {} - {} but is {}\n",
                            g(info.workUpper_[var] - info.workLower_[var]),
                            g(info.workUpper_[var]),
                            g(info.workLower_[var]),
                            g(info.workRange_[var])
                        ));
                        return ok;
                    }
                }
            }
            let costs_changed = info.costs_perturbed || info.costs_shifted;
            if !(primal_phase1 || self.model_status_ == HighsModelStatus::kInfeasible || costs_changed) {
                let sense = lp.sense_ as HighsInt as f64;
                for col in 0..lp.num_col_ as usize {
                    let work_cost = info.workCost_[col];
                    let ok_cost = sense * lp.col_cost_[col];
                    ok = work_cost == ok_cost;
                    if !ok {
                        err(format!(
                            "For col {col}, info.workCost_ should be {} but is {}\n",
                            g(ok_cost),
                            g(work_cost)
                        ));
                        return ok;
                    }
                }
                for row in 0..lp.num_row_ as usize {
                    let var = lp.num_col_ as usize + row;
                    ok = info.workCost_[var] == 0.0;
                    if !ok {
                        err(format!(
                            "For row {row}, info.workCost_ should be zero but is {}\n",
                            g(info.workCost_[var])
                        ));
                        return ok;
                    }
                }
            }
            debug_assert!(ok);
            ok
        }

        pub fn debug_one_nonbasic_move_vs_work_arrays_ok(&self, var: HighsInt) -> bool {
            let lp = &self.lp_;
            let info = &self.info_;
            let basis = &self.basis_;
            let lo = &self.options().log_options;
            debug_assert!(var >= 0);
            debug_assert!(var < lp.num_col_ + lp.num_row_);
            let v = var as usize;
            if basis.nonbasicFlag_[v] == 0 {
                return true;
            }
            let lower = info.workLower_[v];
            let upper = info.workUpper_[v];
            let value = info.workValue_[v];
            let mv = basis.nonbasicMove_[v];
            let nc = lp.num_col_;
            let err = |text: String| highs_log_dev(lo, HighsLogType::kError, &text);
            let g11 = |x: f64| gw(x, 11);
            let ok;
            if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    if lower == upper {
                        if mv != kNonbasicMoveZe {
                            err(format!(
                                "Fixed variable {var} (lp.num_col_ = {nc}) [{}, {}, {}] so nonbasic move should be zero but is {mv}\n",
                                g11(lower), g11(value), g11(upper)
                            ));
                            return false;
                        }
                        ok = value == lower;
                        if !ok {
                            err(format!(
                                "Fixed variable {var} (lp.num_col_ = {nc}) so info.work value should be {} but is {}\n",
                                g(lower), g(value)
                            ));
                            return ok;
                        }
                    } else {
                        if !(mv == kNonbasicMoveUp || mv == kNonbasicMoveDn) {
                            err(format!(
                                "Boxed variable {var} (lp.num_col_ = {nc}) [{}, {}, {}] range {} so nonbasic move should be up/down but is  {mv}\n",
                                g11(lower), g11(value), g11(upper), g(upper - lower)
                            ));
                            return false;
                        }
                        if mv == kNonbasicMoveUp {
                            ok = value == lower;
                            if !ok {
                                err(format!(
                                    "Boxed variable {var} (lp.num_col_ = {nc}) with kNonbasicMoveUp so work value should be {} but is {}\n",
                                    g(lower), g(value)
                                ));
                                return ok;
                            }
                        } else {
                            ok = value == upper;
                            if !ok {
                                err(format!(
                                    "Boxed variable {var} (lp.num_col_ = {nc}) with kNonbasicMoveDn so work value should be {} but is {}\n",
                                    g(upper), g(value)
                                ));
                                return ok;
                            }
                        }
                    }
                } else {
                    if mv != kNonbasicMoveUp {
                        err(format!(
                            "Finite lower bound and infinite upper bound variable {var} (lp.num_col_ = {nc}) [{}, {}, {}] so nonbasic move should be up={:2} but is  {mv}\n",
                            g11(lower), g11(value), g11(upper), kNonbasicMoveUp
                        ));
                        return false;
                    }
                    ok = value == lower;
                    if !ok {
                        err(format!(
                            "Finite lower bound and infinite upper bound variable {var} (lp.num_col_ = {nc}) so work value should be {} but is {}\n",
                            g(lower), g(value)
                        ));
                        return ok;
                    }
                }
            } else if !highs_is_infinity(upper) {
                if mv != kNonbasicMoveDn {
                    err(format!(
                        "Finite upper bound and infinite lower bound variable {var} (lp.num_col_ = {nc}) [{}, {}, {}] so nonbasic move should be down but is  {mv}\n",
                        g11(lower), g11(value), g11(upper)
                    ));
                    return false;
                }
                ok = value == upper;
                if !ok {
                    err(format!(
                        "Finite upper bound and infinite lower bound variable {var} (lp.num_col_ = {nc}) so work value should be {} but is {}\n",
                        g(upper), g(value)
                    ));
                    return ok;
                }
            } else {
                if mv != kNonbasicMoveZe {
                    err(format!(
                        "Free variable {var} (lp.num_col_ = {nc}) [{}, {}, {}] so nonbasic move should be zero but is  {mv}\n",
                        g11(lower), g11(value), g11(upper)
                    ));
                    return false;
                }
                ok = value == 0.0;
                if !ok {
                    err(format!(
                        "Free variable {var} (lp.num_col_ = {nc}) so work value should be zero but is {}\n",
                        g(value)
                    ));
                    return ok;
                }
            }
            debug_assert!(ok);
            ok
        }

        pub fn debug_nonbasic_free_column_set(&self, num_free_col: HighsInt, nonbasic_free_col_set: &HSet) -> HighsDebugStatus {
            let options = self.options();
            if options.highs_debug_level < kHighsDebugLevelCheap {
                return HighsDebugStatus::kNotChecked;
            }
            let lp = &self.lp_;
            let info = &self.info_;
            let basis = &self.basis_;
            let lo = &options.log_options;
            let num_tot = (lp.num_col_ + lp.num_row_) as usize;
            let info_log = |text: String| highs_log_dev(lo, HighsLogType::kInfo, &text);
            let mut check_num_free_col: HighsInt = 0;
            for i_var in 0..num_tot {
                if info.workLower_[i_var] <= -kHighsInf && info.workUpper_[i_var] >= kHighsInf {
                    check_num_free_col += 1;
                }
            }
            if check_num_free_col != num_free_col {
                info_log(format!(
                    "NonbasicFreeColumnData: Number of free columns should be {check_num_free_col}, not {num_free_col}\n"
                ));
                return HighsDebugStatus::kLogicalError;
            }
            if num_free_col == 0 {
                return HighsDebugStatus::kOk;
            }
            if !nonbasic_free_col_set.debug() {
                info_log("NonbasicFreeColumnData: HSet error\n".to_string());
                return HighsDebugStatus::kLogicalError;
            }
            let nonbasic_free = |i_var: usize| {
                basis.nonbasicFlag_[i_var] == kNonbasicFlagTrue
                    && info.workLower_[i_var] <= -kHighsInf
                    && info.workUpper_[i_var] >= kHighsInf
            };
            let num_nonbasic_free_col = nonbasic_free_col_set.count();
            let check_num_nonbasic_free_col = (0..num_tot).filter(|&i| nonbasic_free(i)).count() as HighsInt;
            if check_num_nonbasic_free_col != num_nonbasic_free_col {
                info_log(format!(
                    "NonbasicFreeColumnData: Set should have {check_num_nonbasic_free_col} entries, not {num_nonbasic_free_col}\n"
                ));
                return HighsDebugStatus::kLogicalError;
            }
            let entry = nonbasic_free_col_set.entry();
            for ix in 0..num_nonbasic_free_col as usize {
                let i_var = entry[ix] as usize;
                if !nonbasic_free(i_var) {
                    info_log(format!(
                        "NonbasicFreeColumnData: Variable {i_var} in nonbasic free set has nonbasicFlag = {} and bounds [{}, {}]\n",
                        basis.nonbasicFlag_[i_var],
                        g(info.workLower_[i_var]),
                        g(info.workUpper_[i_var])
                    ));
                    return HighsDebugStatus::kLogicalError;
                }
            }
            HighsDebugStatus::kOk
        }

        pub fn dev_debug_dual_steepest_edge_weights(&mut self, _message: &str) -> HighsDebugStatus {
            // The C++ check_dual_edge_weights is const false
            self.debug_dual_steepest_edge_weights(-1)
        }

        /// alt_debug_level: -1 for the options' level
        pub fn debug_dual_steepest_edge_weights(&mut self, alt_debug_level: HighsInt) -> HighsDebugStatus {
            let use_debug_level =
                if alt_debug_level >= 0 { alt_debug_level } else { self.options().highs_debug_level };
            if use_debug_level < kHighsDebugLevelCostly {
                return HighsDebugStatus::kNotChecked;
            }
            let num_row = self.lp_.num_row_;
            let mut dual_steepest_edge_weight_norm = 0.0;
            let mut dual_steepest_edge_weight_error = 0.0;
            let num_check_weight;
            if use_debug_level < kHighsDebugLevelExpensive {
                for i_row in 0..num_row as usize {
                    dual_steepest_edge_weight_norm += self.dual_edge_weight_[i_row].abs();
                }
                // Just check a few weights
                num_check_weight = (1 as HighsInt).max((10 as HighsInt).min(num_row / 10));
                let mut row_ep = HVector::default();
                row_ep.setup(num_row);
                for _ in 0..num_check_weight {
                    let i_row = self.random_.integer_sup(num_row);
                    let true_weight = self.compute_dual_steepest_edge_weight(i_row, &mut row_ep);
                    dual_steepest_edge_weight_error += (self.dual_edge_weight_[i_row as usize] - true_weight).abs();
                }
            } else {
                // Check all weights
                num_check_weight = num_row;
                let updated_dual_edge_weight = self.dual_edge_weight_.clone();
                self.compute_dual_steepest_edge_weights(false);
                for i_row in 0..num_row as usize {
                    dual_steepest_edge_weight_norm += self.dual_edge_weight_[i_row].abs();
                    dual_steepest_edge_weight_error +=
                        (updated_dual_edge_weight[i_row] - self.dual_edge_weight_[i_row]).abs();
                }
                self.dual_edge_weight_ = updated_dual_edge_weight;
            }
            debug_assert!(dual_steepest_edge_weight_norm > 0.0);
            let relative_error = dual_steepest_edge_weight_error / dual_steepest_edge_weight_norm;
            let large_relative_dual_steepest_edge_weight_error = 1e-3;
            if relative_error > 10.0 * self.debug_max_relative_dual_steepest_edge_weight_error {
                let lo = &self.options().log_options;
                highs_log_dev(
                    lo,
                    HighsLogType::kInfo,
                    &format!(
                        "Call {:2}; Tick {:8}: ",
                        self.debug_solve_call_num_, self.debug_initial_build_synthetic_tick_
                    ),
                );
                highs_log_dev(
                    lo,
                    HighsLogType::kInfo,
                    &format!(
                        "HEkk::debugDualSteepestEdgeWeights   Iteration {:5}: Checked {:2} weights: error = {}; norm = {}; relative error = {}\n",
                        self.iteration_count_,
                        num_check_weight,
                        gw(dual_steepest_edge_weight_error, 10),
                        gw(dual_steepest_edge_weight_norm, 10),
                        gw(relative_error, 10)
                    ),
                );
                self.debug_max_relative_dual_steepest_edge_weight_error = relative_error;
                if relative_error > large_relative_dual_steepest_edge_weight_error {
                    return HighsDebugStatus::kLargeError;
                }
            }
            HighsDebugStatus::kOk
        }
    }

    /// std::max(a, b) for doubles
    fn f64_max_c(a: f64, b: f64) -> f64 {
        if a < b { b } else { a }
    }
}
