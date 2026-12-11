//! Port of `highs/simplex/HEkkDebug.cpp`.
//!
//! The methods the solve path calls. The rest of the file follows.
use crate::io::highs_io::{c_format_g, highs_log_dev, kHighsLogDevLevelInfo, kHighsLogDevLevelVerbose};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::simplex::h_ekk::HEkk;
use crate::util::highs_int::HighsInt;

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

    /// Reached only when debug_solve_report_ is set, which the constants
    /// in debug_initialise (from solve call -12) never do.
    pub fn debug_reporting(&mut self, _save_mod_recover: HighsInt, _log_dev_level: HighsInt) {
        unreachable!("HEkk::debugReporting: debug_solve_report_ is never set")
    }

    /// Reached only when time_report_ is set, which the constants in
    /// debug_initialise (solve call -1) never do.
    pub fn time_reporting(&mut self, _save_mod_recover: HighsInt) {
        unreachable!("HEkk::timeReporting: time_report_ is never set")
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
        todo!()
    }
}
