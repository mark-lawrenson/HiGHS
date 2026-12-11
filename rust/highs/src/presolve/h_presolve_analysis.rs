//! Port of `highs/presolve/HPresolveAnalysis.cpp`, `highs/presolve/HPresolveAnalysis.h`.
//!
//! The C++ holds pointers to HPresolve's `numDeletedRows` and
//! `numDeletedCols`; here HPresolve passes their values to the calls that read
//! them. The presolve time analysis (`highs_analysis_level` with
//! kHighsAnalysisLevelPresolveTime) only prints, and its clocks are not set up.

use crate::io::highs_io::{highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsPresolveLog, HighsPresolveRuleLog};
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_model_utils::util_presolve_rule_type_to_string;
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;

impl HighsPresolveLog {
    pub fn clear(&mut self) {
        self.rule.resize(kPresolveRuleCount as usize, HighsPresolveRuleLog::default());
        for r in self.rule.iter_mut() {
            r.call = 0;
            r.col_removed = 0;
            r.row_removed = 0;
        }
    }
}

pub struct HPresolveAnalysis {
    // SAFETY: the timer, model and options are HPresolve's inputs, owned by
    // its caller for the whole presolve.
    pub timer_: *mut HighsTimer,
    pub model: *const HighsLp,
    pub options: *const HighsOptions,

    // store original problem sizes for reference
    pub original_num_col_: HighsInt,
    pub original_num_row_: HighsInt,

    pub allow_logging_: bool,
    pub logging_on_: bool,
    pub called_analyse_presolve_rule_log_: bool,

    pub log_rule_type_: HighsInt,
    pub num_deleted_rows0_: HighsInt,
    pub num_deleted_cols0_: HighsInt,
    pub presolve_log_: HighsPresolveLog,

    pub presolve_clocks_: Option<HighsTimerClock>,
    pub analyse_presolve_time_: bool,
}

impl Default for HPresolveAnalysis {
    fn default() -> Self {
        HPresolveAnalysis {
            timer_: std::ptr::null_mut(),
            model: std::ptr::null(),
            options: std::ptr::null(),
            original_num_col_: 0,
            original_num_row_: 0,
            allow_logging_: false,
            logging_on_: false,
            called_analyse_presolve_rule_log_: false,
            log_rule_type_: 0,
            num_deleted_rows0_: 0,
            num_deleted_cols0_: 0,
            presolve_log_: HighsPresolveLog::default(),
            presolve_clocks_: None,
            analyse_presolve_time_: false,
        }
    }
}

impl HPresolveAnalysis {
    fn model(&self) -> &HighsLp {
        // SAFETY: see the field.
        unsafe { &*self.model }
    }
    fn options(&self) -> &HighsOptions {
        // SAFETY: see the field.
        unsafe { &*self.options }
    }

    pub fn setup(&mut self, model: *const HighsLp, options: *const HighsOptions, timer: *mut HighsTimer) {
        self.model = model;
        self.options = options;
        self.timer_ = timer;
        let (is_mip, num_col, num_row) = {
            let m = self.model();
            (m.is_mip(), m.num_col_, m.num_row_)
        };
        // SAFETY: see the field; the options are not part of `self`.
        let opts: &HighsOptions = unsafe { &*self.options };
        let lp_presolve = !is_mip || opts.solve_relaxation;
        self.analyse_presolve_time_ =
            (kHighsAnalysisLevelPresolveTime & opts.highs_analysis_level) != 0 && lp_presolve;

        // Allow logging if option is set and LP presolve is being used
        self.allow_logging_ = opts.presolve_rule_logging && lp_presolve;
        self.logging_on_ = self.allow_logging_;
        self.called_analyse_presolve_rule_log_ = false;
        self.log_rule_type_ = kPresolveRuleIllegal;
        self.reset_num_deleted();
        self.presolve_log_.clear();
        self.original_num_col_ = num_col;
        self.original_num_row_ = num_row;
    }

    pub fn reset_num_deleted(&mut self) {
        self.num_deleted_rows0_ = 0;
        self.num_deleted_cols0_ = 0;
    }

    pub fn start_presolve_rule_log(&mut self, rule_type: HighsInt, num_deleted_rows: HighsInt, num_deleted_cols: HighsInt) {
        debug_assert!(self.logging_on_);
        debug_assert!(rule_type >= kPresolveRuleMin && rule_type <= kPresolveRuleMax);
        // Prevent any future calls to "start" until logging is on again
        self.logging_on_ = false;
        self.presolve_log_.rule[rule_type as usize].call += 1;
        // Check that stop has been called since the last start
        debug_assert!(self.log_rule_type_ == kPresolveRuleIllegal);
        self.log_rule_type_ = rule_type;
        // Check that no un-logged reductions have been performed
        if self.num_deleted_rows0_ != num_deleted_rows || self.num_deleted_cols0_ != num_deleted_cols {
            println!(
                "ERROR: Model {}: {} = num_deleted_rows0_ != *numDeletedRows = {} ||{} = num_deleted_cols0_ != *numDeletedCols = {}",
                self.model().model_name_,
                self.num_deleted_rows0_,
                num_deleted_rows,
                self.num_deleted_cols0_,
                num_deleted_cols
            );
        }
        debug_assert!(self.num_deleted_rows0_ == num_deleted_rows);
        debug_assert!(self.num_deleted_cols0_ == num_deleted_cols);
        self.num_deleted_rows0_ = num_deleted_rows;
        self.num_deleted_cols0_ = num_deleted_cols;
    }

    /// `stopPresolveRuleLog(rule_type = -1)`.
    pub fn stop_presolve_rule_log(&mut self, rule_type: HighsInt, num_deleted_rows: HighsInt, num_deleted_cols: HighsInt) {
        if rule_type < 0 {
            // Called from HPRESOLVE_CHECKED_CALL: nothing to do unless a rule
            // is being logged
            if self.log_rule_type_ == kPresolveRuleIllegal {
                return;
            }
            debug_assert!(!self.logging_on_);
            self.logging_on_ = true;
        }
        debug_assert!(self.logging_on_);
        let use_rule_type = if rule_type >= 0 { rule_type } else { self.log_rule_type_ } as usize;
        let num_removed_row = num_deleted_rows - self.num_deleted_rows0_;
        let num_removed_col = num_deleted_cols - self.num_deleted_cols0_;
        debug_assert!(num_removed_row >= 0);
        debug_assert!(num_removed_col >= 0);
        self.presolve_log_.rule[use_rule_type].col_removed += num_removed_col;
        self.presolve_log_.rule[use_rule_type].row_removed += num_removed_row;

        self.log_rule_type_ = kPresolveRuleIllegal;
        self.num_deleted_rows0_ = num_deleted_rows;
        self.num_deleted_cols0_ = num_deleted_cols;
    }

    pub fn analyse_presolve_rule_log(&mut self, report: bool, num_deleted_rows: HighsInt, num_deleted_cols: HighsInt) -> bool {
        if !self.allow_logging_ {
            return true;
        }
        if self.called_analyse_presolve_rule_log_ {
            return true;
        }
        if report {
            self.called_analyse_presolve_rule_log_ = true;
        }
        let log_options = &self.options().log_options;
        let mut sum_removed_row: HighsInt = 0;
        let mut sum_removed_col: HighsInt = 0;
        for rule_type in kPresolveRuleMin..kPresolveRuleCount {
            sum_removed_row += self.presolve_log_.rule[rule_type as usize].row_removed;
            sum_removed_col += self.presolve_log_.rule[rule_type as usize].col_removed;
        }
        if report && sum_removed_row + sum_removed_col != 0 {
            let rule = "-------------------------------------------------------";
            highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", rule));
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!("{:<25}      Rows      Cols     Calls\n", "Presolve rule removed"),
            );
            highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", rule));
            for k in kPresolveRuleMin..kPresolveRuleCount {
                // Hack so that initial logging is of initial sweep
                let rule_type = if k == 0 {
                    kPresolveRuleInitialSweep
                } else if k <= kPresolveRuleInitialSweep {
                    k - 1
                } else {
                    k
                };
                let r = &self.presolve_log_.rule[rule_type as usize];
                if r.call != 0 || r.row_removed != 0 || r.col_removed != 0 {
                    highs_log_user(
                        log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "{:<25} {:>9} {:>9} {:>9}\n",
                            util_presolve_rule_type_to_string(rule_type),
                            r.row_removed,
                            r.col_removed,
                            r.call
                        ),
                    );
                }
            }
            highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", rule));
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!("{:<25} {:>9} {:>9}\n", "Total reductions", sum_removed_row, sum_removed_col),
            );
            highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", rule));
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!("{:<25} {:>9} {:>9}\n", "Original  model", self.original_num_row_, self.original_num_col_),
            );
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "{:<25} {:>9} {:>9}\n",
                    "Presolved model",
                    self.original_num_row_ - sum_removed_row,
                    self.original_num_col_ - sum_removed_col
                ),
            );
            highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", rule));
        }
        if self.original_num_row_ == self.model().num_row_ && self.original_num_col_ == self.model().num_col_ {
            if sum_removed_row != num_deleted_rows {
                highs_log_dev(
                    log_options,
                    HighsLogType::kError,
                    &format!("{} = sum_removed_row != numDeletedRows = {}\n", sum_removed_row, num_deleted_rows),
                );
                debug_assert!(sum_removed_row == num_deleted_rows);
                return false;
            }
            if sum_removed_col != num_deleted_cols {
                highs_log_dev(
                    log_options,
                    HighsLogType::kError,
                    &format!("{} = sum_removed_col != numDeletedCols = {}\n", sum_removed_col, num_deleted_cols),
                );
                debug_assert!(sum_removed_col == num_deleted_cols);
                return false;
            }
        }
        true
    }

    /// `presolveTimerStart`: the presolve clocks are not set up (see the
    /// module comment), so this only reads the flag, as the C++ does first.
    pub fn presolve_timer_start(&self, _presolve_clock: HighsInt) {
        if !self.analyse_presolve_time_ {
            return;
        }
    }

    pub fn presolve_timer_stop(&self, _presolve_clock: HighsInt) {
        if !self.analyse_presolve_time_ {
            return;
        }
    }

    pub fn report_presolve_timer(&mut self) {
        if !self.analyse_presolve_time_ {
            return;
        }
    }
}
