//! Port of `highs/presolve/PresolveComponent.cpp`, `highs/presolve/PresolveComponent.h`.
//!
//! The C++ derives these from `HighsComponentData`, `HighsComponentInfo` and
//! `HighsComponent`, which hold only `is_valid` flags that nothing reads
//! through the base; the derived structs hold their own `is_valid`.
use crate::lp_data::h_const::{HighsPostsolveStatus, HighsPresolveStatus};
use crate::lp_data::h_struct::{HighsBasis, HighsPresolveLog, HighsSolution};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;

#[derive(Clone, Debug, Default)]
pub struct PresolveComponentData {
    pub is_valid: bool,
    pub reduced_lp_: HighsLp,
    pub post_solve_stack: HighsPostsolveStack,
    pub recovered_solution_: HighsSolution,
    pub recovered_basis_: HighsBasis,
    pub presolve_log_: HighsPresolveLog,
}

impl PresolveComponentData {
    pub fn clear(&mut self) {
        self.is_valid = false;

        self.post_solve_stack = HighsPostsolveStack::default();

        self.reduced_lp_.clear();
        self.recovered_solution_.clear();
        self.recovered_basis_.clear();
    }
}

/// HighsComponentInfo is a placeholder for details we want to query from outside
/// of HiGHS like execution information. Times are recorded at the end of
/// Highs::run()
#[derive(Clone, Debug, Default)]
pub struct PresolveComponentInfo {
    pub is_valid: bool,
    pub n_rows_removed: HighsInt,
    pub n_cols_removed: HighsInt,
    pub n_nnz_removed: HighsInt,

    pub presolve_time: f64,
    pub postsolve_time: f64,
}

pub struct PresolveComponent {
    pub info_: PresolveComponentInfo,
    pub data_: PresolveComponentData,
    /// SAFETY: points at the options of the `Highs` that owns this component,
    /// which outlives it; set before `run`.
    pub options_: *const HighsOptions,
    /// SAFETY: points at the timer of the `Highs` that owns this component,
    /// set by `init`; the `Highs` outlives it.
    pub timer: *mut HighsTimer,

    pub presolve_status_: HighsPresolveStatus,
    pub postsolve_status_: HighsPostsolveStatus,
}

impl Default for PresolveComponent {
    fn default() -> Self {
        PresolveComponent {
            info_: PresolveComponentInfo::default(),
            data_: PresolveComponentData::default(),
            options_: std::ptr::null(),
            timer: std::ptr::null_mut(),
            presolve_status_: HighsPresolveStatus::kNotPresolved,
            postsolve_status_: HighsPostsolveStatus::kNotPresolved,
        }
    }
}

impl PresolveComponent {
    pub fn clear(&mut self) {
        self.data_.clear();
    }

    pub fn init(&mut self, lp: &HighsLp, timer: &mut HighsTimer, mip: bool) -> HighsStatus {
        self.data_
            .post_solve_stack
            .initialize_index_maps(lp.num_row_, lp.num_col_);
        self.data_.reduced_lp_ = lp.clone();
        self.timer = timer;
        HighsStatus::kOk
    }

    pub fn run(&mut self) -> HighsPresolveStatus {
        let mut presolve = super::h_presolve::HPresolve::default();
        // SAFETY: Highs sets both pointers before calling run and owns them throughout.
        let (options, timer) = unsafe { (self.options_.as_ref().unwrap(), self.timer.as_mut()) };
        presolve.set_input(
            &mut self.data_.reduced_lp_,
            options,
            options.presolve_reduction_limit,
            timer,
        );
        presolve.run(&mut self.data_.post_solve_stack);
        self.presolve_status_ = presolve.get_presolve_status();
        if !presolve.failed() {
            self.data_.presolve_log_ = presolve.analysis_.presolve_log_;
        }
        self.presolve_status_
    }

    pub fn get_reduced_problem(&mut self) -> &mut HighsLp {
        &mut self.data_.reduced_lp_
    }

    pub fn get_presolve_log(&mut self) -> &mut HighsPresolveLog {
        &mut self.data_.presolve_log_
    }
}
