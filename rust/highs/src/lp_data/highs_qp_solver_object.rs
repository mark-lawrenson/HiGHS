//! Port of `highs/lp_data/HighsQpSolverObject.h`.
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::model::highs_model::HighsModel;
use crate::util::highs_timer::HighsTimer;

// SAFETY: Highs owns the referenced members and keeps them in place for the solve.
pub struct HighsQpSolverObject {
    pub model_: *mut HighsModel,
    pub basis_: *mut HighsBasis,
    pub solution_: *mut HighsSolution,
    pub highs_info_: *mut HighsInfo,
    pub callback_: *mut HighsCallback,
    pub options_: *mut HighsOptions,
    pub timer_: *mut HighsTimer,
    pub profiling_: *mut HighsProfiling,
    pub model_status_: HighsModelStatus,
}

impl HighsQpSolverObject {
    pub fn new(
        model: &mut HighsModel,
        basis: &mut HighsBasis,
        solution: &mut HighsSolution,
        highs_info: &mut HighsInfo,
        callback: &mut HighsCallback,
        options: &mut HighsOptions,
        timer: &mut HighsTimer,
    ) -> Self {
        Self {
            model_: model,
            basis_: basis,
            solution_: solution,
            highs_info_: highs_info,
            callback_: callback,
            options_: options,
            timer_: timer,
            profiling_: std::ptr::null_mut(),
            model_status_: HighsModelStatus::kNotset,
        }
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        assert!(!profiling.is_null());
        self.profiling_ = profiling;
    }
}
