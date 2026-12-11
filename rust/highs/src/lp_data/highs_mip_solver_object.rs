//! Port of `highs/lp_data/HighsMipSolverObject.h`.
//!
//! As HighsLpSolverObject: the C++ references are raw pointers to members
//! of the Highs that builds the object on the stack for one solve.
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::{HighsObjectiveSolution, HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_timer::HighsTimer;

pub struct HighsMipSolverObject {
    pub lp_: *mut HighsLp,
    pub solution_: *mut HighsSolution,
    pub saved_objective_and_solution_: *mut Vec<HighsObjectiveSolution>,
    pub highs_info_: *mut HighsInfo,
    pub callback_: *mut HighsCallback,
    pub options_: *mut HighsOptions,
    pub timer_: *mut HighsTimer,
    pub profiling_: *mut HighsProfiling,
    pub model_status_: HighsModelStatus,
}

impl HighsMipSolverObject {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lp: &mut HighsLp,
        solution: &mut HighsSolution,
        saved_objective_and_solution: &mut Vec<HighsObjectiveSolution>,
        highs_info: &mut HighsInfo,
        callback: &mut HighsCallback,
        options: &mut HighsOptions,
        timer: &mut HighsTimer,
    ) -> Self {
        HighsMipSolverObject {
            lp_: lp,
            solution_: solution,
            saved_objective_and_solution_: saved_objective_and_solution,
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
