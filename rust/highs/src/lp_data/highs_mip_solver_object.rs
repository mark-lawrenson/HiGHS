//! Port of `highs/lp_data/HighsMipSolverObject.h`.
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::{HighsObjectiveSolution, HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;

pub struct HighsMipSolverObject<'a> {
    pub lp_: &'a HighsLp,
    pub solution_: &'a mut HighsSolution,
    pub saved_objective_and_solution_: &'a mut Vec<HighsObjectiveSolution>,
    pub highs_info_: &'a mut HighsInfo,
    pub callback_: &'a mut HighsCallback,
    pub options_: &'a mut HighsOptions,
    pub profiling_: &'a mut HighsProfiling,
    pub model_status_: HighsModelStatus,
}

impl<'a> HighsMipSolverObject<'a> {
    pub fn new(
        lp: &'a HighsLp,
        solution: &'a mut HighsSolution,
        saved_objective_and_solution: &'a mut Vec<HighsObjectiveSolution>,
        highs_info: &'a mut HighsInfo,
        callback: &'a mut HighsCallback,
        options: &'a mut HighsOptions,
        profiling: &'a mut HighsProfiling,
    ) -> Self {
        HighsMipSolverObject {
            lp_: lp,
            solution_: solution,
            saved_objective_and_solution_: saved_objective_and_solution,
            highs_info_: highs_info,
            callback_: callback,
            options_: options,
            profiling_: profiling,
            model_status_: HighsModelStatus::kNotset,
        }
    }
}
