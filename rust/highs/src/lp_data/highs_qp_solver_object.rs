//! Port of `highs/lp_data/HighsQpSolverObject.h`.
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::model::highs_model::HighsModel;
use crate::util::highs_timer::HighsTimer;

pub struct HighsQpSolverObject<'a> {
    pub model_: &'a mut HighsModel,
    pub basis_: &'a mut HighsBasis,
    pub solution_: &'a mut HighsSolution,
    pub highs_info_: &'a mut HighsInfo,
    pub callback_: &'a mut HighsCallback,
    pub options_: &'a HighsOptions,
    pub timer_: &'a HighsTimer,
    pub profiling_: &'a mut HighsProfiling,
    pub model_status_: HighsModelStatus,
}

impl<'a> HighsQpSolverObject<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a mut HighsModel,
        basis: &'a mut HighsBasis,
        solution: &'a mut HighsSolution,
        highs_info: &'a mut HighsInfo,
        callback: &'a mut HighsCallback,
        options: &'a HighsOptions,
        timer: &'a HighsTimer,
        profiling: &'a mut HighsProfiling,
    ) -> Self {
        Self {
            model_: model,
            basis_: basis,
            solution_: solution,
            highs_info_: highs_info,
            callback_: callback,
            options_: options,
            timer_: timer,
            profiling_: profiling,
            model_status_: HighsModelStatus::kNotset,
        }
    }
}
