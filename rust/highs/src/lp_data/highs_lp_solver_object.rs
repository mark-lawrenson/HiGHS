//! Port of `highs/lp_data/HighsLpSolverObject.h`.
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::h_ekk::HEkk;
use crate::util::highs_timer::HighsTimer;

/// Disjoint parts of Highs borrowed for one LP operation.
pub struct HighsLpSolverObject<'a> {
    pub lp_: &'a mut HighsLp,
    pub basis_: &'a mut HighsBasis,
    pub solution_: &'a mut HighsSolution,
    pub highs_info_: &'a mut HighsInfo,
    pub ekk_instance_: &'a mut HEkk,
    pub callback_: &'a mut HighsCallback,
    pub options_: &'a mut HighsOptions,
    pub timer_: &'a mut HighsTimer,
    pub profiling_: Option<&'a mut HighsProfiling>,
    pub model_status_: HighsModelStatus,
}

impl<'a> HighsLpSolverObject<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lp: &'a mut HighsLp,
        basis: &'a mut HighsBasis,
        solution: &'a mut HighsSolution,
        highs_info: &'a mut HighsInfo,
        ekk_instance: &'a mut HEkk,
        callback: &'a mut HighsCallback,
        options: &'a mut HighsOptions,
        timer: &'a mut HighsTimer,
    ) -> Self {
        HighsLpSolverObject {
            lp_: lp,
            basis_: basis,
            solution_: solution,
            highs_info_: highs_info,
            ekk_instance_: ekk_instance,
            callback_: callback,
            options_: options,
            timer_: timer,
            profiling_: None,
            model_status_: HighsModelStatus::kNotset,
        }
    }
}
