//! Port of `highs/pdlp/HiPdlpWrapper.cpp`, `highs/pdlp/HiPdlpWrapper.h`.

use super::hipdlp::pdhg::PDLPSolver;
use crate::lp_data::{
    highs_lp_solver_object::HighsLpSolverObject, highs_solution::reset_model_status_and_highs_info,
    highs_status::HighsStatus,
};

pub fn solve_lp_hi_pdlp(s: &mut HighsLpSolverObject) -> HighsStatus {
    reset_model_status_and_highs_info(s);
    let mut solver = PDLPSolver::preprocess_lp(s.lp_, s.options_);
    let status = solver.solve(s.options_, s.timer_, s.callback_);
    let Some(sol) = solver.postprocess(s.lp_) else {
        return HighsStatus::kError;
    };
    s.highs_info_.pdlp_iteration_count = solver.iter;
    s.model_status_ = status;
    *s.solution_ = sol;
    s.basis_.valid = false;
    HighsStatus::kOk
}
