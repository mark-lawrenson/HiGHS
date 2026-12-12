//! Port of `highs/pdlp/HiPdlpWrapper.cpp`, `highs/pdlp/HiPdlpWrapper.h`.

use super::hipdlp::pdhg::PDLPSolver;
use crate::lp_data::{
    highs_lp_solver_object::HighsLpSolverObject, highs_solution::reset_model_status_and_highs_info,
    highs_status::HighsStatus,
};

pub fn solve_lp_hi_pdlp(s: &mut HighsLpSolverObject) -> HighsStatus {
    reset_model_status_and_highs_info(s);
    let mut solver = PDLPSolver::preprocess_lp(s.lp(), s.options());
    // SAFETY: the calling Highs owns the callback for this solve.
    let status = solver.solve(s.options(), s.timer(), unsafe { &mut *s.callback_ });
    let Some(sol) = solver.postprocess(s.lp()) else {
        return HighsStatus::kError;
    };
    s.highs_info().pdlp_iteration_count = solver.iter;
    s.model_status_ = status;
    *s.solution() = sol;
    s.basis().valid = false;
    HighsStatus::kOk
}
