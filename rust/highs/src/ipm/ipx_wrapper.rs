//! Port of `highs/ipm/IpxWrapper.cpp`, `highs/ipm/IpxWrapper.h`.

// Signatures added by api (HighsSolve's solveLp dispatches to them); ipx ports the bodies.
pub fn solve_lp_ipx(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}

pub fn solve_lp_hipo(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}
