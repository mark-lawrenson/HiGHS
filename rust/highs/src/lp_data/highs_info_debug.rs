//! Port of `highs/lp_data/HighsInfoDebug.cpp`, `highs/lp_data/HighsInfoDebug.h`.

/// Added by api for returnFromOptimizeModel; the body below the
/// debug-level guard is api-checks' to port.
pub fn debug_info(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &crate::lp_data::h_struct::HighsBasis,
    solution: &crate::lp_data::h_struct::HighsSolution,
    info: &crate::lp_data::highs_info::HighsInfo,
    model_status: crate::lp_data::h_const::HighsModelStatus,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus};
    let _ = (lp, basis, solution, info, model_status);
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    todo!()
}
