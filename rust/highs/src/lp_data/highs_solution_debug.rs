//! Port of `highs/lp_data/HighsSolutionDebug.cpp`, `highs/lp_data/HighsSolutionDebug.h`.

pub fn debug_highs_basis_consistent(
    options: &crate::lp_data::highs_options::HighsOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &crate::lp_data::h_struct::HighsBasis,
) -> crate::lp_data::h_const::HighsDebugStatus {
    use crate::lp_data::h_const::{kHighsDebugLevelCheap, HighsDebugStatus, HighsLogType};
    // Cheap analysis of a HiGHS basis, checking vector sizes, numbers
    // of basic/nonbasic variables
    if options.highs_debug_level < kHighsDebugLevelCheap {
        return HighsDebugStatus::kNotChecked;
    }
    let mut return_status = HighsDebugStatus::kOk;
    if !basis.valid {
        return return_status;
    }
    let consistent = crate::lp_data::highs_solution::is_basis_consistent(lp, basis);
    if !consistent {
        crate::io::highs_io::highs_log_user(&options.log_options, HighsLogType::kError, "HiGHS basis inconsistency\n");
        debug_assert!(consistent);
        return_status = HighsDebugStatus::kLogicalError;
    }
    return_status
}
