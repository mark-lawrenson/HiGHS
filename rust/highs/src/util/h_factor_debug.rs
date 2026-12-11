//! Port of `highs/util/HFactorDebug.cpp`, `highs/util/HFactorDebug.h`.
//!
//! These only log (highsLogDev); the bodies come with HighsIO.
use crate::lp_data::h_const::kHighsDebugLevelNone;
use crate::util::h_factor::LogData;
use crate::util::highs_int::HighsInt;

#[allow(clippy::too_many_arguments)]
pub fn debug_report_rank_deficiency(
    call_id: HighsInt,
    highs_debug_level: HighsInt,
    log_options: &LogData,
    num_row: HighsInt,
    permute: &[HighsInt],
    iwork: &[HighsInt],
    basic_index: *const HighsInt,
    rank_deficiency: HighsInt,
    row_with_no_pivot: &[HighsInt],
    col_with_no_pivot: &[HighsInt],
) {
    if highs_debug_level == kHighsDebugLevelNone {
        return;
    }
    todo!("debugReportRankDeficiency logs through highsLogDev")
}

#[allow(clippy::too_many_arguments)]
pub fn debug_report_rank_deficient_asm(
    highs_debug_level: HighsInt,
    log_options: &LogData,
    num_row: HighsInt,
    mc_start: &[HighsInt],
    mc_count_a: &[HighsInt],
    mc_index: &[HighsInt],
    mc_value: &[f64],
    iwork: &[HighsInt],
    rank_deficiency: HighsInt,
    col_with_no_pivot: &[HighsInt],
    row_with_no_pivot: &[HighsInt],
) {
    if highs_debug_level == kHighsDebugLevelNone {
        return;
    }
    if rank_deficiency > 10 {
        return;
    }
    todo!("debugReportRankDeficientASM logs through highsLogDev")
}

pub fn debug_report_mark_sing_c(
    call_id: HighsInt,
    highs_debug_level: HighsInt,
    log_options: &LogData,
    num_row: HighsInt,
    iwork: &[HighsInt],
    basic_index: *const HighsInt,
) {
    if highs_debug_level == kHighsDebugLevelNone {
        return;
    }
    if num_row > 123 {
        return;
    }
    todo!("debugReportMarkSingC logs through highsLogDev")
}

#[allow(clippy::too_many_arguments)]
pub fn debug_log_rank_deficiency(
    highs_debug_level: HighsInt,
    log_options: &LogData,
    rank_deficiency: HighsInt,
    basis_matrix_num_el: HighsInt,
    invert_num_el: HighsInt,
    kernel_dim: HighsInt,
    kernel_num_el: HighsInt,
    nwork: HighsInt,
) {
    if highs_debug_level == kHighsDebugLevelNone {
        return;
    }
    if rank_deficiency == 0 {
        return;
    }
    todo!("debugLogRankDeficiency logs through highsLogDev")
}

pub fn debug_pivot_value_analysis(highs_debug_level: HighsInt, log_options: &LogData, num_row: HighsInt, u_pivot_value: &[f64]) {
    todo!()
}
