//! Port of `highs/simplex/HSimplexDebug.cpp`, `highs/simplex/HSimplexDebug.h`.
use crate::io::highs_io::{c_format_g, highs_log_dev};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_int::HighsInt;

fn debug_dual_chuzc_fail_norms(work_count: HighsInt, work_data: &[(HighsInt, f64)], work_dual: &[f64], num_var: HighsInt) -> (f64, f64) {
    let mut work_data_norm = 0.0;
    for i in 0..work_count as usize {
        let value = work_data[i].1;
        work_data_norm += value * value;
    }
    let mut work_dual_norm = 0.0;
    for i_var in 0..num_var as usize {
        let value = work_dual[i_var];
        work_dual_norm += value * value;
    }
    (work_data_norm.sqrt(), work_dual_norm.sqrt())
}

fn debug_dual_chuzc_fail_report(
    options: &HighsOptions,
    headline: &str,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    thetas: String,
    force: bool,
) -> HighsDebugStatus {
    if options.highs_debug_level < kHighsDebugLevelCostly && !force {
        return HighsDebugStatus::kNotChecked;
    }
    let lo = &options.log_options;
    highs_log_dev(lo, HighsLogType::kInfo, headline);
    let (work_data_norm, work_dual_norm) = debug_dual_chuzc_fail_norms(work_count, work_data, work_dual, num_var);
    highs_log_dev(lo, HighsLogType::kInfo, &format!("DualChuzC:     workCount = {}{}\n", work_count, thetas));
    highs_log_dev(
        lo,
        HighsLogType::kInfo,
        &format!(
            "DualChuzC:     workDataNorm = {}; workDualNorm = {}\n",
            c_format_g(work_data_norm, 6),
            c_format_g(work_dual_norm, 6)
        ),
    );
    HighsDebugStatus::kOk
}

#[allow(clippy::too_many_arguments)]
pub fn debug_dual_chuzc_fail_quad0(
    options: &HighsOptions,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    select_theta: f64,
    remain_theta: f64,
    force: bool,
) -> HighsDebugStatus {
    debug_dual_chuzc_fail_report(
        options,
        "DualChuzC:     No change in loop 2 so return error\n",
        work_count,
        work_data,
        num_var,
        work_dual,
        format!("; selectTheta={}; remainTheta={}", c_format_g(select_theta, 6), c_format_g(remain_theta, 6)),
        force,
    )
}

pub fn debug_dual_chuzc_fail_quad1(
    options: &HighsOptions,
    work_count: HighsInt,
    work_data: &[(HighsInt, f64)],
    num_var: HighsInt,
    work_dual: &[f64],
    select_theta: f64,
    force: bool,
) -> HighsDebugStatus {
    debug_dual_chuzc_fail_report(
        options,
        "DualChuzC:     No group identified in quad search so return error\n",
        work_count,
        work_data,
        num_var,
        work_dual,
        format!("; selectTheta={}", c_format_g(select_theta, 6)),
        force,
    )
}
