//! Port of `highs/simplex/HSimplexReport.cpp`, `highs/simplex/HSimplexReport.h`.
use crate::io::highs_io::{highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::HighsLogType;
use crate::simplex::simplex_struct::HighsSimplexInfo;
use crate::util::highs_int::HighsInt;

pub fn report_simplex_phase_iterations(
    log_options: &HighsLogOptions,
    iteration_count: HighsInt,
    info: &mut HighsSimplexInfo,
    initialise: bool,
) {
    if info.run_quiet {
        return;
    }
    if initialise {
        info.iteration_count0 = iteration_count;
        info.dual_phase1_iteration_count0 = info.dual_phase1_iteration_count;
        info.dual_phase2_iteration_count0 = info.dual_phase2_iteration_count;
        info.primal_phase1_iteration_count0 = info.primal_phase1_iteration_count;
        info.primal_phase2_iteration_count0 = info.primal_phase2_iteration_count;
        info.primal_bound_swap0 = info.primal_bound_swap;
        return;
    }
    let d_it = iteration_count - info.iteration_count0;
    let d_du1 = info.dual_phase1_iteration_count - info.dual_phase1_iteration_count0;
    let d_du2 = info.dual_phase2_iteration_count - info.dual_phase2_iteration_count0;
    let d_pr1 = info.primal_phase1_iteration_count - info.primal_phase1_iteration_count0;
    let d_pr2 = info.primal_phase2_iteration_count - info.primal_phase2_iteration_count0;
    let d_swap = info.primal_bound_swap - info.primal_bound_swap0;
    let check = d_du1 + d_du2 + d_pr1 + d_pr2;
    if check != d_it {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("Iteration total error {} + {} + {} + {} = {} != {}\n", d_du1, d_du2, d_pr1, d_pr2, check, d_it),
        );
    }
    let mut report = String::new();
    if d_du1 != 0 {
        report.push_str(&format!("DuPh1 {}; ", d_du1));
    }
    if d_du2 != 0 {
        report.push_str(&format!("DuPh2 {}; ", d_du2));
    }
    if d_pr1 != 0 {
        report.push_str(&format!("PrPh1 {}; ", d_pr1));
    }
    if d_pr2 != 0 {
        report.push_str(&format!("PrPh2 {}; ", d_pr2));
    }
    if d_swap != 0 {
        report.push_str(&format!("PrSwap {}; ", d_swap));
    }
    highs_log_dev(log_options, HighsLogType::kInfo, &format!("Simplex iterations: {}Total {}\n", report, d_it));
}
