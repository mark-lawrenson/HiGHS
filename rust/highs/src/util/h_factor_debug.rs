//! Port of `highs/util/HFactorDebug.cpp`, `highs/util/HFactorDebug.h`.
//!
//! These only log through highsLogDev. `%11.4g` is written with `{:11.4e}`:
//! development output, which nothing reads.
use crate::io::highs_io::{highs_log_dev, HighsLogOptions};
use crate::lp_data::h_const::HighsLogType;
use crate::lp_data::h_const::{kHighsDebugLevelCheap, kHighsDebugLevelNone, kHighsInf};
use crate::util::highs_int::HighsInt;

fn warn(log_options: &HighsLogOptions, s: &str) {
    highs_log_dev(log_options, HighsLogType::kWarning, s);
}

fn row_of(log_options: &HighsLogOptions, label: &str, n: HighsInt, f: impl Fn(usize) -> HighsInt) {
    warn(log_options, label);
    for i in 0..n as usize {
        warn(log_options, &format!(" {:2}", f(i)));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn debug_report_rank_deficiency(
    call_id: HighsInt,
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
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
    // SAFETY: basic_index is HFactor's pointer to its owner's basic index,
    // of at least num_row entries here
    let basic = |i: usize| unsafe { *basic_index.add(i) };
    if call_id == 0 {
        if num_row > 123 {
            return;
        }
        warn(log_options, "buildRankDeficiency0:");
        row_of(log_options, "\nIndex  ", num_row, |i| i as HighsInt);
        row_of(log_options, "\nPerm   ", num_row, |i| permute[i]);
        row_of(log_options, "\nIwork  ", num_row, |i| iwork[i]);
        row_of(log_options, "\nBaseI  ", num_row, basic);
        warn(log_options, "\n");
    } else if call_id == 1 {
        if rank_deficiency > 100 {
            return;
        }
        warn(log_options, "buildRankDeficiency1:");
        row_of(log_options, "\nIndex  ", rank_deficiency, |i| i as HighsInt);
        row_of(log_options, "\nrow_with_no_pivot  ", rank_deficiency, |i| row_with_no_pivot[i]);
        row_of(log_options, "\ncol_with_no_pivot  ", rank_deficiency, |i| col_with_no_pivot[i]);
        warn(log_options, "\n");
        if num_row > 123 {
            return;
        }
        row_of(log_options, "Index  ", num_row, |i| i as HighsInt);
        row_of(log_options, "\nIwork  ", num_row, |i| iwork[i]);
        warn(log_options, "\n");
    } else if call_id == 2 {
        if num_row > 123 {
            return;
        }
        warn(log_options, "buildRankDeficiency2:");
        row_of(log_options, "\nIndex  ", num_row, |i| i as HighsInt);
        row_of(log_options, "\nPerm   ", num_row, |i| permute[i]);
        warn(log_options, "\n");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn debug_report_rank_deficient_asm(
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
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
    let rd = rank_deficiency as usize;
    let mut asm = vec![0.0; rd * rd];
    for j in 0..rd {
        let asm_col = col_with_no_pivot[j] as usize;
        let start = mc_start[asm_col];
        let end = start + mc_count_a[asm_col];
        for en in start as usize..end as usize {
            let asm_row = mc_index[en];
            let i = -iwork[asm_row as usize] - 1;
            if i < 0 || i >= rank_deficiency {
                warn(log_options, &format!("STRANGE: 0 > i = {i} || {i} = i >= rank_deficiency = {rank_deficiency}\n"));
            } else {
                if row_with_no_pivot[i as usize] != asm_row {
                    warn(
                        log_options,
                        &format!("STRANGE: {} = row_with_no_pivot[i] != ASMrow = {asm_row}\n", row_with_no_pivot[i as usize]),
                    );
                }
                warn(log_options, &format!("Setting ASM({i:2}, {j:2}) = {:11.4e}\n", mc_value[en]));
                asm[i as usize + j * rd] = mc_value[en];
            }
        }
    }
    warn(log_options, "ASM:                    ");
    for j in 0..rd {
        warn(log_options, &format!(" {j:11}"));
    }
    warn(log_options, "\n                        ");
    for j in 0..rd {
        warn(log_options, &format!(" {:11}", col_with_no_pivot[j]));
    }
    warn(log_options, "\n                        ");
    for _ in 0..rd {
        warn(log_options, "------------");
    }
    warn(log_options, "\n");
    for i in 0..rd {
        warn(log_options, &format!("{i:11} {:11}|", row_with_no_pivot[i]));
        for j in 0..rd {
            warn(log_options, &format!(" {:11.4e}", asm[i + j * rd]));
        }
        warn(log_options, "\n");
    }
    let _ = num_row;
}

pub fn debug_report_mark_sing_c(
    call_id: HighsInt,
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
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
    // SAFETY: as in debug_report_rank_deficiency
    let basic = |i: usize| unsafe { *basic_index.add(i) };
    if call_id == 0 {
        warn(log_options, "\nMarkSingC1");
        row_of(log_options, "\nIndex  ", num_row, |i| i as HighsInt);
        row_of(log_options, "\niwork  ", num_row, |i| iwork[i]);
        row_of(log_options, "\nBaseI  ", num_row, basic);
    } else if call_id == 1 {
        warn(log_options, "\nMarkSingC2");
        row_of(log_options, "\nIndex  ", num_row, |i| i as HighsInt);
        row_of(log_options, "\nNwBaseI", num_row, basic);
        warn(log_options, "\n");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn debug_log_rank_deficiency(
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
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
    warn(
        log_options,
        &format!(
            "Rank deficiency {rank_deficiency}: basis_matrix ({basis_matrix_num_el} el); INVERT ({invert_num_el} el); kernel ({kernel_dim} dim; {kernel_num_el} el): nwork = {nwork}\n"
        ),
    );
}

pub fn debug_pivot_value_analysis(
    highs_debug_level: HighsInt,
    log_options: &HighsLogOptions,
    num_row: HighsInt,
    u_pivot_value: &[f64],
) {
    if highs_debug_level < kHighsDebugLevelCheap {
        return;
    }
    let mut min_pivot = kHighsInf;
    let mut mean_pivot = 0.0;
    let mut max_pivot: f64 = 0.0;
    for i_row in 0..num_row as usize {
        let abs_pivot = u_pivot_value[i_row].abs();
        min_pivot = if abs_pivot < min_pivot { abs_pivot } else { min_pivot };
        max_pivot = if max_pivot < abs_pivot { abs_pivot } else { max_pivot };
        mean_pivot += abs_pivot.ln();
    }
    mean_pivot = (mean_pivot / num_row as f64).exp();
    if highs_debug_level > kHighsDebugLevelCheap || min_pivot < 1e-8 {
        highs_log_dev(
            log_options,
            HighsLogType::kError,
            &format!("InvertPivotAnalysis: {num_row} pivots: Min {min_pivot}; Mean {mean_pivot}; Max {max_pivot}\n"),
        );
    }
}
