//! Port of `highs/pdlp/cupdlp/cupdlp_scaling.c` (without the `CUPDLP_DEBUG`
//! statistics).

use super::cupdlp_defs::*;
use super::cupdlp_linalg::*;
use super::glbopts::*;
use crate::cupdlp_printf;

fn scale_problem(
    csc: &mut CUPDLPcsc,
    cost: &mut [cupdlp_float],
    lower: &mut [cupdlp_float],
    upper: &mut [cupdlp_float],
    rhs: &mut [cupdlp_float],
    col_scaling: &[cupdlp_float],
    row_scaling: &[cupdlp_float],
) -> cupdlp_retcode {
    let n_rows = csc.n_rows;
    let n_cols = csc.n_cols;

    cupdlp_cdiv(cost, col_scaling, n_cols);
    cupdlp_cdot(lower, col_scaling, n_cols);
    cupdlp_cdot(upper, col_scaling, n_cols);
    cupdlp_cdiv(rhs, row_scaling, n_rows);

    // row scaling
    for i in 0..csc.col_mat_beg[n_cols as usize] as usize {
        csc.col_mat_elem[i] /= row_scaling[csc.col_mat_idx[i] as usize];
    }
    // col scaling
    for i in 0..n_cols as usize {
        for j in csc.col_mat_beg[i] as usize..csc.col_mat_beg[i + 1] as usize {
            csc.col_mat_elem[j] /= col_scaling[i];
        }
    }
    RETCODE_OK
}

fn cupdlp_ruiz_scaling(
    csc: &mut CUPDLPcsc,
    cost: &mut [cupdlp_float],
    lower: &mut [cupdlp_float],
    upper: &mut [cupdlp_float],
    rhs: &mut [cupdlp_float],
    scaling: &mut CUPDLPscaling,
) -> cupdlp_retcode {
    let n_rows = csc.n_rows;
    let n_cols = csc.n_cols;

    let mut current_col_scaling = vec![0.0; n_cols as usize]; // for variable
    let mut current_row_scaling = vec![0.0; n_rows as usize]; // for constraint

    for _i in 0..scaling.ruiz_times {
        current_col_scaling.fill(0.0);
        current_row_scaling.fill(0.0);

        for j in 0..n_cols as usize {
            let beg = csc.col_mat_beg[j] as usize;
            let end = csc.col_mat_beg[j + 1] as usize;
            if beg == end {
                current_col_scaling[j] = 0.0;
            } else {
                current_col_scaling[j] =
                    SQRTF(gen_norm(&csc.col_mat_elem[beg..], (end - beg) as cupdlp_int, scaling.ruiz_norm));
            }
        }
        for j in 0..n_cols as usize {
            if current_col_scaling[j] == 0.0 {
                current_col_scaling[j] = 1.0;
            }
        }

        if scaling.ruiz_norm == INFINITY {
            if n_rows > 0 {
                // inf norm of rows of csc
                for j in 0..csc.col_mat_beg[n_cols as usize] as usize {
                    let r = csc.col_mat_idx[j] as usize;
                    if current_row_scaling[r] < ABS(csc.col_mat_elem[j]) {
                        current_row_scaling[r] = ABS(csc.col_mat_elem[j]);
                    }
                }
                for j in 0..n_rows as usize {
                    if current_row_scaling[j] == 0.0 {
                        current_row_scaling[j] = 1.0;
                    } else {
                        current_row_scaling[j] = SQRTF(current_row_scaling[j]);
                    }
                }
            }
        } else {
            cupdlp_printf!("Currently only support infinity norm for Ruiz scaling\n");
            std::process::exit(1);
        }

        // apply scaling
        scale_problem(csc, cost, lower, upper, rhs, &current_col_scaling, &current_row_scaling);

        // update scaling
        cupdlp_cdot(&mut scaling.col_scale, &current_col_scaling, n_cols);
        cupdlp_cdot(&mut scaling.row_scale, &current_row_scaling, n_rows);
    }
    RETCODE_OK
}

fn cupdlp_l2norm_scaling(
    csc: &mut CUPDLPcsc,
    cost: &mut [cupdlp_float],
    lower: &mut [cupdlp_float],
    upper: &mut [cupdlp_float],
    rhs: &mut [cupdlp_float],
    scaling: &mut CUPDLPscaling,
) -> cupdlp_retcode {
    let n_rows = csc.n_rows;
    let n_cols = csc.n_cols;

    let mut current_col_scaling = vec![0.0; n_cols as usize];
    let mut current_row_scaling = vec![0.0; n_rows as usize];

    if n_rows > 0 {
        for j in 0..n_cols as usize {
            let beg = csc.col_mat_beg[j] as usize;
            let end = csc.col_mat_beg[j + 1] as usize;
            if beg == end {
                current_col_scaling[j] = 1.0;
            } else {
                current_col_scaling[j] = SQRTF(gen_norm(&csc.col_mat_elem[beg..], (end - beg) as cupdlp_int, 2.0));
            }
        }

        for i in 0..csc.col_mat_beg[n_cols as usize] as usize {
            current_row_scaling[csc.col_mat_idx[i] as usize] += csc.col_mat_elem[i].powf(2.0);
        }
        for i in 0..n_rows as usize {
            current_row_scaling[i] = SQRTF(SQRTF(current_row_scaling[i]));
            if current_row_scaling[i] == 0.0 {
                current_row_scaling[i] = 1.0;
            }
        }
    }
    scale_problem(csc, cost, lower, upper, rhs, &current_col_scaling, &current_row_scaling);

    cupdlp_cdot(&mut scaling.col_scale, &current_col_scaling, n_cols);
    cupdlp_cdot(&mut scaling.row_scale, &current_row_scaling, n_rows);
    RETCODE_OK
}

fn cupdlp_pc_scaling(
    csc: &mut CUPDLPcsc,
    cost: &mut [cupdlp_float],
    lower: &mut [cupdlp_float],
    upper: &mut [cupdlp_float],
    rhs: &mut [cupdlp_float],
    scaling: &mut CUPDLPscaling,
) -> cupdlp_retcode {
    let n_rows = csc.n_rows;
    let n_cols = csc.n_cols;
    let alpha = scaling.pc_alpha;

    let mut current_col_scaling = vec![0.0; n_cols as usize];
    let mut current_row_scaling = vec![0.0; n_rows as usize];

    if alpha > 2.0 || alpha < 0.0 {
        cupdlp_printf!("alpha should be in [0, 2]\n");
        std::process::exit(1);
    }

    if n_rows > 0 {
        for i in 0..n_cols as usize {
            for j in csc.col_mat_beg[i] as usize..csc.col_mat_beg[i + 1] as usize {
                current_col_scaling[i] += POWF(ABS(csc.col_mat_elem[j]), alpha);
            }
            current_col_scaling[i] = SQRTF(POWF(current_col_scaling[i], 1.0 / alpha));
            if current_col_scaling[i] == 0.0 {
                current_col_scaling[i] = 1.0;
            }
        }

        for i in 0..csc.col_mat_beg[n_cols as usize] as usize {
            current_row_scaling[csc.col_mat_idx[i] as usize] += POWF(ABS(csc.col_mat_elem[i]), 2.0 - alpha);
        }
        for i in 0..n_rows as usize {
            current_row_scaling[i] = SQRTF(POWF(current_row_scaling[i], 1.0 / (2.0 - alpha)));
            if current_row_scaling[i] == 0.0 {
                current_row_scaling[i] = 1.0;
            }
        }
    }

    scale_problem(csc, cost, lower, upper, rhs, &current_col_scaling, &current_row_scaling);

    cupdlp_cdot(&mut scaling.col_scale, &current_col_scaling, n_cols);
    cupdlp_cdot(&mut scaling.row_scale, &current_row_scaling, n_rows);
    RETCODE_OK
}

pub fn pdhg_scale_data(
    log_level: cupdlp_int,
    csc: &mut CUPDLPcsc,
    if_scaling: cupdlp_int,
    scaling: &mut CUPDLPscaling,
    cost: &mut [cupdlp_float],
    lower: &mut [cupdlp_float],
    upper: &mut [cupdlp_float],
    rhs: &mut [cupdlp_float],
) -> cupdlp_retcode {
    if if_scaling != 0 {
        if log_level != 0 {
            cupdlp_printf!("--------------------------------------------------\n");
        }
        if log_level != 0 {
            cupdlp_printf!("running scaling\n");
        }

        if scaling.if_ruiz_scaling != 0 {
            if log_level != 0 {
                cupdlp_printf!("- use Ruiz scaling\n");
            }
            if cupdlp_ruiz_scaling(csc, cost, lower, upper, rhs, scaling) != RETCODE_OK {
                return RETCODE_FAILED;
            }
            scaling.if_scaled = 1;
        }
        if scaling.if_l2_scaling != 0 {
            if log_level != 0 {
                cupdlp_printf!("- use L2 scaling\n");
            }
            if cupdlp_l2norm_scaling(csc, cost, lower, upper, rhs, scaling) != RETCODE_OK {
                return RETCODE_FAILED;
            }
            scaling.if_scaled = 1;
        }
        if scaling.if_pc_scaling != 0 {
            if log_level != 0 {
                cupdlp_printf!("- use PC scaling\n");
            }
            if cupdlp_pc_scaling(csc, cost, lower, upper, rhs, scaling) != RETCODE_OK {
                return RETCODE_FAILED;
            }
            scaling.if_scaled = 1;
        }

        if log_level != 0 {
            cupdlp_printf!("--------------------------------------------------\n");
        }
    }
    RETCODE_OK
}

pub fn init_scaling(
    log_level: cupdlp_int,
    scaling: &mut CUPDLPscaling,
    ncols: cupdlp_int,
    nrows: cupdlp_int,
    cost: &[cupdlp_float],
    rhs: &[cupdlp_float],
) -> cupdlp_retcode {
    // The C mallocs the struct, so if_scaled starts uninitialised; HiGHS's
    // wrapper never reads it before scaling, and an unscaled run reads the
    // value malloc gave. Zero is what a fresh allocation gives in practice.
    scaling.if_scaled = 0;
    scaling.if_ruiz_scaling = 1;
    scaling.if_l2_scaling = 0;
    scaling.if_pc_scaling = 1;

    scaling.ruiz_times = 10;
    scaling.ruiz_norm = INFINITY;
    scaling.pc_alpha = 1.0;
    scaling.col_scale = vec![1.0; ncols as usize];
    scaling.row_scale = vec![1.0; nrows as usize];

    scaling.d_norm_cost = two_norm(cost, ncols);
    scaling.d_norm_rhs = two_norm(rhs, nrows);
    if log_level != 0 {
        cupdlp_printf!(
            "Using cost norm = {} and RHS norm = {}\n",
            crate::pdlp::cupdlp::cupdlp_utils::fmt_g(scaling.d_norm_cost, 9, 3),
            crate::pdlp::cupdlp::cupdlp_utils::fmt_g(scaling.d_norm_rhs, 9, 3)
        );
    }
    RETCODE_OK
}
