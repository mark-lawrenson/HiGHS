//! Port of `highs/pdlp/cupdlp/cupdlp_linalg.c`, CPU build with `USE_MY_BLAS`.
//!
//! The C functions take the work struct only to reach the matrix, the timers
//! or the scratch buffers `buffer2`/`buffer3`, which alias the vectors they are
//! given; here they take those parts. `Ax` and `ATy` keep their C names, since
//! `ax` and `aty` are the names of the vectors everywhere they are called.

use super::cupdlp_defs::*;
use super::cupdlp_utils::get_time_stamp;
use super::glbopts::*;

pub fn scatter_col(matrix: &CUPDLPcsc, i_col: cupdlp_int, multiplier: cupdlp_float, target: &mut [cupdlp_float]) {
    for p in matrix.col_mat_beg[i_col as usize]..matrix.col_mat_beg[i_col as usize + 1] {
        let p = p as usize;
        target[matrix.col_mat_idx[p] as usize] += matrix.col_mat_elem[p] * multiplier;
    }
}

pub fn scatter_row(matrix: &CUPDLPcsr, i_row: cupdlp_int, multiplier: cupdlp_float, target: &mut [cupdlp_float]) {
    for p in matrix.row_mat_beg[i_row as usize]..matrix.row_mat_beg[i_row as usize + 1] {
        let p = p as usize;
        target[matrix.row_mat_idx[p] as usize] += matrix.row_mat_elem[p] * multiplier;
    }
}

pub fn ax_cpu(problem: &CUPDLPproblem, ax: &mut [cupdlp_float], x: &[cupdlp_float]) {
    let lp = problem.data();
    ax[..lp.n_rows as usize].fill(0.0);
    let csc = lp.csc();
    for i_col in 0..lp.n_cols {
        scatter_col(csc, i_col, x[i_col as usize], ax);
    }
}

pub fn aty_cpu(problem: &CUPDLPproblem, aty: &mut [cupdlp_float], y: &[cupdlp_float]) {
    let lp = problem.data();
    aty[..lp.n_cols as usize].fill(0.0);
    let csr = lp.csr();
    for i_row in 0..lp.n_rows {
        scatter_row(csr, i_row, y[i_row as usize], aty);
    }
}

pub fn nrm2(n: cupdlp_int, x: &[f64], incx: cupdlp_int) -> f64 {
    assert!(incx == 1);
    let mut nrm = 0.0;
    for i in 0..n as usize {
        nrm += x[i] * x[i];
    }
    nrm.sqrt()
}

pub fn nrminf(n: cupdlp_int, x: &[f64], incx: cupdlp_int) -> f64 {
    assert!(incx == 1);
    let mut nrm = 0.0;
    for i in 0..n as usize {
        let tmp = x[i].abs();
        if tmp > nrm {
            nrm = tmp;
        }
    }
    nrm
}

fn nrminfindex(n: cupdlp_int, x: &[f64], incx: cupdlp_int) -> cupdlp_int {
    assert!(incx == 1);
    let mut nrm = 0.0;
    let mut index = 0;
    for i in 0..n {
        let tmp = x[i as usize].abs();
        if tmp > nrm {
            nrm = tmp;
            index = i;
        }
    }
    index
}

pub fn two_norm(x: &[f64], n: cupdlp_int) -> f64 {
    nrm2(n, x, 1)
}

pub fn two_norm_squared(x: &[f64], n: cupdlp_int) -> f64 {
    two_norm(x, n).powf(2.0)
}

pub fn inf_norm(x: &[f64], n: cupdlp_int) -> f64 {
    nrminf(n, x, 1)
}

pub fn gen_norm(x: &[f64], n: cupdlp_int, p: cupdlp_float) -> f64 {
    if p == 2.0 {
        two_norm(x, n)
    } else if p == INFINITY {
        inf_norm(x, n)
    } else {
        let mut nrm = 0.0;
        for i in 0..n as usize {
            nrm += x[i].abs().powf(p);
        }
        nrm.powf(1.0 / p)
    }
}

pub fn cupdlp_cdot(x: &mut [cupdlp_float], y: &[cupdlp_float], len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] *= y[i];
    }
}

pub fn cupdlp_cdiv(x: &mut [cupdlp_float], y: &[cupdlp_float], len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] /= y[i];
    }
}

pub fn cupdlp_proj_lower_bound(x: &mut [cupdlp_float], lb: &[cupdlp_float], len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = if x[i] > lb[i] { x[i] } else { lb[i] };
    }
}

pub fn cupdlp_proj_upper_bound(x: &mut [cupdlp_float], ub: &[cupdlp_float], len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = if x[i] < ub[i] { x[i] } else { ub[i] };
    }
}

pub fn cupdlp_proj_same_lower_bound(x: &mut [cupdlp_float], lb: cupdlp_float, len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = if x[i] > lb { x[i] } else { lb };
    }
}

pub fn cupdlp_proj_same_upper_bound(x: &mut [cupdlp_float], ub: cupdlp_float, len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = if x[i] < ub { x[i] } else { ub };
    }
}

pub fn cupdlp_proj_positive(x: &mut [cupdlp_float], len: cupdlp_int) {
    cupdlp_proj_same_lower_bound(x, 0.0, len);
}

pub fn cupdlp_proj_negative(x: &mut [cupdlp_float], len: cupdlp_int) {
    cupdlp_proj_same_upper_bound(x, 0.0, len);
}

pub fn dot(n: cupdlp_int, x: &[cupdlp_float], incx: cupdlp_int, y: &[cupdlp_float], incy: cupdlp_int) -> f64 {
    assert!(incx == 1 && incy == 1);
    let mut dres = 0.0;
    for i in 0..n as usize {
        dres += x[i] * y[i];
    }
    dres
}

pub fn dotprod(x: &[cupdlp_float], y: &[cupdlp_float], n: cupdlp_int) -> f64 {
    dot(n, x, 1, y, 1)
}

pub fn dotprod_neumaier(x: &[cupdlp_float], y: &[cupdlp_float], n: cupdlp_int) -> f64 {
    dot(n, x, 1, y, 1)
}

/// x = x + weight * y
pub fn add_to_vector(x: &mut [cupdlp_float], weight: cupdlp_float, y: &[cupdlp_float], n: cupdlp_int) {
    for i in 0..n as usize {
        x[i] += weight * y[i];
    }
}

/// x = weight * x
pub fn scale_vector(weight: cupdlp_float, x: &mut [cupdlp_float], n: cupdlp_int) {
    for i in 0..n as usize {
        x[i] *= weight;
    }
}

fn cupdlp_filter_lower_bound(x: &mut [cupdlp_float], lb: &[cupdlp_float], bound: cupdlp_float, len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = if lb[i] > bound { lb[i] } else { 0.0 };
    }
}

fn cupdlp_filter_upper_bound(x: &mut [cupdlp_float], ub: &[cupdlp_float], bound: cupdlp_float, len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = if ub[i] < bound { ub[i] } else { 0.0 };
    }
}

fn cupdlp_init_vector(x: &mut [cupdlp_float], val: cupdlp_float, len: cupdlp_int) {
    for i in 0..len as usize {
        x[i] = val;
    }
}

/// `Ax(w, ax, x)`: the matrix is `problem`'s, and the call is timed in `timers`.
pub fn Ax(problem: &CUPDLPproblem, timers: &mut CUPDLPtimers, ax: &mut CUPDLPvec, x: &CUPDLPvec) {
    let begin = get_time_stamp();
    match problem.data().device {
        CPU => ax_cpu(problem, &mut ax.data, &x.data),
        _ => {
            println!("GPU not supported in CPU build");
            std::process::exit(1);
        }
    }
    timers.d_ax_time += get_time_stamp() - begin;
    timers.n_ax_calls += 1;
}

/// `ATy(w, aty, y)`: the matrix is `problem`'s, and the call is timed in `timers`.
pub fn ATy(problem: &CUPDLPproblem, timers: &mut CUPDLPtimers, aty: &mut CUPDLPvec, y: &CUPDLPvec) {
    let begin = get_time_stamp();
    match problem.data().device {
        CPU => aty_cpu(problem, &mut aty.data, &y.data),
        _ => {
            println!("GPU not supported in CPU build");
            std::process::exit(1);
        }
    }
    timers.d_aty_time += get_time_stamp() - begin;
    timers.n_aty_calls += 1;
}

// only implemented the APis need to be used on GPU

// functions in cublas

/// y = y + alpha * x
pub fn cupdlp_axpy(n: cupdlp_int, alpha: cupdlp_float, x: &[cupdlp_float], y: &mut [cupdlp_float]) -> cupdlp_int {
    add_to_vector(y, alpha, x, n);
    0
}

pub fn cupdlp_dot(n: cupdlp_int, x: &[cupdlp_float], y: &[cupdlp_float], res: &mut cupdlp_float) -> cupdlp_int {
    *res = dot(n, x, 1, y, 1);
    0
}

pub fn cupdlp_two_norm(n: cupdlp_int, x: &[cupdlp_float], res: &mut cupdlp_float) -> cupdlp_int {
    *res = nrm2(n, x, 1);
    0
}

pub fn cupdlp_inf_norm_index(n: cupdlp_int, x: &[cupdlp_float], res: &mut cupdlp_int) -> cupdlp_int {
    *res = nrminfindex(n, x, 1);
    0
}

pub fn cupdlp_scale_vector(weight: cupdlp_float, x: &mut [cupdlp_float], n: cupdlp_int) -> cupdlp_int {
    scale_vector(weight, x, n);
    0
}

pub fn cupdlp_two_norm_squared(n: cupdlp_int, x: &[cupdlp_float], res: &mut cupdlp_float) {
    cupdlp_dot(n, x, x, res);
}

/// ||x - y||_2^2, computed in `buffer2`
pub fn cupdlp_diff_two_norm_squared(
    buffer2: &mut [cupdlp_float],
    x: &[cupdlp_float],
    y: &[cupdlp_float],
    len: cupdlp_int,
    res: &mut cupdlp_float,
) {
    let len_u = len as usize;
    buffer2[..len_u].copy_from_slice(&x[..len_u]);
    let alpha = -1.0;
    cupdlp_axpy(len, alpha, y, buffer2);
    cupdlp_two_norm_squared(len, buffer2, res);
}

/// ||x - y||_2, computed in `buffer2`
pub fn cupdlp_diff_two_norm(
    buffer2: &mut [cupdlp_float],
    x: &[cupdlp_float],
    y: &[cupdlp_float],
    len: cupdlp_int,
    res: &mut cupdlp_float,
) {
    let len_u = len as usize;
    buffer2[..len_u].copy_from_slice(&x[..len_u]);
    let alpha = -1.0;
    cupdlp_axpy(len, alpha, y, buffer2);
    cupdlp_two_norm(len, buffer2, res);
}

/// (x1 - x2)' (y1 - y2), computed in `buffer2` and `buffer3`
pub fn cupdlp_diff_dot_diff(
    buffer2: &mut [cupdlp_float],
    buffer3: &mut [cupdlp_float],
    x1: &[cupdlp_float],
    x2: &[cupdlp_float],
    y1: &[cupdlp_float],
    y2: &[cupdlp_float],
    len: cupdlp_int,
    res: &mut cupdlp_float,
) {
    let len_u = len as usize;
    buffer2[..len_u].copy_from_slice(&x1[..len_u]);
    let alpha = -1.0;
    cupdlp_axpy(len, alpha, x2, buffer2);
    buffer3[..len_u].copy_from_slice(&y1[..len_u]);
    cupdlp_axpy(len, alpha, y2, buffer3);
    // reduce step
    cupdlp_dot(len, buffer2, buffer3, res);
}

// functions not in cublas

pub fn cupdlp_edot(x: &mut [cupdlp_float], y: &[cupdlp_float], len: cupdlp_int) {
    cupdlp_cdot(x, y, len);
}

pub fn cupdlp_ediv(x: &mut [cupdlp_float], y: &[cupdlp_float], len: cupdlp_int) {
    cupdlp_cdiv(x, y, len);
}

pub fn cupdlp_projlb(x: &mut [cupdlp_float], lb: &[cupdlp_float], len: cupdlp_int) {
    cupdlp_proj_lower_bound(x, lb, len);
}

pub fn cupdlp_projub(x: &mut [cupdlp_float], ub: &[cupdlp_float], len: cupdlp_int) {
    cupdlp_proj_upper_bound(x, ub, len);
}

pub fn cupdlp_proj_samelb(x: &mut [cupdlp_float], lb: cupdlp_float, len: cupdlp_int) {
    cupdlp_proj_same_lower_bound(x, lb, len);
}

pub fn cupdlp_proj_sameub(x: &mut [cupdlp_float], ub: cupdlp_float, len: cupdlp_int) {
    cupdlp_proj_same_upper_bound(x, ub, len);
}

pub fn cupdlp_proj_pos(x: &mut [cupdlp_float], len: cupdlp_int) {
    cupdlp_proj_samelb(x, 0.0, len);
}

pub fn cupdlp_proj_neg(x: &mut [cupdlp_float], len: cupdlp_int) {
    cupdlp_proj_sameub(x, 0.0, len);
}

pub fn cupdlp_filterlb(x: &mut [cupdlp_float], lb: &[cupdlp_float], bound: cupdlp_float, len: cupdlp_int) {
    cupdlp_filter_lower_bound(x, lb, bound, len);
}

pub fn cupdlp_filterub(x: &mut [cupdlp_float], ub: &[cupdlp_float], bound: cupdlp_float, len: cupdlp_int) {
    cupdlp_filter_upper_bound(x, ub, bound, len);
}

pub fn cupdlp_initvec(x: &mut [cupdlp_float], val: cupdlp_float, len: cupdlp_int) {
    cupdlp_init_vector(x, val, len);
}

pub fn cupdlp_compute_interaction_and_movement(
    w: &mut CUPDLPwork,
    d_movement: &mut cupdlp_float,
    d_interaction: &mut cupdlp_float,
) {
    let n_cols = w.problem.n_cols;
    let n_rows = w.problem.n_rows;
    let beta = w.stepsize.d_beta.sqrt();
    let mut d_x = 0.0;
    let mut d_y = 0.0;

    let iter = w.timers.n_iter;
    let k = (iter % 2) as usize;
    let k1 = ((iter + 1) % 2) as usize;
    let iterates = &*w.iterates;
    let x = &iterates.x[k];
    let y = &iterates.y[k];
    let aty = &iterates.aty[k];
    let x_update = &iterates.x[k1];
    let y_update = &iterates.y[k1];
    let aty_update = &iterates.aty[k1];

    cupdlp_diff_two_norm_squared(&mut w.buffer2, &x.data, &x_update.data, n_cols, &mut d_x);
    cupdlp_diff_two_norm_squared(&mut w.buffer2, &y.data, &y_update.data, n_rows, &mut d_y);
    //      Δx' (AΔy)
    cupdlp_diff_dot_diff(
        &mut w.buffer2,
        &mut w.buffer3,
        &x.data,
        &x_update.data,
        &aty.data,
        &aty_update.data,
        n_cols,
        d_interaction,
    );
    *d_movement = d_x * 0.5 * beta + d_y / (2.0 * beta);
}
