//! Port of `highs/pdlp/cupdlp/cupdlp_step.c`, CPU build.

use super::cupdlp_defs::*;
use super::cupdlp_linalg::*;
use super::cupdlp_solver::pdhg_compute_solving_time;
use super::cupdlp_utils::get_time_stamp;
use super::glbopts::*;
use crate::cupdlp_printf;

/// `(a[k], a[1 - k])`: the iterate of this iteration and the one being made.
#[inline]
pub fn split2(a: &mut [CUPDLPvec; 2], k: usize) -> (&mut CUPDLPvec, &mut CUPDLPvec) {
    let (l, r) = a.split_at_mut(1);
    if k == 0 { (&mut l[0], &mut r[0]) } else { (&mut r[0], &mut l[0]) }
}

/// x^{k+1} = proj_{X}(x^k - dPrimalStep * (c - A'y^k))
pub fn pdhg_primal_gradient_step(
    problem: &CUPDLPproblem,
    x_update: &mut CUPDLPvec,
    x: &CUPDLPvec,
    aty: &CUPDLPvec,
    d_primal_step_size: cupdlp_float,
) {
    let n = problem.n_cols as usize;
    x_update.data[..n].copy_from_slice(&x.data[..n]);

    let alpha = -d_primal_step_size;
    cupdlp_axpy(problem.n_cols, alpha, &problem.cost, &mut x_update.data);
    let alpha = d_primal_step_size;
    cupdlp_axpy(problem.n_cols, alpha, &aty.data, &mut x_update.data);

    cupdlp_projub(&mut x_update.data, &problem.upper, problem.n_cols);
    cupdlp_projlb(&mut x_update.data, &problem.lower, problem.n_cols);
}

/// y^{k+1} = proj_{Y}(y^k + dDualStep * (b - A * (2x^{k+1} - x^{k})))
pub fn pdhg_dual_gradient_step(
    problem: &CUPDLPproblem,
    y_update: &mut CUPDLPvec,
    y: &CUPDLPvec,
    ax: &CUPDLPvec,
    ax_update: &CUPDLPvec,
    d_dual_step_size: cupdlp_float,
) {
    let n = problem.n_rows as usize;
    y_update.data[..n].copy_from_slice(&y.data[..n]);

    let alpha = d_dual_step_size;
    cupdlp_axpy(problem.n_rows, alpha, &problem.rhs, &mut y_update.data);
    let alpha = -2.0 * d_dual_step_size;
    cupdlp_axpy(problem.n_rows, alpha, &ax_update.data, &mut y_update.data);
    let alpha = d_dual_step_size;
    cupdlp_axpy(problem.n_rows, alpha, &ax.data, &mut y_update.data);

    let n_eqs = problem.n_eqs as usize;
    cupdlp_proj_pos(&mut y_update.data[n_eqs..], problem.n_rows - problem.n_eqs);
}

pub fn pdhg_power_method(work: &mut CUPDLPwork, lambda: &mut cupdlp_float) -> cupdlp_retcode {
    let n_rows = work.problem.data().n_rows;
    let n_cols = work.problem.data().n_cols;

    if work.settings.n_log_level > 0 {
        cupdlp_printf!("Power Method:\n");
    }

    // q is work->buffer->data
    cupdlp_initvec(&mut work.buffer.data, 1.0, n_rows);

    let k = (work.timers.n_iter % 2) as usize;

    let mut res = 0.0;
    let mut previous_lambda = 0.0;
    let log_iters = work.settings.n_log_level > 1;

    if log_iters {
        cupdlp_printf!("It       lambda   dl_lambda    residual\n");
    }
    for iter in 0..20 {
        let problem = &*work.problem;
        let timers = &mut *work.timers;
        let it = &mut *work.iterates;
        // z = A*A'*q: as y = A'q...
        ATy(problem, timers, &mut it.aty[k], &work.buffer);
        // ... then z = Ay
        Ax(problem, timers, &mut it.ax[k], &it.aty[k]);

        // q = z / norm(z)
        let q = &mut work.buffer.data;
        q[..n_rows as usize].copy_from_slice(&it.ax[k].data[..n_rows as usize]);
        let mut q_norm = 0.0;
        cupdlp_two_norm(n_rows, q, &mut q_norm);
        cupdlp_scale_vector(1.0 / q_norm, q, n_rows);

        // lambda = q'AA'q = ||A'q||^2, with A'q stored in aty
        ATy(problem, timers, &mut it.aty[k], &work.buffer);

        cupdlp_two_norm_squared(n_cols, &it.aty[k].data, lambda);

        let alpha = -(*lambda);
        // z := z - lambda.q
        cupdlp_axpy(n_rows, alpha, &work.buffer.data, &mut it.ax[k].data);

        cupdlp_two_norm_squared(n_cols, &it.ax[k].data, &mut res);

        let dl_lambda = (*lambda - previous_lambda).abs();
        previous_lambda = *lambda;

        if log_iters {
            cupdlp_printf!("{:2} {:12e} {:11e} {:11e}\n", iter, *lambda, dl_lambda, res);
        }
    }
    RETCODE_OK
}

pub fn pdhg_compute_step_size_ratio(pdhg: &mut CUPDLPwork) {
    let n_cols = pdhg.problem.n_cols;
    let n_rows = pdhg.problem.n_rows;
    let stepsize = &mut *pdhg.stepsize;
    let d_mean_step_size = (stepsize.d_primal_step * stepsize.d_dual_step).sqrt();

    let k = (pdhg.timers.n_iter % 2) as usize;
    let it = &*pdhg.iterates;

    let mut d_diff_primal = 0.0;
    cupdlp_diff_two_norm(&mut pdhg.buffer2, &it.x[k].data, &it.x_last_restart, n_cols, &mut d_diff_primal);
    let mut d_diff_dual = 0.0;
    cupdlp_diff_two_norm(&mut pdhg.buffer2, &it.y[k].data, &it.y_last_restart, n_rows, &mut d_diff_dual);

    if d_diff_primal.min(d_diff_dual) > 1e-10 {
        let d_beta_update = d_diff_dual / d_diff_primal;
        let d_log_beta_update = 0.5 * d_beta_update.ln() + 0.5 * stepsize.d_beta.sqrt().ln();
        stepsize.d_beta = d_log_beta_update.exp() * d_log_beta_update.exp();
    }

    stepsize.d_primal_step = d_mean_step_size / stepsize.d_beta.sqrt();
    stepsize.d_dual_step = stepsize.d_primal_step * stepsize.d_beta;
    stepsize.d_theta = 1.0;
}

pub fn pdhg_update_iterate_constant_step_size(pdhg: &mut CUPDLPwork) {
    let k = (pdhg.timers.n_iter % 2) as usize;
    let problem = &*pdhg.problem;
    let timers = &mut *pdhg.timers;
    let it = &mut *pdhg.iterates;
    let d_primal_step = pdhg.stepsize.d_primal_step;
    let d_dual_step = pdhg.stepsize.d_dual_step;

    {
        let (ax, _) = split2(&mut it.ax, k);
        Ax(problem, timers, ax, &it.x[k]);
    }
    {
        let (aty, _) = split2(&mut it.aty, k);
        ATy(problem, timers, aty, &it.y[k]);
    }
    {
        let (x, x_update) = split2(&mut it.x, k);
        pdhg_primal_gradient_step(problem, x_update, x, &it.aty[k], d_primal_step);
    }
    {
        let (_, ax_update) = split2(&mut it.ax, k);
        Ax(problem, timers, ax_update, &it.x[1 - k]);
    }
    {
        let (y, y_update) = split2(&mut it.y, k);
        pdhg_dual_gradient_step(problem, y_update, y, &it.ax[k], &it.ax[1 - k], d_dual_step);
    }
    {
        let (_, aty_update) = split2(&mut it.aty, k);
        ATy(problem, timers, aty_update, &it.y[1 - k]);
    }
}

pub fn pdhg_update_iterate_malitsky_pock(_pdhg: &mut CUPDLPwork) {
    cupdlp_printf!("Malitsky-Pock is not implemented\n");
    cupdlp_printf!(
        " - use {} and {} instead",
        PDHG_FIXED_LINESEARCH as i32,
        PDHG_ADAPTIVE_LINESEARCH as i32
    );
    std::process::exit(-1);
}

pub fn pdhg_update_iterate_adaptive_step_size(pdhg: &mut CUPDLPwork) -> cupdlp_retcode {
    let k = (pdhg.timers.n_iter % 2) as usize;

    let mut d_step_size_update = (pdhg.stepsize.d_primal_step * pdhg.stepsize.d_dual_step).sqrt();

    let mut is_done = false;
    // number of steps this round
    let mut step_iter_this = 0;
    while !is_done {
        pdhg.stepsize.n_step_size_iter += 1;
        step_iter_this += 1;

        let d_primal_step_update = d_step_size_update / pdhg.stepsize.d_beta.sqrt();
        let d_dual_step_update = d_step_size_update * pdhg.stepsize.d_beta.sqrt();

        {
            let problem = &*pdhg.problem;
            let timers = &mut *pdhg.timers;
            let it = &mut *pdhg.iterates;
            {
                let (x, x_update) = split2(&mut it.x, k);
                pdhg_primal_gradient_step(problem, x_update, x, &it.aty[k], d_primal_step_update);
            }
            {
                let (_, ax_update) = split2(&mut it.ax, k);
                Ax(problem, timers, ax_update, &it.x[1 - k]);
            }
            {
                let (y, y_update) = split2(&mut it.y, k);
                pdhg_dual_gradient_step(problem, y_update, y, &it.ax[k], &it.ax[1 - k], d_dual_step_update);
            }
            {
                let (_, aty_update) = split2(&mut it.aty, k);
                ATy(problem, timers, aty_update, &it.y[1 - k]);
            }
        }

        let mut d_movement = 0.0;
        let mut d_interaction = 0.0;

        cupdlp_compute_interaction_and_movement(pdhg, &mut d_movement, &mut d_interaction);

        let d_step_size_limit = if d_interaction != 0.0 { d_movement / d_interaction.abs() } else { INFINITY };
        if d_step_size_update <= d_step_size_limit {
            is_done = true;
        } else {
            // CUPDLP_CHECK_TIMEOUT(pdhg)
            pdhg_compute_solving_time(pdhg);
            if pdhg.timers.d_solving_time > pdhg.settings.d_time_lim {
                return RETCODE_FAILED;
            }
        }

        let n = pdhg.stepsize.n_step_size_iter as f64 + 1.0;
        let d_first_term = (1.0 - n.powf(-PDHG_STEPSIZE_REDUCTION_EXP)) * d_step_size_limit;
        let d_second_term = (1.0 + n.powf(-PDHG_STEPSIZE_GROWTH_EXP)) * d_step_size_update;
        d_step_size_update = d_first_term.min(d_second_term);
    }
    let _ = step_iter_this;

    pdhg.stepsize.d_primal_step = d_step_size_update / pdhg.stepsize.d_beta.sqrt();
    pdhg.stepsize.d_dual_step = d_step_size_update * pdhg.stepsize.d_beta.sqrt();
    RETCODE_OK
}

pub fn pdhg_init_step_sizes(pdhg: &mut CUPDLPwork) -> cupdlp_retcode {
    if pdhg.stepsize.e_line_search_method == PDHG_FIXED_LINESEARCH {
        let mut lambda = 0.0;
        if pdhg_power_method(pdhg, &mut lambda) != RETCODE_OK {
            return RETCODE_FAILED;
        }
        pdhg.stepsize.d_primal_step = lambda;
        let power_method_lambda = pdhg.stepsize.d_primal_step;
        let problem = &*pdhg.problem;
        let mut a = 0.0;
        let mut b = 0.0;
        cupdlp_two_norm_squared(problem.n_cols, &problem.cost, &mut a);
        cupdlp_two_norm_squared(problem.n_rows, &problem.rhs, &mut b);

        let stepsize = &mut *pdhg.stepsize;
        if a.min(b) > 1e-6 {
            stepsize.d_beta = a / b;
        } else {
            stepsize.d_beta = 1.0;
        }

        stepsize.d_primal_step = 0.8 / stepsize.d_primal_step.sqrt();
        stepsize.d_dual_step = stepsize.d_primal_step;
        stepsize.d_primal_step /= stepsize.d_beta.sqrt();
        stepsize.d_dual_step *= stepsize.d_beta.sqrt();
        if pdhg.settings.n_log_level > 1 {
            cupdlp_printf!(
                "Initial step sizes from power method lambda = {}: primal = {}; dual = {}\n",
                power_method_lambda,
                stepsize.d_primal_step,
                stepsize.d_dual_step
            );
        }
    } else {
        pdhg.stepsize.d_theta = 1.0;

        let problem = &*pdhg.problem;
        let mut a = 0.0;
        let mut b = 0.0;
        cupdlp_two_norm_squared(problem.n_cols, &problem.cost, &mut a);
        cupdlp_two_norm_squared(problem.n_rows, &problem.rhs, &mut b);

        let stepsize = &mut *pdhg.stepsize;
        if a.min(b) > 1e-6 {
            stepsize.d_beta = a / b;
        } else {
            stepsize.d_beta = 1.0;
        }
        stepsize.d_primal_step =
            (1.0 / problem.data().csc().mat_elem_norm_inf) / stepsize.d_beta.sqrt();
        stepsize.d_dual_step = stepsize.d_primal_step * stepsize.d_beta;
        pdhg.iterates.d_last_restart_beta = stepsize.d_beta;
    }

    pdhg.iterates.i_last_restart_iter = 0;
    pdhg.stepsize.d_sum_primal_step = 0.0;
    pdhg.stepsize.d_sum_dual_step = 0.0;
    RETCODE_OK
}

pub fn pdhg_compute_average_iterate(work: &mut CUPDLPwork) {
    let problem = &*work.problem;
    let n_cols = problem.data().n_cols;
    let n_rows = problem.data().n_rows;
    let stepsize = &*work.stepsize;
    let it = &mut *work.iterates;

    let d_primal_scale = if stepsize.d_sum_primal_step > 0.0 { 1.0 / stepsize.d_sum_primal_step } else { 1.0 };
    let d_dual_scale = if stepsize.d_sum_dual_step > 0.0 { 1.0 / stepsize.d_sum_dual_step } else { 1.0 };

    it.x_average.data[..n_cols as usize].copy_from_slice(&it.x_sum[..n_cols as usize]);
    it.y_average.data[..n_rows as usize].copy_from_slice(&it.y_sum[..n_rows as usize]);
    cupdlp_scale_vector(d_primal_scale, &mut it.x_average.data, n_cols);
    cupdlp_scale_vector(d_dual_scale, &mut it.y_average.data, n_rows);

    let timers = &mut *work.timers;
    Ax(problem, timers, &mut it.ax_average, &it.x_average);
    ATy(problem, timers, &mut it.aty_average, &it.y_average);
}

pub fn pdhg_update_average(work: &mut CUPDLPwork) {
    let n_cols = work.problem.data().n_cols;
    let n_rows = work.problem.data().n_rows;
    let stepsize = &mut *work.stepsize;
    let it = &mut *work.iterates;

    let k1 = ((work.timers.n_iter + 1) % 2) as usize;

    // PDLP weighs average iterates in this way
    let d_mean_step_size = (stepsize.d_primal_step * stepsize.d_dual_step).sqrt();
    cupdlp_axpy(n_cols, d_mean_step_size, &it.x[k1].data, &mut it.x_sum);
    cupdlp_axpy(n_rows, d_mean_step_size, &it.y[k1].data, &mut it.y_sum);

    stepsize.d_sum_primal_step += d_mean_step_size;
    stepsize.d_sum_dual_step += d_mean_step_size;
}

pub fn pdhg_update_iterate(pdhg: &mut CUPDLPwork) -> cupdlp_retcode {
    pdhg.timers.n_update_iterate_calls += 1;
    let d_start_time = get_time_stamp();

    match pdhg.stepsize.e_line_search_method {
        PDHG_FIXED_LINESEARCH => pdhg_update_iterate_constant_step_size(pdhg),
        PDHG_MALITSKY_POCK_LINESEARCH => pdhg_update_iterate_malitsky_pock(pdhg),
        PDHG_ADAPTIVE_LINESEARCH => {
            // CUPDLP_CALL jumps to exit_cleanup, which returns RETCODE_OK
            // without updating the average or the timer
            if pdhg_update_iterate_adaptive_step_size(pdhg) != RETCODE_OK {
                return RETCODE_OK;
            }
        }
    }

    pdhg_update_average(pdhg);

    pdhg.timers.d_update_iterate_time += get_time_stamp() - d_start_time;
    RETCODE_OK
}
