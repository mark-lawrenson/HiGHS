//! Port of `highs/pdlp/cupdlp/cupdlp_solver.c`, CPU build.
//!
//! The C passes pointers into the work struct alongside the work struct;
//! here each helper takes the parts it reads and writes.

use super::cupdlp_defs::*;
use super::cupdlp_linalg::*;
use super::cupdlp_proj::{pdhg_project_bounds, pdhg_restart_iterate};
use super::cupdlp_step::*;
use super::cupdlp_utils::*;
use super::glbopts::*;
use crate::cupdlp_printf;

/// `PDHG_Compute_Primal_Feasibility`
pub fn pdhg_compute_primal_feasibility(
    problem: &CUPDLPproblem,
    if_scaled: cupdlp_int,
    row_scale: &[cupdlp_float],
    primal_residual: &mut [cupdlp_float],
    ax: &[cupdlp_float],
    x: &[cupdlp_float],
    d_primal_feasibility: &mut cupdlp_float,
    d_primal_obj: &mut cupdlp_float,
) {
    let lp = problem.data();
    cupdlp_dot(lp.n_cols, x, &problem.cost, d_primal_obj);
    *d_primal_obj = *d_primal_obj * problem.sense_origin + problem.offset;

    let n_rows = lp.n_rows as usize;
    primal_residual[..n_rows].copy_from_slice(&ax[..n_rows]);
    let alpha = -1.0;
    cupdlp_axpy(lp.n_rows, alpha, &problem.rhs, primal_residual);

    let n_eqs = problem.n_eqs as usize;
    cupdlp_proj_neg(&mut primal_residual[n_eqs..], lp.n_rows - problem.n_eqs);

    if if_scaled != 0 {
        cupdlp_edot(primal_residual, row_scale, lp.n_rows);
    }

    cupdlp_two_norm(lp.n_rows, primal_residual, d_primal_feasibility);
}

/// `PDHG_Compute_Dual_Feasibility`
pub fn pdhg_compute_dual_feasibility(
    problem: &CUPDLPproblem,
    if_scaled: cupdlp_int,
    col_scale: &[cupdlp_float],
    d_lower_filtered: &[cupdlp_float],
    d_upper_filtered: &[cupdlp_float],
    dual_residual: &mut [cupdlp_float],
    aty: &[cupdlp_float],
    _x: &[cupdlp_float],
    y: &[cupdlp_float],
    d_dual_feasibility: &mut cupdlp_float,
    d_dual_obj: &mut cupdlp_float,
    _d_complementarity: &mut cupdlp_float,
    d_slack_pos: &mut [cupdlp_float],
    d_slack_neg: &mut [cupdlp_float],
) {
    let lp = problem.data();
    let n_cols = lp.n_cols as usize;
    cupdlp_dot(lp.n_rows, y, &problem.rhs, d_dual_obj);

    // compute c - A'y
    dual_residual[..n_cols].copy_from_slice(&aty[..n_cols]);
    let alpha = -1.0;
    cupdlp_scale_vector(alpha, dual_residual, lp.n_cols);

    let alpha = 1.0;
    cupdlp_axpy(lp.n_cols, alpha, &problem.cost, dual_residual);

    d_slack_pos[..n_cols].copy_from_slice(&dual_residual[..n_cols]);
    cupdlp_proj_pos(d_slack_pos, lp.n_cols);
    cupdlp_edot(d_slack_pos, &problem.has_lower, lp.n_cols);

    let mut temp = 0.0;
    cupdlp_dot(lp.n_cols, d_slack_pos, d_lower_filtered, &mut temp);
    *d_dual_obj += temp;

    d_slack_neg[..n_cols].copy_from_slice(&dual_residual[..n_cols]);
    cupdlp_proj_neg(d_slack_neg, lp.n_cols);
    cupdlp_scale_vector(-1.0, d_slack_neg, lp.n_cols);
    cupdlp_edot(d_slack_neg, &problem.has_upper, lp.n_cols);

    cupdlp_dot(lp.n_cols, d_slack_neg, d_upper_filtered, &mut temp);
    *d_dual_obj -= temp;

    *d_dual_obj = *d_dual_obj * problem.sense_origin + problem.offset;

    let alpha = -1.0;
    cupdlp_axpy(lp.n_cols, alpha, d_slack_pos, dual_residual);
    let alpha = 1.0;
    cupdlp_axpy(lp.n_cols, alpha, d_slack_neg, dual_residual);

    if if_scaled != 0 {
        cupdlp_edot(dual_residual, col_scale, lp.n_cols);
    }

    cupdlp_two_norm(lp.n_cols, dual_residual, d_dual_feasibility);
}

/// `PDHG_Compute_Primal_Infeasibility`: the ray buffers are resobj's
/// `dualInfeasRay`, `dualInfeasLbRay`, `dualInfeasUbRay` and `dualInfeasConstr`.
pub fn pdhg_compute_primal_infeasibility(
    problem: &CUPDLPproblem,
    if_scaled: cupdlp_int,
    col_scale: &[cupdlp_float],
    dual_infeas_ray: &mut [cupdlp_float],
    dual_infeas_lb_ray: &mut [cupdlp_float],
    dual_infeas_ub_ray: &mut [cupdlp_float],
    dual_infeas_constr: &mut [cupdlp_float],
    y: &[cupdlp_float],
    d_slack_pos: &[cupdlp_float],
    d_slack_neg: &[cupdlp_float],
    aty: &[cupdlp_float],
    dual_obj: cupdlp_float,
    d_primal_infeas_obj: &mut cupdlp_float,
    d_primal_infeas_res: &mut cupdlp_float,
) {
    let data = problem.data();
    let n_rows = data.n_rows;
    let n_cols = data.n_cols;

    let mut y_nrm_sq = 1.0;
    let mut slack_pos_nrm_sq = 1.0;
    let mut slack_neg_sq = 1.0;

    // y, ldb ray
    dual_infeas_ray[..n_rows as usize].copy_from_slice(&y[..n_rows as usize]);
    dual_infeas_lb_ray[..n_cols as usize].copy_from_slice(&d_slack_pos[..n_cols as usize]);
    dual_infeas_ub_ray[..n_cols as usize].copy_from_slice(&d_slack_neg[..n_cols as usize]);
    cupdlp_two_norm_squared(n_rows, dual_infeas_ray, &mut y_nrm_sq);
    cupdlp_two_norm_squared(n_cols, dual_infeas_lb_ray, &mut slack_pos_nrm_sq);
    cupdlp_two_norm_squared(n_cols, dual_infeas_ub_ray, &mut slack_neg_sq);
    let mut d_scale = (y_nrm_sq + slack_pos_nrm_sq + slack_neg_sq).sqrt();
    if d_scale < 1e-8 {
        d_scale = 1.0;
    }
    cupdlp_scale_vector(1.0 / d_scale, dual_infeas_ray, n_rows);
    cupdlp_scale_vector(1.0 / d_scale, dual_infeas_lb_ray, n_cols);
    cupdlp_scale_vector(1.0 / d_scale, dual_infeas_ub_ray, n_cols);

    // dual obj
    *d_primal_infeas_obj = (dual_obj - problem.offset) / problem.sense_origin / d_scale;

    // dual constraints [ATy1 + GTy2 + lambda]
    // #3679: return the larger of the scaled and unscaled residuals
    dual_infeas_constr[..n_cols as usize].copy_from_slice(&aty[..n_cols as usize]);
    cupdlp_scale_vector(1.0 / d_scale, dual_infeas_constr, n_cols);
    let alpha = 1.0;
    cupdlp_axpy(n_cols, alpha, dual_infeas_lb_ray, dual_infeas_constr);
    let alpha = -1.0;
    cupdlp_axpy(n_cols, alpha, dual_infeas_ub_ray, dual_infeas_constr);
    cupdlp_two_norm(n_cols, dual_infeas_constr, d_primal_infeas_res);
    if if_scaled != 0 {
        let mut d_unscaled_res = 0.0;
        cupdlp_edot(dual_infeas_constr, col_scale, n_cols);
        cupdlp_two_norm(n_cols, dual_infeas_constr, &mut d_unscaled_res);
        *d_primal_infeas_res = MAX(*d_primal_infeas_res, d_unscaled_res);
    }
}

/// `PDHG_Compute_Dual_Infeasibility`: the buffers are resobj's
/// `primalInfeasRay`, `primalInfeasConstr` and `primalInfeasBound`.
pub fn pdhg_compute_dual_infeasibility(
    problem: &CUPDLPproblem,
    if_scaled: cupdlp_int,
    row_scale: &[cupdlp_float],
    col_scale: &[cupdlp_float],
    primal_infeas_ray: &mut [cupdlp_float],
    primal_infeas_constr: &mut [cupdlp_float],
    primal_infeas_bound: &mut [cupdlp_float],
    x: &[cupdlp_float],
    ax: &[cupdlp_float],
    primal_obj: cupdlp_float,
    d_dual_infeas_obj: &mut cupdlp_float,
    d_dual_infeas_res: &mut cupdlp_float,
) {
    let data = problem.data();
    let n_rows = data.n_rows;
    let n_cols = data.n_cols;
    let n_eqs = problem.n_eqs;
    let mut p_scale = 1.0;
    let mut p_constr_res_sq = 0.0;
    let mut p_bound_lb_res_sq = 0.0;
    let mut p_bound_ub_res_sq = 0.0;

    // x ray
    primal_infeas_ray[..n_cols as usize].copy_from_slice(&x[..n_cols as usize]);
    cupdlp_two_norm(n_cols, primal_infeas_ray, &mut p_scale);
    if p_scale < 1e-8 {
        p_scale = 1.0;
    }
    cupdlp_scale_vector(1.0 / p_scale, primal_infeas_ray, n_cols);

    // primal obj
    *d_dual_infeas_obj = (primal_obj - problem.offset) / problem.sense_origin / p_scale;

    // primal constraints [Ax, min(Gx, 0)]
    primal_infeas_constr[..n_rows as usize].copy_from_slice(&ax[..n_rows as usize]);
    cupdlp_scale_vector(1.0 / p_scale, primal_infeas_constr, n_rows);
    cupdlp_proj_neg(&mut primal_infeas_constr[n_eqs as usize..], n_rows - n_eqs);
    cupdlp_two_norm_squared(n_rows, primal_infeas_constr, &mut p_constr_res_sq);

    // primal bound
    // lb
    primal_infeas_bound[..n_cols as usize].copy_from_slice(&primal_infeas_ray[..n_cols as usize]);
    cupdlp_proj_neg(primal_infeas_bound, n_cols);
    cupdlp_edot(primal_infeas_bound, &problem.has_lower, n_cols);
    cupdlp_two_norm_squared(n_cols, primal_infeas_bound, &mut p_bound_lb_res_sq);
    // ub
    primal_infeas_bound[..n_cols as usize].copy_from_slice(&primal_infeas_ray[..n_cols as usize]);
    cupdlp_proj_pos(primal_infeas_bound, n_cols);
    cupdlp_edot(primal_infeas_bound, &problem.has_upper, n_cols);
    cupdlp_two_norm_squared(n_cols, primal_infeas_bound, &mut p_bound_ub_res_sq);

    // sum up
    *d_dual_infeas_res = (p_constr_res_sq + p_bound_lb_res_sq + p_bound_ub_res_sq).sqrt();

    if if_scaled != 0 {
        // Unscaled residual of the same ray
        cupdlp_edot(primal_infeas_constr, row_scale, n_rows);
        cupdlp_two_norm_squared(n_rows, primal_infeas_constr, &mut p_constr_res_sq);
        // lb
        primal_infeas_bound[..n_cols as usize].copy_from_slice(&primal_infeas_ray[..n_cols as usize]);
        cupdlp_proj_neg(primal_infeas_bound, n_cols);
        cupdlp_edot(primal_infeas_bound, &problem.has_lower, n_cols);
        cupdlp_ediv(primal_infeas_bound, col_scale, n_cols);
        cupdlp_two_norm_squared(n_cols, primal_infeas_bound, &mut p_bound_lb_res_sq);
        // ub
        primal_infeas_bound[..n_cols as usize].copy_from_slice(&primal_infeas_ray[..n_cols as usize]);
        cupdlp_proj_pos(primal_infeas_bound, n_cols);
        cupdlp_edot(primal_infeas_bound, &problem.has_upper, n_cols);
        cupdlp_ediv(primal_infeas_bound, col_scale, n_cols);
        cupdlp_two_norm_squared(n_cols, primal_infeas_bound, &mut p_bound_ub_res_sq);
        *d_dual_infeas_res =
            MAX(*d_dual_infeas_res, (p_constr_res_sq + p_bound_lb_res_sq + p_bound_ub_res_sq).sqrt());
    }
}

/// must be called after PDHG_Compute_Residuals(CUPDLPwork *work)
/// because it needs resobj->dSlackPos and resobj->dSlackNeg
pub fn pdhg_compute_infeas_residuals(work: &mut CUPDLPwork) {
    let k = (work.timers.n_iter % 2) as usize;
    let problem = &*work.problem;
    let it = &*work.iterates;
    let r = &mut *work.resobj;
    let if_scaled = work.scaling.if_scaled;

    // current solution
    pdhg_compute_primal_infeasibility(
        problem,
        if_scaled,
        &work.col_scale,
        &mut r.dual_infeas_ray,
        &mut r.dual_infeas_lb_ray,
        &mut r.dual_infeas_ub_ray,
        &mut r.dual_infeas_constr,
        &it.y[k].data,
        &r.d_slack_pos,
        &r.d_slack_neg,
        &it.aty[k].data,
        r.d_dual_obj,
        &mut r.d_primal_infeas_obj,
        &mut r.d_primal_infeas_res,
    );
    pdhg_compute_dual_infeasibility(
        problem,
        if_scaled,
        &work.row_scale,
        &work.col_scale,
        &mut r.primal_infeas_ray,
        &mut r.primal_infeas_constr,
        &mut r.primal_infeas_bound,
        &it.x[k].data,
        &it.ax[k].data,
        r.d_primal_obj,
        &mut r.d_dual_infeas_obj,
        &mut r.d_dual_infeas_res,
    );

    // average solution
    pdhg_compute_primal_infeasibility(
        problem,
        if_scaled,
        &work.col_scale,
        &mut r.dual_infeas_ray,
        &mut r.dual_infeas_lb_ray,
        &mut r.dual_infeas_ub_ray,
        &mut r.dual_infeas_constr,
        &it.y_average.data,
        &r.d_slack_pos_average,
        &r.d_slack_neg_average,
        &it.aty_average.data,
        r.d_dual_obj_average,
        &mut r.d_primal_infeas_obj_average,
        &mut r.d_primal_infeas_res_average,
    );
    pdhg_compute_dual_infeasibility(
        problem,
        if_scaled,
        &work.row_scale,
        &work.col_scale,
        &mut r.primal_infeas_ray,
        &mut r.primal_infeas_constr,
        &mut r.primal_infeas_bound,
        &it.x_average.data,
        &it.ax_average.data,
        r.d_primal_obj_average,
        &mut r.d_dual_infeas_obj_average,
        &mut r.d_dual_infeas_res_average,
    );
}

pub fn pdhg_compute_residuals(work: &mut CUPDLPwork) {
    let k = (work.timers.n_iter % 2) as usize;
    let problem = &*work.problem;
    let it = &*work.iterates;
    let r = &mut *work.resobj;
    let if_scaled = work.scaling.if_scaled;

    pdhg_compute_primal_feasibility(
        problem,
        if_scaled,
        &work.row_scale,
        &mut r.primal_residual,
        &it.ax[k].data,
        &it.x[k].data,
        &mut r.d_primal_feas,
        &mut r.d_primal_obj,
    );
    pdhg_compute_dual_feasibility(
        problem,
        if_scaled,
        &work.col_scale,
        &r.d_lower_filtered,
        &r.d_upper_filtered,
        &mut r.dual_residual,
        &it.aty[k].data,
        &it.x[k].data,
        &it.y[k].data,
        &mut r.d_dual_feas,
        &mut r.d_dual_obj,
        &mut r.d_complementarity,
        &mut r.d_slack_pos,
        &mut r.d_slack_neg,
    );

    pdhg_compute_primal_feasibility(
        problem,
        if_scaled,
        &work.row_scale,
        &mut r.primal_residual_average,
        &it.ax_average.data,
        &it.x_average.data,
        &mut r.d_primal_feas_average,
        &mut r.d_primal_obj_average,
    );
    pdhg_compute_dual_feasibility(
        problem,
        if_scaled,
        &work.col_scale,
        &r.d_lower_filtered,
        &r.d_upper_filtered,
        &mut r.dual_residual_average,
        &it.aty_average.data,
        &it.x_average.data,
        &it.y_average.data,
        &mut r.d_dual_feas_average,
        &mut r.d_dual_obj_average,
        &mut r.d_complementarity_average,
        &mut r.d_slack_pos_average,
        &mut r.d_slack_neg_average,
    );

    r.d_duality_gap = r.d_primal_obj - r.d_dual_obj;
    r.d_rel_obj_gap =
        (r.d_primal_obj - r.d_dual_obj).abs() / (1.0 + r.d_primal_obj.abs() + r.d_dual_obj.abs());

    r.d_duality_gap_average = r.d_primal_obj_average - r.d_dual_obj_average;
    r.d_rel_obj_gap_average = (r.d_primal_obj_average - r.d_dual_obj_average).abs()
        / (1.0 + r.d_primal_obj_average.abs() + r.d_dual_obj_average.abs());
}

pub fn pdhg_init_variables(has_variables: cupdlp_int, work: &mut CUPDLPwork) {
    let k = (work.timers.n_iter % 2) as usize;
    let n_cols = work.problem.data().n_cols;
    let n_rows = work.problem.data().n_rows;
    let problem = &*work.problem;
    let it = &mut *work.iterates;

    if has_variables == 0 {
        it.x[k].data[..n_cols as usize].fill(0.0);
    }

    // XXX: PDLP Does not project x0,  so we uncomment for 1-1 comparison
    pdhg_project_bounds(problem, &mut it.x[k].data);
    let mut x_norm = 0.0;
    cupdlp_two_norm(n_cols, &it.x[k].data, &mut x_norm);
    if work.settings.n_log_level > 0 {
        cupdlp_printf!("||x0||_2 = {:e}\n", x_norm);
    }

    if has_variables == 0 {
        it.y[k].data[..n_rows as usize].fill(0.0);
    }

    let timers = &mut *work.timers;
    Ax(problem, timers, &mut it.ax[k], &it.x[k]);
    ATy(problem, timers, &mut it.aty[k], &it.y[k]);

    it.x_sum[..n_cols as usize].fill(0.0);
    it.y_sum[..n_rows as usize].fill(0.0);
    it.x_average.data[..n_cols as usize].fill(0.0);
    it.y_average.data[..n_rows as usize].fill(0.0);

    pdhg_project_bounds(problem, &mut it.x_sum);
    pdhg_project_bounds(problem, &mut it.x_average.data);

    work.stepsize.d_sum_primal_step = 0.0;
    work.stepsize.d_sum_dual_step = 0.0;

    it.x_last_restart[..n_cols as usize].fill(0.0);
    it.y_last_restart[..n_rows as usize].fill(0.0);
}

pub fn pdhg_check_primal_infeasibility(
    pdhg: &CUPDLPwork,
    d_primal_infeas_obj: cupdlp_float,
    d_primal_infeas_res: cupdlp_float,
) -> termination_code {
    let mut primal_code = FEASIBLE;
    if d_primal_infeas_obj > 0.0 {
        if d_primal_infeas_res < pdhg.resobj.d_feas_tol * d_primal_infeas_obj {
            primal_code = INFEASIBLE;
        }
    }
    primal_code
}

pub fn pdhg_check_dual_infeasibility(
    pdhg: &CUPDLPwork,
    d_dual_infeas_obj: cupdlp_float,
    d_dual_infeas_res: cupdlp_float,
) -> termination_code {
    let mut dual_code = FEASIBLE;
    if d_dual_infeas_obj < 0.0 {
        if d_dual_infeas_res < -pdhg.resobj.d_feas_tol * d_dual_infeas_obj {
            dual_code = INFEASIBLE;
        }
    }
    dual_code
}

pub fn pdhg_check_infeasibility(pdhg: &mut CUPDLPwork, bool_print: bool) -> termination_code {
    let mut t_code = FEASIBLE;
    let (po, pr) = (pdhg.resobj.d_primal_infeas_obj, pdhg.resobj.d_primal_infeas_res);
    let (dobj, dres) = (pdhg.resobj.d_dual_infeas_obj, pdhg.resobj.d_dual_infeas_res);
    let (poa, pra) = (pdhg.resobj.d_primal_infeas_obj_average, pdhg.resobj.d_primal_infeas_res_average);
    let (doa, dra) = (pdhg.resobj.d_dual_infeas_obj_average, pdhg.resobj.d_dual_infeas_res_average);

    // current solution
    if pdhg_check_primal_infeasibility(pdhg, po, pr) == INFEASIBLE {
        pdhg.resobj.primal_code = INFEASIBLE;
        pdhg.resobj.term_infeas_iterate = LAST_ITERATE;
        t_code = INFEASIBLE_OR_UNBOUNDED;
    }
    if pdhg_check_dual_infeasibility(pdhg, dobj, dres) == INFEASIBLE {
        pdhg.resobj.dual_code = INFEASIBLE;
        pdhg.resobj.term_infeas_iterate = LAST_ITERATE;
        t_code = INFEASIBLE_OR_UNBOUNDED;
    }

    // average solution
    if pdhg_check_primal_infeasibility(pdhg, poa, pra) == INFEASIBLE {
        pdhg.resobj.primal_code = INFEASIBLE;
        pdhg.resobj.term_infeas_iterate = AVERAGE_ITERATE;
        t_code = INFEASIBLE_OR_UNBOUNDED;
    }
    if pdhg_check_dual_infeasibility(pdhg, doa, dra) == INFEASIBLE {
        pdhg.resobj.dual_code = INFEASIBLE;
        pdhg.resobj.term_infeas_iterate = AVERAGE_ITERATE;
        t_code = INFEASIBLE_OR_UNBOUNDED;
    }

    if bool_print {
        println!("Last iter:");
        println!("  Primal obj = {:+.4e}, res = {:+.4e}", po, pr);
        println!("  Dual   obj = {:+.4e}, res = {:+.4e}", dobj, dres);
        println!("Average iter:");
        println!("  Primal obj = {:+.4e}, res = {:+.4e}", poa, pra);
        println!("  Dual   obj = {:+.4e}, res = {:+.4e}", doa, dra);
    }
    t_code
}

pub fn pdhg_check_termination(pdhg: &CUPDLPwork, bool_print: bool) -> cupdlp_bool {
    let settings = &pdhg.settings;
    let resobj = &pdhg.resobj;
    let scaling = &pdhg.scaling;
    if PDHG_DISPLAY_TERMINATION_CHECK && bool_print {
        cupdlp_printf!(
            "Termination check: {:e}|{:e}  {:e}|{:e}  {:e}|{:e}\n",
            resobj.d_primal_feas,
            settings.d_primal_tol * (1.0 + scaling.d_norm_rhs),
            resobj.d_dual_feas,
            settings.d_dual_tol * (1.0 + scaling.d_norm_cost),
            resobj.d_rel_obj_gap,
            settings.d_gap_tol
        );
    }
    let mut bool_pass = (resobj.d_primal_feas < settings.d_primal_tol * (1.0 + scaling.d_norm_rhs))
        && (resobj.d_dual_feas < settings.d_dual_tol * (1.0 + scaling.d_norm_cost));
    bool_pass = bool_pass && (resobj.d_rel_obj_gap < settings.d_gap_tol);
    bool_pass
}

pub fn pdhg_check_termination_average(pdhg: &CUPDLPwork, bool_print: bool) -> cupdlp_bool {
    let settings = &pdhg.settings;
    let resobj = &pdhg.resobj;
    let scaling = &pdhg.scaling;
    if PDHG_DISPLAY_TERMINATION_CHECK && bool_print {
        cupdlp_printf!(
            "Termination check: {:e}|{:e}  {:e}|{:e}  {:e}|{:e}\n",
            resobj.d_primal_feas_average,
            settings.d_primal_tol * (1.0 + scaling.d_norm_rhs),
            resobj.d_dual_feas_average,
            settings.d_dual_tol * (1.0 + scaling.d_norm_cost),
            resobj.d_rel_obj_gap_average,
            settings.d_gap_tol
        );
    }
    (resobj.d_primal_feas_average < settings.d_primal_tol * (1.0 + scaling.d_norm_rhs))
        && (resobj.d_dual_feas_average < settings.d_dual_tol * (1.0 + scaling.d_norm_cost))
        && (resobj.d_rel_obj_gap_average < settings.d_gap_tol)
}

pub fn pdhg_print_header(_pdhg: &CUPDLPwork) {
    cupdlp_printf!(
        "{:>9}  {:>15}  {:>15}   {:>8}  {:>10}  {:>8} {:>7}\n",
        "Iter",
        "Primal.Obj",
        "Dual.Obj",
        "Gap",
        "Primal.Inf",
        "Dual.Inf",
        "Time"
    );
}

fn time_string(t: f64) -> String {
    if t < 100.0 { format!("{:6.2}s", t) } else { format!("{:6}s", t as cupdlp_int) }
}

pub fn pdhg_print_iter(pdhg: &CUPDLPwork) {
    let resobj = &pdhg.resobj;
    let timers = &pdhg.timers;
    let scaling = &pdhg.scaling;
    cupdlp_printf!(
        "{:9}  {:+15.8e}  {:+15.8e}  {:+8.2e}  {:10.2e}  {:8.2e} {:>7} [L]\n",
        timers.n_iter,
        resobj.d_primal_obj,
        resobj.d_dual_obj,
        resobj.d_rel_obj_gap,
        resobj.d_primal_feas / (1.0 + scaling.d_norm_rhs),
        resobj.d_dual_feas / (1.0 + scaling.d_norm_cost),
        time_string(timers.d_solving_time)
    );
}

pub fn pdhg_print_iter_average(pdhg: &CUPDLPwork) {
    let resobj = &pdhg.resobj;
    let timers = &pdhg.timers;
    let scaling = &pdhg.scaling;
    cupdlp_printf!(
        "{:9}  {:+15.8e}  {:+15.8e}  {:+8.2e}  {:10.2e}  {:8.2e} {:>7} [A]\n",
        timers.n_iter,
        resobj.d_primal_obj_average,
        resobj.d_dual_obj_average,
        resobj.d_rel_obj_gap_average,
        resobj.d_primal_feas_average / (1.0 + scaling.d_norm_rhs),
        resobj.d_dual_feas_average / (1.0 + scaling.d_norm_cost),
        time_string(timers.d_solving_time)
    );
}

pub fn pdhg_compute_solving_time(pdhg: &mut CUPDLPwork) {
    pdhg.timers.d_solving_time = get_time_stamp() - pdhg.timers.d_solving_beg;
}

pub fn pdhg_solve(has_variables: cupdlp_int, pdhg: &mut CUPDLPwork) -> cupdlp_retcode {
    pdhg.timers.n_iter = 0;
    pdhg.timers.d_solving_beg = get_time_stamp();

    if pdhg_init_step_sizes(pdhg) != RETCODE_OK {
        return RETCODE_FAILED;
    }

    pdhg_init_variables(has_variables, pdhg);

    // Repeat the iteration logging header periodically if logging style
    // is minimal (nLogLevel=1), initialising iter_log_since_header so that
    // an initial header is printed
    let iter_log_between_header = 50;
    let mut iter_log_since_header = iter_log_between_header;

    // Main loop!
    pdhg.timers.n_iter = 0;
    while pdhg.timers.n_iter < pdhg.settings.n_iter_lim {
        pdhg_compute_solving_time(pdhg);

        let n_iter = pdhg.timers.n_iter;
        let n_iter_lim = pdhg.settings.n_iter_lim;
        let d_solving_time = pdhg.timers.d_solving_time;
        let d_time_lim = pdhg.settings.d_time_lim;

        let mut bool_checking = (n_iter < 10) || (n_iter == (n_iter_lim - 1)) || (d_solving_time > d_time_lim);
        bool_checking = bool_checking || (n_iter % CUPDLP_RELEASE_INTERVAL) == 0;
        let mut bool_print = (bool_checking
            && (n_iter % (CUPDLP_RELEASE_INTERVAL.wrapping_mul(pdhg.settings.n_log_interval))) == 0)
            || (n_iter == (n_iter_lim - 1))
            || (d_solving_time > d_time_lim);
        // Ensure that bool_print is false if the logging level has been
        // set to 0 via the HiGHS option
        bool_print = pdhg.settings.n_log_level > 0 && bool_print;
        // Full printing is false only if the logging level has been set to
        // 0 or 1 via the HiGHS option
        let full_print = pdhg.settings.n_log_level >= 2;
        if bool_checking {
            pdhg_compute_average_iterate(pdhg);
            pdhg_compute_residuals(pdhg);
            pdhg_compute_infeas_residuals(pdhg);

            if bool_print {
                if full_print || iter_log_since_header == iter_log_between_header {
                    pdhg_print_header(pdhg);
                    iter_log_since_header = 0;
                }
                let print_iter = n_iter == 0 || full_print;
                let print_iter_average = n_iter > 0 || full_print;
                if print_iter {
                    pdhg_print_iter(pdhg);
                }
                if print_iter_average {
                    pdhg_print_iter_average(pdhg);
                }
                iter_log_since_header += 1;
            }

            // Termination check printing is only done when printing is full
            let termination_print = bool_print && full_print;
            if pdhg_check_termination(pdhg, termination_print) {
                pdhg.resobj.term_iterate = LAST_ITERATE;
                pdhg.resobj.term_code = OPTIMAL;
                break;
            }

            if pdhg_check_termination_average(pdhg, termination_print) {
                let k = (n_iter % 2) as usize;
                let n_cols = pdhg.problem.n_cols as usize;
                let n_rows = pdhg.problem.n_rows as usize;
                let it = &mut *pdhg.iterates;
                it.x[k].data[..n_cols].copy_from_slice(&it.x_average.data[..n_cols]);
                it.y[k].data[..n_rows].copy_from_slice(&it.y_average.data[..n_rows]);
                it.ax[k].data[..n_rows].copy_from_slice(&it.ax_average.data[..n_rows]);
                it.aty[k].data[..n_cols].copy_from_slice(&it.aty_average.data[..n_cols]);
                let r = &mut *pdhg.resobj;
                r.d_slack_pos[..n_cols].copy_from_slice(&r.d_slack_pos_average[..n_cols]);
                r.d_slack_neg[..n_cols].copy_from_slice(&r.d_slack_neg_average[..n_cols]);

                r.term_iterate = AVERAGE_ITERATE;
                r.term_code = OPTIMAL;
                break;
            }

            if pdhg_check_infeasibility(pdhg, false) == INFEASIBLE_OR_UNBOUNDED {
                pdhg.resobj.term_code = INFEASIBLE_OR_UNBOUNDED;
                break;
            }

            if pdhg.timers.d_solving_time > pdhg.settings.d_time_lim {
                pdhg.resobj.term_code = TIMELIMIT_OR_ITERLIMIT;
                break;
            }

            if pdhg.timers.n_iter >= (pdhg.settings.n_iter_lim - 1) {
                pdhg.resobj.term_code = TIMELIMIT_OR_ITERLIMIT;
                break;
            }

            pdhg_restart_iterate(pdhg);
        }

        if pdhg_update_iterate(pdhg) == RETCODE_FAILED {
            pdhg.resobj.term_code = TIMELIMIT_OR_ITERLIMIT;
            break;
        }
        pdhg.timers.n_iter += 1;
    }

    // print at last
    let timers_n_iter = pdhg.timers.n_iter;
    if pdhg.settings.n_log_level > 0 && timers_n_iter > 0 {
        let full_print = pdhg.settings.n_log_level >= 2;
        if full_print {
            pdhg_print_header(pdhg);
        }
        let print_iter = pdhg.resobj.term_iterate == LAST_ITERATE || full_print;
        let print_iter_average = pdhg.resobj.term_iterate == AVERAGE_ITERATE || full_print;
        if print_iter {
            pdhg_print_iter(pdhg);
        }
        if print_iter_average {
            pdhg_print_iter_average(pdhg);
        }
    }

    if pdhg.settings.n_log_level > 0 {
        let resobj = &pdhg.resobj;
        let scaling = &pdhg.scaling;
        let timers = &pdhg.timers;
        let settings = &pdhg.settings;
        cupdlp_printf!("\n");
        cupdlp_printf!("{:<27} ", "Solving information:");

        match resobj.term_code {
            OPTIMAL => {
                if resobj.term_iterate == LAST_ITERATE {
                    cupdlp_printf!("Optimal current solution.\n");
                } else {
                    cupdlp_printf!("Optimal average solution.\n");
                }
            }
            TIMELIMIT_OR_ITERLIMIT => {
                if timers.d_solving_time > settings.d_time_lim {
                    cupdlp_printf!("Time limit reached.\n");
                } else if timers.n_iter >= (settings.n_iter_lim - 1) {
                    cupdlp_printf!("Iteration limit reached.\n");
                }
            }
            INFEASIBLE_OR_UNBOUNDED => {
                if resobj.primal_code == INFEASIBLE && resobj.dual_code == FEASIBLE {
                    cupdlp_printf!("Infeasible or unbounded: primal infeasible.");
                } else if resobj.primal_code == FEASIBLE && resobj.dual_code == INFEASIBLE {
                    cupdlp_printf!("Infeasible or unbounded: dual infeasible.");
                } else {
                    cupdlp_printf!("Infeasible or unbounded: both primal and dual infeasible.");
                }
                if resobj.term_infeas_iterate == LAST_ITERATE {
                    cupdlp_printf!(" [L]\n");
                } else {
                    cupdlp_printf!(" [A]\n");
                }
            }
            _ => {
                cupdlp_printf!("Unexpected.\n");
            }
        }

        let (pobj, dobj, pfeas, dfeas, gap, relgap) =
            if resobj.term_code == OPTIMAL && resobj.term_iterate == AVERAGE_ITERATE {
                (
                    resobj.d_primal_obj_average,
                    resobj.d_dual_obj_average,
                    resobj.d_primal_feas_average,
                    resobj.d_dual_feas_average,
                    resobj.d_duality_gap_average,
                    resobj.d_rel_obj_gap_average,
                )
            } else {
                (
                    resobj.d_primal_obj,
                    resobj.d_dual_obj,
                    resobj.d_primal_feas,
                    resobj.d_dual_feas,
                    resobj.d_duality_gap,
                    resobj.d_rel_obj_gap,
                )
            };
        cupdlp_printf!("{:>27} {:+15.8e}\n", "Primal objective:", pobj);
        cupdlp_printf!("{:>27} {:+15.8e}\n", "Dual objective:", dobj);
        cupdlp_printf!("{:>27} {:8.2e} / {:8.2e}\n", "Primal infeas (abs/rel):", pfeas, pfeas / (1.0 + scaling.d_norm_rhs));
        cupdlp_printf!("{:>27} {:8.2e} / {:8.2e}\n", "Dual infeas (abs/rel):", dfeas, dfeas / (1.0 + scaling.d_norm_cost));
        cupdlp_printf!("{:>27} {:8.2e} / {:8.2e}\n", "Duality gap (abs/rel):", gap.abs(), relgap);
        cupdlp_printf!("{:>27} {}\n", "Number of iterations:", timers.n_iter);
        cupdlp_printf!("\n");
    }

    if pdhg.settings.n_log_level > 1 {
        let timers = &pdhg.timers;
        cupdlp_printf!("Timing information:\n");
        cupdlp_printf!(
            "{:>21} {:e} in {} iterations\n",
            "Total solver time",
            timers.d_solving_time + timers.d_scaling_time + timers.d_presolve_time,
            timers.n_iter
        );
        cupdlp_printf!("{:>21} {:e} in {} iterations\n", "Solve time", timers.d_solving_time, timers.n_iter);
        cupdlp_printf!("{:>21} {:e} \n", "Iters per sec", timers.n_iter as f64 / timers.d_solving_time);
        cupdlp_printf!("{:>21} {:e}\n", "Scaling time", timers.d_scaling_time);
        cupdlp_printf!("{:>21} {:e}\n", "Presolve time", timers.d_presolve_time);
        cupdlp_printf!("{:>21} {:e} in {} calls\n", "Ax", timers.d_ax_time, timers.n_ax_calls);
        cupdlp_printf!("{:>21} {:e} in {} calls\n", "Aty", timers.d_aty_time, timers.n_aty_calls);
        cupdlp_printf!(
            "{:>21} {:e} in {} calls\n",
            "ComputeResiduals",
            timers.d_compute_residuals_time,
            timers.n_compute_residuals_calls
        );
        cupdlp_printf!(
            "{:>21} {:e} in {} calls\n",
            "UpdateIterates",
            timers.d_update_iterate_time,
            timers.n_update_iterate_calls
        );
    }
    RETCODE_OK
}

/// `PDHG_PreSolve`: puts a HiGHS solution into the cuPDLP-C iterates for a hot start.
pub fn pdhg_pre_solve(
    pdhg: &mut CUPDLPwork,
    n_cols_origin: cupdlp_int,
    constraint_new_idx: &[cupdlp_int],
    constraint_type: &[cupdlp_int],
    col_value: &[cupdlp_float],
    _col_dual: &[cupdlp_float],
    row_value: &[cupdlp_float],
    row_dual: &[cupdlp_float],
    value_valid: cupdlp_int,
    dual_valid: cupdlp_int,
) -> cupdlp_retcode {
    if value_valid == 0 || dual_valid == 0 {
        // Nothing to presolve
        return RETCODE_OK;
    }
    let n_cols = pdhg.problem.n_cols as usize;
    let n_rows = pdhg.problem.n_rows as usize;
    let sense = pdhg.problem.sense_origin;

    let mut col_buffer = vec![0.0; n_cols];
    let mut row_buffer = vec![0.0; n_rows];

    let it = &mut *pdhg.iterates;
    it.x[0].data[..n_cols].fill(0.0);
    it.y[0].data[..n_rows].fill(0.0);

    let mut i_col = 0usize;
    while i_col < n_cols_origin as usize {
        col_buffer[i_col] = col_value[i_col];
        i_col += 1;
    }

    for i_row in 0..n_rows {
        let mu = if constraint_type[i_row] == 1 { -1.0 } else { 1.0 };
        row_buffer[constraint_new_idx[i_row] as usize] = sense * mu * row_dual[i_row];
        if constraint_type[i_row] == 3 {
            col_buffer[i_col] = row_value[i_row];
            i_col += 1;
        }
    }

    it.x[0].data[..n_cols].copy_from_slice(&col_buffer);
    it.y[0].data[..n_rows].copy_from_slice(&row_buffer);

    // Scale
    if pdhg.scaling.if_scaled != 0 {
        cupdlp_edot(&mut it.x[0].data, &pdhg.col_scale, n_cols as cupdlp_int);
        cupdlp_edot(&mut it.y[0].data, &pdhg.row_scale, n_rows as cupdlp_int);
    }
    RETCODE_OK
}

/// `PDHG_PostSolve`: the HiGHS solution from the cuPDLP-C iterates.
pub fn pdhg_post_solve(
    pdhg: &mut CUPDLPwork,
    n_cols_origin: cupdlp_int,
    constraint_new_idx: Option<&[cupdlp_int]>,
    constraint_type: Option<&[cupdlp_int]>,
    col_value: Option<&mut [cupdlp_float]>,
    col_dual: Option<&mut [cupdlp_float]>,
    row_value: Option<&mut [cupdlp_float]>,
    row_dual: Option<&mut [cupdlp_float]>,
    value_valid: Option<&mut cupdlp_int>,
    dual_valid: Option<&mut cupdlp_int>,
) -> cupdlp_retcode {
    let n_cols = pdhg.problem.n_cols;
    let n_rows = pdhg.problem.n_rows;
    let sense = pdhg.problem.sense_origin;
    let nco = n_cols_origin as usize;

    let mut col_value_flag = 0;
    let mut col_dual_flag = 0;
    let mut row_value_flag = 0;
    let mut row_dual_flag = 0;

    let mut col_buffer = vec![0.0; n_cols as usize];
    let mut row_buffer = vec![0.0; n_rows as usize];
    let mut col_buffer2 = vec![0.0; n_cols as usize];

    let k = (pdhg.timers.n_iter % 2) as usize;
    let it = &mut *pdhg.iterates;
    let r = &mut *pdhg.resobj;

    // unscale
    if pdhg.scaling.if_scaled != 0 {
        cupdlp_ediv(&mut it.x[k].data, &pdhg.col_scale, n_cols);
        cupdlp_ediv(&mut it.y[k].data, &pdhg.row_scale, n_rows);
        cupdlp_edot(&mut r.d_slack_pos, &pdhg.col_scale, n_cols);
        cupdlp_edot(&mut r.d_slack_neg, &pdhg.col_scale, n_cols);
        cupdlp_edot(&mut it.ax[k].data, &pdhg.row_scale, n_rows);
        cupdlp_edot(&mut it.aty[k].data, &pdhg.col_scale, n_cols);
    }

    // col value: extract x from (x, z)
    if let Some(col_value) = col_value {
        col_value[..nco].copy_from_slice(&it.x[k].data[..nco]);
        col_value_flag = 1;
    }

    // row value
    if let Some(row_value) = row_value {
        if let Some(constraint_new_idx) = constraint_new_idx {
            row_buffer.copy_from_slice(&it.ax[k].data[..n_rows as usize]);
            // un-permute row value
            for i in 0..n_rows as usize {
                row_value[i] = row_buffer[constraint_new_idx[i] as usize];
            }
        } else {
            row_value[..n_rows as usize].copy_from_slice(&it.ax[k].data[..n_rows as usize]);
        }

        if let Some(constraint_type) = constraint_type {
            col_buffer.copy_from_slice(&it.x[k].data[..n_cols as usize]);
            // EQ = 0, LEQ = 1, GEQ = 2, BOUND = 3
            let mut j = 0usize;
            for i in 0..n_rows as usize {
                if constraint_type[i] == 1 {
                    // LEQ: multiply -1
                    row_value[i] = -row_value[i];
                } else if constraint_type[i] == 3 {
                    // BOUND: get Ax from Ax - z
                    row_value[i] = row_value[i] + col_buffer[nco + j];
                    j += 1;
                }
            }
        }
        row_value_flag = 1;
    }

    // col duals of l <= x <= u
    if let Some(col_dual) = col_dual {
        col_buffer[..nco].copy_from_slice(&r.d_slack_pos[..nco]);
        col_buffer2[..nco].copy_from_slice(&r.d_slack_neg[..nco]);
        for i in 0..nco {
            col_dual[i] = col_buffer[i] - col_buffer2[i];
        }
        scale_vector(sense, col_dual, n_cols_origin);
        col_dual_flag = 1;
    }

    // row dual: recover y
    if let Some(row_dual) = row_dual {
        if let Some(constraint_new_idx) = constraint_new_idx {
            row_buffer.copy_from_slice(&it.y[k].data[..n_rows as usize]);
            // un-permute row dual
            for i in 0..n_rows as usize {
                row_dual[i] = row_buffer[constraint_new_idx[i] as usize];
            }
        } else {
            row_dual[..n_rows as usize].copy_from_slice(&it.y[k].data[..n_rows as usize]);
        }

        scale_vector(sense, row_dual, n_rows);

        if let Some(constraint_type) = constraint_type {
            for i in 0..n_rows as usize {
                if constraint_type[i] == 1 {
                    // LEQ: multiply -1
                    row_dual[i] = -row_dual[i];
                }
            }
        }
        row_dual_flag = 1;
    }

    if let Some(v) = value_valid {
        *v = (col_value_flag != 0 && row_value_flag != 0) as cupdlp_int;
    }
    if let Some(d) = dual_valid {
        *d = (col_dual_flag != 0 && row_dual_flag != 0) as cupdlp_int;
    }
    RETCODE_OK
}

/// `LP_SolvePDHG` as HiGHS calls it: no JSON or solution file.
pub fn lp_solve_pdhg(
    pdhg: &mut CUPDLPwork,
    if_change_int_param: &[cupdlp_bool],
    int_param: &[cupdlp_int],
    if_change_float_param: &[cupdlp_bool],
    float_param: &[cupdlp_float],
    n_cols_origin: cupdlp_int,
    col_value: &mut [cupdlp_float],
    col_dual: &mut [cupdlp_float],
    row_value: &mut [cupdlp_float],
    row_dual: &mut [cupdlp_float],
    value_valid: &mut cupdlp_int,
    dual_valid: &mut cupdlp_int,
    constraint_new_idx: &[cupdlp_int],
    constraint_type: &[cupdlp_int],
    model_status: &mut cupdlp_int,
    num_iter: &mut cupdlp_int,
) -> cupdlp_retcode {
    // Set the parameters first - which is silent
    if pdhg_set_user_param(pdhg, if_change_int_param, int_param, if_change_float_param, float_param) != RETCODE_OK {
        return RETCODE_FAILED;
    }

    // Call PDHG_PrintHugeCUPDHG() if logging level is verbose
    if pdhg.settings.n_log_level > 1 {
        pdhg_print_huge_cupdhg();
    }

    if pdhg_pre_solve(
        pdhg,
        n_cols_origin,
        constraint_new_idx,
        constraint_type,
        col_value,
        col_dual,
        row_value,
        row_dual,
        *value_valid,
        *dual_valid,
    ) != RETCODE_OK
    {
        return RETCODE_FAILED;
    }

    let has_variables = ((*value_valid + *dual_valid) != 0) as cupdlp_int;

    if pdhg.settings.n_log_level > 0 && has_variables != 0 {
        cupdlp_printf!("Hot starting with given column primal values and row dual values\n");
    }

    if pdhg_solve(has_variables, pdhg) != RETCODE_OK {
        return RETCODE_FAILED;
    }

    *model_status = pdhg.resobj.term_code as cupdlp_int;
    *num_iter = pdhg.timers.n_iter;

    if pdhg_post_solve(
        pdhg,
        n_cols_origin,
        Some(constraint_new_idx),
        Some(constraint_type),
        Some(col_value),
        Some(col_dual),
        Some(row_value),
        Some(row_dual),
        Some(value_valid),
        Some(dual_valid),
    ) != RETCODE_OK
    {
        return RETCODE_FAILED;
    }
    RETCODE_OK
}
