//! Port of `highs/pdlp/cupdlp/cupdlp_utils.c`, CPU build.
//!
//! The `*_clear` functions free memory, which `Drop` does here, so they are
//! not ported; nor are the printers of matrices and the JSON and solution
//! writers, which HiGHS never calls (it passes no file names).

use super::cupdlp_defs::*;
use super::cupdlp_linalg::*;
use super::glbopts::*;
use crate::cupdlp_printf;

pub fn pdhg_print_pdhg_param(w: &CUPDLPwork) {
    if w.settings.n_log_level < 2 {
        return;
    }
    let settings = &w.settings;
    let stepsize = &w.stepsize;
    let resobj = &w.resobj;
    let scaling = &w.scaling;

    cupdlp_printf!("\n");
    cupdlp_printf!("\n");
    cupdlp_printf!("--------------------------------------------------\n");
    cupdlp_printf!("CUPDHG Parameters:\n");
    cupdlp_printf!("--------------------------------------------------\n");
    cupdlp_printf!("\n");
    cupdlp_printf!("    nIterLim:          {}\n", settings.n_iter_lim);
    cupdlp_printf!("    dTimeLim (sec):    {:.2}\n", settings.d_time_lim);
    cupdlp_printf!("    ifScaling:         {}\n", settings.if_scaling);
    cupdlp_printf!("    ifRuizScaling:     {}\n", scaling.if_ruiz_scaling);
    cupdlp_printf!("    ifL2Scaling:       {}\n", scaling.if_l2_scaling);
    cupdlp_printf!("    ifPcScaling:       {}\n", scaling.if_pc_scaling);
    cupdlp_printf!("    eLineSearchMethod: {}\n", stepsize.e_line_search_method as i32);
    cupdlp_printf!("    dPrimalTol:        {:.4e}\n", settings.d_primal_tol);
    cupdlp_printf!("    dDualTol:          {:.4e}\n", settings.d_dual_tol);
    cupdlp_printf!("    dGapTol:           {:.4e}\n", settings.d_gap_tol);
    cupdlp_printf!("    dFeasTol:          {:.4e}\n", resobj.d_feas_tol);
    cupdlp_printf!("    eRestartMethod:    {}\n", settings.e_restart_method as i32);
    cupdlp_printf!("    nLogLevel:    {}\n", settings.n_log_level);
    cupdlp_printf!("    nLogInterval:    {}\n", settings.n_log_interval);
    cupdlp_printf!("\n");
    cupdlp_printf!("--------------------------------------------------\n");
    cupdlp_printf!("\n");
}

pub fn pdhg_print_huge_cupdhg() {
    cupdlp_printf!("\n");
    cupdlp_printf!("  ____ _   _ ____  ____  _     ____\n");
    cupdlp_printf!(" / ___| | | |  _ \\|  _ \\| |   |  _ \\\n");
    cupdlp_printf!("| |   | | | | |_) | | | | |   | |_) |\n");
    cupdlp_printf!("| |___| |_| |  __/| |_| | |___|  __/\n");
    cupdlp_printf!(" \\____|\\___/|_|   |____/|_____|_|\n");
    cupdlp_printf!("\n");
}

pub fn settings_set_user_param(
    settings: &mut CUPDLPsettings,
    if_change_int_param: &[cupdlp_bool],
    int_param: &[cupdlp_int],
    if_change_float_param: &[cupdlp_bool],
    float_param: &[cupdlp_float],
) -> cupdlp_retcode {
    if if_change_int_param[N_ITER_LIM] {
        settings.n_iter_lim = int_param[N_ITER_LIM];
    }
    if if_change_int_param[N_LOG_LEVEL] {
        settings.n_log_level = int_param[N_LOG_LEVEL];
    }
    if if_change_int_param[N_LOG_INTERVAL] {
        settings.n_log_interval = int_param[N_LOG_INTERVAL];
    }
    if if_change_int_param[IF_SCALING] {
        settings.if_scaling = int_param[IF_SCALING];
    }
    if if_change_int_param[I_SCALING_METHOD] {
        settings.i_scaling_method = int_param[I_SCALING_METHOD];
    }
    if if_change_float_param[D_SCALING_LIMIT] {
        settings.d_scaling_limit = float_param[D_SCALING_LIMIT];
    }
    if if_change_float_param[D_PRIMAL_TOL] {
        settings.d_primal_tol = float_param[D_PRIMAL_TOL];
    }
    if if_change_float_param[D_DUAL_TOL] {
        settings.d_dual_tol = float_param[D_DUAL_TOL];
    }
    if if_change_float_param[D_GAP_TOL] {
        settings.d_gap_tol = float_param[D_GAP_TOL];
    }
    if if_change_float_param[D_TIME_LIM] {
        settings.d_time_lim = float_param[D_TIME_LIM];
    }
    if if_change_int_param[E_RESTART_METHOD] {
        settings.e_restart_method = pdhg_restart::from_int(int_param[E_RESTART_METHOD]);
    }
    RETCODE_OK
}

pub fn resobj_set_user_param(
    resobj: &mut CUPDLPresobj,
    _if_change_int_param: &[cupdlp_bool],
    _int_param: &[cupdlp_int],
    if_change_float_param: &[cupdlp_bool],
    float_param: &[cupdlp_float],
) -> cupdlp_retcode {
    if if_change_float_param[D_FEAS_TOL] {
        resobj.d_feas_tol = float_param[D_FEAS_TOL];
    }
    RETCODE_OK
}

pub fn stepsize_set_user_param(
    stepsize: &mut CUPDLPstepsize,
    if_change_int_param: &[cupdlp_bool],
    int_param: &[cupdlp_int],
    _if_change_float_param: &[cupdlp_bool],
    _float_param: &[cupdlp_float],
) -> cupdlp_retcode {
    if if_change_int_param[E_LINE_SEARCH_METHOD] {
        stepsize.e_line_search_method = pdhg_linesearch::from_int(int_param[E_LINE_SEARCH_METHOD]);
    }
    RETCODE_OK
}

pub fn scaling_set_user_param(
    scaling: &mut CUPDLPscaling,
    if_change_int_param: &[cupdlp_bool],
    int_param: &[cupdlp_int],
    _if_change_float_param: &[cupdlp_bool],
    _float_param: &[cupdlp_float],
) -> cupdlp_retcode {
    if if_change_int_param[IF_RUIZ_SCALING] {
        scaling.if_ruiz_scaling = int_param[IF_RUIZ_SCALING];
    }
    if if_change_int_param[IF_L2_SCALING] {
        scaling.if_l2_scaling = int_param[IF_L2_SCALING];
    }
    if if_change_int_param[IF_PC_SCALING] {
        scaling.if_pc_scaling = int_param[IF_PC_SCALING];
    }
    RETCODE_OK
}

pub fn pdhg_set_user_param(
    w: &mut CUPDLPwork,
    if_change_int_param: &[cupdlp_bool],
    int_param: &[cupdlp_int],
    if_change_float_param: &[cupdlp_bool],
    float_param: &[cupdlp_float],
) -> cupdlp_retcode {
    if settings_set_user_param(&mut w.settings, if_change_int_param, int_param, if_change_float_param, float_param)
        != RETCODE_OK
    {
        return RETCODE_FAILED;
    }
    if stepsize_set_user_param(&mut w.stepsize, if_change_int_param, int_param, if_change_float_param, float_param)
        != RETCODE_OK
    {
        return RETCODE_FAILED;
    }
    if resobj_set_user_param(&mut w.resobj, if_change_int_param, int_param, if_change_float_param, float_param)
        != RETCODE_OK
    {
        return RETCODE_FAILED;
    }
    if scaling_set_user_param(&mut w.scaling, if_change_int_param, int_param, if_change_float_param, float_param)
        != RETCODE_OK
    {
        return RETCODE_FAILED;
    }
    pdhg_print_pdhg_param(w);
    RETCODE_OK
}

pub fn settings_alloc(settings: &mut CUPDLPsettings) -> cupdlp_retcode {
    settings.n_iter_lim = i32::MAX; // INFINITY cause bug on MacOS
    settings.n_log_level = 2; // Ensures that, by default, cuPDLP-C printing is unchanged
    settings.n_log_interval = 100;
    settings.d_time_lim = 3600.0;
    settings.if_scaling = 1;
    settings.i_scaling_method = 3; // no use
    settings.d_scaling_limit = 5.0; // no use
    settings.e_restart_method = PDHG_GPU_RESTART;

    // termination criteria
    settings.d_primal_tol = 1e-4;
    settings.d_dual_tol = 1e-4;
    settings.d_gap_tol = 1e-4;
    RETCODE_OK
}

pub fn resobj_alloc(resobj: &mut CUPDLPresobj, problem: &CUPDLPproblem, ncols: cupdlp_int, nrows: cupdlp_int) -> cupdlp_retcode {
    let nc = ncols as usize;
    let nr = nrows as usize;
    resobj.primal_residual = vec![0.0; nr];
    resobj.dual_residual = vec![0.0; nc];
    resobj.primal_residual_average = vec![0.0; nr];
    resobj.dual_residual_average = vec![0.0; nc];

    resobj.d_slack_pos = vec![0.0; nc];
    resobj.d_slack_neg = vec![0.0; nc];
    resobj.d_slack_pos_average = vec![0.0; nc];
    resobj.d_slack_neg_average = vec![0.0; nc];
    resobj.d_lower_filtered = vec![0.0; nc];
    resobj.d_upper_filtered = vec![0.0; nc];

    resobj.primal_infeas_ray = vec![0.0; nc];
    resobj.primal_infeas_constr = vec![0.0; nr];
    resobj.primal_infeas_bound = vec![0.0; nc];
    resobj.dual_infeas_ray = vec![0.0; nr];
    resobj.dual_infeas_lb_ray = vec![0.0; nc];
    resobj.dual_infeas_ub_ray = vec![0.0; nc];
    resobj.dual_infeas_constr = vec![0.0; nc];

    cupdlp_filterlb(&mut resobj.d_lower_filtered, &problem.lower, -INFINITY, ncols);
    cupdlp_filterub(&mut resobj.d_upper_filtered, &problem.upper, INFINITY, ncols);

    // initialization
    resobj.d_feas_tol = 1e-8;
    resobj.d_primal_obj = 0.0;
    resobj.d_dual_obj = 0.0;
    resobj.d_duality_gap = 0.0;
    resobj.d_complementarity = 0.0;
    resobj.d_primal_feas = 0.0;
    resobj.d_dual_feas = 0.0;
    resobj.d_rel_obj_gap = 0.0;
    resobj.d_primal_obj_average = 0.0;
    resobj.d_dual_obj_average = 0.0;
    resobj.d_duality_gap_average = 0.0;
    resobj.d_complementarity_average = 0.0;
    resobj.d_primal_feas_average = 0.0;
    resobj.d_dual_feas_average = 0.0;
    resobj.d_rel_obj_gap_average = 0.0;
    resobj.d_primal_feas_last_restart = 0.0;
    resobj.d_dual_feas_last_restart = 0.0;
    resobj.d_duality_gap_last_restart = 0.0;
    resobj.d_primal_feas_last_candidate = 0.0;
    resobj.d_dual_feas_last_candidate = 0.0;
    resobj.d_duality_gap_last_candidate = 0.0;

    resobj.primal_code = FEASIBLE;
    resobj.dual_code = FEASIBLE;
    resobj.term_infeas_iterate = LAST_ITERATE;
    resobj.d_primal_infeas_obj = 0.0;
    resobj.d_dual_infeas_obj = 0.0;
    resobj.d_primal_infeas_res = 1.0;
    resobj.d_dual_infeas_res = 1.0;
    resobj.d_primal_infeas_obj_average = 0.0;
    resobj.d_dual_infeas_obj_average = 0.0;
    resobj.d_primal_infeas_res_average = 1.0;
    resobj.d_dual_infeas_res_average = 1.0;

    resobj.term_code = TIMELIMIT_OR_ITERLIMIT;
    resobj.term_iterate = LAST_ITERATE;
    RETCODE_OK
}

pub fn iterates_alloc(iterates: &mut CUPDLPiterates, ncols: cupdlp_int, nrows: cupdlp_int) -> cupdlp_retcode {
    iterates.n_cols = ncols;
    iterates.n_rows = nrows;

    let nc = ncols as usize;
    let nr = nrows as usize;
    iterates.x_sum = vec![0.0; nc];
    iterates.y_sum = vec![0.0; nr];
    iterates.x_last_restart = vec![0.0; nc];
    iterates.y_last_restart = vec![0.0; nr];

    for k in 0..2 {
        vec_alloc(&mut iterates.x[k], ncols);
        vec_alloc(&mut iterates.y[k], nrows);
        vec_alloc(&mut iterates.ax[k], nrows);
        vec_alloc(&mut iterates.aty[k], ncols);
    }
    vec_alloc(&mut iterates.x_average, ncols);
    vec_alloc(&mut iterates.y_average, nrows);
    vec_alloc(&mut iterates.ax_average, nrows);
    vec_alloc(&mut iterates.aty_average, ncols);

    // initialization
    iterates.i_last_restart_iter = 0;
    iterates.d_last_restart_duality_gap = 0.0;
    iterates.d_last_restart_beta = 0.0;
    RETCODE_OK
}

pub fn stepsize_alloc(stepsize: &mut CUPDLPstepsize) -> cupdlp_retcode {
    stepsize.e_line_search_method = PDHG_ADAPTIVE_LINESEARCH;
    stepsize.n_step_size_iter = 0;
    stepsize.d_primal_step = 0.0;
    stepsize.d_dual_step = 0.0;
    stepsize.d_sum_primal_step = 0.0;
    stepsize.d_sum_dual_step = 0.0;
    stepsize.d_beta = 0.0;
    stepsize.d_theta = 0.0;
    RETCODE_OK
}

pub fn timers_alloc(timers: &mut CUPDLPtimers) -> cupdlp_retcode {
    *timers = CUPDLPtimers::default();
    RETCODE_OK
}

pub fn vec_alloc(vec: &mut CUPDLPvec, n: cupdlp_int) -> cupdlp_retcode {
    vec.data = vec![0.0; n as usize];
    vec.len = n;
    RETCODE_OK
}

/// `PDHG_Alloc`: `w.problem` and `w.scaling` are set by the caller.
pub fn pdhg_alloc(w: &mut CUPDLPwork) -> cupdlp_retcode {
    *w.settings = CUPDLPsettings::default();
    *w.resobj = CUPDLPresobj::default();
    *w.iterates = CUPDLPiterates::default();
    *w.stepsize = CUPDLPstepsize::default();
    timers_alloc(&mut w.timers);

    let n_rows = w.problem.data().n_rows;
    let n_cols = w.problem.data().n_cols;
    vec_alloc(&mut w.buffer, n_rows);

    let n_buffer = MAX(2048, MAX(n_cols, n_rows)) as usize;
    w.buffer2 = vec![0.0; n_buffer];
    w.buffer3 = vec![0.0; n_buffer];

    // for scaling
    w.col_scale = vec![0.0; n_cols as usize];
    w.row_scale = vec![0.0; n_rows as usize];

    settings_alloc(&mut w.settings);
    resobj_alloc(&mut w.resobj, &w.problem, n_cols, n_rows);
    iterates_alloc(&mut w.iterates, n_cols, n_rows);
    stepsize_alloc(&mut w.stepsize);
    RETCODE_OK
}

/// `my_clock`: `time(NULL)`, so whole seconds, as in the C off Windows.
pub fn my_clock() -> f64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs() as f64,
        Err(_) => 0.0,
    }
}

/// `getTimeStamp`
pub fn get_time_stamp() -> f64 {
    my_clock()
}

/// `csr_alloc_matrix` from a CSR source (the only use in HiGHS)
pub fn csr_alloc_matrix_from_csr(csr: &mut CUPDLPcsr, src: &CUPDLPcsr) -> cupdlp_retcode {
    csr.n_rows = src.n_rows;
    csr.n_cols = src.n_cols;
    csr.n_mat_elem = src.n_mat_elem;
    csr.row_mat_beg = src.row_mat_beg[..src.n_rows as usize + 1].to_vec();
    csr.row_mat_idx = src.row_mat_idx[..src.n_mat_elem as usize].to_vec();
    csr.row_mat_elem = src.row_mat_elem[..src.n_mat_elem as usize].to_vec();
    RETCODE_OK
}

/// `csc_alloc_matrix` from a CSC source (the only use in HiGHS)
pub fn csc_alloc_matrix_from_csc(csc: &mut CUPDLPcsc, src: &CUPDLPcsc) -> cupdlp_retcode {
    csc.n_rows = src.n_rows;
    csc.n_cols = src.n_cols;
    csc.n_mat_elem = src.n_mat_elem;
    csc.col_mat_beg = src.col_mat_beg[..src.n_cols as usize + 1].to_vec();
    csc.col_mat_idx = src.col_mat_idx[..src.n_mat_elem as usize].to_vec();
    csc.col_mat_elem = src.col_mat_elem[..src.n_mat_elem as usize].to_vec();
    RETCODE_OK
}

/// `%<width>.<prec>g` for log lines. Only printed output depends on it; it
/// follows C's choice between fixed and exponent form.
pub fn fmt_g(v: f64, width: usize, prec: usize) -> String {
    let p = if prec == 0 { 1 } else { prec };
    let s = if v == 0.0 || !v.is_finite() {
        if v.is_nan() { "nan".to_string() } else if v.is_infinite() { if v > 0.0 { "inf".into() } else { "-inf".into() } } else { "0".to_string() }
    } else {
        let exp = v.abs().log10().floor() as i32;
        let e = format!("{:.*e}", p - 1, v);
        let exp_real: i32 = e.split('e').nth(1).unwrap().parse().unwrap();
        let _ = exp;
        if exp_real < -4 || exp_real >= p as i32 {
            let (mant, ex) = e.split_once('e').unwrap();
            let mant = if mant.contains('.') { mant.trim_end_matches('0').trim_end_matches('.') } else { mant };
            format!("{}e{}{:02}", mant, if exp_real < 0 { '-' } else { '+' }, exp_real.abs())
        } else {
            let decimals = (p as i32 - 1 - exp_real).max(0) as usize;
            let f = format!("{:.*}", decimals, v);
            if f.contains('.') { f.trim_end_matches('0').trim_end_matches('.').to_string() } else { f }
        }
    };
    format!("{:>width$}", s, width = width)
}
