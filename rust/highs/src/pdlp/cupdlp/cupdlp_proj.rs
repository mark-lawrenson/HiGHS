//! Port of `highs/pdlp/cupdlp/cupdlp_proj.c`.

use super::cupdlp_defs::*;
use super::cupdlp_linalg::*;
use super::cupdlp_restart::*;
use super::cupdlp_solver::pdhg_compute_residuals;
use super::cupdlp_step::pdhg_compute_step_size_ratio;

/// primal projection: project x to [lower, upper]
pub fn pdhg_project_bounds(problem: &CUPDLPproblem, r: &mut [f64]) {
    cupdlp_projub(r, &problem.upper, problem.n_cols);
    cupdlp_projlb(r, &problem.lower, problem.n_cols);
}

pub fn pdhg_restart_iterate(pdhg: &mut CUPDLPwork) {
    match pdhg.settings.e_restart_method {
        PDHG_WITHOUT_RESTART => {}
        PDHG_GPU_RESTART => pdhg_restart_iterate_gpu(pdhg),
        PDHG_CPU_RESTART => {
            // TODO: implement PDHG_Restart_Iterate_CPU(pdhg);
        }
    }
}

pub fn pdhg_restart_iterate_gpu(pdhg: &mut CUPDLPwork) {
    let restart_choice = pdhg_check_restart_gpu(pdhg);

    if restart_choice == PDHG_NO_RESTART {
        return;
    }

    let n_cols = pdhg.problem.n_cols as usize;
    let n_rows = pdhg.problem.n_rows as usize;
    let k = (pdhg.timers.n_iter % 2) as usize;

    pdhg.stepsize.d_sum_primal_step = 0.0;
    pdhg.stepsize.d_sum_dual_step = 0.0;
    {
        let iterates = &mut *pdhg.iterates;
        iterates.x_sum[..n_cols].fill(0.0);
        iterates.y_sum[..n_rows].fill(0.0);
    }

    let resobj = &mut *pdhg.resobj;
    if restart_choice == PDHG_RESTART_TO_AVERAGE {
        resobj.d_primal_feas_last_restart = resobj.d_primal_feas_average;
        resobj.d_dual_feas_last_restart = resobj.d_dual_feas_average;
        resobj.d_duality_gap_last_restart = resobj.d_duality_gap_average;

        let it = &mut *pdhg.iterates;
        it.x[k].data[..n_cols].copy_from_slice(&it.x_average.data[..n_cols]);
        it.y[k].data[..n_rows].copy_from_slice(&it.y_average.data[..n_rows]);
        it.ax[k].data[..n_rows].copy_from_slice(&it.ax_average.data[..n_rows]);
        it.aty[k].data[..n_cols].copy_from_slice(&it.aty_average.data[..n_cols]);
    } else {
        resobj.d_primal_feas_last_restart = resobj.d_primal_feas;
        resobj.d_dual_feas_last_restart = resobj.d_dual_feas;
        resobj.d_duality_gap_last_restart = resobj.d_duality_gap;
    }

    pdhg_compute_step_size_ratio(pdhg);

    let it = &mut *pdhg.iterates;
    it.x_last_restart[..n_cols].copy_from_slice(&it.x[k].data[..n_cols]);
    it.y_last_restart[..n_rows].copy_from_slice(&it.y[k].data[..n_rows]);

    it.i_last_restart_iter = pdhg.timers.n_iter;

    pdhg_compute_residuals(pdhg);
}
