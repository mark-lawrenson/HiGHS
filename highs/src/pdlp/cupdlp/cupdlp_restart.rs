//! Port of `highs/pdlp/cupdlp/cupdlp_restart.c`.

use super::cupdlp_defs::*;
use super::glbopts::*;
use crate::cupdlp_printf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PDHG_restart_choice {
    PDHG_NO_RESTART = 0,
    PDHG_RESTART_TO_CURRENT,
    PDHG_RESTART_TO_AVERAGE,
}
pub use PDHG_restart_choice::*;

pub fn pdhg_check_restart_gpu(work: &mut CUPDLPwork) -> PDHG_restart_choice {
    let timers = &*work.timers;
    let iterates = &*work.iterates;
    let resobj = &mut *work.resobj;
    let beta = work.stepsize.d_beta;

    // Is it first time called?
    if timers.n_iter == iterates.i_last_restart_iter {
        resobj.d_primal_feas_last_restart = resobj.d_primal_feas;
        resobj.d_dual_feas_last_restart = resobj.d_dual_feas;
        resobj.d_duality_gap_last_restart = resobj.d_duality_gap;

        resobj.d_primal_feas_last_candidate = resobj.d_primal_feas;
        resobj.d_dual_feas_last_candidate = resobj.d_dual_feas;
        resobj.d_duality_gap_last_candidate = resobj.d_duality_gap;

        return PDHG_NO_RESTART;
    }

    let mu_current = pdhg_restart_score_gpu(beta, resobj.d_primal_feas, resobj.d_dual_feas, resobj.d_duality_gap);
    let mu_average = pdhg_restart_score_gpu(
        beta,
        resobj.d_primal_feas_average,
        resobj.d_dual_feas_average,
        resobj.d_duality_gap_average,
    );
    let mu_candidate;
    let mut restart_choice = PDHG_RESTART_TO_AVERAGE;
    if mu_current < mu_average {
        restart_choice = PDHG_RESTART_TO_CURRENT;
        mu_candidate = mu_current;
    } else {
        mu_candidate = mu_average;
    }

    // Or should we do artificial restart based on iteration count?
    if (timers.n_iter - iterates.i_last_restart_iter) as f64 >= 0.36 * timers.n_iter as f64 {
        // artificial restart
    } else {
        let mu_last_restart = pdhg_restart_score_gpu(
            beta,
            resobj.d_primal_feas_last_restart,
            resobj.d_dual_feas_last_restart,
            resobj.d_duality_gap_last_restart,
        );

        // Sufficient decay
        if mu_candidate < 0.2 * mu_last_restart {
            // sufficient restart
        } else {
            let mu_last_candidate = pdhg_restart_score_gpu(
                beta,
                resobj.d_primal_feas_last_candidate,
                resobj.d_dual_feas_last_candidate,
                resobj.d_duality_gap_last_candidate,
            );

            // Necessary decay
            if mu_candidate < 0.8 * mu_last_restart && mu_candidate > mu_last_candidate {
                // necessary restart
            } else {
                restart_choice = PDHG_NO_RESTART;
            }
        }
    }
    // record candidate
    if mu_current < mu_average {
        resobj.d_primal_feas_last_candidate = resobj.d_primal_feas;
        resobj.d_dual_feas_last_candidate = resobj.d_dual_feas;
        resobj.d_duality_gap_last_candidate = resobj.d_duality_gap;
    } else {
        resobj.d_primal_feas_last_candidate = resobj.d_primal_feas_average;
        resobj.d_dual_feas_last_candidate = resobj.d_dual_feas_average;
        resobj.d_duality_gap_last_candidate = resobj.d_duality_gap_average;
    }
    if restart_choice != PDHG_NO_RESTART {
        if work.settings.n_log_level > 1 {
            if mu_current < mu_average {
                cupdlp_printf!("Last restart was iter {}: {}", iterates.i_last_restart_iter, "current\n");
            } else {
                cupdlp_printf!("Last restart was iter {}: {}", iterates.i_last_restart_iter, "average\n");
            }
        }
    }
    restart_choice
}

pub fn pdhg_check_restart_merit_function(work: &CUPDLPwork) -> cupdlp_bool {
    let resobj = &work.resobj;
    (resobj.d_duality_gap.abs() > 2.0 * resobj.d_duality_gap_average.abs())
        && (resobj.d_primal_feas > 2.0 * resobj.d_primal_feas_average)
}

pub fn pdhg_restart_score_gpu(
    weight_squared: cupdlp_float,
    d_primal_feas: cupdlp_float,
    d_dual_feas: cupdlp_float,
    d_duality_gap: cupdlp_float,
) -> cupdlp_float {
    (weight_squared * d_primal_feas * d_primal_feas
        + d_dual_feas * d_dual_feas / weight_squared
        + d_duality_gap * d_duality_gap)
        .sqrt()
}
