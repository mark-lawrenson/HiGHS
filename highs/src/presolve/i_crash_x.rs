//! Port of `highs/presolve/ICrashX.cpp`, `highs/presolve/ICrashX.h`.

use crate::io::highs_io::{kHighsLogDevLevelInfo, kHighsLogDevLevelVerbose};
use crate::ipm::{
    ipx::{ipx_internal::Parameters, ipx_status::*, lp_solver::LpSolver},
    ipx_wrapper::{fill_in_ipx_data, get_ipx_basic_solution},
};
use crate::lp_data::{
    h_const::*,
    h_struct::{HighsBasis, HighsSolution},
    highs_callback::HighsCallback,
    highs_info::HighsInfo,
    highs_lp::HighsLp,
    highs_options::HighsOptions,
    highs_solution::ipx_basic_solution_to_highs_basic_solution,
    highs_status::HighsStatus,
};
use crate::util::highs_c_double::HighsCDouble;

pub fn call_crossover(
    options: &HighsOptions,
    lp: &HighsLp,
    basis: &mut HighsBasis,
    solution: &mut HighsSolution,
    status: &mut HighsModelStatus,
    info: &mut HighsInfo,
    callback: &mut HighsCallback,
) -> HighsStatus {
    let (mut n, mut m, mut offset) = (0, 0, 0.);
    let (mut obj, mut lb, mut ub, mut ap, mut ai, mut ax, mut rhs, mut types) = (
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    fill_in_ipx_data(
        lp,
        &mut n,
        &mut m,
        &mut offset,
        &mut obj,
        &mut lb,
        &mut ub,
        &mut ap,
        &mut ai,
        &mut ax,
        &mut rhs,
        &mut types,
    );
    let mut p = Parameters::default();
    p.display = options.output_flag as crate::util::highs_int::HighsInt;
    p.debug = match options.log_dev_level {
        kHighsLogDevLevelInfo => 2,
        kHighsLogDevLevelVerbose => 4,
        _ => 0,
    };
    p.highs_logging = true;
    p.log_options = options.log_options.clone();
    p.time_limit = options.time_limit;
    let mut lps = LpSolver::new();
    lps.set_parameters(p);
    if lps.load_model(n, offset, &obj, &lb, &ub, m, &ap, &ai, &ax, &rhs, &types) != 0 {
        return HighsStatus::kError;
    }
    let orig = lp.num_col_ as usize;
    let duals = solution.dual_valid
        && solution.col_dual.len() == orig
        && solution.row_dual.len() == lp.num_row_ as usize;
    let scale = obj.iter().fold(1_f64, |s, c| s.max(c.abs()));
    let sense = lp.sense_ as i32 as f64;
    let mut x = vec![0.; n as usize];
    let mut y = vec![0.; m as usize];
    let mut z = vec![0.; n as usize];
    if duals {
        let mut row = 0;
        for i in 0..lp.num_row_ as usize {
            if lp.row_lower_[i] <= -kHighsInf && lp.row_upper_[i] >= kHighsInf {
                continue;
            }
            y[row] = sense * solution.row_dual[i];
            row += 1;
        }
        for i in 0..orig {
            z[i] = sense * solution.col_dual[i];
        }
        for i in orig..n as usize {
            z[i] = y[ai[ap[i] as usize] as usize];
        }
    }
    // Snap to the bound only when the relative primal move costs less than zeroing the dual.
    let complement = |value: &mut f64, dual: &mut f64, lower: f64, upper: f64| {
        if *dual == 0. {
            return;
        }
        let bound = if *dual > 0. { lower } else { upper };
        if *value == bound {
            return;
        }
        if bound.is_finite() && (*value - bound).abs() / (1. + bound.abs()) <= dual.abs() / scale {
            *value = bound;
        } else {
            *dual = 0.;
        }
    };
    let mut activity = vec![HighsCDouble::default(); m as usize];
    for i in 0..orig {
        x[i] = solution.col_value[i].max(lb[i]).min(ub[i]);
        if duals {
            complement(&mut x[i], &mut z[i], lb[i], ub[i]);
        }
        for k in ap[i] as usize..ap[i + 1] as usize {
            activity[ai[k] as usize] += ax[k] * x[i];
        }
    }
    for i in orig..n as usize {
        let row = ai[ap[i] as usize] as usize;
        x[i] = activity[row].to_f64().max(lb[i]).min(ub[i]);
        if duals {
            complement(&mut x[i], &mut z[i], lb[i], ub[i]);
            y[row] = z[i];
        }
        activity[row] -= x[i];
    }
    let mut slack = vec![0.; m as usize];
    for i in 0..m as usize {
        if types[i] == b'=' {
            continue;
        }
        let (l, u) = if types[i] == b'<' {
            (0., kHighsInf)
        } else {
            (-kHighsInf, 0.)
        };
        slack[i] = (HighsCDouble::from(rhs[i]) - activity[i])
            .to_f64()
            .max(l)
            .min(u);
        if duals {
            let mut dual = -y[i];
            complement(&mut slack[i], &mut dual, l, u);
            y[i] = -dual;
        }
    }
    if lps.with_callback(callback, |solver| solver.crossover_from_starting_point(&x, &slack, &y, &z)) != 0 {
        return HighsStatus::kError;
    }
    let i = lps.get_info();
    info.crossover_iteration_count += i.updates_crossover;
    match i.status_crossover {
        IPX_STATUS_time_limit => {
            *status = HighsModelStatus::kTimeLimit;
            return HighsStatus::kWarning;
        }
        IPX_STATUS_optimal | IPX_STATUS_imprecise => {}
        _ => return HighsStatus::kError,
    }
    let Some(basic) = get_ipx_basic_solution(&lps, n, m) else {
        return HighsStatus::kError;
    };
    if ipx_basic_solution_to_highs_basic_solution(
        &options.log_options,
        lp,
        &rhs,
        &types,
        &basic,
        basis,
        solution,
    ) != HighsStatus::kOk
    {
        return HighsStatus::kError;
    }
    info.basis_validity = if basis.valid {
        kBasisValidityValid
    } else {
        kBasisValidityInvalid
    };
    if i.status_crossover == IPX_STATUS_imprecise {
        *status = HighsModelStatus::kUnknown;
        HighsStatus::kWarning
    } else {
        *status = HighsModelStatus::kOptimal;
        HighsStatus::kOk
    }
}
