//! Port of `highs/qpsolver/feasibility_highs.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    a_asm::QpHotstartInformation,
    instance::Instance,
    qpconst::{
        BasisStatus::*,
        QpModelStatus::{self, *},
    },
};
use crate::{
    highs_api::highs::Highs,
    lp_data::{
        h_const::*,
        h_struct::{HighsBasis, HighsSolution},
        highs_lp::HighsLp,
        highs_status::HighsStatus,
    },
    util::highs_timer::HighsTimer,
};

fn trim_solution(values: &mut [f64]) -> Vec<HighsInt> {
    let mut trimmed = Vec::new();
    for (i, x) in values.iter_mut().enumerate() {
        if x.abs() > 0. && x.abs() <= 1e-4 {
            trimmed.push(i as HighsInt);
            *x = 0.;
        }
    }
    trimmed
}
fn feasible(values: &[f64], l: &[f64], u: &[f64], tol: f64) -> bool {
    values
        .iter()
        .enumerate()
        .all(|(i, &x)| x >= l[i] - tol && x <= u[i] + tol)
}
fn get_use_basis_solution(
    inst: &Instance,
    timer: &HighsTimer,
    iterations: &mut HighsInt,
) -> Result<(HighsBasis, HighsSolution), QpModelStatus> {
    let orig = inst.lp;
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.set_option_value(
        "time_limit",
        (inst.options.time_limit - timer.read(0)).max(0.001),
    );
    let mut lp = HighsLp::default();
    lp.num_col_ = orig.num_col_;
    lp.num_row_ = orig.num_row_;
    lp.col_cost_ = vec![0.; orig.num_col_ as usize];
    lp.col_lower_ = orig.col_lower_.clone();
    lp.col_upper_ = orig.col_upper_.clone();
    lp.row_lower_ = orig.row_lower_.clone();
    lp.row_upper_ = orig.row_upper_.clone();
    lp.a_matrix_ = orig.a_matrix_.clone();
    h.pass_model(lp);
    let mut fallback = None;
    for _ in 0..2 {
        if h.run() == HighsStatus::kError {
            return fallback.map(|(_, pair)| pair).ok_or(kError);
        }
        *iterations += h.get_info().simplex_iteration_count;
        let status = match *h.get_model_status() {
            HighsModelStatus::kOptimal => kNotset,
            HighsModelStatus::kInfeasible => kInfeasible,
            HighsModelStatus::kTimeLimit => kTimeLimit,
            HighsModelStatus::kInterrupt => kInterrupt,
            _ => kError,
        };
        if status != kNotset {
            return fallback.map(|(_, pair)| pair).ok_or(status);
        }
        let basis = h.get_basis().clone();
        let mut sol = h.get_solution().clone();
        let cols = trim_solution(&mut sol.col_value);
        let rows = trim_solution(&mut sol.row_value);
        let count = cols.len() + rows.len();
        if count == 0 {
            return Ok((basis, sol));
        }
        let lp = h.get_lp();
        lp.a_matrix_
            .product_quad(&mut sol.row_value, &sol.col_value, 0);
        if feasible(
            &sol.row_value,
            &lp.row_lower_,
            &lp.row_upper_,
            inst.options.primal_feasibility_tolerance,
        ) {
            return Ok((basis, sol));
        }
        let pair = (basis, h.get_solution().clone());
        if let Some((first, previous)) = fallback {
            return Ok(if first <= count { previous } else { pair });
        }
        fallback = Some((count, pair));
        if !cols.is_empty() {
            let z = vec![0.; cols.len()];
            h.change_cols_bounds_by_set(cols.len() as HighsInt, &cols, &z, &z);
        }
        if !rows.is_empty() {
            let z = vec![0.; rows.len()];
            h.change_rows_bounds_by_set(rows.len() as HighsInt, &rows, &z, &z);
        }
    }
    unreachable!()
}

pub fn compute_starting_point_highs(
    inst: &Instance,
    start: &mut QpHotstartInformation,
    basis: &HighsBasis,
    sol: &HighsSolution,
    timer: &HighsTimer,
    iterations: &mut HighsInt,
) -> Result<(), QpModelStatus> {
    let lp = inst.lp;
    let tol = inst.options.dual_feasibility_tolerance;
    let phase1;
    let (basis, sol) = if inst.options.qp_allow_hot_start
        && sol.value_valid
        && basis.valid
        && feasible(&sol.col_value, &lp.col_lower_, &lp.col_upper_, tol)
        && feasible(&sol.row_value, &lp.row_lower_, &lp.row_upper_, tol)
    {
        (basis, sol)
    } else {
        phase1 = get_use_basis_solution(inst, timer, iterations)?;
        (&phase1.0, &phase1.1)
    };
    start.primal.value.clone_from(&sol.col_value);
    start.primal.resparsify();
    start.rowact.value.clone_from(&sol.row_value);
    start.rowact.resparsify();
    for (i, &s) in basis.row_status.iter().chain(&basis.col_status).enumerate() {
        if s == HighsBasisStatus::kBasic {
            continue;
        }
        let free = if i >= lp.num_row_ as usize {
            let j = i - lp.num_row_ as usize;
            lp.col_lower_[j] == -kHighsInf && lp.col_upper_[j] == kHighsInf
        } else {
            false
        };
        if !free && matches!(s, HighsBasisStatus::kLower | HighsBasisStatus::kUpper) {
            start.active.push(i as HighsInt);
            start.status.push(if s == HighsBasisStatus::kLower {
                kActiveAtLower
            } else {
                kActiveAtUpper
            });
        } else {
            start.inactive.push(i as HighsInt);
        }
    }
    if start.active.len() + start.inactive.len() != lp.num_col_ as usize {
        return Err(kError);
    }
    Ok(())
}
