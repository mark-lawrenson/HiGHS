//! Port of `highs/presolve/ICrashUtil.cpp`, `highs/presolve/ICrashUtil.h`.
use crate::lp_data::{h_const::ObjSense, h_struct::HighsSolution, highs_lp::HighsLp};

pub(super) fn convert_to_minimization(lp: &mut HighsLp) {
    if lp.sense_ != ObjSense::kMinimize {
        for cost in &mut lp.col_cost_ {
            *cost = -*cost;
        }
    }
}

pub(super) fn vector_product(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    x.iter().zip(y).fold(0., |sum, (a, b)| sum + a * b)
}

pub(super) fn initialize(lp: &HighsLp) -> HighsSolution {
    let mut solution = HighsSolution::default();
    for (&lo, &hi) in lp.col_lower_.iter().zip(&lp.col_upper_) {
        solution.col_value.push(if lo <= 0. && hi >= 0. {
            0.
        } else if lo > 0. {
            lo
        } else {
            hi
        });
    }
    solution
}

// ICA keeps the signed residual, whereas the penalty QP uses absolute violations.
pub(super) fn update_residual(lp: &HighsLp, solution: &HighsSolution, signed: bool) -> Vec<f64> {
    debug_assert_eq!(lp.row_lower_, lp.row_upper_);
    lp.row_upper_
        .iter()
        .zip(&solution.row_value)
        .map(|(rhs, activity)| {
            let r = rhs - activity;
            if signed { r } else { r.abs() }
        })
        .collect()
}

pub(super) fn minimize_component(
    col: usize,
    mu: f64,
    lambda: Option<&[f64]>,
    lp: &HighsLp,
    objective: &mut f64,
    residual: &mut [f64],
    sol: &mut HighsSolution,
) {
    let matrix = &lp.a_matrix_;
    let range = matrix.start_[col] as usize..matrix.start_[col + 1] as usize;
    let (mut a, mut b) = (0., 0.);
    for k in range.clone() {
        let row = matrix.index_[k] as usize;
        let v = matrix.value_[k];
        a += v * v;
        let mut bracket = -residual[row] - v * sol.col_value[col];
        if let Some(lambda) = lambda {
            bracket += lambda[row];
        }
        b += v * bracket;
    }
    a = (0.5 / mu) * a;
    b = (0.5 / mu) * b + 0.5 * lp.col_cost_[col];
    let theta = -b / a;
    let new_x = if theta > 0. {
        theta.min(lp.col_upper_[col])
    } else {
        theta.max(lp.col_lower_[col])
    };
    let delta_x = new_x - sol.col_value[col];
    sol.col_value[col] += delta_x;
    *objective += lp.col_cost_[col] * delta_x;
    for k in range {
        let row = matrix.index_[k] as usize;
        let change = matrix.value_[k] * delta_x;
        if lambda.is_some() {
            residual[row] -= change;
        }
        sol.row_value[row] += change;
        if lambda.is_none() {
            residual[row] = (lp.row_upper_[row] - sol.row_value[row]).abs();
        }
    }
}
