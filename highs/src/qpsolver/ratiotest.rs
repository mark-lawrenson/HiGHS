//! Port of `highs/qpsolver/ratiotest.cpp`, `highs/qpsolver/ratiotest.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    qpconst::BasisStatus::{self, *},
    qpvector::QpVector,
};
use crate::lp_data::{h_const::kHighsInf, highs_lp::HighsLp};
fn step(x: f64, p: f64, l: f64, u: f64) -> f64 {
    if p < -1e-9 && l > -kHighsInf {
        (l - x) / p
    } else if p > 1e-9 && u < kHighsInf {
        (u - x) / p
    } else {
        kHighsInf
    }
}
pub fn ratiotest(
    lp: &HighsLp,
    x: &QpVector,
    rows: &QpVector,
    p: &QpVector,
    movement: &QpVector,
    mut alpha: f64,
) -> (f64, HighsInt, BasisStatus) {
    let mut id = -1;
    let mut pivot = 0.;
    let groups = [
        (x, p, &lp.col_lower_, &lp.col_upper_, lp.num_row_),
        (rows, movement, &lp.row_lower_, &lp.row_upper_, 0),
    ];
    for (v, d, l, u, base) in groups {
        for &idx in &d.index[..d.num_nz as usize] {
            let i = idx as usize;
            let a = step(v.value[i], d.value[i], l[i] - 1e-8, u[i] + 1e-8);
            if a < alpha {
                alpha = a;
                id = base + idx;
                pivot = d.value[i];
            }
        }
    }
    if id < 0 {
        return (alpha, id, kInactive);
    }
    let relaxed = alpha;
    for (v, d, l, u, base) in groups.into_iter().rev() {
        for i in 0..d.dim as usize {
            let a = step(v.value[i], d.value[i], l[i], u[i]);
            if d.value[i].abs() >= pivot.abs() && a <= relaxed {
                alpha = a;
                id = base + i as HighsInt;
                pivot = d.value[i];
            }
        }
    }
    (
        alpha.max(0.),
        id,
        if pivot < 0. {
            kActiveAtLower
        } else {
            kActiveAtUpper
        },
    )
}
