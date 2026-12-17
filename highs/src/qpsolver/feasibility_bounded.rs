//! Port of `highs/qpsolver/feasibility_bounded.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    a_asm::QpHotstartInformation,
    instance::Instance,
    qpconst::{
        BasisStatus::*,
        QpModelStatus::{self, *},
    },
};
use crate::lp_data::h_const::kHighsInf;

pub fn compute_starting_point_bounded(
    inst: &Instance,
    start: &mut QpHotstartInformation,
) -> QpModelStatus {
    let lp = inst.lp;
    let n = lp.num_col_ as usize;
    let q = &inst.q.mat;
    let mut res = inst.c.neg().value;
    if q.is_diagonal() {
        for i in 0..n {
            let v = q.diagonal(i as HighsInt);
            if v <= 0. {
                return kNonConvex;
            }
            res[i] /= v;
        }
    } else {
        let mut l = vec![0f64; n * n];
        let mut index = vec![0; n];
        let mut value = vec![0.; n];
        let mut count = 0;
        for j in 0..n {
            q.get_column(j as HighsInt, &mut count, &mut index, &mut value);
            for k in 0..count as usize {
                let i = index[k] as usize;
                if i <= j {
                    l[j * n + i] = value[k];
                }
            }
        }
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.;
                for k in 0..j {
                    sum += l[i * n + k] * l[j * n + k];
                }
                let v = l[i * n + j] - sum;
                if j < i {
                    l[i * n + j] = v / l[j * n + j];
                } else {
                    if v <= 0. {
                        return kNonConvex;
                    }
                    l[i * n + i] = v.sqrt();
                }
            }
        }
        for i in 0..n {
            let mut sum = 0.;
            for j in 0..i {
                sum += res[j] * l[i * n + j];
            }
            res[i] = (res[i] - sum) / l[i * n + i];
        }
        for i in (0..n).rev() {
            res[i] /= l[i * n + i];
            for j in 0..i {
                res[j] -= res[i] * l[i * n + j];
            }
        }
    }
    let reg = inst.options.qp_regularization_value;
    let tol = inst.options.primal_feasibility_tolerance;
    for i in 0..n {
        let (lo, up, c) = (lp.col_lower_[i], lp.col_upper_[i], inst.c.value[i]);
        if reg > 0.
            && ((res[i] > 0.5 / reg && up == kHighsInf && c < 0.)
                || (res[i] < -0.5 / reg && lo == -kHighsInf && c > 0.))
        {
            return kUnbounded;
        }
        if res[i] < lo - tol {
            res[i] = lo;
            start.active.push(i as HighsInt);
            start.status.push(kActiveAtLower);
        } else if res[i] > up + tol {
            res[i] = up;
            start.active.push(i as HighsInt);
            start.status.push(kActiveAtUpper);
        } else {
            start.inactive.push(i as HighsInt);
        }
        if res[i].abs() > 1e-4 {
            start.primal.value[i] = res[i];
        }
    }
    start.primal.resparsify();
    if start.active.is_empty() {
        kOptimal
    } else {
        kUndetermined
    }
}
