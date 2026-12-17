//! Port of `highs/qpsolver/QpAsmWrapper.cpp`, `highs/qpsolver/QpAsmWrapper.h`.

use super::{instance::Instance, matrix::Matrix, qpvector::QpVector, quass::Quass};
use crate::{
    lp_data::{
        h_const::*, h_struct::{HessianRequest, HighsHessianFunctionType},
        highs_qp_solver_object::HighsQpSolverObject, highs_status::HighsStatus,
    },
    model::highs_hessian::HighsHessian,
};
use crate::util::highs_int::HighsInt;
use std::sync::Arc;

fn test_oracle_call_square_hessian(h: &HighsHessian) -> HighsHessianFunctionType {
    let square = h.to_square();
    let n = h.dim_;
    let (start, index, value) = (square.start_, square.index_, square.value_);
    Arc::new(move |request| {
        let column = |j: usize| start[j] as usize..start[j + 1] as usize;
        match request {
            HessianRequest::HasProduct => return true,
            HessianRequest::Entry { col, row, value: out } => {
                *out = column(col as usize).find(|&k| index[k] == row).map_or(0., |k| value[k]);
            }
            HessianRequest::Column { col, count, indices, values } => {
                let range = column(col as usize);
                *count = range.len() as HighsInt;
                indices[..range.len()].copy_from_slice(&index[range.clone()]);
                values[..range.len()].copy_from_slice(&value[range]);
            }
            HessianRequest::Product { indices, x, output } => {
                let add_column = |j: HighsInt| {
                    for k in column(j as usize) {
                        output[index[k] as usize] += value[k] * x[j as usize];
                    }
                };
                match indices {
                    Some(indices) => indices.iter().copied().for_each(add_column),
                    None => (0..n).for_each(add_column),
                }
            }
        }
        true
    })
}

// Unlike HighsHessian::to_square, the active set method places earlier rows before the diagonal.
fn triangular_to_square_hessian(h: &HighsHessian) -> Matrix {
    let n = h.dim_ as usize;
    let mut q = Matrix::new(h.dim_, h.dim_);
    let a = &mut q.mat;
    a.start = vec![0; n + 1];
    for j in 0..n {
        for k in h.start_[j] as usize..h.start_[j + 1] as usize {
            let i = h.index_[k] as usize;
            a.start[j + 1] += 1;
            if i != j {
                a.start[i + 1] += 1;
            }
        }
    }
    for i in 0..n {
        a.start[i + 1] += a.start[i];
    }
    let mut next = a.start.clone();
    a.index.resize(next[n] as usize, 0);
    a.value.resize(next[n] as usize, 0.);
    let mut add = |j: usize, i: usize, v: f64| {
        let k = next[j] as usize;
        a.index[k] = i as HighsInt;
        a.value[k] = v;
        next[j] += 1;
    };
    for j in 0..n {
        for k in h.start_[j] as usize..h.start_[j + 1] as usize {
            let i = h.index_[k] as usize;
            if i != j {
                add(i, j, h.value_[k]);
            }
            add(j, i, h.value_[k]);
        }
    }
    q
}

pub fn solve_qp_asm(s: &mut HighsQpSolverObject) -> HighsStatus {
    let model = &*s.model_;
    let options = s.options_;
    let timer = s.timer_;
    let basis = &mut *s.basis_;
    let sol = &mut *s.solution_;
    let info = &mut *s.highs_info_;
    let cb = &mut *s.callback_;
    let lp = &model.lp_;
    let h = &model.hessian_;
    let (n, m) = (lp.num_col_, lp.num_row_);
    let mut a = Matrix::new(m, n);
    a.mat.start.clone_from(&lp.a_matrix_.start_);
    a.mat.index.clone_from(&lp.a_matrix_.index_);
    a.mat.value.clone_from(&lp.a_matrix_.value_);
    let mut c = QpVector::new(n);
    c.value.clone_from(&lp.col_cost_);
    c.resparsify();
    let mut q = if h.dim_ > 0 {
        let mut q = triangular_to_square_hessian(h);
        if options.test_qp_oracle {
            q.mat.oracle_.dim_ = h.dim_;
            q.mat.oracle_.call_ = Some(test_oracle_call_square_hessian(h));
        }
        q
    } else {
        let mut q = Matrix::default();
        q.mat.oracle_ = h.oracle_.clone();
        q
    };
    if lp.sense_ == ObjSense::kMaximize {
        for v in c.value.iter_mut().chain(&mut q.mat.value) {
            *v *= -1.;
        }
        if q.mat.is_oracle() {
            q.mat.oracle_.multiplier_ = -1.;
        }
    }
    let mut inst = Instance {
        lp,
        options,
        a,
        q,
        c,
    };
    let mut solver = Quass::new(n, m);
    let ret = solver.solveqp(&mut inst, timer, cb, basis, sol, &mut s.model_status_);
    if ret != HighsStatus::kError {
        info.simplex_iteration_count += solver.phase1;
        info.qp_iteration_count += solver.iterations;
        info.basis_validity = if basis.valid {
            kBasisValidityValid
        } else {
            kBasisValidityInvalid
        };
    }
    ret
}
