//! Port of `highs/qpsolver/QpAsmWrapper.cpp`, `highs/qpsolver/QpAsmWrapper.h`.

use super::{instance::Instance, matrix::Matrix, qpvector::QpVector, quass::Quass};
use crate::{
    lp_data::{
        h_const::*, h_struct::HighsHessianFunctionType,
        highs_qp_solver_object::HighsQpSolverObject, highs_status::HighsStatus,
    },
    model::highs_hessian::HighsHessian,
};
use std::sync::Arc;

fn test_oracle_call_square_hessian(h: &HighsHessian) -> HighsHessianFunctionType {
    let square = h.to_square();
    let n = h.dim_;
    let (start, index, value) = (square.start_, square.index_, square.value_);
    // SAFETY: HessianOracle supplies the entry, packed column or product buffers for the selected operation.
    Arc::new(move |kind, count, idx, x, num, out_idx, out, _| unsafe {
        let column = |j: usize| start[j] as usize..start[j + 1] as usize;
        if kind == kHessianOracleCallTypeEntry {
            *out = 0.;
            for k in column(*idx as usize) {
                if index[k] == *out_idx {
                    *out = value[k];
                    break;
                }
            }
        } else if kind == kHessianOracleCallTypeColumn {
            *num = 0;
            for k in column(*idx as usize) {
                *out_idx.add(*num as usize) = index[k];
                *out.add(*num as usize) = value[k];
                *num += 1;
            }
        } else {
            let len = if idx.is_null() { n } else { *count };
            for i in 0..len as usize {
                let j = if idx.is_null() {
                    i
                } else {
                    *idx.add(i) as usize
                };
                for k in column(j) {
                    *out.add(index[k] as usize) += value[k] * *x.add(j);
                }
            }
        }
        0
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
        a.index[k] = i as i32;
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
    // SAFETY: the calling Highs owns these distinct members for the duration of solve_qp_asm.
    let (model, options, timer, basis, sol, info, cb) = unsafe {
        (
            &*s.model_,
            &*s.options_,
            &*s.timer_,
            &mut *s.basis_,
            &mut *s.solution_,
            &mut *s.highs_info_,
            &mut *s.callback_,
        )
    };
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
