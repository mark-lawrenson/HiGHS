//! Port of `highs/ipm/ipx/normal_matrix.cc`, `highs/ipm/ipx/normal_matrix.h`
//! (MATVECMETHOD 1, the one the C++ compiles).

use super::ipx_internal::*;
use super::linear_operator::LinearOperator;
use super::model::Model;
use super::timer::Timer;
use super::utils::dot;

/// The normal matrix AI*diag(W)*AI' as a linear operator.
pub struct NormalMatrix<'a> {
    pub model_: &'a Model,
    /// Points to the n+m weights the owner keeps alive, or null for W = I.
    pub W_: *const f64,
    pub prepared_: bool,
    pub work_: Vector,
    pub time_: f64,
}

impl<'a> NormalMatrix<'a> {
    pub fn new(model: &'a Model) -> Self {
        NormalMatrix { model_: model, W_: std::ptr::null(), prepared_: false, work_: vec![], time_: 0.0 }
    }

    /// Prepares for computing products with AI*diag(W)*AI'. W must have
    /// n+m entries and stay valid while the operator is used; null means W
    /// is the identity on the structural columns and zero on the slacks.
    pub fn prepare(&mut self, W: *const f64) {
        self.W_ = W;
        self.prepared_ = true;
    }

    pub fn time(&self) -> f64 {
        self.time_
    }
    pub fn reset_time(&mut self) {
        self.time_ = 0.0;
    }
}

impl<'a> LinearOperator for NormalMatrix<'a> {
    fn _apply(&mut self, rhs: &[f64], lhs: &mut [f64], rhs_dot_lhs: Option<&mut f64>) {
        let m = self.model_.rows() as usize;
        let n = self.model_.cols() as usize;
        let AI = self.model_.ai();
        let Ap = &AI.colptr_;
        let Ai = &AI.rowidx_;
        let Ax = &AI.values_;
        let timer = Timer::new(0.0);
        debug_assert!(self.prepared_);
        debug_assert!(lhs.len() == m);
        debug_assert!(rhs.len() == m);

        if !self.W_.is_null() {
            // SAFETY: prepare() was given a pointer to n+m weights that the
            // owner keeps alive and unchanged while the operator is applied.
            let W = unsafe { std::slice::from_raw_parts(self.W_, n + m) };
            for i in 0..m {
                lhs[i] = rhs[i] * W[n + i];
            }
            for j in 0..n {
                let (begin, end) = (Ap[j] as usize, Ap[j + 1] as usize);
                let mut d = 0.0;
                for p in begin..end {
                    d += rhs[Ai[p] as usize] * Ax[p];
                }
                d *= W[j];
                for p in begin..end {
                    lhs[Ai[p] as usize] += d * Ax[p];
                }
            }
        } else {
            lhs.fill(0.0);
            for j in 0..n {
                let (begin, end) = (Ap[j] as usize, Ap[j + 1] as usize);
                let mut d = 0.0;
                for p in begin..end {
                    d += rhs[Ai[p] as usize] * Ax[p];
                }
                for p in begin..end {
                    lhs[Ai[p] as usize] += d * Ax[p];
                }
            }
        }
        if let Some(r) = rhs_dot_lhs {
            *r = dot(rhs, lhs);
        }
        self.time_ += timer.elapsed();
    }
}
