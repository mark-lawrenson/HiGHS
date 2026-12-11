//! Port of `highs/ipm/ipx/diagonal_precond.cc`, `highs/ipm/ipx/diagonal_precond.h`.

use super::ipx_internal::*;
use super::linear_operator::LinearOperator;
use super::model::Model;
use super::timer::Timer;

/// Diagonal preconditioner for the normal matrix AI*W*AI'.
pub struct DiagonalPrecond<'a> {
    pub model_: &'a Model,
    pub factorized_: bool,
    pub diagonal_: Vector,
    pub time_: f64,
}

impl<'a> DiagonalPrecond<'a> {
    pub fn new(model: &'a Model) -> Self {
        let m = model.rows() as usize;
        DiagonalPrecond { model_: model, factorized_: false, diagonal_: vec![0.0; m], time_: 0.0 }
    }

    /// Computes the diagonal of AI*diag(W)*AI', or of AI*AI' without W.
    pub fn factorize(&mut self, W: Option<&[f64]>, _info: &mut Info) {
        let m = self.model_.rows() as usize;
        let n = self.model_.cols() as usize;
        let AI = self.model_.ai();
        self.factorized_ = false;
        if let Some(W) = W {
            for i in 0..m {
                self.diagonal_[i] = W[n + i];
            }
            for j in 0..n {
                let w = W[j];
                for p in AI.begin(j as Int)..AI.end(j as Int) {
                    self.diagonal_[AI.index(p) as usize] += AI.value(p) * w * AI.value(p);
                }
            }
        } else {
            self.diagonal_.fill(0.0);
            for j in 0..n {
                for p in AI.begin(j as Int)..AI.end(j as Int) {
                    self.diagonal_[AI.index(p) as usize] += AI.value(p) * AI.value(p);
                }
            }
        }
        self.factorized_ = true;
    }

    pub fn time(&self) -> f64 {
        self.time_
    }
    pub fn reset_time(&mut self) {
        self.time_ = 0.0;
    }
}

impl<'a> LinearOperator for DiagonalPrecond<'a> {
    fn _apply(&mut self, rhs: &[f64], lhs: &mut [f64], rhs_dot_lhs: Option<&mut f64>) {
        let m = self.model_.rows() as usize;
        let mut rldot = 0.0;
        let timer = Timer::new(0.0);
        debug_assert!(self.factorized_);
        debug_assert!(lhs.len() == m);
        debug_assert!(rhs.len() == m);
        for i in 0..m {
            lhs[i] = rhs[i] / self.diagonal_[i];
            rldot += lhs[i] * rhs[i];
        }
        if let Some(d) = rhs_dot_lhs {
            *d = rldot;
        }
        self.time_ += timer.elapsed();
    }
}
