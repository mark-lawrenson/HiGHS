//! Port of `highs/ipm/ipx/kkt_solver_diag.cc`, `highs/ipm/ipx/kkt_solver_diag.h`.

use super::{
    conjugate_residuals::ConjugateResiduals,
    control::Control,
    diagonal_precond::DiagonalPrecond,
    ipx_internal::*,
    iterate::Iterate,
    kkt_solver::KKTSolver,
    model::Model,
    normal_matrix::NormalMatrix,
    sparse_matrix::{dot_column, scatter_column},
};

pub struct KKTSolverDiag<'a> {
    control: &'a Control,
    model: &'a Model,
    normal: NormalMatrix<'a>,
    pre: DiagonalPrecond<'a>,
    w: Vector,
    resscale: Vector,
    pub maxiter_: Int,
    pub iter_: Int,
}
impl<'a> KKTSolverDiag<'a> {
    pub fn new(control: &'a Control, model: &'a Model) -> Self {
        Self {
            control,
            model,
            normal: NormalMatrix::new(model),
            pre: DiagonalPrecond::new(model),
            w: vec![0.; (model.rows() + model.cols()) as usize],
            resscale: vec![0.; model.rows() as usize],
            maxiter_: -1,
            iter_: 0,
        }
    }
}
impl KKTSolver for KKTSolverDiag<'_> {
    fn _factorize(&mut self, pt: Option<&mut Iterate>, info: &mut Info) {
        self.iter_ = 0;
        if let Some(pt) = pt {
            let mut reg = pt.mu();
            for (j, w) in self.w.iter_mut().enumerate() {
                let g = pt.zl()[j] / pt.xl()[j] + pt.zu()[j] / pt.xu()[j];
                if g != 0. && g < reg {
                    reg = g;
                }
                *w = 1. / g;
            }
            for w in &mut self.w {
                if w.is_infinite() {
                    *w = 1. / reg;
                }
            }
        } else {
            self.w.fill(1.);
        }
        for (i, s) in self.resscale.iter_mut().enumerate() {
            *s = 1. / self.w[self.model.cols() as usize + i].sqrt();
        }
        // w is allocated once and stays in this solver for the entire CR solve.
        self.normal.prepare(self.w.as_ptr());
        self.pre.factorize(Some(&self.w), info);
    }
    fn _solve(
        &mut self,
        a: &[f64],
        b: &[f64],
        tol: f64,
        x: &mut [f64],
        y: &mut [f64],
        info: &mut Info,
    ) {
        let ai = self.model.ai();
        let n = self.model.cols() as usize;
        let mut rhs: Vector = b.iter().map(|v| -v).collect();
        for j in 0..self.w.len() {
            scatter_column(ai, j as Int, self.w[j] * a[j], &mut rhs);
        }
        y.fill(0.);
        self.normal.reset_time();
        self.pre.reset_time();
        let mut cr = ConjugateResiduals::new(self.control);
        cr.solve_precond(
            &mut self.normal,
            &mut self.pre,
            &rhs,
            tol,
            Some(&self.resscale),
            self.maxiter_,
            y,
        );
        info.errflag = cr.errflag();
        info.kktiter1 += cr.iter();
        info.time_cr1 += cr.time();
        info.time_cr1_AAt += self.normal.time();
        info.time_cr1_pre += self.pre.time();
        self.iter_ += cr.iter();
        x[n..].copy_from_slice(b);
        for j in 0..n {
            x[j] = self.w[j] * (a[j] - dot_column(ai, j as Int, y));
            for p in ai.begin(j as Int)..ai.end(j as Int) {
                x[n + ai.index(p) as usize] -= x[j] * ai.value(p);
            }
        }
    }
}
