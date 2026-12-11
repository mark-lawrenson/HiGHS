//! Port of `highs/ipm/ipx/conjugate_residuals.cc`, `highs/ipm/ipx/conjugate_residuals.h`.

use super::control::{sci2, Control};
use super::ipx_internal::*;
use super::ipx_status::*;
use super::linear_operator::LinearOperator;
use super::timer::Timer;
use super::utils::{dot, infnorm};

/// `std::max(a, b)`.
#[inline]
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// The (preconditioned) conjugate residuals method for symmetric positive
/// definite systems.
pub struct ConjugateResiduals<'a> {
    pub control_: &'a Control,
    pub errflag_: Int,
    pub iter_: Int,
    pub time_: f64,
}

fn resnorm_of(resscale: Option<&[f64]>, residual: &[f64]) -> f64 {
    match resscale {
        Some(s) => {
            let mut resnorm = 0.0;
            for i in 0..residual.len() {
                resnorm = max(resnorm, (s[i] * residual[i]).abs());
            }
            resnorm
        }
        None => infnorm(residual),
    }
}

impl<'a> ConjugateResiduals<'a> {
    pub fn new(control: &'a Control) -> Self {
        ConjugateResiduals { control_: control, errflag_: 0, iter_: 0, time_: 0.0 }
    }

    /// `Solve(C, rhs, tol, resscale, maxiter, lhs)`: unpreconditioned.
    pub fn solve(
        &mut self,
        C: &mut dyn LinearOperator,
        rhs: &[f64],
        tol: f64,
        resscale: Option<&[f64]>,
        mut maxiter: Int,
        lhs: &mut [f64],
    ) {
        let m = rhs.len();
        let mut residual = vec![0.0; m];
        let mut step = vec![0.0; m];
        let mut Cresidual = vec![0.0; m];
        let mut Cstep = vec![0.0; m];
        let mut cdot = 0.0;
        let timer = Timer::new(0.0);

        self.errflag_ = 0;
        self.iter_ = 0;
        self.time_ = 0.0;
        if maxiter < 0 {
            maxiter = m as Int + 100;
        }

        // Initialize residual, step and Cstep.
        if infnorm(lhs) == 0.0 {
            residual.copy_from_slice(rhs);
        } else {
            C.apply(lhs, &mut residual, None);
            for i in 0..m {
                residual[i] = rhs[i] - residual[i];
            }
        }
        C.apply(&residual, &mut Cresidual, Some(&mut cdot));
        step.copy_from_slice(&residual);
        Cstep.copy_from_slice(&Cresidual);

        loop {
            let resnorm = resnorm_of(resscale, &residual);
            if resnorm <= tol {
                break;
            }
            if self.iter_ == maxiter {
                self.control_.debug(
                    3,
                    &format!(
                        " CR method not converged in {} iterations. residual = {}, tolerance = {}\n",
                        maxiter,
                        sci2(resnorm),
                        sci2(tol)
                    ),
                );
                self.errflag_ = IPX_ERROR_cr_iter_limit;
                break;
            }
            if cdot <= 0.0 {
                self.errflag_ = IPX_ERROR_cr_matrix_not_posdef;
                break;
            }
            let denom = dot(&Cstep, &Cstep);
            let alpha = cdot / denom;
            if !alpha.is_finite() {
                self.errflag_ = IPX_ERROR_cr_inf_or_nan;
                break;
            }
            for i in 0..m {
                lhs[i] += alpha * step[i];
            }
            for i in 0..m {
                residual[i] -= alpha * Cstep[i];
            }
            let mut cdotnew = 0.0;
            C.apply(&residual, &mut Cresidual, Some(&mut cdotnew));
            let beta = cdotnew / cdot;
            for i in 0..m {
                step[i] = residual[i] + beta * step[i];
            }
            for i in 0..m {
                Cstep[i] = Cresidual[i] + beta * Cstep[i];
            }
            cdot = cdotnew;
            self.iter_ += 1;

            self.errflag_ = self.control_.interrupt_check(-1);
            if self.errflag_ != 0 {
                break;
            }
        }
        self.time_ = timer.elapsed();
    }

    /// `Solve(C, P, rhs, tol, resscale, maxiter, lhs)`: preconditioned by P.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_precond(
        &mut self,
        C: &mut dyn LinearOperator,
        P: &mut dyn LinearOperator,
        rhs: &[f64],
        tol: f64,
        resscale: Option<&[f64]>,
        mut maxiter: Int,
        lhs: &mut [f64],
    ) {
        let m = rhs.len();
        let mut residual = vec![0.0; m];
        let mut sresidual = vec![0.0; m];
        let mut step = vec![0.0; m];
        let mut Csresidual = vec![0.0; m];
        let mut Cstep = vec![0.0; m];
        let mut cdot = 0.0;
        let timer = Timer::new(0.0);

        let mut resnorm_precond_system = 0.0;
        self.errflag_ = 0;
        self.iter_ = 0;
        self.time_ = 0.0;
        if maxiter < 0 {
            maxiter = m as Int + 100;
        }

        if infnorm(lhs) == 0.0 {
            residual.copy_from_slice(rhs);
        } else {
            C.apply(lhs, &mut residual, None);
            for i in 0..m {
                residual[i] = rhs[i] - residual[i];
            }
        }
        P.apply(&residual, &mut sresidual, Some(&mut resnorm_precond_system));
        C.apply(&sresidual, &mut Csresidual, Some(&mut cdot));
        step.copy_from_slice(&sresidual);
        Cstep.copy_from_slice(&Csresidual);

        loop {
            let resnorm = resnorm_of(resscale, &residual);
            if resnorm <= tol {
                break;
            }
            if self.iter_ == maxiter {
                self.control_.debug(
                    3,
                    &format!(
                        " PCR method not converged in {} iterations. residual = {}, tolerance = {}\n",
                        maxiter,
                        sci2(resnorm),
                        sci2(tol)
                    ),
                );
                self.errflag_ = IPX_ERROR_cr_iter_limit;
                break;
            }
            if cdot <= 0.0 {
                self.control_.debug(
                    3,
                    &format!(
                        " matrix in PCR method not posdef. cdot = {}, infnorm(sresidual) = {}, infnorm(residual) = {}\n",
                        sci2(cdot),
                        sci2(infnorm(&sresidual)),
                        sci2(infnorm(&residual))
                    ),
                );
                self.errflag_ = IPX_ERROR_cr_matrix_not_posdef;
                break;
            }
            let mut cdotnew = 0.0;
            {
                // Csresidual is used as workspace for P*Cstep.
                let mut pdot = 0.0;
                P.apply(&Cstep, &mut Csresidual, Some(&mut pdot));
                if pdot <= 0.0 {
                    self.errflag_ = IPX_ERROR_cr_precond_not_posdef;
                    break;
                }
                let alpha = cdot / pdot;
                if !alpha.is_finite() {
                    self.errflag_ = IPX_ERROR_cr_inf_or_nan;
                    break;
                }
                for i in 0..m {
                    lhs[i] += alpha * step[i];
                }
                for i in 0..m {
                    residual[i] -= alpha * Cstep[i];
                }
                for i in 0..m {
                    sresidual[i] -= alpha * Csresidual[i];
                }
                C.apply(&sresidual, &mut Csresidual, Some(&mut cdotnew));
            }
            let beta = cdotnew / cdot;
            for i in 0..m {
                step[i] = sresidual[i] + beta * step[i];
            }
            for i in 0..m {
                Cstep[i] = Csresidual[i] + beta * Cstep[i];
            }
            cdot = cdotnew;
            self.iter_ += 1;

            // Every 5 iterations check that the residual of the
            // preconditioned system decreased.
            if self.iter_ % 5 == 0 {
                let mut rsdot = 0.0;
                P.apply(&residual, &mut sresidual, Some(&mut rsdot));
                if rsdot >= resnorm_precond_system {
                    self.control_.debug(
                        3,
                        &format!(
                            " resnorm_precond_system old = {}\n resnorm_precond_system new = {}\n",
                            sci2(resnorm_precond_system),
                            sci2(rsdot)
                        ),
                    );
                    self.errflag_ = IPX_ERROR_cr_no_progress;
                    break;
                }
                resnorm_precond_system = rsdot;
            }
            self.errflag_ = self.control_.interrupt_check(-1);
            if self.errflag_ != 0 {
                break;
            }
        }
        self.time_ = timer.elapsed();
    }

    pub fn errflag(&self) -> Int {
        self.errflag_
    }
    pub fn iter(&self) -> Int {
        self.iter_
    }
    pub fn time(&self) -> f64 {
        self.time_
    }
}
