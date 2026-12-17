//! Port of `highs/ipm/hipo/ipm/Refine.cpp`.
use super::{iterate::NewtonDir, parameters::*, solver::Solver};

/// sum = 1.0 * a + 1.0 * b, the operations of a copy followed by vectorAdd,
/// in one pass
fn sum_into(sum: &mut Vec<f64>, a: &[f64], b: &[f64]) {
    sum.clear();
    sum.extend(a.iter().zip(b).map(|(&a, &b)| 1.0 * a + 1.0 * b));
}

impl Solver<'_> {
    pub fn refine(&mut self, d: &mut NewtonDir) {
        // The work vectors live in the iterate across calls; take them out
        // while solve6x6 borrows the solver
        let mut correction = std::mem::take(&mut self.it_.refine_correction);
        let mut temp = std::mem::take(&mut self.it_.refine_temp);

        // compute the residuals of the linear system in it_.ires, and the
        // backward error of d
        let mut omega = self.it_.residuals6x6(&self.model_, d, &self.regul_);
        for _ in 0..kRefineMaxIter {
            if omega < kRefineTol {
                break;
            }
            correction.clear_to(self.m_, self.n_);
            self.solve6x6(&mut correction, true);
            sum_into(&mut temp.x, &d.x, &correction.x);
            sum_into(&mut temp.y, &d.y, &correction.y);
            sum_into(&mut temp.xl, &d.xl, &correction.xl);
            sum_into(&mut temp.xu, &d.xu, &correction.xu);
            sum_into(&mut temp.zl, &d.zl, &correction.zl);
            sum_into(&mut temp.zu, &d.zu, &correction.zu);
            let new_omega = self.it_.residuals6x6(&self.model_, &temp, &self.regul_);
            if new_omega < omega {
                // temp is overwritten before it is read again
                std::mem::swap(d, &mut temp);
                omega = new_omega;
            } else {
                break;
            }
        }
        self.it_.refine_correction = correction;
        self.it_.refine_temp = temp;
        let data = self.it_.data.back();
        data.omega = data.omega.max(omega);
    }
}
