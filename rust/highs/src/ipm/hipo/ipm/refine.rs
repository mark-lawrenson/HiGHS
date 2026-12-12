//! Port of `highs/ipm/hipo/ipm/Refine.cpp`.
use super::super::auxiliary::vector_operations::inf_norm;
use super::{iterate::NewtonDir, parameters::*, solver::Solver};

impl Solver<'_> {
    pub fn refine(&mut self, d: &mut NewtonDir) {
        self.it_.residuals6x6(&self.model_, d, &self.regul_);
        let mut omega = self.compute_omega(d);
        for _ in 0..kRefineMaxIter {
            if omega < kRefineTol {
                break;
            }
            let mut correction = NewtonDir::new(self.m_, self.n_);
            self.solve6x6(&mut correction, true);
            let mut temp = d.clone();
            temp.add(&correction, 1., 1.);
            self.it_.residuals6x6(&self.model_, &temp, &self.regul_);
            let new_omega = self.compute_omega(&temp);
            if new_omega < omega {
                *d = temp;
                omega = new_omega;
            } else {
                break;
            }
        }
        let data = self.it_.data.back();
        data.omega = data.omega.max(omega);
    }
    fn compute_omega(&self, d: &NewtonDir) -> f64 {
        let m = &self.model_;
        let a = &m.a_;
        let it = &self.it_;
        let p = &it.point;
        let r = &it.res;
        let t = &it.ires;
        let (rp, rd) = it.total_reg.split_at(it.total_reg.len() - self.m_);
        let mut prod_a = vec![0.; self.m_];
        let mut prod_at = vec![0.; self.n_];
        for col in 0..self.n_ {
            for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                let row = a.index_[el] as usize;
                let val = a.value_[el].abs();
                prod_a[row] += val * d.x[col].abs();
                prod_at[col] += val * d.y[row].abs();
            }
        }
        let norm = d.vectors().into_iter().map(inf_norm).fold(0_f64, f64::max);
        let tau_const = 1000. * (5 * self.n_ + self.m_) as f64 * 1e-16;
        let (mut omega1, mut omega2) = (0_f64, 0_f64);
        let mut update = |max: f64, num: f64, den1: f64, den2: f64, den3: f64| {
            let tau = tau_const * (max * norm + den2);
            if den1 + den2 > tau {
                omega1 = omega1.max(num / (den1 + den2));
            } else {
                omega2 = omega2.max(num / (den1 + den3));
            }
        };
        for i in 0..self.m_ {
            let reg = rd[i].abs();
            update(
                m.inf_norm_rows_[i].max(reg),
                t.r1[i].abs(),
                prod_a[i] + reg * d.y[i].abs(),
                r.r1[i].abs(),
                (m.one_norm_rows_[i] + reg) * norm,
            );
        }
        for i in 0..self.n_ {
            if m.has_lb(i) {
                update(
                    1.,
                    t.r2[i].abs(),
                    d.x[i].abs() + d.xl[i].abs(),
                    r.r2[i].abs(),
                    2. * norm,
                );
            }
        }
        for i in 0..self.n_ {
            if m.has_ub(i) {
                update(
                    1.,
                    t.r3[i].abs(),
                    d.x[i].abs() + d.xu[i].abs(),
                    r.r3[i].abs(),
                    2. * norm,
                );
            }
        }
        for i in 0..self.n_ {
            let reg = rp.get(i).copied().unwrap_or(self.regul_.primal).abs();
            let mut den = prod_at[i];
            if m.has_lb(i) {
                den += d.zl[i].abs();
            }
            if m.has_ub(i) {
                den += d.zu[i].abs();
            }
            den += reg * d.x[i].abs();
            update(
                m.inf_norm_cols_[i].max(1.).max(reg),
                t.r4[i].abs(),
                den,
                r.r4[i].abs(),
                (m.one_norm_cols_[i] + 2. + reg) * norm,
            );
        }
        for (bounds, x, z, dx, dz, res, ires) in [
            (&m.lower_, &p.xl, &p.zl, &d.xl, &d.zl, &r.r5, &t.r5),
            (&m.upper_, &p.xu, &p.zu, &d.xu, &d.zu, &r.r6, &t.r6),
        ] {
            for i in 0..self.n_ {
                if bounds[i].is_finite() {
                    let (x, z) = (x[i].abs(), z[i].abs());
                    update(
                        x.max(z),
                        ires[i].abs(),
                        z * dx[i].abs() + x * dz[i].abs(),
                        res[i].abs(),
                        (z + x) * norm,
                    );
                }
            }
        }
        omega1 + omega2
    }
}
