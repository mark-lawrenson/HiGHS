//! Port of `highs/ipm/hipo/ipm/Iterate.cpp`, `highs/ipm/hipo/ipm/Iterate.h`.
use super::super::auxiliary::{int_config::Int, vector_operations::*};
use super::{
    info::Info, ipm_data::IpmData, model::Model, parameters::*, pre_process::PreprocessorPoint,
};
use std::f64::INFINITY as INF;
pub type NewtonDir = PreprocessorPoint;
impl NewtonDir {
    pub fn new(m: usize, n: usize) -> Self {
        Self {
            x: vec![0.; n],
            xl: vec![0.; n],
            xu: vec![0.; n],
            y: vec![0.; m],
            zl: vec![0.; n],
            zu: vec![0.; n],
            slack: vec![],
        }
    }
    /// Zeros of the sizes of a direction, reusing the storage
    pub fn clear_to(&mut self, m: usize, n: usize) {
        for (v, len) in [(&mut self.x, n), (&mut self.xl, n), (&mut self.xu, n), (&mut self.y, m), (&mut self.zl, n), (&mut self.zu, n)] {
            v.clear();
            v.resize(len, 0.);
        }
    }
    pub fn vectors(&self) -> [&[f64]; 6] {
        [&self.x, &self.xl, &self.xu, &self.y, &self.zl, &self.zu]
    }
    pub fn add(&mut self, d: &Self, ap: f64, ad: f64) {
        vector_add(&mut self.x, 1., &d.x, ap);
        vector_add(&mut self.xl, 1., &d.xl, ap);
        vector_add(&mut self.xu, 1., &d.xu, ap);
        vector_add(&mut self.y, 1., &d.y, ad);
        vector_add(&mut self.zl, 1., &d.zl, ad);
        vector_add(&mut self.zu, 1., &d.zu, ad);
    }
}
#[derive(Clone, Default)]
pub struct Residuals {
    pub r1: Vec<f64>,
    pub r2: Vec<f64>,
    pub r3: Vec<f64>,
    pub r4: Vec<f64>,
    pub r5: Vec<f64>,
    pub r6: Vec<f64>,
}
impl Residuals {
    pub fn new(m: usize, n: usize) -> Self {
        Self {
            r1: vec![0.; m],
            r2: vec![0.; n],
            r3: vec![0.; n],
            r4: vec![0.; n],
            r5: vec![0.; n],
            r6: vec![0.; n],
        }
    }
    pub fn clear(&mut self) {
        for v in [
            &mut self.r1,
            &mut self.r2,
            &mut self.r3,
            &mut self.r4,
            &mut self.r5,
            &mut self.r6,
        ] {
            v.fill(0.);
        }
    }
}
#[derive(Default)]
pub struct Iterate {
    pub data: IpmData,
    pub point: PreprocessorPoint,
    pub res: Residuals,
    pub delta: NewtonDir,
    pub pobj: f64,
    pub dobj: f64,
    pub pinf: f64,
    pub dinf: f64,
    pub pdgap: f64,
    pub mu: f64,
    pub scaling: Vec<f64>,
    pub best_mu: f64,
    pub total_reg: Vec<f64>,
    pub ires: Residuals,
    pub bad_iter_: Int,
    pub largest_dx_x_: f64,
    pub largest_dy_y_: f64,
    // the same, measured on the step taken, alpha * dx / x and alpha * dy / y,
    // and whether the last stagnation was only a direction that looked tiny
    // next to the largest one while the step taken did not
    pub largest_step_dx_x_: f64,
    pub largest_step_dy_y_: f64,
    pub only_direction_stagnated_: bool,
    pub best_pinf_: f64,
    pub best_dinf_: f64,
    pub best_violation: f64,
    pub best_iter: Int,
    pub best: PreprocessorPoint,
    // scratch for residuals6x6: |A| * |dx|, and the 4th denominators for QPs
    pub abs_prod_a_: Vec<f64>,
    pub abs_prod_at_: Vec<f64>,
    // scratch for iterative refinement, kept across calls
    pub refine_correction: NewtonDir,
    pub refine_temp: NewtonDir,
}
impl Iterate {
    pub fn new(model: &Model) -> Self {
        let (m, n) = (model.m_ as usize, model.n_ as usize);
        Self {
            point: NewtonDir::new(m, n),
            res: Residuals::new(m, n),
            delta: NewtonDir::new(m, n),
            ires: Residuals::new(m, n),
            refine_correction: NewtonDir::new(m, n),
            refine_temp: NewtonDir::new(m, n),
            best_pinf_: INF,
            best_dinf_: INF,
            best_violation: INF,
            best_iter: -1,
            ..Default::default()
        }
    }
    pub fn compute_mu(&mut self, m: &Model) {
        let p = &self.point;
        self.mu = 0.;
        let mut count = 0;
        for i in 0..p.x.len() {
            if m.has_lb(i) {
                self.mu += p.xl[i] * p.zl[i];
                count += 1;
            }
            if m.has_ub(i) {
                self.mu += p.xu[i] * p.zu[i];
                count += 1;
            }
        }
        self.mu /= count as f64;
        self.best_mu = if self.best_mu > 0. {
            self.best_mu.min(self.mu)
        } else {
            self.mu
        };
    }
    pub fn compute_scaling(&mut self, m: &Model) {
        let p = &self.point;
        self.scaling = vec![0.; p.x.len()];
        for (i, d) in self.scaling.iter_mut().enumerate() {
            if m.has_lb(i) {
                *d += p.zl[i] / p.xl[i];
            }
            if m.has_ub(i) {
                *d += p.zu[i] / p.xu[i];
            }
            if *d < 1e-12 {
                *d = (1e-12 * *d).sqrt();
            }
        }
        let data = self.data.back();
        data.min_theta = INF;
        data.max_theta = 0.;
        for &d in &self.scaling {
            if d != 0. {
                data.min_theta = data.min_theta.min(1. / d);
                data.max_theta = data.max_theta.max(1. / d);
            }
        }
    }
    fn products(&mut self, m: &Model) {
        let data = self.data.back();
        let p = &self.point;
        data.min_prod = INF;
        data.max_prod = 0.;
        data.num_small_prod = 0;
        data.num_large_prod = 0;
        for i in 0..p.x.len() {
            for (bound, x, z) in [
                (m.has_lb(i), p.xl[i], p.zl[i]),
                (m.has_ub(i), p.xu[i], p.zu[i]),
            ] {
                if !bound {
                    continue;
                }
                let prod = x * z / self.mu;
                data.min_prod = data.min_prod.min(prod);
                data.max_prod = data.max_prod.max(prod);
                if prod < kSmallProduct {
                    data.num_small_prod += 1;
                }
                if prod > kLargeProduct {
                    data.num_large_prod += 1;
                }
            }
        }
    }
    fn unscaled(&self, m: &Model) -> (f64, f64) {
        let (mut primal, mut dual) = (0_f64, 0_f64);
        let r = &self.res;
        for i in 0..r.r1.len() {
            primal = primal.max(r.r1[i].abs() / m.row_scale(i));
        }
        for i in 0..r.r2.len() {
            primal = primal.max(r.r2[i].abs() * m.col_scale(i));
            primal = primal.max(r.r3[i].abs() * m.col_scale(i));
            dual = dual.max(r.r4[i].abs() / m.col_scale(i));
        }
        (primal, dual)
    }
    pub fn indicators(&mut self, m: &Model) {
        let p = &self.point;
        self.pobj = m.offset_ + dot_prod(&p.x, &m.c_);
        if m.qp() {
            self.pobj += m.q_.objective_value(&p.x);
        }
        self.dobj = m.offset_ + dot_prod(&p.y, &m.b_);
        for i in 0..p.x.len() {
            if m.has_lb(i) {
                self.dobj += m.lower_[i] * p.zl[i];
            }
            if m.has_ub(i) {
                self.dobj -= m.upper_[i] * p.zu[i];
            }
        }
        if m.qp() {
            self.dobj -= m.q_.objective_value(&p.x);
        }
        let (primal, dual) = self.unscaled(m);
        self.pinf = primal / (1. + m.norm_unscaled_rhs_);
        self.dinf = dual / (1. + m.norm_unscaled_obj_);
        // Relative primal-dual gap. With pobj = offset + p, dobj = offset + d:
        // if |offset| >> |p|,|d| then |pobj+dobj| ~ 2*offset, and relative to
        // it the gap gets small much earlier than it should. If offset ~ -p,
        // -d, then |p+d| is large where the objective is ~0, and relative to it
        // the gap gets small much earlier than it should too. Presolve makes
        // such an offset of the costs of the columns it removes, and HiGHS
        // judges the gap on the LP as the user gave it. So the gap is relative
        // to the smaller of the two (std::min of C++).
        let objective = (self.pobj + self.dobj).abs();
        let objective_less_offset = (self.pobj + self.dobj - 2. * m.offset_).abs();
        let smaller = if objective_less_offset < objective { objective_less_offset } else { objective };
        self.pdgap = (self.pobj - self.dobj).abs() / (1. + 0.5 * smaller);
        self.products(m);
    }
    pub fn final_residuals(&self, m: &Model, info: &mut Info) {
        if !info.ipx_used {
            info.p_obj = self.pobj;
            info.d_obj = self.dobj;
            info.pd_gap = self.pdgap;
            (info.p_res_abs, info.d_res_abs) = self.unscaled(m);
            info.p_res_rel = info.p_res_abs / (1. + m.norm_unscaled_rhs_);
            info.d_res_rel = info.d_res_abs / (1. + m.norm_unscaled_obj_);
        } else {
            let ipx = &info.ipx_info;
            info.p_res_abs = ipx.abs_presidual;
            info.p_res_rel = ipx.rel_presidual;
            info.d_res_abs = ipx.abs_dresidual;
            info.d_res_rel = ipx.rel_dresidual;
            info.p_obj = ipx.pobjval;
            info.d_obj = ipx.dobjval;
            info.pd_gap = ipx.rel_objgap.abs();
        }
    }
    pub fn residual1234(&mut self, m: &Model) {
        let r = &mut self.res;
        let p = &self.point;
        r.r1.clone_from(&m.b_);
        m.a_.alpha_product_plus_y(-1., &p.x, &mut r.r1, false);
        for i in 0..p.x.len() {
            r.r2[i] = if m.has_lb(i) {
                m.lower_[i] - p.x[i] + p.xl[i]
            } else {
                0.
            };
            r.r3[i] = if m.has_ub(i) {
                m.upper_[i] - p.x[i] - p.xu[i]
            } else {
                0.
            };
        }
        r.r4.clone_from(&m.c_);
        m.a_.alpha_product_plus_y(-1., &p.y, &mut r.r4, true);
        for i in 0..p.x.len() {
            if m.has_lb(i) {
                r.r4[i] -= p.zl[i];
            }
            if m.has_ub(i) {
                r.r4[i] += p.zu[i];
            }
        }
        if m.qp() {
            m.q_.alpha_product_plus_y(1., &p.x, &mut r.r4);
        }
    }
    pub fn residual56(&mut self, m: &Model, sigma: f64) {
        let p = &self.point;
        for i in 0..p.x.len() {
            self.res.r5[i] = if m.has_lb(i) {
                sigma * self.mu - p.xl[i] * p.zl[i]
            } else {
                0.
            };
            self.res.r6[i] = if m.has_ub(i) {
                sigma * self.mu - p.xu[i] * p.zu[i]
            } else {
                0.
            };
        }
    }
    pub fn residual7(&self, m: &Model, r: &Residuals) -> Vec<f64> {
        let p = &self.point;
        let mut v = r.r4.clone();
        for i in 0..v.len() {
            if m.has_lb(i) {
                v[i] -= (r.r5[i] + p.zl[i] * r.r2[i]) / p.xl[i];
            }
            if m.has_ub(i) {
                v[i] += (r.r6[i] - p.zu[i] * r.r3[i]) / p.xu[i];
            }
        }
        v
    }
    pub fn residual8(
        &self,
        m: &Model,
        r: &Residuals,
        res7: &[f64],
        reg: &Regularisation,
    ) -> Vec<f64> {
        let mut v = r.r1.clone();
        let mut temp = res7.to_vec();
        for i in 0..temp.len() {
            let mut denom = self.scaling[i] + reg.primal;
            if m.qp() {
                denom += m.q_.diag(i as Int);
            }
            temp[i] /= denom;
        }
        m.a_.alpha_product_plus_y(1., &temp, &mut v, false);
        v
    }
    pub fn infeas_after_dropping(&self, m: &Model) -> f64 {
        let p = &self.point;
        let (mut pinf, mut dinf) = (0_f64, 0_f64);
        for j in 0..p.x.len() {
            let (l, u) = (m.has_lb(j), m.has_ub(j));
            let lower = l && (!u || p.zl[j] * p.xu[j] >= p.zu[j] * p.xl[j]);
            let (xdrop, zdrop) = if lower && p.zl[j] >= p.xl[j] {
                (p.x[j] - m.lower_[j], 0.)
            } else if !lower && u && p.zu[j] >= p.xu[j] {
                (p.x[j] - m.upper_[j], 0.)
            } else {
                (
                    0.,
                    (if l { p.zl[j] } else { 0. }) - (if u { p.zu[j] } else { 0. }),
                )
            };
            pinf = pinf.max(xdrop.abs() * m.inf_norm_cols_[j]);
            dinf = dinf.max(zdrop.abs());
        }
        (pinf / (1. + m.norm_scaled_rhs_)).max(dinf / (1. + m.norm_scaled_obj_))
    }
    /// Residuals of the 6x6 system for iterative refinement in `ires`, and
    /// the backward error of direction `d` (Arioli, Demmel, Duff), from one
    /// pass over A. Each sum is accumulated in the order separate passes would
    /// use; the maxima of omega ignore NaN and do not depend on visiting order.
    pub fn residuals6x6(&mut self, m: &Model, d: &NewtonDir, reg: &Regularisation) -> f64 {
        let (r, t, p) = (&self.res, &mut self.ires, &self.point);
        let (rp, rd) = self.total_reg.split_at(self.total_reg.len() - d.y.len());
        let (nm, nn) = (d.y.len(), d.x.len());

        let norm = d.vectors().into_iter().map(inf_norm).fold(0_f64, f64::max);
        let tau_const = 1000. * (5 * nn + nm) as f64 * 1e-16;
        let (mut omega1, mut omega2) = (0_f64, 0_f64);
        let mut update = |tau: f64, num: f64, den1: f64, den2: f64, den3: f64| {
            if den1 + den2 > tau {
                omega1 = f64::max(omega1, num / (den1 + den2));
            } else {
                omega2 = f64::max(omega2, num / (den1 + den3));
            }
        };

        // Block 4 can be finished column by column unless Q adds to ires4 later
        let qp = m.qp();
        t.r1.clone_from(&r.r1);
        self.abs_prod_a_.clear();
        self.abs_prod_a_.resize(nm, 0.);
        if qp {
            self.abs_prod_at_.resize(nn, 0.);
        }
        let a = &m.a_;
        let (a_start, a_index, a_value) = (&a.start_[..], &a.index_[..], &a.value_[..]);
        let (dy, r1, abs_prod_a) = (&d.y[..nm], &mut t.r1[..nm], &mut self.abs_prod_a_[..nm]);
        for i in 0..nn {
            let (has_lb, has_ub) = (m.has_lb(i), m.has_ub(i));
            let dx_i = d.x[i];
            let abs_dx_i = dx_i.abs();

            let mut r4 = r.r4[i];
            if has_lb {
                r4 -= d.zl[i];
            }
            if has_ub {
                r4 += d.zu[i];
            }
            let mut abs_prod_at = 0.;
            let (s0, s1) = (a_start[i] as usize, a_start[i + 1] as usize);
            for (&row, &val) in a_index[s0..s1].iter().zip(&a_value[s0..s1]) {
                let row = row as usize;
                let abs_val = val.abs();
                let dy_row = dy[row];
                r1[row] += -1. * val * dx_i;
                r4 += -1. * val * dy_row;
                abs_prod_a[row] += abs_val * abs_dx_i;
                abs_prod_at += abs_val * dy_row.abs();
            }
            let reg_p = rp.get(i).copied().unwrap_or(reg.primal);
            r4 += reg_p * dx_i;
            t.r4[i] = r4;

            // Second block
            if has_lb {
                let r2 = r.r2[i] - dx_i + d.xl[i];
                t.r2[i] = r2;
                let tau = tau_const * (1. * norm + r.r2[i].abs());
                update(tau, r2.abs(), abs_dx_i + d.xl[i].abs(), r.r2[i].abs(), 2. * norm);
            } else {
                t.r2[i] = 0.;
            }

            // Third block
            if has_ub {
                let r3 = r.r3[i] - dx_i - d.xu[i];
                t.r3[i] = r3;
                let tau = tau_const * (1. * norm + r.r3[i].abs());
                update(tau, r3.abs(), abs_dx_i + d.xu[i].abs(), r.r3[i].abs(), 2. * norm);
            } else {
                t.r3[i] = 0.;
            }

            // Fourth block
            let mut denom4 = abs_prod_at;
            if has_lb {
                denom4 += d.zl[i].abs();
            }
            if has_ub {
                denom4 += d.zu[i].abs();
            }
            denom4 += reg_p.abs() * abs_dx_i;
            if qp {
                self.abs_prod_at_[i] = denom4;
            } else {
                let tau = tau_const * (f64::max(f64::max(m.inf_norm_cols_[i], 1.), reg_p.abs()) * norm + r.r4[i].abs());
                update(tau, r4.abs(), denom4, r.r4[i].abs(), (m.one_norm_cols_[i] + 2. + reg_p.abs()) * norm);
            }

            // Fifth block
            if has_lb {
                let r5 = r.r5[i] - p.zl[i] * d.xl[i] - p.xl[i] * d.zl[i];
                t.r5[i] = r5;
                let (x, z) = (p.xl[i].abs(), p.zl[i].abs());
                let tau = tau_const * (f64::max(x, z) * norm + r.r5[i].abs());
                update(tau, r5.abs(), z * d.xl[i].abs() + x * d.zl[i].abs(), r.r5[i].abs(), (z + x) * norm);
            } else {
                t.r5[i] = 0.;
            }

            // Sixth block
            if has_ub {
                let r6 = r.r6[i] - p.zu[i] * d.xu[i] - p.xu[i] * d.zu[i];
                t.r6[i] = r6;
                let (x, z) = (p.xu[i].abs(), p.zu[i].abs());
                let tau = tau_const * (f64::max(x, z) * norm + r.r6[i].abs());
                update(tau, r6.abs(), z * d.xu[i].abs() + x * d.zu[i].abs(), r.r6[i].abs(), (z + x) * norm);
            } else {
                t.r6[i] = 0.;
            }
        }

        // First block
        for i in 0..nm {
            r1[i] -= rd[i] * dy[i];
            let reg_d = rd[i].abs();
            let tau = tau_const * (f64::max(m.inf_norm_rows_[i], reg_d) * norm + r.r1[i].abs());
            update(
                tau,
                r1[i].abs(),
                abs_prod_a[i] + reg_d * dy[i].abs(),
                r.r1[i].abs(),
                (m.one_norm_rows_[i] + reg_d) * norm,
            );
        }

        // Fourth block, when Q * dx is added after the pass over A
        if qp {
            m.q_.alpha_product_plus_y(1., &d.x, &mut t.r4);
            for i in 0..nn {
                let reg_p = rp.get(i).copied().unwrap_or(reg.primal).abs();
                let tau = tau_const * (f64::max(f64::max(m.inf_norm_cols_[i], 1.), reg_p) * norm + r.r4[i].abs());
                update(
                    tau,
                    t.r4[i].abs(),
                    self.abs_prod_at_[i],
                    r.r4[i].abs(),
                    (m.one_norm_cols_[i] + 2. + reg_p) * norm,
                );
            }
        }
        omega1 + omega2
    }
    pub fn make_step(&mut self, ap: f64, ad: f64) {
        if ap.min(ad) < 0.05 {
            self.bad_iter_ += 1;
        } else {
            self.bad_iter_ = 0;
        }
        self.point.add(&self.delta, ap, ad);
    }
    pub fn save_best(&mut self, m: &mut Model, feas_tol: f64, opt_tol: f64, iter: Int) {
        let violation = (self.pinf / feas_tol)
            .max(self.dinf / feas_tol)
            .max(self.pdgap / opt_tol);
        if violation < self.best_violation {
            self.best.clone_from(&self.point);
            self.best_violation = violation;
            self.best_iter = iter;
            m.save_bounds();
        }
    }
    pub fn reset_best(&mut self, m: &mut Model, iter: Int) -> bool {
        if iter == self.best_iter {
            return false;
        }
        self.point.clone_from(&self.best);
        m.reset_bounds();
        self.compute_mu(m);
        self.residual1234(m);
        self.indicators(m);
        true
    }
    pub fn reset_stagnation(&mut self) {
        self.bad_iter_ = 0;
        self.best_pinf_ = f64::INFINITY;
        self.best_dinf_ = f64::INFINITY;
        self.largest_dx_x_ = 0.;
        self.largest_dy_y_ = 0.;
        self.largest_step_dx_x_ = 0.;
        self.largest_step_dy_y_ = 0.;
    }
    pub fn stagnation(&mut self, alpha_primal: f64, alpha_dual: f64) -> bool {
        // too many iterations in a row with small stepsize
        let mut stagnation = self.bad_iter_ >= kMaxBadIter;
        self.only_direction_stagnated_ = false;
        // dx / x or dy / y becoming way too small
        let thresh = 1e-30;
        let mut dx = self.delta.x.clone();
        vector_divide(&mut dx, &self.point.x);
        let dx = inf_norm(&dx);
        let mut dy = self.delta.y.clone();
        vector_divide(&mut dy, &self.point.y);
        let dy = inf_norm(&dy);
        self.largest_dx_x_ = self.largest_dx_x_.max(dx);
        self.largest_dy_y_ = self.largest_dy_y_.max(dy);
        // A direction that blew up and was cut to a step of almost nothing
        // makes the next, good direction look tiny. Judged by the step taken,
        // it does not. The direction decides whether HiPO switches its linear
        // solver; the step decides whether it may carry on when there is
        // nothing to switch to
        let (step_dx, step_dy) = (alpha_primal * dx, alpha_dual * dy);
        self.largest_step_dx_x_ = self.largest_step_dx_x_.max(step_dx);
        self.largest_step_dy_y_ = self.largest_step_dy_y_.max(step_dy);
        let step_stagnated = step_dx < self.largest_step_dx_x_ * thresh || step_dy < self.largest_step_dy_y_ * thresh;
        if dx < self.largest_dx_x_ * thresh || dy < self.largest_dy_y_ * thresh {
            self.only_direction_stagnated_ = !stagnation && !step_stagnated;
            stagnation = true;
        }
        // infeasibilities jumping back up
        if self.pinf > 0. {
            self.best_pinf_ = self.best_pinf_.min(self.pinf);
        }
        if self.dinf > 0. {
            self.best_dinf_ = self.best_dinf_.min(self.dinf);
        }
        if self.pinf > 1e12 * self.best_pinf_ || self.dinf > 1e12 * self.best_dinf_ {
            stagnation = true;
            self.only_direction_stagnated_ = false;
        }
        stagnation
    }
}
