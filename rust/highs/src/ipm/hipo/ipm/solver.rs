//! Port of `highs/ipm/hipo/ipm/Solver.cpp`, `highs/ipm/hipo/ipm/Solver.h`.
use super::super::auxiliary::{int_config::Int, vector_operations::*};
use super::{
    control::Control,
    factor_highs_solver::FactorHighsSolver,
    info::Info,
    iterate::{Iterate, NewtonDir},
    linear_solver::*,
    model::Model,
    options::*,
    parameters::*,
    status::*,
};
use crate::ipm::ipx::{ipx_internal::Parameters, ipx_status::*, lp_solver::LpSolver};
use crate::lp_data::{
    h_const::{hipo::ParallelTechnique::*, *},
    highs_lp::HighsLp,
    highs_options::*,
    highs_solution::lp_no_basis_kkt_check,
};
use crate::parallel::{highs_parallel::num_threads, highs_task_executor::HighsTaskExecutor};

pub struct Solver<'a> {
    pub lp: &'a HighsLp,
    pub highs_options: &'a HighsOptions,
    pub options_: Options,
    pub control_: Control<'a>,
    pub model_: Model,
    pub info_: Info,
    pub it_: Iterate,
    pub ls_: LinearSolver,
    pub ipx_lps_: LpSolver,
    pub regul_: Regularisation,
    pub n_: usize,
    pub m_: usize,
    pub iter_: Int,
    pub alpha_primal_: f64,
    pub alpha_dual_: f64,
    pub status_phase1: Status,
    pub status_phase2: Status,
}
impl<'a> Solver<'a> {
    pub fn new(lp: &'a HighsLp, h: &'a HighsOptions, model: Model, control: Control<'a>) -> Self {
        let mut o = Options {
            display: h.output_flag,
            log_options: Some(&h.log_options),
            timeless_log: h.timeless_log,
            feasibility_tol: h
                .primal_feasibility_tolerance
                .min(h.dual_feasibility_tolerance),
            optimality_tol: h.ipm_optimality_tolerance,
            crossover_tol: h.start_crossover_tolerance,
            time_limit: h.time_limit,
            max_iter: h.ipm_iteration_limit,
            crossover: h.run_crossover.clone(),
            stop_if_no_memory: h.hipo_stop_if_no_memory,
            nla: h.hipo_system.clone(),
            ordering: h.hipo_ordering.clone(),
            factor: h.hipo_factor.clone(),
            block_size: h.hipo_block_size,
            random_seed: h.random_seed.wrapping_add(42),
            ..Default::default()
        };
        if h.kkt_tolerance != kDefaultKktTolerance {
            o.feasibility_tol = h.kkt_tolerance;
            o.optimality_tol = 1e-1 * h.kkt_tolerance;
            o.crossover_tol = 1e-1 * h.kkt_tolerance;
        }
        if HighsTaskExecutor::is_running() {
            Self::choose_allowed_parallelism(&mut o, h);
        }
        let info = Info {
            m_solver: model.m_,
            n_solver: model.n_,
            m_original: model.m_orig_,
            n_original: model.n_orig_,
            ..Default::default()
        };
        Self {
            lp,
            highs_options: h,
            control_: control,
            ls_: LinearSolver::new(&o),
            options_: o,
            info_: info,
            it_: Iterate::new(&model),
            n_: model.n_ as usize,
            m_: model.m_ as usize,
            model_: model,
            ipx_lps_: LpSolver::new(),
            regul_: Regularisation::default(),
            iter_: 0,
            alpha_primal_: 0.,
            alpha_dual_: 0.,
            status_phase1: kStatusNotSet,
            status_phase2: kStatusNotSet,
        }
    }
    fn choose_allowed_parallelism(o: &mut Options, h: &HighsOptions) {
        use ParallelType::*;
        o.parallel.fill(kChoose);
        for bit in [kAnalyse, kOrderNE, kOrderAS] {
            o.set_parallel(bit, kOn);
        }
        if h.parallel == kHighsOffString {
            for bit in [kTree, kNode, kForwardSolve, kDiagonalSolve, kBackwardSolve] {
                o.set_parallel(bit, kOff);
            }
        }
        if h.parallel == kHighsOnString {
            match h.hipo_parallel_type.as_str() {
                kHipoTreeString => {
                    o.set_parallel(kTree, kOn);
                    o.set_parallel(kNode, kOff);
                }
                kHipoNodeString => {
                    o.set_parallel(kTree, kOff);
                    o.set_parallel(kNode, kOn);
                }
                kHipoBothString => {
                    o.set_parallel(kTree, kOn);
                    o.set_parallel(kNode, kOn);
                }
                _ => {}
            }
        }
        if num_threads() == 1 {
            o.parallel.fill(kOff);
        }
        for (i, v) in o.parallel.iter_mut().enumerate() {
            let force = test_parallel_bit(h.hipo_parallel_force, i as Int);
            let forbid = test_parallel_bit(h.hipo_parallel_forbid, i as Int);
            if force != forbid {
                *v = if force { kOn } else { kOff };
            }
        }
    }
    fn starting_point(&mut self) -> bool {
        let (m, it, ls, info) = (&self.model_, &mut self.it_, &mut self.ls_, &mut self.info_);
        let p = &mut it.point;
        let n = self.n_;
        for i in 0..n {
            p.x[i] = 0_f64.max(m.lower_[i]).min(m.upper_[i]);
        }
        let mut temp = vec![0.; self.m_];
        p.y.clone_from(&m.b_);
        if norm2(&p.y) < 1e-6 {
            vector_add_scalar(&mut p.y, 1e-3);
        }
        if ls.kkt_.is_ne() {
            m.a_.alpha_product_plus_y(-1., &p.x, &mut p.y, false);
        }
        info.error = ls.factor(m, info, &self.regul_, &self.control_, &[]);
        if info.error != 0 {
            return true;
        }
        let rhs: Vec<_> = p.x.iter().map(|x| -x).collect();
        let mut lhs = vec![0.; n];
        info.error = ls.solve(&rhs, &p.y, &mut lhs, &mut temp, info, &mut it.data);
        if info.error != 0 {
            return true;
        }
        p.xl.fill(0.);
        m.a_.alpha_product_plus_y(1., &temp, &mut p.xl, true);
        vector_add(&mut p.x, 1., &p.xl, 1.);
        let mut violation = 0_f64;
        for i in 0..n {
            p.xl[i] = if m.has_lb(i) {
                p.x[i] - m.lower_[i]
            } else {
                0.
            };
            violation = violation.min(p.xl[i]);
            p.xu[i] = if m.has_ub(i) {
                m.upper_[i] - p.x[i]
            } else {
                0.
            };
            violation = violation.min(p.xu[i]);
        }
        violation = 1. + 0_f64.max(-1.5 * violation);
        vector_add_scalar(&mut p.xl, violation);
        vector_add_scalar(&mut p.xu, violation);
        let mut c = m.c_.clone();
        if norm2(&c) < 1e-6 {
            vector_add_scalar(&mut c, 1e-3);
        }
        if m.qp() {
            m.q_.alpha_product_plus_y(1., &p.x, &mut c);
        }
        let max_x = inf_norm(&p.x).max(inf_norm(&p.xl).max(inf_norm(&p.xu)));
        if inf_norm(&c) > max_x * 1e3 {
            c.clone_from(&m.c_);
        }
        temp.fill(0.);
        if ls.kkt_.is_ne() {
            m.a_.alpha_product_plus_y(1., &c, &mut temp, false);
        }
        info.error = ls.solve(&c, &temp, &mut lhs, &mut p.y, info, &mut it.data);
        if info.error != 0 {
            return true;
        }
        p.zl = c;
        m.a_.alpha_product_plus_y(-1., &p.y, &mut p.zl, true);
        violation = 0.;
        for i in 0..n {
            let v = p.zl[i];
            (p.zl[i], p.zu[i]) = match (m.has_lb(i), m.has_ub(i)) {
                (true, true) => (0.5 * v, -0.5 * v),
                (true, false) => (v, 0.),
                (false, true) => (0., -v),
                _ => (0., 0.),
            };
            violation = violation.min(p.zl[i]).min(p.zu[i]);
        }
        violation = 1. + 0_f64.max(-1.5 * violation);
        for i in 0..n {
            if m.has_lb(i) {
                p.zl[i] += violation;
            }
            if m.has_ub(i) {
                p.zu[i] += violation;
            }
        }
        let (mut xsum, mut zsum, mut mu) = (1., 1., 1.);
        for i in 0..n {
            if m.has_lb(i) {
                xsum += p.xl[i];
                zsum += p.zl[i];
                mu += p.xl[i] * p.zl[i];
            }
            if m.has_ub(i) {
                xsum += p.xu[i];
                zsum += p.zu[i];
                mu += p.xu[i] * p.zu[i];
            }
        }
        let dx = 0.5 * mu / zsum;
        let dz = 0.5 * mu / xsum;
        vector_add_scalar(&mut p.xl, dx);
        vector_add_scalar(&mut p.xu, dx);
        for i in 0..n {
            if m.has_lb(i) {
                p.zl[i] += dz;
            }
            if m.has_ub(i) {
                p.zu[i] += dz;
            }
        }
        false
    }
    pub fn solve6x6(&mut self, d: &mut NewtonDir, refinement: bool) {
        let (m, it, ls, info) = (&self.model_, &mut self.it_, &mut self.ls_, &mut self.info_);
        let r = if refinement { &it.ires } else { &it.res };
        let res7 = it.residual7(m, r);
        let ne = ls.kkt_.is_ne();
        let res8;
        let rhs_y = if ne {
            res8 = it.residual8(m, r, &res7, &self.regul_);
            &res8
        } else {
            &r.r1
        };
        if !ls.valid_ {
            info.error = ls.factor(m, info, &self.regul_, &self.control_, &it.scaling);
            if info.error != 0 {
                return;
            }
            it.total_reg.resize(ls.kkt_.n() as usize, 0.);
            ls.get_reg(&mut it.total_reg);
        }
        info.error = ls.solve(&res7, rhs_y, &mut d.x, &mut d.y, info, &mut it.data);
        if info.error != 0 {
            return;
        }
        if ne {
            d.x = res7;
            m.a_.alpha_product_plus_y(-1., &d.y, &mut d.x, true);
            vector_scale(&mut d.x, -1.);
            for i in 0..self.n_ {
                let mut denom = it.scaling[i] + self.regul_.primal;
                if m.qp() {
                    denom += m.q_.diag(i as Int);
                }
                d.x[i] /= denom;
            }
        }
        let p = &it.point;
        for i in 0..self.n_ {
            if m.has_lb(i) {
                d.xl[i] = d.x[i] - r.r2[i];
                d.zl[i] = (r.r5[i] - p.zl[i] * d.xl[i]) / p.xl[i];
            } else {
                d.xl[i] = 0.;
                d.zl[i] = 0.;
            }
        }
        for i in 0..self.n_ {
            if m.has_ub(i) {
                d.xu[i] = r.r3[i] - d.x[i];
                d.zu[i] = (r.r6[i] - p.zu[i] * d.xu[i]) / p.xu[i];
            } else {
                d.xu[i] = 0.;
                d.zu[i] = 0.;
            }
        }
    }
    fn switch_to_multifrontal(&mut self) -> bool {
        if self.ls_.solver_type() != kUpLookingType || self.options_.factor != kHighsChooseString {
            return false;
        }
        self.ls_.factor_ = Factor::Multifrontal(Box::new(FactorHighsSolver::new(&self.options_)));
        self.ls_.clear();
        let it = &mut self.it_;
        it.bad_iter_ = 0;
        it.best_pinf_ = f64::INFINITY;
        it.best_dinf_ = f64::INFINITY;
        it.largest_dx_x_ = 0.;
        it.largest_dy_y_ = 0.;
        self.info_.error = kOk;
        true
    }
    fn solve_newton_system(&mut self) -> Option<NewtonDir> {
        loop {
            let mut d = NewtonDir::new(self.m_, self.n_);
            self.solve6x6(&mut d, false);
            if self.info_.error == 0 {
                self.refine(&mut d);
                if !d
                    .vectors()
                    .into_iter()
                    .any(|x| is_nan_vector(x) || is_inf_vector(x))
                {
                    return Some(d);
                }
                self.info_.error = kErrorNan;
            }
            if self.control_.time_limit_reached() || !self.switch_to_multifrontal() {
                return None;
            }
            self.it_.data.back().factorisation_used = self.ls_.solver_type();
            self.it_.reset_best(&mut self.model_, self.iter_ - 1);
            self.it_.data.back().omega = 0.;
        }
    }

    fn step_to_boundary(
        &self,
        x: &[f64],
        dx: &[f64],
        cor: Option<&[f64]>,
        weight: f64,
        lo: bool,
    ) -> (f64, Int) {
        let damp = 1. - 1e3 * f64::EPSILON;
        let (mut alpha, mut block) = (1., -1);
        for i in 0..self.n_ {
            if (lo && self.model_.has_lb(i)) || (!lo && self.model_.has_ub(i)) {
                let c = cor.map_or(0., |v| v[i] * weight);
                if x[i] + alpha * (dx[i] + c) < 0. {
                    alpha = -(x[i] * damp) / (dx[i] + c);
                    block = i as Int;
                }
            }
        }
        (alpha, block)
    }
    fn boundaries(&self, c: Option<&NewtonDir>, w: f64) -> [(f64, Int); 4] {
        let p = &self.it_.point;
        let d = &self.it_.delta;
        [
            self.step_to_boundary(&p.xl, &d.xl, c.map(|v| v.xl.as_slice()), w, true),
            self.step_to_boundary(&p.xu, &d.xu, c.map(|v| v.xu.as_slice()), w, false),
            self.step_to_boundary(&p.zl, &d.zl, c.map(|v| v.zl.as_slice()), w, true),
            self.step_to_boundary(&p.zu, &d.zu, c.map(|v| v.zu.as_slice()), w, false),
        ]
    }
    fn steps_to_boundary(&self, c: Option<&NewtonDir>, w: f64) -> (f64, f64) {
        let [xl, xu, zl, zu] = self.boundaries(c, w);
        (xl.0.min(xu.0).min(1.), zl.0.min(zu.0).min(1.))
    }
    fn step_sizes(&mut self) {
        let p = &self.it_.point;
        let d = &self.it_.delta;
        let gamma_f = 0.9;
        let gamma_a = 1. / (1. - gamma_f);
        let [xl, xu, zl, zu] = self.boundaries(None, 0.);
        let max_p = xl.0.min(xu.0);
        let max_d = zl.0.min(zu.0);
        let mut mu_full = 0.;
        let mut num_finite = 0;
        for i in 0..self.n_ {
            if self.model_.has_lb(i) {
                mu_full += (p.xl[i] + max_p * d.xl[i]) * (p.zl[i] + max_d * d.zl[i]);
                num_finite += 1;
            }
            if self.model_.has_ub(i) {
                mu_full += (p.xu[i] + max_p * d.xu[i]) * (p.zu[i] + max_d * d.zu[i]);
                num_finite += 1;
            }
        }
        mu_full /= num_finite as f64;
        mu_full /= gamma_a;
        let mut ap = 1.;
        if max_p < 1. {
            let (block, x, dx, z, dz) = if xl.0 <= xu.0 {
                (xl.1, &p.xl, &d.xl, &p.zl, &d.zl)
            } else {
                (xu.1, &p.xu, &d.xu, &p.zu, &d.zu)
            };
            let i = block as usize;
            let temp = mu_full / (z[i] + max_d * dz[i]);
            ap = ((temp - x[i]) / dx[i]).max(gamma_f * max_p).min(1.);
        }
        let mut ad = 1.;
        if max_d < 1. {
            let (block, x, dx, z, dz) = if zl.0 <= zu.0 {
                (zl.1, &p.xl, &d.xl, &p.zl, &d.zl)
            } else {
                (zu.1, &p.xu, &d.xu, &p.zu, &d.zu)
            };
            let i = block as usize;
            let temp = mu_full / (x[i] + max_p * dx[i]);
            ad = ((temp - z[i]) / dz[i]).max(gamma_f * max_d).min(1.);
        }
        self.alpha_primal_ = ap.min(1. - 1e-4);
        self.alpha_dual_ = ad.min(1. - 1e-4);
    }
    fn residuals_mcc(&mut self, sigma: f64) {
        self.it_.res.clear();
        let (ap, ad) = self.steps_to_boundary(None, 0.);
        let ap = 1_f64.max(ap + kMccIncreaseAlpha);
        let ad = 1_f64.max(ad + kMccIncreaseAlpha);
        let it = &mut self.it_;
        let p = &it.point;
        let d = &it.delta;
        let mu = it.mu;
        let correction = |prod: f64| {
            if prod < sigma * mu * kGammaCorrector {
                sigma * mu * kGammaCorrector - prod
            } else if prod > sigma * mu / kGammaCorrector {
                (sigma * mu / kGammaCorrector - prod).max(-sigma * mu / kGammaCorrector)
            } else {
                0.
            }
        };
        for i in 0..self.n_ {
            if self.model_.has_lb(i) {
                it.res.r5[i] += correction((p.xl[i] + ap * d.xl[i]) * (p.zl[i] + ad * d.zl[i]));
            }
            if self.model_.has_ub(i) {
                it.res.r6[i] += correction((p.xu[i] + ap * d.xu[i]) * (p.zu[i] + ad * d.zu[i]));
            }
        }
    }
    fn best_weight(&self, c: &NewtonDir, mut w: f64) -> (f64, f64, f64, f64) {
        let (mut wp, mut wd, mut ap, mut ad) = (w, w, 0., 0.);
        let step = (1. - w) / 8.;
        while w <= 1. {
            let (a, b) = self.steps_to_boundary(Some(c), w);
            if a > ap {
                ap = a;
                wp = w;
            }
            if b > ad {
                ad = b;
                wd = w;
            }
            if step == 0. {
                break;
            }
            w += step;
        }
        (wp, wd, ap, ad)
    }
    fn centrality_correctors(&mut self) -> bool {
        let a = self.alpha_primal_.min(self.alpha_dual_);
        let sigma = if a > 0.5 || self.iter_ == 1 {
            0.01
        } else if a > 0.2 {
            0.1
        } else if a > 0.1 {
            0.25
        } else if a > 0.05 {
            0.5
        } else {
            0.9
        };
        self.it_.data.back().sigma = sigma;
        let (mut old_p, mut old_d) = self.steps_to_boundary(None, 0.);
        let mut cor = 0;
        while cor < self.info_.correctors {
            self.residuals_mcc(sigma);
            let Some(c) = self.solve_newton_system() else {
                return true;
            };
            let (wp, wd, ap, ad) = self.best_weight(&c, old_p * old_d);
            let increase = kMccIncreaseAlpha * kMccIncreaseMin;
            if ap < old_p + increase && ad < old_d + increase {
                break;
            }
            let d = &mut self.it_.delta;
            if ap >= old_p + increase {
                vector_add(&mut d.x, 1., &c.x, wp);
                vector_add(&mut d.xl, 1., &c.xl, wp);
                vector_add(&mut d.xu, 1., &c.xu, wp);
                old_p = ap;
            }
            if ad >= old_d + increase {
                vector_add(&mut d.y, 1., &c.y, wd);
                vector_add(&mut d.zl, 1., &c.zl, wd);
                vector_add(&mut d.zu, 1., &c.zu, wd);
                old_d = ad;
            }
            cor += 1;
            if ap > 0.95 && ad > 0.95 {
                break;
            }
        }
        self.it_.data.back().correctors = cor;
        false
    }
}
