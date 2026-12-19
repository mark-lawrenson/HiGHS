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

/// The largest violation of a bound of the LP by the point x, each relative to
/// the size of what it bounds: max(1, |bound|, largest |a_ij x_j|) for the
/// activity of a row, and max(1, |bound|) for a column.
fn max_scaled_violation(lp: &HighsLp, x: &[f64]) -> f64 {
    let violation = |value: f64, lower: f64, upper: f64, size: f64| {
        if value < lower {
            (lower - value) / max_cpp(size, lower.abs())
        } else if value > upper {
            (value - upper) / max_cpp(size, upper.abs())
        } else {
            0.0
        }
    };
    let mut a = lp.a_matrix_.clone();
    a.ensure_colwise();
    let (num_row, num_col) = (lp.num_row_ as usize, lp.num_col_ as usize);
    let mut activity = vec![0.0; num_row];
    let mut size = vec![1.0; num_row];
    let mut worst = 0.0;
    for j in 0..num_col {
        worst = max_cpp(worst, violation(x[j], lp.col_lower_[j], lp.col_upper_[j], 1.0));
        for el in a.start_[j] as usize..a.start_[j + 1] as usize {
            let term = a.value_[el] * x[j];
            let i = a.index_[el] as usize;
            activity[i] += term;
            size[i] = max_cpp(size[i], term.abs());
        }
    }
    for i in 0..num_row {
        worst = max_cpp(worst, violation(activity[i], lp.row_lower_[i], lp.row_upper_[i], size[i]));
    }
    worst
}

/// std::max of C++: the first argument unless the second is larger, so a NaN
/// first argument is kept.
fn max_cpp(a: f64, b: f64) -> f64 {
    if a < b {
        b
    } else {
        a
    }
}

/// Whether the row multipliers y are a Farkas certificate of the LP: with
/// r = A^T y, every x within the bounds has
///   r^T x <= sum_j max(r_j l_j, r_j u_j),
/// and every x within the row bounds has
///   r^T x = y^T A x >= sum_i min(y_i L_i, y_i U_i).
/// If the second sum exceeds the first by more than the feasibility tolerance
/// allows, no point is feasible even within the tolerance. Either sign of y
/// may be the certificate.
fn farkas_certifies(lp: &HighsLp, row_dual: &[f64], tol: f64) -> bool {
    let mut a = lp.a_matrix_.clone();
    a.ensure_colwise();
    let num_row = lp.num_row_ as usize;
    for sign in [1.0, -1.0] {
        // A multiplier on a row side that is infinite proves nothing: drop it
        let mut y = vec![0.0; num_row];
        let (mut row_term, mut norm_y) = (0.0, 0.0);
        for i in 0..num_row {
            let yi = sign * row_dual[i];
            let side = if yi > 0. { lp.row_lower_[i] } else { lp.row_upper_[i] };
            if yi == 0. || !side.is_finite() {
                continue;
            }
            y[i] = yi;
            row_term += yi * side;
            norm_y += yi.abs();
        }
        let mut valid = norm_y > 0.;
        let (mut col_term, mut norm_r) = (0.0, 0.0);
        let mut j = 0;
        while valid && j < lp.num_col_ as usize {
            let mut r = 0.0;
            for el in a.start_[j] as usize..a.start_[j + 1] as usize {
                r += a.value_[el] * y[a.index_[el] as usize];
            }
            j += 1;
            // A nonzero entry on an infinite bound leaves r^T x unbounded
            if r == 0. {
                continue;
            }
            let bound = if r > 0. { lp.col_upper_[j - 1] } else { lp.col_lower_[j - 1] };
            if !bound.is_finite() {
                valid = false;
            }
            col_term += r * bound;
            norm_r += r.abs();
        }
        if valid && row_term - col_term > tol * (norm_y + norm_r) {
            return true;
        }
    }
    false
}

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
    /// Whether this solver answers a question about another LP, and must not
    /// ask one itself
    pub solving_auxiliary_: bool,
    /// The best iteration when HiPO left the normal equations for the
    /// augmented system (-1 if it has not), and whether it has since started
    /// again from a new starting point
    augmented_from_violation_: f64,
    restarted_on_augmented_: bool,
}
impl<'a> Solver<'a> {
    pub fn new(lp: &'a HighsLp, h: &'a HighsOptions, model: Model, control: Control<'a>) -> Self {
        let mut o = Options {
            display: h.output_flag,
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
            solving_auxiliary_: false,
            augmented_from_violation_: -1.,
            restarted_on_augmented_: false,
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
        self.it_.reset_stagnation();
        self.info_.error = kOk;
        true
    }
    /// The normal equations square the conditioning of the Newton system,
    /// and near the optimum of some LPs no factorisation of them gives a
    /// usable direction, so HiPO stops short of the tolerances. The augmented
    /// system is better conditioned, so continue on it once FactorHighs has
    /// failed on the normal equations too. HiPO switches only once, and only
    /// without crossover: with it, HiGHS cleans up the point with simplex,
    /// which concludes, and the switch would only cost time.
    fn switch_to_augmented(&mut self) -> bool {
        if self.crossover_is_on()
            || self.ls_.kkt_.nla() != kHipoNormalEqString
            || self.ls_.solver_type() == kUpLookingType
            || self.model_.non_separable_qp()
        {
            return false;
        }
        let ls_ne = std::mem::replace(&mut self.ls_, LinearSolver::new(&self.options_));
        let nla = std::mem::replace(&mut self.options_.nla, kHipoAugmentedString.to_string());
        let status = {
            let LinearSolver { factor_, kkt_, .. } = &mut self.ls_;
            let Factor::Multifrontal(fh) = factor_ else {
                unreachable!()
            };
            let (model, options, info) = (&self.model_, &mut self.options_, &mut self.info_);
            fh.with_control(&self.control_, |f| f.setup(kkt_, model, options, info))
        };
        if status != 0 {
            // Keep the normal equations if the augmented system can't be
            // analysed
            self.ls_ = ls_ne;
            self.options_.nla = nla;
            self.info_.error = kOk;
            return false;
        }
        self.ls_.clear();
        self.it_.reset_stagnation();
        self.info_.error = kOk;
        self.augmented_from_violation_ = self.it_.best_violation;
        true
    }
    /// The augmented system continues from the best iterate of the normal
    /// equations, which they may have spoilt before they failed. On an LP
    /// whose optimal duals are unbounded, such as one with redundant equality
    /// rows, a bad direction can push the duals far along that set, where no
    /// factorisation gives a usable direction. If the augmented system stalls
    /// without improving on the iterate it was given, and that iterate is not
    /// acceptable, start it once more from a new starting point of its own.
    /// The best iterate is kept, so stopping later still returns the best
    /// seen. An iterate that improves on the one it was given only by rounding
    /// is no improvement: the augmented system has to at least halve its
    /// violation
    fn restart_on_augmented(&mut self) -> bool {
        if self.augmented_from_violation_ < 0.
            || self.restarted_on_augmented_
            || self.it_.best_violation <= 0.5 * self.augmented_from_violation_
        {
            return false;
        }
        self.restarted_on_augmented_ = true;
        self.ls_.clear();
        if self.starting_point() {
            return false;
        }
        self.it_.best_mu = 0.;
        self.update_indicators();
        self.it_.reset_stagnation();
        self.status_phase1 = kStatusNotSet;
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
            if self.control_.time_limit_reached() {
                return None;
            }
            // FactorHighs first, then the augmented system if the normal
            // equations lost the direction with every factorisation
            if !(self.switch_to_multifrontal() || self.switch_to_augmented()) {
                if self.info_.error == kErrorNan {
                    // Every linear solver lost the direction, which happens
                    // when the Newton system is close to singular. The best
                    // iterate is still good, so stop at it as when HiPO
                    // stagnates, instead of failing.
                    self.info_.error = kOk;
                    self.stop_at_best_iter(self.iter_ - 1);
                }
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
            // The target product can be so small that the step it asks for
            // passes the damped step to the boundary, which keeps every
            // component positive. Another component that blocks almost as
            // early then turns negative.
            ap = ((temp - x[i]) / dx[i]).max(gamma_f * max_p).min(max_p);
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
            ad = ((temp - z[i]) / dz[i]).max(gamma_f * max_d).min(max_d);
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

    fn set_status(&mut self, status: Status) {
        if self.status_phase1 == kStatusNotSet {
            self.status_phase1 = status;
        } else {
            self.status_phase2 = status;
        }
    }
    fn get_status(&self) -> Status {
        if self.status_phase2 != kStatusNotSet {
            self.status_phase2
        } else {
            self.status_phase1
        }
    }
    fn check_interrupt(&mut self) -> bool {
        let status = self.control_.interrupt_check(self.iter_);
        if status != 0 {
            self.set_status(status);
        }
        status != 0
    }
    fn error_or_interrupt(&self) -> bool {
        matches!(self.get_status(), kStatusTimeLimit | kStatusUserInterrupt)
            || self.info_.error != 0
    }
    fn crossover_is_on(&self) -> bool {
        self.options_.crossover == kHighsOnString && !self.model_.qp()
    }
    fn check_iterate(&mut self) -> bool {
        let p = &self.it_.point;
        if p.vectors().into_iter().any(is_nan_vector) {
            self.info_.error = kErrorNan;
            return true;
        }
        if p.vectors().into_iter().any(is_inf_vector) {
            self.info_.error = kErrorNan;
            return false;
        } // C++ shadows terminate in this branch.
        for i in 0..self.n_ {
            if (self.model_.has_lb(i) && (p.xl[i] < 0. || p.zl[i] < 0.))
                || (self.model_.has_ub(i) && (p.xu[i] < 0. || p.zu[i] < 0.))
            {
                self.info_.error = kErrorNegativeComponent;
                return true;
            }
        }
        false
    }
    fn check_bad_iter(&mut self) -> bool {
        let it = &mut self.it_;
        let stagnation = self.iter_ > 0 && it.stagnation(self.alpha_primal_, self.alpha_dual_);
        let large = it.best_mu > 0. && it.mu > it.best_mu * kDivergeTol;
        let infeasible = self.iter_ > 5
            && (it.pobj < -(it.dobj.abs() * kDivergeTol * kDivergeTol).max(1.)
                || it.dobj > (it.pobj.abs() * kDivergeTol * kDivergeTol).max(1.));
        if stagnation || large || infeasible {
            // An objective that diverges along a ray is evidence that the
            // other problem is infeasible. Along a ray the residuals of its
            // own side stay tiny next to the iterate, so an objective that
            // diverges because a bad step blew them up is no evidence.
            let p = &it.point;
            let norm_x = inf_norm(&p.x);
            let tol = self.options_.feasibility_tol;
            let primal_is_feasible = it.pinf <= tol.max(kRayResidualTol * norm_x);
            let norm_yz = inf_norm(&p.y).max(inf_norm(&p.zl).max(inf_norm(&p.zu)));
            let dual_is_feasible = it.dinf <= tol.max(kRayResidualTol * norm_yz);
            let pobj_is_larger = primal_is_feasible && it.pobj < -(it.dobj.abs() * kDivergeTol).max(1.);
            let mut dobj_is_larger = it.dobj > (it.pobj.abs() * kDivergeTol).max(1.);
            // A diverging dual objective proves nothing on its own: a broken
            // step can blow the whole dual iterate up so far that even its
            // residuals look small next to it. For an LP, claim infeasibility
            // only when the multipliers prove it; a QP has no such certificate
            // yet.
            if dobj_is_larger {
                dobj_is_larger = if self.model_.qp() {
                    dual_is_feasible
                } else {
                    self.certify_primal_infeasible()
                };
            }
            if pobj_is_larger {
                self.set_status(kStatusDualInfeasible);
                return true;
            }
            if dobj_is_larger {
                self.set_status(kStatusPrimalInfeasible);
                return true;
            }
            if stagnation {
                if self.switch_to_multifrontal() || self.switch_to_augmented() {
                    self.it_.reset_best(&mut self.model_, self.iter_);
                    return false;
                }
                if self.certify_primal_infeasible() {
                    self.set_status(kStatusPrimalInfeasible);
                } else if self.it_.only_direction_stagnated_ && !large && !infeasible {
                    // Nothing is left to switch to, and only the direction
                    // looked tiny, next to one that blew up: the step taken is
                    // fine, so go on from here rather than fall back to an
                    // earlier iterate
                    return false;
                } else {
                    self.stop_at_best_iter(self.iter_);
                    return self.status_phase1 != kStatusNoProgress || !self.restart_on_augmented();
                }
                return true;
            }
        }
        false
    }
    fn stop_at_best_iter(&mut self, iter: Int) {
        if self.status_phase1 == kStatusOptimal {
            debug_assert!(self.crossover_is_on());
            self.status_phase2 = kStatusNoProgress;
            self.it_.reset_best(&mut self.model_, iter);
        } else {
            // The last steps may have made the iterate worse, so judge and
            // return the best one. HiPO did not converge to it, so accept it
            // only within the tolerances, and otherwise leave it to IPX.
            self.it_.reset_best(&mut self.model_, iter);
            self.status_phase1 = if self.check_termination_kkt(true) {
                kStatusOptimal
            } else {
                kStatusNoProgress
            };
        }
    }
    /// Check the row multipliers y of the iterate as a Farkas certificate
    fn certify_primal_infeasible(&self) -> bool {
        if self.model_.qp() {
            return false;
        }
        let mut options = self.highs_options.clone();
        options.output_flag = false;
        options.set_log_options();
        let mut solution = Default::default();
        crate::ipm::ipx_wrapper::get_hipo_non_vertex_solution(&options, self, &mut solution);
        let solution: crate::lp_data::h_struct::HighsSolution = solution;
        solution.dual_valid && farkas_certifies(self.lp, &solution.row_dual, self.options_.feasibility_tol)
    }
    /// An LP that answers a question about this one, solved by HiPO without
    /// crossover. Only an optimal solution is returned
    fn solve_auxiliary(&mut self, lp: &HighsLp) -> Option<crate::lp_data::h_struct::HighsSolution> {
        let mut options = self.highs_options.clone();
        options.run_crossover = kHighsOffString.to_string();
        options.output_flag = false;
        options.set_log_options();
        let mut model = Model::default();
        if model.init(lp, &crate::model::highs_hessian::HighsHessian::default()) != 0 {
            return None;
        }
        let control = Control {
            timer_: self.control_.timer_,
            callback_: self.control_.callback_.as_deref_mut(),
            time_limit: Some(options.time_limit),
        };
        let mut solver = Solver::new(lp, &options, model, control);
        solver.solving_auxiliary_ = true;
        solver.solve();
        let (status, iter) = (solver.info_.status, solver.info_.ipm_iter);
        let mut solution = crate::lp_data::h_struct::HighsSolution::default();
        if status == kStatusOptimal {
            crate::ipm::ipx_wrapper::get_hipo_non_vertex_solution(&options, &solver, &mut solution);
        }
        drop(solver);
        self.info_.ipm_iter += iter;
        (status == kStatusOptimal && solution.value_valid).then_some(solution)
    }
    /// A ray is a direction d with c^T d < 0 along which every point keeps
    /// every bound the LP has, so a feasible LP is unbounded along it, and in
    /// any case has no dual feasible point. Directions that keep the bounds
    /// form a cone; minimise c^T d over it within the box |d_j| <= 1. The
    /// optimum is 0 unless the LP has a ray.
    fn certify_dual_infeasible(&mut self) -> bool {
        let lp = self.lp;
        if self.model_.qp() || self.solving_auxiliary_ {
            return false;
        }
        let mut ray = HighsLp::new();
        ray.num_col_ = lp.num_col_;
        ray.num_row_ = lp.num_row_;
        ray.sense_ = lp.sense_;
        ray.col_cost_ = lp.col_cost_.clone();
        ray.a_matrix_ = lp.a_matrix_.clone();
        ray.col_lower_ = lp.col_lower_.iter().map(|&l| if l.is_finite() { 0.0 } else { -1.0 }).collect();
        ray.col_upper_ = lp.col_upper_.iter().map(|&u| if u.is_finite() { 0.0 } else { 1.0 }).collect();
        ray.row_lower_ = lp.row_lower_.iter().map(|&l| if l.is_finite() { 0.0 } else { -kHighsInf }).collect();
        ray.row_upper_ = lp.row_upper_.iter().map(|&u| if u.is_finite() { 0.0 } else { kHighsInf }).collect();
        let Some(solution) = self.solve_auxiliary(&ray) else {
            return false;
        };
        // Check the direction itself: within the cone, and a decrease of the
        // objective clearly above the tolerance
        let tol = self.options_.feasibility_tol;
        let sense = ray.sense_ as i32 as f64;
        let (mut decrease, mut norm_c) = (0.0, 1.0);
        for j in 0..ray.num_col_ as usize {
            decrease -= sense * ray.col_cost_[j] * solution.col_value[j];
            norm_c = max_cpp(norm_c, ray.col_cost_[j].abs());
        }
        !(max_scaled_violation(&ray, &solution.col_value) > tol || decrease <= tol * norm_c)
    }
    /// The elastic LP lets each side of a row be violated at a cost of 1 a
    /// unit:
    ///   min sum_i (p_i + n_i)  s.t.  L <= Ax + p - n <= U,  l <= x <= u,
    /// with p, n >= 0. It is feasible and bounded, and at its optimum the row
    /// multipliers are a Farkas certificate of this LP when the least
    /// violation is positive. The certificate is checked on this LP.
    fn certify_primal_infeasible_elastic(&mut self) -> bool {
        let lp = self.lp;
        if self.model_.qp() || self.solving_auxiliary_ {
            return false;
        }
        let mut elastic = HighsLp::new();
        elastic.num_row_ = lp.num_row_;
        elastic.row_lower_ = lp.row_lower_.clone();
        elastic.row_upper_ = lp.row_upper_.clone();
        elastic.col_cost_ = vec![0.0; lp.num_col_ as usize];
        elastic.col_lower_ = lp.col_lower_.clone();
        elastic.col_upper_ = lp.col_upper_.clone();
        elastic.a_matrix_ = lp.a_matrix_.clone();
        elastic.a_matrix_.ensure_colwise();
        let a = &mut elastic.a_matrix_;
        for i in 0..lp.num_row_ as usize {
            for lower in [true, false] {
                let side = if lower { lp.row_lower_[i] } else { lp.row_upper_[i] };
                if !side.is_finite() {
                    continue;
                }
                // p raises the activity toward the lower side, n lowers it
                // toward the upper side. An equality row has both
                a.index_.push(i as _);
                a.value_.push(if lower { 1.0 } else { -1.0 });
                a.start_.push(a.index_.len() as _);
                elastic.col_cost_.push(1.0);
                elastic.col_lower_.push(0.0);
                elastic.col_upper_.push(kHighsInf);
            }
        }
        elastic.num_col_ = elastic.col_cost_.len() as _;
        elastic.a_matrix_.num_col_ = elastic.num_col_;
        match self.solve_auxiliary(&elastic) {
            Some(solution) if solution.dual_valid => {
                farkas_certifies(lp, &solution.row_dual, self.options_.feasibility_tol)
            }
            _ => false,
        }
    }
    fn check_termination_kkt(&self, strict: bool) -> bool {
        if self.model_.qp() {
            return false;
        }
        let mut status = HighsModelStatus::kOptimal;
        let mut options = self.highs_options.clone();
        options.output_flag = false;
        options.set_log_options();
        let mut solution = Default::default();
        crate::ipm::ipx_wrapper::get_hipo_non_vertex_solution(&options, self, &mut solution);
        let mut info = crate::lp_data::highs_info::HighsInfo::default();
        lp_no_basis_kkt_check(&mut status, &mut info, self.lp, &solution, &options, "During HiPO solve");
        // kktCheck keeps "optimal" for violations up to 100 times the
        // tolerances. A strict check allows none.
        let optimality_tolerance = if options.kkt_tolerance != kDefaultKktTolerance {
            options.kkt_tolerance
        } else {
            options.optimality_tolerance
        };
        let within_tolerances = info.num_relative_primal_infeasibilities == 0
            && info.num_relative_dual_infeasibilities == 0
            && info.num_relative_primal_residual_errors == 0
            && info.num_relative_dual_residual_errors == 0
            && info.primal_dual_objective_error <= optimality_tolerance;
        // kktCheck divides the residual of a row by the largest active bound
        // of the whole LP, so a row with small bounds can be violated by far
        // more than the tolerance. Hold every row to its own size as well.
        let feasibility_tolerance = if options.kkt_tolerance != kDefaultKktTolerance {
            options.kkt_tolerance
        } else {
            options.primal_feasibility_tolerance
        };
        let rows_feasible = max_scaled_violation(self.lp, &solution.col_value) <= feasibility_tolerance;
        status == HighsModelStatus::kOptimal && rows_feasible && (!strict || within_tolerances)
    }
    fn check_termination(&mut self) -> bool {
        let it = &self.it_;
        let o = &self.options_;
        if it.pinf < o.feasibility_tol && it.dinf < o.feasibility_tol && it.pdgap < o.optimality_tol
        {
            if self.crossover_is_on() {
                self.status_phase1 = kStatusOptimal;
                return it.infeas_after_dropping(&self.model_) < o.crossover_tol;
            }
            if self.model_.qp() || self.check_termination_kkt(false) {
                self.status_phase1 = kStatusOptimal;
                return true;
            }
        }
        false
    }
    fn prepare_iter(&mut self) -> bool {
        self.it_.save_best(
            &mut self.model_,
            self.options_.feasibility_tol,
            self.options_.optimality_tol,
            self.iter_,
        );
        // An iterate that passes the optimality check is the answer, even when
        // the step that reached it looks like stagnation. Judged the other way
        // round, HiPO stops as stagnated at an optimal iterate and falls back to
        // its best earlier one, which may fail the check
        if self.check_iterate()
            || self.check_termination()
            || self.check_bad_iter()
            || self.check_interrupt()
        {
            return true;
        }
        self.iter_ += 1;
        let p = &mut self.it_.point;
        self.model_.adjust_free_vars(&p.x, &mut p.xl, &mut p.xu);
        self.it_.delta = NewtonDir::new(self.m_, self.n_);
        self.ls_.clear();
        self.it_.data.append();
        self.it_.data.back().factorisation_used = self.ls_.solver_type();
        self.it_.compute_scaling(&self.model_);
        false
    }
    fn update_indicators(&mut self) {
        self.it_.residual1234(&self.model_);
        self.it_.compute_mu(&self.model_);
        self.it_.indicators(&self.model_);
    }
    fn run_ipm(&mut self) {
        self.info_.error = self.ls_.setup(
            &self.model_,
            &mut self.options_,
            &mut self.info_,
            &self.control_,
        );
        if self.info_.error != 0 {
            return;
        }
        self.it_.data.append();
        self.it_.data.back().factorisation_used = self.ls_.solver_type();
        if self.check_interrupt() {
            return;
        }
        let (flops, spops, nz) = self.ls_.effort();
        let mut ratio = (1. / 112.) * (flops + 100. * spops) / (2. * nz);
        if ratio.is_nan() {
            ratio = 0.;
        }
        let thresh = ratio / (1. + kRefineMaxIter as f64 / 2.) - 1.;
        self.info_.correctors = (thresh.floor() as Int).clamp(1, kMaxCorrectors);
        if self.starting_point() {
            return;
        }
        self.update_indicators();
        if self.check_interrupt() {
            return;
        }
        while self.iter_ < self.options_.max_iter {
            if self.prepare_iter() || self.check_interrupt() {
                break;
            }
            self.it_.data.back().sigma_aff = kSigmaAffine;
            self.it_.residual56(&self.model_, kSigmaAffine);
            let Some(delta) = self.solve_newton_system() else {
                break;
            };
            self.it_.delta = delta;
            if self.check_interrupt() || self.centrality_correctors() {
                break;
            }
            self.step_sizes();
            self.it_.make_step(self.alpha_primal_, self.alpha_dual_);
            self.update_indicators();
        }
    }
    pub fn get_interior_solution(&self) -> NewtonDir {
        let m = &self.model_;
        if !self.info_.ipx_used {
            return m.preprocessor_.undo(m, &self.it_.point);
        }
        let mut p = NewtonDir::new(m.m_orig_ as usize, m.n_orig_ as usize);
        p.slack.resize(m.m_orig_ as usize, 0.);
        self.ipx_lps_.get_interior_solution(
            &mut p.x,
            &mut p.xl,
            &mut p.xu,
            &mut p.slack,
            &mut p.y,
            &mut p.zl,
            &mut p.zu,
        );
        p
    }
    fn run_ipx(&mut self) {
        if self.check_interrupt() {
            return;
        }
        let o = &self.options_;
        let refine =
            self.status_phase1 == kStatusNoProgress && o.refine_with_ipx && !self.model_.qp();
        if !refine && !(self.status_phase1 == kStatusOptimal && self.crossover_is_on()) {
            return;
        }
        let feasibility_tol = self.options_.feasibility_tol;
        self.ipx_solve(refine, feasibility_tol);
        if !refine || self.status_phase1 != kStatusOptimal || self.crossover_is_on() {
            return;
        }
        // IPX accepts a residual up to its tolerance times 1 + the norm of
        // the bounds, so a row with small bounds can be violated by far more
        // than the tolerance. Without crossover IPX's point is the answer, so
        // if it fails a row, solve again from HiPO's point with the tolerance
        // made absolute, and claim nothing if that fails too
        if self.check_termination_kkt(false) {
            return;
        }
        let lp = self.lp;
        let mut norm_bounds = 0.0;
        for bounds in [&lp.col_lower_, &lp.col_upper_, &lp.row_lower_, &lp.row_upper_] {
            for &bound in bounds {
                if bound.is_finite() {
                    norm_bounds = max_cpp(norm_bounds, bound.abs());
                }
            }
        }
        self.info_.ipx_used = false;
        self.status_phase1 = kStatusNoProgress;
        self.ipx_solve(true, feasibility_tol / (1.0 + norm_bounds));
        if self.status_phase1 == kStatusOptimal && !self.check_termination_kkt(false) {
            self.status_phase1 = kStatusImprecise;
        }
    }
    fn ipx_solve(&mut self, refine: bool, feasibility_tol: f64) {
        let o = &self.options_;
        let param = Parameters {
            display: o.display as Int,
            highs_logging: true,
            log_options: self.highs_options.log_options.clone(),
            dualize: 0,
            run_crossover: match o.crossover.as_str() {
                kHighsOnString => 1,
                kHighsOffString => 0,
                _ => -1,
            },
            ipm_feasibility_tol: feasibility_tol,
            ipm_optimality_tol: o.optimality_tol,
            start_crossover_tol: o.crossover_tol,
            time_limit: o.time_limit,
            timeless_log: o.timeless_log,
            ipm_maxiter: o.max_iter - self.iter_,
            ..Default::default()
        };
        self.ipx_lps_.set_parameters(param);
        if Model::load_into_ipx(self.lp, &mut self.ipx_lps_) != 0 {
            return;
        }
        let p = self.get_interior_solution();
        if self
            .ipx_lps_
            .load_ipm_starting_point(&p.x, &p.xl, &p.xu, &p.slack, &p.y, &p.zl, &p.zu)
            != 0
        {
            return;
        }
        if let Some(callback) = self.control_.callback_.as_deref_mut() {
            self.ipx_lps_.with_callback(callback, LpSolver::solve);
        } else {
            self.ipx_lps_.solve();
        }
        self.info_.ipx_info = self.ipx_lps_.get_info();
        let usable = |s| s != IPX_STATUS_not_run && s != IPX_STATUS_failed;
        let (status_ipm, status_crossover) = (self.info_.ipx_info.status_ipm, self.info_.ipx_info.status_crossover);
        if usable(status_ipm) && self.ipx_claim_stands() {
            self.info_.ipx_used = true;
            let status = IpxToHipoStatus(status_ipm);
            if refine {
                self.status_phase1 = status;
            } else {
                self.status_phase2 = status;
            }
            if usable(status_crossover) {
                self.status_phase2 = IpxToHipoStatus(status_crossover);
            }
        } else if !refine
            && self.status_phase1 == kStatusOptimal
            && self.status_phase2 == kStatusNotSet
            && !self.check_termination_kkt(false)
        {
            // HiPO's point is the answer, but it only met the scaled measures
            // that start crossover, so hold it to the check it meets without
            // crossover
            self.status_phase1 = kStatusImprecise;
        }
    }
    /// IPX's dual iterate can diverge as HiPO's can, here from HiPO's own
    /// primal-dual feasible point, and IPX then calls a feasible LP primal
    /// infeasible. As for HiPO, that claim stands only when the row
    /// multipliers, here IPX's, certify it on the LP. Otherwise IPX's answer
    /// is left out, as when IPX fails
    fn ipx_claim_stands(&mut self) -> bool {
        if self.info_.ipx_info.status_ipm != IPX_STATUS_primal_infeas {
            return true;
        }
        self.info_.ipx_used = true;
        let certified = self.certify_primal_infeasible();
        self.info_.ipx_used = false;
        certified
    }
    pub fn solve(&mut self) {
        if !self.model_.ready_ {
            self.info_.error = kErrorModel;
        } else if !HighsTaskExecutor::is_running() {
            self.info_.error = kErrorScheduler;
        } else if self.check_interrupt() {
        } else if self.model_.empty_row_violation_ > self.options_.feasibility_tol {
            self.set_status(kStatusPrimalInfeasible);
        } else {
            self.run_ipm();
            if !self.error_or_interrupt() {
                self.run_ipx();
            }
            if !self.error_or_interrupt() {
                // Neither HiPO nor IPX concluded. An LP that is unbounded, or
                // infeasible by little, is a common cause, so look for a
                // certificate of either. With crossover on, HiGHS cleans up
                // the point with simplex, which concludes
                if self.get_status() == kStatusNoProgress && !self.crossover_is_on() {
                    if self.certify_dual_infeasible() {
                        self.status_phase1 = kStatusDualInfeasible;
                        self.status_phase2 = kStatusNotSet;
                    } else if self.certify_primal_infeasible_elastic() {
                        self.status_phase1 = kStatusPrimalInfeasible;
                        self.status_phase2 = kStatusNotSet;
                    }
                }
                self.it_.final_residuals(&self.model_, &mut self.info_);
            }
        }
        self.info_.ipm_iter = self.iter_;
        self.info_.status = self.get_status();
        if self.info_.error != 0 {
            if matches!(self.info_.error, kErrorAnalyse | kErrorFactorise)
                && self.control_.time_limit_reached()
            {
                self.info_.error = kOk;
                self.info_.status = kStatusTimeLimit;
            } else {
                self.info_.status = kStatusError;
            }
        }
        if self.info_.status == kStatusNotSet {
            self.info_.status = kStatusMaxIter;
        }
    }
}
