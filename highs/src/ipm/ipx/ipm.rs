//! Port of `highs/ipm/ipx/ipm.cc`, `highs/ipm/ipx/ipm.h`.

use super::{
    control::Control,
    ipx_internal::*,
    ipx_status::*,
    iterate::{Iterate, State},
    kkt_solver::KKTSolver,
    sparse_matrix::{dot_column, multiply_add, scatter_column},
    utils::{infnorm, twonorm},
};

struct Step {
    x: Vector,
    xl: Vector,
    xu: Vector,
    y: Vector,
    zl: Vector,
    zu: Vector,
}
impl Step {
    fn new(pt: &Iterate) -> Self {
        let m = pt.model().rows() as usize;
        let size = m + pt.model().cols() as usize;
        Self {
            x: vec![0.; size],
            xl: vec![0.; size],
            xu: vec![0.; size],
            y: vec![0.; m],
            zl: vec![0.; size],
            zu: vec![0.; size],
        }
    }
    fn update(&self, pt: &mut Iterate, p: f64, d: f64) {
        pt.update(
            p,
            Some(&self.x),
            Some(&self.xl),
            Some(&self.xu),
            d,
            Some(&self.y),
            Some(&self.zl),
            Some(&self.zu),
        );
    }
}

pub struct IPM<'a> {
    pub control: &'a Control,
    pub best_complementarity: f64,
}
pub fn check_error(info: &mut Info) {
    match info.errflag {
        IPX_ERROR_user_interrupt => {
            info.errflag = 0;
            info.status_ipm = IPX_STATUS_user_interrupt;
        }
        IPX_ERROR_time_interrupt => {
            info.errflag = 0;
            info.status_ipm = IPX_STATUS_time_limit;
        }
        0 => {}
        _ => info.status_ipm = IPX_STATUS_failed,
    }
}
impl IPM<'_> {
    pub fn starting_point(&mut self, kkt: &mut dyn KKTSolver, pt: &mut Iterate, info: &mut Info) {
        let model = pt.model();
        let (lb, ub, c, ai) = (model.lb(), model.ub(), model.c(), model.ai());
        let Step {
            mut x,
            mut xl,
            mut xu,
            mut y,
            mut zl,
            mut zu,
        } = Step::new(pt);
        kkt.factorize(None, info);
        if info.errflag != 0 {
            return check_error(info);
        }
        let mut rb = model.b().clone();
        for j in 0..x.len() {
            x[j] = 0_f64.max(lb[j]).min(ub[j]);
            if x[j] != 0. {
                scatter_column(ai, j as Int, -x[j], &mut rb);
            }
        }
        kkt.solve(&zl, &rb, 0.1 * infnorm(&rb), &mut xl, &mut y, info);
        if info.errflag != 0 {
            return check_error(info);
        }
        let mut infeas = 0_f64;
        for j in 0..x.len() {
            x[j] += xl[j];
            xl[j] = x[j] - lb[j];
            xu[j] = ub[j] - x[j];
            infeas = infeas.max(-xl[j]).max(-xu[j]);
        }
        let shift = 1. + 1.5 * infeas;
        for j in 0..x.len() {
            xl[j] += shift;
            xu[j] += shift;
        }
        let cnorm = twonorm(c);
        if cnorm == 0. {
            for j in 0..x.len() {
                if lb[j].is_finite() {
                    zl[j] = 1.;
                }
                if ub[j].is_finite() {
                    zu[j] = 1.;
                }
            }
        } else {
            rb.fill(0.);
            kkt.solve(c, &rb, 0.1 * infnorm(c), &mut zl, &mut y, info);
            if info.errflag != 0 {
                return check_error(info);
            }
            zl.copy_from_slice(c);
            multiply_add(ai, &y, -1., &mut zl, b'T');
            if twonorm(&zl) < 0.05 * cnorm {
                for j in 0..x.len() {
                    zl[j] += 0.05 * c[j];
                }
                for v in &mut y {
                    *v *= 1. - 0.05;
                }
            }
            let mut infeas = 0_f64;
            for j in 0..x.len() {
                let v = zl[j];
                (zl[j], zu[j]) = match (lb[j].is_finite(), ub[j].is_finite()) {
                    (true, true) => (0.5 * v, -0.5 * v),
                    (true, false) => (v, 0.),
                    (false, true) => (0., -v),
                    _ => (0., 0.),
                };
                infeas = infeas.max(-zl[j]).max(-zu[j]);
            }
            let shift = 1. + 1.5 * infeas;
            for j in 0..x.len() {
                if lb[j].is_finite() {
                    zl[j] += shift;
                }
                if ub[j].is_finite() {
                    zu[j] += shift;
                }
            }
        }
        let (mut xs, mut zs, mut mu) = (1., 1., 1.);
        for j in 0..x.len() {
            for (bound, x, z) in [(lb[j], xl[j], zl[j]), (ub[j], xu[j], zu[j])] {
                if bound.is_finite() {
                    xs += x;
                    zs += z;
                    mu += x * z;
                }
            }
        }
        let (sx, sz) = (0.5 * mu / zs, 0.5 * mu / xs);
        for j in 0..x.len() {
            xl[j] += sx;
            xu[j] += sx;
            if lb[j].is_finite() {
                zl[j] += sz;
            }
            if ub[j].is_finite() {
                zu[j] += sz;
            }
        }
        pt.initialize(&x, &xl, &xu, &y, &zl, &zu);
        self.best_complementarity = pt.complementarity();
        info.status_ipm = IPX_STATUS_not_run;
    }
    pub fn driver(
        &mut self,
        kkt: &mut dyn KKTSolver,
        pt: &mut Iterate,
        info: &mut Info,
        maxiter: Int,
    ) {
        let mut step = Step::new(pt);
        let mut bad = 0;
        let c = self.control;
        let initial_iter = info.iter;
        loop {
            if pt.term_crit_reached() {
                info.status_ipm = IPX_STATUS_optimal;
                break;
            }
            if bad >= 5
                || (self.best_complementarity > 0.
                    && pt.complementarity() > 1e6 * self.best_complementarity)
            {
                let model = pt.model();
                let dual = model.dualized();
                let p = pt.pobjective_after_postproc();
                let d = pt.dobjective_after_postproc();
                info.status_ipm = if pt.presidual()
                    > pt.feasibility_tol() * (1. + model.norm_bounds())
                    && d > (10. * p.abs()).max(1.)
                {
                    if dual {
                        IPX_STATUS_dual_infeas
                    } else {
                        IPX_STATUS_primal_infeas
                    }
                } else if pt.dresidual() > pt.feasibility_tol() * (1. + model.norm_c())
                    && p < -(10. * d.abs()).max(1.)
                {
                    if dual {
                        IPX_STATUS_primal_infeas
                    } else {
                        IPX_STATUS_dual_infeas
                    }
                } else {
                    IPX_STATUS_no_progress
                };
                break;
            }
            if info.iter >= maxiter {
                info.status_ipm = IPX_STATUS_iter_limit;
                break;
            }
            info.errflag = c.interrupt_check(info.iter);
            if info.errflag != 0 {
                break;
            }
            kkt.factorize(Some(pt), info);
            if info.errflag != 0 {
                break;
            }
            self.solve_newton_system(kkt, pt, info, &mut step, Direction::Predictor);
            if info.errflag != 0 {
                break;
            }
            let (p, d) = step_sizes(pt, &step, None, true);
            let ratio = trial_mu(pt, &step, p, d) / pt.mu();
            let sigma = ratio * ratio * ratio;
            self.solve_newton_system(
                kkt,
                pt,
                info,
                &mut step,
                Direction::Corrector(sigma * pt.mu()),
            );
            if info.errflag != 0 {
                break;
            }
            let (p, d) = step_sizes(pt, &step, None, false);
            let (pr, dr, gap) = (pt.presidual(), pt.dresidual(), pt.complementarity());
            let obj_gap = (pt.pobjective_after_postproc() - pt.dobjective_after_postproc()).abs();
            step.update(pt, p, d);
            let tol = pt.feasibility_tol();
            let stalled_p = p >= 0.9
                && pt.presidual() > 0.9 * pr
                && pt.presidual() > tol * (1. + pt.model().norm_bounds());
            let stalled_d = d >= 0.9
                && pt.dresidual() > 0.9 * dr
                && pt.dresidual() > tol * (1. + pt.model().norm_c());
            let stalled_gap = p.min(d) >= 0.9 && pt.complementarity() > 0.9 * gap;
            // A feasible iterate that is not yet optimal goes on only to close
            // the objective gap, and that gap can stay when complementarity is
            // already zero, from a dual residual within the tolerance that the
            // Newton steps do not reduce. If a long step does not reduce the
            // gap, the iterate has stagnated, though no residual above the
            // tolerance counts it, and it would repeat until the time limit.
            let stalled_obj_gap = p.max(d) >= 0.9
                && pt.feasible()
                && !pt.optimal()
                && (pt.pobjective_after_postproc() - pt.dobjective_after_postproc()).abs() > 0.9 * obj_gap;
            if p.min(d) < 0.05 || stalled_p || stalled_d || stalled_gap || stalled_obj_gap {
                bad += 1;
            } else {
                bad = 0;
            }
            self.best_complementarity = self.best_complementarity.min(pt.complementarity());
            info.iter += 1;
        }
        check_error(info);
        if c.run_centring() != 0
            && info.status_ipm == IPX_STATUS_optimal
            && info.centring_tried == 0
        {
            let frozen = pt.mu();
            let mut prev = centrality(pt, None, frozen);
            for _ in 0..c.max_centring_steps() {
                if prev.0 < c.centring_ratio_tolerance() {
                    break;
                }
                // After a basis switch the iterate can already be optimal, so
                // no predictor step has prepared this KKT solver yet.
                if info.iter == initial_iter {
                    kkt.factorize(Some(pt), info);
                    if info.errflag != 0 {
                        return check_error(info);
                    }
                }
                // As in C++ IPM::Centring, an error in the Newton solve (such
                // as the CR iteration limit of the diagonal KKT solver) does
                // not stop centring: the step is evaluated as it is, and
                // StartingBasis clears errflag afterwards.
                self.solve_newton_system(kkt, pt, info, &mut step, Direction::Centring(frozen));
                let (p, d) = step_sizes(pt, &step, Some(c.centring_alpha_scaling()), false);
                let trial = centrality(pt, Some((&step, p, d)), trial_mu(pt, &step, p, d));
                if !(trial.0 < c.centring_ratio_reduction() * prev.0 || trial.1 < prev.1) {
                    break;
                }
                step.update(pt, p, d);
                info.iter += 1;
                prev = centrality(pt, None, pt.mu());
            }
            info.centring_success = (prev.0 < c.centring_ratio_tolerance()) as Int;
            info.centring_tried = 1;
        }
    }
    fn solve_newton_system(
        &self,
        kkt: &mut dyn KKTSolver,
        pt: &Iterate,
        info: &mut Info,
        s: &mut Step,
        dir: Direction,
    ) {
        let (xl, xu, zl, zu) = (pt.xl(), pt.xu(), pt.zl(), pt.zu());
        let mut sl = vec![0.; xl.len()];
        let mut su = vec![0.; xl.len()];
        let mut rhs = vec![0.; xl.len()];
        let target = |x: f64, z: f64, dx: f64, dz: f64| match dir {
            Direction::Predictor => -x * z,
            Direction::Corrector(mu) => -x * z + mu - dx * dz,
            Direction::Centring(mu) => -x * z + mu,
        };
        for j in 0..rhs.len() {
            rhs[j] = -pt.rc()[j];
            if pt.has_barrier_lb(j as Int) {
                sl[j] = target(xl[j], zl[j], s.xl[j], s.zl[j]);
                rhs[j] += (sl[j] + zl[j] * pt.rl()[j]) / xl[j];
            }
            if pt.has_barrier_ub(j as Int) {
                su[j] = target(xu[j], zu[j], s.xu[j], s.zu[j]);
                rhs[j] -= (su[j] - zu[j] * pt.ru()[j]) / xu[j];
            }
            if pt.state_of(j as Int) == State::fixed {
                rhs[j] = 0.;
            }
        }
        kkt.solve(
            &rhs,
            pt.rb(),
            self.control.kkt_tol() * pt.mu().sqrt(),
            &mut s.x,
            &mut s.y,
            info,
        );
        if info.errflag != 0 {
            return;
        }
        for v in &mut s.y {
            *v = -*v;
        }
        for j in 0..rhs.len() {
            if pt.state_of(j as Int) != State::barrier {
                s.xl[j] = 0.;
                s.xu[j] = 0.;
                s.zl[j] = 0.;
                s.zu[j] = 0.;
                continue;
            }
            s.xl[j] = s.x[j] - pt.rl()[j];
            s.zl[j] = (sl[j] - zl[j] * s.xl[j]) / xl[j];
            s.xu[j] = pt.ru()[j] - s.x[j];
            s.zu[j] = (su[j] - zu[j] * s.xu[j]) / xu[j];
            let atdy = dot_column(pt.model().ai(), j as Int, &s.y);
            if xl[j].is_finite() && (!xu[j].is_finite() || zl[j] * xu[j] >= zu[j] * xl[j]) {
                s.zl[j] = pt.rc()[j] + s.zu[j] - atdy;
            } else {
                s.zu[j] = -pt.rc()[j] + s.zl[j] + atdy;
            }
        }
    }
}
enum Direction {
    Predictor,
    Corrector(f64),
    Centring(f64),
}

fn step_to_boundary(x: &[f64], dx: &[f64]) -> (f64, Int) {
    let mut alpha = 1.;
    let mut block = -1;
    for i in 0..x.len() {
        if x[i] + alpha * dx[i] < 0. {
            alpha = -(x[i] * (1. - f64::EPSILON)) / dx[i];
            block = i as Int;
        }
    }
    (alpha, block)
}
fn trial_mu(pt: &Iterate, s: &Step, p: f64, d: f64) -> f64 {
    let mut mu = 0.;
    let mut count = 0;
    for j in 0..s.x.len() {
        if pt.has_barrier_lb(j as Int) {
            mu += (pt.xl()[j] + p * s.xl[j]) * (pt.zl()[j] + d * s.zl[j]);
            count += 1;
        }
        if pt.has_barrier_ub(j as Int) {
            mu += (pt.xu()[j] + p * s.xu[j]) * (pt.zu()[j] + d * s.zu[j]);
            count += 1;
        }
    }
    mu / count as f64
}
fn centrality(pt: &Iterate, trial: Option<(&Step, f64, f64)>, mu: f64) -> (f64, Int) {
    let (mut lo, mut hi, mut bad) = (f64::INFINITY, 0_f64, 0);
    for lower in [true, false] {
        for j in 0..pt.x().len() {
            let (mut x, mut z) = if lower {
                if !pt.has_barrier_lb(j as Int) {
                    continue;
                }
                (pt.xl()[j], pt.zl()[j])
            } else {
                if !pt.has_barrier_ub(j as Int) {
                    continue;
                }
                (pt.xu()[j], pt.zu()[j])
            };
            if let Some((s, p, d)) = trial {
                x += p * if lower { s.xl[j] } else { s.xu[j] };
                z += d * if lower { s.zl[j] } else { s.zu[j] };
            }
            let prod = x * z;
            if prod < 0.1 * mu || prod > mu / 0.1 {
                bad += 1;
            }
            lo = lo.min(prod);
            hi = hi.max(prod);
        }
    }
    (hi.max(mu) / lo.min(mu), bad)
}
fn step_sizes(pt: &Iterate, s: &Step, centring: Option<f64>, affine: bool) -> (f64, f64) {
    let xl = step_to_boundary(pt.xl(), &s.xl);
    let xu = step_to_boundary(pt.xu(), &s.xu);
    let zl = step_to_boundary(pt.zl(), &s.zl);
    let zu = step_to_boundary(pt.zu(), &s.zu);
    let p = xl.0.min(xu.0);
    let d = zl.0.min(zu.0);
    if affine {
        return (p, d);
    }
    let mu = trial_mu(pt, s, p, d) / (1. / (1. - 0.9));
    let mut ap = 1.;
    let mut ad = 1.;
    if p < 1. {
        let (i, x, dx, z, dz) = if xl.0 <= xu.0 {
            (xl.1 as usize, pt.xl(), &s.xl, pt.zl(), &s.zl)
        } else {
            (xu.1 as usize, pt.xu(), &s.xu, pt.zu(), &s.zu)
        };
        let buffer = mu / (z[i] + d * dz[i]);
        ap = ((x[i] - buffer) / -dx[i]).max(0.9 * p).min(1.);
    }
    if d < 1. {
        let (i, x, dx, z, dz) = if zl.0 <= zu.0 {
            (zl.1 as usize, pt.xl(), &s.xl, pt.zl(), &s.zl)
        } else {
            (zu.1 as usize, pt.xu(), &s.xu, pt.zu(), &s.zu)
        };
        let buffer = mu / (x[i] + p * dx[i]);
        ad = ((z[i] - buffer) / -dz[i]).max(0.9 * d).min(1.);
    }
    if let Some(scale) = centring {
        (ap * scale, ad * scale)
    } else {
        (ap.min(1. - 1e-6), ad.min(1. - 1e-6))
    }
}
