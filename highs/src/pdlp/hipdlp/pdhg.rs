//! Port of `highs/pdlp/hipdlp/pdhg.cc`, `highs/pdlp/hipdlp/pdhg.hpp`.
use super::{linalg::*, scaling::Scaling};
use crate::lp_data::{
    h_const::*, h_struct::HighsSolution, highs_callback::HighsCallback, highs_lp::HighsLp,
    highs_options::HighsOptions,
};
use crate::util::{highs_int::HighsInt, highs_timer::HighsTimer, std_algo};

#[derive(Clone, Copy, PartialEq)]
enum Constraint {
    Eq,
    Leq,
    Geq,
    Bound,
    Free,
}
use Constraint::*;

pub struct PDLPSolver {
    lp: HighsLp,
    kind: Vec<Constraint>,
    idx: Vec<HighsInt>,
    num_eq: usize,
    scale: Scaling,
    cost_norm: f64,
    rhs_norm: f64,
    x: Vec<f64>,
    y: Vec<f64>,
    x_next: Vec<f64>,
    y_next: Vec<f64>,
    x_anchor: Vec<f64>,
    y_anchor: Vec<f64>,
    reflected_x: Vec<f64>,
    reflected_y: Vec<f64>,
    ax: Vec<f64>,
    aty: Vec<f64>,
    slack: Vec<f64>,
    primal_step: f64,
    dual_step: f64,
    eta: f64,
    omega: f64,
    weight: f64,
    best_weight: f64,
    error_sum: f64,
    last_error: f64,
    best_gap: f64,
    pub iter: HighsInt,
}

impl PDLPSolver {
    pub fn preprocess_lp(orig: &HighsLp, o: &HighsOptions) -> Self {
        let sense = orig.sense_ as i32 as f64;
        let mut lp = HighsLp::default();
        lp.offset_ = orig.offset_ * sense;
        lp.col_cost_ = orig.col_cost_.iter().map(|v| v * sense).collect();
        lp.col_lower_ = orig.col_lower_.clone();
        lp.col_upper_ = orig.col_upper_.clone();
        let mut kind = vec![Free; orig.num_row_ as usize];
        let mut idx = vec![-1; kind.len()];
        for i in 0..kind.len() {
            let (l, u) = (orig.row_lower_[i], orig.row_upper_[i]);
            kind[i] = match (l > -kHighsInf, u < kHighsInf) {
                (true, true) if l == u => Eq,
                (true, true) => Bound,
                (true, false) => Geq,
                (false, true) => Leq,
                _ => Free,
            };
            if kind[i] == Bound {
                lp.col_cost_.push(0.);
                lp.col_lower_.push(l);
                lp.col_upper_.push(u);
            }
            if matches!(kind[i], Eq | Bound) {
                idx[i] = lp.row_lower_.len() as HighsInt;
                let rhs = if kind[i] == Eq { l } else { 0. };
                lp.row_lower_.push(rhs);
                lp.row_upper_.push(rhs);
            }
        }
        let num_eq = lp.row_lower_.len();
        for i in 0..kind.len() {
            if matches!(kind[i], Geq | Leq) {
                idx[i] = lp.row_lower_.len() as HighsInt;
                lp.row_lower_.push(if kind[i] == Leq {
                    -orig.row_upper_[i]
                } else {
                    orig.row_lower_[i]
                });
                lp.row_upper_.push(kHighsInf);
            }
        }
        lp.num_col_ = lp.col_cost_.len() as HighsInt;
        lp.num_row_ = lp.row_lower_.len() as HighsInt;
        let a = orig.a_matrix_.get_colwise();
        let b = &mut lp.a_matrix_;
        b.num_col_ = lp.num_col_;
        b.num_row_ = lp.num_row_;
        b.format_ = MatrixFormat::kColwise;
        b.start_ = vec![0];
        for j in 0..orig.num_col_ as usize {
            let mut entries = Vec::new();
            for k in a.start_[j] as usize..a.start_[j + 1] as usize {
                let i = a.index_[k] as usize;
                if kind[i] != Free {
                    entries.push((
                        idx[i],
                        if kind[i] == Leq {
                            -a.value_[k]
                        } else {
                            a.value_[k]
                        },
                    ));
                }
            }
            std_algo::sort(&mut entries);
            for (i, v) in entries {
                b.index_.push(i);
                b.value_.push(v);
            }
            b.start_.push(b.index_.len() as HighsInt);
        }
        for i in 0..kind.len() {
            if kind[i] == Bound {
                b.index_.push(idx[i]);
                b.value_.push(-1.);
                b.start_.push(b.index_.len() as HighsInt);
            }
        }
        let cost_norm = norm2(&lp.col_cost_);
        let rhs_norm = norm2(&lp.row_lower_);
        let scale = Scaling::scale_problem(&mut lp, o);
        let omega = (cost_norm + 1.) / (rhs_norm + 1.);
        let eta = 0.998 / Self::power_method(&lp).sqrt();
        let mut x = vec![0f64; lp.num_col_ as usize];
        let y = vec![0.; lp.num_row_ as usize];
        for j in 0..x.len() {
            x[j] = x[j].min(lp.col_upper_[j]).max(lp.col_lower_[j]);
        }
        let mut aty = Vec::new();
        lp.a_matrix_.product_transpose(&mut aty, &y);
        Self {
            lp,
            kind,
            idx,
            num_eq,
            scale,
            cost_norm,
            rhs_norm,
            x_next: x.clone(),
            y_next: y.clone(),
            x_anchor: x.clone(),
            y_anchor: y.clone(),
            reflected_x: x.clone(),
            reflected_y: y.clone(),
            slack: vec![0.; x.len()],
            x,
            y,
            ax: Vec::new(),
            aty,
            primal_step: eta / omega,
            dual_step: eta * omega,
            eta,
            omega,
            weight: omega,
            best_weight: omega,
            error_sum: 0.,
            last_error: 0.,
            best_gap: kHighsInf,
            iter: 0,
        }
    }

    fn power_method(lp: &HighsLp) -> f64 {
        if lp.num_col_ == 0 || lp.num_row_ == 0 {
            return 1.;
        }
        // The CPU AAT method overwrites the random initial vector with ones.
        let mut x = vec![1.; lp.num_row_ as usize];
        let mut y = Vec::new();
        let a = &lp.a_matrix_;
        for _ in 0..20 {
            a.product_transpose(&mut y, &x);
            a.product(&mut x, &y);
            let norm = norm2(&x);
            for v in &mut x {
                *v /= norm;
            }
            a.product_transpose(&mut y, &x);
        }
        dot(&y, &y)
    }

    fn perform_halpern_pdhg_step(&mut self, k: i32, major: bool) {
        let w = k as f64 / (k as f64 + 1.);
        let lp = &self.lp;
        for j in 0..self.x.len() {
            let temp = self.x[j] - self.primal_step * (lp.col_cost_[j] - self.aty[j]);
            let proj = temp.min(lp.col_upper_[j]).max(lp.col_lower_[j]);
            if major {
                self.x_next[j] = proj;
                self.slack[j] = (proj - temp) / self.primal_step;
            }
            self.reflected_x[j] = 2. * proj - self.x[j];
        }
        lp.a_matrix_.product(&mut self.ax, &self.reflected_x);
        for i in 0..self.y.len() {
            let temp = self.y[i] / self.dual_step - self.ax[i];
            let proj = temp.min(-lp.row_lower_[i]).max(-lp.row_upper_[i]);
            let dual = (temp - proj) * self.dual_step;
            if major {
                self.y_next[i] = dual;
            }
            self.reflected_y[i] = 2. * dual - self.y[i];
        }
        for (current, reflected, anchor) in [
            (&mut self.x, &self.reflected_x, &self.x_anchor),
            (&mut self.y, &self.reflected_y, &self.y_anchor),
        ] {
            for i in 0..current.len() {
                let blended = reflected[i] + 0. * current[i];
                current[i] = w * blended + (1. - w) * anchor[i];
            }
        }
        lp.a_matrix_.product_transpose(&mut self.aty, &self.y);
    }

    fn compute_fixed_point_error(&self) -> f64 {
        let dx = subtract(&self.x_next, &self.reflected_x);
        let dy = subtract(&self.y_next, &self.reflected_y);
        let mut atdy = Vec::new();
        self.lp.a_matrix_.product_transpose(&mut atdy, &dy);
        let movement = dot(&dx, &dx) * self.omega + dot(&dy, &dy) / self.omega;
        (movement + 2. * self.eta * dot(&dx, &atdy)).max(0.).sqrt()
    }

    fn check_convergence(&mut self, o: &HighsOptions) -> (bool, f64, f64) {
        let lp = &self.lp;
        let mut pr = Vec::new();
        let mut dr = Vec::new();
        lp.a_matrix_.product(&mut pr, &self.x_next);
        lp.a_matrix_.product_transpose(&mut dr, &self.y_next);
        let mut primal = lp.offset_;
        let mut dual = lp.offset_;
        for i in 0..pr.len() {
            pr[i] -= lp.row_lower_[i];
            if i >= self.num_eq {
                pr[i] = pr[i].min(0.);
            }
            pr[i] *= self.scale.row[i];
            dual += lp.row_lower_[i] * self.y_next[i];
        }
        for j in 0..dr.len() {
            let r = lp.col_cost_[j] - dr[j];
            if self.iter == 0 {
                self.slack[j] = match (lp.col_lower_[j] > -kHighsInf, lp.col_upper_[j] < kHighsInf)
                {
                    (true, true) => r,
                    (true, false) => r.max(0.),
                    (false, true) => r.min(0.),
                    _ => 0.,
                };
            }
            let s = self.slack[j];
            dr[j] = (r - s.max(0.) + (-s).max(0.)) * self.scale.col[j];
            primal += lp.col_cost_[j] * self.x_next[j];
            if lp.col_lower_[j] > -kHighsInf {
                dual += lp.col_lower_[j] * s.max(0.);
            }
        }
        for j in 0..dr.len() {
            if lp.col_upper_[j] < kHighsInf {
                dual -= lp.col_upper_[j] * (-self.slack[j]).max(0.);
            }
        }
        let gap = (primal - dual).abs() / (1. + primal.abs() + dual.abs());
        let p = norm2(&pr);
        let d = norm2(&dr);
        let tol = |v| {
            if o.kkt_tolerance != kDefaultKktTolerance {
                o.kkt_tolerance
            } else {
                v
            }
        };
        (
            p < tol(o.primal_feasibility_tolerance) * (1. + self.rhs_norm)
                && d < tol(o.dual_feasibility_tolerance) * (1. + self.cost_norm)
                && gap < tol(o.pdlp_optimality_tolerance),
            p,
            d,
        )
    }

    fn update_primal_weight_at_restart(&mut self, p: f64, d: f64) {
        let pd = norm2(&subtract(&self.x_next, &self.x_anchor));
        let dd = norm2(&subtract(&self.y_next, &self.y_anchor));
        let rp = p / (1. + self.rhs_norm);
        let rd = d / (1. + self.cost_norm);
        let ratio = if rp > 0. { rd / rp } else { 1e300 };
        if pd > 1e-16 && dd > 1e-16 && pd < 1e12 && dd < 1e12 && ratio > 1e-8 && ratio < 1e8 {
            let error = dd.ln() - pd.ln() - self.weight.ln();
            self.error_sum = 0.3 * self.error_sum + error;
            self.weight *=
                (0.99 * error + 0.01 * self.error_sum + 0. * (error - self.last_error)).exp();
            self.last_error = error;
        } else {
            self.weight = self.best_weight;
            self.error_sum = 0.;
            self.last_error = 0.;
        }
        let gap = if rp > 0. && rd > 0. {
            ratio.log10().abs()
        } else {
            self.best_gap
        };
        if gap < self.best_gap {
            self.best_gap = gap;
            self.best_weight = self.weight;
        }
        let eta = (self.primal_step * self.dual_step).sqrt();
        self.primal_step = eta / self.weight;
        self.dual_step = eta * self.weight;
        self.omega = (self.weight * self.weight).sqrt();
    }

    pub fn solve(
        &mut self,
        o: &HighsOptions,
        timer: &HighsTimer,
        cb: &mut HighsCallback,
    ) -> HighsModelStatus {
        use HighsModelStatus::*;
        if self.check_convergence(o).0 {
            return kOptimal;
        }
        let mut restart = false;
        let mut last = kHighsInf;
        let mut initial = 0.;
        let mut inner = 0;
        while self.iter < o.pdlp_iteration_limit {
            if timer.read(0) > o.time_limit {
                return kTimeLimit;
            }
            if cb.user_callback.is_some() && cb.active[kCallbackPdlpInterrupt as usize] != 0 {
                cb.clear_highs_callback_output();
                cb.data_out.pdlp_iteration_count = self.iter;
                if cb.callback_action(kCallbackPdlpInterrupt, "PDLP interrupt") {
                    return kInterrupt;
                }
            }
            self.perform_halpern_pdhg_step(inner + 1, true);
            if restart {
                initial = self.compute_fixed_point_error();
            }
            for i in 2..=40 {
                self.perform_halpern_pdhg_step(inner + i, i == 40);
            }
            let fpe = self.compute_fixed_point_error();
            inner += 40;
            self.iter += 40;
            let (done, p, d) = self.check_convergence(o);
            if done {
                return kOptimal;
            }
            restart = self.iter == 40
                || fpe <= 0.2 * initial
                || (fpe <= 0.8 * initial && fpe > last)
                || inner as f64 >= 0.36 * self.iter as f64;
            last = fpe;
            if restart {
                if o.pdlp_step_size_strategy != kPdlpStepSizeStrategyFixed {
                    self.update_primal_weight_at_restart(p, d);
                }
                self.x_anchor.clone_from(&self.x_next);
                self.y_anchor.clone_from(&self.y_next);
                self.x.clone_from(&self.x_next);
                self.y.clone_from(&self.y_next);
                self.lp.a_matrix_.product_transpose(&mut self.aty, &self.y);
                inner = 0;
                last = kHighsInf;
            }
        }
        kIterationLimit
    }

    pub fn postprocess(&self, orig: &HighsLp) -> Option<HighsSolution> {
        let mut sol = HighsSolution::default();
        let sense = orig.sense_ as i32 as f64;
        for j in 0..orig.num_col_ as usize {
            let scale = self.scale.col[j];
            let v = self.x_next[j] / scale;
            if !v.is_finite() {
                return None;
            }
            sol.col_value.push(v);
            let s = self.slack[j];
            sol.col_dual
                .push((s.max(0.) * scale - (-s).max(0.) * scale) * sense);
        }
        for i in 0..self.kind.len() {
            if self.kind[i] == Free {
                sol.row_dual.push(0.);
                continue;
            }
            let k = self.idx[i] as usize;
            let y = self.y_next[k] / self.scale.row[k];
            sol.row_dual
                .push(if self.kind[i] == Leq { -y } else { y } * sense);
        }
        orig.a_matrix_
            .get_colwise()
            .product(&mut sol.row_value, &sol.col_value);
        sol.value_valid = true;
        sol.dual_valid = true;
        Some(sol)
    }
}
