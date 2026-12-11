//! Port of `highs/ipm/ipx/iterate.cc`, `highs/ipm/ipx/iterate.h`.

use super::ipx_internal::*;
use super::model::Model;
use super::sparse_matrix::{dot_column, multiply_add};
use super::utils::{all_finite, dot, infnorm};
use std::cell::{Cell, UnsafeCell};

const INFINITY: f64 = f64::INFINITY;

#[inline]
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}
#[inline]
fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    fixed,
    free,
    barrier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateDetail {
    BARRIER_LB,
    BARRIER_UB,
    BARRIER_BOXED,
    FREE,
    FIXED,
    IMPLIED_LB,
    IMPLIED_UB,
    IMPLIED_EQ,
}

/// The IPM iterate (x, xl, xu, y, zl, zu) and its residuals, computed lazily.
pub struct Iterate {
    pub bounds_measure_: f64,
    pub costs_measure_: f64,
    /// Points to the Model the owner (LpSolver) keeps alive at a fixed address.
    model_: *const Model,
    x_: Vector,
    xl_: Vector,
    xu_: Vector,
    y_: Vector,
    zl_: Vector,
    zu_: Vector,
    variable_state_: Vec<StateDetail>,
    // The C++ `mutable` cache. It is written only by evaluate() while
    // evaluated_ is false, and evaluated_ becomes false only through &mut
    // self, so no reference handed out by &self is live during a write.
    rb_: UnsafeCell<Vector>,
    rl_: UnsafeCell<Vector>,
    ru_: UnsafeCell<Vector>,
    rc_: UnsafeCell<Vector>,
    pobjective_: Cell<f64>,
    dobjective_: Cell<f64>,
    presidual_: Cell<f64>,
    dresidual_: Cell<f64>,
    offset_: Cell<f64>,
    complementarity_: Cell<f64>,
    mu_: Cell<f64>,
    mu_min_: Cell<f64>,
    mu_max_: Cell<f64>,
    evaluated_: Cell<bool>,
    postprocessed_: bool,
    feasibility_tol_: f64,
    optimality_tol_: f64,
    start_crossover_tol_: f64,
}

impl Iterate {
    pub const kBarrierMin: f64 = 1e-30;

    /// The model must outlive the iterate and stay at its address.
    pub fn new(model: &Model) -> Self {
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let lb = model.lb();
        let ub = model.ub();
        let mut it = Iterate {
            bounds_measure_: 0.0,
            costs_measure_: 0.0,
            model_: model as *const Model,
            x_: vec![0.0; n + m],
            xl_: vec![0.0; n + m],
            xu_: vec![0.0; n + m],
            y_: vec![0.0; m],
            zl_: vec![0.0; n + m],
            zu_: vec![0.0; n + m],
            variable_state_: vec![StateDetail::BARRIER_LB; n + m],
            rb_: UnsafeCell::new(vec![0.0; m]),
            rl_: UnsafeCell::new(vec![0.0; n + m]),
            ru_: UnsafeCell::new(vec![0.0; n + m]),
            rc_: UnsafeCell::new(vec![0.0; n + m]),
            pobjective_: Cell::new(0.0),
            dobjective_: Cell::new(0.0),
            presidual_: Cell::new(0.0),
            dresidual_: Cell::new(0.0),
            offset_: Cell::new(0.0),
            complementarity_: Cell::new(0.0),
            mu_: Cell::new(0.0),
            mu_min_: Cell::new(0.0),
            mu_max_: Cell::new(0.0),
            evaluated_: Cell::new(false),
            postprocessed_: false,
            feasibility_tol_: 1e-6,
            optimality_tol_: 1e-8,
            start_crossover_tol_: -1.0,
        };
        for j in 0..n + m {
            if lb[j].is_finite() && ub[j].is_finite() {
                it.variable_state_[j] = StateDetail::BARRIER_BOXED;
                it.xl_[j] = 1.0;
                it.xu_[j] = 1.0;
                it.zl_[j] = 1.0;
                it.zu_[j] = 1.0;
            } else if lb[j].is_finite() {
                it.variable_state_[j] = StateDetail::BARRIER_LB;
                it.xl_[j] = 1.0;
                it.xu_[j] = INFINITY;
                it.zl_[j] = 1.0;
                it.zu_[j] = 0.0;
            } else if ub[j].is_finite() {
                it.variable_state_[j] = StateDetail::BARRIER_UB;
                it.xl_[j] = INFINITY;
                it.xu_[j] = 1.0;
                it.zl_[j] = 0.0;
                it.zu_[j] = 1.0;
            } else {
                it.variable_state_[j] = StateDetail::FREE;
                it.xl_[j] = INFINITY;
                it.xu_[j] = INFINITY;
                it.zl_[j] = 0.0;
                it.zu_[j] = 0.0;
            }
        }
        it.assert_consistency();
        it.bounds_measure_ = 1.0 + model.norm_bounds();
        it.costs_measure_ = 1.0 + model.norm_c();
        it
    }

    #[inline]
    pub fn model(&self) -> &Model {
        // SAFETY: the owner keeps the model alive at a fixed address for as
        // long as the iterate exists (see new()).
        unsafe { &*self.model_ }
    }

    pub fn initialize(&mut self, x: &[f64], xl: &[f64], xu: &[f64], y: &[f64], zl: &[f64], zu: &[f64]) {
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        debug_assert!(x.len() == n + m);
        debug_assert!(xl.len() == n + m);
        debug_assert!(xu.len() == n + m);
        debug_assert!(y.len() == m);
        debug_assert!(zl.len() == n + m);
        debug_assert!(zu.len() == n + m);
        self.x_ = x.to_vec();
        self.xl_ = xl.to_vec();
        self.xu_ = xu.to_vec();
        self.y_ = y.to_vec();
        self.zl_ = zl.to_vec();
        self.zu_ = zu.to_vec();
        // SAFETY: as in model().
        let model = unsafe { &*self.model_ };
        let lb = model.lb();
        let ub = model.ub();
        for j in 0..n + m {
            self.variable_state_[j] = if lb[j] == ub[j] {
                StateDetail::BARRIER_BOXED
            } else if lb[j].is_finite() && ub[j].is_finite() {
                StateDetail::BARRIER_BOXED
            } else if lb[j].is_finite() {
                StateDetail::BARRIER_LB
            } else if ub[j].is_finite() {
                StateDetail::BARRIER_UB
            } else {
                StateDetail::FREE
            };
        }
        self.assert_consistency();
        self.evaluated_.set(false);
        self.postprocessed_ = false;
    }

    /// `Update(sp, dx, dxl, dxu, sd, dy, dzl, dzu)`: a None direction is not
    /// applied.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        sp: f64,
        dx: Option<&[f64]>,
        dxl: Option<&[f64]>,
        dxu: Option<&[f64]>,
        sd: f64,
        dy: Option<&[f64]>,
        dzl: Option<&[f64]>,
        dzu: Option<&[f64]>,
    ) {
        let m = self.model().rows() as usize;
        let n = self.model().cols() as usize;
        if let Some(dx) = dx {
            for j in 0..n + m {
                if self.state_of(j as Int) != State::fixed {
                    self.x_[j] += sp * dx[j];
                }
            }
        }
        if let Some(dxl) = dxl {
            for j in 0..n + m {
                if self.has_barrier_lb(j as Int) {
                    self.xl_[j] += sp * dxl[j];
                    self.xl_[j] = max(self.xl_[j], Self::kBarrierMin);
                }
            }
        }
        if let Some(dxu) = dxu {
            for j in 0..n + m {
                if self.has_barrier_ub(j as Int) {
                    self.xu_[j] += sp * dxu[j];
                    self.xu_[j] = max(self.xu_[j], Self::kBarrierMin);
                }
            }
        }
        if let Some(dy) = dy {
            for i in 0..m {
                self.y_[i] += sd * dy[i];
            }
        }
        if let Some(dzl) = dzl {
            for j in 0..n + m {
                if self.has_barrier_lb(j as Int) {
                    self.zl_[j] += sd * dzl[j];
                    self.zl_[j] = max(self.zl_[j], Self::kBarrierMin);
                }
            }
        }
        if let Some(dzu) = dzu {
            for j in 0..n + m {
                if self.has_barrier_ub(j as Int) {
                    self.zu_[j] += sd * dzu[j];
                    self.zu_[j] = max(self.zu_[j], Self::kBarrierMin);
                }
            }
        }
        self.assert_consistency();
        self.evaluated_.set(false);
    }

    pub fn x(&self) -> &Vector {
        &self.x_
    }
    pub fn xl(&self) -> &Vector {
        &self.xl_
    }
    pub fn xu(&self) -> &Vector {
        &self.xu_
    }
    pub fn y(&self) -> &Vector {
        &self.y_
    }
    pub fn zl(&self) -> &Vector {
        &self.zl_
    }
    pub fn zu(&self) -> &Vector {
        &self.zu_
    }

    pub fn rb(&self) -> &Vector {
        self.evaluate();
        // SAFETY: see the comment on the cache fields.
        unsafe { &*self.rb_.get() }
    }
    pub fn rl(&self) -> &Vector {
        self.evaluate();
        // SAFETY: see the comment on the cache fields.
        unsafe { &*self.rl_.get() }
    }
    pub fn ru(&self) -> &Vector {
        self.evaluate();
        // SAFETY: see the comment on the cache fields.
        unsafe { &*self.ru_.get() }
    }
    pub fn rc(&self) -> &Vector {
        self.evaluate();
        // SAFETY: see the comment on the cache fields.
        unsafe { &*self.rc_.get() }
    }

    #[inline]
    pub fn state_of(&self, j: Int) -> State {
        match self.variable_state_[j as usize] {
            StateDetail::FIXED => State::fixed,
            StateDetail::FREE | StateDetail::IMPLIED_LB | StateDetail::IMPLIED_UB | StateDetail::IMPLIED_EQ => {
                State::free
            }
            _ => State::barrier,
        }
    }
    #[inline]
    pub fn has_barrier_lb(&self, j: Int) -> bool {
        let s = self.variable_state_[j as usize];
        s == StateDetail::BARRIER_LB || s == StateDetail::BARRIER_BOXED
    }
    #[inline]
    pub fn has_barrier_ub(&self, j: Int) -> bool {
        let s = self.variable_state_[j as usize];
        s == StateDetail::BARRIER_UB || s == StateDetail::BARRIER_BOXED
    }
    #[inline]
    pub fn is_implied(&self, j: Int) -> bool {
        let s = self.variable_state_[j as usize];
        s == StateDetail::IMPLIED_LB || s == StateDetail::IMPLIED_UB || s == StateDetail::IMPLIED_EQ
    }

    pub fn make_fixed(&mut self, j: Int) {
        let j = j as usize;
        self.xl_[j] = 0.0;
        self.xu_[j] = 0.0;
        self.zl_[j] = 0.0;
        self.zu_[j] = 0.0;
        self.variable_state_[j] = StateDetail::FIXED;
        self.evaluated_.set(false);
    }
    /// `make_fixed(j, value)`.
    pub fn make_fixed_at(&mut self, j: Int, value: f64) {
        self.x_[j as usize] = value;
        self.make_fixed(j);
    }
    pub fn make_implied_lb(&mut self, j: Int) {
        let j = j as usize;
        self.xl_[j] = INFINITY;
        self.xu_[j] = INFINITY;
        self.variable_state_[j] = StateDetail::IMPLIED_LB;
        self.evaluated_.set(false);
    }
    pub fn make_implied_ub(&mut self, j: Int) {
        let j = j as usize;
        self.xl_[j] = INFINITY;
        self.xu_[j] = INFINITY;
        self.variable_state_[j] = StateDetail::IMPLIED_UB;
        self.evaluated_.set(false);
    }
    pub fn make_implied_eq(&mut self, j: Int) {
        let j = j as usize;
        self.xl_[j] = INFINITY;
        self.xu_[j] = INFINITY;
        self.zl_[j] = 0.0;
        self.zu_[j] = 0.0;
        self.variable_state_[j] = StateDetail::IMPLIED_EQ;
        self.evaluated_.set(false);
    }

    pub fn scaling_factor(&self, j: Int) -> f64 {
        match self.state_of(j) {
            State::fixed => 0.0,
            State::free => INFINITY,
            State::barrier => {
                let j = j as usize;
                debug_assert!(self.xl_[j] > 0.0);
                debug_assert!(self.xu_[j] > 0.0);
                let g = self.zl_[j] / self.xl_[j] + self.zu_[j] / self.xu_[j];
                let d = 1.0 / g.sqrt();
                debug_assert!(d.is_finite());
                debug_assert!(d > 0.0);
                d
            }
        }
    }

    pub fn pobjective(&self) -> f64 {
        self.evaluate();
        self.pobjective_.get()
    }
    pub fn dobjective(&self) -> f64 {
        self.evaluate();
        self.dobjective_.get()
    }
    pub fn pobjective_after_postproc(&self) -> f64 {
        self.evaluate();
        self.pobjective_.get() + self.offset_.get()
    }
    pub fn dobjective_after_postproc(&self) -> f64 {
        self.evaluate();
        self.dobjective_.get() + self.offset_.get()
    }
    pub fn presidual(&self) -> f64 {
        self.evaluate();
        self.presidual_.get()
    }
    pub fn dresidual(&self) -> f64 {
        self.evaluate();
        self.dresidual_.get()
    }
    pub fn complementarity(&self) -> f64 {
        self.evaluate();
        self.complementarity_.get()
    }
    pub fn mu(&self) -> f64 {
        self.evaluate();
        self.mu_.get()
    }
    pub fn mu_min(&self) -> f64 {
        self.evaluate();
        self.mu_min_.get()
    }
    pub fn mu_max(&self) -> f64 {
        self.evaluate();
        self.mu_max_.get()
    }

    pub fn feasible(&self) -> bool {
        self.evaluate();
        let primal_feasible = self.presidual_.get() <= self.feasibility_tol_ * self.bounds_measure_;
        let dual_feasible = self.dresidual_.get() <= self.feasibility_tol_ * self.costs_measure_;
        primal_feasible && dual_feasible
    }

    pub fn optimal(&self) -> bool {
        self.evaluate();
        let pobj = self.pobjective_after_postproc();
        let dobj = self.dobjective_after_postproc();
        let ave_obj = 0.5 * (pobj + dobj - 2.0 * self.offset_.get());
        let gap = pobj - dobj;
        let abs_gap = gap.abs();
        let obj_measure = 1.0 + ave_obj.abs();
        abs_gap <= self.optimality_tol_ * obj_measure
    }

    pub fn term_crit_reached(&self) -> bool {
        if self.feasible() && self.optimal() {
            if self.start_crossover_tol_ <= 0.0 {
                return true;
            }
            let (pres, dres) = self.residuals_from_dropping();
            if pres <= self.start_crossover_tol_ * (1.0 + self.model().norm_bounds())
                && dres <= self.start_crossover_tol_ * (1.0 + self.model().norm_c())
            {
                return true;
            }
        }
        false
    }

    pub fn feasibility_tol(&self) -> f64 {
        self.feasibility_tol_
    }
    pub fn optimality_tol(&self) -> f64 {
        self.optimality_tol_
    }
    pub fn start_crossover_tol(&self) -> f64 {
        self.start_crossover_tol_
    }
    pub fn set_feasibility_tol(&mut self, new_tol: f64) {
        self.feasibility_tol_ = new_tol;
    }
    pub fn set_optimality_tol(&mut self, new_tol: f64) {
        self.optimality_tol_ = new_tol;
    }
    pub fn set_start_crossover_tol(&mut self, new_tol: f64) {
        self.start_crossover_tol_ = new_tol;
    }

    pub fn postprocess(&mut self) {
        // SAFETY: as in model(); the borrow is of the model, not of self.
        let model = unsafe { &*self.model_ };
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let c = model.c();
        let lb = model.lb();
        let ub = model.ub();
        let AI = model.ai();

        // For fixed variables compute xl, xu, zl, zu.
        for j in 0..n + m {
            if self.state_of(j as Int) == State::fixed {
                self.xl_[j] = self.x_[j] - lb[j];
                self.xu_[j] = ub[j] - self.x_[j];
                debug_assert!(self.zl_[j] == 0.0);
                debug_assert!(self.zu_[j] == 0.0);
                if lb[j] == ub[j] {
                    let z = c[j] - dot_column(AI, j as Int, &self.y_);
                    if z >= 0.0 {
                        self.zl_[j] = z;
                    } else {
                        self.zu_[j] = -z;
                    }
                }
            }
        }
        // For implied variables set x to its bound and compute z.
        for j in 0..n + m {
            if self.is_implied(j as Int) {
                let z = c[j] - dot_column(AI, j as Int, &self.y_);
                match self.variable_state_[j] {
                    StateDetail::IMPLIED_EQ => {
                        debug_assert!(lb[j] == ub[j]);
                        if z >= 0.0 {
                            self.zl_[j] = z;
                            self.zu_[j] = 0.0;
                        } else {
                            self.zl_[j] = 0.0;
                            self.zu_[j] = -z;
                        }
                        self.x_[j] = lb[j];
                    }
                    StateDetail::IMPLIED_LB => {
                        self.zl_[j] = z;
                        self.zu_[j] = 0.0;
                        self.x_[j] = lb[j];
                    }
                    StateDetail::IMPLIED_UB => {
                        self.zl_[j] = 0.0;
                        self.zu_[j] = -z;
                        self.x_[j] = ub[j];
                    }
                    _ => debug_assert!(false),
                }
                self.xl_[j] = self.x_[j] - lb[j];
                self.xu_[j] = ub[j] - self.x_[j];
            }
        }
        self.postprocessed_ = true;
        self.evaluated_.set(false);
    }

    pub fn evaluate_postsolved(&self, info: &mut Info) {
        self.model().evaluate_interior_solution(&self.x_, &self.xl_, &self.xu_, &self.y_, &self.zl_, &self.zu_, info);
    }

    pub fn drop_to_complementarity(&self, x: &mut [f64], y: &mut Vector, z: &mut [f64]) {
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let lb = model.lb();
        let ub = model.ub();
        debug_assert!(self.postprocessed_);
        debug_assert!(x.len() == n + m);
        debug_assert!(y.len() == m);
        debug_assert!(z.len() == n + m);

        *y = self.y_.clone();
        for j in 0..n + m {
            let xlj = self.xl_[j];
            let xuj = self.xu_[j];
            let zlj = self.zl_[j];
            let zuj = self.zu_[j];
            debug_assert!(xlj >= 0.0);
            debug_assert!(xuj >= 0.0);
            debug_assert!(zlj >= 0.0);
            debug_assert!(zuj >= 0.0);

            // xj is x_[j] projected onto [lb[j], ub[j]].
            let mut xj = self.x_[j];
            xj = max(xj, lb[j]);
            xj = min(xj, ub[j]);

            if lb[j] == ub[j] {
                x[j] = lb[j];
                z[j] = zlj - zuj;
            } else if lb[j].is_finite() && ub[j].is_finite() {
                if zlj * xuj >= zuj * xlj {
                    if zlj >= xlj {
                        x[j] = lb[j];
                        z[j] = max(0.0, zlj - zuj);
                    } else {
                        x[j] = xj;
                        z[j] = 0.0;
                    }
                } else if zuj >= xuj {
                    x[j] = ub[j];
                    z[j] = min(0.0, zlj - zuj);
                } else {
                    x[j] = xj;
                    z[j] = 0.0;
                }
            } else if lb[j].is_finite() {
                if zlj >= xlj {
                    x[j] = lb[j];
                    z[j] = max(0.0, zlj - zuj);
                } else {
                    x[j] = xj;
                    z[j] = 0.0;
                }
            } else if ub[j].is_finite() {
                if zuj >= xuj {
                    x[j] = ub[j];
                    z[j] = min(0.0, zlj - zuj);
                } else {
                    x[j] = xj;
                    z[j] = 0.0;
                }
            } else {
                x[j] = xj;
                z[j] = 0.0;
            }
        }
    }

    /// `ResidualsFromDropping(&pres, &dres)`.
    fn residuals_from_dropping(&self) -> (f64, f64) {
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let AI = model.ai();
        let lb = model.lb();
        let ub = model.ub();
        let (x_, xl_, xu_, zl_, zu_) = (&self.x_, &self.xl_, &self.xu_, &self.zl_, &self.zu_);
        let mut presmax = 0.0;
        let mut dresmax = 0.0;
        for j in 0..n + m {
            let mut xdrop = 0.0;
            let mut zdrop = 0.0;
            match self.variable_state_[j] {
                StateDetail::BARRIER_LB => {
                    if zl_[j] >= xl_[j] {
                        xdrop = x_[j] - lb[j];
                    } else {
                        zdrop = zl_[j] - zu_[j];
                    }
                }
                StateDetail::BARRIER_UB => {
                    if zu_[j] >= xu_[j] {
                        xdrop = x_[j] - ub[j];
                    } else {
                        zdrop = zl_[j] - zu_[j];
                    }
                }
                StateDetail::BARRIER_BOXED => {
                    if zl_[j] / xl_[j] >= zu_[j] / xu_[j] {
                        if zl_[j] >= xl_[j] {
                            xdrop = x_[j] - lb[j];
                        } else {
                            zdrop = zl_[j] - zu_[j];
                        }
                    } else if zu_[j] >= xu_[j] {
                        xdrop = x_[j] - ub[j];
                    } else {
                        zdrop = zl_[j] - zu_[j];
                    }
                }
                _ => {}
            }
            let mut amax = 0.0;
            for p in AI.begin(j as Int)..AI.begin(j as Int + 1) {
                amax = max(amax, AI.value(p).abs());
            }
            presmax = max(presmax, xdrop.abs() * amax);
            dresmax = max(dresmax, zdrop.abs());
        }
        (presmax, dresmax)
    }

    fn assert_consistency(&self) {
        if !cfg!(debug_assertions) {
            return;
        }
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let lb = model.lb();
        let ub = model.ub();
        assert!(all_finite(&self.x_));
        assert!(all_finite(&self.y_));
        assert!(all_finite(&self.zl_));
        assert!(all_finite(&self.zu_));
        let (xl_, xu_, zl_, zu_) = (&self.xl_, &self.xu_, &self.zl_, &self.zu_);
        for j in 0..n + m {
            match self.variable_state_[j] {
                StateDetail::BARRIER_LB => {
                    assert!(lb[j].is_finite());
                    assert!(ub[j].is_infinite());
                    assert!(xl_[j].is_finite() && xl_[j] > 0.0);
                    assert!(xu_[j].is_infinite());
                    assert!(zl_[j] > 0.0);
                    assert!(zu_[j] == 0.0);
                }
                StateDetail::BARRIER_UB => {
                    assert!(lb[j].is_infinite());
                    assert!(ub[j].is_finite());
                    assert!(xl_[j].is_infinite());
                    assert!(xu_[j].is_finite() && xu_[j] > 0.0);
                    assert!(zl_[j] == 0.0);
                    assert!(zu_[j] > 0.0);
                }
                StateDetail::BARRIER_BOXED => {
                    assert!(lb[j].is_finite());
                    assert!(ub[j].is_finite());
                    assert!(xl_[j].is_finite() && xl_[j] > 0.0);
                    assert!(xu_[j].is_finite() && xu_[j] > 0.0);
                    assert!(zl_[j] > 0.0);
                    assert!(zu_[j] > 0.0);
                }
                StateDetail::FREE => {
                    assert!(lb[j].is_infinite());
                    assert!(ub[j].is_infinite());
                    assert!(xl_[j].is_infinite());
                    assert!(xu_[j].is_infinite());
                    assert!(zl_[j] == 0.0);
                    assert!(zu_[j] == 0.0);
                }
                StateDetail::FIXED => {
                    assert!(xl_[j] == 0.0);
                    assert!(xu_[j] == 0.0);
                    assert!(zl_[j] == 0.0);
                    assert!(zu_[j] == 0.0);
                }
                StateDetail::IMPLIED_LB => {
                    assert!(lb[j].is_finite());
                    assert!(xl_[j].is_infinite());
                    assert!(xu_[j].is_infinite());
                    assert!(zl_[j] >= 0.0);
                    assert!(zu_[j] >= 0.0);
                }
                StateDetail::IMPLIED_UB => {
                    assert!(ub[j].is_finite());
                    assert!(xl_[j].is_infinite());
                    assert!(xu_[j].is_infinite());
                    assert!(zl_[j] >= 0.0);
                    assert!(zu_[j] >= 0.0);
                }
                StateDetail::IMPLIED_EQ => {
                    assert!(lb[j] == ub[j]);
                    assert!(xl_[j].is_infinite());
                    assert!(xu_[j].is_infinite());
                    assert!(zl_[j] == 0.0);
                    assert!(zu_[j] == 0.0);
                }
            }
        }
    }

    fn evaluate(&self) {
        if !self.evaluated_.get() {
            self.compute_residuals();
            self.compute_objectives();
            self.compute_complementarity();
            self.evaluated_.set(true);
        }
    }

    fn compute_residuals(&self) {
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let lb = model.lb();
        let ub = model.ub();
        let AI = model.ai();
        // SAFETY: called only from evaluate() while evaluated_ is false, when
        // no reference into the cache is live (see the cache fields).
        let (rb_, rl_, ru_, rc_) =
            unsafe { (&mut *self.rb_.get(), &mut *self.rl_.get(), &mut *self.ru_.get(), &mut *self.rc_.get()) };

        // rb = b - AI*x
        *rb_ = model.b().clone();
        multiply_add(AI, &self.x_, -1.0, rb_, b'N');

        // rc = c - zl + zu - AI'y
        let c = model.c();
        *rc_ = (0..n + m).map(|j| c[j] - self.zl_[j] + self.zu_[j]).collect();
        multiply_add(AI, &self.y_, -1.0, rc_, b'T');
        if !self.postprocessed_ {
            for j in 0..n + m {
                if self.state_of(j as Int) == State::fixed {
                    rc_[j] = 0.0;
                }
            }
        }

        for j in 0..n + m {
            rl_[j] = if self.has_barrier_lb(j as Int) { lb[j] - self.x_[j] + self.xl_[j] } else { 0.0 };
            ru_[j] = if self.has_barrier_ub(j as Int) { ub[j] - self.x_[j] - self.xu_[j] } else { 0.0 };
        }

        debug_assert!(all_finite(rb_));
        debug_assert!(all_finite(rc_));
        debug_assert!(all_finite(rl_));
        debug_assert!(all_finite(ru_));

        let mut presidual = infnorm(rb_);
        let dresidual = infnorm(rc_);
        presidual = max(presidual, infnorm(rl_));
        presidual = max(presidual, infnorm(ru_));
        self.presidual_.set(presidual);
        self.dresidual_.set(dresidual);
    }

    fn compute_objectives(&self) {
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let b = model.b();
        let c = model.c();
        let lb = model.lb();
        let ub = model.ub();
        let AI = model.ai();
        let (x_, y_, zl_, zu_) = (&self.x_, &self.y_, &self.zl_, &self.zu_);

        if self.postprocessed_ {
            // Compute objective values as defined for the LP model.
            self.offset_.set(0.0);
            let pobjective = model.offset() + dot(c, x_);
            let mut dobjective = model.offset() + dot(b, y_);
            for j in 0..n + m {
                if lb[j].is_finite() {
                    dobjective += lb[j] * zl_[j];
                }
                if ub[j].is_finite() {
                    dobjective -= ub[j] * zu_[j];
                }
            }
            self.pobjective_.set(pobjective);
            self.dobjective_.set(dobjective);
        } else {
            // Compute objective values for the problem the IPM solves: fixed
            // variables are removed and implied variables are free.
            let mut offset = 0.0;
            let mut pobjective = model.offset();
            for j in 0..n + m {
                if self.state_of(j as Int) != State::fixed {
                    pobjective += c[j] * x_[j];
                } else {
                    offset += c[j] * x_[j];
                }
                if self.is_implied(j as Int) {
                    pobjective -= (zl_[j] - zu_[j]) * x_[j];
                    offset += (zl_[j] - zu_[j]) * x_[j];
                }
            }
            let mut dobjective = model.offset() + dot(b, y_);
            for j in 0..n + m {
                if self.has_barrier_lb(j as Int) {
                    dobjective += lb[j] * zl_[j];
                }
                if self.has_barrier_ub(j as Int) {
                    dobjective -= ub[j] * zu_[j];
                }
                if self.state_of(j as Int) == State::fixed {
                    dobjective -= x_[j] * dot_column(AI, j as Int, y_);
                }
            }
            self.offset_.set(offset);
            self.pobjective_.set(pobjective);
            self.dobjective_.set(dobjective);
        }
    }

    fn compute_complementarity(&self) {
        let m = self.model().rows() as usize;
        let n = self.model().cols() as usize;
        let mut complementarity = 0.0;
        let mut mu_min = INFINITY;
        let mut mu_max = 0.0;
        let mut num_finite: Int = 0;
        for j in 0..n + m {
            if self.has_barrier_lb(j as Int) {
                complementarity += self.xl_[j] * self.zl_[j];
                mu_min = min(mu_min, self.xl_[j] * self.zl_[j]);
                mu_max = max(mu_max, self.xl_[j] * self.zl_[j]);
                num_finite += 1;
            }
        }
        for j in 0..n + m {
            if self.has_barrier_ub(j as Int) {
                complementarity += self.xu_[j] * self.zu_[j];
                mu_min = min(mu_min, self.xu_[j] * self.zu_[j]);
                mu_max = max(mu_max, self.xu_[j] * self.zu_[j]);
                num_finite += 1;
            }
        }
        let mu;
        if num_finite > 0 {
            mu = complementarity / num_finite as f64;
        } else {
            mu_min = 0.0;
            mu = 0.0;
        }
        self.complementarity_.set(complementarity);
        self.mu_.set(mu);
        self.mu_min_.set(mu_min);
        self.mu_max_.set(mu_max);
    }
}
