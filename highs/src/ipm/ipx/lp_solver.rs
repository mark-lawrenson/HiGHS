//! Port of `highs/ipm/ipx/lp_solver.cc`, `highs/ipm/ipx/lp_solver.h`.

use super::{basis::Basis, control::Control, ipx_internal::*, iterate::Iterate, model::Model};
use super::{crossover::Crossover, ipx_status::*, timer::Timer};
use crate::lp_data::highs_callback::HighsCallback;

#[derive(Default)]
pub struct LpSolver {
    control_: std::rc::Rc<Control>,
    model_: std::rc::Rc<Model>,
    info_: Info,
    iterate_: Option<Iterate>,
    basis_: Option<Basis>,
    x_crossover_: Vector,
    y_crossover_: Vector,
    z_crossover_: Vector,
    crossover_weights_: Vector,
    basic_statuses_: Vec<Int>,
    x_start_: Vector,
    xl_start_: Vector,
    xu_start_: Vector,
    y_start_: Vector,
    zl_start_: Vector,
    zu_start_: Vector,
}
impl LpSolver {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn set_parameters(&mut self, p: Parameters) {
        self.control_.set_parameters(&p)
    }
    pub fn get_parameters(&self) -> Parameters {
        self.control_.parameters()
    }
    pub fn with_callback(&mut self, callback: &mut HighsCallback, run: impl FnOnce(&mut Self) -> Int) -> Int {
        // Restore the caller's callback even if a user interrupt unwinds.
        struct Restore<'a>(std::rc::Rc<Control>, &'a mut HighsCallback);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.swap_callback(self.1);
            }
        }
        self.control_.swap_callback(callback);
        let _restore = Restore(self.control_.clone(), callback);
        run(self)
    }
    pub fn set_timer_offset(&mut self, offset: f64) {
        self.control_.set_timer_offset(offset);
    }
    pub fn get_info(&self) -> Info {
        self.info_
    }
    pub fn get_iterate(
        &self,
        x: Option<&mut [f64]>,
        y: Option<&mut [f64]>,
        zl: Option<&mut [f64]>,
        zu: Option<&mut [f64]>,
        xl: Option<&mut [f64]>,
        xu: Option<&mut [f64]>,
    ) -> Int {
        let Some(pt) = &self.iterate_ else {
            return -1;
        };
        for (out, v) in [
            (x, pt.x()),
            (y, pt.y()),
            (zl, pt.zl()),
            (zu, pt.zu()),
            (xl, pt.xl()),
            (xu, pt.xu()),
        ] {
            if let Some(out) = out {
                out[..v.len()].copy_from_slice(v);
            }
        }
        0
    }
    pub fn get_basis(&self, cbasis: Option<&mut [Int]>, vbasis: Option<&mut [Int]>) -> Int {
        let Some(basis) = &self.basis_ else {
            return -1;
        };
        if self.basic_statuses_.is_empty() {
            let model = &self.model_;
            let statuses: Vec<_> = (0..model.cols() + model.rows())
                .map(|j| {
                    if basis.is_basic(j) {
                        IPX_basic
                    } else if model.lb()[j as usize].is_finite() {
                        IPX_nonbasic_lb
                    } else if model.ub()[j as usize].is_finite() {
                        IPX_nonbasic_ub
                    } else {
                        IPX_superbasic
                    }
                })
                .collect();
            model.postsolve_basis(&statuses, cbasis, vbasis);
        } else {
            self.model_
                .postsolve_basis(&self.basic_statuses_, cbasis, vbasis);
        }
        0
    }
    pub fn get_kkt_matrix(
        &self,
        ap: Option<&mut [Int]>,
        ai: Option<&mut [Int]>,
        ax: Option<&mut [f64]>,
        g: Option<&mut [f64]>,
    ) -> Int {
        use super::iterate::State;
        let Some(pt) = &self.iterate_ else {
            return -1;
        };
        let a = self.model_.ai();
        if let (Some(ap), Some(ai), Some(ax)) = (ap, ai, ax) {
            let nnz = a.entries() as usize;
            ap[..a.colptr_.len()].copy_from_slice(&a.colptr_);
            ai[..nnz].copy_from_slice(&a.rowidx_[..nnz]);
            ax[..nnz].copy_from_slice(&a.values_[..nnz]);
        }
        if let Some(g) = g {
            for j in 0..a.cols() as usize {
                g[j] = match pt.state_of(j as Int) {
                    State::fixed => f64::INFINITY,
                    State::free => 0.,
                    State::barrier => pt.zl()[j] / pt.xl()[j] + pt.zu()[j] / pt.xu()[j],
                };
            }
        }
        0
    }
    pub fn symbolic_invert(&self, rows: Option<&mut [Int]>, cols: Option<&mut [Int]>) -> Int {
        let Some(basis) = &self.basis_ else {
            return -1;
        };
        basis.symbolic_invert(rows, cols);
        0
    }
    pub fn clear_solution(&mut self) {
        self.iterate_ = None;
        self.basis_ = None;
        self.x_crossover_.clear();
        self.y_crossover_.clear();
        self.z_crossover_.clear();
        self.crossover_weights_.clear();
        self.basic_statuses_ = vec![];
        self.info_ = Info::default();
        self.model_.get_info(&mut self.info_);
    }
    pub fn clear_model(&mut self) {
        self.model_ = Default::default();
        self.clear_solution();
        self.clear_ipm_starting_point();
    }
    pub fn clear_ipm_starting_point(&mut self) {
        self.x_start_.clear();
        self.xl_start_.clear();
        self.xu_start_.clear();
        self.y_start_.clear();
        self.zl_start_.clear();
        self.zu_start_.clear();
    }
    pub fn load_ipm_starting_point(
        &mut self,
        x: &[f64],
        xl: &[f64],
        xu: &[f64],
        slack: &[f64],
        y: &[f64],
        zl: &[f64],
        zu: &[f64],
    ) -> Int {
        let size = (self.model_.rows() + self.model_.cols()) as usize;
        for v in [
            &mut self.x_start_,
            &mut self.xl_start_,
            &mut self.xu_start_,
            &mut self.zl_start_,
            &mut self.zu_start_,
        ] {
            v.resize(size, 0.);
        }
        self.y_start_.resize(self.model_.rows() as usize, 0.);
        let err = self.model_.presolve_ipm_starting_point(
            Some(x),
            Some(xl),
            Some(xu),
            Some(slack),
            Some(y),
            Some(zl),
            Some(zu),
            &mut self.x_start_,
            &mut self.xl_start_,
            &mut self.xu_start_,
            &mut self.y_start_,
            &mut self.zl_start_,
            &mut self.zu_start_,
        );
        if err != 0 {
            self.clear_ipm_starting_point();
            return err;
        }
        self.make_ipm_starting_point_valid();
        0
    }
    fn make_ipm_starting_point_valid(&mut self) {
        let mut sum = 0.;
        let mut count = 0;
        for j in 0..self.x_start_.len() {
            for (x, z) in [
                (self.xl_start_[j], self.zl_start_[j]),
                (self.xu_start_[j], self.zu_start_[j]),
            ] {
                if x > 0. && z > 0. {
                    sum += x * z;
                    count += 1;
                }
            }
        }
        let mu = if count > 0 { sum / count as f64 } else { 1. };
        for j in 0..self.x_start_.len() {
            for (bound, x, z) in [
                (
                    self.model_.lb()[j],
                    &mut self.xl_start_[j],
                    &mut self.zl_start_[j],
                ),
                (
                    self.model_.ub()[j],
                    &mut self.xu_start_[j],
                    &mut self.zu_start_[j],
                ),
            ] {
                if bound.is_finite() {
                    if *x == 0. && *z == 0. {
                        *x = mu.sqrt();
                        *z = *x;
                    } else if *x == 0. {
                        *x = mu / *z;
                    } else if *z == 0. {
                        *z = mu / *x;
                    }
                }
            }
        }
    }
    pub fn load_model(
        &mut self,
        num_var: Int,
        offset: f64,
        obj: &[f64],
        lb: &[f64],
        ub: &[f64],
        num_constr: Int,
        ap: &[Int],
        ai: &[Int],
        ax: &[f64],
        rhs: &[f64],
        constr_type: &[u8],
    ) -> Int {
        self.clear_model();
        let err = std::rc::Rc::get_mut(&mut self.model_).unwrap().load(
            &self.control_,
            num_constr,
            num_var,
            ap,
            ai,
            ax,
            rhs,
            constr_type,
            offset,
            obj,
            lb,
            ub,
        );
        self.model_.get_info(&mut self.info_);
        err
    }
    pub fn solve(&mut self) -> Int {
        if self.model_.empty() {
            self.info_.status = IPX_STATUS_no_model;
            return self.info_.status;
        }
        self.clear_solution();
        self.control_.reset_timer();
        self.control_.open_logfile();
        self.control_.h_log("IPX version 1.0\n");
        let pt = self.iterate_.insert(Iterate::new(&self.model_));
        pt.set_feasibility_tol(self.control_.ipm_feasibility_tol());
        pt.set_optimality_tol(self.control_.ipm_optimality_tol());
        if self.control_.run_crossover() != 0 {
            pt.set_start_crossover_tol(self.control_.start_crossover_tol());
        }
        self.run_ipm();
        let pt = self.iterate_.as_mut().unwrap();
        pt.postprocess();
        pt.evaluate_postsolved(&mut self.info_);
        let i = &mut self.info_;
        let c = &self.control_;
        if i.status_ipm == IPX_STATUS_optimal
            && (i.rel_objgap.abs() > c.ipm_optimality_tol()
                || i.rel_presidual > c.ipm_feasibility_tol()
                || i.rel_dresidual > c.ipm_feasibility_tol())
        {
            i.status_ipm = IPX_STATUS_imprecise;
        }
        if i.centring_tried != 0 {
            i.status_ipm = if i.centring_success != 0 {
                IPX_STATUS_optimal
            } else {
                IPX_STATUS_imprecise
            };
        }
        let run = (i.status_ipm == IPX_STATUS_optimal && c.run_crossover() == 1)
            || (i.status_ipm == IPX_STATUS_imprecise && matches!(c.run_crossover(), 1 | -1));
        if run {
            let size = pt.x().len();
            self.x_crossover_.resize(size, 0.);
            self.y_crossover_.resize(pt.y().len(), 0.);
            self.z_crossover_.resize(size, 0.);
            pt.drop_to_complementarity(
                &mut self.x_crossover_,
                &mut self.y_crossover_,
                &mut self.z_crossover_,
            );
            self.crossover_weights_ = (0..size as Int).map(|j| pt.scaling_factor(j)).collect();
            self.run_crossover();
        }
        let i = &mut self.info_;
        if let Some(b) = &self.basis_ {
            i.ftran_sparse = b.frac_ftran_sparse();
            i.btran_sparse = b.frac_btran_sparse();
            i.time_lu_invert = b.time_factorize();
            i.time_lu_update = b.time_update();
            i.time_ftran = b.time_ftran();
            i.time_btran = b.time_btran();
            i.mean_fill = b.mean_fill();
            i.max_fill = b.max_fill();
        }
        let status = if run {
            i.status_crossover
        } else {
            i.status_ipm
        };
        i.status = if matches!(
            status,
            IPX_STATUS_optimal
                | IPX_STATUS_imprecise
                | IPX_STATUS_primal_infeas
                | IPX_STATUS_dual_infeas
        ) {
            IPX_STATUS_solved
        } else {
            IPX_STATUS_stopped
        };
        i.time_total = self.control_.elapsed();
        self.control_.close_logfile();
        if self.control_.report_basis_data() {
            if let Some(b) = &self.basis_ {
                b.report_basis_data();
            }
        }
        i.status
    }
    fn run_ipm(&mut self) {
        use super::{
            ipm::{IPM, check_error},
            kkt_solver_basis::KKTSolverBasis,
            kkt_solver_diag::KKTSolverDiag,
            starting_basis::starting_basis,
        };
        let c = &self.control_;
        let model = &self.model_;
        let i = &mut self.info_;
        let pt = self.iterate_.as_mut().unwrap();
        let mut ipm = IPM {
            control: c,
            best_complementarity: 0.,
        };
        if !self.x_start_.is_empty() {
            pt.initialize(
                &self.x_start_,
                &self.xl_start_,
                &self.xu_start_,
                &self.y_start_,
                &self.zl_start_,
                &self.zu_start_,
            );
        } else {
            let t = Timer::default();
            ipm.starting_point(&mut KKTSolverDiag::new(c, model), pt, i);
            i.time_ipm1 += t.elapsed();
            if i.status_ipm != IPX_STATUS_not_run {
                return;
            }
            let t = Timer::default();
            let mut kkt = KKTSolverDiag::new(c, model);
            let limit = if c.switchiter() < 0 {
                kkt.maxiter_ = (10 + model.rows() / 20).min(500);
                c.ipm_maxiter()
            } else {
                c.switchiter().min(c.ipm_maxiter())
            };
            ipm.driver(&mut kkt, pt, i, limit);
            match i.status_ipm {
                IPX_STATUS_optimal | IPX_STATUS_no_progress => i.status_ipm = IPX_STATUS_not_run,
                IPX_STATUS_failed => {
                    i.status_ipm = IPX_STATUS_not_run;
                    i.errflag = 0;
                }
                IPX_STATUS_iter_limit if i.iter < c.ipm_maxiter() => {
                    i.status_ipm = IPX_STATUS_not_run
                }
                _ => {}
            }
            i.time_ipm1 += t.elapsed();
            if i.status_ipm != IPX_STATUS_not_run {
                return;
            }
        }
        if c.stop_at_switch() < 0 {
            i.status_ipm = IPX_STATUS_debug;
            return;
        }
        let basis = self.basis_.insert(Basis::new(c, model));
        starting_basis(pt, basis, i);
        if i.errflag != 0 {
            return check_error(i);
        }
        if model.dualized() {
            std::mem::swap(&mut i.dependent_rows, &mut i.dependent_cols);
            std::mem::swap(&mut i.rows_inconsistent, &mut i.cols_inconsistent);
        }
        if c.stop_at_switch() > 0 {
            i.status_ipm = IPX_STATUS_debug;
            return;
        }
        if i.rows_inconsistent != 0 {
            i.status_ipm = IPX_STATUS_primal_infeas;
            return;
        }
        if i.cols_inconsistent != 0 {
            i.status_ipm = IPX_STATUS_dual_infeas;
            return;
        }
        if i.centring_tried != 0 {
            return;
        }
        let mut kkt = KKTSolverBasis::new(c, basis);
        let t = Timer::default();
        ipm.driver(&mut kkt, pt, i, c.ipm_maxiter());
        i.time_ipm2 = t.elapsed();
    }
    pub fn crossover_from_starting_point(
        &mut self,
        x: &[f64],
        slack: &[f64],
        y: &[f64],
        z: &[f64],
    ) -> Int {
        self.clear_solution();
        let model = &self.model_;
        let m = model.rows();
        let size = (m + model.cols()) as usize;
        let (lb, ub) = (model.lb(), model.ub());
        self.x_crossover_.resize(size, 0.);
        self.y_crossover_.resize(m as usize, 0.);
        self.z_crossover_.resize(size, 0.);
        model.presolve_starting_point(
            Some(x),
            Some(slack),
            Some(y),
            Some(z),
            &mut self.x_crossover_,
            &mut self.y_crossover_,
            &mut self.z_crossover_,
        );
        let (x, z) = (&self.x_crossover_, &self.z_crossover_);
        for j in 0..size {
            if x[j] < lb[j]
                || x[j] > ub[j]
                || (x[j] != lb[j] && z[j] > 0.)
                || (x[j] != ub[j] && z[j] < 0.)
            {
                return IPX_ERROR_invalid_vector;
            }
        }
        let basis = self.basis_.insert(Basis::new(&self.control_, model));
        if self.control_.crash_basis() != 0 {
            let timer = Timer::default();
            let mut weights = vec![0.; size];
            for j in 0..size {
                let priority = m - model.ai().entries_of(j as Int) + 1;
                weights[j] = if lb[j] == ub[j] {
                    0.
                } else if lb[j].is_infinite() && ub[j].is_infinite() {
                    f64::INFINITY
                } else if z[j] != 0. {
                    0.
                } else if x[j] != lb[j] && x[j] != ub[j] {
                    (m + priority) as f64
                } else {
                    priority as f64
                };
            }
            basis.construct_basis_from_weights(&weights, &mut self.info_);
            self.info_.time_starting_basis += timer.elapsed();
            if self.info_.errflag != 0 {
                self.clear_solution();
                return 0;
            }
        }
        self.run_crossover();
        0
    }
    fn run_crossover(&mut self) {
        let basis = self.basis_.as_mut().unwrap();
        let info = &mut self.info_;
        let (x, y, z) = (
            &mut self.x_crossover_,
            &mut self.y_crossover_,
            &mut self.z_crossover_,
        );
        let weights =
            (!self.crossover_weights_.is_empty()).then_some(self.crossover_weights_.as_slice());
        self.basic_statuses_.clear();
        let mut cross = Crossover::default();
        cross.push_all(&self.control_, basis, x, y, z, weights, info);
        info.time_crossover = cross.time_primal_ + cross.time_dual_;
        info.updates_crossover = cross.primal_pivots_ + cross.dual_pivots_;
        if info.status_crossover != IPX_STATUS_optimal {
            x.clear();
            y.clear();
            z.clear();
            return;
        }
        basis.compute_basic_solution(x, y, z);
        let (lb, ub) = (self.model_.lb(), self.model_.ub());
        for j in 0..x.len() {
            self.basic_statuses_.push(if basis.is_basic(j as Int) {
                IPX_basic
            } else if lb[j] == ub[j] {
                if z[j] >= 0. {
                    IPX_nonbasic_lb
                } else {
                    IPX_nonbasic_ub
                }
            } else if x[j] == lb[j] {
                IPX_nonbasic_lb
            } else if x[j] == ub[j] {
                IPX_nonbasic_ub
            } else {
                IPX_superbasic
            });
        }
        self.model_
            .evaluate_basic_solution(x, y, z, &self.basic_statuses_, info);
        if info.primal_infeas > self.control_.pfeasibility_tol()
            || info.dual_infeas > self.control_.dfeasibility_tol()
        {
            info.status_crossover = IPX_STATUS_imprecise;
        }
    }
    pub fn get_interior_solution(
        &self,
        x: &mut [f64],
        xl: &mut [f64],
        xu: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        zl: &mut [f64],
        zu: &mut [f64],
    ) -> Int {
        let Some(pt) = &self.iterate_ else { return -1 };
        self.model_.postsolve_interior_solution(
            pt.x(),
            pt.xl(),
            pt.xu(),
            pt.y(),
            pt.zl(),
            pt.zu(),
            Some(x),
            Some(xl),
            Some(xu),
            Some(slack),
            Some(y),
            Some(zl),
            Some(zu),
        );
        0
    }
    pub fn get_basic_solution(
        &self,
        x: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        z: &mut [f64],
        cbasis: &mut [Int],
        vbasis: &mut [Int],
    ) -> Int {
        if self.basic_statuses_.is_empty() {
            return -1;
        }
        self.model_.postsolve_basic_solution(
            &self.x_crossover_,
            &self.y_crossover_,
            &self.z_crossover_,
            &self.basic_statuses_,
            Some(x),
            Some(slack),
            Some(y),
            Some(z),
        );
        self.model_
            .postsolve_basis(&self.basic_statuses_, Some(cbasis), Some(vbasis));
        0
    }
}
