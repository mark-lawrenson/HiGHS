//! Port of `highs/ipm/hipo/ipm/Model.cpp`, `highs/ipm/hipo/ipm/Model.h`.
use super::super::auxiliary::{int_config::*, vector_operations::inf_norm};
use super::{parameters::*, pre_process::Preprocessor, status::*};
use crate::ipm::{ipx::lp_solver::LpSolver, ipx_wrapper::fill_in_ipx_data};
use crate::lp_data::h_const::{HessianFormat, ObjSense};
use crate::lp_data::highs_lp::HighsLp;
use crate::model::{highs_hessian::HighsHessian, highs_hessian_utils::complete_hessian};
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

#[derive(Default)]
pub struct Model {
    pub n_orig_: Int,
    pub m_orig_: Int,
    pub offset_: f64,
    pub rhs_orig_: Vec<f64>,
    pub constraints_orig_: Vec<u8>,
    pub n_: Int,
    pub m_: Int,
    pub c_: Vec<f64>,
    pub b_: Vec<f64>,
    pub lower_: Vec<f64>,
    pub upper_: Vec<f64>,
    pub a_: HighsSparseMatrix,
    pub q_: HighsHessian,
    pub constraints_: Vec<u8>,
    pub as_nz_: Int64,
    pub ne_nz_lb_: Int64,
    pub ne_nz_ub_: Int64,
    pub colscale_: Vec<f64>,
    pub rowscale_: Vec<f64>,
    pub norm_unscaled_rhs_: f64,
    pub norm_scaled_rhs_: f64,
    pub norm_unscaled_obj_: f64,
    pub norm_scaled_obj_: f64,
    pub ready_: bool,
    pub preprocessor_: Preprocessor,
    pub one_norm_cols_: Vec<f64>,
    pub one_norm_rows_: Vec<f64>,
    pub inf_norm_cols_: Vec<f64>,
    pub inf_norm_rows_: Vec<f64>,
    pub free_variables_: Vec<Int>,
    // largest violation of 0 vs b over the rows that preprocessing left empty
    pub empty_row_violation_: f64,
    pub best_lower_: Vec<f64>,
    pub best_upper_: Vec<f64>,
}
impl Model {
    pub fn qp(&self) -> bool {
        !self.q_.empty()
    }
    pub fn non_separable_qp(&self) -> bool {
        self.qp() && !self.q_.is_diagonal()
    }
    pub fn scaled(&self) -> bool {
        !self.colscale_.is_empty()
    }
    pub fn col_scale(&self, i: usize) -> f64 {
        if self.scaled() { self.colscale_[i] } else { 1. }
    }
    pub fn row_scale(&self, i: usize) -> f64 {
        if self.scaled() { self.rowscale_[i] } else { 1. }
    }
    pub fn has_lb(&self, i: usize) -> bool {
        self.lower_[i].is_finite()
    }
    pub fn has_ub(&self, i: usize) -> bool {
        self.upper_[i].is_finite()
    }

    fn fill_linear_part(&mut self, lp: &HighsLp) {
        fill_in_ipx_data(
            lp,
            &mut self.n_,
            &mut self.m_,
            &mut self.offset_,
            &mut self.c_,
            &mut self.lower_,
            &mut self.upper_,
            &mut self.a_.start_,
            &mut self.a_.index_,
            &mut self.a_.value_,
            &mut self.b_,
            &mut self.constraints_,
        );
    }
    pub fn init(&mut self, lp: &HighsLp, q: &HighsHessian) -> Int {
        self.fill_linear_part(lp);
        self.init_data(lp.sense_, q)
    }
    pub fn load_into_ipx(lp: &HighsLp, lps: &mut LpSolver) -> Int {
        let mut m = Model::default();
        m.fill_linear_part(lp);
        lps.load_model(
            m.n_,
            m.offset_,
            &m.c_,
            &m.lower_,
            &m.upper_,
            m.m_,
            &m.a_.start_,
            &m.a_.index_,
            &m.a_.value_,
            &m.b_,
            &m.constraints_,
        )
    }
    pub fn init_data(&mut self, sense: ObjSense, q: &HighsHessian) -> Int {
        self.rhs_orig_.clone_from(&self.b_);
        self.constraints_orig_.clone_from(&self.constraints_);
        self.q_ = q.clone();
        if self.qp() {
            complete_hessian(self.n_, &mut self.q_);
            if sense == ObjSense::kMaximize {
                for val in &mut self.q_.value_ {
                    *val = -*val;
                }
            }
        }
        if self.check_data() != 0 {
            return kErrorModel;
        }
        self.n_orig_ = self.n_;
        self.m_orig_ = self.m_;
        self.a_.num_col_ = self.n_;
        self.a_.num_row_ = self.m_;
        self.preprocessor_ = Preprocessor::apply(self);
        self.nz_bounds();
        self.compute_norms();
        // Double transpose sorts each column.
        self.a_.ensure_rowwise();
        self.a_.ensure_colwise();
        if self.check_data() != 0 {
            return kErrorModel;
        }
        self.ready_ = true;
        0
    }
    pub fn nz_bounds(&mut self) {
        let a = &self.a_;
        let mut mark = vec![false; self.m_ as usize];
        let m = a.num_row_ as i64;
        self.ne_nz_lb_ = m;
        self.ne_nz_ub_ = m;
        for col in 0..a.num_col_ as usize {
            let (mut used, mut unused) = (0i64, 0i64);
            for el in a.start_[col]..a.start_[col + 1] {
                let row = a.index_[el as usize] as usize;
                if mark[row] {
                    used += 1;
                } else {
                    mark[row] = true;
                    unused += 1;
                }
            }
            self.ne_nz_ub_ += (used + unused) * (used + unused - 1) / 2;
            self.ne_nz_lb_ += unused * (unused - 1) / 2 + used * unused;
        }
        self.ne_nz_ub_ = self.ne_nz_ub_.min(m * (m + 1) / 2);
        self.as_nz_ = (a.num_nz()
            + a.num_row_
            + if self.qp() {
                self.q_.num_nz()
            } else {
                a.num_col_
            }) as i64;
    }
    pub fn check_data(&self) -> Int {
        if self.n_ <= 0 || self.m_ < 0 {
            return kErrorModel;
        }
        let (n, m) = (self.n_ as usize, self.m_ as usize);
        let a = &self.a_;
        if self.c_.len() != n
            || self.b_.len() != m
            || self.lower_.len() != n
            || self.upper_.len() != n
            || self.constraints_.len() != m
            || a.start_.len() != n + 1
            || a.index_.len() != a.start_[n] as usize
            || a.value_.len() != a.start_[n] as usize
        {
            return kErrorModel;
        }
        if self.qp() && (self.q_.dim_ != self.n_ || self.q_.format_ != HessianFormat::kTriangular) {
            return kErrorModel;
        }
        if self
            .c_
            .iter()
            .chain(&self.b_)
            .chain(&a.value_)
            .any(|v| !v.is_finite())
        {
            return kErrorModel;
        }
        for i in 0..n {
            let (l, u) = (self.lower_[i], self.upper_[i]);
            if (!l.is_finite() && l != f64::NEG_INFINITY)
                || (!u.is_finite() && u != f64::INFINITY)
                || l > u
            {
                return kErrorModel;
            }
        }
        if self
            .constraints_
            .iter()
            .any(|&c| !matches!(c, b'<' | b'=' | b'>'))
        {
            return kErrorModel;
        }
        0
    }
    pub fn compute_norms(&mut self) {
        let (n, m) = (self.n_ as usize, self.m_ as usize);
        self.norm_scaled_obj_ = inf_norm(&self.c_);
        self.norm_unscaled_obj_ = 0.;
        for i in 0..n {
            self.norm_unscaled_obj_ = self
                .norm_unscaled_obj_
                .max(self.c_[i].abs() / self.col_scale(i));
        }
        self.norm_scaled_rhs_ = inf_norm(&self.b_);
        for &d in self.lower_.iter().chain(&self.upper_) {
            if d.is_finite() {
                self.norm_scaled_rhs_ = self.norm_scaled_rhs_.max(d.abs());
            }
        }
        self.norm_unscaled_rhs_ = 0.;
        for i in 0..m {
            self.norm_unscaled_rhs_ = self
                .norm_unscaled_rhs_
                .max(self.b_[i].abs() / self.row_scale(i));
        }
        for i in 0..n {
            for d in [self.lower_[i], self.upper_[i]] {
                if d.is_finite() {
                    self.norm_unscaled_rhs_ =
                        self.norm_unscaled_rhs_.max(d.abs() * self.col_scale(i));
                }
            }
        }
        self.one_norm_cols_.resize(n, 0.);
        self.one_norm_rows_.resize(m, 0.);
        self.inf_norm_cols_.resize(n, 0.);
        self.inf_norm_rows_.resize(m, 0.);
        let a = &self.a_;
        for col in 0..n {
            for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                let row = a.index_[el] as usize;
                let val = a.value_[el].abs();
                self.one_norm_cols_[col] += val;
                self.one_norm_rows_[row] += val;
                self.inf_norm_rows_[row] = self.inf_norm_rows_[row].max(val);
                self.inf_norm_cols_[col] = self.inf_norm_cols_[col].max(val);
            }
        }
    }
    pub fn adjust_free_vars(&mut self, x: &[f64], xl: &mut [f64], xu: &mut [f64]) {
        for &i in &self.free_variables_ {
            let i = i as usize;
            if x[i] < self.lower_[i] * kFreeVarsCloseRatio {
                self.lower_[i] = x[i] / kFreeVarsCloseRatio;
                xl[i] = x[i] - self.lower_[i];
            }
            if x[i] > self.upper_[i] * kFreeVarsCloseRatio {
                self.upper_[i] = x[i] / kFreeVarsCloseRatio;
                xu[i] = self.upper_[i] - x[i];
            }
        }
    }
    pub fn save_bounds(&mut self) {
        self.best_lower_ = self
            .free_variables_
            .iter()
            .map(|&i| self.lower_[i as usize])
            .collect();
        self.best_upper_ = self
            .free_variables_
            .iter()
            .map(|&i| self.upper_[i as usize])
            .collect();
    }
    pub fn reset_bounds(&mut self) {
        for (next, &i) in self.free_variables_.iter().enumerate() {
            self.lower_[i as usize] = self.best_lower_[next];
            self.upper_[i as usize] = self.best_upper_[next];
        }
    }
}
