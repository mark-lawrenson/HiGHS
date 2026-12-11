//! Port of `highs/ipm/ipx/model.cc`, `highs/ipm/ipx/model.h`.
//!
//! The pointer arguments of the C++ that may be null are `Option`s; those that
//! the callers never pass null (the model's arrays) are slices.

use super::control::{scientific, textline, Control};
use super::ipx_internal::*;
use super::ipx_status::*;
use super::sparse_matrix::{dot_column, scale_column, scatter_column, transpose, SparseMatrix};
use super::utils::{dot, infnorm};
use crate::ext::pdqsort::pdqsort::pdqsort;
use crate::io::highs_io::c_format_g;

const INFINITY: f64 = f64::INFINITY;

/// `std::max(a, b)`: a unless a < b.
#[inline]
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min(a, b)`: a unless b < a.
#[inline]
fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// The exponent that `std::frexp` stores (0 for zero, infinity and NaN).
fn frexp_exp(x: f64) -> i32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let bits = x.abs().to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        // subnormal: scale into the normal range first
        return frexp_exp(x * 2f64.powi(54)) - 54;
    }
    e - 1022
}

/// `std::ldexp(1.0, e)` for the small exponents used here.
fn ldexp1(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

// valarray's elementwise compound assignments.
fn mul_assign(a: &mut [f64], b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x *= *y;
    }
}
fn div_assign(a: &mut [f64], b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x /= *y;
    }
}

#[derive(Debug, Clone, Default)]
pub struct Model {
    pub dualized_: bool,
    pub num_rows_: Int,
    pub num_cols_: Int,
    pub num_dense_cols_: Int,
    pub nz_dense_: Int,
    pub AI_: SparseMatrix,
    pub AIt_: SparseMatrix,
    pub b_: Vector,
    pub c_: Vector,
    pub lb_: Vector,
    pub ub_: Vector,
    pub norm_bounds_: f64,
    pub norm_c_: f64,
    pub num_constr_: Int,
    pub num_eqconstr_: Int,
    pub num_var_: Int,
    pub num_free_var_: Int,
    pub num_entries_: Int,
    pub boxed_vars_: Vec<Int>,
    pub constr_type_: Vec<u8>,
    pub norm_obj_: f64,
    pub norm_rhs_: f64,
    pub offset_: f64,
    pub scaled_obj_: Vector,
    pub scaled_rhs_: Vector,
    pub scaled_lbuser_: Vector,
    pub scaled_ubuser_: Vector,
    pub A_: SparseMatrix,
    pub flipped_vars_: Vec<Int>,
    pub colscale_: Vector,
    pub rowscale_: Vector,
}

impl Model {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        &mut self,
        control: &Control,
        num_constr: Int,
        num_var: Int,
        Ap: &[Int],
        Ai: &[Int],
        Ax: &[f64],
        rhs: &[f64],
        constr_type: &[u8],
        offset: f64,
        obj: &[f64],
        lbuser: &[f64],
        ubuser: &[f64],
    ) -> Int {
        self.clear();
        let errflag = self.copy_input(num_constr, num_var, Ap, Ai, Ax, rhs, constr_type, offset, obj, lbuser, ubuser);
        if errflag != 0 {
            return errflag;
        }
        let mut s = String::new();
        s += "Input\n";
        s += &format!("{}{}\n", textline("Number of variables:"), self.num_var_);
        s += &format!("{}{}\n", textline("Number of free variables:"), self.num_free_var_);
        s += &format!("{}{}\n", textline("Number of constraints:"), self.num_constr_);
        s += &format!("{}{}\n", textline("Number of equality constraints:"), self.num_eqconstr_);
        s += &format!("{}{}\n", textline("Number of matrix entries:"), self.num_entries_);
        control.h_log(&s);
        self.print_coefficient_range(control);
        self.scale_model(control);

        let mut dualize = control.dualize();
        debug_assert!(dualize == 0 || dualize == -1);
        let dualize_lukas = num_constr > 2 * num_var;
        let dualize_filippo = self.filippo_dualization_test();
        if dualize == -1 {
            dualize = dualize_lukas as Int;
        } else if dualize == -2 {
            dualize = dualize_filippo as Int;
        }
        if dualize != 0 {
            self.load_dual();
        } else {
            self.load_primal();
        }
        self.A_.clear();
        self.AIt_ = transpose(&self.AI_);
        debug_assert!(self.AI_.begin(self.num_cols_ + self.num_rows_) == self.AIt_.begin(self.num_rows_));
        self.find_dense_columns();
        self.norm_c_ = infnorm(&self.c_);
        self.norm_bounds_ = infnorm(&self.b_);
        for &x in &self.lb_ {
            if x.is_finite() {
                self.norm_bounds_ = max(self.norm_bounds_, x.abs());
            }
        }
        for &x in &self.ub_ {
            if x.is_finite() {
                self.norm_bounds_ = max(self.norm_bounds_, x.abs());
            }
        }
        self.print_preprocessing_log(control);
        0
    }

    pub fn filippo_dualization_test(&self) -> bool {
        false
    }

    pub fn get_info(&self, info: &mut Info) {
        info.num_var = self.num_var_;
        info.num_constr = self.num_constr_;
        info.num_entries = self.num_entries_;
        info.num_rows_solver = self.num_rows_;
        info.num_cols_solver = self.num_cols_ + self.num_rows_;
        info.num_entries_solver = self.AI_.entries();
        info.dualized = self.dualized_ as Int;
        info.dense_cols = self.num_dense_cols();
    }

    pub fn empty(&self) -> bool {
        self.cols() == 0
    }

    pub fn clear(&mut self) {
        self.dualized_ = false;
        self.num_rows_ = 0;
        self.num_cols_ = 0;
        self.num_dense_cols_ = 0;
        self.nz_dense_ = 0;
        self.AI_.clear();
        self.AIt_.clear();
        self.b_.clear();
        self.c_.clear();
        self.lb_.clear();
        self.ub_.clear();
        self.norm_bounds_ = 0.0;
        self.norm_c_ = 0.0;
        self.num_constr_ = 0;
        self.num_eqconstr_ = 0;
        self.num_var_ = 0;
        self.num_free_var_ = 0;
        self.num_entries_ = 0;
        self.boxed_vars_.clear();
        self.constr_type_.clear();
        self.norm_obj_ = 0.0;
        self.norm_rhs_ = 0.0;
        self.scaled_obj_.clear();
        self.scaled_rhs_.clear();
        self.scaled_lbuser_.clear();
        self.scaled_ubuser_.clear();
        self.A_.clear();
        self.flipped_vars_.clear();
        self.colscale_.clear();
        self.rowscale_.clear();
    }

    pub fn rows(&self) -> Int {
        self.num_rows_
    }
    pub fn cols(&self) -> Int {
        self.num_cols_
    }
    pub fn num_dense_cols(&self) -> Int {
        self.num_dense_cols_
    }
    pub fn is_dense_column(&self, j: Int) -> bool {
        self.AI_.entries_of(j) >= self.nz_dense_
    }
    pub fn dualized(&self) -> bool {
        self.dualized_
    }
    pub fn ai(&self) -> &SparseMatrix {
        &self.AI_
    }
    pub fn ait(&self) -> &SparseMatrix {
        &self.AIt_
    }
    pub fn offset(&self) -> f64 {
        self.offset_
    }
    /// `b()`; `b(i)` is `b()[i]`, and the same for c, lb and ub.
    pub fn b(&self) -> &Vector {
        &self.b_
    }
    pub fn c(&self) -> &Vector {
        &self.c_
    }
    pub fn lb(&self) -> &Vector {
        &self.lb_
    }
    pub fn ub(&self) -> &Vector {
        &self.ub_
    }
    pub fn norm_bounds(&self) -> f64 {
        self.norm_bounds_
    }
    pub fn norm_c(&self) -> f64 {
        self.norm_c_
    }

    #[allow(clippy::too_many_arguments)]
    pub fn presolve_starting_point(
        &self,
        x_user: Option<&[f64]>,
        slack_user: Option<&[f64]>,
        y_user: Option<&[f64]>,
        z_user: Option<&[f64]>,
        x_solver: &mut Vector,
        y_solver: &mut Vector,
        z_solver: &mut Vector,
    ) {
        let m = self.rows();
        let n = self.cols();
        debug_assert!(x_solver.len() as Int == n + m);
        debug_assert!(y_solver.len() as Int == m);
        debug_assert!(z_solver.len() as Int == n + m);
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let mut x_temp = vec![0.0; nv];
        let mut slack_temp = vec![0.0; nc];
        let mut y_temp = vec![0.0; nc];
        let mut z_temp = vec![0.0; nv];
        if let Some(v) = x_user {
            x_temp.copy_from_slice(&v[..nv]);
        }
        if let Some(v) = slack_user {
            slack_temp.copy_from_slice(&v[..nc]);
        }
        if let Some(v) = y_user {
            y_temp.copy_from_slice(&v[..nc]);
        }
        if let Some(v) = z_user {
            z_temp.copy_from_slice(&v[..nv]);
        }
        self.scale_point(&mut x_temp, &mut slack_temp, &mut y_temp, &mut z_temp);
        self.dualize_basic_solution(&x_temp, &slack_temp, &y_temp, &z_temp, x_solver, y_solver, z_solver);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn presolve_ipm_starting_point(
        &self,
        x_user: Option<&[f64]>,
        xl_user: Option<&[f64]>,
        xu_user: Option<&[f64]>,
        slack_user: Option<&[f64]>,
        y_user: Option<&[f64]>,
        zl_user: Option<&[f64]>,
        zu_user: Option<&[f64]>,
        x_solver: &mut Vector,
        xl_solver: &mut Vector,
        xu_solver: &mut Vector,
        y_solver: &mut Vector,
        zl_solver: &mut Vector,
        zu_solver: &mut Vector,
    ) -> Int {
        let (Some(x_user), Some(xl_user), Some(xu_user), Some(slack_user), Some(y_user), Some(zl_user), Some(zu_user)) =
            (x_user, xl_user, xu_user, slack_user, y_user, zl_user, zu_user)
        else {
            return IPX_ERROR_argument_null;
        };
        if self.dualized_ {
            return IPX_ERROR_not_implemented;
        }
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let mut x_temp = x_user[..nv].to_vec();
        let mut xl_temp = xl_user[..nv].to_vec();
        let mut xu_temp = xu_user[..nv].to_vec();
        let mut slack_temp = slack_user[..nc].to_vec();
        let mut y_temp = y_user[..nc].to_vec();
        let mut zl_temp = zl_user[..nv].to_vec();
        let mut zu_temp = zu_user[..nv].to_vec();
        self.scale_point_ipm(
            &mut x_temp,
            &mut xl_temp,
            &mut xu_temp,
            &mut slack_temp,
            &mut y_temp,
            &mut zl_temp,
            &mut zu_temp,
        );
        for j in 0..nv {
            if !x_temp[j].is_finite() {
                return IPX_ERROR_invalid_vector;
            }
        }
        for j in 0..nv {
            if !(xl_temp[j] >= 0.0)
                || (self.scaled_lbuser_[j] == -INFINITY && xl_temp[j] != INFINITY)
                || (self.scaled_lbuser_[j] != -INFINITY && xl_temp[j] == INFINITY)
            {
                return IPX_ERROR_invalid_vector;
            }
        }
        for j in 0..nv {
            if !(xu_temp[j] >= 0.0)
                || (self.scaled_ubuser_[j] == INFINITY && xu_temp[j] != INFINITY)
                || (self.scaled_ubuser_[j] != INFINITY && xu_temp[j] == INFINITY)
            {
                return IPX_ERROR_invalid_vector;
            }
        }
        for i in 0..nc {
            let ct = self.constr_type_[i];
            if !slack_temp[i].is_finite()
                || (ct == b'=' && !(slack_temp[i] == 0.0))
                || (ct == b'<' && !(slack_temp[i] >= 0.0))
                || (ct == b'>' && !(slack_temp[i] <= 0.0))
            {
                return IPX_ERROR_invalid_vector;
            }
        }
        for i in 0..nc {
            let ct = self.constr_type_[i];
            if !y_temp[i].is_finite() || (ct == b'<' && !(y_temp[i] <= 0.0)) || (ct == b'>' && !(y_temp[i] >= 0.0)) {
                return IPX_ERROR_invalid_vector;
            }
        }
        for j in 0..nv {
            if !(zl_temp[j] >= 0.0 && zl_temp[j] < INFINITY) || (self.scaled_lbuser_[j] == -INFINITY && zl_temp[j] != 0.0)
            {
                return IPX_ERROR_invalid_vector;
            }
        }
        for j in 0..nv {
            if !(zu_temp[j] >= 0.0 && zu_temp[j] < INFINITY) || (self.scaled_ubuser_[j] == INFINITY && zu_temp[j] != 0.0) {
                return IPX_ERROR_invalid_vector;
            }
        }
        self.dualize_ipm_starting_point(
            &x_temp, &xl_temp, &xu_temp, &slack_temp, &y_temp, &zl_temp, &zu_temp, x_solver, xl_solver, xu_solver,
            y_solver, zl_solver, zu_solver,
        );
        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn postsolve_interior_solution(
        &self,
        x_solver: &Vector,
        xl_solver: &Vector,
        xu_solver: &Vector,
        y_solver: &Vector,
        zl_solver: &Vector,
        zu_solver: &Vector,
        x_user: Option<&mut [f64]>,
        xl_user: Option<&mut [f64]>,
        xu_user: Option<&mut [f64]>,
        slack_user: Option<&mut [f64]>,
        y_user: Option<&mut [f64]>,
        zl_user: Option<&mut [f64]>,
        zu_user: Option<&mut [f64]>,
    ) {
        let m = self.rows();
        let n = self.cols();
        debug_assert!(x_solver.len() as Int == n + m);
        debug_assert!(xl_solver.len() as Int == n + m);
        debug_assert!(xu_solver.len() as Int == n + m);
        debug_assert!(y_solver.len() as Int == m);
        debug_assert!(zl_solver.len() as Int == n + m);
        debug_assert!(zu_solver.len() as Int == n + m);
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let mut x_temp = vec![0.0; nv];
        let mut xl_temp = vec![0.0; nv];
        let mut xu_temp = vec![0.0; nv];
        let mut slack_temp = vec![0.0; nc];
        let mut y_temp = vec![0.0; nc];
        let mut zl_temp = vec![0.0; nv];
        let mut zu_temp = vec![0.0; nv];
        self.dualize_back_interior_solution(
            x_solver,
            xl_solver,
            xu_solver,
            y_solver,
            zl_solver,
            zu_solver,
            &mut x_temp,
            &mut xl_temp,
            &mut xu_temp,
            &mut slack_temp,
            &mut y_temp,
            &mut zl_temp,
            &mut zu_temp,
        );
        self.scale_back_interior_solution(
            &mut x_temp,
            &mut xl_temp,
            &mut xu_temp,
            &mut slack_temp,
            &mut y_temp,
            &mut zl_temp,
            &mut zu_temp,
        );
        for (dst, src) in [
            (x_user, &x_temp),
            (xl_user, &xl_temp),
            (xu_user, &xu_temp),
            (slack_user, &slack_temp),
            (y_user, &y_temp),
            (zl_user, &zl_temp),
            (zu_user, &zu_temp),
        ] {
            if let Some(d) = dst {
                d[..src.len()].copy_from_slice(src);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_interior_solution(
        &self,
        x_solver: &Vector,
        xl_solver: &Vector,
        xu_solver: &Vector,
        y_solver: &Vector,
        zl_solver: &Vector,
        zu_solver: &Vector,
        info: &mut Info,
    ) {
        let m = self.rows();
        let n = self.cols();
        debug_assert!(x_solver.len() as Int == n + m);
        debug_assert!(y_solver.len() as Int == m);
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let mut x = vec![0.0; nv];
        let mut xl = vec![0.0; nv];
        let mut xu = vec![0.0; nv];
        let mut slack = vec![0.0; nc];
        let mut y = vec![0.0; nc];
        let mut zl = vec![0.0; nv];
        let mut zu = vec![0.0; nv];
        self.dualize_back_interior_solution(
            x_solver, xl_solver, xu_solver, y_solver, zl_solver, zu_solver, &mut x, &mut xl, &mut xu, &mut slack, &mut y,
            &mut zl, &mut zu,
        );

        let mut rl = vec![0.0; nv];
        for j in 0..nv {
            if self.scaled_lbuser_[j].is_finite() {
                rl[j] = self.scaled_lbuser_[j] - x[j] + xl[j];
            } else {
                debug_assert!(xl[j] == INFINITY);
            }
        }
        let mut ru = vec![0.0; nv];
        for j in 0..nv {
            if self.scaled_ubuser_[j].is_finite() {
                ru[j] = self.scaled_ubuser_[j] - x[j] - xu[j];
            } else {
                debug_assert!(xu[j] == INFINITY);
            }
        }
        let mut rb = vec![0.0; nc];
        self.multiply_with_scaled_matrix(&x, -1.0, &mut rb, b'N');
        for i in 0..nc {
            rb[i] -= slack[i];
        }
        for i in 0..nc {
            rb[i] += self.scaled_rhs_[i];
        }
        let mut rc = vec![0.0; nv];
        self.multiply_with_scaled_matrix(&y, -1.0, &mut rc, b'T');
        for j in 0..nv {
            rc[j] -= zl[j] - zu[j];
        }
        for j in 0..nv {
            rc[j] += self.scaled_obj_[j];
        }
        self.scale_back_residuals(&mut rb, &mut rc, &mut rl, &mut ru);

        let mut presidual = infnorm(&rb);
        presidual = max(presidual, infnorm(&rl));
        presidual = max(presidual, infnorm(&ru));
        let dresidual = infnorm(&rc);

        let pobjective = self.offset_ + dot(&self.scaled_obj_, &x);
        let mut dobjective = self.offset_ + dot(&self.scaled_rhs_, &y);
        for j in 0..nv {
            if self.scaled_lbuser_[j].is_finite() {
                dobjective += self.scaled_lbuser_[j] * zl[j];
            }
            if self.scaled_ubuser_[j].is_finite() {
                dobjective -= self.scaled_ubuser_[j] * zu[j];
            }
        }
        debug_assert!(dobjective.is_finite());
        let objective_gap = (pobjective - dobjective) / (1.0 + 0.5 * (pobjective + dobjective).abs());

        let mut complementarity = 0.0;
        for j in 0..nv {
            if self.scaled_lbuser_[j].is_finite() {
                complementarity += xl[j] * zl[j];
            }
            if self.scaled_ubuser_[j].is_finite() {
                complementarity += xu[j] * zu[j];
            }
        }
        for i in 0..nc {
            complementarity -= y[i] * slack[i];
        }

        self.scale_back_interior_solution(&mut x, &mut xl, &mut xu, &mut slack, &mut y, &mut zl, &mut zu);

        info.abs_presidual = presidual;
        info.abs_dresidual = dresidual;
        info.rel_presidual = presidual / (1.0 + self.norm_rhs_);
        info.rel_dresidual = dresidual / (1.0 + self.norm_obj_);
        info.pobjval = pobjective;
        info.dobjval = dobjective;
        info.rel_objgap = objective_gap;
        info.complementarity = complementarity;
        info.normx = infnorm(&x);
        info.normy = infnorm(&y);
        info.normz = max(infnorm(&zl), infnorm(&zu));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn postsolve_basic_solution(
        &self,
        x_solver: &Vector,
        y_solver: &Vector,
        z_solver: &Vector,
        basic_status_solver: &[Int],
        x_user: Option<&mut [f64]>,
        slack_user: Option<&mut [f64]>,
        y_user: Option<&mut [f64]>,
        z_user: Option<&mut [f64]>,
    ) {
        let m = self.rows();
        let n = self.cols();
        debug_assert!(x_solver.len() as Int == n + m);
        debug_assert!(y_solver.len() as Int == m);
        debug_assert!(z_solver.len() as Int == n + m);
        debug_assert!(basic_status_solver.len() as Int == n + m);
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let mut x_temp = vec![0.0; nv];
        let mut slack_temp = vec![0.0; nc];
        let mut y_temp = vec![0.0; nc];
        let mut z_temp = vec![0.0; nv];
        let mut cbasis_temp = vec![0 as Int; nc];
        let mut vbasis_temp = vec![0 as Int; nv];
        self.dualize_back_basic_solution(x_solver, y_solver, z_solver, &mut x_temp, &mut slack_temp, &mut y_temp, &mut z_temp);
        self.dualize_back_basis(basic_status_solver, &mut cbasis_temp, &mut vbasis_temp);
        self.correct_scaled_basic_solution(
            &mut x_temp,
            &mut slack_temp,
            &mut y_temp,
            &mut z_temp,
            &cbasis_temp,
            &vbasis_temp,
        );
        self.scale_back_basic_solution(&mut x_temp, &mut slack_temp, &mut y_temp, &mut z_temp);
        for (dst, src) in [(x_user, &x_temp), (slack_user, &slack_temp), (y_user, &y_temp), (z_user, &z_temp)] {
            if let Some(d) = dst {
                d[..src.len()].copy_from_slice(src);
            }
        }
    }

    pub fn evaluate_basic_solution(
        &self,
        x_solver: &Vector,
        y_solver: &Vector,
        z_solver: &Vector,
        basic_status_solver: &[Int],
        info: &mut Info,
    ) {
        let m = self.rows();
        let n = self.cols();
        debug_assert!(x_solver.len() as Int == n + m);
        debug_assert!(y_solver.len() as Int == m);
        debug_assert!(z_solver.len() as Int == n + m);
        debug_assert!(basic_status_solver.len() as Int == n + m);
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let mut x = vec![0.0; nv];
        let mut slack = vec![0.0; nc];
        let mut y = vec![0.0; nc];
        let mut z = vec![0.0; nv];
        let mut cbasis = vec![0 as Int; nc];
        let mut vbasis = vec![0 as Int; nv];
        self.dualize_back_basic_solution(x_solver, y_solver, z_solver, &mut x, &mut slack, &mut y, &mut z);
        self.dualize_back_basis(basic_status_solver, &mut cbasis, &mut vbasis);
        self.correct_scaled_basic_solution(&mut x, &mut slack, &mut y, &mut z, &cbasis, &vbasis);

        let pobj = dot(&self.scaled_obj_, &x);

        let mut xinfeas = vec![0.0; nv];
        let mut sinfeas = vec![0.0; nc];
        let mut yinfeas = vec![0.0; nc];
        let mut zinfeas = vec![0.0; nv];
        for j in 0..nv {
            if x[j] < self.scaled_lbuser_[j] {
                xinfeas[j] = x[j] - self.scaled_lbuser_[j];
            }
            if x[j] > self.scaled_ubuser_[j] {
                xinfeas[j] = x[j] - self.scaled_ubuser_[j];
            }
            if vbasis[j] != IPX_nonbasic_lb && z[j] > 0.0 {
                zinfeas[j] = z[j];
            }
            if vbasis[j] != IPX_nonbasic_ub && z[j] < 0.0 {
                zinfeas[j] = z[j];
            }
        }
        for i in 0..nc {
            if self.constr_type_[i] == b'<' {
                if slack[i] < 0.0 {
                    sinfeas[i] = slack[i];
                }
                if y[i] > 0.0 {
                    yinfeas[i] = y[i];
                }
            }
            if self.constr_type_[i] == b'>' {
                if slack[i] > 0.0 {
                    sinfeas[i] = slack[i];
                }
                if y[i] < 0.0 {
                    yinfeas[i] = y[i];
                }
            }
        }

        self.scale_back_basic_solution(&mut x, &mut slack, &mut y, &mut z);
        self.scale_back_basic_solution(&mut xinfeas, &mut sinfeas, &mut yinfeas, &mut zinfeas);

        info.primal_infeas = max(infnorm(&xinfeas), infnorm(&sinfeas));
        info.dual_infeas = max(infnorm(&zinfeas), infnorm(&yinfeas));
        info.objval = pobj;
    }

    pub fn postsolve_basis(&self, basic_status_solver: &[Int], cbasis_user: Option<&mut [Int]>, vbasis_user: Option<&mut [Int]>) {
        let m = self.rows();
        let n = self.cols();
        debug_assert!(basic_status_solver.len() as Int == n + m);
        let mut cbasis_temp = vec![0 as Int; self.num_constr_ as usize];
        let mut vbasis_temp = vec![0 as Int; self.num_var_ as usize];
        self.dualize_back_basis(basic_status_solver, &mut cbasis_temp, &mut vbasis_temp);
        self.scale_back_basis(&mut cbasis_temp, &mut vbasis_temp);
        if let Some(c) = cbasis_user {
            c[..cbasis_temp.len()].copy_from_slice(&cbasis_temp);
        }
        if let Some(v) = vbasis_user {
            v[..vbasis_temp.len()].copy_from_slice(&vbasis_temp);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_input(
        &mut self,
        num_constr: Int,
        num_var: Int,
        Ap: &[Int],
        Ai: &[Int],
        Ax: &[f64],
        rhs: &[f64],
        constr_type: &[u8],
        offset: f64,
        obj: &[f64],
        lbuser: &[f64],
        ubuser: &[f64],
    ) -> Int {
        if num_constr < 0 || num_var <= 0 {
            return IPX_ERROR_invalid_dimension;
        }
        if check_vectors(num_constr, num_var, rhs, constr_type, obj, lbuser, ubuser) != 0 {
            return IPX_ERROR_invalid_vector;
        }
        if check_matrix(num_constr, num_var, Ap, Ai, Ax) != 0 {
            return IPX_ERROR_invalid_matrix;
        }
        let nc = num_constr as usize;
        let nv = num_var as usize;
        self.num_constr_ = num_constr;
        self.num_eqconstr_ = constr_type[..nc].iter().filter(|&&c| c == b'=').count() as Int;
        self.num_var_ = num_var;
        self.num_entries_ = Ap[nv];
        self.num_free_var_ = 0;
        self.boxed_vars_.clear();
        for j in 0..nv {
            if lbuser[j].is_infinite() && ubuser[j].is_infinite() {
                self.num_free_var_ += 1;
            }
            if lbuser[j].is_finite() && ubuser[j].is_finite() {
                self.boxed_vars_.push(j as Int);
            }
        }
        self.constr_type_ = constr_type[..nc].to_vec();
        self.offset_ = offset;
        self.scaled_obj_ = obj[..nv].to_vec();
        self.scaled_rhs_ = rhs[..nc].to_vec();
        self.scaled_lbuser_ = lbuser[..nv].to_vec();
        self.scaled_ubuser_ = ubuser[..nv].to_vec();
        self.A_.load_from_arrays(num_constr, num_var, &Ap[..nv], &Ap[1..], Ai, Ax);

        self.norm_obj_ = infnorm(&self.scaled_obj_);
        self.norm_rhs_ = infnorm(&self.scaled_rhs_);
        for &x in &self.scaled_lbuser_ {
            if x.is_finite() {
                self.norm_rhs_ = max(self.norm_rhs_, x.abs());
            }
        }
        for &x in &self.scaled_ubuser_ {
            if x.is_finite() {
                self.norm_rhs_ = max(self.norm_rhs_, x.abs());
            }
        }
        0
    }

    fn scale_model(&mut self, control: &Control) {
        self.flipped_vars_.clear();
        for j in 0..self.num_var_ as usize {
            if self.scaled_ubuser_[j].is_finite() && self.scaled_lbuser_[j].is_infinite() {
                self.scaled_lbuser_[j] = -self.scaled_ubuser_[j];
                self.scaled_ubuser_[j] = INFINITY;
                scale_column(&mut self.A_, j as Int, -1.0);
                self.scaled_obj_[j] *= -1.0;
                self.flipped_vars_.push(j as Int);
            }
        }
        self.colscale_.clear();
        self.rowscale_.clear();
        if control.scale() >= 1 {
            self.equilibrate_matrix();
        }
        if !self.colscale_.is_empty() {
            debug_assert!(self.colscale_.len() as Int == self.num_var_);
            mul_assign(&mut self.scaled_obj_, &self.colscale_);
            div_assign(&mut self.scaled_lbuser_, &self.colscale_);
            div_assign(&mut self.scaled_ubuser_, &self.colscale_);
        }
        if !self.rowscale_.is_empty() {
            debug_assert!(self.rowscale_.len() as Int == self.num_constr_);
            mul_assign(&mut self.scaled_rhs_, &self.rowscale_);
        }
    }

    fn load_primal(&mut self) {
        self.num_rows_ = self.num_constr_;
        self.num_cols_ = self.num_var_;
        self.dualized_ = false;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;

        self.AI_ = self.A_.clone();
        for i in 0..self.num_constr_ {
            self.AI_.push_back(i, 1.0);
            self.AI_.add_column();
        }
        debug_assert!(self.AI_.cols() == self.num_var_ + self.num_constr_);

        self.b_ = self.scaled_rhs_.clone();
        self.c_ = vec![0.0; nv + nc];
        self.c_[..nv].copy_from_slice(&self.scaled_obj_[..nv]);

        let nn = (self.num_rows_ + self.num_cols_) as usize;
        self.lb_.resize(nn, 0.0);
        self.lb_[..nv].copy_from_slice(&self.scaled_lbuser_[..nv]);
        self.ub_.resize(nn, 0.0);
        self.ub_[..nv].copy_from_slice(&self.scaled_ubuser_[..nv]);
        for i in 0..nc {
            match self.constr_type_[i] {
                b'=' => {
                    self.lb_[nv + i] = 0.0;
                    self.ub_[nv + i] = 0.0;
                }
                b'<' => {
                    self.lb_[nv + i] = 0.0;
                    self.ub_[nv + i] = INFINITY;
                }
                b'>' => {
                    self.lb_[nv + i] = -INFINITY;
                    self.ub_[nv + i] = 0.0;
                }
                _ => {}
            }
        }
    }

    fn load_dual(&mut self) {
        self.num_rows_ = self.num_var_;
        self.num_cols_ = self.num_constr_ + self.boxed_vars_.len() as Int;
        self.dualized_ = true;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        let ncols = self.num_cols_ as usize;
        let nrows = self.num_rows_ as usize;
        for j in 0..nv {
            if self.scaled_ubuser_[j].is_finite() {
                debug_assert!(self.scaled_lbuser_[j].is_finite());
            }
        }

        self.AI_ = transpose(&self.A_);
        for j in 0..nv {
            if self.scaled_ubuser_[j].is_finite() {
                self.AI_.push_back(j as Int, -1.0);
                self.AI_.add_column();
            }
        }
        debug_assert!(self.AI_.cols() == self.num_cols_);
        for i in 0..self.num_rows_ {
            self.AI_.push_back(i, 1.0);
            self.AI_.add_column();
        }

        self.b_ = self.scaled_obj_.clone();
        self.c_.resize(ncols + nrows, 0.0);
        let mut put = 0usize;
        for &x in &self.scaled_rhs_ {
            self.c_[put] = -x;
            put += 1;
        }
        for &x in &self.scaled_ubuser_ {
            if x.is_finite() {
                self.c_[put] = x;
                put += 1;
            }
        }
        debug_assert!(put == ncols);
        for &x in &self.scaled_lbuser_ {
            self.c_[put] = if x.is_finite() { -x } else { 0.0 };
            put += 1;
        }

        self.lb_.resize(ncols + nrows, 0.0);
        self.ub_.resize(ncols + nrows, 0.0);
        for i in 0..nc {
            match self.constr_type_[i] {
                b'=' => {
                    self.lb_[i] = -INFINITY;
                    self.ub_[i] = INFINITY;
                }
                b'<' => {
                    self.lb_[i] = -INFINITY;
                    self.ub_[i] = 0.0;
                }
                b'>' => {
                    self.lb_[i] = 0.0;
                    self.ub_[i] = INFINITY;
                }
                _ => {}
            }
        }
        for j in nc..ncols {
            self.lb_[j] = 0.0;
            self.ub_[j] = INFINITY;
        }
        for j in 0..nv {
            self.lb_[ncols + j] = 0.0;
            self.ub_[ncols + j] = if self.scaled_lbuser_[j].is_finite() { INFINITY } else { 0.0 };
        }
    }

    fn equilibrate_matrix(&mut self) {
        let m = self.A_.rows() as usize;
        let n = self.A_.cols() as usize;
        self.colscale_.clear();
        self.rowscale_.clear();

        const expmin: i32 = 0;
        const expmax: i32 = 3;
        const maxround: Int = 10;

        let A = &mut self.A_;
        let Ap = &A.colptr_;
        let Ai = &A.rowidx_;
        let Ax = &mut A.values_;

        let mut out_of_range = false;
        for p in 0..Ap[n] as usize {
            let exp = frexp_exp(Ax[p].abs());
            if exp < expmin || exp > expmax {
                out_of_range = true;
                break;
            }
        }
        if !out_of_range {
            return;
        }

        let mut colscale = vec![1.0; n];
        let mut rowscale = vec![1.0; m];
        let mut colmax = vec![0.0; n];
        let mut rowmax = vec![0.0; m];
        for _round in 0..maxround {
            rowmax.fill(0.0);
            for j in 0..n {
                colmax[j] = 0.0;
                for p in Ap[j] as usize..Ap[j + 1] as usize {
                    let i = Ai[p] as usize;
                    let xa = Ax[p].abs();
                    colmax[j] = max(colmax[j], xa);
                    rowmax[i] = max(rowmax[i], xa);
                }
            }
            let mut out_of_range = false;
            for i in 0..m {
                let exp = frexp_exp(rowmax[i]);
                rowmax[i] = equilibration_factor(expmin, expmax, exp);
                if rowmax[i] != 1.0 {
                    out_of_range = true;
                    rowscale[i] *= rowmax[i];
                }
            }
            for j in 0..n {
                let exp = frexp_exp(colmax[j]);
                colmax[j] = equilibration_factor(expmin, expmax, exp);
                if colmax[j] != 1.0 {
                    out_of_range = true;
                    colscale[j] *= colmax[j];
                }
            }
            if !out_of_range {
                break;
            }
            for j in 0..n {
                for p in Ap[j] as usize..Ap[j + 1] as usize {
                    Ax[p] *= colmax[j];
                    Ax[p] *= rowmax[Ai[p] as usize];
                }
            }
        }
        self.colscale_ = colscale;
        self.rowscale_ = rowscale;
    }

    fn find_dense_columns(&mut self) {
        self.num_dense_cols_ = 0;
        self.nz_dense_ = self.rows() + 1;

        let ncols = self.num_cols_ as usize;
        let mut colcount = vec![0 as Int; ncols];
        for j in 0..ncols {
            colcount[j] = self.AI_.end(j as Int) - self.AI_.begin(j as Int);
        }
        pdqsort(&mut colcount);
        for j in 1..ncols {
            if colcount[j] > std::cmp::max(40, 10 * colcount[j - 1]) {
                self.num_dense_cols_ = (ncols - j) as Int;
                self.nz_dense_ = colcount[j];
                break;
            }
        }
        if self.num_dense_cols_ > 1000 {
            self.num_dense_cols_ = 0;
            self.nz_dense_ = self.rows() + 1;
        }
    }

    fn print_coefficient_range(&self, control: &Control) {
        let range = |label: &str, lo: f64, hi: f64| {
            format!("{}[{}, {}]\n", textline(label), scientific(lo, 5, 0), scientific(hi, 5, 0))
        };

        let mut amin = INFINITY;
        let mut amax = 0.0;
        for j in 0..self.A_.cols() {
            for p in self.A_.begin(j)..self.A_.end(j) {
                let x = self.A_.value(p);
                if x != 0.0 {
                    amin = min(amin, x.abs());
                    amax = max(amax, x.abs());
                }
            }
        }
        if amin == INFINITY {
            amin = 0.0;
        }
        control.h_log(&range("Matrix range:", amin, amax));

        let mut rhsmin = INFINITY;
        let mut rhsmax = 0.0;
        for &x in &self.scaled_rhs_ {
            if x != 0.0 {
                rhsmin = min(rhsmin, x.abs());
                rhsmax = max(rhsmax, x.abs());
            }
        }
        if rhsmin == INFINITY {
            rhsmin = 0.0;
        }
        control.h_log(&range("RHS range:", rhsmin, rhsmax));

        let mut objmin = INFINITY;
        let mut objmax = 0.0;
        for &x in &self.scaled_obj_ {
            if x != 0.0 {
                objmin = min(objmin, x.abs());
                objmax = max(objmax, x.abs());
            }
        }
        if objmin == INFINITY {
            objmin = 0.0;
        }
        control.h_log(&range("Objective range:", objmin, objmax));

        let mut boundmin = INFINITY;
        let mut boundmax = 0.0;
        for &x in self.scaled_lbuser_.iter().chain(self.scaled_ubuser_.iter()) {
            if x != 0.0 && x.is_finite() {
                boundmin = min(boundmin, x.abs());
                boundmax = max(boundmax, x.abs());
            }
        }
        if boundmin == INFINITY {
            boundmin = 0.0;
        }
        control.h_log(&range("Bounds range:", boundmin, boundmax));
    }

    fn print_preprocessing_log(&self, control: &Control) {
        // std::minmax_element: only the values are used, so which of equal
        // elements it picks does not matter.
        let mut minscale = INFINITY;
        let mut maxscale = 0.0;
        for v in [&self.colscale_, &self.rowscale_] {
            if !v.is_empty() {
                let mut lo = v[0];
                let mut hi = v[0];
                for &x in &v[1..] {
                    if x < lo {
                        lo = x;
                    }
                    if !(x < hi) {
                        hi = x;
                    }
                }
                minscale = min(minscale, lo);
                maxscale = max(maxscale, hi);
            }
        }
        if minscale == INFINITY {
            minscale = 1.0;
        }
        if maxscale == 0.0 {
            maxscale = 1.0;
        }
        let mut s = String::new();
        s += "Preprocessing\n";
        s += &format!("{}{}\n", textline("Dualized model:"), if self.dualized() { "yes" } else { "no" });
        s += &format!("{}{}\n", textline("Number of dense columns:"), self.num_dense_cols());
        control.h_log(&s);
        if control.scale() > 0 {
            control.h_log(&format!(
                "{}[{}, {}]\n",
                textline("Range of scaling factors:"),
                scientific(minscale, 8, 2),
                scientific(maxscale, 8, 2)
            ));
        }
        let mut s = String::new();
        s += &format!("{}{}\n", textline("Scaled cost norm:   "), c_format_g(self.norm_c_, 6));
        s += &format!("{}{}\n", textline("Scaled bounds norm: "), c_format_g(self.norm_bounds_, 6));
        control.h_log(&s);
    }

    /// `ScalePoint(x, slack, y, z)`.
    fn scale_point(&self, x: &mut [f64], slack: &mut [f64], y: &mut [f64], z: &mut [f64]) {
        if !self.colscale_.is_empty() {
            div_assign(x, &self.colscale_);
            mul_assign(z, &self.colscale_);
        }
        if !self.rowscale_.is_empty() {
            div_assign(y, &self.rowscale_);
            mul_assign(slack, &self.rowscale_);
        }
        for &j in &self.flipped_vars_ {
            let j = j as usize;
            x[j] *= -1.0;
            z[j] *= -1.0;
        }
    }

    /// `ScalePoint(x, xl, xu, slack, y, zl, zu)`.
    #[allow(clippy::too_many_arguments)]
    fn scale_point_ipm(
        &self,
        x: &mut [f64],
        xl: &mut [f64],
        xu: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        zl: &mut [f64],
        zu: &mut [f64],
    ) {
        if !self.colscale_.is_empty() {
            div_assign(x, &self.colscale_);
            div_assign(xl, &self.colscale_);
            div_assign(xu, &self.colscale_);
            mul_assign(zl, &self.colscale_);
            mul_assign(zu, &self.colscale_);
        }
        if !self.rowscale_.is_empty() {
            div_assign(y, &self.rowscale_);
            mul_assign(slack, &self.rowscale_);
        }
        for &j in &self.flipped_vars_ {
            let j = j as usize;
            x[j] *= -1.0;
            xl[j] = xu[j];
            xu[j] = INFINITY;
            zl[j] = zu[j];
            zu[j] = 0.0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_back_interior_solution(
        &self,
        x: &mut [f64],
        xl: &mut [f64],
        xu: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        zl: &mut [f64],
        zu: &mut [f64],
    ) {
        if !self.colscale_.is_empty() {
            mul_assign(x, &self.colscale_);
            mul_assign(xl, &self.colscale_);
            mul_assign(xu, &self.colscale_);
            div_assign(zl, &self.colscale_);
            div_assign(zu, &self.colscale_);
        }
        if !self.rowscale_.is_empty() {
            mul_assign(y, &self.rowscale_);
            div_assign(slack, &self.rowscale_);
        }
        for &j in &self.flipped_vars_ {
            let j = j as usize;
            debug_assert!(xl[j].is_finite());
            debug_assert!(xu[j].is_infinite());
            debug_assert!(zu[j] == 0.0);
            x[j] *= -1.0;
            xu[j] = xl[j];
            xl[j] = INFINITY;
            zu[j] = zl[j];
            zl[j] = 0.0;
        }
    }

    fn scale_back_residuals(&self, rb: &mut [f64], rc: &mut [f64], rl: &mut [f64], ru: &mut [f64]) {
        if !self.colscale_.is_empty() {
            div_assign(rc, &self.colscale_);
            mul_assign(rl, &self.colscale_);
            mul_assign(ru, &self.colscale_);
        }
        if !self.rowscale_.is_empty() {
            div_assign(rb, &self.rowscale_);
        }
        for &j in &self.flipped_vars_ {
            let j = j as usize;
            rc[j] *= -1.0;
            debug_assert!(ru[j] == 0.0);
            ru[j] = -rl[j];
            rl[j] = 0.0;
        }
    }

    fn scale_back_basic_solution(&self, x: &mut [f64], slack: &mut [f64], y: &mut [f64], z: &mut [f64]) {
        if !self.colscale_.is_empty() {
            mul_assign(x, &self.colscale_);
            div_assign(z, &self.colscale_);
        }
        if !self.rowscale_.is_empty() {
            mul_assign(y, &self.rowscale_);
            div_assign(slack, &self.rowscale_);
        }
        for &j in &self.flipped_vars_ {
            let j = j as usize;
            x[j] *= -1.0;
            z[j] *= -1.0;
        }
    }

    fn scale_back_basis(&self, _cbasis: &mut [Int], vbasis: &mut [Int]) {
        for &j in &self.flipped_vars_ {
            let j = j as usize;
            debug_assert!(vbasis[j] != IPX_nonbasic_ub);
            if vbasis[j] == IPX_nonbasic_lb {
                vbasis[j] = IPX_nonbasic_ub;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dualize_basic_solution(
        &self,
        x_user: &[f64],
        slack_user: &[f64],
        y_user: &[f64],
        z_user: &[f64],
        x_solver: &mut Vector,
        y_solver: &mut Vector,
        z_solver: &mut Vector,
    ) {
        let m = self.rows() as usize;
        let n = self.cols() as usize;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        if self.dualized_ {
            debug_assert!(nv == m);
            debug_assert!(nc + self.boxed_vars_.len() == n);
            *y_solver = x_user.iter().map(|&v| -v).collect();
            for i in 0..nc {
                z_solver[i] = -slack_user[i];
            }
            for (k, &j) in self.boxed_vars_.iter().enumerate() {
                z_solver[nc + k] = self.c_[nc + k] + y_solver[j as usize];
            }
            for i in 0..m {
                z_solver[n + i] = self.c_[n + i] - y_solver[i];
            }
            x_solver[..nc].copy_from_slice(&y_user[..nc]);
            x_solver[n..n + nv].copy_from_slice(&z_user[..nv]);
            for (k, &j) in self.boxed_vars_.iter().enumerate() {
                let j = j as usize;
                if x_solver[n + j] < 0.0 {
                    x_solver[nc + k] = -x_solver[n + j];
                    x_solver[n + j] = 0.0;
                } else {
                    x_solver[nc + k] = 0.0;
                }
            }
        } else {
            debug_assert!(nc == m);
            debug_assert!(nv == n);
            x_solver[..n].copy_from_slice(&x_user[..n]);
            x_solver[n..n + m].copy_from_slice(&slack_user[..m]);
            y_solver[..m].copy_from_slice(&y_user[..m]);
            z_solver[..n].copy_from_slice(&z_user[..n]);
            for i in 0..m {
                z_solver[n + i] = self.c_[n + i] - y_solver[i];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dualize_ipm_starting_point(
        &self,
        x_user: &[f64],
        xl_user: &[f64],
        xu_user: &[f64],
        slack_user: &[f64],
        y_user: &[f64],
        zl_user: &[f64],
        zu_user: &[f64],
        x_solver: &mut Vector,
        xl_solver: &mut Vector,
        xu_solver: &mut Vector,
        y_solver: &mut Vector,
        zl_solver: &mut Vector,
        zu_solver: &mut Vector,
    ) {
        let m = self.rows() as usize;
        let n = self.cols() as usize;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        if self.dualized_ {
            debug_assert!(false);
        } else {
            debug_assert!(nc == m);
            debug_assert!(nv == n);
            x_solver[..nv].copy_from_slice(&x_user[..nv]);
            x_solver[n..n + nc].copy_from_slice(&slack_user[..nc]);
            xl_solver[..nv].copy_from_slice(&xl_user[..nv]);
            xu_solver[..nv].copy_from_slice(&xu_user[..nv]);
            y_solver[..nc].copy_from_slice(&y_user[..nc]);
            zl_solver[..nv].copy_from_slice(&zl_user[..nv]);
            zu_solver[..nv].copy_from_slice(&zu_user[..nv]);
            for i in 0..m {
                match self.constr_type_[i] {
                    b'=' => {
                        debug_assert!(self.lb_[n + i] == 0.0 && self.ub_[n + i] == 0.0);
                        xl_solver[n + i] = 0.0;
                        xu_solver[n + i] = 0.0;
                        zl_solver[n + i] = 0.0;
                        zu_solver[n + i] = 0.0;
                    }
                    b'<' => {
                        debug_assert!(self.lb_[n + i] == 0.0 && self.ub_[n + i] == INFINITY);
                        xl_solver[n + i] = slack_user[i];
                        xu_solver[n + i] = INFINITY;
                        zl_solver[n + i] = -y_user[i];
                        zu_solver[n + i] = 0.0;
                    }
                    b'>' => {
                        debug_assert!(self.lb_[n + i] == -INFINITY && self.ub_[n + i] == 0.0);
                        xl_solver[n + i] = INFINITY;
                        xu_solver[n + i] = -slack_user[i];
                        zl_solver[n + i] = 0.0;
                        zu_solver[n + i] = y_user[i];
                    }
                    _ => {}
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dualize_back_interior_solution(
        &self,
        x_solver: &[f64],
        xl_solver: &[f64],
        xu_solver: &[f64],
        y_solver: &[f64],
        zl_solver: &[f64],
        zu_solver: &[f64],
        x_user: &mut Vector,
        xl_user: &mut Vector,
        xu_user: &mut Vector,
        slack_user: &mut Vector,
        y_user: &mut Vector,
        zl_user: &mut Vector,
        zu_user: &mut Vector,
    ) {
        let m = self.rows() as usize;
        let n = self.cols() as usize;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        if self.dualized_ {
            debug_assert!(nv == m);
            debug_assert!(nc + self.boxed_vars_.len() == n);
            *x_user = y_solver.iter().map(|&v| -v).collect();
            for i in 0..nc {
                match self.constr_type_[i] {
                    b'=' => y_user[i] = x_solver[i],
                    b'<' => y_user[i] = -xu_solver[i],
                    b'>' => y_user[i] = xl_solver[i],
                    _ => {}
                }
                debug_assert!(y_user[i].is_finite());
            }
            zl_user[..nv].copy_from_slice(&xl_solver[n..n + nv]);
            for j in 0..nv {
                if !self.scaled_lbuser_[j].is_finite() {
                    zl_user[j] = 0.0;
                }
            }
            zu_user.fill(0.0);
            let mut k = nc;
            for &j in &self.boxed_vars_ {
                zu_user[j as usize] = xl_solver[k];
                k += 1;
            }
            debug_assert!(k == n);
            for i in 0..m {
                if self.scaled_lbuser_[i].is_finite() {
                    xl_user[i] = zl_solver[n + i];
                } else {
                    xl_user[i] = INFINITY;
                }
            }
            xu_user.fill(INFINITY);
            k = nc;
            for &j in &self.boxed_vars_ {
                xu_user[j as usize] = zl_solver[k];
                k += 1;
            }
            debug_assert!(k == n);
            for i in 0..nc {
                match self.constr_type_[i] {
                    b'=' => slack_user[i] = 0.0,
                    b'<' => slack_user[i] = zu_solver[i],
                    b'>' => slack_user[i] = -zl_solver[i],
                    _ => {}
                }
            }
        } else {
            debug_assert!(nc == m);
            debug_assert!(nv == n);
            x_user[..nv].copy_from_slice(&x_solver[..nv]);
            for i in 0..m {
                debug_assert!(self.lb_[n + i] == 0.0 || self.lb_[n + i] == -INFINITY);
                debug_assert!(self.ub_[n + i] == 0.0 || self.ub_[n + i] == INFINITY);
                debug_assert!(self.lb_[n + i] == 0.0 || self.ub_[n + i] == 0.0);
                match self.constr_type_[i] {
                    b'=' => y_user[i] = y_solver[i],
                    b'<' => y_user[i] = -zl_solver[n + i],
                    b'>' => y_user[i] = zu_solver[n + i],
                    _ => {}
                }
                debug_assert!(y_user[i].is_finite());
            }
            zl_user[..nv].copy_from_slice(&zl_solver[..nv]);
            zu_user[..nv].copy_from_slice(&zu_solver[..nv]);
            xl_user[..nv].copy_from_slice(&xl_solver[..nv]);
            xu_user[..nv].copy_from_slice(&xu_solver[..nv]);
            for i in 0..m {
                match self.constr_type_[i] {
                    b'=' => slack_user[i] = 0.0,
                    b'<' => slack_user[i] = xl_solver[n + i],
                    b'>' => slack_user[i] = -xu_solver[n + i],
                    _ => {}
                }
                debug_assert!(slack_user[i].is_finite());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dualize_back_basic_solution(
        &self,
        x_solver: &[f64],
        y_solver: &[f64],
        z_solver: &[f64],
        x_user: &mut Vector,
        slack_user: &mut Vector,
        y_user: &mut Vector,
        z_user: &mut Vector,
    ) {
        let m = self.rows() as usize;
        let n = self.cols() as usize;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        if self.dualized_ {
            debug_assert!(nv == m);
            debug_assert!(nc + self.boxed_vars_.len() == n);
            *x_user = y_solver.iter().map(|&v| -v).collect();
            for i in 0..nc {
                slack_user[i] = -z_solver[i];
            }
            y_user[..nc].copy_from_slice(&x_solver[..nc]);
            z_user[..nv].copy_from_slice(&x_solver[n..n + nv]);
            let mut k = nc;
            for &j in &self.boxed_vars_ {
                z_user[j as usize] -= x_solver[k];
                k += 1;
            }
            debug_assert!(k == n);
        } else {
            debug_assert!(nc == m);
            debug_assert!(nv == n);
            x_user[..nv].copy_from_slice(&x_solver[..nv]);
            slack_user[..nc].copy_from_slice(&x_solver[n..n + nc]);
            y_user[..nc].copy_from_slice(&y_solver[..nc]);
            z_user[..nv].copy_from_slice(&z_solver[..nv]);
        }
    }

    fn dualize_back_basis(&self, basic_status_solver: &[Int], cbasis_user: &mut [Int], vbasis_user: &mut [Int]) {
        let m = self.rows() as usize;
        let n = self.cols() as usize;
        let nv = self.num_var_ as usize;
        let nc = self.num_constr_ as usize;
        if self.dualized_ {
            debug_assert!(nv == m);
            debug_assert!(nc + self.boxed_vars_.len() == n);
            for i in 0..nc {
                if basic_status_solver[i] == IPX_basic {
                    cbasis_user[i] = IPX_nonbasic;
                } else {
                    cbasis_user[i] = IPX_basic;
                }
            }
            for j in 0..nv {
                debug_assert!(basic_status_solver[n + j] != IPX_superbasic);
                if basic_status_solver[n + j] == 0 {
                    vbasis_user[j] = if self.scaled_lbuser_[j].is_finite() { IPX_nonbasic_lb } else { IPX_superbasic };
                } else {
                    vbasis_user[j] = IPX_basic;
                }
            }
            let mut k = nc;
            for &j in &self.boxed_vars_ {
                let st = basic_status_solver[k];
                k += 1;
                if st == IPX_basic {
                    debug_assert!(vbasis_user[j as usize] == IPX_basic);
                    vbasis_user[j as usize] = IPX_nonbasic_ub;
                }
            }
        } else {
            debug_assert!(nc == m);
            debug_assert!(nv == n);
            for i in 0..nc {
                debug_assert!(basic_status_solver[n + i] != IPX_superbasic);
                if basic_status_solver[n + i] == IPX_basic {
                    cbasis_user[i] = IPX_basic;
                } else {
                    cbasis_user[i] = IPX_nonbasic;
                }
            }
            vbasis_user[..nv].copy_from_slice(&basic_status_solver[..nv]);
        }
    }

    fn correct_scaled_basic_solution(
        &self,
        x: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        z: &mut [f64],
        cbasis: &[Int],
        vbasis: &[Int],
    ) {
        for j in 0..self.num_var_ as usize {
            if vbasis[j] == IPX_nonbasic_lb {
                x[j] = self.scaled_lbuser_[j];
            }
            if vbasis[j] == IPX_nonbasic_ub {
                x[j] = self.scaled_ubuser_[j];
            }
            if vbasis[j] == IPX_basic {
                z[j] = 0.0;
            }
        }
        for i in 0..self.num_constr_ as usize {
            if cbasis[i] == IPX_nonbasic {
                slack[i] = 0.0;
            }
            if cbasis[i] == IPX_basic {
                y[i] = 0.0;
            }
        }
    }

    fn multiply_with_scaled_matrix(&self, rhs: &[f64], alpha: f64, lhs: &mut [f64], trans: u8) {
        if trans == b't' || trans == b'T' {
            debug_assert!(rhs.len() as Int == self.num_constr_);
            debug_assert!(lhs.len() as Int == self.num_var_);
            if self.dualized() {
                for i in 0..self.num_constr_ {
                    scatter_column(&self.AI_, i, alpha * rhs[i as usize], lhs);
                }
            } else {
                for j in 0..self.num_var_ {
                    lhs[j as usize] += alpha * dot_column(&self.AI_, j, rhs);
                }
            }
        } else {
            debug_assert!(rhs.len() as Int == self.num_var_);
            debug_assert!(lhs.len() as Int == self.num_constr_);
            if self.dualized() {
                for i in 0..self.num_constr_ {
                    lhs[i as usize] += alpha * dot_column(&self.AI_, i, rhs);
                }
            } else {
                for j in 0..self.num_var_ {
                    scatter_column(&self.AI_, j, alpha * rhs[j as usize], lhs);
                }
            }
        }
    }
}

fn check_vectors(m: Int, n: Int, rhs: &[f64], constr_type: &[u8], obj: &[f64], lb: &[f64], ub: &[f64]) -> i32 {
    let (m, n) = (m as usize, n as usize);
    for i in 0..m {
        if !rhs[i].is_finite() {
            return -1;
        }
    }
    for j in 0..n {
        if !obj[j].is_finite() {
            return -2;
        }
    }
    for j in 0..n {
        if !lb[j].is_finite() && lb[j] != -INFINITY {
            return -3;
        }
        if !ub[j].is_finite() && ub[j] != INFINITY {
            return -3;
        }
        if lb[j] > ub[j] {
            return -3;
        }
    }
    for i in 0..m {
        if constr_type[i] != b'=' && constr_type[i] != b'<' && constr_type[i] != b'>' {
            return -4;
        }
    }
    0
}

fn check_matrix(m: Int, n: Int, Ap: &[Int], Ai: &[Int], Ax: &[f64]) -> Int {
    let n = n as usize;
    if Ap[0] != 0 {
        return -5;
    }
    for j in 0..n {
        if Ap[j] > Ap[j + 1] {
            return -5;
        }
    }
    for p in 0..Ap[n] as usize {
        if !Ax[p].is_finite() {
            return -6;
        }
    }
    let mut marked = vec![-1 as Int; m as usize];
    for j in 0..n {
        for p in Ap[j] as usize..Ap[j + 1] as usize {
            let i = Ai[p];
            if i < 0 || i >= m {
                return -7;
            }
            if marked[i as usize] == j as Int {
                return -8;
            }
            marked[i as usize] = j as Int;
        }
    }
    0
}

fn equilibration_factor(expmin: i32, expmax: i32, exp: i32) -> f64 {
    if exp < expmin {
        return ldexp1((expmin - exp + 1) / 2);
    }
    if exp > expmax {
        return ldexp1(-((exp - expmax + 1) / 2));
    }
    1.0
}

pub fn primal_infeasibility(model: &Model, x: &[f64]) -> f64 {
    let lb = model.lb();
    let ub = model.ub();
    debug_assert!(x.len() == lb.len());
    let mut infeas = 0.0;
    for j in 0..x.len() {
        infeas = max(infeas, lb[j] - x[j]);
        infeas = max(infeas, x[j] - ub[j]);
    }
    infeas
}

pub fn dual_infeasibility(model: &Model, x: &[f64], z: &[f64]) -> f64 {
    let lb = model.lb();
    let ub = model.ub();
    debug_assert!(x.len() == lb.len());
    debug_assert!(z.len() == lb.len());
    let mut infeas = 0.0;
    for j in 0..x.len() {
        if x[j] > lb[j] {
            infeas = max(infeas, z[j]);
        }
        if x[j] < ub[j] {
            infeas = max(infeas, -z[j]);
        }
    }
    infeas
}

pub fn primal_residual(model: &Model, x: &[f64]) -> f64 {
    let AIt = model.ait();
    let b = model.b();
    debug_assert!(x.len() as Int == AIt.rows());
    let mut res = 0.0;
    for i in 0..b.len() {
        let r = b[i] - dot_column(AIt, i as Int, x);
        res = max(res, r.abs());
    }
    res
}

pub fn dual_residual(model: &Model, y: &[f64], z: &[f64]) -> f64 {
    let AI = model.ai();
    let c = model.c();
    debug_assert!(y.len() as Int == AI.rows());
    debug_assert!(z.len() as Int == AI.cols());
    let mut res = 0.0;
    for j in 0..c.len() {
        let r = c[j] - z[j] - dot_column(AI, j as Int, y);
        res = max(res, r.abs());
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frexp_matches_c() {
        // frexp(x) = m * 2^e with m in [0.5, 1)
        assert_eq!(frexp_exp(1.0), 1);
        assert_eq!(frexp_exp(0.5), 0);
        assert_eq!(frexp_exp(0.75), 0);
        assert_eq!(frexp_exp(8.0), 4);
        assert_eq!(frexp_exp(7.99), 3);
        assert_eq!(frexp_exp(0.0), 0);
        assert_eq!(frexp_exp(f64::MIN_POSITIVE), -1021);
        assert_eq!(frexp_exp(f64::MIN_POSITIVE / 4.0), -1023);
        assert_eq!(ldexp1(-3), 0.125);
        assert_eq!(equilibration_factor(0, 3, -5), 8.0);
        assert_eq!(equilibration_factor(0, 3, 6), 0.25);
    }
}
