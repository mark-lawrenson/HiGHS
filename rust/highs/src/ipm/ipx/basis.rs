//! Port of `highs/ipm/ipx/basis.cc`, `highs/ipm/ipx/basis.h`.

use super::basiclu_kernel::BasicLuKernel;
use super::basiclu_wrapper::{basiclu_wallclock, BasicLu};
use super::control::{fixed, format_int, format_str, sci2, textline, time, Control};
use super::forrest_tomlin::ForrestTomlin;
use super::guess_basis::guess_basis;
use super::indexed_vector::{dot_indexed, for_each_nonzero, IndexedVector};
use super::ipx_internal::*;
use super::ipx_status::*;
use super::lu_update::LuUpdate;
use super::model::Model;
use super::power_method::power_method;
use super::sparse_matrix::{dot_column, scatter_column, SparseMatrix};
use super::symbolic_invert::symbolic_invert;
use super::timer::Timer;
use super::utils::{all_finite, find_max_abs};
use crate::io::highs_io::c_format_g;
use std::cell::RefCell;

const INFINITY: f64 = f64::INFINITY;

#[inline]
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasicStatus {
    NONBASIC_FIXED = -2,
    NONBASIC = -1,
    BASIC = 0,
    BASIC_FREE = 1,
}
pub use BasicStatus::*;

/// The basis: the basic columns in basis_, and for each column j its position
/// map2basis_[j] (-1 nonbasic, -2 nonbasic fixed, p+m basic free).
pub struct Basis {
    /// Point to the Control and Model the owner (LpSolver) keeps alive at
    /// fixed addresses for as long as the basis exists.
    control_: *const Control,
    model_: *const Model,
    pub basis_: Vec<Int>,
    pub map2basis_: Vec<Int>,
    lu_: RefCell<Box<dyn LuUpdate>>,
    pub factorization_is_fresh_: bool,
    pub num_factorizations_: Int,
    pub num_updates_: Int,
    pub num_ftran_: Int,
    pub num_btran_: Int,
    pub num_ftran_sparse_: Int,
    pub num_btran_sparse_: Int,
    pub time_ftran_: f64,
    pub time_btran_: f64,
    pub time_update_: f64,
    pub time_factorize_: f64,
    pub fill_factors_: Vec<f64>,
    pub sum_ftran_density_: f64,
    pub sum_btran_density_: f64,
}

impl Basis {
    const kBasisRepairThreshold: f64 = 1e5;
    const kMaxBasisRepair: Int = 200;

    /// control and model must outlive the basis at fixed addresses.
    pub fn new(control: &Control, model: &Model) -> Self {
        let m = model.rows();
        let n = model.cols();
        let lu: Box<dyn LuUpdate> = if control.lu_kernel() <= 0 {
            Box::new(BasicLu::new(control, m))
        } else {
            Box::new(ForrestTomlin::new(control, m, Box::new(BasicLuKernel::default())))
        };
        let mut b = Basis {
            control_: control as *const Control,
            model_: model as *const Model,
            basis_: vec![0; m as usize],
            map2basis_: vec![0; (n + m) as usize],
            lu_: RefCell::new(lu),
            factorization_is_fresh_: false,
            num_factorizations_: 0,
            num_updates_: 0,
            num_ftran_: 0,
            num_btran_: 0,
            num_ftran_sparse_: 0,
            num_btran_sparse_: 0,
            time_ftran_: 0.0,
            time_btran_: 0.0,
            time_update_: 0.0,
            time_factorize_: 0.0,
            fill_factors_: vec![],
            sum_ftran_density_: 0.0,
            sum_btran_density_: 0.0,
        };
        b.lu_.get_mut().set_pivottol(control.lu_pivottol());
        b.set_to_slack_basis();
        b
    }

    #[inline]
    fn control(&self) -> &Control {
        // SAFETY: see the field.
        unsafe { &*self.control_ }
    }
    #[inline]
    pub fn model(&self) -> &Model {
        // SAFETY: see the field.
        unsafe { &*self.model_ }
    }
    /// The model with a lifetime not tied to self, for methods that also
    /// change self.
    #[inline]
    fn model_ref<'b>(&self) -> &'b Model {
        // SAFETY: see the field.
        unsafe { &*self.model_ }
    }
    #[inline]
    fn control_ref<'b>(&self) -> &'b Control {
        // SAFETY: see the field.
        unsafe { &*self.control_ }
    }

    /// `operator[](p)`: the column at position p.
    #[inline]
    pub fn at(&self, p: Int) -> Int {
        self.basis_[p as usize]
    }

    #[inline]
    pub fn status_of(&self, j: Int) -> BasicStatus {
        let m = self.model().rows();
        let p = self.map2basis_[j as usize];
        debug_assert!(p >= -2 && p < 2 * m);
        if p < 0 {
            if p == -1 { NONBASIC } else { NONBASIC_FIXED }
        } else if p < m {
            BASIC
        } else {
            BASIC_FREE
        }
    }
    #[inline]
    pub fn position_of(&self, j: Int) -> Int {
        let m = self.model().rows();
        let p = self.map2basis_[j as usize];
        debug_assert!(p >= -2 && p < 2 * m);
        if p < 0 { -1 } else if p < m { p } else { p - m }
    }
    #[inline]
    pub fn is_basic(&self, j: Int) -> bool {
        let s = self.status_of(j);
        s == BASIC || s == BASIC_FREE
    }
    #[inline]
    pub fn is_nonbasic(&self, j: Int) -> bool {
        let s = self.status_of(j);
        s == NONBASIC || s == NONBASIC_FIXED
    }

    pub fn fix_nonbasic_variable(&mut self, j: Int) {
        if self.status_of(j) == NONBASIC_FIXED {
            return;
        }
        debug_assert!(self.status_of(j) == NONBASIC);
        debug_assert!(self.map2basis_[j as usize] == -1);
        self.map2basis_[j as usize] = -2;
    }

    pub fn free_basic_variable(&mut self, j: Int) {
        let m = self.model().rows();
        if self.status_of(j) == BASIC_FREE {
            return;
        }
        debug_assert!(self.status_of(j) == BASIC);
        debug_assert!(self.map2basis_[j as usize] >= 0 && self.map2basis_[j as usize] < m);
        self.map2basis_[j as usize] += m;
    }

    pub fn unfix_variables(&mut self) {
        for v in self.map2basis_.iter_mut() {
            if *v == -2 {
                *v = -1;
            }
        }
    }

    pub fn unfree_variables(&mut self) {
        let m = self.model().rows();
        for v in self.map2basis_.iter_mut() {
            if *v >= m {
                *v -= m;
            }
        }
    }

    pub fn set_to_slack_basis(&mut self) {
        let m = self.model().rows();
        let n = self.model().cols();
        for i in 0..m {
            self.basis_[i as usize] = n + i;
        }
        for j in 0..n {
            self.map2basis_[j as usize] = -1;
        }
        for i in 0..m {
            self.map2basis_[(n + i) as usize] = i;
        }
        let err = self.factorize(false);
        debug_assert!(err == 0);
    }

    /// `Factorize(allow_timeout)`: 0, IPX_ERROR_basis_singular (singular
    /// columns were replaced by slacks) or IPX_ERROR_time_interrupt.
    pub fn factorize(&mut self, allow_timeout: bool) -> Int {
        let model = self.model_ref();
        let control = self.control_ref();
        let m = model.rows() as usize;
        let AI = model.ai();
        let timer = Timer::new(0.0);

        let mut begin = vec![0 as Int; m];
        let mut end = vec![0 as Int; m];
        let mut basis_num_nz: Int = 0;
        for i in 0..m {
            debug_assert!(self.basis_[i] >= 0);
            begin[i] = AI.begin(self.basis_[i]);
            end[i] = AI.end(self.basis_[i]);
            basis_num_nz += end[i] - begin[i];
        }
        control.h_interval_log(&format!(
            "    Start  factorization {}: nonzeros in basis = {}{}{}\n",
            format_int(self.num_factorizations_ + 1, 3),
            format_int(basis_num_nz, 9),
            format_str("", 14),
            time(control.elapsed())
        ));
        let mut err = 0;
        loop {
            let highs_time_limit = control.time_limit();
            debug_assert!(highs_time_limit >= 0.0);
            self.lu_.get_mut().time_start(lu_time());
            let mut basiclu_time_limit = INFINITY;
            if allow_timeout && highs_time_limit < INFINITY {
                basiclu_time_limit = highs_time_limit - control.elapsed();
                if basiclu_time_limit <= 0.0 {
                    return IPX_ERROR_time_interrupt;
                }
            }
            self.lu_.get_mut().time_limit(basiclu_time_limit);
            let flag = self.lu_.get_mut().factorize(&begin, &end, &AI.rowidx_, &AI.values_, false);
            if flag == IPX_ERROR_time_interrupt {
                return flag;
            }
            self.num_factorizations_ += 1;
            let ff = self.lu_.get_mut().fill_factor();
            self.fill_factors_.push(ff);
            if flag & 2 != 0 {
                self.adapt_to_singular_factorization();
                err = IPX_ERROR_basis_singular;
                break;
            }
            if (flag & 1) != 0 && self.tighten_lu_pivot_tol() {
                // The factorization was numerically unstable and we managed
                // to tighten the pivot tolerance; try again.
                continue;
            }
            if flag & 1 != 0 {
                control.debug(
                    3,
                    &format!(
                        " LU factorization unstable with pivot tolerance {}\n",
                        c_format_g(self.lu_.get_mut().pivottol(), 6)
                    ),
                );
            }
            break;
        }
        self.time_factorize_ += timer.elapsed();
        self.factorization_is_fresh_ = true;
        control.h_interval_log(&format!(
            "    Finish factorization {}: fill factor = {}{}{}\n",
            format_int(self.num_factorizations_, 3),
            fixed(self.lu_.get_mut().fill_factor(), 6, 2),
            format_str("", 23),
            time(control.elapsed())
        ));
        err
    }

    pub fn factorization_is_fresh(&self) -> bool {
        self.factorization_is_fresh_
    }

    pub fn get_lu_factors(
        &self,
        L: Option<&mut SparseMatrix>,
        U: Option<&mut SparseMatrix>,
        rowperm: Option<&mut [Int]>,
        colperm: Option<&mut [Int]>,
    ) {
        debug_assert!(self.factorization_is_fresh());
        self.lu_.borrow_mut().get_factors(L, U, rowperm, colperm, None);
    }

    /// `SolveDense(rhs, lhs, trans)`. BASICLU allows rhs and lhs to be the
    /// same array; callers that pass the same vector use solve_dense_inplace.
    pub fn solve_dense(&self, rhs: &[f64], lhs: &mut [f64], trans: u8) {
        self.lu_.borrow_mut().solve_dense(rhs, lhs, trans);
    }

    /// `SolveDense(x, x, trans)`.
    pub fn solve_dense_inplace(&self, x: &mut [f64], trans: u8) {
        let rhs = x.to_vec();
        self.solve_dense(&rhs, x, trans);
    }

    /// `SolveForUpdate(j, lhs)`.
    pub fn solve_for_update_into(&mut self, j: Int, lhs: &mut IndexedVector) {
        let p = self.position_of(j);
        let timer = Timer::new(0.0);
        let model = self.model_ref();
        let dim = model.rows();
        debug_assert!(dim > 0);
        if p < 0 {
            let AI = model.ai();
            let begin = AI.begin(j) as usize;
            let end = AI.end(j) as usize;
            let nz = (end - begin) as Int;
            self.lu_.get_mut().ftran_for_update(nz, &AI.rowidx_[begin..end], &AI.values_[begin..end], Some(&mut *lhs));
            self.num_ftran_ += 1;
            let density = (1.0 * lhs.nnz() as f64) / dim as f64;
            self.sum_ftran_density_ += density;
            if lhs.sparse() {
                self.num_ftran_sparse_ += 1;
            }
            self.time_ftran_ += timer.elapsed();
        } else {
            self.lu_.get_mut().btran_for_update(p, Some(&mut *lhs));
            self.num_btran_ += 1;
            let density = (1.0 * lhs.nnz() as f64) / dim as f64;
            self.sum_btran_density_ += density;
            if lhs.sparse() {
                self.num_btran_sparse_ += 1;
            }
            self.time_btran_ += timer.elapsed();
        }
    }

    /// `SolveForUpdate(j)`.
    pub fn solve_for_update(&mut self, j: Int) {
        let p = self.position_of(j);
        let timer = Timer::new(0.0);
        if p < 0 {
            let AI = self.model_ref().ai();
            let begin = AI.begin(j) as usize;
            let end = AI.end(j) as usize;
            let nz = (end - begin) as Int;
            self.lu_.get_mut().ftran_for_update(nz, &AI.rowidx_[begin..end], &AI.values_[begin..end], None);
            self.time_ftran_ += timer.elapsed();
        } else {
            self.lu_.get_mut().btran_for_update(p, None);
            self.time_btran_ += timer.elapsed();
        }
    }

    pub fn tableau_row(&mut self, jb: Int, btran: &mut IndexedVector, row: &mut IndexedVector, ignore_fixed: bool) {
        let model = self.model_ref();
        let m = model.rows();
        let n = model.cols();
        debug_assert!(self.is_basic(jb));
        self.solve_for_update_into(jb, btran);

        // Estimate if the tableau row is sparse.
        let mut is_sparse = btran.sparse();
        if is_sparse {
            let AIt = model.ait();
            let mut nz: Int = 0;
            for k in 0..btran.nnz() as usize {
                let i = btran.pattern()[k];
                nz += AIt.end(i) - AIt.begin(i);
            }
            nz /= 2; // guess for the cancellation of basic columns
            if nz as f64 > kHypersparseThreshold * n as f64 {
                is_sparse = false;
            }
        }

        if is_sparse {
            // Row-wise: AIt is the transpose of AI. Mark the columns of the
            // pattern by subtracting 2 from map2basis_ and undo it after.
            let AIt = model.ait();
            let Ati = &AIt.rowidx_;
            let Atx = &AIt.values_;
            row.set_to_zero();
            let mut nz: usize = 0;
            for k in 0..btran.nnz() as usize {
                let i = btran.pattern()[k];
                let temp = btran[i];
                let begin = AIt.begin(i) as usize;
                let end = AIt.end(i) as usize;
                for p in begin..end {
                    let j = Ati[p] as usize;
                    if self.map2basis_[j] == -1 || (self.map2basis_[j] == -2 && !ignore_fixed) {
                        self.map2basis_[j] -= 2;
                        row.pattern_mut()[nz] = j as Int;
                        nz += 1;
                    }
                    if self.map2basis_[j] < -2 {
                        row[j as Int] += temp * Atx[p];
                    }
                }
            }
            for k in 0..nz {
                let j = row.pattern()[k] as usize;
                self.map2basis_[j] += 2;
            }
            row.set_nnz(nz as Int);
        } else {
            // Column-wise.
            let AI = model.ai();
            let Ai = &AI.rowidx_;
            let Ax = &AI.values_;
            for j in 0..n + m {
                let mut result = 0.0;
                let st = self.map2basis_[j as usize];
                if st == -1 || (st == -2 && !ignore_fixed) {
                    let begin = AI.begin(j) as usize;
                    let end = AI.end(j) as usize;
                    for p in begin..end {
                        result += Ax[p] * btran[Ai[p]];
                    }
                }
                row[j] = result;
            }
            row.invalidate_pattern();
        }
    }

    /// `ExchangeIfStable(jb, jn, tableau_entry, sys, &exchanged)`.
    pub fn exchange_if_stable(
        &mut self,
        jb: Int,
        jn: Int,
        tableau_entry: f64,
        sys: i32,
        exchanged: &mut bool,
    ) -> Int {
        debug_assert!(self.is_basic(jb));
        debug_assert!(self.is_nonbasic(jn));
        if sys > 0 {
            self.solve_for_update(jn);
        }
        if sys < 0 {
            self.solve_for_update(jb);
        }

        // Update the LU factorization. If the update is not stable,
        // refactorize instead (after tightening the pivot tolerance if the
        // factorization was fresh).
        *exchanged = false;
        let timer = Timer::new(0.0);
        let err = self.lu_.get_mut().update(tableau_entry);
        self.time_update_ += timer.elapsed();
        if err != 0 {
            if self.factorization_is_fresh() && !self.tighten_lu_pivot_tol() {
                return IPX_ERROR_basis_too_ill_conditioned;
            }
            let u = self.lu_.get_mut().updates();
            self.control().debug(3, &format!(" stability check forced refactorization after {} updates\n", u - 1));
            return self.factorize(true);
        }

        let ib = self.position_of(jb);
        debug_assert!(self.basis_[ib as usize] == jb);
        self.basis_[ib as usize] = jn;
        self.map2basis_[jn as usize] = ib;
        self.map2basis_[jb as usize] = -1;
        self.num_updates_ += 1;
        self.factorization_is_fresh_ = false;
        *exchanged = true;

        if self.lu_.get_mut().need_fresh_factorization() {
            return self.factorize(true);
        }
        0
    }

    pub fn compute_basic_solution(&self, x: &mut [f64], y: &mut Vector, z: &mut [f64]) {
        let model = self.model();
        let m = model.rows() as usize;
        let n = model.cols() as usize;
        let b = model.b();
        let c = model.c();
        let AI = model.ai();

        // Compute x[basic] so that Ax=b. Use y as workspace.
        *y = b.clone();
        for j in 0..n + m {
            if self.is_nonbasic(j as Int) {
                scatter_column(AI, j as Int, -x[j], y);
            }
        }
        self.solve_dense_inplace(y, b'N');
        for p in 0..m {
            x[self.basis_[p] as usize] = y[p];
        }

        // Compute y and z[nonbasic] so that AI'y+z=c.
        for p in 0..m {
            let bp = self.basis_[p] as usize;
            y[p] = c[bp] - z[bp];
        }
        self.solve_dense_inplace(y, b'T');
        for j in 0..n + m {
            if self.is_nonbasic(j as Int) {
                z[j] = c[j] - dot_column(AI, j as Int, y);
            }
        }
    }

    pub fn construct_basis_from_weights(&mut self, colscale: &[f64], info: &mut Info) {
        let control = self.control_ref();
        info.errflag = 0;
        info.dependent_rows = 0;
        info.dependent_cols = 0;

        if control.crash_basis() != 0 {
            let mut interrupt = false;
            self.crash_basis(colscale, &mut interrupt);
            if interrupt {
                info.errflag = IPX_ERROR_time_interrupt;
                return;
            }
            if control.debug_enabled(1) {
                control.debug(
                    1,
                    &format!("{}{}\n", textline("Minimum singular value of crash basis:"), sci2(self.min_singular_value())),
                );
            }
            self.repair(info, &mut interrupt);
            if info.errflag != 0 {
                return;
            }
            if interrupt {
                info.errflag = IPX_ERROR_time_interrupt;
                return;
            }
            if info.basis_repairs < 0 {
                control.h_log(" discarding crash basis\n");
                self.set_to_slack_basis();
            } else if info.basis_repairs > 0 && control.debug_enabled(1) {
                control.debug(
                    1,
                    &format!(
                        "{}{}\n",
                        textline("Minimum singular value of repaired crash basis:"),
                        sci2(self.min_singular_value())
                    ),
                );
            }
        } else {
            self.set_to_slack_basis();
        }
        self.pivot_free_variables_into_basis(colscale, info);
        if info.errflag != 0 {
            return;
        }
        self.pivot_fixed_variables_out_of_basis(colscale, info);
        if info.errflag != 0 {
            return;
        }
    }

    pub fn min_singular_value(&self) -> f64 {
        let m = self.model().rows() as usize;
        let mut v = vec![0.0; m];
        let lambda = power_method(
            |x: &[f64], fx: &mut [f64]| {
                self.solve_dense(x, fx, b'N');
                self.solve_dense_inplace(fx, b'T');
            },
            &mut v,
        );
        (1.0 / lambda).sqrt()
    }

    pub fn symbolic_invert(&self, rowcounts: Option<&mut [Int]>, colcounts: Option<&mut [Int]>) {
        symbolic_invert(self.model(), &self.basis_, rowcounts, colcounts);
    }

    pub fn density_inverse(&self) -> f64 {
        let m = self.model().rows() as usize;
        let mut rowcounts = vec![0 as Int; m];
        self.symbolic_invert(Some(&mut rowcounts), None);
        // Accumulate rowcounts[i]/m to avoid overflow.
        let mut density = 0.0;
        for i in 0..m {
            density += 1.0 * rowcounts[i] as f64 / m as f64;
        }
        density / m as f64
    }

    pub fn factorizations(&self) -> Int {
        self.num_factorizations_
    }
    pub fn updates_total(&self) -> Int {
        self.num_updates_
    }
    pub fn frac_ftran_sparse(&self) -> f64 {
        1.0 * self.num_ftran_sparse_ as f64 / self.num_ftran_ as f64
    }
    pub fn frac_btran_sparse(&self) -> f64 {
        1.0 * self.num_btran_sparse_ as f64 / self.num_btran_ as f64
    }
    pub fn time_factorize(&self) -> f64 {
        self.time_factorize_
    }
    pub fn time_ftran(&self) -> f64 {
        self.time_ftran_
    }
    pub fn time_btran(&self) -> f64 {
        self.time_btran_
    }
    pub fn time_update(&self) -> f64 {
        self.time_update_
    }
    pub fn mean_fill(&self) -> f64 {
        if self.fill_factors_.is_empty() {
            return 0.0;
        }
        let mut mean = 1.0;
        let num_factors = self.fill_factors_.len() as Int;
        for &f in &self.fill_factors_ {
            mean *= f.powf(1.0 / num_factors as f64);
        }
        mean
    }
    pub fn max_fill(&self) -> f64 {
        if self.fill_factors_.is_empty() {
            return 0.0;
        }
        // std::max_element: the first of the largest
        let mut best = self.fill_factors_[0];
        for &f in &self.fill_factors_[1..] {
            if best < f {
                best = f;
            }
        }
        best
    }

    fn adapt_to_singular_factorization(&mut self) -> Int {
        let m = self.model().rows() as usize;
        let n = self.model().cols();
        let mut rowperm = vec![0 as Int; m];
        let mut colperm = vec![0 as Int; m];
        let mut dependent_cols: Vec<Int> = vec![];
        self.lu_.get_mut().get_factors(None, None, Some(&mut rowperm), Some(&mut colperm), Some(&mut dependent_cols));
        for &k in &dependent_cols {
            // Column p of the basis was replaced by the unit column for row i.
            let p = colperm[k as usize];
            let i = rowperm[k as usize];
            let jb = self.basis_[p as usize];
            let jn = n + i;
            debug_assert!(self.map2basis_[jn as usize] < 0);
            self.basis_[p as usize] = jn;
            self.map2basis_[jn as usize] = p;
            if jb >= 0 {
                self.map2basis_[jb as usize] = -1;
            }
        }
        dependent_cols.len() as Int
    }

    fn tighten_lu_pivot_tol(&mut self) -> bool {
        let lu = self.lu_.get_mut();
        let tol = lu.pivottol();
        if tol <= 0.05 {
            lu.set_pivottol(0.1);
        } else if tol <= 0.25 {
            lu.set_pivottol(0.3);
        } else if tol <= 0.5 {
            lu.set_pivottol(0.9);
        } else {
            return false;
        }
        let s = format!(" LU pivot tolerance tightened to {}\n", c_format_g(lu.pivottol(), 6));
        self.control().h_log(&s);
        true
    }

    fn crash_basis(&mut self, colweights: &[f64], interrupt: &mut bool) {
        let m = self.model().rows() as usize;
        let cols_guessed = guess_basis(self.control_ref(), self.model_ref(), colweights, interrupt);
        if *interrupt {
            return;
        }
        debug_assert!(cols_guessed.len() <= m);
        debug_assert!(cols_guessed.len() == m);
        self.basis_.fill(-1);
        self.map2basis_.fill(-1);
        for (k, &j) in cols_guessed.iter().enumerate() {
            self.basis_[k] = j;
            debug_assert!(self.map2basis_[j as usize] == -1);
            self.map2basis_[j as usize] = k as Int;
        }
        let mut num_dropped: Int = 0;
        self.crash_factorize(Some(&mut num_dropped), interrupt);
        if *interrupt {
            return;
        }
        self.control().debug(
            1,
            &format!("{}{}\n", textline("Number of columns dropped from guessed basis:"), num_dropped),
        );
    }

    fn repair(&mut self, info: &mut Info, interrupt: &mut bool) {
        let m = self.model().rows() as usize;
        let n = self.model().cols();
        let mut work = vec![0.0; m];
        info.basis_repairs = 0;

        loop {
            info.errflag = self.control().interrupt_check(-1);
            if info.errflag != 0 {
                return;
            }
            let (pmax, imax, pivot) = inverse_search(self, &mut work);
            if pmax < 0 || imax < 0 || !pivot.is_finite() {
                info.basis_repairs = -1;
                break;
            }
            if pivot.abs() < Self::kBasisRepairThreshold {
                break;
            }
            let jb = self.basis_[pmax as usize];
            let jn = n + imax;
            if !self.is_nonbasic(jn) {
                info.basis_repairs = -2;
                break;
            }
            if info.basis_repairs >= Self::kMaxBasisRepair {
                info.basis_repairs = -3;
                break;
            }
            self.solve_for_update(jb);
            self.solve_for_update(jn);
            self.crash_exchange(jb, jn, pivot, 0, None, interrupt);
            if *interrupt {
                return;
            }
            info.basis_repairs += 1;
            self.control().debug(3, &format!(" basis repair: |pivot| = {}\n", sci2(pivot.abs())));
        }
    }

    fn crash_factorize(&mut self, num_dropped: Option<&mut Int>, interrupt: &mut bool) {
        let model = self.model_ref();
        let control = self.control_ref();
        let m = model.rows() as usize;
        let AI = model.ai();
        let timer = Timer::new(0.0);

        let mut begin = vec![0 as Int; m];
        let mut end = vec![0 as Int; m];
        for i in 0..m {
            if self.basis_[i] >= 0 {
                begin[i] = AI.begin(self.basis_[i]);
                end[i] = AI.end(self.basis_[i]);
            } else {
                begin[i] = 0;
                end[i] = 0;
            }
        }
        let highs_time_limit = control.time_limit();
        debug_assert!(highs_time_limit >= 0.0);
        self.lu_.get_mut().time_start(lu_time());
        let mut basiclu_time_limit = INFINITY;
        if highs_time_limit < INFINITY {
            basiclu_time_limit = highs_time_limit - control.elapsed();
            if basiclu_time_limit <= 0.0 {
                *interrupt = true;
                return;
            }
        }
        self.lu_.get_mut().time_limit(basiclu_time_limit);
        let flag = self.lu_.get_mut().factorize(&begin, &end, &AI.rowidx_, &AI.values_, true);
        if flag == IPX_ERROR_time_interrupt {
            *interrupt = true;
            return;
        }
        self.num_factorizations_ += 1;
        let ff = self.lu_.get_mut().fill_factor();
        self.fill_factors_.push(ff);
        let mut ndropped: Int = 0;
        if flag & 2 != 0 {
            ndropped = self.adapt_to_singular_factorization();
        }
        if let Some(d) = num_dropped {
            *d = ndropped;
        }
        self.time_factorize_ += timer.elapsed();
        self.factorization_is_fresh_ = true;
        debug_assert!(self.basis_.iter().all(|&j| j >= 0));
    }

    fn crash_exchange(
        &mut self,
        jb: Int,
        jn: Int,
        tableau_entry: f64,
        sys: i32,
        mut num_dropped: Option<&mut Int>,
        interrupt: &mut bool,
    ) {
        debug_assert!(self.is_basic(jb));
        debug_assert!(self.is_nonbasic(jn));
        if sys > 0 {
            self.solve_for_update(jn);
        }
        if sys < 0 {
            self.solve_for_update(jb);
        }

        let ib = self.position_of(jb);
        debug_assert!(self.basis_[ib as usize] == jb);
        self.basis_[ib as usize] = jn;
        self.map2basis_[jn as usize] = ib;
        self.map2basis_[jb as usize] = -1;
        self.num_updates_ += 1;
        self.factorization_is_fresh_ = false;
        if let Some(d) = num_dropped.as_deref_mut() {
            *d = 0;
        }

        let timer = Timer::new(0.0);
        let err = self.lu_.get_mut().update(tableau_entry);
        self.time_update_ += timer.elapsed();
        if err != 0 || self.lu_.get_mut().need_fresh_factorization() {
            self.control().debug(3, " refactorization required in CrashExchange()\n");
            self.crash_factorize(num_dropped, interrupt);
            if *interrupt {
                return;
            }
        }
    }

    fn pivot_free_variables_into_basis(&mut self, colweights: &[f64], info: &mut Info) {
        let model = self.model_ref();
        let control = self.control_ref();
        let m = model.rows();
        let n = model.cols();
        let mut ftran = IndexedVector::new(m);
        let dependency_tol = max(0.0, control.dependency_tol());
        info.errflag = 0;
        info.dependent_cols = 0;
        let mut stability_pivots: Int = 0;

        // Maintain a stack of free nonbasic variables.
        let mut remaining: Vec<Int> = vec![];
        for j in 0..(n + m) as usize {
            if colweights[j].is_infinite() && self.map2basis_[j] < 0 {
                remaining.push(j as Int);
            }
        }
        control.debug(1, &format!("{}{}\n", textline("Number of free variables nonbasic:"), remaining.len()));

        control.reset_print_interval();
        while let Some(&jn) = remaining.last() {
            debug_assert!(colweights[jn as usize].is_infinite());
            debug_assert!(self.map2basis_[jn as usize] < 0);
            info.errflag = control.interrupt_check(-1);
            if info.errflag != 0 {
                return;
            }
            self.solve_for_update_into(jn, &mut ftran);
            let mut pmax: Int = -1;
            let mut pmax_nonfree: Int = -1;
            let mut fmax = 0.0;
            let mut fmax_nonfree = 0.0;
            {
                let basis_ = &self.basis_;
                for_each_nonzero(&ftran, |p, f| {
                    let f = f.abs();
                    if f > fmax {
                        fmax = f;
                        pmax = p;
                    }
                    if !colweights[basis_[p as usize] as usize].is_infinite() && f > fmax_nonfree {
                        fmax_nonfree = f;
                        pmax_nonfree = p;
                    }
                });
            }
            if fmax > 4.0 && fmax_nonfree < 1.0 {
                // Exchange with a free basic variable for stability; jb is
                // then free and nonbasic, so push it on the stack.
                let jb = self.basis_[pmax as usize];
                debug_assert!(colweights[jb as usize].is_infinite());
                let mut exchanged = false;
                info.errflag = self.exchange_if_stable(jb, jn, ftran[pmax], -1, &mut exchanged);
                if info.errflag != 0 {
                    return;
                }
                if !exchanged {
                    continue;
                }
                remaining.pop();
                remaining.push(jb);
                info.updates_start += 1;
                stability_pivots += 1;
            } else if fmax_nonfree <= dependency_tol {
                // jn is linearly dependent on the free basic variables.
                if info.cols_inconsistent == 0 {
                    let c = model.c();
                    let mut delta_obj = c[jn as usize];
                    {
                        let basis_ = &self.basis_;
                        for_each_nonzero(&ftran, |p, f| {
                            let j = basis_[p as usize] as usize;
                            if colweights[j].is_infinite() {
                                delta_obj -= c[j] * f;
                            }
                        });
                    }
                    if delta_obj.abs() > dependency_tol {
                        control.debug(
                            1,
                            &format!(
                                "{}{}\n",
                                textline("Unbounded primal ray with objective change:"),
                                sci2(delta_obj)
                            ),
                        );
                        info.cols_inconsistent = 1;
                    }
                }
                info.dependent_cols += 1;
                remaining.pop();
            } else {
                let jb = self.basis_[pmax_nonfree as usize];
                let mut exchanged = false;
                info.errflag = self.exchange_if_stable(jb, jn, ftran[pmax_nonfree], -1, &mut exchanged);
                if info.errflag != 0 {
                    return;
                }
                if !exchanged {
                    continue;
                }
                remaining.pop();
                info.updates_start += 1;
            }
            control.h_interval_log(&format!(" {} free variables remaining\n", remaining.len()));
        }
        control.debug(
            1,
            &format!("{}{}\n", textline("Number of free variables swapped for stability:"), stability_pivots),
        );
    }

    fn pivot_fixed_variables_out_of_basis(&mut self, colweights: &[f64], info: &mut Info) {
        let model = self.model_ref();
        let control = self.control_ref();
        let m = model.rows();
        let n = model.cols();
        let AI = model.ai();
        let lb = model.lb();
        let ub = model.ub();
        let mut btran = IndexedVector::new(m);
        let mut row = IndexedVector::new(n + m);
        let dependency_tol = max(0.0, control.dependency_tol());
        info.errflag = 0;
        info.dependent_rows = 0;
        let mut stability_pivots: Int = 0;

        // b minus the contribution of fixed variables at their value.
        let mut b_minus_fixed_columns = model.b().clone();
        for j in 0..(n + m) as usize {
            if lb[j] == ub[j] && lb[j] != 0.0 {
                scatter_column(AI, j as Int, -lb[j], &mut b_minus_fixed_columns);
            }
        }

        // Maintain a stack of fixed basic variables (only slacks can be).
        let mut remaining: Vec<Int> = vec![];
        for j in 0..n as usize {
            if colweights[j] == 0.0 {
                debug_assert!(self.map2basis_[j] < 0);
            }
        }
        for j in n as usize..(n + m) as usize {
            if colweights[j] == 0.0 && self.map2basis_[j] >= 0 {
                remaining.push(j as Int);
            }
        }
        control.debug(1, &format!("{}{}\n", textline("Number of fixed variables basic:"), remaining.len()));

        control.reset_print_interval();
        while let Some(&jb) = remaining.last() {
            debug_assert!(colweights[jb as usize] == 0.0);
            debug_assert!(self.map2basis_[jb as usize] >= 0);
            info.errflag = control.interrupt_check(-1);
            if info.errflag != 0 {
                return;
            }
            self.tableau_row(jb, &mut btran, &mut row, false);
            let mut jmax: Int = -1;
            let mut jmax_nonfixed: Int = -1;
            let mut rmax = 0.0;
            let mut rmax_nonfixed = 0.0;
            for_each_nonzero(&row, |j, r| {
                // Ignore structural columns that are fixed.
                if j >= n || colweights[j as usize] != 0.0 {
                    let r = r.abs();
                    if r > rmax {
                        rmax = r;
                        jmax = j;
                    }
                    if colweights[j as usize] != 0.0 && r > rmax_nonfixed {
                        rmax_nonfixed = r;
                        jmax_nonfixed = j;
                    }
                }
            });
            let _ = jmax_nonfixed;
            if rmax > 4.0 && rmax_nonfixed < 1.0 {
                debug_assert!(colweights[jmax as usize] == 0.0);
                let mut exchanged = false;
                info.errflag = self.exchange_if_stable(jb, jmax, row[jmax], 1, &mut exchanged);
                if info.errflag != 0 {
                    return;
                }
                if !exchanged {
                    continue;
                }
                remaining.pop();
                remaining.push(jmax);
                info.updates_start += 1;
                stability_pivots += 1;
            } else if rmax_nonfixed <= dependency_tol {
                // The row of the basis inverse is a dual ray in the
                // nullspace of the nonfixed columns.
                if info.rows_inconsistent == 0 {
                    let delta_obj = dot_indexed(&btran, &b_minus_fixed_columns);
                    if delta_obj.abs() > dependency_tol {
                        control.debug(
                            1,
                            &format!(
                                "{}{}\n",
                                textline("Unbounded dual ray with objective change:"),
                                sci2(delta_obj)
                            ),
                        );
                        info.rows_inconsistent = 1;
                    }
                }
                info.dependent_rows += 1;
                remaining.pop();
            } else {
                // Among the entries at least a tenth of the largest nonfixed
                // one, choose the largest scaled by its column weight.
                let mut jmax_scaled: Int = -1;
                let mut rmax_scaled = 0.0;
                for_each_nonzero(&row, |j, r| {
                    let r = r.abs();
                    let rscaled = r * colweights[j as usize];
                    if r >= 0.1 * rmax_nonfixed && rscaled > rmax_scaled {
                        rmax_scaled = rscaled;
                        jmax_scaled = j;
                    }
                });
                debug_assert!(jmax_scaled >= 0);
                let mut exchanged = false;
                let pivot = row[jmax_scaled];
                info.errflag = self.exchange_if_stable(jb, jmax_scaled, pivot, 1, &mut exchanged);
                if info.errflag != 0 {
                    return;
                }
                if !exchanged {
                    continue;
                }
                remaining.pop();
                info.updates_start += 1;
            }
            control.h_interval_log(&format!(
                "{} fixed variables remaining{}{}\n",
                format_int(remaining.len() as Int, 9),
                format_str("", 38),
                time(control.elapsed())
            ));
        }
        control.debug(
            1,
            &format!("{}{}\n", textline("Number of fixed variables swapped for stability:"), stability_pivots),
        );
    }

    pub fn report_basis_data(&self) {
        print!("\nBasis data\n");
        print!("    Num factorizations = {}\n", self.factorizations());
        print!("    Num updates = {}\n", self.updates_total());
        if self.num_ftran_ != 0 {
            print!(
                "    Average density of {:7} FTRANs is {:6.4}; sparse proportion = {:6.4}\n",
                self.num_ftran_,
                self.sum_ftran_density_ / self.num_ftran_ as f64,
                self.frac_ftran_sparse()
            );
        }
        if self.num_btran_ != 0 {
            print!(
                "    Average density of {:7} BTRANs is {:6.4}; sparse proportion = {:6.4}\n",
                self.num_btran_,
                self.sum_btran_density_ / self.num_btran_ as f64,
                self.frac_btran_sparse()
            );
        }
        print!("    Mean fill-in {:>11}\n", c_format_g(self.mean_fill(), 4));
        print!("    Max  fill-in {:>11}\n", c_format_g(self.max_fill(), 4));
    }
}

/// `InverseSearch(basis, work)`: estimates the largest entry of the basis
/// inverse by alternating solves; returns (row p, column i, entry), or
/// (-1, -1, inf) when a solve breaks down.
fn inverse_search(basis: &Basis, work: &mut Vector) -> (Int, Int, f64) {
    let m = work.len();
    let mut inverse_max = 0.0;
    for i in 0..m {
        work[i] = 1.0 / (i + 1) as f64;
    }
    loop {
        basis.solve_dense_inplace(work, b'N');
        if !all_finite(work) {
            break;
        }
        let pmax = find_max_abs(work);
        work.fill(0.0);
        work[pmax as usize] = 1.0;
        basis.solve_dense_inplace(work, b'T');
        if !all_finite(work) {
            break;
        }
        let imax = find_max_abs(work);
        let inverse_entry = work[imax as usize];
        if inverse_entry.abs() <= 2.0 * inverse_max {
            return (pmax, imax, inverse_entry);
        }
        inverse_max = inverse_entry.abs();
        work.fill(0.0);
        work[imax as usize] = 1.0;
    }
    (-1, -1, INFINITY)
}

/// `luTime()`.
pub fn lu_time() -> f64 {
    basiclu_wallclock()
}

/// `CopyBasic(x, basis)`: the basic entries of x in basis order.
pub fn copy_basic(x: &[f64], basis: &Basis) -> Vector {
    let m = basis.model().rows() as usize;
    let mut xbasic = vec![0.0; m];
    for p in 0..m {
        xbasic[p] = x[basis.at(p as Int) as usize];
    }
    xbasic
}
