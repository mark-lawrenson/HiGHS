//! Port of `highs/ipm/ipx/basiclu_wrapper.cc`, `basiclu_wrapper.h`: LuUpdate
//! with BASICLU's own Forrest-Tomlin update.

use super::control::{format_int, sci2, time, Control};
use super::indexed_vector::IndexedVector;
use super::ipx_internal::*;
use super::ipx_status::*;
use super::lu_update::LuUpdate;
use super::sparse_matrix::{remove_diagonal, SparseMatrix};
use crate::ipm::basiclu::basiclu::*;

const kReallocFactor: f64 = 1.5;

pub struct BasicLu {
    // SAFETY: the Control belongs to the LpSolver that owns this object
    // through its Basis, and outlives it, as in the C++.
    control_: *const Control,
    istore_: Vec<Int>,
    xstore_: Vec<f64>,
    Li_: Vec<Int>,
    Ui_: Vec<Int>,
    Wi_: Vec<Int>,
    Lx_: Vec<f64>,
    Ux_: Vec<f64>,
    Wx_: Vec<f64>,
    fill_factor_: f64,
    updates_: Int,
}

fn x(xs: &[f64], k: lu_int) -> f64 {
    xs[k as usize]
}

impl BasicLu {
    pub fn new(control: &Control, dim: Int) -> Self {
        // The C++ sizes xstore with the istore constants too.
        let size = (BASICLU_SIZE_ISTORE_1 + BASICLU_SIZE_ISTORE_M * dim) as usize;
        let mut lu = BasicLu {
            control_: control as *const Control,
            istore_: vec![0; size],
            xstore_: vec![0.0; size],
            // Initial size 1, so that data() is never null.
            Li_: vec![0; 1],
            Ui_: vec![0; 1],
            Wi_: vec![0; 1],
            Lx_: vec![0.0; 1],
            Ux_: vec![0.0; 1],
            Wx_: vec![0.0; 1],
            fill_factor_: 0.0,
            updates_: 0,
        };
        let status = basiclu_initialize(dim, P::of(&mut lu.istore_), P::of(&mut lu.xstore_));
        if status != BASICLU_OK {
            panic!("basiclu_initialize failed");
        }
        lu.xstore_[BASICLU_MEMORYL as usize] = 1.0;
        lu.xstore_[BASICLU_MEMORYU as usize] = 1.0;
        lu.xstore_[BASICLU_MEMORYW as usize] = 1.0;
        lu
    }

    fn control(&self) -> &Control {
        // SAFETY: see the field.
        unsafe { &*self.control_ }
    }

    fn stores(&mut self) -> (P<Int>, P<f64>, P<Int>, P<f64>, P<Int>, P<f64>, P<Int>, P<f64>) {
        (
            P::of(&mut self.istore_),
            P::of(&mut self.xstore_),
            P::of(&mut self.Li_),
            P::of(&mut self.Lx_),
            P::of(&mut self.Ui_),
            P::of(&mut self.Ux_),
            P::of(&mut self.Wi_),
            P::of(&mut self.Wx_),
        )
    }

    fn reallocate(&mut self) {
        debug_assert!(self.Li_.len() == x(&self.xstore_, BASICLU_MEMORYL) as usize);
        debug_assert!(self.Ui_.len() == x(&self.xstore_, BASICLU_MEMORYU) as usize);
        debug_assert!(self.Wi_.len() == x(&self.xstore_, BASICLU_MEMORYW) as usize);
        let grow = |xs: &mut Vec<f64>, mem: lu_int, add: lu_int| -> Option<usize> {
            if xs[add as usize] > 0.0 {
                let mut new_size = (xs[mem as usize] + xs[add as usize]) as Int;
                new_size = (new_size as f64 * kReallocFactor) as Int;
                xs[mem as usize] = new_size as f64;
                Some(new_size as usize)
            } else {
                None
            }
        };
        if let Some(n) = grow(&mut self.xstore_, BASICLU_MEMORYL, BASICLU_ADD_MEMORYL) {
            self.Li_.resize(n, 0);
            self.Lx_.resize(n, 0.0);
        }
        if let Some(n) = grow(&mut self.xstore_, BASICLU_MEMORYU, BASICLU_ADD_MEMORYU) {
            self.Ui_.resize(n, 0);
            self.Ux_.resize(n, 0.0);
        }
        if let Some(n) = grow(&mut self.xstore_, BASICLU_MEMORYW, BASICLU_ADD_MEMORYW) {
            self.Wi_.resize(n, 0);
            self.Wx_.resize(n, 0.0);
        }
    }

    fn log_factorization(&self, status: Int, has_logged: &mut bool, last_log: &mut f64) {
        let force_logging = (*has_logged && status == BASICLU_OK)
            || status == BASICLU_WARNING_singular_matrix
            || status == BASICLU_WARNING_timeout
            || status == BASICLU_ERROR_invalid_store
            || status == BASICLU_ERROR_invalid_call
            || status == BASICLU_ERROR_argument_missing
            || status == BASICLU_ERROR_invalid_argument
            || status == BASICLU_ERROR_maximum_updates
            || status == BASICLU_ERROR_singular_update
            || status == BASICLU_ERROR_invalid_object
            || status == BASICLU_ERROR_out_of_memory;
        let status_string = match status {
            BASICLU_OK => "OK",
            BASICLU_REALLOCATE => "Reallocate",
            BASICLU_WARNING_singular_matrix => "Warning: singular matrix",
            BASICLU_WARNING_timeout => "Warning: timeout",
            BASICLU_ERROR_invalid_store => "Error: invalid store",
            BASICLU_ERROR_invalid_call => "Error: invalid call",
            BASICLU_ERROR_argument_missing => "Error: argument missing",
            BASICLU_ERROR_invalid_argument => "Error: invalid argument",
            BASICLU_ERROR_maximum_updates => "Error: maximum updates",
            BASICLU_ERROR_singular_update => "Error: singular update",
            BASICLU_ERROR_invalid_object => "Error: invalid object",
            BASICLU_ERROR_out_of_memory => "Error: out of memory",
            _ => "Unknown status",
        };
        let min_log_interval = 5.0;
        let wallclock = basiclu_wallclock();
        if wallclock > *last_log + min_log_interval || force_logging {
            let num_pivot = (x(&self.xstore_, BASICLU_RANK) + x(&self.xstore_, BASICLU_RANKDEF)) as Int;
            let dim = x(&self.xstore_, BASICLU_DIM) as Int;
            let mut s = String::from("   Factorization: pivoted on");
            s += &format!(" {} of {} rows", format_int(num_pivot, 7), format_int(dim, 7));
            if !self.control().timeless_log() {
                s += &format!("  {}", time(self.control().elapsed()));
            }
            s += &format!(" {status_string}\n");
            self.control().h_log(&s);
            *has_logged = true;
            *last_log = wallclock;
        }
    }

    fn solve_for_update(&mut self, nzrhs: Int, irhs: &[Int], xrhs: Option<&[f64]>, lhs: Option<&mut IndexedVector>, trans: u8) {
        let mut nzlhs: Int = 0;
        let (ilhs, xlhs, want) = match lhs {
            Some(lhs) => {
                lhs.set_to_zero();
                (P::of(&mut lhs.pattern_), P::of(&mut lhs.elements_), Some(lhs))
            }
            None => (P::null(), P::null(), None),
        };
        let xrhs = xrhs.map_or(P::null(), P::of_const);
        let status;
        loop {
            let (is, xs, li, lx, ui, ux, wi, wx) = self.stores();
            let s = basiclu_solve_for_update(
                is, xs, li, lx, ui, ux, wi, wx, nzrhs, P::of_const(irhs), xrhs,
                if want.is_some() { Some(&mut nzlhs) } else { None }, ilhs, xlhs, trans,
            );
            if s != BASICLU_REALLOCATE {
                status = s;
                break;
            }
            self.reallocate();
        }
        if status != BASICLU_OK {
            panic!("basiclu_solve_for_update failed");
        }
        if let Some(lhs) = want {
            lhs.set_nnz(nzlhs);
        }
    }
}

impl LuUpdate for BasicLu {
    fn updates_mut(&mut self) -> &mut Int {
        &mut self.updates_
    }
    fn updates_ref(&self) -> Int {
        self.updates_
    }

    fn _factorize(&mut self, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], strict_abs_pivottol: bool) -> Int {
        if strict_abs_pivottol {
            self.xstore_[BASICLU_REMOVE_COLUMNS as usize] = 1.0;
            self.xstore_[BASICLU_ABS_PIVOT_TOLERANCE as usize] = kLuDependencyTol;
        } else {
            self.xstore_[BASICLU_REMOVE_COLUMNS as usize] = 0.0;
            self.xstore_[BASICLU_ABS_PIVOT_TOLERANCE as usize] = 1e-14; // BASICLU default
        }
        let (bb, be, bi, bx) = (P::of_const(Bbegin), P::of_const(Bend), P::of_const(Bi), P::of_const(Bx));
        let mut has_logged = false;
        let mut last_log = basiclu_wallclock();
        let mut status;
        let mut ncall = 0;
        loop {
            let (is, xs, li, lx, ui, ux, wi, wx) = self.stores();
            status = basiclu_factorize(is, xs, li, lx, ui, ux, wi, wx, bb, be, bi, bx, ncall);
            // Possibly log factorization progress
            self.log_factorization(status, &mut has_logged, &mut last_log);
            if status != BASICLU_REALLOCATE {
                break;
            }
            self.reallocate();
            ncall += 1;
        }
        if status == BASICLU_WARNING_timeout {
            return IPX_ERROR_time_interrupt;
        }
        if status != BASICLU_OK && status != BASICLU_WARNING_singular_matrix {
            panic!("basiclu_factorize failed");
        }

        let xs = &self.xstore_;
        let matrix_nz = x(xs, BASICLU_MATRIX_NZ) as Int;
        let lnz = x(xs, BASICLU_LNZ) as Int;
        let unz = x(xs, BASICLU_UNZ) as Int;
        let dim = x(xs, BASICLU_DIM) as Int;
        self.fill_factor_ = 1.0 * (lnz + unz + dim) as f64 / matrix_nz as f64;

        let normLinv = x(xs, BASICLU_NORMEST_LINV);
        let normUinv = x(xs, BASICLU_NORMEST_UINV);
        let stability = x(xs, BASICLU_RESIDUAL_TEST);
        self.control().debug(
            3,
            &format!(" normLinv = {}, normUinv = {}, stability = {}\n", sci2(normLinv), sci2(normUinv), sci2(stability)),
        );

        let mut ret = 0;
        if stability > kLuStabilityThreshold {
            ret |= 1;
        }
        if status == BASICLU_WARNING_singular_matrix {
            ret |= 2;
        }
        ret
    }

    fn _get_factors(
        &mut self,
        L: Option<&mut SparseMatrix>,
        U: Option<&mut SparseMatrix>,
        rowperm: Option<&mut [Int]>,
        colperm: Option<&mut [Int]>,
        dependent_cols: Option<&mut Vec<Int>>,
    ) {
        let dim = x(&self.xstore_, BASICLU_DIM) as Int;
        let lnz = x(&self.xstore_, BASICLU_LNZ) as Int;
        let unz = x(&self.xstore_, BASICLU_UNZ) as Int;
        let (mut lb, mut li, mut lv) = (P::null(), P::null(), P::null());
        let (mut ub, mut ui, mut uv) = (P::null(), P::null(), P::null());
        let mut L = L;
        let mut U = U;
        if let Some(L) = L.as_deref_mut() {
            L.resize(dim, dim, dim + lnz);
            lb = P::of(&mut L.colptr_);
            li = P::of(&mut L.rowidx_);
            lv = P::of(&mut L.values_);
        }
        if let Some(U) = U.as_deref_mut() {
            U.resize(dim, dim, dim + unz);
            ub = P::of(&mut U.colptr_);
            ui = P::of(&mut U.rowidx_);
            uv = P::of(&mut U.values_);
        }
        let (is, xs, lI, lx, uI, ux, wi, wx) = self.stores();
        let status = basiclu_get_factors(
            is, xs, lI, lx, uI, ux, wi, wx, P::of_opt(rowperm), P::of_opt(colperm), lb, li, lv, ub, ui, uv,
        );
        if status != BASICLU_OK {
            panic!("basiclu_get_factors failed");
        }
        if let Some(L) = L {
            // Remove unit diagonal from L.
            let num_dropped = remove_diagonal(L, None);
            debug_assert!(num_dropped == dim);
            let _ = num_dropped;
        }
        if let Some(dependent_cols) = dependent_cols {
            // Dependent columns are at the end of the BASICLU pivot sequence.
            let rank = x(&self.xstore_, BASICLU_RANK) as Int;
            dependent_cols.clear();
            for k in rank..dim {
                dependent_cols.push(k);
            }
        }
    }

    fn _solve_dense(&mut self, rhs: &[f64], lhs: &mut [f64], trans: u8) {
        let (is, xs, li, lx, ui, ux, wi, wx) = self.stores();
        let status = basiclu_solve_dense(is, xs, li, lx, ui, ux, wi, wx, P::of_const(rhs), P::of(lhs), trans);
        if status != BASICLU_OK {
            panic!("basiclu_solve_dense failed");
        }
    }

    fn _ftran_for_update(&mut self, nz: Int, bi: &[Int], bx: &[f64], lhs: Option<&mut IndexedVector>) {
        self.solve_for_update(nz, bi, Some(bx), lhs, b'N');
    }

    fn _btran_for_update(&mut self, j: Int, lhs: Option<&mut IndexedVector>) {
        self.solve_for_update(0, &[j], None, lhs, b'T');
    }

    fn _update(&mut self, pivot: f64) -> Int {
        let max_eta_old = x(&self.xstore_, BASICLU_MAX_ETA);
        let status;
        loop {
            let (is, xs, li, lx, ui, ux, wi, wx) = self.stores();
            let s = basiclu_update(is, xs, li, lx, ui, ux, wi, wx, pivot);
            if s != BASICLU_REALLOCATE {
                status = s;
                break;
            }
            self.reallocate();
        }
        if status != BASICLU_OK && status != BASICLU_ERROR_singular_update {
            panic!("basiclu_update failed");
        }
        if status == BASICLU_ERROR_singular_update {
            return -1;
        }
        // Print a debugging message if a new eta entry is large.
        let max_eta = x(&self.xstore_, BASICLU_MAX_ETA);
        if max_eta > 1e10 && max_eta > max_eta_old {
            self.control().debug(3, &format!(" max eta = {}\n", sci2(max_eta)));
        }
        // stability check
        let pivot_error = x(&self.xstore_, BASICLU_PIVOT_ERROR);
        if pivot_error > kFtDiagErrorTol {
            self.control().debug(3, &format!(" relative error in new diagonal entry of U = {}\n", sci2(pivot_error)));
            return 1;
        }
        0
    }

    fn _need_fresh_factorization(&mut self) -> bool {
        let dim = x(&self.xstore_, BASICLU_DIM) as Int;
        let nforrest = x(&self.xstore_, BASICLU_NFORREST) as Int;
        let update_cost = x(&self.xstore_, BASICLU_UPDATE_COST);
        nforrest == dim || update_cost > 1.0
    }

    fn _fill_factor(&self) -> f64 {
        self.fill_factor_
    }
    fn _pivottol(&self) -> f64 {
        x(&self.xstore_, BASICLU_REL_PIVOT_TOLERANCE)
    }
    fn _set_pivottol(&mut self, new_pivottol: f64) {
        self.xstore_[BASICLU_REL_PIVOT_TOLERANCE as usize] = new_pivottol;
    }
    fn _time_start(&mut self, new_time_start: f64) {
        self.xstore_[BASICLU_TIME_START as usize] = new_time_start;
    }
    fn _time_limit(&mut self, new_time_limit: f64) {
        self.xstore_[BASICLU_TIME_LIMIT as usize] = new_time_limit;
    }
}

/// Defined in this file in the C++.
pub use crate::ipm::basiclu::basiclu::basiclu_wallclock;
