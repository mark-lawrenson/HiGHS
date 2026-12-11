//! Port of `highs/ipm/ipx/forrest_tomlin.cc`, `forrest_tomlin.h`: the
//! Forrest-Tomlin update over any LuFactorization (used when lu_kernel > 0).

use super::control::{sci2, Control};
use super::indexed_vector::IndexedVector;
use super::ipx_internal::*;
use super::lu_factorization::LuFactorization;
use super::lu_update::LuUpdate;
use super::sparse_matrix::*;
use super::utils::{inverse_perm, permute, permute_back};

const kMaxUpdates: Int = 5000;

pub struct ForrestTomlin {
    // SAFETY: as in BasicLu, the Control outlives this object.
    control_: *const Control,
    dim_: Int,
    lu_: Box<dyn LuFactorization>,
    rowperm_: Vec<Int>,
    colperm_: Vec<Int>,
    rowperm_inv_: Vec<Int>,
    colperm_inv_: Vec<Int>,
    dependent_cols_: Vec<Int>,
    L_: SparseMatrix,
    U_: SparseMatrix,
    R_: SparseMatrix,
    replaced_: Vec<Int>,
    replace_next_: Int,
    have_btran_: bool,
    have_ftran_: bool,
    fill_factor_: f64,
    pivottol_: f64,
    basiclu_time_start_: f64,
    basiclu_time_limit_: f64,
    work_: Vector,
    updates_: Int,
}

impl ForrestTomlin {
    pub fn new(control: &Control, dim: Int, lu: Box<dyn LuFactorization>) -> Self {
        ForrestTomlin {
            control_: control as *const Control,
            dim_: dim,
            lu_: lu,
            rowperm_: vec![],
            colperm_: vec![],
            rowperm_inv_: vec![],
            colperm_inv_: vec![],
            dependent_cols_: vec![],
            L_: SparseMatrix::default(),
            U_: SparseMatrix::default(),
            R_: SparseMatrix::default(),
            replaced_: vec![],
            replace_next_: 0,
            have_btran_: false,
            have_ftran_: false,
            fill_factor_: 0.0,
            pivottol_: 0.1,
            basiclu_time_start_: 0.0,
            basiclu_time_limit_: f64::INFINITY,
            work_: vec![0.0; (dim + kMaxUpdates) as usize],
            updates_: 0,
        }
    }

    fn control(&self) -> &Control {
        // SAFETY: see the field.
        unsafe { &*self.control_ }
    }

    fn solve_permuted(&mut self, trans: u8) {
        let lhs = &mut self.work_;
        let dim_ = self.dim_ as usize;
        let num_updates = self.replaced_.len();
        debug_assert!(self.U_.cols() as usize == dim_ + num_updates);
        if trans == b't' || trans == b'T' {
            // Move entries of replaced columns to the back.
            for k in 0..num_updates {
                let r = self.replaced_[k] as usize;
                lhs[dim_ + k] = lhs[r];
                lhs[r] = 0.0;
            }
            triangular_solve(&self.U_, lhs, b't', "upper", 0);
            for k in (0..num_updates).rev() {
                let a = -lhs[dim_ + k];
                scatter_column(&self.R_, k as Int, a, lhs);
                let r = self.replaced_[k] as usize;
                lhs[r] = lhs[dim_ + k];
                lhs[dim_ + k] = 0.0;
            }
            triangular_solve(&self.L_, lhs, b't', "lower", 1);
        } else {
            triangular_solve(&self.L_, lhs, b'n', "lower", 1);
            for k in 0..num_updates {
                let r = self.replaced_[k] as usize;
                lhs[dim_ + k] = lhs[r] - dot_column(&self.R_, k as Int, lhs);
                lhs[r] = 0.0;
            }
            triangular_solve(&self.U_, lhs, b'n', "upper", 0);
            for k in (0..num_updates).rev() {
                let r = self.replaced_[k] as usize;
                lhs[r] = lhs[dim_ + k];
                lhs[dim_ + k] = 0.0;
            }
        }
    }

    fn compute_spike(&mut self, nb: Int, bi: &[Int], bx: &[f64]) {
        let dim_ = self.dim_ as usize;
        let num_updates = self.replaced_.len();
        let work = &mut self.work_;
        work.fill(0.0);
        for p in 0..nb as usize {
            work[self.rowperm_inv_[bi[p] as usize] as usize] = bx[p];
        }
        triangular_solve(&self.L_, work, b'n', "lower", 1);
        for k in 0..num_updates {
            let r = self.replaced_[k] as usize;
            work[dim_ + k] = work[r] - dot_column(&self.R_, k as Int, work);
            work[r] = 0.0;
        }
        // Store the spike in the queue of U.
        self.U_.clear_queue();
        for p in 0..dim_ + num_updates {
            if work[p] != 0.0 {
                self.U_.push_back(p as Int, work[p]);
            }
        }
        self.have_ftran_ = true;
    }

    fn compute_eta(&mut self, j: Int) {
        let dim_ = self.dim_;
        let num_updates = self.replaced_.len() as Int;
        debug_assert!(self.U_.cols() == dim_ + num_updates);

        // Find the position of j in the current basis matrix.
        let mut pos = self.colperm_inv_[j as usize];
        for k in 0..num_updates {
            if self.replaced_[k as usize] == pos {
                pos = dim_ + k;
            }
        }

        // Solve with U' and the unit vector at pos.
        let work = &mut self.work_;
        work.fill(0.0);
        work[pos as usize] = 1.0;
        triangular_solve(&self.U_, work, b't', "upper", 0);
        #[cfg(debug_assertions)]
        for k in 0..num_updates as usize {
            debug_assert!(work[self.replaced_[k] as usize] == 0.0);
        }

        // Queue the row eta in R.
        self.R_.clear_queue();
        let pivot = work[pos as usize];
        for i in pos + 1..dim_ + num_updates {
            if work[i as usize] != 0.0 {
                self.R_.push_back(i, -work[i as usize] / pivot);
            }
        }

        self.have_btran_ = true;
        self.replace_next_ = pos;
    }
}

fn sparse_dot(A1: &SparseMatrix, A2: &SparseMatrix) -> f64 {
    let q1 = A1.queue_size();
    let q2 = A2.queue_size();
    let (mut p1, mut p2) = (0, 0);
    let mut d = 0.0;
    while p1 < q1 && p2 < q2 {
        let i1 = A1.qindex(p1);
        let i2 = A2.qindex(p2);
        if i1 == i2 {
            d += A1.qvalue(p1) * A2.qvalue(p2);
            p1 += 1;
            p2 += 1;
        } else if i1 < i2 {
            p1 += 1;
        } else {
            p2 += 1;
        }
    }
    d
}

impl LuUpdate for ForrestTomlin {
    fn updates_mut(&mut self) -> &mut Int {
        &mut self.updates_
    }
    fn updates_ref(&self) -> Int {
        self.updates_
    }

    fn _factorize(&mut self, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], strict_abs_pivottol: bool) -> Int {
        self.R_.resize(self.dim_, 0, 0);
        self.replaced_.clear();
        self.replace_next_ = -1;
        self.have_btran_ = false;
        self.have_ftran_ = false;
        self.lu_.factorize(
            self.dim_, Bbegin, Bend, Bi, Bx, self.pivottol_, strict_abs_pivottol, &mut self.L_, &mut self.U_,
            &mut self.rowperm_, &mut self.colperm_, &mut self.dependent_cols_,
        );
        self.rowperm_inv_ = inverse_perm(&self.rowperm_);
        self.colperm_inv_ = inverse_perm(&self.colperm_);

        let mut bnz: Int = 0;
        for j in 0..self.dim_ as usize {
            bnz += Bend[j] - Bbegin[j];
        }
        self.fill_factor_ = 1.0 * (self.L_.entries() + self.U_.entries()) as f64 / bnz as f64;

        if self.control().debug_enabled(3) {
            let normLinv = normest_inverse(&self.L_, "lower", 1);
            let normUinv = normest_inverse(&self.U_, "upper", 0);
            self.control().debug(
                3,
                &format!(
                    " normLinv = {}, normUinv = {}, stability = {}\n",
                    sci2(normLinv),
                    sci2(normUinv),
                    sci2(self.lu_.stability())
                ),
            );
        }

        let mut ret = 0;
        if self.lu_.stability() > kLuStabilityThreshold {
            ret |= 1;
        }
        if !self.dependent_cols_.is_empty() {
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
        if let Some(L) = L {
            *L = self.L_.clone();
        }
        if let Some(U) = U {
            *U = self.U_.clone();
        }
        if let Some(rowperm) = rowperm {
            rowperm[..self.rowperm_.len()].copy_from_slice(&self.rowperm_);
        }
        if let Some(colperm) = colperm {
            colperm[..self.colperm_.len()].copy_from_slice(&self.colperm_);
        }
        if let Some(dependent_cols) = dependent_cols {
            *dependent_cols = self.dependent_cols_.clone();
        }
    }

    fn _solve_dense(&mut self, rhs: &[f64], lhs: &mut [f64], trans: u8) {
        if trans == b't' || trans == b'T' {
            permute_back(&self.colperm_, rhs, &mut self.work_);
            self.solve_permuted(b'T');
            permute(&self.rowperm_, &self.work_, lhs);
        } else {
            permute_back(&self.rowperm_, rhs, &mut self.work_);
            self.solve_permuted(b'N');
            permute(&self.colperm_, &self.work_, lhs);
        }
    }

    fn _ftran_for_update(&mut self, nb: Int, bi: &[Int], bx: &[f64], lhs: Option<&mut IndexedVector>) {
        self.compute_spike(nb, bi, bx);
        let Some(lhs) = lhs else { return };
        triangular_solve(&self.U_, &mut self.work_, b'n', "upper", 0);
        let dim_ = self.dim_ as usize;
        let num_updates = self.replaced_.len();
        for k in (0..num_updates).rev() {
            self.work_[self.replaced_[k] as usize] = self.work_[dim_ + k];
        }
        for p in 0..dim_ {
            lhs[self.colperm_[p]] = self.work_[p];
        }
        lhs.invalidate_pattern();
    }

    fn _btran_for_update(&mut self, j: Int, lhs: Option<&mut IndexedVector>) {
        self.compute_eta(j);
        let Some(lhs) = lhs else { return };
        let dim_ = self.dim_ as usize;
        let num_updates = self.replaced_.len();
        let work = &mut self.work_;
        // The C++ does not solve with U' here: ComputeEta did.
        for k in (0..num_updates).rev() {
            let a = -work[dim_ + k];
            scatter_column(&self.R_, k as Int, a, work);
            work[self.replaced_[k] as usize] = work[dim_ + k];
            work[dim_ + k] = 0.0;
        }
        triangular_solve(&self.L_, work, b't', "lower", 1);
        for p in 0..dim_ {
            lhs[self.rowperm_[p]] = work[p];
        }
        lhs.invalidate_pattern();
    }

    fn _update(&mut self, pivot: f64) -> Int {
        let num_updates = self.replaced_.len() as Int;
        debug_assert!(self.have_ftran_ && self.have_btran_ && self.replace_next_ >= 0);
        let dim_ = self.dim_;
        let rn = self.replace_next_;

        // Find the position of the replaced column in the spike.
        let qend = self.U_.queue_size();
        let mut where_ = 0;
        while where_ < qend && self.U_.qindex(where_) != rn {
            where_ += 1;
        }

        // The new diagonal entry of U, by two formulas.
        let olddiag = self.U_.value(self.U_.end(rn) - 1);
        let newdiag1 = pivot * olddiag;
        let newdiag2 = (if where_ == qend { 0.0 } else { self.U_.qvalue(where_) }) - sparse_dot(&self.U_, &self.R_);
        let newdiag_err = (newdiag1 - newdiag2).abs();
        let rel_newdiag_err = newdiag_err / newdiag1.abs();

        // Move the entry at the replaced position to the end of the spike
        // and make it the new diagonal.
        if where_ < qend {
            for l in where_..qend - 1 {
                self.U_.rowidx_queue_[l as usize] = self.U_.rowidx_queue_[l as usize + 1];
                self.U_.values_queue_[l as usize] = self.U_.values_queue_[l as usize + 1];
            }
            self.U_.rowidx_queue_[qend as usize - 1] = dim_ + num_updates;
            self.U_.values_queue_[qend as usize - 1] = newdiag1;
        } else {
            self.U_.push_back(dim_ + num_updates, newdiag1);
        }

        // Make the replaced column of U a unit column.
        let end = self.U_.end(rn);
        for l in self.U_.begin(rn)..end - 1 {
            *self.U_.value_mut(l) = 0.0;
        }
        *self.U_.value_mut(end - 1) = 1.0;

        self.U_.add_column();
        self.R_.add_column();
        self.replaced_.push(rn);
        self.replace_next_ = -1;
        self.have_btran_ = false;
        self.have_ftran_ = false;

        if newdiag1 == 0.0 {
            return -1;
        }
        let mut max_eta: f64 = 0.0;
        for l in self.R_.begin(num_updates)..self.R_.end(num_updates) {
            let a = self.R_.value(l).abs();
            max_eta = if max_eta < a { a } else { max_eta };
        }
        if max_eta > 1e10 {
            self.control().debug(3, &format!(" max eta = {}\n", sci2(max_eta)));
        }
        if rel_newdiag_err > kFtDiagErrorTol {
            self.control().debug(3, &format!(" relative error in new diagonal entry of U = {}\n", sci2(rel_newdiag_err)));
            return 1;
        }
        0
    }

    fn _need_fresh_factorization(&mut self) -> bool {
        let num_updates = self.replaced_.len() as Int;
        let Rnz = self.R_.entries();
        let Lnz = self.L_.entries() + self.dim_;
        let Unz = self.U_.entries();
        let U0nz = self.U_.begin(self.dim_);
        if num_updates == kMaxUpdates {
            return true;
        }
        if num_updates < 100 {
            return false;
        }
        if Rnz as f64 > 1.0 * Lnz as f64 {
            return true;
        }
        if Unz as f64 > 1.7 * U0nz as f64 {
            return true;
        }
        false
    }

    fn _fill_factor(&self) -> f64 {
        self.fill_factor_
    }
    fn _pivottol(&self) -> f64 {
        self.pivottol_
    }
    fn _set_pivottol(&mut self, new_pivottol: f64) {
        self.pivottol_ = new_pivottol;
    }
    fn _time_start(&mut self, new_time_start: f64) {
        self.basiclu_time_start_ = new_time_start;
    }
    fn _time_limit(&mut self, new_time_limit: f64) {
        self.basiclu_time_limit_ = new_time_limit;
    }
}
