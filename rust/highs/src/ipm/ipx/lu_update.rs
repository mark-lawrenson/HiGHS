//! Port of `highs/ipm/ipx/lu_update.cc`, `lu_update.h`: the interface of an
//! LU factorization with updates. The C++ base class counts updates and
//! forwards to virtual `_`-methods; here the trait's provided methods do the
//! same and the implementors define the `_`-methods.

use super::indexed_vector::IndexedVector;
use super::ipx_internal::*;
use super::sparse_matrix::SparseMatrix;

pub trait LuUpdate {
    fn updates_mut(&mut self) -> &mut Int;
    fn updates_ref(&self) -> Int;

    fn _factorize(&mut self, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], strict_abs_pivottol: bool) -> Int;
    fn _get_factors(
        &mut self,
        L: Option<&mut SparseMatrix>,
        U: Option<&mut SparseMatrix>,
        rowperm: Option<&mut [Int]>,
        colperm: Option<&mut [Int]>,
        dependent_cols: Option<&mut Vec<Int>>,
    );
    fn _solve_dense(&mut self, rhs: &[f64], lhs: &mut [f64], trans: u8);
    fn _ftran_for_update(&mut self, nz: Int, bi: &[Int], bx: &[f64], lhs: Option<&mut IndexedVector>);
    fn _btran_for_update(&mut self, j: Int, lhs: Option<&mut IndexedVector>);
    fn _update(&mut self, pivot: f64) -> Int;
    fn _need_fresh_factorization(&mut self) -> bool;
    fn _fill_factor(&self) -> f64;
    fn _pivottol(&self) -> f64;
    fn _set_pivottol(&mut self, new_pivottol: f64);
    fn _time_start(&mut self, new_time_start: f64);
    fn _time_limit(&mut self, new_time_limit: f64);

    /// Factorize the basis matrix B (column j in Bbegin[j]..Bend[j]). Return
    /// bit 0 set if the factorization is unstable, bit 1 if B is singular
    /// (the dependent columns were replaced by unit columns), or
    /// IPX_ERROR_time_interrupt.
    fn factorize(&mut self, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], strict_abs_pivottol: bool) -> Int {
        *self.updates_mut() = 0;
        self._factorize(Bbegin, Bend, Bi, Bx, strict_abs_pivottol)
    }
    fn get_factors(
        &mut self,
        L: Option<&mut SparseMatrix>,
        U: Option<&mut SparseMatrix>,
        rowperm: Option<&mut [Int]>,
        colperm: Option<&mut [Int]>,
        dependent_cols: Option<&mut Vec<Int>>,
    ) {
        self._get_factors(L, U, rowperm, colperm, dependent_cols)
    }
    fn solve_dense(&mut self, rhs: &[f64], lhs: &mut [f64], trans: u8) {
        self._solve_dense(rhs, lhs, trans)
    }
    /// Both overloads of FtranForUpdate: with lhs the solution is returned.
    fn ftran_for_update(&mut self, nz: Int, bi: &[Int], bx: &[f64], lhs: Option<&mut IndexedVector>) {
        self._ftran_for_update(nz, bi, bx, lhs)
    }
    fn btran_for_update(&mut self, j: Int, lhs: Option<&mut IndexedVector>) {
        self._btran_for_update(j, lhs)
    }
    /// Return 0 on success, 1 if the update is unstable, -1 if it is
    /// singular.
    fn update(&mut self, pivot: f64) -> Int {
        *self.updates_mut() += 1;
        self._update(pivot)
    }
    fn need_fresh_factorization(&mut self) -> bool {
        self._need_fresh_factorization()
    }
    fn fill_factor(&self) -> f64 {
        self._fill_factor()
    }
    fn pivottol(&self) -> f64 {
        self._pivottol()
    }
    fn set_pivottol(&mut self, new_pivottol: f64) {
        self._set_pivottol(new_pivottol)
    }
    fn time_start(&mut self, new_time_start: f64) {
        self._time_start(new_time_start)
    }
    fn time_limit(&mut self, new_time_limit: f64) {
        self._time_limit(new_time_limit)
    }
    fn updates(&self) -> Int {
        self.updates_ref()
    }
}
