//! Port of `highs/ipm/ipx/sparse_matrix.cc`, `sparse_matrix.h`: compressed
//! column storage with a queue for building a column.

use super::ipx_internal::*;
use super::utils;
use crate::ext::pdqsort::pdqsort::pdqsort_by;

#[derive(Debug, Clone)]
pub struct SparseMatrix {
    pub nrow_: Int,
    pub colptr_: Vec<Int>,
    pub rowidx_: Vec<Int>,
    pub values_: Vec<f64>,
    pub rowidx_queue_: Vec<Int>,
    pub values_queue_: Vec<f64>,
}

impl Default for SparseMatrix {
    fn default() -> Self {
        Self::new(0, 0, 0)
    }
}

impl SparseMatrix {
    pub fn new(nrow: Int, ncol: Int, min_capacity: Int) -> Self {
        let mut a = SparseMatrix {
            nrow_: 0,
            colptr_: vec![],
            rowidx_: vec![],
            values_: vec![],
            rowidx_queue_: vec![],
            values_queue_: vec![],
        };
        a.resize(nrow, ncol, min_capacity);
        a
    }
    pub fn rows(&self) -> Int {
        self.nrow_
    }
    pub fn cols(&self) -> Int {
        self.colptr_.len() as Int - 1
    }
    pub fn entries(&self) -> Int {
        *self.colptr_.last().unwrap()
    }
    pub fn entries_of(&self, j: Int) -> Int {
        self.end(j) - self.begin(j)
    }
    pub fn capacity(&self) -> Int {
        self.rowidx_.len() as Int
    }
    pub fn reserve(&mut self, min_capacity: Int) {
        if min_capacity > self.capacity() {
            self.rowidx_.resize(min_capacity as usize, 0);
            self.values_.resize(min_capacity as usize, 0.0);
        }
    }
    pub fn resize(&mut self, nrow: Int, ncol: Int, min_capacity: Int) {
        debug_assert!(nrow >= 0 && ncol >= 0 && min_capacity >= 0);
        self.nrow_ = nrow;
        self.colptr_.resize(ncol as usize + 1, 0);
        self.colptr_.shrink_to_fit();
        self.colptr_.fill(0);
        self.rowidx_.resize(min_capacity as usize, 0);
        self.rowidx_.shrink_to_fit();
        self.values_.resize(min_capacity as usize, 0.0);
        self.values_.shrink_to_fit();
    }
    pub fn clear(&mut self) {
        self.resize(0, 0, 0);
    }
    /// Copy the nonzeros of A (column j in Abegin[j]..Aend[j]) and sort the
    /// row indices.
    pub fn load_from_arrays(&mut self, nrow: Int, ncol: Int, Abegin: &[Int], Aend: &[Int], Ai: &[Int], Ax: &[f64]) {
        let mut nz: Int = 0;
        for j in 0..ncol as usize {
            nz += Aend[j] - Abegin[j];
        }
        self.resize(nrow, ncol, nz);
        let mut put: usize = 0;
        for j in 0..ncol as usize {
            self.colptr_[j] = put as Int;
            for p in Abegin[j] as usize..Aend[j] as usize {
                if Ax[p] != 0.0 {
                    self.rowidx_[put] = Ai[p];
                    self.values_[put] = Ax[p];
                    put += 1;
                }
            }
        }
        self.colptr_[ncol as usize] = put as Int;
        self.sort_indices();
    }
    #[inline]
    pub fn begin(&self, j: Int) -> Int {
        self.colptr_[j as usize]
    }
    #[inline]
    pub fn end(&self, j: Int) -> Int {
        self.colptr_[j as usize + 1]
    }
    #[inline]
    pub fn index(&self, pos: Int) -> Int {
        self.rowidx_[pos as usize]
    }
    #[inline]
    pub fn value(&self, pos: Int) -> f64 {
        self.values_[pos as usize]
    }
    #[inline]
    pub fn index_mut(&mut self, pos: Int) -> &mut Int {
        &mut self.rowidx_[pos as usize]
    }
    #[inline]
    pub fn value_mut(&mut self, pos: Int) -> &mut f64 {
        &mut self.values_[pos as usize]
    }
    pub fn sort_indices(&mut self) {
        if self.is_sorted() {
            return;
        }
        let mut work: Vec<(Int, f64)> = vec![(0, 0.0); self.rows() as usize];
        for j in 0..self.cols() {
            let mut nz = 0;
            for p in self.begin(j)..self.end(j) {
                work[nz] = (self.index(p), self.value(p));
                nz += 1;
            }
            // std::pair's operator<
            pdqsort_by(&mut work[..nz], |a, b| a.0 < b.0 || (!(b.0 < a.0) && a.1 < b.1));
            let mut k = 0;
            for p in self.begin(j)..self.end(j) {
                *self.index_mut(p) = work[k].0;
                *self.value_mut(p) = work[k].1;
                k += 1;
            }
        }
    }
    pub fn push_back(&mut self, i: Int, x: f64) {
        self.rowidx_queue_.push(i);
        self.values_queue_.push(x);
    }
    pub fn queue_size(&self) -> Int {
        self.rowidx_queue_.len() as Int
    }
    pub fn qindex(&self, pos: Int) -> Int {
        self.rowidx_queue_[pos as usize]
    }
    pub fn qvalue(&self, pos: Int) -> f64 {
        self.values_queue_[pos as usize]
    }
    /// Append the queue as a new column and clear it.
    pub fn add_column(&mut self) {
        let nz = self.entries() as usize;
        let nznew = nz + self.queue_size() as usize;
        self.reserve(nznew as Int);
        self.rowidx_[nz..nznew].copy_from_slice(&self.rowidx_queue_);
        self.values_[nz..nznew].copy_from_slice(&self.values_queue_);
        self.colptr_.push(nznew as Int);
        self.clear_queue();
    }
    pub fn clear_queue(&mut self) {
        self.rowidx_queue_.clear();
        self.values_queue_.clear();
    }
    fn is_sorted(&self) -> bool {
        for j in 0..self.cols() {
            let mut p = self.begin(j);
            while p < self.end(j) - 1 {
                if self.index(p) > self.index(p + 1) {
                    return false;
                }
                p += 1;
            }
        }
        true
    }
}

/// `SparseMatrix Transpose(const SparseMatrix&)`.
pub fn transpose(A: &SparseMatrix) -> SparseMatrix {
    let mut AT = SparseMatrix::default();
    transpose_into(A, &mut AT);
    AT
}

/// `void Transpose(const SparseMatrix& A, SparseMatrix& AT)`.
pub fn transpose_into(A: &SparseMatrix, AT: &mut SparseMatrix) {
    let m = A.rows();
    let n = A.cols();
    let nz = A.entries();
    AT.resize(n, m, nz);
    let mut work = vec![0 as Int; m as usize];
    for p in 0..nz {
        work[A.index(p) as usize] += 1;
    }
    let mut sum: Int = 0;
    for i in 0..m as usize {
        AT.colptr_[i] = sum;
        sum += work[i];
        work[i] = AT.colptr_[i];
    }
    debug_assert!(sum == nz);
    AT.colptr_[m as usize] = sum;
    for j in 0..n {
        for p in A.begin(j)..A.end(j) {
            let w = &mut work[A.index(p) as usize];
            let put = *w;
            *w += 1;
            *AT.index_mut(put) = j;
            *AT.value_mut(put) = A.value(p);
        }
    }
}

pub fn copy_columns(A: &SparseMatrix, cols: &[Int]) -> SparseMatrix {
    let mut A2 = SparseMatrix::new(A.rows(), 0, 0);
    for &j in cols {
        for p in A.begin(j)..A.end(j) {
            A2.push_back(A.index(p), A.value(p));
        }
        A2.add_column();
    }
    A2
}

pub fn permute_rows(A: &mut SparseMatrix, perm: &[Int]) {
    for p in 0..A.entries() {
        *A.index_mut(p) = perm[A.index(p) as usize];
    }
}

#[inline]
pub fn scale_column(A: &mut SparseMatrix, j: Int, s: f64) {
    for p in A.begin(j)..A.end(j) {
        *A.value_mut(p) *= s;
    }
}

/// Remove diagonal entries from A, storing them in diag if given. Return the
/// number removed.
pub fn remove_diagonal(A: &mut SparseMatrix, mut diag: Option<&mut [f64]>) -> Int {
    let ncol = A.cols() as usize;
    let mut get: usize = 0;
    let mut put: usize = 0;
    for j in 0..ncol {
        if let Some(d) = diag.as_deref_mut() {
            d[j] = 0.0;
        }
        A.colptr_[j] = put as Int;
        while get < A.colptr_[j + 1] as usize {
            if A.rowidx_[get] == j as Int {
                if let Some(d) = diag.as_deref_mut() {
                    d[j] = A.values_[get];
                }
            } else {
                A.rowidx_[put] = A.rowidx_[get];
                A.values_[put] = A.values_[get];
                put += 1;
            }
            get += 1;
        }
    }
    A.colptr_[ncol] = put as Int;
    (get - put) as Int
}

#[inline]
pub fn dot_column(A: &SparseMatrix, j: Int, rhs: &[f64]) -> f64 {
    let mut d = 0.0;
    for p in A.begin(j)..A.end(j) {
        d += rhs[A.index(p) as usize] * A.value(p);
    }
    d
}

#[inline]
pub fn scatter_column(A: &SparseMatrix, j: Int, alpha: f64, lhs: &mut [f64]) {
    for p in A.begin(j)..A.end(j) {
        lhs[A.index(p) as usize] += alpha * A.value(p);
    }
}

/// lhs += alpha*A*rhs or lhs += alpha*A'*rhs.
pub fn multiply_add(A: &SparseMatrix, rhs: &[f64], alpha: f64, lhs: &mut [f64], trans: u8) {
    let m = A.rows();
    let n = A.cols();
    if trans == b't' || trans == b'T' {
        debug_assert!(rhs.len() as Int == m && lhs.len() as Int == n);
        for j in 0..n {
            lhs[j as usize] += alpha * dot_column(A, j, rhs);
        }
    } else {
        debug_assert!(rhs.len() as Int == n && lhs.len() as Int == m);
        for j in 0..n {
            scatter_column(A, j, alpha * rhs[j as usize], lhs);
        }
    }
}

/// lhs += A*D*D*A'*rhs, D = identity if None.
pub fn add_normal_product(A: &SparseMatrix, D: Option<&[f64]>, rhs: &[f64], lhs: &mut [f64]) {
    let m = A.rows();
    let n = A.cols();
    debug_assert!(rhs.len() as Int == m && lhs.len() as Int == m);
    let _ = m;
    for j in 0..n {
        let mut temp = dot_column(A, j, rhs);
        if let Some(D) = D {
            temp *= D[j as usize] * D[j as usize];
        }
        scatter_column(A, j, temp, lhs);
    }
}

/// Triangular solve with A or A' (trans 't'/'T'). uplo starts with 'u'/'U'
/// for upper. If unitdiag is 0, the diagonal entry is the last (upper) or
/// first (lower) of each column. Return the number of nonzeros in the
/// solution.
pub fn triangular_solve(A: &SparseMatrix, x: &mut [f64], trans: u8, uplo: &str, unitdiag: i32) -> Int {
    let ncol = A.cols();
    let Ap = &A.colptr_;
    let Ai = &A.rowidx_;
    let Ax = &A.values_;
    let upper = matches!(uplo.as_bytes()[0], b'u' | b'U');
    let ud = unitdiag != 0;
    let mut nz: Int = 0;
    if trans == b't' || trans == b'T' {
        if upper {
            for i in 0..ncol as usize {
                let begin = Ap[i] as usize;
                let end = (Ap[i + 1] - if ud { 0 } else { 1 }) as usize;
                let mut d = 0.0;
                for p in begin..end {
                    d += x[Ai[p] as usize] * Ax[p];
                }
                x[i] -= d;
                if !ud {
                    debug_assert!(Ai[end] == i as Int);
                    x[i] /= Ax[end];
                }
                if x[i] != 0.0 {
                    nz += 1;
                }
            }
        } else {
            for i in (0..ncol as usize).rev() {
                let begin = (Ap[i] + if ud { 0 } else { 1 }) as usize;
                let end = Ap[i + 1] as usize;
                let mut d = 0.0;
                for p in begin..end {
                    d += x[Ai[p] as usize] * Ax[p];
                }
                x[i] -= d;
                if !ud {
                    debug_assert!(Ai[begin - 1] == i as Int);
                    x[i] /= Ax[begin - 1];
                }
                if x[i] != 0.0 {
                    nz += 1;
                }
            }
        }
    } else if upper {
        for j in (0..ncol as usize).rev() {
            let begin = Ap[j] as usize;
            let end = (Ap[j + 1] - if ud { 0 } else { 1 }) as usize;
            if !ud {
                debug_assert!(Ai[end] == j as Int);
                x[j] /= Ax[end];
            }
            let temp = x[j];
            if temp != 0.0 {
                for p in begin..end {
                    x[Ai[p] as usize] -= Ax[p] * temp;
                }
                nz += 1;
            }
        }
    } else {
        for j in 0..ncol as usize {
            let begin = (Ap[j] + if ud { 0 } else { 1 }) as usize;
            let end = Ap[j + 1] as usize;
            if !ud {
                debug_assert!(Ai[begin - 1] == j as Int);
                x[j] /= Ax[begin - 1];
            }
            let temp = x[j];
            if temp != 0.0 {
                for p in begin..end {
                    x[Ai[p] as usize] -= Ax[p] * temp;
                }
                nz += 1;
            }
        }
    }
    nz
}

/// x = U\(L\x), L unit lower, U upper with diagonal last.
pub fn forward_solve(L: &SparseMatrix, U: &SparseMatrix, x: &mut [f64]) {
    triangular_solve(L, x, b'n', "lower", 1);
    triangular_solve(U, x, b'n', "upper", 0);
}

/// x = L'\(U'\x).
pub fn backward_solve(L: &SparseMatrix, U: &SparseMatrix, x: &mut [f64]) {
    triangular_solve(U, x, b't', "upper", 0);
    triangular_solve(L, x, b't', "lower", 1);
}

/// `Onenorm(const SparseMatrix&)`: maximum column sum.
pub fn onenorm(A: &SparseMatrix) -> f64 {
    let mut norm: f64 = 0.0;
    for j in 0..A.cols() {
        let mut colsum = 0.0;
        for p in A.begin(j)..A.end(j) {
            colsum += A.value(p).abs();
        }
        norm = if norm < colsum { colsum } else { norm }; // std::max
    }
    norm
}

/// `Infnorm(const SparseMatrix&)`: maximum row sum.
pub fn infnorm(A: &SparseMatrix) -> f64 {
    let mut rowsum = vec![0.0; A.rows() as usize];
    for j in 0..A.cols() {
        for p in A.begin(j)..A.end(j) {
            rowsum[A.index(p) as usize] += A.value(p).abs();
        }
    }
    utils::infnorm(&rowsum)
}

/// Estimate the 1-norm of the inverse of a triangular matrix.
pub fn normest_inverse(A: &SparseMatrix, uplo: &str, unitdiag: i32) -> f64 {
    let m = A.rows();
    let mut x = vec![0.0; m as usize];
    debug_assert!(A.rows() == A.cols());
    let ud = unitdiag != 0;
    if matches!(uplo.as_bytes()[0], b'u' | b'U') {
        for j in 0..m {
            let begin = A.begin(j);
            let mut end = A.end(j);
            if !ud {
                end -= 1;
            }
            let mut temp = 0.0;
            for p in begin..end {
                temp -= x[A.index(p) as usize] * A.value(p);
            }
            temp += if temp >= 0.0 { 1.0 } else { -1.0 };
            if !ud {
                debug_assert!(A.index(end) == j);
                temp /= A.value(end);
            }
            x[j as usize] = temp;
        }
    } else {
        for j in (0..m).rev() {
            let mut begin = A.begin(j);
            let end = A.end(j);
            if !ud {
                begin += 1;
            }
            let mut temp = 0.0;
            for p in begin..end {
                temp -= x[A.index(p) as usize] * A.value(p);
            }
            temp += if temp >= 0.0 { 1.0 } else { -1.0 };
            if !ud {
                debug_assert!(A.index(begin - 1) == j);
                temp /= A.value(begin - 1);
            }
            x[j as usize] = temp;
        }
    }
    let x1norm = utils::onenorm(&x);
    let xinfnorm = utils::infnorm(&x);
    triangular_solve(A, &mut x, b'n', uplo, unitdiag);
    let y1norm = utils::onenorm(&x);
    let q = y1norm / x1norm;
    if q < xinfnorm { xinfnorm } else { q } // std::max
}
