//! Port of `highs/ipm/ipx/lu_factorization.cc`, `lu_factorization.h`: a
//! factorization without updates, and its stability estimate.

use super::ipx_internal::*;
use super::sparse_matrix::*;
use super::utils::{inverse_perm, onenorm as vonenorm};

pub trait LuFactorization {
    fn stability_mut(&mut self) -> &mut f64;
    fn stability_ref(&self) -> f64;

    fn _factorize(
        &mut self, dim: Int, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], pivottol: f64,
        strict_abs_pivottol: bool, L: &mut SparseMatrix, U: &mut SparseMatrix, rowperm: &mut Vec<Int>,
        colperm: &mut Vec<Int>, dependent_cols: &mut Vec<Int>,
    );

    /// Factorize B[rowperm,colperm] = L*U with dependent columns replaced by
    /// unit columns, and estimate the stability.
    fn factorize(
        &mut self, dim: Int, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], pivottol: f64,
        strict_abs_pivottol: bool, L: &mut SparseMatrix, U: &mut SparseMatrix, rowperm: &mut Vec<Int>,
        colperm: &mut Vec<Int>, dependent_cols: &mut Vec<Int>,
    ) {
        self._factorize(dim, Bbegin, Bend, Bi, Bx, pivottol, strict_abs_pivottol, L, U, rowperm, colperm, dependent_cols);
        *self.stability_mut() = stability_estimate(Bbegin, Bend, Bi, Bx, L, U, rowperm, colperm, dependent_cols);
    }
    fn stability(&self) -> f64 {
        self.stability_ref()
    }
}

fn permuted_matrix(
    Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], rowperm: &[Int], colperm: &[Int], dependent_cols: &[Int],
) -> SparseMatrix {
    let dim = rowperm.len() as Int;
    let permuted_row = inverse_perm(rowperm);
    let mut dependent = vec![false; dim as usize];
    for &k in dependent_cols {
        dependent[k as usize] = true;
    }
    let mut B = SparseMatrix::new(dim, 0, 0);
    for k in 0..dim as usize {
        if dependent[k] {
            B.push_back(k as Int, 1.0);
        } else {
            let j = colperm[k] as usize;
            for p in Bbegin[j] as usize..Bend[j] as usize {
                B.push_back(permuted_row[Bi[p] as usize], Bx[p]);
            }
        }
        B.add_column();
    }
    B
}

fn solve_forward(L: &SparseMatrix, U: &SparseMatrix, rhs: &mut [f64], lhs: &mut [f64]) {
    let dim = rhs.len();
    lhs.fill(0.0);
    for i in 0..dim {
        rhs[i] = if lhs[i] >= 0.0 { 1.0 } else { -1.0 };
        lhs[i] += rhs[i];
        let a = -lhs[i];
        scatter_column(L, i as Int, a, lhs);
    }
    triangular_solve(U, lhs, b'n', "upper", 0);
}

fn solve_backward(L: &SparseMatrix, U: &SparseMatrix, rhs: &mut [f64], lhs: &mut [f64]) {
    let dim = rhs.len();
    lhs.fill(0.0);
    for j in 0..dim {
        lhs[j] -= dot_column(U, j as Int, lhs);
        rhs[j] = if lhs[j] >= 0.0 { 1.0 } else { -1.0 };
        lhs[j] += rhs[j];
        let p = U.end(j as Int) - 1;
        debug_assert!(U.index(p) == j as Int);
        lhs[j] /= U.value(p);
    }
    triangular_solve(L, lhs, b't', "lower", 1);
}

fn stability_estimate(
    Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], L: &SparseMatrix, U: &SparseMatrix, rowperm: &[Int],
    colperm: &[Int], dependent_cols: &[Int],
) -> f64 {
    let dim = rowperm.len();
    let mut rhs = vec![0.0; dim];
    let mut lhs = vec![0.0; dim];
    let B = permuted_matrix(Bbegin, Bend, Bi, Bx, rowperm, colperm, dependent_cols);
    let onenorm_ = onenorm(&B);
    let infnorm_ = infnorm(&B);

    solve_forward(L, U, &mut rhs, &mut lhs);
    let norm_ftran = vonenorm(&lhs);
    multiply_add(&B, &lhs, -1.0, &mut rhs, b'N');
    let norm_ftran_res = vonenorm(&rhs);

    solve_backward(L, U, &mut rhs, &mut lhs);
    let norm_btran = vonenorm(&lhs);
    multiply_add(&B, &lhs, -1.0, &mut rhs, b'T');
    let norm_btran_res = vonenorm(&rhs);

    let a = norm_ftran_res / (dim as f64 + onenorm_ * norm_ftran);
    let b = norm_btran_res / (dim as f64 + infnorm_ * norm_btran);
    if a < b { b } else { a } // std::max
}
