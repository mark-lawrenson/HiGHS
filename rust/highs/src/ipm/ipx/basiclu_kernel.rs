//! Port of `highs/ipm/ipx/basiclu_kernel.cc`, `basiclu_kernel.h`: BASICLU as
//! a factorization without updates, used by ForrestTomlin when
//! lu_kernel > 0 (no HiGHS option sets it).

use super::ipx_internal::*;
use super::lu_factorization::LuFactorization;
use super::sparse_matrix::{remove_diagonal, SparseMatrix};
use crate::ipm::basiclu::basiclu::*;

#[derive(Default)]
pub struct BasicLuKernel {
    stability_: f64,
}

impl LuFactorization for BasicLuKernel {
    fn stability_mut(&mut self) -> &mut f64 {
        &mut self.stability_
    }
    fn stability_ref(&self) -> f64 {
        self.stability_
    }

    fn _factorize(
        &mut self, dim: Int, Bbegin: &[Int], Bend: &[Int], Bi: &[Int], Bx: &[f64], pivottol: f64,
        strict_abs_pivottol: bool, L: &mut SparseMatrix, U: &mut SparseMatrix, rowperm: &mut Vec<Int>,
        colperm: &mut Vec<Int>, dependent_cols: &mut Vec<Int>,
    ) {
        let mut obj = basiclu_object::default();
        let err = basiclu_obj_initialize(&mut obj, dim);
        if err != BASICLU_OK {
            panic!("basiclu_obj_initialize failed");
        }
        obj.xstore[BASICLU_REL_PIVOT_TOLERANCE as usize] = pivottol;
        if strict_abs_pivottol {
            obj.xstore[BASICLU_ABS_PIVOT_TOLERANCE as usize] = kLuDependencyTol;
            obj.xstore[BASICLU_REMOVE_COLUMNS as usize] = 1.0;
        }
        let err = basiclu_obj_factorize(&mut obj, Bbegin, Bend, Bi, Bx);
        if err != BASICLU_OK && err != BASICLU_WARNING_singular_matrix {
            panic!("basiclu_obj_factorize failed");
        }

        // Extract factors. Dependent columns are at the end of the BASICLU
        // pivot sequence.
        let rank = obj.xstore[BASICLU_RANK as usize] as Int;
        dependent_cols.clear();
        for k in rank..dim {
            dependent_cols.push(k);
        }
        let lnz = obj.xstore[BASICLU_LNZ as usize];
        let unz = obj.xstore[BASICLU_UNZ as usize];
        L.resize(dim, dim, (dim as f64 + lnz) as Int);
        U.resize(dim, dim, (dim as f64 + unz) as Int);
        rowperm.resize(dim as usize, 0);
        colperm.resize(dim as usize, 0);
        let err = basiclu_obj_get_factors(
            &mut obj, Some(rowperm), Some(colperm), Some(&mut L.colptr_), Some(&mut L.rowidx_), Some(&mut L.values_),
            Some(&mut U.colptr_), Some(&mut U.rowidx_), Some(&mut U.values_),
        );
        if err != BASICLU_OK {
            panic!("basiclu_obj_get_factors failed");
        }

        // Remove unit diagonal from L.
        let num_dropped = remove_diagonal(L, None);
        debug_assert!(num_dropped == dim);
        debug_assert!(L.entries() as f64 == lnz);
        let _ = num_dropped;
        basiclu_obj_free(&mut obj);
    }
}
