//! Port of `highs/ipm/hipo/factorhighs/FactorHighs.cpp`, `FactorHighs.h`.
use super::factor_highs_options::FHoptions;
use crate::ext::amd::amd::{AMD_CONTROL, AMD_INFO, AMD_OK};
use crate::ext::amd::amd_defaults::Highs_amd_defaults;
use crate::ext::amd::amd_order::Highs_amd_order;
use crate::ext::metis::libmetis::auxapi::Highs_METIS_SetDefaultOptions;
use crate::ext::metis::libmetis::ometis::Highs_METIS_NodeND;
use crate::ext::metis::metis::{
    METIS_NOPTIONS, METIS_OK, METIS_OPTION_DBGLVL, METIS_OPTION_NO2HOP, METIS_OPTION_SEED, idx_t,
};
use crate::ext::rcm::rcm::Highs_genrcm;
use crate::ipm::hipo::auxiliary::auxiliary::full_from_lower;
use crate::ipm::hipo::auxiliary::int_config::Int;
use std::ffi::c_void;

pub use super::factor_highs_options::StopCallback;

#[derive(Default)]
pub struct FHsolver {
    options_: FHoptions,
}

/// Full copy of the matrix, without diagonal entries, as metis, amd and rcm
/// require, from its lower triangle.
fn get_full(
    n: Int,
    nz: Int,
    rows: &[Int],
    ptr: &[Int],
    one_indexing: bool,
    full_ptr_v: &mut Vec<Int>,
    full_rows_v: &mut Vec<Int>,
) {
    let mut rows_tmp: Vec<Int> = rows[..nz as usize].to_vec();
    let mut ptr_tmp: Vec<Int> = ptr[..n as usize + 1].to_vec();

    if one_indexing {
        for i in rows_tmp.iter_mut() {
            *i -= 1;
        }
        for i in ptr_tmp.iter_mut() {
            *i -= 1;
        }
    }

    // metis, amd, rcm require a full copy of the matrix, without diagonal
    // entries
    full_from_lower(n, nz, &ptr_tmp, &rows_tmp, full_ptr_v, full_rows_v);
}

impl FHsolver {
    /// Pass a callback that is checked periodically during reorderMetis,
    /// reorderAmd and the factorisation; if it returns nonzero, the
    /// computation stops and returns an error. data is passed to the
    /// callback. Pass None to remove the callback.
    pub fn set_stop_callback(&mut self, should_stop: Option<StopCallback>, data: *mut c_void) {
        self.options_.should_stop = should_stop;
        self.options_.stop_data = data;
    }

    pub fn set_regularisation(&mut self, reg_p: f64, reg_d: f64) {
        self.options_.reg_p = reg_p;
        self.options_.reg_d = reg_d;
    }

    pub fn set_block_size(&mut self, nb: Int) {
        if nb > 0 {
            self.options_.nb = nb;
        }
    }

    pub fn set_pivoting(&mut self, pivoting: bool) {
        self.options_.pivoting = pivoting;
    }

    pub fn set_parallel(&mut self, tree: bool, node: bool) {
        self.options_.parallel_tree = tree;
        self.options_.parallel_node = node;
    }

    pub fn set_parallel_solve(&mut self, forward: bool, backward: bool, diag: bool) {
        self.options_.parallel_forward = forward;
        self.options_.parallel_backward = backward;
        self.options_.parallel_diag = diag;
    }

    pub fn set_one_indexing(&mut self, one_indexing: bool) {
        self.options_.one_indexing = one_indexing;
    }

    /// The full pattern to order: the input itself when full_matrix_0,
    /// otherwise built from the lower triangle into the given vectors.
    fn full<'a>(
        &self,
        n: Int,
        nz: Int,
        rows: &'a [Int],
        ptr: &'a [Int],
        full_matrix_0: bool,
        full_ptr_v: &'a mut Vec<Int>,
        full_rows_v: &'a mut Vec<Int>,
    ) -> (&'a [Int], &'a [Int]) {
        if full_matrix_0 {
            (ptr, rows)
        } else {
            get_full(n, nz, rows, ptr, self.options_.one_indexing, full_ptr_v, full_rows_v);
            (full_ptr_v, full_rows_v)
        }
    }

    /// Compute fill-reducing permutation using nested dissection (Metis).
    /// Set full_matrix_0 = false if the sparsity pattern in rows and ptr
    /// corresponds to the lower triangle of the matrix, true if it
    /// corresponds to the full matrix (without the diagonal entries), with
    /// 0-based indexing.
    pub fn reorder_metis(
        &self,
        mut n: Int,
        nz: Int,
        rows: &[Int],
        ptr: &[Int],
        perm: &mut [Int],
        full_matrix_0: bool,
        seed: Int,
    ) -> Int {
        let (mut fp, mut fr) = (Vec::new(), Vec::new());
        let (full_ptr, full_rows) = self.full(n, nz, rows, ptr, full_matrix_0, &mut fp, &mut fr);

        let mut options = [0 as idx_t; METIS_NOPTIONS];
        Highs_METIS_SetDefaultOptions(&mut options);
        options[METIS_OPTION_SEED] = seed;

        options[METIS_OPTION_DBGLVL] = 0;

        // no2hop improves the quality of ordering in general
        options[METIS_OPTION_NO2HOP] = 1;

        let mut iperm = vec![0 as Int; n as usize];

        let status = Highs_METIS_NodeND(
            &mut n,
            full_ptr,
            full_rows,
            None,
            Some(&options),
            perm,
            &mut iperm,
            self.options_.should_stop,
            self.options_.stop_data,
        );

        if self.options_.one_indexing {
            for p in perm[..n as usize].iter_mut() {
                *p += 1;
            }
        }

        (status != METIS_OK) as Int
    }

    /// Compute fill-reducing permutation using approximate minimum degree.
    pub fn reorder_amd(&self, n: Int, nz: Int, rows: &[Int], ptr: &[Int], perm: &mut [Int], full_matrix_0: bool) -> Int {
        let (mut fp, mut fr) = (Vec::new(), Vec::new());
        let (full_ptr, full_rows) = self.full(n, nz, rows, ptr, full_matrix_0, &mut fp, &mut fr);

        let mut control = [0f64; AMD_CONTROL];
        Highs_amd_defaults(&mut control);
        let mut info = [0f64; AMD_INFO];

        let status = Highs_amd_order(
            n,
            full_ptr,
            full_rows,
            perm,
            Some(&control),
            Some(&mut info),
            self.options_.should_stop,
            self.options_.stop_data,
        );

        if self.options_.one_indexing {
            for p in perm[..n as usize].iter_mut() {
                *p += 1;
            }
        }

        (status != AMD_OK) as Int
    }

    /// Compute fill-reducing permutation using reverse Cuthill-McKee.
    pub fn reorder_rcm(&self, n: Int, nz: Int, rows: &[Int], ptr: &[Int], perm: &mut [Int], full_matrix_0: bool) -> Int {
        let (mut fp, mut fr) = (Vec::new(), Vec::new());
        let (full_ptr, full_rows) = self.full(n, nz, rows, ptr, full_matrix_0, &mut fp, &mut fr);

        let status = Highs_genrcm(n, full_ptr[n as usize], full_ptr, full_rows, perm);

        if self.options_.one_indexing {
            for p in perm[..n as usize].iter_mut() {
                *p += 1;
            }
        }

        (status != 0) as Int
    }
}
