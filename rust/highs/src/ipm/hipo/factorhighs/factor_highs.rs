//! Port of `highs/ipm/hipo/factorhighs/FactorHighs.cpp`, `FactorHighs.h`.
use super::analyse::Analyse;
use super::clique_stack::CliqueStack;
use super::factorise::Factorise;
use super::numeric::Numeric;
use super::data_collector::DataCollector;
use super::factor_highs_options::FHoptions;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::logger::Logger;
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
    // SAFETY: an external logger is owned by the caller (the IPM solver),
    // which outlives this solver; a local one is owned by local_logger_.
    logger_: Option<*const Logger>,
    local_logger_: Option<Box<Logger>>,
    data_: DataCollector,
    N_: Numeric,
    serial_stack_: CliqueStack,
    options_: FHoptions,
    // Columns of factorisation, stored by supernode, allocated the first time
    // they are used and reused by later factorisations.
    sn_columns_: Vec<Vec<f64>>,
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
    pub fn get_logger(&self) -> Option<&Logger> {
        // SAFETY: see the field.
        self.logger_.map(|p| unsafe { &*p })
    }

    /// Pass the Logger object to be used for logging. Alternatively, printf
    /// can be used for logging, by passing None and setting use_printf.
    pub fn set_logger(&mut self, logger: Option<&Logger>, use_printf: bool) {
        self.local_logger_ = None;
        match logger {
            Some(l) => self.logger_ = Some(l as *const Logger),
            None => {
                let b = Box::new(Logger::new(use_printf));
                self.logger_ = Some(&*b as *const Logger);
                self.local_logger_ = Some(b);
            }
        }
    }

    pub fn new_iter(&mut self) {
        self.data_.append();
    }

    /// Perform analyse phase of matrix with sparsity pattern given by rows
    /// and ptr, and store symbolic factorisation in object S.
    pub fn analyse(
        &mut self,
        S: &mut Symbolic,
        n: Int,
        nz: Int,
        rows: &[Int],
        ptr: &[Int],
        signs: &[Int],
        perm: &[Int],
    ) -> Int {
        // SAFETY: see the field logger_.
        let logger = self.logger_.map(|p| unsafe { &*p });
        let mut an_obj = Analyse::new(n, nz, rows, ptr, signs, &self.options_, logger, &mut self.data_, perm);
        an_obj.run(S)
    }

    /// Perform factorise phase of matrix given by rows, ptr, vals, and store
    /// numerical factorisation in this solver. See ReturnValues for errors
    /// (the C++ returns the bool of Factorise::run as Int).
    pub fn factorise(&mut self, S: &Symbolic, n: Int, nz: Int, rows: &[Int], ptr: &[Int], vals: &[f64]) -> Int {
        // SAFETY: see the field logger_.
        let logger = self.logger_.map(|p| unsafe { &*p });
        let mut fact_obj = Factorise::new(
            S,
            n,
            nz,
            rows,
            ptr,
            vals,
            &self.options_,
            logger,
            &self.data_,
            &mut self.sn_columns_,
            Some(&mut self.serial_stack_),
        );
        fact_obj.run(&mut self.N_) as Int
    }

    /// Perform solve phase with rhs given by x, which is overwritten with the
    /// solution. Multiple rhs are supported, solved one after the other.
    pub fn solve(&self, x: &mut [f64], k: Int) -> Int {
        // SAFETY: x holds k right-hand sides of the factorised size.
        unsafe { self.N_.solve(x.as_mut_ptr(), k, &self.sn_columns_, &self.options_) }
    }
    pub fn forward_solve(&self, x: &mut [f64], k: Int) -> Int {
        unsafe { self.N_.forward_solve(x.as_mut_ptr(), k, &self.sn_columns_, &self.options_) }
    }
    pub fn diag_solve(&self, x: &mut [f64], k: Int) -> Int {
        unsafe { self.N_.diag_solve(x.as_mut_ptr(), k, &self.sn_columns_, &self.options_) }
    }
    pub fn backward_solve(&self, x: &mut [f64], k: Int) -> Int {
        unsafe { self.N_.backward_solve(x.as_mut_ptr(), k, &self.sn_columns_, &self.options_) }
    }

    /// Extract the regularisation values used, including static and dynamic.
    pub fn get_regularisation(&self, reg: &mut [f64]) {
        self.N_.get_reg(reg);
    }

    /// Number of positive, negative and zero pivots, with tol as tolerance
    /// for zero.
    pub fn inertia(&self, pos: &mut Int, neg: &mut Int, zero: &mut Int, tol: f64) {
        self.N_.inertia(pos, neg, zero, tol, &self.sn_columns_, &self.options_);
    }

    pub fn iperm(&self, S: &Symbolic, ip: &mut [Int]) {
        let offset = if self.options_.one_indexing { 1 } else { 0 };
        for (i, &v) in S.iperm().iter().enumerate() {
            ip[i] = v + offset;
        }
    }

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
