//! Port of `highs/ipm/hipo/factorhighs/FactorHighs.cpp`, `FactorHighs.h`.
use crate::ipm::hipo::auxiliary::int_config::Int;
use std::ffi::c_void;

/// C-style callback that returns nonzero to stop a long computation early.
pub type StopCallback = fn(data: *mut c_void) -> i32;

#[derive(Default)]
pub struct FHsolver {}

impl FHsolver {
    pub fn set_stop_callback(&mut self, should_stop: Option<StopCallback>, data: *mut c_void) {
        todo!()
    }
    pub fn reorder_metis(
        &self,
        n: Int,
        nz: Int,
        rows: &[Int],
        ptr: &[Int],
        perm: &mut [Int],
        full_matrix_0: bool,
        seed: Int,
    ) -> Int {
        todo!()
    }
    pub fn reorder_amd(&self, n: Int, nz: Int, rows: &[Int], ptr: &[Int], perm: &mut [Int], full_matrix_0: bool) -> Int {
        todo!()
    }
    pub fn reorder_rcm(&self, n: Int, nz: Int, rows: &[Int], ptr: &[Int], perm: &mut [Int], full_matrix_0: bool) -> Int {
        todo!()
    }
}
