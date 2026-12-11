//! Port of `highs/ipm/hipo/factorhighs/FactorHighsOptions.h`.
use super::factor_highs_settings::kBlockSize;
use crate::ipm::hipo::auxiliary::int_config::Int;
use std::ffi::c_void;

/// C-style callback that returns nonzero to stop a long computation early.
/// It must not panic and may be called concurrently.
pub type StopCallback = fn(data: *mut c_void) -> i32;

#[derive(Clone, Copy)]
pub struct FHoptions {
    pub should_stop: Option<StopCallback>,
    pub stop_data: *mut c_void,
    pub reg_p: f64,
    pub reg_d: f64,
    pub nb: Int,
    pub pivoting: bool,
    pub one_indexing: bool,
    pub parallel_tree: bool,
    pub parallel_node: bool,
    pub parallel_forward: bool,
    pub parallel_backward: bool,
    pub parallel_diag: bool,
}

// The callback is required to be callable concurrently, as in the C++.
unsafe impl Send for FHoptions {}
unsafe impl Sync for FHoptions {}

impl Default for FHoptions {
    fn default() -> Self {
        FHoptions {
            should_stop: None,
            stop_data: std::ptr::null_mut(),
            reg_p: 0.0,
            reg_d: 0.0,
            nb: kBlockSize,
            pivoting: true,
            one_indexing: false,
            parallel_tree: false,
            parallel_node: false,
            parallel_forward: false,
            parallel_backward: false,
            parallel_diag: false,
        }
    }
}

impl FHoptions {
    pub fn stop_requested(&self) -> bool {
        match self.should_stop {
            Some(f) => f(self.stop_data) != 0,
            None => false,
        }
    }
}
