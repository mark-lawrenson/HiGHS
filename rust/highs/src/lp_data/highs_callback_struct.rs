//! Port of `highs/lp_data/HighsCallbackStruct.h`: the pointer-based callback
//! data of the C API.

use std::ffi::{c_char, c_int, c_void};

use crate::util::highs_int::HighsInt;

/// Struct to handle callback output data
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HighsCallbackDataOut {
    /// cast of HighsCallbackOutput
    pub cbdata: *mut c_void,
    /// cast of HighsLogType
    pub log_type: c_int,
    pub running_time: f64,
    pub simplex_iteration_count: HighsInt,
    pub ipm_iteration_count: HighsInt,
    pub pdlp_iteration_count: HighsInt,
    pub qpasm_iteration_count: HighsInt,
    pub objective_function_value: f64,
    pub mip_node_count: i64,
    pub mip_total_lp_iterations: i64,
    pub mip_primal_bound: f64,
    pub mip_dual_bound: f64,
    pub mip_gap: f64,
    pub mip_solution: *mut f64,
    pub mip_solution_size: HighsInt,
    pub cutpool_num_col: HighsInt,
    pub cutpool_num_cut: HighsInt,
    pub cutpool_num_nz: HighsInt,
    pub cutpool_start: *mut HighsInt,
    pub cutpool_index: *mut HighsInt,
    pub cutpool_value: *mut f64,
    pub cutpool_lower: *mut f64,
    pub cutpool_upper: *mut f64,
    pub qp_solution: *mut f64,
    pub qp_solution_size: HighsInt,
    pub external_solution_query_origin: HighsInt,
}

/// Some external packages (e.g., jump) currently assume that the first 2
/// fields of this struct are interrupt and solution. Rearranging the struct
/// may be a breaking change.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HighsCallbackDataIn {
    pub user_interrupt: c_int,
    pub user_solution: *mut f64,
    /// cast of HighsCallbackInput (for internal use)
    pub cbdata: *mut c_void,
    pub user_has_solution: c_int,
    pub user_solution_size: HighsInt,
}

/// Additional callback handling
pub type HighsCCallbackType = Option<
    unsafe extern "C" fn(
        c_int,
        *const c_char,
        *const HighsCallbackDataOut,
        *mut HighsCallbackDataIn,
        *mut c_void,
    ),
>;

pub type HighsCHessianFunctionType = Option<
    unsafe extern "C" fn(
        HighsInt,
        *const HighsInt,
        *const HighsInt,
        *const f64,
        *mut HighsInt,
        *mut HighsInt,
        *mut f64,
        *mut c_void,
    ) -> HighsInt,
>;
