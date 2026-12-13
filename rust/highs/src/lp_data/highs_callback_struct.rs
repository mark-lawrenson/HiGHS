//! Rust views of the C-style callback data in `highs/lp_data/HighsCallbackStruct.h`.

use std::ffi::{CStr, c_int};

use crate::util::highs_int::HighsInt;

/// Struct to handle callback output data
#[derive(Debug, Clone, Copy)]
pub struct HighsCallbackDataOut<'a> {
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
    pub mip_solution: &'a [f64],
    pub mip_solution_size: HighsInt,
    pub cutpool_num_col: HighsInt,
    pub cutpool_num_cut: HighsInt,
    pub cutpool_num_nz: HighsInt,
    pub cutpool_start: &'a [HighsInt],
    pub cutpool_index: &'a [HighsInt],
    pub cutpool_value: &'a [f64],
    pub cutpool_lower: &'a [f64],
    pub cutpool_upper: &'a [f64],
    pub qp_solution: &'a [f64],
    pub qp_solution_size: HighsInt,
    pub external_solution_query_origin: HighsInt,
}

#[derive(Debug)]
pub struct HighsCallbackDataIn<'a> {
    pub user_interrupt: c_int,
    pub user_solution: &'a mut [f64],
    pub user_has_solution: c_int,
    pub user_solution_size: HighsInt,
}

/// Additional callback handling
pub type HighsCCallbackType = Box<dyn FnMut(c_int, &CStr, &HighsCallbackDataOut, &mut HighsCallbackDataIn) + Send>;
