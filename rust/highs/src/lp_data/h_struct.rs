//! Port of `highs/lp_data/HStruct.h`.
//!
//! The methods of these structs are defined in HighsLp.cpp, HighsSolution.cpp,
//! HighsInterface.cpp, HighsLpUtils.cpp and HighsHessian.cpp in the C++; they are
//! in `impl` blocks of those modules.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsSolution {
    pub value_valid: bool,
    pub dual_valid: bool,
    pub col_value: Vec<f64>,
    pub col_dual: Vec<f64>,
    pub row_value: Vec<f64>,
    pub row_dual: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct HighsObjectiveSolution {
    pub objective: f64,
    pub col_value: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct RefactorInfo {
    pub use_: bool,
    pub pivot_row: Vec<HighsInt>,
    pub pivot_var: Vec<HighsInt>,
    pub pivot_type: Vec<i8>,
    pub build_synthetic_tick: f64,
}

/// Unused, but retained since there is a const reference to this in a deprecated method
#[derive(Clone, Debug, Default)]
pub struct HotStart {
    pub valid: bool,
    pub refactor_info: RefactorInfo,
    pub nonbasicMove: Vec<i8>,
}

/// Logical flags for a HiGHS basis:
///
/// valid: has been factored by HiGHS
///
/// alien: a basis that's been set externally, so cannot be assumed to even have the
/// right number of basic and nonbasic variables
///
/// useful: a basis that may be useful
#[derive(Clone, Debug, PartialEq)]
pub struct HighsBasis {
    pub valid: bool,
    pub alien: bool,
    pub useful: bool,
    pub was_alien: bool,
    pub debug_id: HighsInt,
    pub debug_update_count: HighsInt,
    pub debug_origin_name: String,
    pub col_status: Vec<HighsBasisStatus>,
    pub row_status: Vec<HighsBasisStatus>,
}

impl Default for HighsBasis {
    fn default() -> Self {
        HighsBasis {
            valid: false,
            alien: true,
            useful: false,
            was_alien: true,
            debug_id: -1,
            debug_update_count: -1,
            debug_origin_name: "None".to_string(),
            col_status: Vec::new(),
            row_status: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsScale {
    pub strategy: HighsInt,
    pub has_scaling: bool,
    pub num_col: HighsInt,
    pub num_row: HighsInt,
    pub cost: f64,
    pub col: Vec<f64>,
    pub row: Vec<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsLpMods {
    /// Semi-variables with zero lower bound that are treated as non-semi
    pub save_non_semi_variable_index: Vec<HighsInt>,

    /// Semi-variables with inconsistent bounds that are fixed at zero
    pub save_inconsistent_semi_variable_index: Vec<HighsInt>,
    pub save_inconsistent_semi_variable_lower_bound_value: Vec<f64>,
    pub save_inconsistent_semi_variable_upper_bound_value: Vec<f64>,
    pub save_inconsistent_semi_variable_type: Vec<HighsVarType>,

    /// Semi-variables whose lower bound is ignored when solving the relaxation
    pub save_relaxed_semi_variable_lower_bound_index: Vec<HighsInt>,
    pub save_relaxed_semi_variable_lower_bound_value: Vec<f64>,

    /// Semi-variables whose upper bound is too large to be used as a big-M
    pub save_tightened_semi_variable_upper_bound_index: Vec<HighsInt>,
    pub save_tightened_semi_variable_upper_bound_value: Vec<f64>,

    /// Variables with infinite costs that are fixed during solve
    pub save_inf_cost_variable_index: Vec<HighsInt>,
    pub save_inf_cost_variable_cost: Vec<f64>,
    pub save_inf_cost_variable_lower: Vec<f64>,
    pub save_inf_cost_variable_upper: Vec<f64>,
}

/// The C++ `std::unordered_map<std::string, int>`. HiGHS only looks names up in it
/// and never iterates it, so its order does not reach a result.
#[derive(Clone, Debug, Default)]
pub struct HighsNameHash {
    pub name2index: HashMap<String, i32>,
}

impl HighsNameHash {
    pub fn size(&self) -> usize {
        self.name2index.len()
    }
    pub fn clear(&mut self) {
        self.name2index.clear();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsPresolveRuleLog {
    pub call: HighsInt,
    pub col_removed: HighsInt,
    pub row_removed: HighsInt,
}

#[derive(Clone, Debug, Default)]
pub struct HighsPresolveLog {
    pub rule: Vec<HighsPresolveRuleLog>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsIllConditioningRecord {
    pub index: HighsInt,
    pub multiplier: f64,
}

#[derive(Clone, Debug, Default)]
pub struct HighsIllConditioning {
    pub record: Vec<HighsIllConditioningRecord>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HighsLinearObjective {
    pub weight: f64,
    pub offset: f64,
    pub coefficients: Vec<f64>,
    pub abs_tolerance: f64,
    pub rel_tolerance: f64,
    pub priority: HighsInt,
}

impl Default for HighsLinearObjective {
    fn default() -> Self {
        HighsLinearObjective {
            weight: 0.0,
            offset: 0.0,
            coefficients: Vec::new(),
            abs_tolerance: -1.0,
            rel_tolerance: -1.0,
            priority: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsProfilingRecord {
    pub num_call: Vec<HighsInt>,
    pub run_time: Vec<f64>,
    pub start_time: Vec<f64>,
}

#[derive(Debug)]
pub struct HighsProfiling {
    /// SAFETY: points at the `HighsTimer` of the `Highs` that owns this profiling,
    /// which outlives it; null until `initialize`.
    pub timer: *mut HighsTimer,
    pub multi_threaded: bool,
    pub model_name_: String,
    pub sub_solver_: bool,
    pub mip_: bool,
    pub num_profiling_clock_: HighsInt,
    pub name: Vec<String>,
    /// These vectors are over threads
    pub submip: Vec<u8>,
    pub record: Vec<HighsProfilingRecord>,
    pub submip_record: Vec<HighsProfilingRecord>,
    pub initialized: bool,
}

impl Default for HighsProfiling {
    fn default() -> Self {
        HighsProfiling {
            timer: std::ptr::null_mut(),
            multi_threaded: true,
            model_name_: String::new(),
            sub_solver_: false,
            mip_: false,
            num_profiling_clock_: -1,
            name: Vec::new(),
            submip: Vec::new(),
            record: Vec::new(),
            submip_record: Vec::new(),
            initialized: false,
        }
    }
}

impl HighsProfiling {
    /// Signature added by simplex (solveLpSimplex); api ports the body.
    /// `getHighsProfilingRecord(record_type = kChooseRecord)`.
    pub fn get_highs_profiling_record(&mut self, record_type: HighsInt) -> &mut HighsProfilingRecord {
        todo!()
    }

    /// Signature added by mip-cuts (HighsSeparator::run); api ports the body.
    pub fn start(&mut self, profiling_clock: HighsInt, restart: bool) {
        todo!()
    }

    /// Signature added by mip-cuts (HighsSeparator::run); api ports the body.
    pub fn stop(&mut self, profiling_clock: HighsInt) {
        todo!()
    }

    /// Signature added by mip-cuts (solveSubMip); api ports the body.
    pub fn my_thread(&mut self) -> HighsInt {
        todo!()
    }

    /// Signature added by mip-cuts (HighsLpRelaxation::run); api ports the body.
    pub fn is_sub_mip(&mut self) -> bool {
        todo!()
    }

    /// Signature added by mip-cuts (solveSubMip); api ports the body.
    pub fn set_sub_mip(&mut self, submip: bool) {
        todo!()
    }

    /// Signature added by mip-cuts (solveSubMip); api ports the body.
    /// `running(profiling_clock, record_type = kChooseRecord)`.
    pub fn running(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> bool {
        todo!()
    }

    /// Signature added by mip-cuts (solveSubMip); api ports the body.
    pub fn solve_call(&mut self, model: &str, submip: bool) {
        todo!()
    }

    /// Whether profiling_clock is one of the clocks being profiled
    pub fn valid_clock(&self, profiling_clock: HighsInt) -> bool {
        profiling_clock >= 0 && profiling_clock < self.num_profiling_clock_
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsSimplexStats {
    pub valid: bool,
    pub iteration_count: HighsInt,
    pub num_invert: HighsInt,
    pub last_invert_num_el: HighsInt,
    pub last_factored_basis_num_el: HighsInt,
    pub col_aq_density: f64,
    pub row_ep_density: f64,
    pub row_ap_density: f64,
    pub row_DSE_density: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsUserScaleData {
    pub user_objective_scale: HighsInt,
    pub user_bound_scale: HighsInt,
    pub infinite_cost: f64,
    pub infinite_bound: f64,
    pub small_matrix_value: f64,
    pub large_matrix_value: f64,
    pub num_infinite_costs: HighsInt,
    pub num_infinite_hessian_values: HighsInt,
    pub num_infinite_col_bounds: HighsInt,
    pub num_infinite_row_bounds: HighsInt,
    pub num_small_matrix_values: HighsInt,
    pub num_large_matrix_values: HighsInt,
    pub suggested_user_objective_scale: HighsInt,
    pub suggested_user_bound_scale: HighsInt,
    pub applied: bool,
}

/// The C++ `std::function<HighsInt(call_type, x_num_entries*, x_index*, x_value*,
/// hessian_x_num_entries*, hessian_x_index*, hessian_x_value*, void*)>`. The
/// pointers are those of the C++: what each points to depends on `call_type`.
pub type HighsHessianFunctionType = Arc<
    dyn Fn(
            HighsInt,
            *const HighsInt,
            *const HighsInt,
            *const f64,
            *mut HighsInt,
            *mut HighsInt,
            *mut f64,
            *mut c_void,
        ) -> HighsInt
        + Send
        + Sync,
>;

/// Oracle to obtain values of Q' = multiplier_*Q + shift_*I and form products with
/// Q', by calling a user-supplied function (call_) to form products with Q and then
/// apply any non-trivial multiplier_ or shift_
#[derive(Clone)]
pub struct HessianOracle {
    pub dim_: HighsInt,
    /// Minimize
    pub multiplier_: f64,
    /// No regularization
    pub shift_: f64,
    pub call_: Option<HighsHessianFunctionType>,
    pub data_: *mut c_void,
}

// SAFETY: data_ is the user's pointer, passed back to the user's own function.
unsafe impl Send for HessianOracle {}
unsafe impl Sync for HessianOracle {}

impl Default for HessianOracle {
    fn default() -> Self {
        HessianOracle { dim_: 0, multiplier_: 1.0, shift_: 0.0, call_: None, data_: std::ptr::null_mut() }
    }
}

impl std::fmt::Debug for HessianOracle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HessianOracle")
            .field("dim_", &self.dim_)
            .field("multiplier_", &self.multiplier_)
            .field("shift_", &self.shift_)
            .field("call_", &self.call_.is_some())
            .finish()
    }
}

impl HessianOracle {
    pub fn is_valid(&self) -> bool {
        self.has_product_call()
    }
}

#[derive(Clone, Debug, Default)]
pub struct StatusString {
    pub full_: String,
    pub s2_: String,
}
