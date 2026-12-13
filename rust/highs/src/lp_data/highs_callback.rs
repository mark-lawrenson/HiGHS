//! Port of `highs/lp_data/HighsCallback.cpp`, `highs/lp_data/HighsCallback.h`.

use std::ffi::c_int;
use std::sync::{Arc, Mutex};

use crate::highs_api::highs::Highs;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::h_const::*;
use crate::lp_data::highs_callback_struct::{HighsCallbackDataIn, HighsCallbackDataOut};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_solution::assess_user_col_values;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_type::HighsBool;

/// An unscoped enum in C++, used as an int
pub type ExternalMipSolutionQueryOrigin = HighsInt;
pub const kExternalMipSolutionQueryOriginAfterSetup: ExternalMipSolutionQueryOrigin = 0;
pub const kExternalMipSolutionQueryOriginBeforeDive: ExternalMipSolutionQueryOrigin = 1;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode0: ExternalMipSolutionQueryOrigin = 2;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode1: ExternalMipSolutionQueryOrigin = 3;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode2: ExternalMipSolutionQueryOrigin = 4;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode3: ExternalMipSolutionQueryOrigin = 5;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode4: ExternalMipSolutionQueryOrigin = 6;

/// Struct to handle callback output data
#[derive(Clone, Debug)]
pub struct HighsCallbackOutput {
    pub log_type: HighsLogType,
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
    pub mip_solution: Vec<f64>,
    pub cutpool_num_col: HighsInt,
    pub cutpool_num_cut: HighsInt,
    pub cutpool_start: Vec<HighsInt>,
    pub cutpool_index: Vec<HighsInt>,
    pub cutpool_value: Vec<f64>,
    pub cutpool_lower: Vec<f64>,
    pub cutpool_upper: Vec<f64>,
    pub qp_solution: Vec<f64>,
    pub external_solution_query_origin: ExternalMipSolutionQueryOrigin,
}

impl Default for HighsCallbackOutput {
    /// The C++ leaves the scalars uninitialised; HighsCallback::clear sets
    /// them before any use. They are zero here
    fn default() -> Self {
        HighsCallbackOutput {
            log_type: HighsLogType::kInfo,
            running_time: 0.0,
            simplex_iteration_count: 0,
            ipm_iteration_count: 0,
            pdlp_iteration_count: 0,
            qpasm_iteration_count: 0,
            objective_function_value: 0.0,
            mip_node_count: 0,
            mip_total_lp_iterations: 0,
            mip_primal_bound: 0.0,
            mip_dual_bound: 0.0,
            mip_gap: 0.0,
            mip_solution: Vec::new(),
            cutpool_num_col: 0,
            cutpool_num_cut: 0,
            cutpool_start: Vec::new(),
            cutpool_index: Vec::new(),
            cutpool_value: Vec::new(),
            cutpool_lower: Vec::new(),
            cutpool_upper: Vec::new(),
            qp_solution: Vec::new(),
            external_solution_query_origin: kExternalMipSolutionQueryOriginAfterSetup,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsCallbackInput {
    // Validate and repair solutions against the original model, not the presolved one.
    model: Option<Arc<(HighsLp, HighsOptions)>>,
    pub user_interrupt: bool,
    pub user_has_solution: bool,
    pub user_solution: Vec<f64>,
}

// The logger and IIS subsolver share the registered FnMut with the solver.
pub type SharedCallback = Arc<Mutex<dyn FnMut(i32, &str, &HighsCallbackOutput, &mut HighsCallbackInput) + Send>>;

pub struct HighsCallback {
    pub user_callback: Option<SharedCallback>,
    pub active: Vec<HighsBool>,
    pub data_out: HighsCallbackOutput,
    pub data_in: HighsCallbackInput,
}

impl Default for HighsCallback {
    fn default() -> Self {
        HighsCallback::new(None)
    }
}

impl HighsCallback {
    /// `HighsCallback(Highs* highs)`: a `&mut Highs` or `None` (nullptr)
    pub fn new<'a>(highs: impl Into<Option<&'a mut Highs>>) -> HighsCallback {
        let mut callback = HighsCallback {
            user_callback: None,
            active: Vec::new(),
            data_out: HighsCallbackOutput::default(),
            data_in: HighsCallbackInput::default(),
        };
        callback.clear();
        if let Some(highs) = highs.into() {
            callback.set_model(highs.get_lp(), highs.get_options());
        }
        callback
    }

    pub(crate) fn set_model(&mut self, lp: &HighsLp, options: &HighsOptions) {
        self.data_in.model = Some(Arc::new((lp.clone(), options.clone())));
        self.clear_highs_callback_input();
    }

    /// Share the registration and validation model, never another event's buffers.
    pub(crate) fn registration(&self) -> Self {
        Self {
            user_callback: self.user_callback.clone(),
            active: self.active.clone(),
            data_in: HighsCallbackInput { model: self.data_in.model.clone(), ..Default::default() },
            data_out: HighsCallbackOutput::default(),
        }
    }

    pub(crate) fn event(&self, kind: i32) -> Option<Self> {
        if !self.callback_active(kind) {
            return None;
        }
        let mut event = self.registration();
        event.clear_highs_callback_output();
        event.clear_highs_callback_input();
        Some(event)
    }

    pub fn clear_highs_callback_output(&mut self) {
        let d = &mut self.data_out;
        d.log_type = HighsLogType::kInfo;
        d.running_time = -1.0;
        d.simplex_iteration_count = -1;
        d.ipm_iteration_count = -1;
        d.pdlp_iteration_count = -1;
        d.qpasm_iteration_count = -1;
        d.objective_function_value = -kHighsInf;
        d.mip_node_count = -1;
        d.mip_primal_bound = kHighsInf;
        d.mip_dual_bound = -kHighsInf;
        d.mip_gap = -1.0;
        d.mip_solution.clear();
        d.cutpool_start.clear();
        d.cutpool_index.clear();
        d.cutpool_value.clear();
        d.cutpool_lower.clear();
        d.cutpool_upper.clear();
        d.qp_solution.clear();
        d.external_solution_query_origin = kExternalMipSolutionQueryOriginAfterSetup;
    }

    pub fn clear_highs_callback_input(&mut self) {
        let num_col = self.data_in.model.as_deref().map_or(0, |(lp, _)| lp.num_col_ as usize);
        // Always reset: setSolution accumulates values into this buffer, and
        // user_has_solution may be false although values were written
        self.data_in.user_solution.clear();
        self.data_in.user_solution.resize(num_col, kHighsUndefined);
        self.data_in.user_interrupt = false;
        self.data_in.user_has_solution = false;
    }

    pub fn clear(&mut self) {
        self.user_callback = None;
        self.data_in.model = None;
        self.active = vec![0; kNumCallbackType as usize];
        self.clear_highs_callback_output();
        self.clear_highs_callback_input();
    }

    pub fn callback_active(&self, callback_type: i32) -> bool {
        // Check that callback function has been defined
        if self.user_callback.is_none() {
            return false;
        }
        // Check that callback_type is within range
        let callback_type_ok = callback_type >= kCallbackMin && callback_type <= kCallbackMax;
        debug_assert!(callback_type_ok);
        if !callback_type_ok {
            return false;
        }
        // Don't call callback if it is not active
        debug_assert!(!self.active.is_empty());
        self.active[callback_type as usize] != 0
    }

    /// `callbackAction(callback_type, message = "")`
    pub fn callback_action(&mut self, callback_type: i32, message: &str) -> bool {
        if !self.callback_active(callback_type) {
            return false;
        }
        let mut user_callback = self.user_callback.as_ref().unwrap().lock().unwrap_or_else(|e| e.into_inner());
        user_callback(callback_type, message, &self.data_out, &mut self.data_in);
        // Assess any action
        let action = self.data_in.user_interrupt;

        // Check for no action if case not handled internally
        if callback_type == kCallbackMipImprovingSolution
            || callback_type == kCallbackMipSolution
            || callback_type == kCallbackMipLogging
            || callback_type == kCallbackMipGetCutPool
            || callback_type == kCallbackMipDefineLazyConstraints
            || callback_type == kCallbackMipUserSolution
            || callback_type == kCallbackQpFirstFeasiblePoint
        {
            debug_assert!(!action);
        }
        action
    }
}

// Conversions for C API

impl HighsCallbackOutput {
    pub fn to_data_out(&self) -> HighsCallbackDataOut<'_> {
        HighsCallbackDataOut {
            log_type: self.log_type as c_int,
            running_time: self.running_time,
            simplex_iteration_count: self.simplex_iteration_count,
            ipm_iteration_count: self.ipm_iteration_count,
            pdlp_iteration_count: self.pdlp_iteration_count,
            qpasm_iteration_count: self.qpasm_iteration_count,
            objective_function_value: self.objective_function_value,
            mip_node_count: self.mip_node_count,
            mip_total_lp_iterations: self.mip_total_lp_iterations,
            mip_primal_bound: self.mip_primal_bound,
            mip_dual_bound: self.mip_dual_bound,
            mip_gap: self.mip_gap,
            mip_solution_size: self.mip_solution.len() as HighsInt,
            mip_solution: &self.mip_solution,
            cutpool_num_col: self.cutpool_num_col,
            cutpool_num_cut: self.cutpool_lower.len() as HighsInt,
            cutpool_num_nz: self.cutpool_value.len() as HighsInt,
            cutpool_start: &self.cutpool_start,
            cutpool_index: &self.cutpool_index,
            cutpool_value: &self.cutpool_value,
            cutpool_lower: &self.cutpool_lower,
            cutpool_upper: &self.cutpool_upper,
            qp_solution_size: self.qp_solution.len() as HighsInt,
            qp_solution: &self.qp_solution,
            external_solution_query_origin: self.external_solution_query_origin,
        }
    }
}

impl HighsCallbackInput {
    /// `operator HighsCallbackDataIn()`
    pub fn to_data_in(&mut self) -> HighsCallbackDataIn<'_> {
        HighsCallbackDataIn {
            user_interrupt: if self.user_interrupt { 1 } else { 0 },
            user_has_solution: if self.user_has_solution { 1 } else { 0 },
            user_solution_size: self.user_solution.len() as HighsInt,
            user_solution: &mut self.user_solution,
        }
    }

    /// `setSolution(num_entries, value)`: a full solution, so num_entries
    /// must equal num_col
    pub fn set_solution(&mut self, num_entries: HighsInt, value: &[f64]) -> HighsStatus {
        self.set_solution_by_index(num_entries, &[], value)
    }

    /// `setSolution(num_entries, index, value)`: a partial solution, or a
    /// full solution if index is empty (nullptr)
    pub fn set_solution_by_index(&mut self, num_entries: HighsInt, index: &[HighsInt], value: &[f64]) -> HighsStatus {
        let Some((lp, options)) = self.model.as_deref() else { return HighsStatus::kError };
        if num_entries > 0 && value.is_empty() {
            highs_log_user(&options.log_options, HighsLogType::kError, "Highs::setSolution: Parameter \"value\" cannot be NULL\n");
            return HighsStatus::kError;
        }

        debug_assert!(self.user_solution.len() == lp.num_col_ as usize);

        // Warnings (duplicate indices, values infeasible for bounds) don't
        // prevent the values being used: feasibility is checked when the MIP
        // solver queries the solution
        let return_status = assess_user_col_values(lp, options, num_entries, index, value, true);
        if return_status == HighsStatus::kError || num_entries == 0 {
            return return_status;
        }

        // Don't use assignUserColValues, since it clears col_value:
        // user_solution is cleared before each callback, so values from
        // repeated calls within one callback are combined
        let packed = !index.is_empty();
        let to_ix = if packed { num_entries } else { lp.num_col_ };
        for i_x in 0..to_ix as usize {
            let i = if packed { index[i_x] as usize } else { i_x };
            self.user_solution[i] = value[i_x];
        }

        self.user_has_solution = true;
        return_status
    }

    pub fn repair_solution(&mut self) -> HighsStatus {
        let Some((lp, options)) = self.model.as_deref() else { return HighsStatus::kError };
        if !self.user_has_solution {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                "repairSolution: No user solution has been set\n",
            );
            return HighsStatus::kError;
        } else if self.user_solution.len() != lp.num_col_ as usize {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "repairSolution: User solution size {} does not match model number of columns {}\n",
                    self.user_solution.len() as i32,
                    lp.num_col_
                ),
            );
            return HighsStatus::kError;
        }
        // naive approach to get/check feasible solution: solve another MIP
        // after fixing variables
        let mut clone = Highs::new();
        clone.set_option_value("output_flag", false);
        clone.pass_model(lp.clone());

        let tolerance = options.mip_feasibility_tolerance;

        // fix the variables
        for i in 0..self.user_solution.len() as HighsInt {
            if self.user_solution[i as usize] != kHighsUndefined {
                let mut value = self.user_solution[i as usize];
                if lp.integrality_.get(i as usize) == Some(&HighsVarType::kInteger) {
                    // check if the provided solution value is integer feasible
                    if !HighsIntegers::is_integral(value, tolerance) {
                        highs_log_user(
                            &options.log_options,
                            HighsLogType::kError,
                            &format!(
                                "repairSolution: User solution (index {}) is outside integrality tolerance (value {:.6})\n",
                                i, value
                            ),
                        );
                        return HighsStatus::kError;
                    } else {
                        // since the variable is integral, round it to avoid
                        // numerical issues
                        value = value.round();
                    }
                }
                clone.change_col_bounds(i, value, value);
            }
        }

        // set callback to stop at first feasible solution
        let mut interrupt = false;
        clone.set_callback(move |callback_type, _, _, data_in| {
            if callback_type == kCallbackMipSolution {
                interrupt = true;
            } else {
                data_in.user_interrupt = interrupt;
            }
        });
        clone.start_callback(kCallbackMipSolution);
        clone.start_callback(kCallbackMipInterrupt);
        clone.start_callback(kCallbackSimplexInterrupt);
        clone.start_callback(kCallbackIpmInterrupt);
        clone.run();

        let status = *clone.get_model_status();

        // check if the solution is feasible
        if status == HighsModelStatus::kOptimal || status == HighsModelStatus::kInterrupt {
            // copy the solution
            self.user_solution = clone.get_solution().col_value.clone();
            self.user_has_solution = true;
            HighsStatus::kOk
        } else {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                "repairSolution: No feasible solution found\n",
            );
            self.user_has_solution = false;
            HighsStatus::kError
        }
    }
}
