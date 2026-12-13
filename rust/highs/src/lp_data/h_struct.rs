//! Port of `highs/lp_data/HStruct.h`.
//!
//! The methods of these structs are defined in HighsLp.cpp, HighsSolution.cpp,
//! HighsInterface.cpp, HighsLpUtils.cpp and HighsHessian.cpp in the C++; they are
//! in `impl` blocks of those modules.

use std::collections::HashMap;
use std::sync::Arc;

use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::steady_clock_seconds;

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
    /// A task can run on any scheduler thread. Its private clocks always use slot zero.
    pub fn for_worker(&self, submip: bool) -> Self {
        let mut worker = Self { multi_threaded: false, ..Self::default() };
        worker.initialize(self.sub_solver_, self.mip_);
        worker.set_sub_mip(submip);
        worker
    }

    /// Drain completed intervals after join without changing any running parent clocks.
    pub fn merge_worker(&mut self, worker: &mut Self, thread: usize) {
        let thread = if self.multi_threaded { thread } else { 0 };
        assert!(!worker.multi_threaded);
        assert_eq!(self.num_profiling_clock_, worker.num_profiling_clock_);
        for (dst, src) in [
            (&mut self.record[thread], &mut worker.record[0]),
            (&mut self.submip_record[thread], &mut worker.submip_record[0]),
        ] {
            for i in 0..src.num_call.len() {
                dst.num_call[i] += std::mem::take(&mut src.num_call[i]);
                dst.run_time[i] += std::mem::take(&mut src.run_time[i]);
            }
        }
    }

    /// `getHighsProfilingRecord(record_type = kChooseRecord)`.
    pub fn get_highs_profiling_record(&mut self, record_type: HighsInt) -> &mut HighsProfilingRecord {
        let thread = self.my_thread() as usize;
        if record_type == kSubMipRecord as HighsInt || (record_type == kChooseRecord as HighsInt && self.submip[thread] != 0) {
            return &mut self.submip_record[thread];
        }
        &mut self.record[thread]
    }

    pub fn start(&mut self, profiling_clock: HighsInt, restart: bool) {
        debug_assert!(profiling_clock >= 0);
        if !self.valid_clock(profiling_clock) {
            return;
        }
        // For a sub-MIP, don't start the clock for anything but a
        // sub-solver
        if self.is_sub_mip() && profiling_clock >= kToSubSolver as HighsInt {
            return;
        }
        // Start timing sub-solver profiling_clock
        let thread = self.my_thread();
        // Only differences matter. Read the same monotonic clock as HighsTimer
        // without retaining a pointer to the solver that started the run.
        let time_start = steady_clock_seconds();
        let submip_thread = self.submip[thread as usize] != 0;
        let pc = profiling_clock as usize;

        if profiling_clock == crate::mip::mip_timer::kMipClockSubMipSolve as HighsInt {
            print!(
                "HighsProfiling::start SubMipSolve on thread {:2} with submip = {}\n",
                thread as i32,
                if submip_thread { "T" } else { "F" }
            );
        }
        let clock_running = self.get_highs_profiling_record(kChooseRecord as HighsInt).start_time[pc].is_sign_negative();
        if clock_running
            && profiling_clock != kSubSolverHipoAc as HighsInt
            && profiling_clock != kSubSolverIpxAc as HighsInt
        {
            // Check for starting a clock that's currently running - except
            // for analytic centre calculation that may by stopped by
            // terminating the task
            print!(
                "HighsProfiling: clock running for thread {} when starting clock {} ({}) and subMip = {}\n",
                thread as i32,
                profiling_clock as i32,
                self.name[pc],
                if submip_thread { "T" } else { "F" }
            );
            debug_assert!(!clock_running);
        }
        let thread_record = self.get_highs_profiling_record(kChooseRecord as HighsInt);
        thread_record.start_time[pc] = -time_start;
        if restart {
            thread_record.num_call[pc] -= 1;
        }
    }

    pub fn stop(&mut self, profiling_clock: HighsInt) {
        debug_assert!(profiling_clock >= 0);
        if !self.valid_clock(profiling_clock) {
            return;
        }
        // For a sub-MIP, don't start the clock for anything but a
        // sub-solver
        if self.is_sub_mip() && profiling_clock >= kToSubSolver as HighsInt {
            return;
        }
        let thread = self.my_thread();
        let pc = profiling_clock as usize;
        let time_stop = steady_clock_seconds();
        let time_start = self.get_highs_profiling_record(kChooseRecord as HighsInt).start_time[pc];
        let clock_running = time_start.is_sign_negative();
        if !clock_running {
            // Check for stopping a clock that's currently stopped
            print!(
                "HighsProfiling: clock not running for thread {} when stopping clock {} ({}) \n",
                thread as i32, profiling_clock as i32, self.name[pc]
            );
            debug_assert!(clock_running);
        }
        let thread_record = self.get_highs_profiling_record(kChooseRecord as HighsInt);
        if clock_running {
            thread_record.num_call[pc] += 1;
            thread_record.run_time[pc] += time_stop + time_start;
        }
        thread_record.start_time[pc] = time_stop;
    }

    pub fn my_thread(&mut self) -> HighsInt {
        if self.multi_threaded { crate::parallel::highs_parallel::thread_num() } else { 0 }
    }

    pub fn is_sub_mip(&mut self) -> bool {
        let thread = self.my_thread() as usize;
        self.submip[thread] != 0
    }

    pub fn set_sub_mip(&mut self, submip: bool) {
        let thread = self.my_thread() as usize;
        self.submip[thread] = submip as u8;
    }

    /// `running(profiling_clock, record_type = kChooseRecord)`.
    pub fn running(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> bool {
        debug_assert!(profiling_clock >= 0);
        if !self.valid_clock(profiling_clock) {
            return false;
        }
        let thread_record = self.get_highs_profiling_record(record_type);
        thread_record.start_time[profiling_clock as usize].is_sign_negative()
    }

    pub fn solve_call(&mut self, model: &str, submip: bool) {
        const PRINTING: bool = false;
        if self.num_profiling_clock_ <= kToPresolveSolvePostsolve as HighsInt {
            return;
        }
        let local_submip_ok = self.is_sub_mip() == submip;
        let thread = self.my_thread();
        if !local_submip_ok {
            let is_sub = self.is_sub_mip();
            print!(
                "Solving {:>3} for {:>4}MIP on thread {} with isSubMip() = {:>4}MIP\n",
                model,
                if submip { "sub-" } else { "" },
                thread as i32,
                if is_sub { "sub-" } else { "" }
            );
        }
        debug_assert!(local_submip_ok);
        if thread != 0 || submip {
            if model == "MIP" {
                if PRINTING {
                    print!("Solving MIP for {:>4}MIP on thread {}\n", if submip { "sub-" } else { "" }, thread as i32);
                }
            } else if PRINTING {
                print!(
                    "Solving {:>3} for {:>4}MIP on thread {}\n",
                    model,
                    if submip { "sub-" } else { "" },
                    thread as i32
                );
            }
        }
    }

    pub fn num_thread(&mut self) -> HighsInt {
        if self.multi_threaded { crate::parallel::highs_parallel::num_threads() } else { 1 }
    }

    /// `read(profiling_clock, record_type = kChooseRecord)`.
    pub fn read(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> f64 {
        debug_assert!(profiling_clock >= 0);
        if !self.valid_clock(profiling_clock) {
            return -crate::lp_data::h_const::kHighsInf;
        }
        let running = self.running(profiling_clock, record_type);
        let now = if running { steady_clock_seconds() } else { 0.0 };
        let thread_record = self.get_highs_profiling_record(record_type);
        // If the clock is running, work out current running time
        let current_running_time = if running { thread_record.start_time[profiling_clock as usize] + now } else { 0.0 };
        thread_record.run_time[profiling_clock as usize] + current_running_time
    }

    /// `numCall(profiling_clock, record_type = kChooseRecord)`.
    pub fn num_call(&mut self, profiling_clock: HighsInt, record_type: HighsInt) -> HighsInt {
        debug_assert!(profiling_clock >= 0);
        if !self.valid_clock(profiling_clock) {
            return -crate::lp_data::h_const::kHighsIInf;
        }
        let this_call_counts = self.running(profiling_clock, record_type) as HighsInt;
        self.get_highs_profiling_record(record_type).num_call[profiling_clock as usize] + this_call_counts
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

/// A request for the unscaled Hessian. Only the product is required.
pub enum HessianRequest<'a> {
    /// Check product support without computing a product.
    HasProduct,
    Entry { col: HighsInt, row: HighsInt, value: &'a mut f64 },
    /// Write the first `count` indices and values in packed order.
    Column {
        col: HighsInt,
        count: &'a mut HighsInt,
        indices: &'a mut [HighsInt],
        values: &'a mut [f64],
    },
    /// Add Qx to `output`. `x` is dense or scattered at the listed indices.
    Product { indices: Option<&'a [HighsInt]>, x: &'a [f64], output: &'a mut [f64] },
}

/// Return false for unsupported requests. Model clones share the closure and its captures.
pub type HighsHessianFunctionType = Arc<dyn Fn(HessianRequest<'_>) -> bool + Send + Sync>;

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
}

impl Default for HessianOracle {
    fn default() -> Self {
        HessianOracle { dim_: 0, multiplier_: 1.0, shift_: 0.0, call_: None }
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

impl HighsScale {
    /// `std::move(scale)`: returns the whole value and leaves self as a
    /// C++ moved-from HighsScale: vectors emptied, scalars kept
    pub fn take_moved(&mut self) -> HighsScale {
        let moved = std::mem::take(self);
        self.strategy = moved.strategy;
        self.has_scaling = moved.has_scaling;
        self.num_col = moved.num_col;
        self.num_row = moved.num_row;
        self.cost = moved.cost;
        moved
    }
}
