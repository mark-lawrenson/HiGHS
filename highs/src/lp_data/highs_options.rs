//! Port of `highs/lp_data/HighsOptions.h`, `highs/lp_data/HighsOptions.cpp`.
//!
//! In the C++ each option record holds a pointer to its member of the
//! `HighsOptionsStruct`. Here a record holds two accessors of that member
//! (`get`, `get_mut`), and the records, which never change after `initRecords`, are
//! shared between copies of the options. The functions that take
//! `std::vector<OptionRecord*>& option_records` take the `HighsOptions` instead.
//!
//! `log_options` holds copies of `output_flag`, `log_to_console` and
//! `log_dev_level` (the C++ holds pointers to them). Every function here that sets
//! an option refreshes them; code that writes one of those three fields directly
//! must call `set_log_options()` after.

use std::sync::Arc;

use crate::io::highs_io::*;
use crate::lp_data::h_const::*;
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::simplex_const::*;
use crate::util::h_factor_const::*;
use crate::util::highs_int::HighsInt;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OptionStatus {
    kOk = 0,
    kUnknownOption,
    kIllegalValue,
}

pub const kAdvancedInDocumentation: bool = false;

pub type OptionGet<T> = fn(&HighsOptions) -> &T;
pub type OptionGetMut<T> = fn(&mut HighsOptions) -> &mut T;

#[derive(Clone, Debug)]
pub struct OptionRecordBool {
    pub type_: HighsOptionType,
    pub name: String,
    pub description: String,
    pub advanced: bool,
    pub value: OptionGet<bool>,
    pub value_mut: OptionGetMut<bool>,
    pub default_value: bool,
}

#[derive(Clone, Debug)]
pub struct OptionRecordInt {
    pub type_: HighsOptionType,
    pub name: String,
    pub description: String,
    pub advanced: bool,
    pub value: OptionGet<HighsInt>,
    pub value_mut: OptionGetMut<HighsInt>,
    pub lower_bound: HighsInt,
    pub default_value: HighsInt,
    pub upper_bound: HighsInt,
}

#[derive(Clone, Debug)]
pub struct OptionRecordDouble {
    pub type_: HighsOptionType,
    pub name: String,
    pub description: String,
    pub advanced: bool,
    pub value: OptionGet<f64>,
    pub value_mut: OptionGetMut<f64>,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub default_value: f64,
}

#[derive(Clone, Debug)]
pub struct OptionRecordString {
    pub type_: HighsOptionType,
    pub name: String,
    pub description: String,
    pub advanced: bool,
    pub value: OptionGet<String>,
    pub value_mut: OptionGetMut<String>,
    pub default_value: String,
}

impl OptionRecordBool {
    pub fn new(name: &str, description: &str, advanced: bool, value: OptionGet<bool>, value_mut: OptionGetMut<bool>, default_value: bool) -> Self {
        OptionRecordBool { type_: HighsOptionType::kBool, name: name.to_string(), description: description.to_string(), advanced, value, value_mut, default_value }
    }
    pub fn assignvalue(&self, options: &mut HighsOptions, value: bool) {
        *(self.value_mut)(options) = value;
    }
}

impl OptionRecordInt {
    pub fn new(name: &str, description: &str, advanced: bool, value: OptionGet<HighsInt>, value_mut: OptionGetMut<HighsInt>, lower_bound: HighsInt, default_value: HighsInt, upper_bound: HighsInt) -> Self {
        OptionRecordInt { type_: HighsOptionType::kInt, name: name.to_string(), description: description.to_string(), advanced, value, value_mut, lower_bound, default_value, upper_bound }
    }
    pub fn assignvalue(&self, options: &mut HighsOptions, value: HighsInt) {
        *(self.value_mut)(options) = value;
    }
}

impl OptionRecordDouble {
    pub fn new(name: &str, description: &str, advanced: bool, value: OptionGet<f64>, value_mut: OptionGetMut<f64>, lower_bound: f64, default_value: f64, upper_bound: f64) -> Self {
        OptionRecordDouble { type_: HighsOptionType::kDouble, name: name.to_string(), description: description.to_string(), advanced, value, value_mut, lower_bound, upper_bound, default_value }
    }
    pub fn assignvalue(&self, options: &mut HighsOptions, value: f64) {
        *(self.value_mut)(options) = value;
    }
}

impl OptionRecordString {
    pub fn new(name: &str, description: &str, advanced: bool, value: OptionGet<String>, value_mut: OptionGetMut<String>, default_value: String) -> Self {
        OptionRecordString { type_: HighsOptionType::kString, name: name.to_string(), description: description.to_string(), advanced, value, value_mut, default_value }
    }
    pub fn assignvalue(&self, options: &mut HighsOptions, value: &str) {
        *(self.value_mut)(options) = value.to_string();
    }
}

/// The C++ class hierarchy under `OptionRecord`.
#[derive(Clone, Debug)]
pub enum OptionRecord {
    Bool(OptionRecordBool),
    Int(OptionRecordInt),
    Double(OptionRecordDouble),
    String(OptionRecordString),
}

impl OptionRecord {
    pub fn type_(&self) -> HighsOptionType {
        match self {
            OptionRecord::Bool(_) => HighsOptionType::kBool,
            OptionRecord::Int(_) => HighsOptionType::kInt,
            OptionRecord::Double(_) => HighsOptionType::kDouble,
            OptionRecord::String(_) => HighsOptionType::kString,
        }
    }
    pub fn name(&self) -> &str {
        match self {
            OptionRecord::Bool(r) => &r.name,
            OptionRecord::Int(r) => &r.name,
            OptionRecord::Double(r) => &r.name,
            OptionRecord::String(r) => &r.name,
        }
    }
    pub fn description(&self) -> &str {
        match self {
            OptionRecord::Bool(r) => &r.description,
            OptionRecord::Int(r) => &r.description,
            OptionRecord::Double(r) => &r.description,
            OptionRecord::String(r) => &r.description,
        }
    }
    pub fn advanced(&self) -> bool {
        match self {
            OptionRecord::Bool(r) => r.advanced,
            OptionRecord::Int(r) => r.advanced,
            OptionRecord::Double(r) => r.advanced,
            OptionRecord::String(r) => r.advanced,
        }
    }
    pub fn as_bool(&self) -> &OptionRecordBool {
        match self { OptionRecord::Bool(r) => r, _ => panic!("option {} is not bool", self.name()) }
    }
    pub fn as_int(&self) -> &OptionRecordInt {
        match self { OptionRecord::Int(r) => r, _ => panic!("option {} is not int", self.name()) }
    }
    pub fn as_double(&self) -> &OptionRecordDouble {
        match self { OptionRecord::Double(r) => r, _ => panic!("option {} is not double", self.name()) }
    }
    pub fn as_string(&self) -> &OptionRecordString {
        match self { OptionRecord::String(r) => r, _ => panic!("option {} is not string", self.name()) }
    }
}

/// A value of any option type: what the C++ overloads of `setOptionValue` take.
#[derive(Clone, Debug, PartialEq)]
pub enum OptionValue {
    Bool(bool),
    Int(HighsInt),
    Double(f64),
    String(String),
}

impl From<bool> for OptionValue { fn from(v: bool) -> Self { OptionValue::Bool(v) } }
impl From<HighsInt> for OptionValue { fn from(v: HighsInt) -> Self { OptionValue::Int(v) } }
impl From<f64> for OptionValue { fn from(v: f64) -> Self { OptionValue::Double(v) } }
impl From<&str> for OptionValue { fn from(v: &str) -> Self { OptionValue::String(v.to_string()) } }
impl From<&String> for OptionValue { fn from(v: &String) -> Self { OptionValue::String(v.clone()) } }
impl From<String> for OptionValue { fn from(v: String) -> Self { OptionValue::String(v) } }

/// The types `getOptionValue` can read an option into.
pub trait OptionValueOut: Sized {
    fn get_local_option_value(report_log_options: &HighsLogOptions, name: &str, options: &HighsOptions, out: &mut Self) -> OptionStatus;
}
impl OptionValueOut for bool {
    fn get_local_option_value(lo: &HighsLogOptions, name: &str, options: &HighsOptions, out: &mut Self) -> OptionStatus {
        get_local_option_values_bool(lo, name, options, Some(out), None)
    }
}
impl OptionValueOut for HighsInt {
    fn get_local_option_value(lo: &HighsLogOptions, name: &str, options: &HighsOptions, out: &mut Self) -> OptionStatus {
        get_local_option_values_int(lo, name, options, Some(out), None, None, None)
    }
}
impl OptionValueOut for f64 {
    fn get_local_option_value(lo: &HighsLogOptions, name: &str, options: &HighsOptions, out: &mut Self) -> OptionStatus {
        get_local_option_values_double(lo, name, options, Some(out), None, None, None)
    }
}
impl OptionValueOut for String {
    fn get_local_option_value(lo: &HighsLogOptions, name: &str, options: &HighsOptions, out: &mut Self) -> OptionStatus {
        get_local_option_values_string(lo, name, options, Some(out), None)
    }
}

pub const kHighsRunLogFile: &str = "Highs.log";
pub const kSimplexString: &str = "simplex";
pub const kIpmString: &str = "ipm";
pub const kHipoString: &str = "hipo";
pub const kIpxString: &str = "ipx";
pub const kPdlpString: &str = "pdlp";
pub const kQpAsmString: &str = "qpasm";
pub const kHiPdlpString: &str = "hipdlp";
pub const kKeepNRowsDeleteRows: HighsInt = -1;
pub const kKeepNRowsDeleteEntries: HighsInt = 0;
pub const kKeepNRowsKeepRows: HighsInt = 1;
pub const kModelFileString: &str = "model_file";
pub const kReadBasisFileString: &str = "read_basis_file";
pub const kWriteBasisFileString: &str = "write_basis_file";
pub const kPresolveString: &str = "presolve";
pub const kSolverString: &str = "solver";
pub const kParallelString: &str = "parallel";
pub const kThreadsString: &str = "threads";
pub const kRunCrossoverString: &str = "run_crossover";
pub const kTimeLimitString: &str = "time_limit";
pub const kOptionsFileString: &str = "options_file";
pub const kRandomSeedString: &str = "random_seed";
pub const kWriteSolutionFileString: &str = "solution_file";
pub const kRangingString: &str = "ranging";
pub const kVersionString: &str = "version";
pub const kWriteModelFileString: &str = "write_model_file";
pub const kWritePresolvedModelFileString: &str = "write_presolved_model_file";
pub const kWriteIisModelFileString: &str = "write_iis_model_file";
pub const kReadSolutionFileString: &str = "read_solution_file";
pub const kLogFileString: &str = "log_file";
pub const kMipDebugSolutionFileString: &str = "mip_debug_solution_file";
pub const kMipImprovingSolutionFileString: &str = "mip_improving_solution_file";
pub const kHipoSystemString: &str = "hipo_system";
pub const kHipoAugmentedString: &str = "augmented";
pub const kHipoNormalEqString: &str = "normaleq";
pub const kMipLpSolverString: &str = "mip_lp_solver";
pub const kMipIpmSolverString: &str = "mip_ipm_solver";
pub const kHipoParallelString: &str = "hipo_parallel_type";
pub const kHipoTreeString: &str = "tree";
pub const kHipoNodeString: &str = "node";
pub const kHipoBothString: &str = "both";
pub const kHipoOrderingString: &str = "hipo_ordering";
pub const kHipoMetisString: &str = "metis";
pub const kHipoAmdString: &str = "amd";
pub const kHipoRcmString: &str = "rcm";
pub const kHipoFactorString: &str = "hipo_factor";
pub const kHipoFactorMultifrontal: &str = "multifrontal";
pub const kHipoFactorUplooking: &str = "uplooking";

/// The fields of `HighsOptionsStruct`, in its order.
#[derive(Clone, Debug)]
pub struct HighsOptions {
    pub presolve: String,
    pub solver: String,
    pub parallel: String,
    pub threads: HighsInt,
    pub run_crossover: String,
    pub time_limit: f64,
    pub read_solution_file: String,
    pub read_basis_file: String,
    pub write_model_file: String,
    pub solution_file: String,
    pub write_basis_file: String,
    pub random_seed: HighsInt,
    pub ranging: String,
    pub infinite_cost: f64,
    pub infinite_bound: f64,
    pub small_matrix_value: f64,
    pub large_matrix_value: f64,
    pub kkt_tolerance: f64,
    pub primal_feasibility_tolerance: f64,
    pub dual_feasibility_tolerance: f64,
    pub primal_residual_tolerance: f64,
    pub dual_residual_tolerance: f64,
    pub optimality_tolerance: f64,
    pub objective_bound: f64,
    pub objective_target: f64,
    pub user_objective_scale: HighsInt,
    pub user_bound_scale: HighsInt,
    pub highs_debug_level: HighsInt,
    pub highs_analysis_level: HighsInt,
    pub solver_select_strategy: HighsInt,
    pub solver_select_require_basis: bool,
    pub simplex_strategy: HighsInt,
    pub simplex_scale_strategy: HighsInt,
    pub simplex_crash_strategy: HighsInt,
    pub simplex_dual_edge_weight_strategy: HighsInt,
    pub simplex_primal_edge_weight_strategy: HighsInt,
    pub simplex_iteration_limit: HighsInt,
    pub simplex_work_limit: f64,
    pub simplex_update_limit: HighsInt,
    pub simplex_min_concurrency: HighsInt,
    pub simplex_max_concurrency: HighsInt,
    pub simplex_callback_frequency: HighsInt,
    pub log_file: String,
    pub write_model_to_file: bool,
    pub write_presolved_model_to_file: bool,
    pub write_solution_to_file: bool,
    pub write_solution_style: HighsInt,
    pub glpsol_cost_row_location: HighsInt,
    pub write_presolved_model_file: String,
    pub write_iis_model_file: String,
    pub output_flag: bool,
    pub log_to_console: bool,
    pub timeless_log: bool,
    pub ipm_optimality_tolerance: f64,
    pub ipm_iteration_limit: HighsInt,
    pub hipo_system: String,
    pub hipo_parallel_type: String,
    pub hipo_ordering: String,
    pub hipo_factor: String,
    pub hipo_block_size: HighsInt,
    pub hipo_parallel_force: HighsInt,
    pub hipo_parallel_forbid: HighsInt,
    pub hipo_serial_blas: bool,
    pub hipo_stop_if_no_memory: bool,
    pub pdlp_features_off: HighsInt,
    pub pdlp_iteration_limit: HighsInt,
    pub pdlp_scaling_mode: HighsInt,
    pub pdlp_ruiz_iterations: HighsInt,
    pub pdlp_restart_strategy: HighsInt,
    pub pdlp_cupdlpc_restart_method: HighsInt,
    pub pdlp_step_size_strategy: HighsInt,
    pub pdlp_optimality_tolerance: f64,
    pub test_qp_oracle: bool,
    pub qp_allow_hot_start: bool,
    pub qp_iteration_limit: HighsInt,
    pub qp_nullspace_limit: HighsInt,
    pub qp_regularization_value: f64,
    pub iis_strategy: HighsInt,
    pub iis_time_limit: f64,
    pub blend_multi_objectives: bool,
    pub log_dev_level: HighsInt,
    pub log_githash: bool,
    pub solve_relaxation: bool,
    pub allow_unbounded_or_infeasible: bool,
    pub use_implied_bounds_from_presolve: bool,
    pub lp_presolve_requires_basis_postsolve: bool,
    pub mps_parser_type_free: bool,
    pub use_warm_start: bool,
    pub write_matrix_image: bool,
    pub write_hessian_image: bool,
    pub keep_n_rows: HighsInt,
    pub cost_scale_factor: HighsInt,
    pub allowed_matrix_scale_factor: HighsInt,
    pub allowed_cost_scale_factor: HighsInt,
    pub ipx_dualize_strategy: HighsInt,
    pub simplex_dualize_strategy: HighsInt,
    pub simplex_permute_strategy: HighsInt,
    pub max_dual_simplex_cleanup_level: HighsInt,
    pub max_dual_simplex_phase1_cleanup_level: HighsInt,
    pub simplex_price_strategy: HighsInt,
    pub simplex_unscaled_solution_strategy: HighsInt,
    pub presolve_mode: HighsInt,
    pub presolve_reduction_limit: HighsInt,
    pub restart_presolve_reduction_limit: HighsInt,
    pub presolve_substitution_maxfillin: HighsInt,
    pub presolve_rule_off: HighsInt,
    pub presolve_rule_test: HighsInt,
    pub presolve_rule_logging: bool,
    pub presolve_remove_slacks: bool,
    pub presolve_fm_obj_reformulation: bool,
    pub no_unnecessary_rebuild_refactor: bool,
    pub rebuild_refactor_solution_error_tolerance: f64,
    pub dual_steepest_edge_weight_error_tolerance: f64,
    pub dual_steepest_edge_weight_log_error_threshold: f64,
    pub dual_simplex_cost_perturbation_multiplier: f64,
    pub primal_simplex_bound_perturbation_multiplier: f64,
    pub dual_simplex_pivot_growth_tolerance: f64,
    pub presolve_pivot_threshold: f64,
    pub factor_pivot_threshold: f64,
    pub factor_pivot_tolerance: f64,
    pub start_crossover_tolerance: f64,
    pub less_infeasible_DSE_check: bool,
    pub less_infeasible_DSE_choose_row: bool,
    pub use_original_HFactor_logic: bool,
    pub run_centring: bool,
    pub max_centring_steps: HighsInt,
    pub centring_ratio_tolerance: f64,
    pub icrash: bool,
    pub icrash_dualize: bool,
    pub icrash_strategy: String,
    pub icrash_starting_weight: f64,
    pub icrash_iterations: HighsInt,
    pub icrash_approx_iter: HighsInt,
    pub icrash_exact: bool,
    pub icrash_breakpoints: bool,
    pub mip_detect_symmetry: bool,
    pub mip_allow_restart: bool,
    pub mip_max_nodes: HighsInt,
    pub mip_max_stall_nodes: HighsInt,
    pub mip_max_start_nodes: HighsInt,
    pub mip_max_leaves: HighsInt,
    pub mip_max_improving_sols: HighsInt,
    pub mip_lp_age_limit: HighsInt,
    pub mip_pool_age_limit: HighsInt,
    pub mip_pool_soft_limit: HighsInt,
    pub mip_pscost_minreliable: HighsInt,
    pub mip_min_cliquetable_entries_for_parallelism: HighsInt,
    pub mip_report_level: HighsInt,
    pub mip_feasibility_tolerance: f64,
    pub mip_rel_gap: f64,
    pub mip_abs_gap: f64,
    pub mip_heuristic_effort: f64,
    pub mip_heuristic_run_feasibility_jump: bool,
    pub mip_heuristic_run_rins: bool,
    pub mip_heuristic_run_rens: bool,
    pub mip_heuristic_run_root_reduced_cost: bool,
    pub mip_heuristic_run_zi_round: bool,
    pub mip_heuristic_run_shifting: bool,
    pub mip_find_analytic_centre: bool,
    pub mip_min_logging_interval: f64,
    pub mip_lp_solver: String,
    pub mip_ipm_solver: String,
    pub mip_improving_solution_save: bool,
    pub mip_improving_solution_report_sparse: bool,
    pub mip_improving_solution_file: String,
    pub mip_root_presolve_only: bool,
    pub mip_lifting_for_probing: HighsInt,
    pub mip_search_simulate_concurrency: bool,
    pub mip_opportunistic_search: bool,
    pub mip_allow_cut_separation_at_nodes: bool,
    pub log_options: HighsLogOptions,
    pub records: Arc<Vec<OptionRecord>>,
    pub num_user_settable_options_: HighsInt,
}

impl HighsOptions {
    /// `HighsOptionsStruct()`: the values before the records set their defaults.
    fn struct_default() -> HighsOptions {
        HighsOptions {
            presolve: "".to_string(),
            solver: "".to_string(),
            parallel: "".to_string(),
            threads: 0,
            run_crossover: "".to_string(),
            time_limit: 0.0 as f64,
            read_solution_file: "".to_string(),
            read_basis_file: "".to_string(),
            write_model_file: "".to_string(),
            solution_file: "".to_string(),
            write_basis_file: "".to_string(),
            random_seed: 0,
            ranging: "".to_string(),
            infinite_cost: 0.0 as f64,
            infinite_bound: 0.0 as f64,
            small_matrix_value: 0.0 as f64,
            large_matrix_value: 0.0 as f64,
            kkt_tolerance: 0.0 as f64,
            primal_feasibility_tolerance: 0.0 as f64,
            dual_feasibility_tolerance: 0.0 as f64,
            primal_residual_tolerance: 0.0 as f64,
            dual_residual_tolerance: 0.0 as f64,
            optimality_tolerance: 0.0 as f64,
            objective_bound: 0.0 as f64,
            objective_target: 0.0 as f64,
            user_objective_scale: 0,
            user_bound_scale: 0,
            highs_debug_level: 0,
            highs_analysis_level: 0,
            solver_select_strategy: 0,
            solver_select_require_basis: false,
            simplex_strategy: 0,
            simplex_scale_strategy: 0,
            simplex_crash_strategy: 0,
            simplex_dual_edge_weight_strategy: 0,
            simplex_primal_edge_weight_strategy: 0,
            simplex_iteration_limit: 0,
            simplex_work_limit: kHighsInf,
            simplex_update_limit: 0,
            simplex_min_concurrency: 0,
            simplex_max_concurrency: 0,
            simplex_callback_frequency: 0,
            log_file: "".to_string(),
            write_model_to_file: false,
            write_presolved_model_to_file: false,
            write_solution_to_file: false,
            write_solution_style: 0,
            glpsol_cost_row_location: 0,
            write_presolved_model_file: "".to_string(),
            write_iis_model_file: "".to_string(),
            output_flag: false,
            log_to_console: false,
            timeless_log: false,
            ipm_optimality_tolerance: 0.0 as f64,
            ipm_iteration_limit: 0,
            hipo_system: "".to_string(),
            hipo_parallel_type: "".to_string(),
            hipo_ordering: "".to_string(),
            hipo_factor: "".to_string(),
            hipo_block_size: 0,
            hipo_parallel_force: 0,
            hipo_parallel_forbid: 0,
            hipo_serial_blas: true,
            hipo_stop_if_no_memory: false,
            pdlp_features_off: 0,
            pdlp_iteration_limit: 0,
            pdlp_scaling_mode: 0,
            pdlp_ruiz_iterations: 0,
            pdlp_restart_strategy: 0,
            pdlp_cupdlpc_restart_method: 0,
            pdlp_step_size_strategy: 0,
            pdlp_optimality_tolerance: 0.0 as f64,
            test_qp_oracle: false,
            qp_allow_hot_start: false,
            qp_iteration_limit: 0,
            qp_nullspace_limit: 0,
            qp_regularization_value: 0 as f64,
            iis_strategy: 0,
            iis_time_limit: 0.0 as f64,
            blend_multi_objectives: false,
            log_dev_level: 0,
            log_githash: false,
            solve_relaxation: false,
            allow_unbounded_or_infeasible: false,
            use_implied_bounds_from_presolve: false,
            lp_presolve_requires_basis_postsolve: false,
            mps_parser_type_free: false,
            use_warm_start: true,
            write_matrix_image: false,
            write_hessian_image: false,
            keep_n_rows: 0,
            cost_scale_factor: 0,
            allowed_matrix_scale_factor: 0,
            allowed_cost_scale_factor: 0,
            ipx_dualize_strategy: 0,
            simplex_dualize_strategy: 0,
            simplex_permute_strategy: 0,
            max_dual_simplex_cleanup_level: 0,
            max_dual_simplex_phase1_cleanup_level: 0,
            simplex_price_strategy: 0,
            simplex_unscaled_solution_strategy: 0,
            presolve_mode: 0,
            presolve_reduction_limit: 0,
            restart_presolve_reduction_limit: 0,
            presolve_substitution_maxfillin: 0,
            presolve_rule_off: 0,
            presolve_rule_test: 0,
            presolve_rule_logging: false,
            presolve_remove_slacks: false,
            presolve_fm_obj_reformulation: false,
            no_unnecessary_rebuild_refactor: false,
            rebuild_refactor_solution_error_tolerance: 0.0 as f64,
            dual_steepest_edge_weight_error_tolerance: 0.0 as f64,
            dual_steepest_edge_weight_log_error_threshold: 0.0 as f64,
            dual_simplex_cost_perturbation_multiplier: 0.0 as f64,
            primal_simplex_bound_perturbation_multiplier: 0.0 as f64,
            dual_simplex_pivot_growth_tolerance: 0.0 as f64,
            presolve_pivot_threshold: 0.0 as f64,
            factor_pivot_threshold: 0.0 as f64,
            factor_pivot_tolerance: 0.0 as f64,
            start_crossover_tolerance: 0.0 as f64,
            less_infeasible_DSE_check: false,
            less_infeasible_DSE_choose_row: false,
            use_original_HFactor_logic: false,
            run_centring: false,
            max_centring_steps: 0,
            centring_ratio_tolerance: 0.0 as f64,
            icrash: false,
            icrash_dualize: false,
            icrash_strategy: "".to_string(),
            icrash_starting_weight: 0.0 as f64,
            icrash_iterations: 0,
            icrash_approx_iter: 0,
            icrash_exact: false,
            icrash_breakpoints: false,
            mip_detect_symmetry: false,
            mip_allow_restart: false,
            mip_max_nodes: 0,
            mip_max_stall_nodes: 0,
            mip_max_start_nodes: 0,
            mip_max_leaves: 0,
            mip_max_improving_sols: 0,
            mip_lp_age_limit: 0,
            mip_pool_age_limit: 0,
            mip_pool_soft_limit: 0,
            mip_pscost_minreliable: 0,
            mip_min_cliquetable_entries_for_parallelism: 0,
            mip_report_level: 0,
            mip_feasibility_tolerance: 0.0 as f64,
            mip_rel_gap: 0.0 as f64,
            mip_abs_gap: 0.0 as f64,
            mip_heuristic_effort: 0.0 as f64,
            mip_heuristic_run_feasibility_jump: false,
            mip_heuristic_run_rins: false,
            mip_heuristic_run_rens: false,
            mip_heuristic_run_root_reduced_cost: false,
            mip_heuristic_run_zi_round: false,
            mip_heuristic_run_shifting: false,
            mip_find_analytic_centre: false,
            mip_min_logging_interval: 0.0 as f64,
            mip_lp_solver: "".to_string(),
            mip_ipm_solver: "".to_string(),
            mip_improving_solution_save: false,
            mip_improving_solution_report_sparse: false,
            mip_improving_solution_file: "".to_string(),
            mip_root_presolve_only: false,
            mip_lifting_for_probing: -1,
            mip_search_simulate_concurrency: false,
            mip_opportunistic_search: false,
            mip_allow_cut_separation_at_nodes: true,
            log_options: HighsLogOptions::default(),
            records: Arc::new(Vec::new()),
            num_user_settable_options_: 0,
        }
    }
}

/// The number of records that `initRecords` makes before `num_user_settable_options_` is set.
pub const kNumUserSettableOptions: HighsInt = 121;

/// The C++ `initRecords`: one record per option, in the C++ order.
pub fn init_records() -> Vec<OptionRecord> {
    let mut records: Vec<OptionRecord> = Vec::new();
    records.push(OptionRecord::String(OptionRecordString::new(kPresolveString, "Presolve: \"off\", \"choose\" or \"on\"", false, |o| &o.presolve, |o| &mut o.presolve, kHighsChooseString.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kSolverString, "LP/QP solver: \"choose\", \"simplex\", \"ipm\", \"ipx\", \"hipo\", \"pdlp\", \"qpasm\" or \"hipdlp\", ", false, |o| &o.solver, |o| &mut o.solver, kHighsChooseString.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kParallelString, "Parallel: \"off\", \"choose\" or \"on\"", false, |o| &o.parallel, |o| &mut o.parallel, kHighsChooseString.to_string())));
    records.push(OptionRecord::Int(OptionRecordInt::new(kThreadsString, "Maximum number of threads used by HiGHS (0: automatic)", false, |o| &o.threads, |o| &mut o.threads, (0) as HighsInt, (0) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::String(OptionRecordString::new(kRunCrossoverString, "Run IPM crossover: \"off\", \"choose\" or \"on\"", false, |o| &o.run_crossover, |o| &mut o.run_crossover, kHighsOnString.to_string())));
    records.push(OptionRecord::Double(OptionRecordDouble::new(kTimeLimitString, "Time limit (seconds)", false, |o| &o.time_limit, |o| &mut o.time_limit, (0) as f64, (kHighsInf) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::String(OptionRecordString::new(kRangingString, "Compute cost, bound, RHS and basic solution ranging: \"off\" or \"on\"", false, |o| &o.ranging, |o| &mut o.ranging, kHighsOffString.to_string())));
    records.push(OptionRecord::Double(OptionRecordDouble::new("infinite_cost", "Limit on |cost coefficient|: values greater than or equal to this will be treated as infinite", false, |o| &o.infinite_cost, |o| &mut o.infinite_cost, (1e15) as f64, (1e20) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("infinite_bound", "Limit on |variable/constraint bound|: values greater than or equal to this will be treated as infinite", false, |o| &o.infinite_bound, |o| &mut o.infinite_bound, (1e15) as f64, (1e20) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("small_matrix_value", "Lower limit on |matrix entries|: values less than or equal to this will be treated as zero", false, |o| &o.small_matrix_value, |o| &mut o.small_matrix_value, (1e-12) as f64, (1e-9) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("large_matrix_value", "Upper limit on |matrix entries|: values greater than or equal to this will be treated as infinite", false, |o| &o.large_matrix_value, |o| &mut o.large_matrix_value, (1e0) as f64, (1e15) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("kkt_tolerance", "If changed from its default value, this tolerance is used for all feasibility and optimality (KKT) measures", false, |o| &o.kkt_tolerance, |o| &mut o.kkt_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("primal_feasibility_tolerance", "Primal feasibility tolerance", false, |o| &o.primal_feasibility_tolerance, |o| &mut o.primal_feasibility_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("dual_feasibility_tolerance", "Dual feasibility tolerance", false, |o| &o.dual_feasibility_tolerance, |o| &mut o.dual_feasibility_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("primal_residual_tolerance", "Primal residual tolerance", false, |o| &o.primal_residual_tolerance, |o| &mut o.primal_residual_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("dual_residual_tolerance", "Dual residual tolerance", false, |o| &o.dual_residual_tolerance, |o| &mut o.dual_residual_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("optimality_tolerance", "Optimality tolerance", false, |o| &o.optimality_tolerance, |o| &mut o.optimality_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("objective_bound", "Objective bound for termination of the dual simplex solver", false, |o| &o.objective_bound, |o| &mut o.objective_bound, (-kHighsInf) as f64, (kHighsInf) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("objective_target", "Objective target for termination of the MIP solver", false, |o| &o.objective_target, |o| &mut o.objective_target, (-kHighsInf) as f64, (-kHighsInf) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Int(OptionRecordInt::new(kRandomSeedString, "Random seed used in HiGHS", false, |o| &o.random_seed, |o| &mut o.random_seed, (0) as HighsInt, (0) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("user_objective_scale", "Exponent of power-of-two objective scaling for model", false, |o| &o.user_objective_scale, |o| &mut o.user_objective_scale, (-kHighsIInf) as HighsInt, (0) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("user_bound_scale", "Exponent of power-of-two bound scaling for model", false, |o| &o.user_bound_scale, |o| &mut o.user_bound_scale, (-kHighsIInf) as HighsInt, (0) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("highs_debug_level", "Debugging level in HiGHS", true, |o| &o.highs_debug_level, |o| &mut o.highs_debug_level, (kHighsDebugLevelMin) as HighsInt, (kHighsDebugLevelMin) as HighsInt, (kHighsDebugLevelMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("highs_analysis_level", "Analysis level in HiGHS", true, |o| &o.highs_analysis_level, |o| &mut o.highs_analysis_level, (kHighsAnalysisLevelMin) as HighsInt, (kHighsAnalysisLevelMin) as HighsInt, (kHighsAnalysisLevelMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("solver_select_strategy", "Strategy for automatic LP solver selection when solver is \"choose\" and, for LPs without a basis in the MIP solver, when mip_lp_solver is \"choose\": 0 => Simplex only; 1 => Fitted model on columns, rows and nonzeros; 2 => Fitted model on ranked features", false, |o| &o.solver_select_strategy, |o| &mut o.solver_select_strategy, (0) as HighsInt, (0) as HighsInt, (8) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("solver_select_require_basis", "Require a basis from automatic solver selection: simplex is used if the selected IPM solver doesn't yield one or reaches its iteration limit", true, |o| &o.solver_select_require_basis, |o| &mut o.solver_select_require_basis, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_strategy", "Strategy for simplex solver 0 => Choose; 1 => Dual (serial); 2 => Dual (SIP); 3 => Dual (PAMI); 4 => Primal", false, |o| &o.simplex_strategy, |o| &mut o.simplex_strategy, (kSimplexStrategyMin) as HighsInt, (kSimplexStrategyDual) as HighsInt, (kSimplexStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_scale_strategy", "Simplex scaling strategy: off / choose / equilibration (default) / forced equilibration / max value (0/1/2/3/4)", false, |o| &o.simplex_scale_strategy, |o| &mut o.simplex_scale_strategy, (kSimplexScaleStrategyMin) as HighsInt, (kSimplexScaleStrategyEquilibration) as HighsInt, (kSimplexScaleStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_crash_strategy", "Strategy for simplex crash: off / LTSSF / Bixby (0/1/2)", true, |o| &o.simplex_crash_strategy, |o| &mut o.simplex_crash_strategy, (kSimplexCrashStrategyMin) as HighsInt, (kSimplexCrashStrategyOff) as HighsInt, (kSimplexCrashStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_dual_edge_weight_strategy", "Strategy for simplex dual edge weights: Choose / Dantzig / Devex / Steepest Edge (-1/0/1/2)", false, |o| &o.simplex_dual_edge_weight_strategy, |o| &mut o.simplex_dual_edge_weight_strategy, (kSimplexEdgeWeightStrategyMin) as HighsInt, (kSimplexEdgeWeightStrategyChoose) as HighsInt, (kSimplexEdgeWeightStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_primal_edge_weight_strategy", "Strategy for simplex primal edge weights: Choose / Dantzig / Devex / Steepest Edge (-1/0/1/2)", false, |o| &o.simplex_primal_edge_weight_strategy, |o| &mut o.simplex_primal_edge_weight_strategy, (kSimplexEdgeWeightStrategyMin) as HighsInt, (kSimplexEdgeWeightStrategyChoose) as HighsInt, (kSimplexEdgeWeightStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_iteration_limit", "Iteration limit for simplex solver when solving LPs, but not subproblems in the MIP solver", false, |o| &o.simplex_iteration_limit, |o| &mut o.simplex_iteration_limit, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("simplex_work_limit", "Limit on simplex work in synthetic ticks, a deterministic count of INVERT and UPDATE work; reaching it is reported as an iteration limit", false, |o| &o.simplex_work_limit, |o| &mut o.simplex_work_limit, (0) as f64, (kHighsInf) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_update_limit", "Limit on the number of simplex UPDATE operations", false, |o| &o.simplex_update_limit, |o| &mut o.simplex_update_limit, (0) as HighsInt, (5000) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_min_concurrency", "Minimum level of concurrency in parallel simplex", true, |o| &o.simplex_min_concurrency, |o| &mut o.simplex_min_concurrency, (1) as HighsInt, (1) as HighsInt, (kSimplexConcurrencyLimit) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_max_concurrency", "Maximum level of concurrency in parallel simplex", false, |o| &o.simplex_max_concurrency, |o| &mut o.simplex_max_concurrency, (1) as HighsInt, (kSimplexConcurrencyLimit) as HighsInt, (kSimplexConcurrencyLimit) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_callback_frequency", "Frequency of the (per-iteration) simplex callback", false, |o| &o.simplex_callback_frequency, |o| &mut o.simplex_callback_frequency, (1) as HighsInt, (kSimplexCallbackFrequencyDefault) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("output_flag", "Enables or disables solver output", false, |o| &o.output_flag, |o| &mut o.output_flag, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("log_to_console", "Enables or disables console logging", false, |o| &o.log_to_console, |o| &mut o.log_to_console, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("timeless_log", "Suppression of time-based data in logging", true, |o| &o.timeless_log, |o| &mut o.timeless_log, false)));
    records.push(OptionRecord::String(OptionRecordString::new(kLogFileString, "Log file", false, |o| &o.log_file, |o| &mut o.log_file, "".to_string())));
    records.push(OptionRecord::Bool(OptionRecordBool::new("write_model_to_file", "Write the model to a file", false, |o| &o.write_model_to_file, |o| &mut o.write_model_to_file, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("write_presolved_model_to_file", "Write the presolved model to a file", false, |o| &o.write_presolved_model_to_file, |o| &mut o.write_presolved_model_to_file, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("write_solution_to_file", "Write the primal and dual solution to a file", false, |o| &o.write_solution_to_file, |o| &mut o.write_solution_to_file, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("write_solution_style", "Style of solution file (raw = computer-readable, pretty = human-readable): -1 => HiGHS old raw (deprecated); 0 => HiGHS raw; 1 => HiGHS pretty; 2 => Glpsol raw; 3 => Glpsol pretty; 4 => HiGHS sparse raw; 5 => HiGHS partial raw", false, |o| &o.write_solution_style, |o| &mut o.write_solution_style, (kSolutionStyleMin) as HighsInt, (kSolutionStyleRaw) as HighsInt, (kSolutionStyleMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("glpsol_cost_row_location", "Location of cost row for Glpsol file: -2 => Last; -1 => None; 0 => None if empty, otherwise data file location; 1 <= n <= num_row => Location n; n > num_row => Last", false, |o| &o.glpsol_cost_row_location, |o| &mut o.glpsol_cost_row_location, (kGlpsolCostRowLocationMin) as HighsInt, (0) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("icrash", "Run iCrash", true, |o| &o.icrash, |o| &mut o.icrash, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("icrash_dualize", "Dualize strategy for iCrash", true, |o| &o.icrash_dualize, |o| &mut o.icrash_dualize, false)));
    records.push(OptionRecord::String(OptionRecordString::new("icrash_strategy", "Strategy for iCrash", true, |o| &o.icrash_strategy, |o| &mut o.icrash_strategy, "ICA".to_string())));
    records.push(OptionRecord::Double(OptionRecordDouble::new("icrash_starting_weight", "iCrash starting weight", true, |o| &o.icrash_starting_weight, |o| &mut o.icrash_starting_weight, (1e-10) as f64, (1e-3) as f64, (1e50) as f64)));
    records.push(OptionRecord::Int(OptionRecordInt::new("icrash_iterations", "iCrash iterations", true, |o| &o.icrash_iterations, |o| &mut o.icrash_iterations, (0) as HighsInt, (30) as HighsInt, (200) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("icrash_approx_iter", "iCrash approximate minimization iterations", true, |o| &o.icrash_approx_iter, |o| &mut o.icrash_approx_iter, (0) as HighsInt, (50) as HighsInt, (100) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("icrash_exact", "Exact subproblem solution for iCrash", true, |o| &o.icrash_exact, |o| &mut o.icrash_exact, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("icrash_breakpoints", "Exact subproblem solution for iCrash", true, |o| &o.icrash_breakpoints, |o| &mut o.icrash_breakpoints, false)));
    records.push(OptionRecord::String(OptionRecordString::new(kReadSolutionFileString, "Read solution file", false, |o| &o.read_solution_file, |o| &mut o.read_solution_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kReadBasisFileString, "Read basis file", false, |o| &o.read_basis_file, |o| &mut o.read_basis_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kWriteModelFileString, "Write model file", false, |o| &o.write_model_file, |o| &mut o.write_model_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kWriteSolutionFileString, "Write solution file", false, |o| &o.solution_file, |o| &mut o.solution_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kWriteBasisFileString, "Write basis file", false, |o| &o.write_basis_file, |o| &mut o.write_basis_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kWritePresolvedModelFileString, "Write presolved model file", false, |o| &o.write_presolved_model_file, |o| &mut o.write_presolved_model_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kWriteIisModelFileString, "Write IIS model file", false, |o| &o.write_iis_model_file, |o| &mut o.write_iis_model_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::Int(OptionRecordInt::new("presolve_mode", "Presolve mode 0 => default; 1 => initial sweep; 2 => light; 3 => full", false, |o| &o.presolve_mode, |o| &mut o.presolve_mode, (kPresolveModeMin) as HighsInt, (kPresolveModeDefault) as HighsInt, (kPresolveModeMax) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_detect_symmetry", "Whether MIP symmetry should be detected", false, |o| &o.mip_detect_symmetry, |o| &mut o.mip_detect_symmetry, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_allow_restart", "Whether MIP restart is permitted", false, |o| &o.mip_allow_restart, |o| &mut o.mip_allow_restart, true)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_max_nodes", "MIP solver max number of nodes", false, |o| &o.mip_max_nodes, |o| &mut o.mip_max_nodes, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_max_stall_nodes", "MIP solver max number of nodes where estimate is above cutoff bound", false, |o| &o.mip_max_stall_nodes, |o| &mut o.mip_max_stall_nodes, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_max_start_nodes", "MIP solver max number of nodes when completing a partial MIP start", false, |o| &o.mip_max_start_nodes, |o| &mut o.mip_max_start_nodes, (0) as HighsInt, (500) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_improving_solution_save", "Whether improving MIP solutions should be saved", false, |o| &o.mip_improving_solution_save, |o| &mut o.mip_improving_solution_save, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_improving_solution_report_sparse", "Whether improving MIP solutions should be reported in sparse format", false, |o| &o.mip_improving_solution_report_sparse, |o| &mut o.mip_improving_solution_report_sparse, false)));
    records.push(OptionRecord::String(OptionRecordString::new(kMipImprovingSolutionFileString, "File for reporting improving MIP solutions: not reported for an empty string \\\"\\\"", false, |o| &o.mip_improving_solution_file, |o| &mut o.mip_improving_solution_file, kHighsFilenameDefault.to_string())));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_root_presolve_only", "Whether MIP presolve is only applied at the root node", false, |o| &o.mip_root_presolve_only, |o| &mut o.mip_root_presolve_only, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_lifting_for_probing", "Level of lifting for probing that is used", false, |o| &o.mip_lifting_for_probing, |o| &mut o.mip_lifting_for_probing, (-1) as HighsInt, (-1) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_max_leaves", "MIP solver max number of leaf nodes", false, |o| &o.mip_max_leaves, |o| &mut o.mip_max_leaves, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_max_improving_sols", "Limit on the number of improving solutions found to stop the MIP solver prematurely", false, |o| &o.mip_max_improving_sols, |o| &mut o.mip_max_improving_sols, (1) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_lp_age_limit", "Maximal age of dynamic LP rows before they are removed from the LP relaxation in the MIP solver", false, |o| &o.mip_lp_age_limit, |o| &mut o.mip_lp_age_limit, (0) as HighsInt, (10) as HighsInt, ((i16::MAX as HighsInt)) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_pool_age_limit", "Maximal age of rows in the MIP solver cutpool before they are deleted", false, |o| &o.mip_pool_age_limit, |o| &mut o.mip_pool_age_limit, (0) as HighsInt, (30) as HighsInt, (1000) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_pool_soft_limit", "Soft limit on the number of rows in the MIP solver cutpool for dynamic age adjustment", false, |o| &o.mip_pool_soft_limit, |o| &mut o.mip_pool_soft_limit, (1) as HighsInt, (10000) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_pscost_minreliable", "Minimal number of observations before MIP solver pseudo costs are considered reliable", false, |o| &o.mip_pscost_minreliable, |o| &mut o.mip_pscost_minreliable, (0) as HighsInt, (8) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_min_cliquetable_entries_for_parallelism", "Minimal number of entries in the MIP solver cliquetable before neighbourhood queries of the conflict graph use parallel processing", false, |o| &o.mip_min_cliquetable_entries_for_parallelism, |o| &mut o.mip_min_cliquetable_entries_for_parallelism, (0) as HighsInt, (100000) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("mip_report_level", "MIP solver reporting level", true, |o| &o.mip_report_level, |o| &mut o.mip_report_level, (0) as HighsInt, (1) as HighsInt, (2) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("mip_feasibility_tolerance", "MIP integrality tolerance", false, |o| &o.mip_feasibility_tolerance, |o| &mut o.mip_feasibility_tolerance, (kMinimumMipTolerance) as f64, (kDefaultMipTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("mip_heuristic_effort", "Effort spent for MIP heuristics", false, |o| &o.mip_heuristic_effort, |o| &mut o.mip_heuristic_effort, (0.0) as f64, (0.05) as f64, (1.0) as f64)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_heuristic_run_feasibility_jump", "Use the feasibility jump heuristic", false, |o| &o.mip_heuristic_run_feasibility_jump, |o| &mut o.mip_heuristic_run_feasibility_jump, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_heuristic_run_rins", "Use the RINS heuristic", false, |o| &o.mip_heuristic_run_rins, |o| &mut o.mip_heuristic_run_rins, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_heuristic_run_rens", "Use the RENS heuristic", false, |o| &o.mip_heuristic_run_rens, |o| &mut o.mip_heuristic_run_rens, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_heuristic_run_root_reduced_cost", "Use the rootReducedCost heuristic", false, |o| &o.mip_heuristic_run_root_reduced_cost, |o| &mut o.mip_heuristic_run_root_reduced_cost, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_heuristic_run_zi_round", "Use the ZI Round heuristic", false, |o| &o.mip_heuristic_run_zi_round, |o| &mut o.mip_heuristic_run_zi_round, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_heuristic_run_shifting", "Use the Shifting heuristic", false, |o| &o.mip_heuristic_run_shifting, |o| &mut o.mip_heuristic_run_shifting, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_find_analytic_centre", "Compute the analytic centre at the root node. If false, centre-based variable fixing and the central rounding heuristic are not used", false, |o| &o.mip_find_analytic_centre, |o| &mut o.mip_find_analytic_centre, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_allow_cut_separation_at_nodes", "Whether cut separation at nodes other than the root node is permitted", false, |o| &o.mip_allow_cut_separation_at_nodes, |o| &mut o.mip_allow_cut_separation_at_nodes, true)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("mip_rel_gap", "Tolerance on relative gap, |ub-lb|/|ub|, to determine whether optimality has been reached for a MIP instance", false, |o| &o.mip_rel_gap, |o| &mut o.mip_rel_gap, (0.0) as f64, (1e-4) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("mip_abs_gap", "Tolerance on absolute gap of MIP, |ub-lb|, to determine whether optimality has been reached for a MIP instance", false, |o| &o.mip_abs_gap, |o| &mut o.mip_abs_gap, (0.0) as f64, (1e-6) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("mip_min_logging_interval", "MIP minimum logging interval", false, |o| &o.mip_min_logging_interval, |o| &mut o.mip_min_logging_interval, (0) as f64, (5) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::String(OptionRecordString::new(kMipLpSolverString, "MIP LP solver: \"choose\", \"simplex\", \"ipm\", \"ipx\" or \"hipo\". Only \"choose\" allows solver_select_strategy to act", false, |o| &o.mip_lp_solver, |o| &mut o.mip_lp_solver, kHighsChooseString.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kMipIpmSolverString, "MIP IPM solver: \"choose\", \"ipx\" or \"hipo\"", false, |o| &o.mip_ipm_solver, |o| &mut o.mip_ipm_solver, kHighsChooseString.to_string())));
    records.push(OptionRecord::Double(OptionRecordDouble::new("ipm_optimality_tolerance", "IPM optimality tolerance", false, |o| &o.ipm_optimality_tolerance, |o| &mut o.ipm_optimality_tolerance, (kMinimumIpmTolerance) as f64, (kDefaultIpmTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_search_simulate_concurrency", "Simulate MIP search concurrency on a single thread", false, |o| &o.mip_search_simulate_concurrency, |o| &mut o.mip_search_simulate_concurrency, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mip_opportunistic_search", "Let parallel MIP search rounds end when most workers are done instead of waiting for the slowest; faster with several threads, but node counts and paths are not repeatable between runs", false, |o| &o.mip_opportunistic_search, |o| &mut o.mip_opportunistic_search, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("ipm_iteration_limit", "Iteration limit for IPM solver", false, |o| &o.ipm_iteration_limit, |o| &mut o.ipm_iteration_limit, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::String(OptionRecordString::new(kHipoSystemString, "HiPO Newton system: \"choose\", \"augmented\" or \"normaleq\"", false, |o| &o.hipo_system, |o| &mut o.hipo_system, kHighsChooseString.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kHipoParallelString, "HiPO parallelism: \"tree\", \"node\", \"both\" or \"choose\"", false, |o| &o.hipo_parallel_type, |o| &mut o.hipo_parallel_type, kHighsChooseString.to_string())));
    records.push(OptionRecord::Int(OptionRecordInt::new("hipo_parallel_force", "Bit mask to force parallel techniques in HiPO", false, |o| &o.hipo_parallel_force, |o| &mut o.hipo_parallel_force, (0) as HighsInt, (0) as HighsInt, (hipo::ParallelTechnique::kMaxSum) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("hipo_parallel_forbid", "Bit mask to forbid parallel techniques in HiPO", false, |o| &o.hipo_parallel_forbid, |o| &mut o.hipo_parallel_forbid, (0) as HighsInt, (0) as HighsInt, (hipo::ParallelTechnique::kMaxSum) as HighsInt)));
    records.push(OptionRecord::String(OptionRecordString::new(kHipoOrderingString, "HiPO matrix reordering: \"choose\", \"metis\", \"amd\" or \"rcm\"", false, |o| &o.hipo_ordering, |o| &mut o.hipo_ordering, kHighsChooseString.to_string())));
    records.push(OptionRecord::String(OptionRecordString::new(kHipoFactorString, "HiPO matrix factorisation: \"choose\", \"multifrontal\" or \"uplooking\"", false, |o| &o.hipo_factor, |o| &mut o.hipo_factor, kHighsChooseString.to_string())));
    records.push(OptionRecord::Int(OptionRecordInt::new("hipo_block_size", "Block size for dense linear algebra within HiPO", false, |o| &o.hipo_block_size, |o| &mut o.hipo_block_size, (0) as HighsInt, (128) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("hipo_stop_if_no_memory", "Stop HiPO if its predicted memory use exceeds what is available", true, |o| &o.hipo_stop_if_no_memory, |o| &mut o.hipo_stop_if_no_memory, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("hipo_serial_blas", "Force OpenBLAS to run in serial when used by HiPO. This setting is process-wide, so affects any other use of OpenBLAS", false, |o| &o.hipo_serial_blas, |o| &mut o.hipo_serial_blas, true)));
    records.push(OptionRecord::Int(OptionRecordInt::new("pdlp_iteration_limit", "Iteration limit for PDLP solver", false, |o| &o.pdlp_iteration_limit, |o| &mut o.pdlp_iteration_limit, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("pdlp_scaling_mode", "Scaling mode for PDLP solver (default = 5): 1 => Ruiz; 2 => L2; 4 => PC", false, |o| &o.pdlp_scaling_mode, |o| &mut o.pdlp_scaling_mode, (kPdlpScalingMin) as HighsInt, (kPdlpScalingRuiz + kPdlpScalingPC) as HighsInt, (kPdlpScalingMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("pdlp_ruiz_iterations", "Number of Ruiz scaling iteraitons for PDLP solver", false, |o| &o.pdlp_ruiz_iterations, |o| &mut o.pdlp_ruiz_iterations, (0) as HighsInt, (10) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("pdlp_restart_strategy", "Restart strategy for PDLP solver: 0 => off; 1 => fixed; 2 => adaptive; 3 => Halpern", false, |o| &o.pdlp_restart_strategy, |o| &mut o.pdlp_restart_strategy, (kPdlpRestartStrategyMin) as HighsInt, (kPdlpRestartStrategyAdaptive) as HighsInt, (kPdlpRestartStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("pdlp_cupdlpc_restart_method", "Restart mode for cuPDLP-C solver: 0 => none; 1 => GPU (default); 2 => CPU ", false, |o| &o.pdlp_cupdlpc_restart_method, |o| &mut o.pdlp_cupdlpc_restart_method, (0) as HighsInt, (1) as HighsInt, (2) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("pdlp_step_size_strategy", "Step size strategy for PDLP solver: 0 => fixed; 1 => adaptive; 2 => Malitsky-Pock; 3 => PID", false, |o| &o.pdlp_step_size_strategy, |o| &mut o.pdlp_step_size_strategy, (kPdlpStepSizeStrategyMin) as HighsInt, (kPdlpStepSizeStrategyAdaptive) as HighsInt, (kPdlpStepSizeStrategyMax) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("pdlp_optimality_tolerance", "PDLP optimality tolerance", false, |o| &o.pdlp_optimality_tolerance, |o| &mut o.pdlp_optimality_tolerance, (kMinimumKktTolerance) as f64, (kDefaultKktTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("test_qp_oracle", "Use an oracle for the QP Hessian", false, |o| &o.test_qp_oracle, |o| &mut o.test_qp_oracle, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("qp_allow_hot_start", "Allow the active set QP solver to hot start", false, |o| &o.qp_allow_hot_start, |o| &mut o.qp_allow_hot_start, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("qp_iteration_limit", "Iteration limit for the active set QP solver", false, |o| &o.qp_iteration_limit, |o| &mut o.qp_iteration_limit, (0) as HighsInt, (kHighsIInf) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("qp_nullspace_limit", "Nullspace limit for the active set QP solver", false, |o| &o.qp_nullspace_limit, |o| &mut o.qp_nullspace_limit, (0) as HighsInt, (4000) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("qp_regularization_value", "Regularization value added to the Hessian in the active set QP solver", false, |o| &o.qp_regularization_value, |o| &mut o.qp_regularization_value, (0) as f64, (kHessianRegularizationValue) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Int(OptionRecordInt::new("iis_strategy", "Strategy for IIS calculation: 0 => Light test; 1 => Try dual ray; 2 => Try elastic LP; 4 => Find true IIS; 8 => Prioritise columns; 16 => Find relaxation IIS for MIP", false, |o| &o.iis_strategy, |o| &mut o.iis_strategy, (kIisStrategyMin) as HighsInt, (kIisStrategyDefault) as HighsInt, (kIisStrategyMax) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("iis_time_limit", "Time limit for computing IIS (seconds)", false, |o| &o.iis_time_limit, |o| &mut o.iis_time_limit, (0) as f64, (kHighsInf) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("blend_multi_objectives", "Blend multiple objectives or apply lexicographically", false, |o| &o.blend_multi_objectives, |o| &mut o.blend_multi_objectives, true)));
    records.push(OptionRecord::Int(OptionRecordInt::new("log_dev_level", "Output development messages: 0 => none; 1 => info; 2 => detailed; 3 => verbose", true, |o| &o.log_dev_level, |o| &mut o.log_dev_level, (kHighsLogDevLevelMin) as HighsInt, (kHighsLogDevLevelNone) as HighsInt, (kHighsLogDevLevelMax) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("log_githash", "Log the githash", true, |o| &o.log_githash, |o| &mut o.log_githash, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("solve_relaxation", "Solve the relaxation of discrete model components", true, |o| &o.solve_relaxation, |o| &mut o.solve_relaxation, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("allow_unbounded_or_infeasible", "Allow ModelStatus::kUnboundedOrInfeasible", true, |o| &o.allow_unbounded_or_infeasible, |o| &mut o.allow_unbounded_or_infeasible, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("use_implied_bounds_from_presolve", "Use relaxed implied bounds from presolve: redundant option!", true, |o| &o.use_implied_bounds_from_presolve, |o| &mut o.use_implied_bounds_from_presolve, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("lp_presolve_requires_basis_postsolve", "Prevents LP presolve steps for which postsolve cannot maintain a basis: redundant option!", true, |o| &o.lp_presolve_requires_basis_postsolve, |o| &mut o.lp_presolve_requires_basis_postsolve, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("mps_parser_type_free", "Use the free format MPS file reader", true, |o| &o.mps_parser_type_free, |o| &mut o.mps_parser_type_free, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("use_warm_start", "Use any warm start that is available", true, |o| &o.use_warm_start, |o| &mut o.use_warm_start, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("write_matrix_image", "Write an image of the constraint matrix to a file", true, |o| &o.write_matrix_image, |o| &mut o.write_matrix_image, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("write_hessian_image", "Write an image of the Hessian to a file", true, |o| &o.write_hessian_image, |o| &mut o.write_hessian_image, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("keep_n_rows", "For multiple N-rows in MPS files: delete rows / delete entries / keep rows (-1/0/1)", true, |o| &o.keep_n_rows, |o| &mut o.keep_n_rows, (kKeepNRowsDeleteRows) as HighsInt, (kKeepNRowsDeleteRows) as HighsInt, (kKeepNRowsKeepRows) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("cost_scale_factor", "Scaling factor for costs", true, |o| &o.cost_scale_factor, |o| &mut o.cost_scale_factor, (-20) as HighsInt, (0) as HighsInt, (20) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("allowed_matrix_scale_factor", "Largest power-of-two factor permitted when scaling the constraint matrix", true, |o| &o.allowed_matrix_scale_factor, |o| &mut o.allowed_matrix_scale_factor, (0) as HighsInt, (kDefaultAllowedMatrixPow2Scale) as HighsInt, (kMaxAllowedMatrixPow2Scale) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("allowed_cost_scale_factor", "Largest power-of-two factor permitted when scaling the costs", true, |o| &o.allowed_cost_scale_factor, |o| &mut o.allowed_cost_scale_factor, (0) as HighsInt, (0) as HighsInt, (20) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("ipx_dualize_strategy", "Strategy for dualizing before IPX", true, |o| &o.ipx_dualize_strategy, |o| &mut o.ipx_dualize_strategy, (kIpxDualizeStrategyMin) as HighsInt, (kIpxDualizeStrategyLukas) as HighsInt, (kIpxDualizeStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_dualize_strategy", "Strategy for dualizing before simplex", true, |o| &o.simplex_dualize_strategy, |o| &mut o.simplex_dualize_strategy, (kHighsOptionOff) as HighsInt, (kHighsOptionOff) as HighsInt, (kHighsOptionOn) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_permute_strategy", "Strategy for permuting before simplex", true, |o| &o.simplex_permute_strategy, |o| &mut o.simplex_permute_strategy, (kHighsOptionOff) as HighsInt, (kHighsOptionOff) as HighsInt, (kHighsOptionOn) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("max_dual_simplex_cleanup_level", "Max level of dual simplex cleanup", true, |o| &o.max_dual_simplex_cleanup_level, |o| &mut o.max_dual_simplex_cleanup_level, (0) as HighsInt, (1) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("max_dual_simplex_phase1_cleanup_level", "Max level of dual simplex phase 1 cleanup", true, |o| &o.max_dual_simplex_phase1_cleanup_level, |o| &mut o.max_dual_simplex_phase1_cleanup_level, (0) as HighsInt, (2) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_price_strategy", "Strategy for PRICE in simplex", true, |o| &o.simplex_price_strategy, |o| &mut o.simplex_price_strategy, (kSimplexPriceStrategyMin) as HighsInt, (kSimplexPriceStrategyRowSwitchColSwitch) as HighsInt, (kSimplexPriceStrategyMax) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("simplex_unscaled_solution_strategy", "Strategy for solving unscaled LP in simplex", true, |o| &o.simplex_unscaled_solution_strategy, |o| &mut o.simplex_unscaled_solution_strategy, (kSimplexUnscaledSolutionStrategyMin) as HighsInt, (kSimplexUnscaledSolutionStrategyRefine) as HighsInt, (kSimplexUnscaledSolutionStrategyMax) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("no_unnecessary_rebuild_refactor", "No unnecessary refactorization on simplex rebuild", true, |o| &o.no_unnecessary_rebuild_refactor, |o| &mut o.no_unnecessary_rebuild_refactor, true)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("rebuild_refactor_solution_error_tolerance", "Tolerance on solution error when considering refactorization on simplex rebuild", true, |o| &o.rebuild_refactor_solution_error_tolerance, |o| &mut o.rebuild_refactor_solution_error_tolerance, (-kHighsInf) as f64, (1e-8) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("dual_steepest_edge_weight_error_tolerance", "Tolerance on dual steepest edge weight errors", true, |o| &o.dual_steepest_edge_weight_error_tolerance, |o| &mut o.dual_steepest_edge_weight_error_tolerance, (0.0) as f64, (kHighsInf) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("dual_steepest_edge_weight_log_error_threshold", "Threshold on dual steepest edge weight errors for Devex switch", true, |o| &o.dual_steepest_edge_weight_log_error_threshold, |o| &mut o.dual_steepest_edge_weight_log_error_threshold, (1.0) as f64, (1e1) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("dual_simplex_cost_perturbation_multiplier", "Dual simplex cost perturbation multiplier: 0 => no perturbation", true, |o| &o.dual_simplex_cost_perturbation_multiplier, |o| &mut o.dual_simplex_cost_perturbation_multiplier, (0.0) as f64, (1.0) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("primal_simplex_bound_perturbation_multiplier", "Primal simplex bound perturbation multiplier: 0 => no perturbation", true, |o| &o.primal_simplex_bound_perturbation_multiplier, |o| &mut o.primal_simplex_bound_perturbation_multiplier, (0.0) as f64, (1.0) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("dual_simplex_pivot_growth_tolerance", "Dual simplex pivot growth tolerance", true, |o| &o.dual_simplex_pivot_growth_tolerance, |o| &mut o.dual_simplex_pivot_growth_tolerance, (1e-12) as f64, (1e-9) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("presolve_pivot_threshold", "Matrix factorization pivot threshold for substitutions in presolve", true, |o| &o.presolve_pivot_threshold, |o| &mut o.presolve_pivot_threshold, (kMinPivotThreshold) as f64, (0.01) as f64, (kMaxPivotThreshold) as f64)));
    records.push(OptionRecord::Int(OptionRecordInt::new("presolve_reduction_limit", "Limit on number of presolve reductions -1 => no limit", true, |o| &o.presolve_reduction_limit, |o| &mut o.presolve_reduction_limit, (-1) as HighsInt, (-1) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("restart_presolve_reduction_limit", "Limit on number of further presolve reductions on restart in MIP solver -1 => no limit, otherwise, must be positive", true, |o| &o.restart_presolve_reduction_limit, |o| &mut o.restart_presolve_reduction_limit, (-1) as HighsInt, (-1) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("presolve_rule_off", "Bit mask of presolve rules that are not allowed", true, |o| &o.presolve_rule_off, |o| &mut o.presolve_rule_off, (0) as HighsInt, (0) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Int(OptionRecordInt::new("presolve_rule_test", "Presolve rule to test - DEV only!", true, |o| &o.presolve_rule_test, |o| &mut o.presolve_rule_test, (0) as HighsInt, (0) as HighsInt, (kPresolveRuleMax) as HighsInt)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("presolve_rule_logging", "Log effectiveness of presolve rules for LP", true, |o| &o.presolve_rule_logging, |o| &mut o.presolve_rule_logging, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("presolve_remove_slacks", "Remove slacks after presolve: redundant option!", true, |o| &o.presolve_remove_slacks, |o| &mut o.presolve_remove_slacks, false)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("presolve_fm_obj_reformulation", "Fourier-Motzkin objective reformulation", true, |o| &o.presolve_fm_obj_reformulation, |o| &mut o.presolve_fm_obj_reformulation, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("presolve_substitution_maxfillin", "Maximal fillin allowed for substitutions in presolve", true, |o| &o.presolve_substitution_maxfillin, |o| &mut o.presolve_substitution_maxfillin, (0) as HighsInt, (10) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("factor_pivot_threshold", "Matrix factorization pivot threshold", true, |o| &o.factor_pivot_threshold, |o| &mut o.factor_pivot_threshold, (kMinPivotThreshold) as f64, (kDefaultPivotThreshold) as f64, (kMaxPivotThreshold) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("factor_pivot_tolerance", "Matrix factorization pivot tolerance", true, |o| &o.factor_pivot_tolerance, |o| &mut o.factor_pivot_tolerance, (kMinPivotTolerance) as f64, (kDefaultPivotTolerance) as f64, (kMaxPivotTolerance) as f64)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("start_crossover_tolerance", "Tolerance to be satisfied before IPM crossover will start", true, |o| &o.start_crossover_tolerance, |o| &mut o.start_crossover_tolerance, (kMinimumIpmTolerance) as f64, (kDefaultIpmTolerance) as f64, (kHighsInf) as f64)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("use_original_HFactor_logic", "Use original HFactor logic for sparse vs hyper-sparse TRANs", true, |o| &o.use_original_HFactor_logic, |o| &mut o.use_original_HFactor_logic, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("less_infeasible_DSE_check", "Check whether LP is candidate for LiDSE", true, |o| &o.less_infeasible_DSE_check, |o| &mut o.less_infeasible_DSE_check, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("less_infeasible_DSE_choose_row", "Use LiDSE if LP has right properties", true, |o| &o.less_infeasible_DSE_choose_row, |o| &mut o.less_infeasible_DSE_choose_row, true)));
    records.push(OptionRecord::Bool(OptionRecordBool::new("run_centring", "Perform centring steps or not", true, |o| &o.run_centring, |o| &mut o.run_centring, false)));
    records.push(OptionRecord::Int(OptionRecordInt::new("max_centring_steps", "Maximum number of steps to use (default = 5) when computing the analytic centre", true, |o| &o.max_centring_steps, |o| &mut o.max_centring_steps, (0) as HighsInt, (5) as HighsInt, (kHighsIInf) as HighsInt)));
    records.push(OptionRecord::Double(OptionRecordDouble::new("centring_ratio_tolerance", "Centring stops when the ratio max(x_j*s_j) / min(x_j*s_j) is below this tolerance (default = 100)", true, |o| &o.centring_ratio_tolerance, |o| &mut o.centring_ratio_tolerance, (0) as f64, (100) as f64, (kHighsInf) as f64)));
    records
}

impl Default for HighsOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl HighsOptions {
    /// `HighsOptions()`: every option at its default.
    pub fn new() -> HighsOptions {
        let mut options = HighsOptions::struct_default();
        options.init_records();
        options.set_log_options();
        options
    }

    fn init_records(&mut self) {
        let records = shared_records();
        // Each record constructor sets its value to the default
        for record in records.iter() {
            match record {
                OptionRecord::Bool(r) => r.assignvalue(self, r.default_value),
                OptionRecord::Int(r) => r.assignvalue(self, r.default_value),
                OptionRecord::Double(r) => r.assignvalue(self, r.default_value),
                OptionRecord::String(r) => r.assignvalue(self, &r.default_value.clone()),
            }
        }
        self.num_user_settable_options_ = kNumUserSettableOptions;
        self.records = records;
        // Set up the log_options aliases. log_file is "" here, so there is no stream
        self.log_options.clear();
    }

    pub fn set_log_options(&mut self) {
        self.log_options.output_flag = self.output_flag;
        self.log_options.log_to_console = self.log_to_console;
        self.log_options.log_dev_level = self.log_dev_level;
    }

    pub fn get_mip_primal_feasibility_tolerance(&self) -> f64 {
        self.mip_feasibility_tolerance
    }

    pub fn get_mip_dual_feasibility_tolerance(&self) -> f64 {
        self.mip_feasibility_tolerance * 0.1
    }
}

fn shared_records() -> Arc<Vec<OptionRecord>> {
    static RECORDS: std::sync::OnceLock<Arc<Vec<OptionRecord>>> = std::sync::OnceLock::new();
    RECORDS.get_or_init(|| Arc::new(init_records())).clone()
}

fn get_option_record_index(options: &HighsOptions, name: &str) -> Option<usize> {
    options.records.iter().position(|r| r.name() == name)
}

pub fn highs_open_log_file(options: &mut HighsOptions, log_file: &str) {
    let mut index: HighsInt = 0;
    let lo = options.log_options.clone();
    let status = get_option_index(&lo, "log_file", options, &mut index);
    debug_assert!(status == OptionStatus::kOk);
    // Dropping the stream flushes and closes the file once no copy holds it
    options.log_options.log_stream = None;
    if !log_file.is_empty() {
        options.log_options.log_stream = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(log_file)
            .ok()
            .map(|f| Arc::new(std::sync::Mutex::new(f)));
    }
    let records = options.records.clone();
    records[index as usize].as_string().assignvalue(options, log_file);
}

fn option_entry_type_to_string(type_: HighsOptionType) -> &'static str {
    match type_ {
        HighsOptionType::kBool => "bool",
        HighsOptionType::kInt => "HighsInt",
        HighsOptionType::kDouble => "double",
        _ => "string",
    }
}

fn join_option_values(values: &[&str]) -> String {
    let mut result = String::new();
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            result += if i == values.len() - 1 { " or " } else { ", " };
        }
        result += &format!("\"{v}\"");
    }
    result
}

pub fn option_off_choose_on_ok(report_log_options: &HighsLogOptions, name: &str, value: &str) -> bool {
    if value == kHighsOffString || value == kHighsChooseString || value == kHighsOnString {
        return true;
    }
    highs_log_user(
        report_log_options,
        HighsLogType::kError,
        &format!(
            "Value \"{}\" for {} option is not one of {}\n",
            value,
            name,
            join_option_values(&[kHighsOffString, kHighsChooseString, kHighsOnString])
        ),
    );
    false
}

pub fn option_off_on_ok(report_log_options: &HighsLogOptions, name: &str, value: &str) -> bool {
    if value == kHighsOffString || value == kHighsOnString {
        return true;
    }
    highs_log_user(
        report_log_options,
        HighsLogType::kError,
        &format!("Value \"{}\" for {} option is not one of {}\n", value, name, join_option_values(&[kHighsOffString, kHighsOnString])),
    );
    false
}

pub fn hipo_available() -> bool {
    use crate::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
    HighsExternalApi::is_available::<highs_extras::hipo>()
}

fn option_solver_value_ok(
    report_log_options: &HighsLogOptions,
    value: &str,
    valid_solvers: &[&str],
    option_name: &str,
    option_description: &str,
    log_type: HighsLogType,
) -> bool {
    if valid_solvers.iter().any(|s| *s == value) {
        return true;
    }
    if value == kHipoString && !hipo_available() {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("The HiPO solver was requested via the \"{option_name}\" option. HiPO is not available\n"),
        );
        return false;
    }
    highs_log_user(
        report_log_options,
        log_type,
        &format!(
            "Value \"{}\" for {} option (\"{}\") is not one of {}\n",
            value,
            option_description,
            option_name,
            join_option_values(valid_solvers)
        ),
    );
    false
}

pub fn option_solver_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let mut valid = vec![kHighsChooseString, kSimplexString, kIpmString, kIpxString, kPdlpString, kHiPdlpString, kQpAsmString];
    if hipo_available() {
        valid.insert(3, kHipoString);
    }
    option_solver_value_ok(report_log_options, value, &valid, kSolverString, "LP/QP solver", HighsLogType::kError)
}

pub fn option_mip_lp_solver_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let mut valid = vec![kHighsChooseString, kSimplexString, kIpmString, kIpxString];
    if hipo_available() {
        valid.insert(3, kHipoString);
    }
    option_solver_value_ok(report_log_options, value, &valid, kMipLpSolverString, "MIP LP solver", HighsLogType::kError)
}

pub fn option_mip_ipm_solver_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let mut valid = vec![kHighsChooseString, kIpmString, kIpxString];
    if hipo_available() {
        valid.insert(2, kHipoString);
    }
    option_solver_value_ok(report_log_options, value, &valid, kMipIpmSolverString, "MIP IPM solver", HighsLogType::kError)
}

fn option_one_of_ok(report_log_options: &HighsLogOptions, name: &str, value: &str, valid: &[&str], listed: &[&str]) -> bool {
    if valid.contains(&value) {
        return true;
    }
    highs_log_user(
        report_log_options,
        HighsLogType::kError,
        &format!("Value \"{}\" for {} option is not one of {}\n", value, name, join_option_values(listed)),
    );
    false
}

pub fn option_hipo_parallel_type_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let l = [kHipoTreeString, kHipoNodeString, kHipoBothString, kHighsChooseString];
    option_one_of_ok(report_log_options, kHipoParallelString, value, &l, &l)
}

pub fn option_hipo_system_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let l = [kHipoNormalEqString, kHipoAugmentedString, kHighsChooseString];
    option_one_of_ok(report_log_options, kHipoSystemString, value, &l, &l)
}

pub fn option_hipo_ordering_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let l = [kHipoAmdString, kHipoMetisString, kHipoRcmString, kHighsChooseString];
    option_one_of_ok(report_log_options, kHipoOrderingString, value, &l, &l)
}

pub fn option_hipo_factor_ok(report_log_options: &HighsLogOptions, value: &str) -> bool {
    let l = [kHipoFactorMultifrontal, kHipoFactorUplooking, kHighsChooseString];
    option_one_of_ok(report_log_options, kHipoFactorString, value, &l, &l)
}

pub fn bool_from_string(value: &str, bool_value: &mut bool) -> bool {
    let value = value.to_ascii_lowercase();
    if value == "t" || value == "true" || value == "1" || value == kHighsOnString {
        *bool_value = true;
    } else if value == "f" || value == "false" || value == "0" || value == kHighsOffString {
        *bool_value = false;
    } else {
        return false;
    }
    true
}

pub fn get_option_index(report_log_options: &HighsLogOptions, name: &str, options: &HighsOptions, index: &mut HighsInt) -> OptionStatus {
    match get_option_record_index(options, name) {
        Some(i) => {
            *index = i as HighsInt;
            OptionStatus::kOk
        }
        None => {
            *index = options.records.len() as HighsInt;
            highs_log_user(report_log_options, HighsLogType::kError, &format!("getOptionIndex: Option \"{name}\" is unknown\n"));
            OptionStatus::kUnknownOption
        }
    }
}

/// The C++ compares value pointers; here two records alias when their accessors
/// return the same address of one options object.
fn has_duplicate_value_pointers(report_log_options: &HighsLogOptions, options: &HighsOptions, index: usize) -> bool {
    let addr = |r: &OptionRecord| -> *const u8 {
        match r {
            OptionRecord::Bool(r) => (r.value)(options) as *const bool as *const u8,
            OptionRecord::Int(r) => (r.value)(options) as *const HighsInt as *const u8,
            OptionRecord::Double(r) => (r.value)(options) as *const f64 as *const u8,
            OptionRecord::String(r) => (r.value)(options) as *const String as *const u8,
        }
    };
    let option = &options.records[index];
    for (check_index, check_option) in options.records.iter().enumerate() {
        if check_index == index || check_option.type_() != option.type_() {
            continue;
        }
        if addr(check_option) == addr(option) {
            highs_log_user(
                report_log_options,
                HighsLogType::kError,
                &format!(
                    "checkOptions: Option {} (\"{}\") has the same value pointer as option {} (\"{}\")\n",
                    index,
                    option.name(),
                    check_index,
                    check_option.name()
                ),
            );
            return true;
        }
    }
    false
}

pub fn check_options(report_log_options: &HighsLogOptions, options: &HighsOptions) -> OptionStatus {
    let mut error_found = false;
    let num_options = options.records.len();
    for index in 0..num_options {
        let name = options.records[index].name();
        for check_index in 0..num_options {
            if check_index == index {
                continue;
            }
            let check_name = options.records[check_index].name();
            if check_name == name {
                highs_log_user(
                    report_log_options,
                    HighsLogType::kError,
                    &format!("checkOptions: Option {index} (\"{name}\") has the same name as option {check_index} \"{check_name}\"\n"),
                );
                error_found = true;
            }
        }
        match &options.records[index] {
            OptionRecord::Int(r) => {
                if check_option_int(report_log_options, r, options) != OptionStatus::kOk {
                    error_found = true;
                }
            }
            OptionRecord::Double(r) => {
                if check_option_double(report_log_options, r, options) != OptionStatus::kOk {
                    error_found = true;
                }
            }
            _ => {}
        }
        if has_duplicate_value_pointers(report_log_options, options, index) {
            error_found = true;
        }
    }
    if error_found {
        return OptionStatus::kIllegalValue;
    }
    highs_log_user(report_log_options, HighsLogType::kInfo, "checkOptions: Options are OK\n");
    OptionStatus::kOk
}

pub fn check_option_int(report_log_options: &HighsLogOptions, option: &OptionRecordInt, options: &HighsOptions) -> OptionStatus {
    if option.lower_bound > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("checkOption: Option \"{}\" has inconsistent bounds [{}, {}]\n", option.name, option.lower_bound, option.upper_bound),
        );
        return OptionStatus::kIllegalValue;
    }
    if option.default_value < option.lower_bound || option.default_value > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!(
                "checkOption: Option \"{}\" has default value {} inconsistent with bounds [{}, {}]\n",
                option.name, option.default_value, option.lower_bound, option.upper_bound
            ),
        );
        return OptionStatus::kIllegalValue;
    }
    let value = *(option.value)(options);
    if value < option.lower_bound || value > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!(
                "checkOption: Option \"{}\" has value {} inconsistent with bounds [{}, {}]\n",
                option.name, value, option.lower_bound, option.upper_bound
            ),
        );
        return OptionStatus::kIllegalValue;
    }
    OptionStatus::kOk
}

pub fn check_option_double(report_log_options: &HighsLogOptions, option: &OptionRecordDouble, options: &HighsOptions) -> OptionStatus {
    let g = |v: f64| c_format_g(v, 6);
    if option.lower_bound > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("checkOption: Option \"{}\" has inconsistent bounds [{}, {}]\n", option.name, g(option.lower_bound), g(option.upper_bound)),
        );
        return OptionStatus::kIllegalValue;
    }
    if option.default_value < option.lower_bound || option.default_value > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!(
                "checkOption: Option \"{}\" has default value {} inconsistent with bounds [{}, {}]\n",
                option.name,
                g(option.default_value),
                g(option.lower_bound),
                g(option.upper_bound)
            ),
        );
        return OptionStatus::kIllegalValue;
    }
    let value = *(option.value)(options);
    if value < option.lower_bound || value > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!(
                "checkOption: Option \"{}\" has value {} inconsistent with bounds [{}, {}]\n",
                option.name,
                g(value),
                g(option.lower_bound),
                g(option.upper_bound)
            ),
        );
        return OptionStatus::kIllegalValue;
    }
    OptionStatus::kOk
}

pub fn check_option_value_int(report_log_options: &HighsLogOptions, option: &OptionRecordInt, value: HighsInt) -> OptionStatus {
    if value < option.lower_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("checkOptionValue: Value {} for option \"{}\" is below lower bound of {}\n", value, option.name, option.lower_bound),
        );
        return OptionStatus::kIllegalValue;
    } else if value > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("checkOptionValue: Value {} for option \"{}\" is above upper bound of {}\n", value, option.name, option.upper_bound),
        );
        return OptionStatus::kIllegalValue;
    }
    OptionStatus::kOk
}

pub fn check_option_value_double(report_log_options: &HighsLogOptions, option: &OptionRecordDouble, value: f64) -> OptionStatus {
    let g = |v: f64| c_format_g(v, 6);
    if value < option.lower_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("checkOptionValue: Value {} for option \"{}\" is below lower bound of {}\n", g(value), option.name, g(option.lower_bound)),
        );
        return OptionStatus::kIllegalValue;
    } else if value > option.upper_bound {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("checkOptionValue: Value {} for option \"{}\" is above upper bound of {}\n", g(value), option.name, g(option.upper_bound)),
        );
        return OptionStatus::kIllegalValue;
    }
    OptionStatus::kOk
}

pub fn check_option_value_string(report_log_options: &HighsLogOptions, option: &OptionRecordString, value: &str) -> OptionStatus {
    // Setting a string option. For some options only particular values are permitted
    let name = option.name.as_str();
    let ok = if name == kPresolveString {
        option_off_choose_on_ok(report_log_options, name, value) || value == "mip"
    } else if name == kSolverString {
        option_solver_ok(report_log_options, value)
    } else if name == kMipLpSolverString {
        option_mip_lp_solver_ok(report_log_options, value)
    } else if name == kMipIpmSolverString {
        option_mip_ipm_solver_ok(report_log_options, value)
    } else if name == kParallelString || name == kRunCrossoverString {
        option_off_choose_on_ok(report_log_options, name, value)
    } else if name == kRangingString {
        option_off_on_ok(report_log_options, name, value)
    } else if name == kHipoParallelString {
        option_hipo_parallel_type_ok(report_log_options, value)
    } else if name == kHipoSystemString {
        option_hipo_system_ok(report_log_options, value)
    } else if name == kHipoOrderingString {
        option_hipo_ordering_ok(report_log_options, value)
    } else if name == kHipoFactorString {
        option_hipo_factor_ok(report_log_options, value)
    } else {
        true
    };
    if ok { OptionStatus::kOk } else { OptionStatus::kIllegalValue }
}

/// `setLocalOptionValue(report_log_options, name, option_records, value)` for every
/// value type: the C++ overloads for bool, HighsInt, double, std::string and char*.
pub fn set_local_option_value(
    report_log_options: &HighsLogOptions,
    name: &str,
    options: &mut HighsOptions,
    value: impl Into<OptionValue>,
) -> OptionStatus {
    let status = match value.into() {
        OptionValue::Bool(v) => set_local_option_value_bool(report_log_options, name, options, v),
        OptionValue::Int(v) => set_local_option_value_int(report_log_options, name, options, v),
        OptionValue::Double(v) => set_local_option_value_double(report_log_options, name, options, v),
        OptionValue::String(v) => set_local_option_value_string(report_log_options, name, options, &v),
    };
    options.set_log_options();
    status
}

fn set_local_option_value_bool(report_log_options: &HighsLogOptions, name: &str, options: &mut HighsOptions, value: bool) -> OptionStatus {
    let mut index: HighsInt = 0;
    let status = get_option_index(report_log_options, name, options, &mut index);
    if status != OptionStatus::kOk {
        return status;
    }
    let records = options.records.clone();
    let OptionRecord::Bool(option) = &records[index as usize] else {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("setLocalOptionValue: Option \"{name}\" cannot be assigned a bool\n"),
        );
        return OptionStatus::kIllegalValue;
    };
    set_local_option_record_bool(option, options, value)
}

fn set_local_option_value_int(report_log_options: &HighsLogOptions, name: &str, options: &mut HighsOptions, value: HighsInt) -> OptionStatus {
    let mut index: HighsInt = 0;
    let status = get_option_index(report_log_options, name, options, &mut index);
    if status != OptionStatus::kOk {
        return status;
    }
    let records = options.records.clone();
    match &records[index as usize] {
        OptionRecord::Int(option) => set_local_option_record_int(report_log_options, option, options, value),
        // Interpret integer as double
        OptionRecord::Double(option) => set_local_option_record_double(report_log_options, option, options, value as f64),
        _ => {
            highs_log_user(
                report_log_options,
                HighsLogType::kError,
                &format!("setLocalOptionValue: Option \"{name}\" cannot be assigned an int\n"),
            );
            OptionStatus::kIllegalValue
        }
    }
}

fn set_local_option_value_double(report_log_options: &HighsLogOptions, name: &str, options: &mut HighsOptions, value: f64) -> OptionStatus {
    let mut index: HighsInt = 0;
    let status = get_option_index(report_log_options, name, options, &mut index);
    if status != OptionStatus::kOk {
        return status;
    }
    let records = options.records.clone();
    let OptionRecord::Double(option) = &records[index as usize] else {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("setLocalOptionValue: Option \"{name}\" cannot be assigned a double\n"),
        );
        return OptionStatus::kIllegalValue;
    };
    set_local_option_record_double(report_log_options, option, options, value)
}

const kLegalIntegerCharacters: &str = "+-0123456789eE";
const kLegalDoubleCharacters: &str = ".+-0123456789eE";

/// `sscanf(s, "%d%n", ...)`: the value and the number of characters scanned, or
/// None when no integer is scanned. glibc reads a long with strtol (saturating)
/// and stores it in an int (truncating).
fn sscanf_int(s: &str) -> Option<(HighsInt, usize)> {
    let b = s.as_bytes();
    let mut p = 0;
    while p < b.len() && (b[p] as char).is_ascii_whitespace() {
        p += 1;
    }
    let mut neg = false;
    if p < b.len() && (b[p] == b'+' || b[p] == b'-') {
        neg = b[p] == b'-';
        p += 1;
    }
    let digits_start = p;
    let mut value: i64 = 0;
    while p < b.len() && b[p].is_ascii_digit() {
        value = value.saturating_mul(10).saturating_add((b[p] - b'0') as i64);
        p += 1;
    }
    if p == digits_start {
        return None;
    }
    let value = if neg { value.saturating_neg() } else { value };
    Some((value as HighsInt, p))
}

/// `atof(s)`: the longest prefix of s that strtod reads, or 0.
pub fn c_atof(s: &str) -> f64 {
    let b = s.as_bytes();
    let mut p = 0;
    while p < b.len() && (b[p] as char).is_ascii_whitespace() {
        p += 1;
    }
    let start = p;
    if p < b.len() && (b[p] == b'+' || b[p] == b'-') {
        p += 1;
    }
    let lower = s[p..].to_ascii_lowercase();
    if lower.starts_with("inf") || lower.starts_with("nan") {
        let neg = start < p && b[start] == b'-';
        let v = if lower.starts_with("inf") { f64::INFINITY } else { f64::NAN };
        return if neg { -v } else { v };
    }
    let mut num_digits = 0;
    while p < b.len() && b[p].is_ascii_digit() {
        p += 1;
        num_digits += 1;
    }
    if p < b.len() && b[p] == b'.' {
        p += 1;
        while p < b.len() && b[p].is_ascii_digit() {
            p += 1;
            num_digits += 1;
        }
    }
    if num_digits == 0 {
        return 0.0;
    }
    let mut end = p;
    if p < b.len() && (b[p] == b'e' || b[p] == b'E') {
        let mut q = p + 1;
        if q < b.len() && (b[q] == b'+' || b[q] == b'-') {
            q += 1;
        }
        let exp_start = q;
        while q < b.len() && b[q].is_ascii_digit() {
            q += 1;
        }
        if q > exp_start {
            end = q;
        }
    }
    s[start..end].parse::<f64>().unwrap_or(0.0)
}

fn set_local_option_value_string(report_log_options: &HighsLogOptions, name: &str, options: &mut HighsOptions, value_passed: &str) -> OptionStatus {
    // Trim any leading and trailing spaces
    let value_trim = value_passed.trim_matches(' ').to_string();
    let mut index: HighsInt = 0;
    let status = get_option_index(report_log_options, name, options, &mut index);
    if status != OptionStatus::kOk {
        return status;
    }
    let records = options.records.clone();
    match &records[index as usize] {
        OptionRecord::Bool(option) => {
            let mut value_bool = false;
            if !bool_from_string(&value_trim, &mut value_bool) {
                highs_log_user(
                    report_log_options,
                    HighsLogType::kError,
                    &format!("setLocalOptionValue: Value \"{value_trim}\" cannot be interpreted as a bool\n"),
                );
                return OptionStatus::kIllegalValue;
            }
            set_local_option_record_bool(option, options, value_bool)
        }
        OptionRecord::Int(option) => {
            // Check that the string only contains legitimate characters
            if value_trim.chars().any(|c| !kLegalIntegerCharacters.contains(c)) {
                return OptionStatus::kIllegalValue;
            }
            let value_num_char = value_trim.len();
            let (value_int, scanned_num_char) = match sscanf_int(&value_trim) {
                Some(r) => r,
                None => return OptionStatus::kIllegalValue,
            };
            if scanned_num_char != value_num_char {
                crate::highs_log_dev!(
                    report_log_options,
                    HighsLogType::kError,
                    "setLocalOptionValue: Value = \"{value_trim}\" converts via sscanf as {value_int} by scanning {scanned_num_char} of {value_num_char} characters\n",
                );
                return OptionStatus::kIllegalValue;
            }
            set_local_option_record_int(report_log_options, option, options, value_int)
        }
        OptionRecord::Double(option) => {
            let value_trim = value_trim.to_ascii_lowercase();
            let value_double = if value_trim == "inf" || value_trim == "+inf" {
                kHighsInf
            } else if value_trim == "-inf" {
                -kHighsInf
            } else {
                if value_trim.chars().any(|c| !kLegalDoubleCharacters.contains(c)) {
                    return OptionStatus::kIllegalValue;
                }
                c_atof(&value_trim)
            };
            set_local_option_record_double(report_log_options, option, options, value_double)
        }
        OptionRecord::String(option) => {
            if name == kLogFileString {
                let original_log_file = (option.value)(options).clone();
                if value_passed != original_log_file {
                    // Changing the name of the log file
                    highs_open_log_file(options, value_passed);
                }
            }
            if name == kModelFileString {
                // Don't allow model filename to be changed
                highs_log_user(report_log_options, HighsLogType::kError, "setLocalOptionValue: model filename cannot be set\n");
                OptionStatus::kUnknownOption
            } else {
                set_local_option_record_string(report_log_options, option, options, value_passed)
            }
        }
    }
}

pub fn set_local_option_record_bool(option: &OptionRecordBool, options: &mut HighsOptions, value: bool) -> OptionStatus {
    option.assignvalue(options, value);
    OptionStatus::kOk
}

pub fn set_local_option_record_int(report_log_options: &HighsLogOptions, option: &OptionRecordInt, options: &mut HighsOptions, value: HighsInt) -> OptionStatus {
    let return_status = check_option_value_int(report_log_options, option, value);
    if return_status != OptionStatus::kOk {
        return return_status;
    }
    option.assignvalue(options, value);
    OptionStatus::kOk
}

pub fn set_local_option_record_double(report_log_options: &HighsLogOptions, option: &OptionRecordDouble, options: &mut HighsOptions, value: f64) -> OptionStatus {
    let return_status = check_option_value_double(report_log_options, option, value);
    if return_status != OptionStatus::kOk {
        return return_status;
    }
    option.assignvalue(options, value);
    OptionStatus::kOk
}

pub fn set_local_option_record_string(report_log_options: &HighsLogOptions, option: &OptionRecordString, options: &mut HighsOptions, value: &str) -> OptionStatus {
    // Trim any leading and trailing spaces
    let mut possible_lower_case_value = value.trim_matches(' ').to_string();
    // Possibly convert to lower case - not done for file names
    possible_lower_case_option_value(&option.name, &mut possible_lower_case_value);
    let return_status = check_option_value_string(report_log_options, option, &possible_lower_case_value);
    if return_status != OptionStatus::kOk {
        return return_status;
    }
    option.assignvalue(options, &possible_lower_case_value);
    OptionStatus::kOk
}

pub fn possible_lower_case_option_value(name: &str, value: &mut String) {
    // Don't convert values for file name options to lower case
    if name == kModelFileString
        || name == kReadBasisFileString
        || name == kWriteBasisFileString
        || name == kOptionsFileString
        || name == kWriteSolutionFileString
        || name == kWriteModelFileString
        || name == kWritePresolvedModelFileString
        || name == kWriteIisModelFileString
        || name == kReadSolutionFileString
        || name == kLogFileString
        || name == kMipImprovingSolutionFileString
    {
        return;
    }
    *value = value.to_ascii_lowercase();
}

pub fn pass_local_options(report_log_options: &HighsLogOptions, from_options: &HighsOptions, to_options: &mut HighsOptions) -> OptionStatus {
    let records = to_options.records.clone();
    // Check all the option values before setting any of them
    for record in records.iter() {
        let status = match record {
            OptionRecord::Int(r) => check_option_value_int(report_log_options, r, *(r.value)(from_options)),
            OptionRecord::Double(r) => check_option_value_double(report_log_options, r, *(r.value)(from_options)),
            OptionRecord::String(r) => check_option_value_string(report_log_options, r, (r.value)(from_options)),
            OptionRecord::Bool(_) => OptionStatus::kOk,
        };
        if status != OptionStatus::kOk {
            return status;
        }
    }
    // Checked from_options and found it to be OK, so set all the values
    for record in records.iter() {
        let status = match record {
            OptionRecord::Bool(r) => set_local_option_record_bool(r, to_options, *(r.value)(from_options)),
            OptionRecord::Int(r) => set_local_option_record_int(report_log_options, r, to_options, *(r.value)(from_options)),
            OptionRecord::Double(r) => set_local_option_record_double(report_log_options, r, to_options, *(r.value)(from_options)),
            OptionRecord::String(r) => {
                let v = (r.value)(from_options).clone();
                set_local_option_record_string(report_log_options, r, to_options, &v)
            }
        };
        if status != OptionStatus::kOk {
            return status;
        }
    }
    to_options.set_log_options();
    OptionStatus::kOk
}

fn get_record<'a>(report_log_options: &HighsLogOptions, name: &str, options: &'a HighsOptions, want: HighsOptionType, want_name: &str) -> Result<&'a OptionRecord, OptionStatus> {
    let mut index: HighsInt = 0;
    let status = get_option_index(report_log_options, name, options, &mut index);
    if status != OptionStatus::kOk {
        return Err(status);
    }
    let record = &options.records[index as usize];
    if record.type_() != want {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!(
                "getLocalOptionValue: Option \"{}\" requires value of type {}, not {}\n",
                name,
                option_entry_type_to_string(record.type_()),
                want_name
            ),
        );
        return Err(OptionStatus::kIllegalValue);
    }
    Ok(record)
}

pub fn get_local_option_values_bool(
    report_log_options: &HighsLogOptions,
    name: &str,
    options: &HighsOptions,
    current_value: Option<&mut bool>,
    default_value: Option<&mut bool>,
) -> OptionStatus {
    let r = match get_record(report_log_options, name, options, HighsOptionType::kBool, "bool") {
        Ok(r) => r.as_bool(),
        Err(s) => return s,
    };
    if let Some(v) = current_value { *v = *(r.value)(options); }
    if let Some(v) = default_value { *v = r.default_value; }
    OptionStatus::kOk
}

pub fn get_local_option_values_int(
    report_log_options: &HighsLogOptions,
    name: &str,
    options: &HighsOptions,
    current_value: Option<&mut HighsInt>,
    min_value: Option<&mut HighsInt>,
    max_value: Option<&mut HighsInt>,
    default_value: Option<&mut HighsInt>,
) -> OptionStatus {
    let r = match get_record(report_log_options, name, options, HighsOptionType::kInt, "HighsInt") {
        Ok(r) => r.as_int(),
        Err(s) => return s,
    };
    if let Some(v) = current_value { *v = *(r.value)(options); }
    if let Some(v) = min_value { *v = r.lower_bound; }
    if let Some(v) = max_value { *v = r.upper_bound; }
    if let Some(v) = default_value { *v = r.default_value; }
    OptionStatus::kOk
}

pub fn get_local_option_values_double(
    report_log_options: &HighsLogOptions,
    name: &str,
    options: &HighsOptions,
    current_value: Option<&mut f64>,
    min_value: Option<&mut f64>,
    max_value: Option<&mut f64>,
    default_value: Option<&mut f64>,
) -> OptionStatus {
    let r = match get_record(report_log_options, name, options, HighsOptionType::kDouble, "double") {
        Ok(r) => r.as_double(),
        Err(s) => return s,
    };
    if let Some(v) = current_value { *v = *(r.value)(options); }
    if let Some(v) = min_value { *v = r.lower_bound; }
    if let Some(v) = max_value { *v = r.upper_bound; }
    if let Some(v) = default_value { *v = r.default_value; }
    OptionStatus::kOk
}

pub fn get_local_option_values_string(
    report_log_options: &HighsLogOptions,
    name: &str,
    options: &HighsOptions,
    current_value: Option<&mut String>,
    default_value: Option<&mut String>,
) -> OptionStatus {
    let r = match get_record(report_log_options, name, options, HighsOptionType::kString, "string") {
        Ok(r) => r.as_string(),
        Err(s) => return s,
    };
    if let Some(v) = current_value { *v = (r.value)(options).clone(); }
    if let Some(v) = default_value { *v = r.default_value.clone(); }
    OptionStatus::kOk
}

pub fn get_local_option_type(report_log_options: &HighsLogOptions, name: &str, options: &HighsOptions, type_: Option<&mut HighsOptionType>) -> OptionStatus {
    let mut index: HighsInt = 0;
    let status = get_option_index(report_log_options, name, options, &mut index);
    if status != OptionStatus::kOk {
        return status;
    }
    if let Some(t) = type_ {
        *t = options.records[index as usize].type_();
    }
    OptionStatus::kOk
}

pub fn reset_local_options(options: &mut HighsOptions) {
    let records = options.records.clone();
    for record in records.iter() {
        match record {
            OptionRecord::Bool(r) => r.assignvalue(options, r.default_value),
            OptionRecord::Int(r) => r.assignvalue(options, r.default_value),
            OptionRecord::Double(r) => r.assignvalue(options, r.default_value),
            OptionRecord::String(r) => r.assignvalue(options, &r.default_value),
        }
    }
    options.set_log_options();
}

pub fn write_options_to_file(
    file: &mut HighsOutput,
    log_options: &HighsLogOptions,
    options: &HighsOptions,
    report_only_deviations: bool,
    file_type: HighsFileType,
) -> HighsStatus {
    report_options(file, log_options, options, report_only_deviations, file_type);
    HighsStatus::kOk
}

fn out(file: &mut HighsOutput, s: &str) {
    match file {
        HighsOutput::Stdout => {
            let mut o = std::io::stdout().lock();
            let _ = std::io::Write::write_all(&mut o, s.as_bytes());
        }
        HighsOutput::File(f) => {
            let _ = f.write_all(s.as_bytes());
        }
    }
}

pub fn report_options(
    file: &mut HighsOutput,
    log_options: &HighsLogOptions,
    options: &HighsOptions,
    report_only_deviations: bool,
    file_type: HighsFileType,
) {
    let not_md_or_full = file_type != HighsFileType::kMd && file_type != HighsFileType::kFull;
    if file_type == HighsFileType::kMd {
        out(file, "# [List of options](@id option-definitions)\n\n");
    }
    for record in options.records.iter() {
        if not_md_or_full && record.name() == kLogFileString {
            if *(record.as_string().value)(options) == kHighsRunLogFile {
                continue;
            }
        }
        // Only report non-advanced options
        if record.advanced() && !kAdvancedInDocumentation {
            continue;
        }
        report_option(file, log_options, record, options, report_only_deviations, file_type);
    }
}

/// The four C++ `reportOption` overloads.
pub fn report_option(
    file: &mut HighsOutput,
    log_options: &HighsLogOptions,
    record: &OptionRecord,
    options: &HighsOptions,
    report_only_deviations: bool,
    file_type: HighsFileType,
) {
    let g = |v: f64| c_format_g(v, 6);
    let b = |v: bool| highs_bool_to_string(v, 2);
    let mut set_line = |file: &mut HighsOutput, line: String| match file {
        HighsOutput::Stdout => highs_log_user(log_options, HighsLogType::kInfo, &line),
        _ => out(file, &line),
    };
    match record {
        OptionRecord::Bool(o) => {
            let value = *(o.value)(options);
            if report_only_deviations && o.default_value == value {
                return;
            }
            if file_type == HighsFileType::kMd {
                out(file, &format!("## [{}](@id option-{})\n- {}\n- Type: boolean\n- Default: \"{}\"\n\n", highs_insert_md_escapes(&o.name), highs_insert_md_id(&o.name), highs_insert_md_escapes(&o.description), b(o.default_value)));
            } else if file_type == HighsFileType::kFull {
                out(file, &format!("\n# {}\n", o.description));
                out(file, &format!("# [type: bool, advanced: {}, range: {{false, true}}, default: {}]\n", b(o.advanced), b(o.default_value)));
                out(file, &format!("{} = {}\n", o.name, b(value)));
            } else {
                set_line(file, format!("Set option {} to {}\n", o.name, b(value)));
            }
        }
        OptionRecord::Int(o) => {
            let value = *(o.value)(options);
            if report_only_deviations && o.default_value == value {
                return;
            }
            if file_type == HighsFileType::kMd {
                out(file, &format!("## [{}](@id option-{})\n- {}\n- Type: integer\n- Range: {{{}, {}}}\n- Default: {}\n\n", highs_insert_md_escapes(&o.name), highs_insert_md_id(&o.name), highs_insert_md_escapes(&o.description), o.lower_bound, o.upper_bound, o.default_value));
            } else if file_type == HighsFileType::kFull {
                out(file, &format!("\n# {}\n", o.description));
                out(file, &format!("# [type: integer, advanced: {}, range: {{{}, {}}}, default: {}]\n", b(o.advanced), o.lower_bound, o.upper_bound, o.default_value));
                out(file, &format!("{} = {}\n", o.name, value));
            } else {
                set_line(file, format!("Set option {} to {}\n", o.name, value));
            }
        }
        OptionRecord::Double(o) => {
            let value = *(o.value)(options);
            if report_only_deviations && o.default_value == value {
                return;
            }
            if file_type == HighsFileType::kMd {
                out(file, &format!("## [{}](@id option-{})\n- {}\n- Type: double\n- Range: [{}, {}]\n- Default: {}\n\n", highs_insert_md_escapes(&o.name), highs_insert_md_id(&o.name), highs_insert_md_escapes(&o.description), g(o.lower_bound), g(o.upper_bound), g(o.default_value)));
            } else if file_type == HighsFileType::kFull {
                out(file, &format!("\n# {}\n", o.description));
                out(file, &format!("# [type: double, advanced: {}, range: [{}, {}], default: {}]\n", b(o.advanced), g(o.lower_bound), g(o.upper_bound), g(o.default_value)));
                out(file, &format!("{} = {}\n", o.name, g(value)));
            } else {
                set_line(file, format!("Set option {} to {}\n", o.name, g(value)));
            }
        }
        OptionRecord::String(o) => {
            // Don't report options that can only be passed via the command line
            if o.name == kOptionsFileString {
                return;
            }
            let value = (o.value)(options);
            if report_only_deviations && o.default_value == *value {
                return;
            }
            if file_type == HighsFileType::kMd {
                out(file, &format!("## [{}](@id option-{})\n- {}\n- Type: string\n- Default: \"{}\"\n\n", highs_insert_md_escapes(&o.name), highs_insert_md_id(&o.name), highs_insert_md_escapes(&o.description), o.default_value));
            } else if file_type == HighsFileType::kFull {
                out(file, &format!("\n# {}\n", o.description));
                out(file, &format!("# [type: string, advanced: {}, default: \"{}\"]\n", b(o.advanced), o.default_value));
                out(file, &format!("{} = {}\n", o.name, value));
            } else {
                set_line(file, format!("Set option {} to \"{}\"\n", o.name, value));
            }
        }
    }
}

pub fn warn_solver_invalid(options: &HighsOptions, problem_type: &str) {
    highs_log_user(
        &options.log_options,
        HighsLogType::kWarning,
        &format!("Solver \"{}\" is not available for {}. Option \"{}\" ignored\n", options.solver, problem_type, kSolverString),
    );
}

pub fn solver_valid_for_lp(solver: &str) -> bool {
    solver == kHighsChooseString
        || solver == kSimplexString
        || solver == kIpmString
        || solver == kIpxString
        || solver == kHipoString
        || solver == kPdlpString
        || solver == kHiPdlpString
}

pub fn solver_valid_for_mip(solver: &str) -> bool {
    solver == kHighsChooseString
}

pub fn solver_valid_for_qp(solver: &str) -> bool {
    solver == kHighsChooseString || solver == kQpAsmString || solver == kIpmString || solver == kHipoString
}

pub fn use_ipm(solver: &str) -> bool {
    solver == kIpmString || solver == kHipoString || solver == kIpxString
}

pub fn use_pdlp(solver: &str) -> bool {
    solver == kPdlpString || solver == kHiPdlpString
}

pub fn may_require_dual_postsolve(options: &HighsOptions) -> bool {
    if use_pdlp(&options.solver) {
        return true;
    }
    // Presolve runs before solver selection, which may choose IPM
    let may_select_ipm = options.solver == kHighsChooseString
        && crate::util::highs_solver_select::solver_selection_may_choose_ipm(options.solver_select_strategy);
    if use_ipm(&options.solver) || may_select_ipm {
        if options.run_crossover == kHighsOffString {
            return true;
        }
        if options.run_crossover == kHighsChooseString {
            return true;
        }
    }
    false
}

pub fn may_require_basis_postsolve(options: &HighsOptions) -> bool {
    if use_pdlp(&options.solver) {
        return false;
    }
    if use_ipm(&options.solver) && options.run_crossover == kHighsOffString {
        return false;
    }
    true
}
