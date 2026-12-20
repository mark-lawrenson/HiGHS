//! Port of `highs/simplex/HEkk.cpp`, `highs/simplex/HEkk.h`.
//!
//! The struct and its constructor's initial values. The methods follow, in
//! the order of HEkk.cpp; `HighsSimplexStats::initialise`/`report`, which
//! HEkk.cpp defines, are here too.
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsSimplexStats, HotStart};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::h_simplex_nla::{HSimplexNla, NlaSolve};
use crate::simplex::highs_simplex_analysis::HighsSimplexAnalysis;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_struct::*;
use crate::simplex::simplex_timer::*;
use crate::util::h_vector::HVector;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_sparse_matrix::{kDebugReportOff, kHyperPriceDensity};
use crate::util::h_factor_const::*;
use crate::io::highs_io::kHighsLogDevLevelInfo;
use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::lp_data::highs_solution_debug::debug_highs_basis_consistent;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::simplex::h_ekk_dual::HEkkDual;
use crate::simplex::h_ekk_primal::HEkkPrimal;
use crate::simplex::h_simplex_report::report_simplex_phase_iterations;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_utils::{highs_is_infinity, nearest_power_of_two_scale, HighsIndexCollection};

pub struct HEkk {
    // LP-local settings include temporary strategy and debug overrides.
    pub(super) options_: HighsOptions,
    pub analysis_: HighsSimplexAnalysis,

    pub lp_: HighsLp,
    pub lp_name_: String,
    pub status_: HighsSimplexStatus,
    pub info_: HighsSimplexInfo,
    pub model_status_: HighsModelStatus,
    pub basis_: SimplexBasis,
    pub visited_basis_: HighsHashTable<u64>,
    pub random_: HighsRandom,
    pub dual_edge_weight_: Vec<f64>,
    pub scattered_dual_edge_weight_: Vec<f64>,

    // The DSE weights of the last few computations from scratch, with the
    // bytes of their inputs: the MIP solver restores a factor whose weights
    // it did not keep, and computing them again gives the same weights
    pub dual_edge_weight_record_: Vec<DualEdgeWeightRecord>,
    pub dual_edge_weight_inputs_: Vec<u8>,

    pub simplex_in_scaled_space_: bool,
    pub ar_matrix_: HighsSparseMatrix,
    pub scaled_a_matrix_: HighsSparseMatrix,
    pub simplex_nla_: HSimplexNla,

    /// Unused, but retained since a deprecated method refers to it
    pub hot_start_: HotStart,

    pub cost_scale_: f64,
    pub cost_perturbation_base_: f64,
    pub cost_perturbation_max_abs_cost_: f64,
    pub iteration_count_: HighsInt,
    pub dual_simplex_cleanup_level_: HighsInt,
    pub dual_simplex_phase1_cleanup_level_: HighsInt,

    pub previous_iteration_cycling_detected: HighsInt,

    pub solve_bailout_: bool,
    pub called_return_from_solve_: bool,
    pub exit_algorithm_: SimplexAlgorithm,
    pub return_primal_solution_status_: HighsInt,
    pub return_dual_solution_status_: HighsInt,

    // Data to be retained after proving primal infeasibility
    pub proof_index_: Vec<HighsInt>,
    pub proof_value_: Vec<f64>,

    // Data to be retained after computing primal or dual ray
    pub dual_ray_record_: HighsRayRecord,
    pub primal_ray_record_: HighsRayRecord,

    // Data to be retained when dualizing
    pub original_num_col_: HighsInt,
    pub original_num_row_: HighsInt,
    pub original_num_nz_: HighsInt,
    pub original_offset_: f64,
    pub original_col_cost_: Vec<f64>,
    pub original_col_lower_: Vec<f64>,
    pub original_col_upper_: Vec<f64>,
    pub original_row_lower_: Vec<f64>,
    pub original_row_upper_: Vec<f64>,
    // Indices of boxed variables and constraints whose upper bounds are
    // treated as additional constraints
    pub upper_bound_col_: Vec<HighsInt>,
    pub upper_bound_row_: Vec<HighsInt>,

    pub edge_weight_error_: f64,

    pub build_synthetic_tick_: f64,
    pub total_synthetic_tick_: f64,
    /// Synthetic ticks of every INVERT and UPDATE since the iteration count
    /// was zeroed, for simplex_work_limit
    pub cumulative_synthetic_tick_: f64,
    pub debug_solve_call_num_: HighsInt,
    pub debug_basis_id_: HighsInt,
    pub time_report_: bool,
    pub debug_initial_build_synthetic_tick_: HighsInt,
    pub debug_solve_report_: bool,
    pub debug_iteration_report_: bool,
    pub debug_basis_report_: bool,
    pub debug_dual_feasible: bool,
    pub debug_max_relative_dual_steepest_edge_weight_error: f64,
    pub debug_saved: crate::simplex::h_ekk_debug::DebugSaved,

    pub bad_basis_change_: Vec<HighsSimplexBadBasisChangeRecord>,
    pub primal_phase1_dual_: Vec<f64>,

    // Buffers kept between calls to computePrimal() and computeDual()
    pub compute_primal_col_: HVector,
    pub compute_dual_col_: HVector,
    pub compute_dual_row_: HVector,
    pub factor_btran_rhs_: HVector,
    pub factor_ftran_rhs_: HVector,
    pub dual_workspace_: HEkkDualWorkspace,

    pub simplex_stats_: HighsSimplexStats,

    // Column boundaries of the last LP priced by column, and its short
    // columns grouped by length: see price_by_column
    pub price_start_: Vec<HighsInt>,
    pub price_columns_: [Vec<HighsInt>; (K_LONG_COLUMN + 1) as usize],
}

/// The C++ HEkk::kLongColumn
pub const K_LONG_COLUMN: HighsInt = 17;

/// The C++ HEkkDualWorkspace: the vectors of HEkkDual that HEkk keeps
/// between solves, so their storage is reused
#[derive(Clone, Default)]
pub struct HEkkDualWorkspace {
    pub row_ep: HVector,
    pub row_ap: HVector,
    pub col_aq: HVector,
    pub col_BFRT: HVector,
    pub col_DSE: HVector,
}

#[derive(Clone, Default)]
pub struct DualEdgeWeightRecord {
    pub inputs: Vec<u8>,
    pub weight: Vec<f64>,
    pub row_ep_density: f64,
}

impl Default for HEkk {
    /// The C++ constructor's member initialisers.
    fn default() -> Self {
        HEkk {
            options_: HighsOptions::default(),
            analysis_: HighsSimplexAnalysis::default(),
            lp_: HighsLp::default(),
            lp_name_: String::new(),
            status_: HighsSimplexStatus::default(),
            info_: HighsSimplexInfo::default(),
            model_status_: HighsModelStatus::kNotset,
            basis_: SimplexBasis::default(),
            visited_basis_: HighsHashTable::default(),
            random_: HighsRandom::default(),
            dual_edge_weight_: Vec::new(),
            scattered_dual_edge_weight_: Vec::new(),
            dual_edge_weight_record_: Vec::new(),
            dual_edge_weight_inputs_: Vec::new(),
            simplex_in_scaled_space_: false,
            ar_matrix_: HighsSparseMatrix::default(),
            scaled_a_matrix_: HighsSparseMatrix::default(),
            simplex_nla_: HSimplexNla::default(),
            hot_start_: HotStart::default(),
            cost_scale_: 1.0,
            cost_perturbation_base_: 0.0,
            cost_perturbation_max_abs_cost_: 0.0,
            iteration_count_: 0,
            dual_simplex_cleanup_level_: 0,
            dual_simplex_phase1_cleanup_level_: 0,
            previous_iteration_cycling_detected: -kHighsIInf,
            solve_bailout_: false,
            called_return_from_solve_: false,
            exit_algorithm_: SimplexAlgorithm::kNone,
            return_primal_solution_status_: 0,
            return_dual_solution_status_: 0,
            proof_index_: Vec::new(),
            proof_value_: Vec::new(),
            dual_ray_record_: HighsRayRecord::default(),
            primal_ray_record_: HighsRayRecord::default(),
            original_num_col_: 0,
            original_num_row_: 0,
            original_num_nz_: 0,
            original_offset_: 0.0,
            original_col_cost_: Vec::new(),
            original_col_lower_: Vec::new(),
            original_col_upper_: Vec::new(),
            original_row_lower_: Vec::new(),
            original_row_upper_: Vec::new(),
            upper_bound_col_: Vec::new(),
            upper_bound_row_: Vec::new(),
            edge_weight_error_: 0.0,
            build_synthetic_tick_: 0.0,
            total_synthetic_tick_: 0.0,
            cumulative_synthetic_tick_: 0.0,
            debug_solve_call_num_: 0,
            debug_basis_id_: 0,
            time_report_: false,
            debug_initial_build_synthetic_tick_: 0,
            debug_solve_report_: false,
            debug_iteration_report_: false,
            debug_basis_report_: false,
            debug_dual_feasible: false,
            debug_max_relative_dual_steepest_edge_weight_error: 0.0,
            debug_saved: Default::default(),
            bad_basis_change_: Vec::new(),
            primal_phase1_dual_: Vec::new(),
            compute_primal_col_: HVector::default(),
            compute_dual_col_: HVector::default(),
            compute_dual_row_: HVector::default(),
            factor_btran_rhs_: HVector::default(),
            factor_ftran_rhs_: HVector::default(),
            dual_workspace_: HEkkDualWorkspace::default(),
            simplex_stats_: HighsSimplexStats::default(),
            price_start_: Vec::new(),
            price_columns_: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl HEkk {
    #[inline]
    pub fn options(&self) -> &HighsOptions {
        &self.options_
    }

    pub fn get_simplex_basis(&self) -> &SimplexBasis {
        &self.basis_
    }

    pub fn get_simplex_stats(&self) -> &HighsSimplexStats {
        &self.simplex_stats_
    }

    pub fn initialise_simplex_stats(&mut self) {
        self.simplex_stats_.initialise(self.iteration_count_);
    }

    pub fn report_simplex_stats(&self, file: &mut dyn std::io::Write, message: &str) {
        self.simplex_stats_.report(file, message);
    }
}

impl HighsSimplexStats {
    pub fn report(&self, file: &mut dyn std::io::Write, message: &str) {
        let _ = write!(
            file,
            "\nSimplex stats: {}\n   valid                      = {}\n   iteration_count            = {}\n   num_invert                 = {}\n   last_invert_num_el         = {}\n   last_factored_basis_num_el = {}\n   col_aq_density             = {}\n   row_ep_density             = {}\n   row_ap_density             = {}\n   row_DSE_density            = {}\n",
            message,
            self.valid as i32,
            self.iteration_count,
            self.num_invert,
            self.last_invert_num_el,
            self.last_factored_basis_num_el,
            self.col_aq_density,
            self.row_ep_density,
            self.row_ap_density,
            self.row_DSE_density
        );
    }

    pub fn initialise(&mut self, iteration_count_: HighsInt) {
        self.valid = false;
        self.iteration_count = -iteration_count_;
        self.num_invert = 0;
        self.last_invert_num_el = 0;
        self.last_factored_basis_num_el = 0;
        self.col_aq_density = 0.0;
        self.row_ep_density = 0.0;
        self.row_ap_density = 0.0;
        self.row_DSE_density = 0.0;
    }
}

impl HEkk {
    pub fn compute_simplex_primal_infeasible(&mut self) {
        // Computes num/max/sum of primal infeasibilities according to the
        // simplex bounds. This is used to determine optimality in dual
        // phase 1 and dual phase 2, albeit using different bounds in
        // workLower/Upper.
        self.analysis_.simplex_timer_start(ComputePrIfsClock);
        let scaled_primal_feasibility_tolerance = self.options().primal_feasibility_tolerance;
        let mut num_primal_infeasibility: HighsInt = 0;
        let mut max_primal_infeasibility: f64 = 0.0;
        let mut sum_primal_infeasibility: f64 = 0.0;
        let info = &self.info_;
        let mut tally = |value: f64, lower: f64, upper: f64| {
            // @primal_infeasibility calculation
            let mut primal_infeasibility = 0.0;
            if value < lower - scaled_primal_feasibility_tolerance {
                primal_infeasibility = lower - value;
            } else if value > upper + scaled_primal_feasibility_tolerance {
                primal_infeasibility = value - upper;
            }
            if primal_infeasibility > 0.0 {
                if primal_infeasibility > scaled_primal_feasibility_tolerance {
                    num_primal_infeasibility += 1;
                }
                max_primal_infeasibility = f64_max(primal_infeasibility, max_primal_infeasibility);
                sum_primal_infeasibility += primal_infeasibility;
            }
        };
        for i in 0..(self.lp_.num_col_ + self.lp_.num_row_) as usize {
            if self.basis_.nonbasicFlag_[i] != 0 {
                // Nonbasic column
                tally(info.workValue_[i], info.workLower_[i], info.workUpper_[i]);
            }
        }
        for i in 0..self.lp_.num_row_ as usize {
            // Basic variable
            tally(info.baseValue_[i], info.baseLower_[i], info.baseUpper_[i]);
        }
        self.info_.num_primal_infeasibilities = num_primal_infeasibility;
        self.info_.max_primal_infeasibility = max_primal_infeasibility;
        self.info_.sum_primal_infeasibilities = sum_primal_infeasibility;
        self.analysis_.simplex_timer_stop(ComputePrIfsClock);
    }
}

/// std::max(a, b) for doubles: returns a unless a < b.
#[inline]
pub(crate) fn f64_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// std::min(a, b) for doubles: returns a unless b < a.
#[inline]
pub(crate) fn f64_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

// HEkk.cpp, from clear() to getHighsBasis(). C++ asserts are debug_assert!,
// since the oracle is a Release build.
impl HEkk {
    pub fn clear(&mut self) {
        // Clears Ekk entirely. Clears all associated pointers, data scalars
        // and vectors, and the status values.
        self.clear_ekk_lp();
        self.clear_ekk_dualize();
        self.clear_ekk_data();
        self.clear_ekk_dual_edge_weight_data();
        self.basis_.clear();
        self.simplex_nla_.clear();
        self.clear_ekk_all_status();
        self.clear_ray_records();
    }

    pub fn clear_ekk_all_status(&mut self) {
        self.status_.initialised_for_new_lp = false;
        self.status_.initialised_for_solve = false;
        self.clear_nla_status();
        self.clear_ekk_data_status();
    }

    pub fn clear_ekk_data_status(&mut self) {
        let status = &mut self.status_;
        status.has_ar_matrix = false;
        status.has_dual_steepest_edge_weights = false;
        status.has_fresh_rebuild = false;
        status.has_dual_objective_value = false;
        status.has_primal_objective_value = false;
    }

    pub fn clear_nla_status(&mut self) {
        self.status_.has_basis = false;
        self.status_.has_nla = false;
        self.clear_nla_invert_status();
    }

    pub fn clear_nla_invert_status(&mut self) {
        self.status_.has_invert = false;
        self.status_.has_fresh_invert = false;
    }

    pub fn clear_ray_records(&mut self) {
        self.dual_ray_record_.clear();
        self.primal_ray_record_.clear();
    }

    pub fn clear_ekk_lp(&mut self) {
        self.lp_.clear();
        self.lp_name_ = String::new();
    }

    pub fn clear_ekk_dualize(&mut self) {
        self.original_col_cost_.clear();
        self.original_col_lower_.clear();
        self.original_col_upper_.clear();
        self.original_row_lower_.clear();
        self.original_row_upper_.clear();
        self.upper_bound_col_.clear();
        self.upper_bound_row_.clear();
    }

    pub fn clear_ekk_dual_edge_weight_data(&mut self) {
        self.dual_edge_weight_.clear();
        self.scattered_dual_edge_weight_.clear();
    }

    pub fn clear_ekk_data(&mut self) {
        self.clear_ekk_data_info();
        self.model_status_ = HighsModelStatus::kNotset;

        self.simplex_in_scaled_space_ = false;
        self.ar_matrix_.clear();
        self.scaled_a_matrix_.clear();
        self.price_start_.clear();
        for group in self.price_columns_.iter_mut() {
            group.clear();
        }

        self.cost_scale_ = 1.0;
        self.iteration_count_ = 0;
        self.dual_simplex_cleanup_level_ = 0;
        self.dual_simplex_phase1_cleanup_level_ = 0;

        self.previous_iteration_cycling_detected = -kHighsIInf;

        self.solve_bailout_ = false;
        self.called_return_from_solve_ = false;
        self.exit_algorithm_ = SimplexAlgorithm::kNone;
        self.return_primal_solution_status_ = 0;
        self.return_dual_solution_status_ = 0;

        self.proof_index_.clear();
        self.proof_value_.clear();

        self.clear_ray_records();

        self.build_synthetic_tick_ = 0.0;
        self.total_synthetic_tick_ = 0.0;
        self.cumulative_synthetic_tick_ = 0.0;

        self.debug_solve_call_num_ = 0;
        self.debug_basis_id_ = 0;
        self.time_report_ = false;
        self.debug_initial_build_synthetic_tick_ = 0;
        self.debug_solve_report_ = false;
        self.debug_iteration_report_ = false;
        self.debug_basis_report_ = false;
        self.debug_dual_feasible = false;
        self.debug_max_relative_dual_steepest_edge_weight_error = 0.0;

        self.clear_bad_basis_change(BadBasisChangeReason::kAll);

        self.primal_phase1_dual_.clear();
    }

    pub fn clear_ekk_data_info(&mut self) {
        let info = &mut self.info_;
        info.workCost_.clear();
        info.workDual_.clear();
        info.workShift_.clear();
        info.workLower_.clear();
        info.workUpper_.clear();
        info.workRange_.clear();
        info.workValue_.clear();
        info.workLowerShift_.clear();
        info.workUpperShift_.clear();
        info.baseLower_.clear();
        info.baseUpper_.clear();
        info.baseValue_.clear();
        info.numTotRandomValue_.clear();
        info.numTotPermutation_.clear();
        info.numColPermutation_.clear();
        info.devex_index_.clear();
        info.pivot_.clear();
        info.index_chosen_.clear();
        info.phase1_backtracking_test_done = Default::default();
        info.phase2_backtracking_test_done = Default::default();
        info.backtracking_ = false;
        info.valid_backtracking_basis_ = false;
        info.backtracking_basis_.clear();
        info.backtracking_basis_costs_shifted_ = Default::default();
        info.backtracking_basis_costs_perturbed_ = Default::default();
        info.backtracking_basis_bounds_shifted_ = Default::default();
        info.backtracking_basis_bounds_perturbed_ = Default::default();
        info.backtracking_basis_workShift_.clear();
        info.backtracking_basis_workLowerShift_.clear();
        info.backtracking_basis_workUpperShift_.clear();
        info.backtracking_basis_edge_weight_.clear();
        info.simplex_strategy = 0;
        info.dual_edge_weight_strategy = 0;
        info.primal_edge_weight_strategy = 0;
        info.price_strategy = 0;
        info.dual_simplex_cost_perturbation_multiplier = 1.0;
        info.primal_simplex_phase1_cost_perturbation_multiplier = 1.0;
        info.primal_simplex_bound_perturbation_multiplier = 1.0;
        info.allow_dual_steepest_edge_to_devex_switch = false;
        info.dual_steepest_edge_weight_log_error_threshold = 0.0;
        info.run_quiet = false;
        info.store_squared_primal_infeasibility = false;
        info.report_simplex_inner_clock = false;
        info.report_simplex_outer_clock = false;
        info.report_simplex_phases_clock = false;
        info.report_HFactor_clock = false;
        info.analyse_lp = false;
        info.analyse_iterations = false;
        info.analyse_invert_form = false;

        info.allow_cost_shifting = true;
        info.allow_cost_perturbation = true;
        info.allow_bound_perturbation = true;
        info.costs_shifted = false;
        info.costs_perturbed = false;
        info.bounds_shifted = false;
        info.bounds_perturbed = false;

        info.num_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
        info.max_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
        info.sum_primal_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        info.num_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
        info.max_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
        info.sum_dual_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        info.dual_phase1_iteration_count = 0;
        info.dual_phase2_iteration_count = 0;
        info.primal_phase1_iteration_count = 0;
        info.primal_phase2_iteration_count = 0;
        info.primal_bound_swap = 0;
        info.min_concurrency = 1;
        info.num_concurrency = 1;
        info.max_concurrency = kSimplexConcurrencyLimit;
        info.multi_iteration = 0;
        info.update_count = 0;
        info.dual_objective_value = 0.0;
        info.primal_objective_value = 0.0;
        info.updated_dual_objective_value = 0.0;
        info.updated_primal_objective_value = 0.0;
        info.num_basic_logicals = 0;
        info.last_callback_iteration_count = -1;
    }

    pub fn clear_ekk_control_info(&mut self) {
        let info = &mut self.info_;
        info.control_iteration_count0 = 0;
        info.col_aq_density = 0.0;
        info.row_ep_density = 0.0;
        info.row_ap_density = 0.0;
        info.row_DSE_density = 0.0;
        info.col_steepest_edge_density = 0.0;
        info.col_basic_feasibility_change_density = 0.0;
        info.row_basic_feasibility_change_density = 0.0;
        info.col_BFRT_density = 0.0;
        info.primal_col_density = 0.0;
        info.dual_col_density = 0.0;
        info.costly_DSE_frequency = 0.0;
        info.num_costly_DSE_iteration = 0;
        info.costly_DSE_measure = 0.0;
        info.average_log_low_DSE_weight_error = 0.0;
        info.average_log_high_DSE_weight_error = 0.0;
    }

    pub fn clear_ekk_nla_info(&mut self) {
        self.info_.factor_pivot_threshold = 0.0;
        self.info_.update_limit = 0;
    }

    pub fn invalidate(&mut self) {
        self.status_.initialised_for_new_lp = false;
        debug_assert!(!self.status_.is_dualized);
        debug_assert!(!self.status_.is_permuted);
        self.status_.initialised_for_solve = false;
        self.invalidate_basis_matrix();
        self.simplex_stats_.initialise(0);
    }

    pub fn invalidate_basis_matrix(&mut self) {
        self.status_.has_nla = false;
        self.invalidate_basis();
    }

    pub fn invalidate_basis(&mut self) {
        self.status_.has_basis = false;
        self.invalidate_basis_artifacts();
    }

    pub fn invalidate_basis_artifacts(&mut self) {
        self.status_.has_ar_matrix = false;
        self.status_.has_dual_steepest_edge_weights = false;
        self.status_.has_invert = false;
        self.status_.has_fresh_invert = false;
        self.status_.has_fresh_rebuild = false;
        self.status_.has_dual_objective_value = false;
        self.status_.has_primal_objective_value = false;
        self.clear_ray_records();
    }

    pub fn update_status(&mut self, action: LpAction) {
        debug_assert!(!self.status_.is_dualized);
        debug_assert!(!self.status_.is_permuted);
        match action {
            LpAction::kScale => self.invalidate_basis_matrix(),
            LpAction::kNewCosts | LpAction::kNewBounds => {
                self.status_.has_fresh_rebuild = false;
                self.status_.has_dual_objective_value = false;
                self.status_.has_primal_objective_value = false;
            }
            LpAction::kNewBasis => self.invalidate_basis(),
            LpAction::kNewCols => self.clear(),
            LpAction::kNewRows => {
                if kExtendInvertWhenAddingRows {
                    self.clear_ekk_data();
                } else {
                    self.clear();
                }
            }
            LpAction::kDelCols | LpAction::kDelNonbasicCols | LpAction::kDelRows => self.clear(),
            LpAction::kDelRowsBasisOk => debug_assert!(1 == 0),
            LpAction::kScaledCol | LpAction::kScaledRow => self.invalidate_basis_matrix(),
            LpAction::kBacktracking => {
                self.status_.has_ar_matrix = false;
                self.status_.has_fresh_rebuild = false;
                self.status_.has_dual_objective_value = false;
                self.status_.has_primal_objective_value = false;
            }
        }
    }


    pub(super) fn nla(&self) -> NlaSolve<'_> {
        self.simplex_nla_.solve(&self.lp_, &self.basis_.basicIndex_)
    }

    pub fn set_nla_refactor_info(&mut self) {
        self.simplex_nla_.factor_.refactor_info_ = self.hot_start_.refactor_info.clone();
        self.simplex_nla_.factor_.refactor_info_.use_ = true;
    }



    pub fn move_lp(
        &mut self,
        incumbent_lp: &mut HighsLp,
        options: &HighsOptions,
        timer: &HighsTimer,
    ) {
        // Move the incumbent LP to EKK
        self.lp_ = incumbent_lp.take_moved();
        incumbent_lp.is_moved_ = true;
        self.status_.has_ar_matrix = false;
        self.simplex_in_scaled_space_ = self.lp_.is_scaled_;
        self.options_.clone_from(options);
        // The run clock stays running throughout simplex. Keep its original
        // start and accumulated time so LP changes never reset the limit.
        let run = &mut self.analysis_.timer_;
        run.clock_start[0] = timer.clock_start[0];
        run.clock_time[0] = timer.clock_time[0];
        run.printf_flag = timer.printf_flag;
        self.initialise_ekk();
    }

    /// Either the constraint matrix or a scaled copy (a member of HEkk),
    /// the latter if the LP has scaling factors but is unscaled.
    fn factor_matrix<'a>(lp: &'a HighsLp, scaled: &'a HighsSparseMatrix) -> &'a HighsSparseMatrix {
        if lp.scale_.has_scaling && !lp.is_scaled_ { scaled } else { &lp.a_matrix_ }
    }

    pub fn dualize(&mut self) -> HighsStatus {
        debug_assert!(self.lp_.a_matrix_.is_colwise());
        self.original_num_col_ = self.lp_.num_col_;
        self.original_num_row_ = self.lp_.num_row_;
        self.original_num_nz_ = self.lp_.num_nz();
        self.original_offset_ = self.lp_.offset_;
        self.original_col_cost_ = self.lp_.col_cost_.clone();
        self.original_col_lower_ = self.lp_.col_lower_.clone();
        self.original_col_upper_ = self.lp_.col_upper_.clone();
        self.original_row_lower_ = self.lp_.row_lower_.clone();
        self.original_row_upper_ = self.lp_.row_upper_.clone();
        let original_num_col = self.original_num_col_;
        let original_num_row = self.original_num_row_;
        let lp = &mut self.lp_;
        lp.col_cost_.reserve(original_num_row as usize);
        lp.col_lower_.reserve(original_num_row as usize);
        lp.col_upper_.reserve(original_num_row as usize);
        lp.row_lower_.reserve(original_num_col as usize);
        lp.row_upper_.reserve(original_num_col as usize);
        lp.col_cost_.clear();
        lp.col_lower_.clear();
        lp.col_upper_.clear();
        lp.row_lower_.clear();
        lp.row_upper_.clear();
        let mut dual_matrix = lp.a_matrix_.clone();
        dual_matrix.num_row_ = original_num_col;
        dual_matrix.num_col_ = original_num_row;
        dual_matrix.format_ = MatrixFormat::kRowwise;
        let mut primal_bound_value: Vec<f64> = Vec::new();
        let mut primal_bound_index: Vec<HighsInt> = Vec::new();
        let inf = kHighsInf;
        for i_col in 0..original_num_col as usize {
            let cost = self.original_col_cost_[i_col];
            let lower = self.original_col_lower_[i_col];
            let upper = self.original_col_upper_[i_col];
            let primal_bound;
            let row_lower;
            let row_upper;
            if lower == upper {
                primal_bound = lower;
                row_lower = -inf;
                row_upper = inf;
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    primal_bound = lower;
                    row_lower = -inf;
                    row_upper = cost;
                    self.upper_bound_col_.push(i_col as HighsInt);
                } else {
                    primal_bound = lower;
                    row_lower = -inf;
                    row_upper = cost;
                }
            } else if !highs_is_infinity(upper) {
                primal_bound = upper;
                row_lower = cost;
                row_upper = inf;
            } else {
                primal_bound = 0.0;
                row_lower = cost;
                row_upper = cost;
            }
            debug_assert!(row_lower < inf);
            debug_assert!(row_upper > -inf);
            debug_assert!(primal_bound < inf);
            lp.row_lower_.push(row_lower);
            lp.row_upper_.push(row_upper);
            if primal_bound != 0.0 {
                primal_bound_value.push(primal_bound);
                primal_bound_index.push(i_col as HighsInt);
            }
        }
        for i_row in 0..original_num_row as usize {
            let lower = self.original_row_lower_[i_row];
            let upper = self.original_row_upper_[i_row];
            let col_cost;
            let col_lower;
            let col_upper;
            if lower == upper {
                col_cost = lower;
                col_lower = -inf;
                col_upper = inf;
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    col_cost = lower;
                    col_lower = 0.0;
                    col_upper = inf;
                    self.upper_bound_row_.push(i_row as HighsInt);
                } else {
                    col_cost = lower;
                    col_lower = 0.0;
                    col_upper = inf;
                }
            } else if !highs_is_infinity(upper) {
                col_cost = upper;
                col_lower = -inf;
                col_upper = 0.0;
            } else {
                col_cost = 0.0;
                col_lower = 0.0;
                col_upper = 0.0;
            }
            debug_assert!(col_lower < inf);
            debug_assert!(col_upper > -inf);
            debug_assert!(col_cost < inf);
            lp.col_cost_.push(col_cost);
            lp.col_lower_.push(col_lower);
            lp.col_upper_.push(col_upper);
        }
        let start = lp.a_matrix_.start_.clone();
        let index = lp.a_matrix_.index_.clone();
        let value = lp.a_matrix_.value_.clone();
        let mut extra_columns = HighsSparseMatrix::default();
        extra_columns.ensure_colwise();
        extra_columns.num_row_ = original_num_col;
        let num_upper_bound_col = self.upper_bound_col_.len() as HighsInt;
        let num_upper_bound_row = self.upper_bound_row_.len() as HighsInt;
        let one = [1.0f64];
        for i_x in 0..num_upper_bound_col as usize {
            let i_col = self.upper_bound_col_[i_x];
            let upper = self.original_col_upper_[i_col as usize];
            extra_columns.add_vec(1, &[i_col], &one, 1.0);
            lp.col_cost_.push(upper);
            lp.col_lower_.push(-inf);
            lp.col_upper_.push(0.0);
        }
        if num_upper_bound_row != 0 {
            let dummy_row = num_upper_bound_row;
            let mut indirection: Vec<HighsInt> = vec![dummy_row; original_num_row as usize];
            let mut count: Vec<HighsInt> = vec![0; (num_upper_bound_row + 1) as usize];
            let mut extra_i_row: HighsInt = 0;
            for i_x in 0..num_upper_bound_row as usize {
                let i_row = self.upper_bound_row_[i_x] as usize;
                indirection[i_row] = extra_i_row;
                extra_i_row += 1;
                let upper = self.original_row_upper_[i_row];
                lp.col_cost_.push(upper);
                lp.col_lower_.push(-inf);
                lp.col_upper_.push(0.0);
            }
            for i_el in 0..self.original_num_nz_ as usize {
                count[indirection[index[i_el] as usize] as usize] += 1;
            }
            let nubc = num_upper_bound_col as usize;
            extra_columns.start_.resize(nubc + num_upper_bound_row as usize + 1, 0);
            for i_row in 0..num_upper_bound_row as usize {
                extra_columns.start_[nubc + i_row + 1] = extra_columns.start_[nubc + i_row] + count[i_row];
                count[i_row] = extra_columns.start_[nubc + i_row];
            }
            let extra_columns_num_nz = extra_columns.start_[nubc + num_upper_bound_row as usize];
            extra_columns.index_.resize(extra_columns_num_nz as usize, 0);
            extra_columns.value_.resize(extra_columns_num_nz as usize, 0.0);
            for i_col in 0..original_num_col as usize {
                for i_el in start[i_col] as usize..start[i_col + 1] as usize {
                    let i_row = indirection[index[i_el] as usize];
                    if i_row < num_upper_bound_row {
                        let e = count[i_row as usize] as usize;
                        debug_assert!((e as HighsInt) < extra_columns_num_nz);
                        extra_columns.index_[e] = i_col as HighsInt;
                        extra_columns.value_[e] = value[i_el];
                        count[i_row as usize] += 1;
                    }
                }
            }
            extra_columns.num_col_ += num_upper_bound_row;
        }
        // Incorporate the cost shift by subtracting A*primal_bound from the
        // cost vector; compute the objective offset
        let mut delta_offset = 0.0;
        for i_x in 0..primal_bound_index.len() {
            let i_col = primal_bound_index[i_x] as usize;
            let multiplier = primal_bound_value[i_x];
            delta_offset += multiplier * self.original_col_cost_[i_col];
            for i_el in start[i_col] as usize..start[i_col + 1] as usize {
                lp.col_cost_[index[i_el] as usize] -= multiplier * value[i_el];
            }
        }
        if extra_columns.num_col_ != 0 {
            let mut primal_bound = vec![0.0f64; original_num_col as usize];
            for i_x in 0..primal_bound_index.len() {
                primal_bound[primal_bound_index[i_x] as usize] = primal_bound_value[i_x];
            }
            for i_col in 0..extra_columns.num_col_ as usize {
                let mut cost = lp.col_cost_[original_num_row as usize + i_col];
                for i_el in extra_columns.start_[i_col] as usize..extra_columns.start_[i_col + 1] as usize {
                    cost -= primal_bound[extra_columns.index_[i_el] as usize] * extra_columns.value_[i_el];
                }
                lp.col_cost_[original_num_row as usize + i_col] = cost;
            }
        }
        lp.offset_ += delta_offset;
        lp.a_matrix_ = dual_matrix.get_colwise();
        debug_assert!(lp.a_matrix_.is_colwise());
        lp.a_matrix_.add_cols(&extra_columns, None);

        let dual_num_col = original_num_row + num_upper_bound_col + num_upper_bound_row;
        let dual_num_row = original_num_col;
        debug_assert!(dual_num_col as usize == lp.col_cost_.len());
        debug_assert!(lp.a_matrix_.num_col_ == dual_num_col);
        // ignore_scaling is true: scale factors are not flipped
        lp.sense_ = if lp.sense_ == ObjSense::kMinimize { ObjSense::kMaximize } else { ObjSense::kMinimize };
        lp.num_col_ = dual_num_col;
        lp.num_row_ = dual_num_row;
        self.status_.is_dualized = true;
        self.status_.has_basis = false;
        self.status_.has_ar_matrix = false;
        self.status_.has_nla = false;
        let log_options = &self.options().log_options;
        highs_log_user(log_options, HighsLogType::kInfo, &format!("Solving dual LP with {} columns", dual_num_col));
        if num_upper_bound_col + num_upper_bound_row != 0 {
            highs_log_user(log_options, HighsLogType::kInfo, &format!(" [{} extra from", dual_num_col - original_num_row));
            if num_upper_bound_col != 0 {
                highs_log_user(log_options, HighsLogType::kInfo, &format!(" {} boxed variable(s)", num_upper_bound_col));
            }
            if num_upper_bound_col != 0 && num_upper_bound_row != 0 {
                highs_log_user(log_options, HighsLogType::kInfo, " and");
            }
            if num_upper_bound_row != 0 {
                highs_log_user(log_options, HighsLogType::kInfo, &format!(" {} boxed constraint(s)", num_upper_bound_row));
            }
            highs_log_user(log_options, HighsLogType::kInfo, "]");
        }
        highs_log_user(log_options, HighsLogType::kInfo, &format!(" and {} rows\n", dual_num_row));
        HighsStatus::kOk
    }

    pub fn undualize(&mut self, callback: &mut HighsCallback) -> HighsStatus {
        if !self.status_.is_dualized {
            return HighsStatus::kOk;
        }
        let dual_num_col = self.lp_.num_col_;
        let original_num_col = self.original_num_col_;
        let original_num_row = self.original_num_row_;
        let primal_num_tot = (original_num_col + original_num_row) as usize;
        let dual_nonbasic_flag = self.basis_.nonbasicFlag_.clone();
        self.basis_.nonbasicFlag_ = vec![kIllegalFlagValue; primal_num_tot];
        self.basis_.nonbasicMove_ = vec![kIllegalMoveValue; primal_num_tot];
        self.basis_.basicIndex_.clear();
        let mut upper_bound_col = original_num_row;
        for i_col in 0..original_num_col {
            let lower = self.original_col_lower_[i_col as usize];
            let upper = self.original_col_upper_[i_col as usize];
            let mut move_ = kIllegalMoveValue;
            let mut dual_variable = dual_num_col + i_col;
            let mut dual_basic = dual_nonbasic_flag[dual_variable as usize] == kNonbasicFlagFalse;
            if lower == upper {
                if dual_basic {
                    move_ = kNonbasicMoveZe;
                }
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    if dual_basic {
                        move_ = kNonbasicMoveUp;
                    } else {
                        dual_variable = upper_bound_col;
                        dual_basic = dual_nonbasic_flag[dual_variable as usize] == kNonbasicFlagFalse;
                        if dual_basic {
                            move_ = kNonbasicMoveDn;
                        }
                    }
                    upper_bound_col += 1;
                } else if dual_basic {
                    move_ = kNonbasicMoveUp;
                }
            } else if !highs_is_infinity(upper) {
                if dual_basic {
                    move_ = kNonbasicMoveDn;
                }
            } else if dual_basic {
                debug_assert!(4 == 0);
                move_ = kNonbasicMoveZe;
            }
            let i = i_col as usize;
            if dual_basic {
                debug_assert!(move_ != kIllegalMoveValue);
                self.basis_.nonbasicFlag_[i] = kNonbasicFlagTrue;
                self.basis_.nonbasicMove_[i] = move_;
            } else {
                self.basis_.basicIndex_.push(i_col);
                self.basis_.nonbasicFlag_[i] = kNonbasicFlagFalse;
                self.basis_.nonbasicMove_[i] = 0;
            }
        }
        for i_row in 0..original_num_row {
            let lower = self.original_row_lower_[i_row as usize];
            let upper = self.original_row_upper_[i_row as usize];
            let mut move_ = kIllegalMoveValue;
            let mut dual_variable = i_row;
            let mut dual_basic = dual_nonbasic_flag[dual_variable as usize] == kNonbasicFlagFalse;
            if lower == upper {
                if dual_basic {
                    move_ = kNonbasicMoveZe;
                }
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    if dual_basic {
                        move_ = kNonbasicMoveDn;
                    } else {
                        dual_variable = upper_bound_col;
                        dual_basic = dual_nonbasic_flag[dual_variable as usize] == kNonbasicFlagFalse;
                        if dual_basic {
                            move_ = kNonbasicMoveUp;
                        }
                    }
                    upper_bound_col += 1;
                } else if dual_basic {
                    move_ = kNonbasicMoveDn;
                }
            } else if !highs_is_infinity(upper) {
                if dual_basic {
                    move_ = kNonbasicMoveUp;
                }
            } else if dual_basic {
                debug_assert!(14 == 0);
                move_ = kNonbasicMoveZe;
            }
            let i = (original_num_col + i_row) as usize;
            if dual_basic {
                debug_assert!(move_ != kIllegalMoveValue);
                self.basis_.nonbasicFlag_[i] = kNonbasicFlagTrue;
                self.basis_.nonbasicMove_[i] = move_;
            } else {
                self.basis_.basicIndex_.push(original_num_col + i_row);
                self.basis_.nonbasicFlag_[i] = kNonbasicFlagFalse;
                self.basis_.nonbasicMove_[i] = 0;
            }
        }
        let lp = &mut self.lp_;
        lp.sense_ = if lp.sense_ == ObjSense::kMinimize { ObjSense::kMaximize } else { ObjSense::kMinimize };
        lp.num_col_ = original_num_col;
        lp.num_row_ = original_num_row;
        lp.offset_ = self.original_offset_;
        lp.col_cost_ = self.original_col_cost_.clone();
        lp.col_lower_ = self.original_col_lower_.clone();
        lp.col_upper_ = self.original_col_upper_.clone();
        lp.row_lower_ = self.original_row_lower_.clone();
        lp.row_upper_ = self.original_row_upper_.clone();
        let nnz = self.original_num_nz_ as usize;
        let mut primal_matrix = HighsSparseMatrix::default();
        primal_matrix.start_ = lp.a_matrix_.start_[..original_num_row as usize + 1].to_vec();
        primal_matrix.index_ = lp.a_matrix_.index_[..nnz].to_vec();
        primal_matrix.value_ = lp.a_matrix_.value_[..nnz].to_vec();
        primal_matrix.num_col_ = original_num_col;
        primal_matrix.num_row_ = original_num_row;
        primal_matrix.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_ = primal_matrix.get_colwise();
        debug_assert!(lp.a_matrix_.is_colwise());
        debug_assert!(lp.num_nz() == self.original_num_nz_);
        let num_basic_variables = self.basis_.basicIndex_.len() as HighsInt;
        let num_basic_variables_ok = num_basic_variables == original_num_row;
        if !num_basic_variables_ok {
            print!("HEkk::undualize: Have {} basic variables, not {}\n", num_basic_variables, original_num_row);
        }
        debug_assert!(num_basic_variables_ok);

        self.clear_ekk_dualize();
        self.status_.is_dualized = false;
        self.status_.has_basis = true;
        self.status_.has_ar_matrix = false;
        self.status_.has_nla = false;
        self.status_.has_invert = false;
        let mut primal_solve_iteration_count = -self.iteration_count_;
        let return_status = self.solve(callback, false);
        primal_solve_iteration_count += self.iteration_count_;
        highs_log_user(
            &self.options().log_options,
            HighsLogType::kInfo,
            &format!(
                "Solving the primal LP ({}) using the optimal basis of its dual required {} simplex iterations\n",
                self.lp_.model_name_, primal_solve_iteration_count
            ),
        );
        return_status
    }

    pub fn permute(&mut self) -> HighsStatus {
        debug_assert!(1 == 0);
        HighsStatus::kError
    }

    pub fn unpermute(&mut self) -> HighsStatus {
        if !self.status_.is_permuted {
            return HighsStatus::kOk;
        }
        debug_assert!(1 == 0);
        HighsStatus::kError
    }

    /// setBasis(): a logical basis
    pub fn set_basis(&mut self) -> HighsStatus {
        let num_col = self.lp_.num_col_;
        let num_row = self.lp_.num_row_;
        self.basis_.setup(num_col, num_row);
        self.basis_.debug_origin_name = "HEkk::setBasis - logical".to_string();
        for i_col in 0..num_col as usize {
            self.basis_.nonbasicFlag_[i_col] = kNonbasicFlagTrue;
            let lower = self.lp_.col_lower_[i_col];
            let upper = self.lp_.col_upper_[i_col];
            let move_;
            if lower == upper {
                move_ = kNonbasicMoveZe;
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    // Boxed: set to the bound closer to zero
                    move_ = if lower.abs() < upper.abs() { kNonbasicMoveUp } else { kNonbasicMoveDn };
                } else {
                    move_ = kNonbasicMoveUp;
                }
            } else if !highs_is_infinity(upper) {
                move_ = kNonbasicMoveDn;
            } else {
                move_ = kNonbasicMoveZe;
            }
            self.basis_.nonbasicMove_[i_col] = move_;
        }
        for i_row in 0..num_row {
            let i_var = num_col + i_row;
            self.basis_.nonbasicFlag_[i_var as usize] = kNonbasicFlagFalse;
            HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, i_var);
            self.basis_.basicIndex_[i_row as usize] = i_var;
        }
        self.info_.num_basic_logicals = num_row;
        self.status_.has_basis = true;
        HighsStatus::kOk
    }

    /// setBasis(const HighsBasis&)
    pub fn set_basis_from(&mut self, highs_basis: &HighsBasis) -> HighsStatus {
        if kDebugMipNodeDualFeasible {
            self.debug_dual_feasible = !highs_basis.was_alien;
        } else {
            debug_assert!(!self.debug_dual_feasible);
        }
        // debugHighsBasisConsistent returns kNotChecked below the cheap debug level
        if self.options().highs_debug_level >= kHighsDebugLevelCheap
            && debug_highs_basis_consistent(self.options(), &self.lp_, highs_basis) == HighsDebugStatus::kLogicalError
        {
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kError,
                "Supposed to be a Highs basis, but not valid\n",
            );
            return HighsStatus::kError;
        }
        let num_col = self.lp_.num_col_;
        let num_row = self.lp_.num_row_;
        self.basis_.setup(num_col, num_row);
        self.basis_.debug_id = highs_basis.debug_id;
        self.basis_.debug_update_count = highs_basis.debug_update_count;
        self.basis_.debug_origin_name = highs_basis.debug_origin_name.clone();
        debug_assert!(!self.basis_.debug_origin_name.is_empty());
        let mut num_basic_variables = 0usize;
        for i_col in 0..num_col as usize {
            let i_var = i_col;
            let lower = self.lp_.col_lower_[i_col];
            let upper = self.lp_.col_upper_[i_col];
            let status = highs_basis.col_status[i_col];
            if status == HighsBasisStatus::kBasic {
                self.basis_.nonbasicFlag_[i_var] = kNonbasicFlagFalse;
                self.basis_.nonbasicMove_[i_var] = 0;
                self.basis_.basicIndex_[num_basic_variables] = i_var as HighsInt;
                num_basic_variables += 1;
                HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, i_var as HighsInt);
            } else {
                self.basis_.nonbasicFlag_[i_var] = kNonbasicFlagTrue;
                self.basis_.nonbasicMove_[i_var] = if lower == upper {
                    kNonbasicMoveZe
                } else if status == HighsBasisStatus::kLower {
                    kNonbasicMoveUp
                } else if status == HighsBasisStatus::kUpper {
                    kNonbasicMoveDn
                } else {
                    debug_assert!(status == HighsBasisStatus::kZero);
                    kNonbasicMoveZe
                };
            }
        }
        for i_row in 0..num_row as usize {
            let i_var = num_col as usize + i_row;
            let lower = self.lp_.row_lower_[i_row];
            let upper = self.lp_.row_upper_[i_row];
            let status = highs_basis.row_status[i_row];
            if status == HighsBasisStatus::kBasic {
                self.basis_.nonbasicFlag_[i_var] = kNonbasicFlagFalse;
                self.basis_.nonbasicMove_[i_var] = 0;
                self.basis_.basicIndex_[num_basic_variables] = i_var as HighsInt;
                num_basic_variables += 1;
                HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, i_var as HighsInt);
            } else {
                self.basis_.nonbasicFlag_[i_var] = kNonbasicFlagTrue;
                self.basis_.nonbasicMove_[i_var] = if lower == upper {
                    kNonbasicMoveZe
                } else if status == HighsBasisStatus::kLower {
                    kNonbasicMoveDn
                } else if status == HighsBasisStatus::kUpper {
                    kNonbasicMoveUp
                } else {
                    debug_assert!(status == HighsBasisStatus::kZero);
                    kNonbasicMoveZe
                };
            }
        }
        self.status_.has_basis = true;
        HighsStatus::kOk
    }

    pub fn add_cols(&mut self) {
        self.update_status(LpAction::kNewCols);
    }

    pub fn add_rows(&mut self, lp: &HighsLp, scaled_ar_matrix: &HighsSparseMatrix) {
        if kExtendInvertWhenAddingRows && self.status_.has_nla {
            self.simplex_nla_.factor_.add_rows(scaled_ar_matrix, &self.basis_.basicIndex_);
            self.debug_nla_check_invert(lp, "HEkk::addRows - on entry", kHighsDebugLevelExpensive + 1);
        }
        self.lp_.num_row_ = lp.num_row_;
        self.update_status(LpAction::kNewRows);
    }

    pub fn delete_cols(&mut self, _index_collection: &HighsIndexCollection) {
        self.update_status(LpAction::kDelCols);
    }

    pub fn delete_rows(&mut self, _index_collection: &HighsIndexCollection) {
        self.update_status(LpAction::kDelRows);
    }

    pub fn unscale_simplex(&mut self, incumbent_lp: &HighsLp) {
        if !self.simplex_in_scaled_space_ {
            return;
        }
        debug_assert!(incumbent_lp.scale_.has_scaling);
        let num_col = incumbent_lp.num_col_ as usize;
        let num_row = incumbent_lp.num_row_ as usize;
        let col_scale = &incumbent_lp.scale_.col;
        let row_scale = &incumbent_lp.scale_.row;
        let info = &mut self.info_;
        for i_col in 0..num_col {
            let i_var = i_col;
            let factor = col_scale[i_col];
            info.workCost_[i_var] /= factor;
            info.workDual_[i_var] /= factor;
            info.workShift_[i_var] /= factor;
            info.workLower_[i_var] *= factor;
            info.workUpper_[i_var] *= factor;
            info.workRange_[i_var] *= factor;
            info.workValue_[i_var] *= factor;
            info.workLowerShift_[i_var] *= factor;
            info.workUpperShift_[i_var] *= factor;
        }
        for i_row in 0..num_row {
            let i_var = num_col + i_row;
            let factor = row_scale[i_row];
            info.workCost_[i_var] *= factor;
            info.workDual_[i_var] *= factor;
            info.workShift_[i_var] *= factor;
            info.workLower_[i_var] /= factor;
            info.workUpper_[i_var] /= factor;
            info.workRange_[i_var] /= factor;
            info.workValue_[i_var] /= factor;
            info.workLowerShift_[i_var] /= factor;
            info.workUpperShift_[i_var] /= factor;
        }
        for i_row in 0..num_row {
            let i_var = self.basis_.basicIndex_[i_row] as usize;
            let factor = if i_var < num_col { col_scale[i_var] } else { 1.0 / row_scale[i_var - num_col] };
            info.baseLower_[i_row] *= factor;
            info.baseUpper_[i_row] *= factor;
            info.baseValue_[i_row] *= factor;
        }
        self.simplex_in_scaled_space_ = false;
    }

    pub fn get_solution(&mut self) -> HighsSolution {
        let mut solution = HighsSolution::default();
        let num_col = self.lp_.num_col_ as usize;
        let num_row = self.lp_.num_row_ as usize;
        for i_row in 0..num_row {
            self.info_.workValue_[self.basis_.basicIndex_[i_row] as usize] = self.info_.baseValue_[i_row];
        }
        for i_row in 0..num_row {
            self.info_.workDual_[self.basis_.basicIndex_[i_row] as usize] = 0.0;
        }
        solution.col_value.resize(num_col, 0.0);
        solution.col_dual.resize(num_col, 0.0);
        solution.row_value.resize(num_row, 0.0);
        solution.row_dual.resize(num_row, 0.0);
        let sense = self.lp_.sense_ as HighsInt;
        for i_col in 0..num_col {
            solution.col_value[i_col] = self.info_.workValue_[i_col];
            solution.col_dual[i_col] = sense as f64 * self.info_.workDual_[i_col];
        }
        for i_row in 0..num_row {
            solution.row_value[i_row] = -self.info_.workValue_[num_col + i_row];
            // @FlipRowDual negate RHS
            solution.row_dual[i_row] = -sense as f64 * self.info_.workDual_[num_col + i_row];
        }
        solution.value_valid = true;
        solution.dual_valid = true;
        solution
    }

}

// HEkk.cpp, from initialiseSimplexLpBasisAndFactor() to updateDualDevexWeights().
impl HEkk {
    pub fn initialise_simplex_lp_basis_and_factor(&mut self, only_from_known_basis: bool) -> HighsStatus {
        if only_from_known_basis {
            debug_assert!(self.status_.has_basis);
        }
        if !self.status_.has_basis {
            self.set_basis();
        }
        if self.lp_.scale_.has_scaling && !self.lp_.is_scaled_ {
            self.scaled_a_matrix_ = self.lp_.a_matrix_.clone();
            self.scaled_a_matrix_.apply_scale(&self.lp_.scale_);
        }
        if self.status_.has_nla {
            debug_assert!(self.lp_factor_row_compatible());
        } else {
            debug_assert!(self.info_.factor_pivot_threshold >= self.options().factor_pivot_threshold);
            let matrix = Self::factor_matrix(&self.lp_, &self.scaled_a_matrix_);
            self.simplex_nla_.setup(&self.options_, matrix, self.info_.factor_pivot_threshold);
            debug_assert!(self.nla().debug_check_data(self.options(), matrix, "After HSimplexNla::setup") == HighsDebugStatus::kOk);
            self.status_.has_nla = true;
        }

        if !self.status_.has_invert {
            let rank_deficiency = self.compute_factor();
            if rank_deficiency != 0 {
                crate::highs_log_dev!(
                    &self.options().log_options,
                    HighsLogType::kInfo,
                    "HEkk::initialiseSimplexLpBasisAndFactor ({}) Rank_deficiency {}: Id = {}; UpdateCount = {}\n",
                    self.basis_.debug_origin_name, rank_deficiency, self.basis_.debug_id, self.basis_.debug_update_count,
                );
                if only_from_known_basis {
                    highs_log_dev(
                        &self.options().log_options,
                        HighsLogType::kError,
                        "Supposed to be a full-rank basis, but incorrect\n",
                    );
                    return HighsStatus::kError;
                }
                self.handle_rank_deficiency();
                self.update_status(LpAction::kNewBasis);
                self.set_nonbasic_move();
                self.status_.has_basis = true;
                self.status_.has_invert = true;
                self.status_.has_fresh_invert = true;
            }
            self.reset_synthetic_clock();
        }
        debug_assert!(self.status_.has_invert);
        HighsStatus::kOk
    }

    pub fn handle_rank_deficiency(&mut self) {
        let rank_deficiency = self.simplex_nla_.factor_.rank_deficiency;
        for k in 0..rank_deficiency as usize {
            let row_in = self.simplex_nla_.factor_.row_with_no_pivot[k];
            let variable_in = self.lp_.num_col_ + row_in;
            let variable_out = self.simplex_nla_.factor_.var_with_no_pivot[k];
            self.basis_.nonbasicFlag_[variable_in as usize] = kNonbasicFlagFalse;
            self.basis_.nonbasicFlag_[variable_out as usize] = kNonbasicFlagTrue;
            let row_out = row_in;
            debug_assert!(self.basis_.basicIndex_[row_out as usize] == variable_in);
            let num_col = self.lp_.num_col_;
            crate::highs_log_dev!(
                &self.options().log_options,
                HighsLogType::kInfo,
                "HEkk::handleRankDeficiency: {:4}: Basic row of leaving variable ({:4} is {} {:4}) is {:4}; Entering logical = {:4} is variable {})\n",
                k,
                variable_out,
                if variable_out < num_col { " column" } else { "logical" },
                if variable_out < num_col { variable_out } else { variable_out - num_col },
                row_out,
                row_in,
                variable_in,
            );
            self.add_bad_basis_change(row_out, variable_in, variable_out, BadBasisChangeReason::kSingular, true);
        }
        self.status_.has_ar_matrix = false;
    }

    pub fn initialise_ekk(&mut self) {
        if self.status_.initialised_for_new_lp {
            return;
        }
        self.set_simplex_options();
        self.initialise_control();
        self.initialise_simplex_lp_random_vectors();
        self.simplex_nla_.clear();
        self.clear_bad_basis_change(BadBasisChangeReason::kAll);
        self.status_.initialised_for_new_lp = true;
    }

    pub fn is_unconstrained_lp(&self) -> bool {
        let is_unconstrained_lp = self.lp_.num_row_ <= 0;
        if is_unconstrained_lp {
            crate::highs_log_dev!(
                &self.options().log_options,
                HighsLogType::kError,
                "HEkkDual::solve called for LP with non-positive ({}) number of constraints\n",
                self.lp_.num_row_,
            );
        }
        debug_assert!(!is_unconstrained_lp);
        is_unconstrained_lp
    }

    pub fn initialise_for_solve(&mut self) {
        let return_status = self.initialise_simplex_lp_basis_and_factor(false);
        debug_assert!(return_status == HighsStatus::kOk);
        let _ = return_status;
        debug_assert!(self.status_.has_basis);

        self.update_simplex_options();
        self.initialise_simplex_lp_random_vectors();
        self.initialise_partitioned_rowwise_matrix();
        self.allocate_work_and_base_arrays();
        self.initialise_cost(SimplexAlgorithm::kPrimal, kSolvePhaseUnknown, false);
        self.initialise_bound(SimplexAlgorithm::kPrimal, kSolvePhaseUnknown, false);
        self.initialise_nonbasic_value_and_move();
        self.compute_primal();
        self.compute_dual();
        self.compute_simplex_infeasible();
        self.compute_dual_objective_value(2);
        self.compute_primal_objective_value();
        self.status_.initialised_for_solve = true;

        let primal_feasible = self.info_.num_primal_infeasibilities == 0;
        let dual_feasible = self.info_.num_dual_infeasibilities == 0;
        self.visited_basis_.clear();
        self.visited_basis_.insert(self.basis_.hash, ());
        self.model_status_ = HighsModelStatus::kNotset;
        if primal_feasible && dual_feasible {
            self.model_status_ = HighsModelStatus::kOptimal;
        }
    }

    pub fn set_simplex_options(&mut self) {
        let options = &self.options_;
        self.info_.dual_edge_weight_strategy = options.simplex_dual_edge_weight_strategy;
        self.info_.price_strategy = options.simplex_price_strategy;
        self.info_.dual_simplex_cost_perturbation_multiplier = options.dual_simplex_cost_perturbation_multiplier;
        self.info_.primal_simplex_bound_perturbation_multiplier = options.primal_simplex_bound_perturbation_multiplier;
        self.info_.factor_pivot_threshold = options.factor_pivot_threshold;
        self.info_.update_limit = options.simplex_update_limit;
        self.random_.initialise(options.random_seed as _);
        self.info_.store_squared_primal_infeasibility = true;
    }

    pub fn update_simplex_options(&mut self) {
        let options = &self.options_;
        self.info_.dual_simplex_cost_perturbation_multiplier = options.dual_simplex_cost_perturbation_multiplier;
        self.info_.primal_simplex_bound_perturbation_multiplier = options.primal_simplex_bound_perturbation_multiplier;
    }

    pub fn initialise_simplex_lp_random_vectors(&mut self) {
        let num_col = self.lp_.num_col_;
        let num_tot = self.lp_.num_col_ + self.lp_.num_row_;
        if num_tot == 0 {
            return;
        }
        let random = &mut self.random_;
        if num_col != 0 {
            let p = &mut self.info_.numColPermutation_;
            p.resize(num_col as usize, 0);
            for i in 0..num_col as usize {
                p[i] = i as HighsInt;
            }
            random.shuffle(&mut p[..], num_col);
        }
        let p = &mut self.info_.numTotPermutation_;
        p.resize(num_tot as usize, 0);
        for i in 0..num_tot as usize {
            p[i] = i as HighsInt;
        }
        random.shuffle(&mut p[..], num_tot);
        let v = &mut self.info_.numTotRandomValue_;
        v.resize(num_tot as usize, 0.0);
        for i in 0..num_tot as usize {
            v[i] = random.fraction();
        }
    }

    pub fn choose_simplex_strategy_threads(options: &HighsOptions, info: &mut HighsSimplexInfo) {
        debug_assert!(info.num_dual_infeasibilities > 0 || info.num_primal_infeasibilities > 0);
        info.simplex_strategy = options.simplex_strategy;
        if info.simplex_strategy == kSimplexStrategyChoose {
            info.simplex_strategy =
                if info.num_primal_infeasibilities > 0 { kSimplexStrategyDual } else { kSimplexStrategyPrimal };
        }
        info.min_concurrency = 1;
        info.max_concurrency = 1;
        let simplex_min_concurrency = options.simplex_min_concurrency;
        let simplex_max_concurrency = options.simplex_max_concurrency;
        let max_threads = crate::parallel::highs_parallel::num_threads();
        if info.simplex_strategy == kSimplexStrategyDualTasks {
            info.min_concurrency = std::cmp::max(kDualTasksMinConcurrency, simplex_min_concurrency);
            info.max_concurrency = std::cmp::max(info.min_concurrency, simplex_max_concurrency);
        } else if info.simplex_strategy == kSimplexStrategyDualMulti {
            info.min_concurrency = std::cmp::max(kDualMultiMinConcurrency, simplex_min_concurrency);
            info.max_concurrency = std::cmp::max(info.min_concurrency, simplex_max_concurrency);
        }
        info.num_concurrency = info.max_concurrency;
        if info.num_concurrency < simplex_min_concurrency {
            highs_log_user(
                &options.log_options,
                HighsLogType::kWarning,
                &format!(
                    "Using concurrency of {} for parallel strategy rather than minimum number ({}) specified in options\n",
                    info.num_concurrency, simplex_min_concurrency
                ),
            );
        }
        if info.num_concurrency > simplex_max_concurrency {
            highs_log_user(
                &options.log_options,
                HighsLogType::kWarning,
                &format!(
                    "Using concurrency of {} for parallel strategy rather than maximum number ({}) specified in options\n",
                    info.num_concurrency, simplex_max_concurrency
                ),
            );
        }
        if info.num_concurrency > max_threads {
            highs_log_user(
                &options.log_options,
                HighsLogType::kWarning,
                &format!(
                    "Number of threads available = {} < {} = Simplex concurrency to be used: Parallel performance may be less than anticipated\n",
                    max_threads, info.num_concurrency
                ),
            );
        }
    }

    pub fn get_nonsingular_inverse(&mut self, solve_phase: HighsInt) -> bool {
        debug_assert!(self.status_.has_basis);
        let basic_index_before_compute_factor = self.basis_.basicIndex_.clone();
        let simplex_update_count = self.info_.update_count;
        let num_row = self.lp_.num_row_ as usize;
        self.analysis_.simplex_timer_start(PermWtClock);
        for i in 0..num_row {
            self.scattered_dual_edge_weight_[self.basis_.basicIndex_[i] as usize] = self.dual_edge_weight_[i];
        }
        self.analysis_.simplex_timer_stop(PermWtClock);

        let rank_deficiency = self.compute_factor();
        if rank_deficiency != 0 {
            crate::highs_log_dev!(
                &self.options().log_options,
                HighsLogType::kInfo,
                "HEkk::getNonsingularInverse Rank_deficiency: solve {} (Iteration {})\n",
                self.debug_solve_call_num_, self.iteration_count_,
            );
        }
        let _ = solve_phase; // artificial_rank_deficiency is false
        if rank_deficiency != 0 {
            let deficient_hash = self.basis_.hash;
            if !self.get_backtracking_basis() {
                return false;
            }
            self.info_.backtracking_ = true;
            self.visited_basis_.clear();
            self.visited_basis_.insert(self.basis_.hash, ());
            self.visited_basis_.insert(deficient_hash, ());
            self.update_status(LpAction::kBacktracking);
            let backtrack_rank_deficiency = self.compute_factor();
            if backtrack_rank_deficiency != 0 {
                return false;
            }
            if simplex_update_count <= 1 {
                return false;
            }
            let use_simplex_update_limit = self.info_.update_limit;
            let new_simplex_update_limit = simplex_update_count / 2;
            self.info_.update_limit = new_simplex_update_limit;
            crate::highs_log_dev!(
                &self.options().log_options,
                HighsLogType::kWarning,
                "Rank deficiency of {} after {} simplex updates, so backtracking: max updates reduced from {} to {}\n",
                rank_deficiency, simplex_update_count, use_simplex_update_limit, new_simplex_update_limit,
            );
        } else {
            self.put_backtracking_basis_from(&basic_index_before_compute_factor);
            self.info_.backtracking_ = false;
            self.info_.update_limit = self.options().simplex_update_limit;
        }
        self.analysis_.simplex_timer_start(PermWtClock);
        for i in 0..num_row {
            self.dual_edge_weight_[i] = self.scattered_dual_edge_weight_[self.basis_.basicIndex_[i] as usize];
        }
        self.analysis_.simplex_timer_stop(PermWtClock);
        true
    }

    pub fn get_backtracking_basis(&mut self) -> bool {
        if !self.info_.valid_backtracking_basis_ {
            return false;
        }
        self.basis_ = self.info_.backtracking_basis_.clone();
        self.info_.costs_shifted = self.info_.backtracking_basis_costs_shifted_ != 0;
        self.info_.costs_perturbed = self.info_.backtracking_basis_costs_perturbed_ != 0;
        self.info_.bounds_shifted = self.info_.backtracking_basis_bounds_shifted_ != 0;
        self.info_.bounds_perturbed = self.info_.backtracking_basis_bounds_perturbed_ != 0;
        self.info_.workShift_ = self.info_.backtracking_basis_workShift_.clone();
        let num_tot = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        for i_var in 0..num_tot {
            self.scattered_dual_edge_weight_[i_var] = self.info_.backtracking_basis_edge_weight_[i_var];
        }
        true
    }

    pub fn put_backtracking_basis(&mut self) {
        let num_row = self.lp_.num_row_ as usize;
        self.analysis_.simplex_timer_start(PermWtClock);
        for i in 0..num_row {
            self.scattered_dual_edge_weight_[self.basis_.basicIndex_[i] as usize] = self.dual_edge_weight_[i];
        }
        self.analysis_.simplex_timer_stop(PermWtClock);
        let basic_index = self.basis_.basicIndex_.clone();
        self.put_backtracking_basis_from(&basic_index);
    }

    pub fn put_backtracking_basis_from(&mut self, basic_index_before_compute_factor: &[HighsInt]) {
        let info = &mut self.info_;
        info.valid_backtracking_basis_ = true;
        info.backtracking_basis_ = self.basis_.clone();
        info.backtracking_basis_.basicIndex_ = basic_index_before_compute_factor.to_vec();
        info.backtracking_basis_costs_shifted_ = info.costs_shifted as _;
        info.backtracking_basis_costs_perturbed_ = info.costs_perturbed as _;
        info.backtracking_basis_bounds_shifted_ = info.bounds_shifted as _;
        info.backtracking_basis_bounds_perturbed_ = info.bounds_perturbed as _;
        info.backtracking_basis_workShift_ = info.workShift_.clone();
        let num_tot = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        for i_var in 0..num_tot {
            info.backtracking_basis_edge_weight_[i_var] = self.scattered_dual_edge_weight_[i_var];
        }
    }

    pub fn compute_primal_objective_value(&mut self) {
        self.analysis_.simplex_timer_start(ComputePrObjClock);
        let info = &mut self.info_;
        let lp = &self.lp_;
        info.primal_objective_value = 0.0;
        for i_row in 0..lp.num_row_ as usize {
            let i_var = self.basis_.basicIndex_[i_row];
            if i_var < lp.num_col_ {
                info.primal_objective_value += info.baseValue_[i_row] * lp.col_cost_[i_var as usize];
            }
        }
        for i_col in 0..lp.num_col_ as usize {
            if self.basis_.nonbasicFlag_[i_col] != 0 {
                info.primal_objective_value += info.workValue_[i_col] * lp.col_cost_[i_col];
            }
        }
        info.primal_objective_value *= self.cost_scale_;
        info.primal_objective_value += lp.offset_;
        self.status_.has_primal_objective_value = true;
        self.analysis_.simplex_timer_stop(ComputePrObjClock);
    }

    pub fn compute_dual_objective_value(&mut self, phase: HighsInt) {
        self.analysis_.simplex_timer_start(ComputeDuObjClock);
        let info = &mut self.info_;
        info.dual_objective_value = 0.0;
        let num_tot = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        for i_col in 0..num_tot {
            if self.basis_.nonbasicFlag_[i_col] != 0 {
                info.dual_objective_value += info.workValue_[i_col] * info.workDual_[i_col];
            }
        }
        info.dual_objective_value *= self.cost_scale_;
        if phase != 1 {
            info.dual_objective_value += (self.lp_.sense_ as HighsInt) as f64 * self.lp_.offset_;
        }
        self.status_.has_dual_objective_value = true;
        self.analysis_.simplex_timer_stop(ComputeDuObjClock);
    }

    pub fn rebuild_refactor(&mut self, rebuild_reason: HighsInt) -> bool {
        if self.info_.update_count == 0 {
            return false;
        }
        let mut refactor = true;
        if self.options().no_unnecessary_rebuild_refactor {
            debug_assert!(self.status_.has_invert);
            if rebuild_reason == kRebuildReasonNo
                || rebuild_reason == kRebuildReasonPossiblyOptimal
                || rebuild_reason == kRebuildReasonPossiblyPhase1Feasible
                || rebuild_reason == kRebuildReasonPossiblyPrimalUnbounded
                || rebuild_reason == kRebuildReasonPossiblyDualUnbounded
                || rebuild_reason == kRebuildReasonPrimalInfeasibleInPrimalSimplex
            {
                refactor = false;
                let error_tolerance = self.options().rebuild_refactor_solution_error_tolerance;
                if error_tolerance > 0.0 {
                    let solution_error = self.factor_solve_error();
                    refactor = solution_error > error_tolerance;
                }
            }
        }
        refactor
    }

    pub fn compute_factor(&mut self) -> HighsInt {
        debug_assert!(self.status_.has_nla);
        if self.status_.has_fresh_invert {
            return 0;
        }
        self.clear_bad_basis_change(BadBasisChangeReason::kAll);
        if !self.lp_factor_row_compatible() {
            println!("\nhighsAssert: HEkk::computeFactor: lpFactorRowCompatible");
            panic!("highsAssert failed");
        }
        self.analysis_.simplex_timer_start(InvertClock);
        let matrix = Self::factor_matrix(&self.lp_, &self.scaled_a_matrix_);
        let rank_deficiency = self.simplex_nla_.invert(matrix, &mut self.basis_.basicIndex_, &self.analysis_);
        self.analysis_.simplex_timer_stop(InvertClock);
        self.hot_start_.refactor_info = self.simplex_nla_.factor_.refactor_info_.clone();
        self.hot_start_.nonbasicMove = self.basis_.nonbasicMove_.clone();
        self.hot_start_.valid = true;

        if self.analysis_.analyse_factor_data {
            self.analysis_.update_invert_form_data(&self.simplex_nla_.factor_);
        }
        let alt_debug_level = if rank_deficiency != 0 { kHighsDebugLevelCostly } else { -1 };
        self.debug_nla_check_invert(&self.lp_, "HEkk::computeFactor - original", alt_debug_level);

        if rank_deficiency != 0 {
            self.status_.has_invert = false;
            self.status_.has_fresh_invert = false;
        } else {
            self.status_.has_invert = true;
            self.status_.has_fresh_invert = true;
        }
        self.info_.update_count = 0;
        self.simplex_stats_.num_invert += 1;
        rank_deficiency
    }

    pub fn compute_dual_steepest_edge_weights(&mut self, initial: bool) {
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_start(SimplexIzDseWtClock);
            self.analysis_.simplex_timer_start(DseIzClock);
        }
        let num_row = self.lp_.num_row_;
        debug_assert!(self.dual_edge_weight_.len() as HighsInt >= num_row);
        // The weights follow from the factor and the density that chooses
        // each btran, so the same bytes give the same weights
        let mut inputs = std::mem::take(&mut self.dual_edge_weight_inputs_);
        inputs.clear();
        inputs.extend_from_slice(&num_row.to_ne_bytes());
        inputs.extend_from_slice(&self.info_.row_ep_density.to_ne_bytes());
        self.simplex_nla_.factor_.append_btran_inputs(&mut inputs);
        const K_NUM_RECORD: HighsInt = 2;
        let mut found: HighsInt = -1;
        for i in 0..self.dual_edge_weight_record_.len() as HighsInt {
            if self.dual_edge_weight_record_[i as usize].inputs == inputs {
                found = i;
                break;
            }
        }
        if found >= 0 {
            let record = &self.dual_edge_weight_record_[found as usize];
            self.dual_edge_weight_[..record.weight.len()].copy_from_slice(&record.weight);
            self.info_.row_ep_density = record.row_ep_density;
            // Keep the records in order of last use
            self.dual_edge_weight_record_[..found as usize + 1].rotate_right(1);
        } else {
            let mut row_ep = HVector::default();
            row_ep.setup(num_row);
            for i_row in 0..num_row {
                self.dual_edge_weight_[i_row as usize] = self.compute_dual_steepest_edge_weight(i_row, &mut row_ep);
            }
            if (self.dual_edge_weight_record_.len() as HighsInt) < K_NUM_RECORD {
                self.dual_edge_weight_record_.push(DualEdgeWeightRecord::default());
            }
            self.dual_edge_weight_record_.rotate_right(1);
            let record = &mut self.dual_edge_weight_record_[0];
            std::mem::swap(&mut record.inputs, &mut inputs);
            record.weight.clear();
            record.weight.extend_from_slice(&self.dual_edge_weight_[..num_row as usize]);
            record.row_ep_density = self.info_.row_ep_density;
        }
        self.dual_edge_weight_inputs_ = inputs;
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_stop(SimplexIzDseWtClock);
            self.analysis_.simplex_timer_stop(DseIzClock);
            if initial {
                let iz_dse_wt_tt = self.analysis_.simplex_timer_read(SimplexIzDseWtClock);
                crate::highs_log_dev!(
                    &self.options().log_options,
                    HighsLogType::kDetailed,
                    "Computed {} initial DSE weights in {}s\n", num_row, c_format_g(iz_dse_wt_tt, 6),
                );
            }
        }
    }

    pub fn compute_dual_steepest_edge_weight(&mut self, i_row: HighsInt, row_ep: &mut HVector) -> f64 {
        row_ep.clear();
        row_ep.count = 1;
        row_ep.index[0] = i_row;
        row_ep.array[i_row as usize] = 1.0;
        row_ep.pack_flag = false;
        self.simplex_nla_.factor_.btran_call_unindexed(row_ep, self.info_.row_ep_density, self.analysis_.pointer_serial_factor_clocks());
        // btranCall would end with reIndex, which leaves a sparse result as it
        // is and lists the nonzeros of a denser one in increasing order. For the
        // latter, one pass sums the squares in that order (a zero adds nothing),
        // counts the nonzeros and clears the array
        let weight: f64;
        let mut result_count = row_ep.count;
        if result_count as f64 <= row_ep.size as f64 * 0.1 {
            weight = row_ep.norm2();
        } else {
            let size = row_ep.size as usize;
            let mut num_nz: HighsInt = 0;
            let mut w = 0.0;
            for value in row_ep.array[..size].iter_mut() {
                let v = *value;
                w += v * v;
                num_nz += (v != 0.0) as HighsInt;
                *value = 0.0;
            }
            weight = w;
            // The array is clear already
            row_ep.count = 0;
            result_count = num_nz;
        }
        let local_row_ep_density = (1.0 * result_count as f64) / self.lp_.num_row_ as f64;
        let mut d = self.info_.row_ep_density;
        self.update_operation_result_density(local_row_ep_density, &mut d);
        self.info_.row_ep_density = d;
        weight
    }

    /// The C++ DSE_check is false; its code is not ported.
    pub fn update_dual_steepest_edge_weights(
        &mut self,
        row_out: HighsInt,
        variable_in: HighsInt,
        column: &HVector,
        new_pivotal_edge_weight: f64,
        kai: f64,
        dual_steepest_edge_array: &[f64],
    ) {
        self.analysis_.simplex_timer_start(DseUpdateWeightClock);
        let num_row = self.lp_.num_row_;
        let column_count = column.count;
        let variable_index = &column.index;
        let column_array = &column.array;

        let col_aq_scale = self.nla().variable_scale_factor(variable_in);
        let col_ap_scale = self.nla().basic_col_scale_factor(row_out);
        let inv_col_ap_scale = 1.0 / col_ap_scale;

        if (self.dual_edge_weight_.len() as HighsInt) < num_row {
            print!(
                "HEkk::updateDualSteepestEdgeWeights solve {}: dual_edge_weight_.size() = {} < {}\n",
                self.debug_solve_call_num_,
                self.dual_edge_weight_.len(),
                num_row
            );
        }
        debug_assert!(self.dual_edge_weight_.len() as HighsInt >= num_row);
        let mut to_entry: HighsInt = 0;
        let use_row_indices = self.simplex_nla_.sparse_loop_style(column_count, num_row, &mut to_entry);
        let convert_to_scaled_space = !self.simplex_in_scaled_space_;
        for i_entry in 0..to_entry as usize {
            let i_row = if use_row_indices { variable_index[i_entry] as usize } else { i_entry };
            let mut aa_i_row = column_array[i_row];
            if aa_i_row == 0.0 {
                continue;
            }
            let mut dual_steepest_edge_array_value = dual_steepest_edge_array[i_row];
            if convert_to_scaled_space {
                let basic_col_scale = self.nla().basic_col_scale_factor(i_row as HighsInt);
                aa_i_row /= basic_col_scale;
                aa_i_row *= col_aq_scale;
                dual_steepest_edge_array_value *= inv_col_ap_scale;
            }
            self.dual_edge_weight_[i_row] +=
                aa_i_row * (new_pivotal_edge_weight * aa_i_row + kai * dual_steepest_edge_array_value);
            self.dual_edge_weight_[i_row] = f64_max(kMinDualSteepestEdgeWeight, self.dual_edge_weight_[i_row]);
        }
        self.analysis_.simplex_timer_stop(DseUpdateWeightClock);
    }

    pub fn update_dual_devex_weights(&mut self, column: &HVector, new_pivotal_edge_weight: f64) {
        self.analysis_.simplex_timer_start(DevexUpdateWeightClock);
        let num_row = self.lp_.num_row_;
        let column_count = column.count;
        if (self.dual_edge_weight_.len() as HighsInt) < num_row {
            print!(
                "HEkk::updateDualDevexWeights solve {}: dual_edge_weight_.size() = {} < {}\n",
                self.debug_solve_call_num_,
                self.dual_edge_weight_.len(),
                num_row
            );
        }
        debug_assert!(self.dual_edge_weight_.len() as HighsInt >= num_row);
        let mut to_entry: HighsInt = 0;
        let use_row_indices = self.simplex_nla_.sparse_loop_style(column_count, num_row, &mut to_entry);
        for i_entry in 0..to_entry as usize {
            let i_row = if use_row_indices { column.index[i_entry] as usize } else { i_entry };
            let aa_i_row = column.array[i_row];
            self.dual_edge_weight_[i_row] =
                f64_max(self.dual_edge_weight_[i_row], new_pivotal_edge_weight * aa_i_row * aa_i_row);
        }
        self.analysis_.simplex_timer_stop(DevexUpdateWeightClock);
    }

    pub fn reset_synthetic_clock(&mut self) {
        self.build_synthetic_tick_ = self.simplex_nla_.build_synthetic_tick_;
        self.cumulative_synthetic_tick_ += self.total_synthetic_tick_ + self.build_synthetic_tick_;
        self.total_synthetic_tick_ = 0.0;
    }
}

// HEkk.cpp, from initialisePartitionedRowwiseMatrix() to computeInfeasibilitiesForReporting().
impl HEkk {
    pub fn initialise_partitioned_rowwise_matrix(&mut self) {
        if self.status_.has_ar_matrix {
            return;
        }
        self.analysis_.simplex_timer_start(matrixSetupClock);
        self.ar_matrix_.create_rowwise_partitioned(&self.lp_.a_matrix_, Some(&self.basis_.nonbasicFlag_));
        self.ar_matrix_.name_ = "partitioned row-wise constraint".to_string();
        debug_assert!(self.ar_matrix_.legal_dimensions(&self.options().log_options));
        debug_assert!(self.ar_matrix_.debug_partition_ok(&self.basis_.nonbasicFlag_));
        self.analysis_.simplex_timer_stop(matrixSetupClock);
        self.status_.has_ar_matrix = true;
    }

    pub fn lp_factor_row_compatible(&self) -> bool {
        self.lp_factor_row_compatible_with(self.lp_.num_row_)
    }

    pub fn lp_factor_row_compatible_with(&self, expected_num_row: HighsInt) -> bool {
        let consistent_num_row = self.simplex_nla_.factor_.num_row == expected_num_row;
        if !consistent_num_row {
            crate::highs_log_dev!(
                &self.options().log_options,
                HighsLogType::kError,
                "HEkk::initialiseSimplexLpBasisAndFactor: LP({:6}, {:6}) has factor_num_row = {}\n",
                self.lp_.num_col_, expected_num_row, self.simplex_nla_.factor_.num_row,
            );
        }
        consistent_num_row
    }

    pub fn simplex_strategy_to_string(&self, simplex_strategy: HighsInt) -> String {
        debug_assert!(kSimplexStrategyMin <= simplex_strategy && simplex_strategy <= kSimplexStrategyMax);
        match simplex_strategy {
            s if s == kSimplexStrategyChoose => "choose simplex solver",
            s if s == kSimplexStrategyDual => "dual simplex solver",
            s if s == kSimplexStrategyDualPlain => "serial dual simplex solver",
            s if s == kSimplexStrategyDualTasks => "parallel dual simplex solver - SIP",
            s if s == kSimplexStrategyDualMulti => "parallel dual simplex solver - PAMI",
            s if s == kSimplexStrategyPrimal => "primal simplex solver",
            _ => "Unknown",
        }
        .to_string()
    }

    pub fn zero_basic_duals(&mut self) {
        for i_row in 0..self.lp_.num_row_ as usize {
            self.info_.workDual_[self.basis_.basicIndex_[i_row] as usize] = 0.0;
        }
    }

    pub fn set_nonbasic_move(&mut self) {
        // have_solution is false in the C++
        let num_col = self.lp_.num_col_ as usize;
        let num_tot = num_col + self.lp_.num_row_ as usize;
        self.basis_.nonbasicMove_.resize(num_tot, 0);
        for i_var in 0..num_tot {
            if self.basis_.nonbasicFlag_[i_var] == 0 {
                self.basis_.nonbasicMove_[i_var] = kNonbasicMoveZe;
                continue;
            }
            let (lower, upper) = if i_var < num_col {
                (self.lp_.col_lower_[i_var], self.lp_.col_upper_[i_var])
            } else {
                let i_row = i_var - num_col;
                (-self.lp_.row_upper_[i_row], -self.lp_.row_lower_[i_row])
            };
            let move_ = if lower == upper {
                kNonbasicMoveZe
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    if lower.abs() < upper.abs() { kNonbasicMoveUp } else { kNonbasicMoveDn }
                } else {
                    kNonbasicMoveUp
                }
            } else if !highs_is_infinity(upper) {
                kNonbasicMoveDn
            } else {
                kNonbasicMoveZe
            };
            self.basis_.nonbasicMove_[i_var] = move_;
        }
    }

    pub fn allocate_work_and_base_arrays(&mut self) {
        let num_tot = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        let num_row = self.lp_.num_row_ as usize;
        let info = &mut self.info_;
        info.workCost_.resize(num_tot, 0.0);
        info.workDual_.resize(num_tot, 0.0);
        info.workShift_.resize(num_tot, 0.0);
        info.workLower_.resize(num_tot, 0.0);
        info.workUpper_.resize(num_tot, 0.0);
        info.workRange_.resize(num_tot, 0.0);
        info.workValue_.resize(num_tot, 0.0);
        info.workLowerShift_.resize(num_tot, 0.0);
        info.workUpperShift_.resize(num_tot, 0.0);
        info.devex_index_.resize(num_tot, 0);
        info.baseLower_.resize(num_row, 0.0);
        info.baseUpper_.resize(num_row, 0.0);
        info.baseValue_.resize(num_row, 0.0);
    }

    pub fn initialise_lp_col_bound(&mut self) {
        let info = &mut self.info_;
        for i_col in 0..self.lp_.num_col_ as usize {
            info.workLower_[i_col] = self.lp_.col_lower_[i_col];
            info.workUpper_[i_col] = self.lp_.col_upper_[i_col];
            info.workRange_[i_col] = info.workUpper_[i_col] - info.workLower_[i_col];
            info.workLowerShift_[i_col] = 0.0;
            info.workUpperShift_[i_col] = 0.0;
        }
    }

    pub fn initialise_lp_row_bound(&mut self) {
        let info = &mut self.info_;
        for i_row in 0..self.lp_.num_row_ as usize {
            let i_col = self.lp_.num_col_ as usize + i_row;
            info.workLower_[i_col] = -self.lp_.row_upper_[i_row];
            info.workUpper_[i_col] = -self.lp_.row_lower_[i_row];
            info.workRange_[i_col] = info.workUpper_[i_col] - info.workLower_[i_col];
            info.workLowerShift_[i_col] = 0.0;
            info.workUpperShift_[i_col] = 0.0;
        }
    }

    pub fn initialise_cost(&mut self, algorithm: SimplexAlgorithm, _solve_phase: HighsInt, perturb: bool) {
        self.initialise_lp_col_cost();
        self.initialise_lp_row_cost();
        self.info_.costs_shifted = false;
        self.info_.costs_perturbed = false;
        self.analysis_.net_num_single_cost_shift = 0;
        if algorithm == SimplexAlgorithm::kPrimal {
            return;
        }
        if !perturb || self.info_.dual_simplex_cost_perturbation_multiplier == 0.0 {
            return;
        }
        let log_options = &self.options_.log_options;
        let num_col = self.lp_.num_col_ as usize;
        let mut num_original_nonzero_cost: HighsInt = 0;
        crate::highs_log_dev!(log_options, HighsLogType::kInfo, "Cost perturbation for {}\n", self.lp_.model_name_);
        let mut min_abs_cost = kHighsInf;
        let mut max_abs_cost = 0.0;
        let mut sum_abs_cost = 0.0;
        for i in 0..num_col {
            let abs_cost = self.info_.workCost_[i].abs();
            if abs_cost != 0.0 {
                num_original_nonzero_cost += 1;
                min_abs_cost = f64_min(min_abs_cost, abs_cost);
            }
            sum_abs_cost += abs_cost;
            max_abs_cost = f64_max(max_abs_cost, abs_cost);
        }
        let pct0 = (100 * num_original_nonzero_cost) / self.lp_.num_col_;
        crate::highs_log_dev!(
            log_options,
            HighsLogType::kInfo,
            "   Initially have {} nonzero costs ({:3}%)", num_original_nonzero_cost, pct0,
        );
        if num_original_nonzero_cost != 0 {
            crate::highs_log_dev!(
                log_options,
                HighsLogType::kInfo,
                " with min / average / max = {} / {} / {}\n",
                c_format_g(min_abs_cost, 6),
                c_format_g(sum_abs_cost / num_original_nonzero_cost as f64, 6),
                c_format_g(max_abs_cost, 6),
            );
        } else {
            max_abs_cost = 1.0;
            highs_log_dev(log_options, HighsLogType::kInfo, " but perturb as if max cost was 1\n");
        }
        if max_abs_cost > 100.0 {
            max_abs_cost = max_abs_cost.sqrt().sqrt();
            crate::highs_log_dev!(
                log_options,
                HighsLogType::kInfo,
                "   Large so set max_abs_cost = sqrt(sqrt(max_abs_cost)) = {}\n",
                c_format_g(max_abs_cost, 6),
            );
        }
        let mut boxed_rate = 0.0;
        let num_tot = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        for i in 0..num_tot {
            boxed_rate += (self.info_.workRange_[i] < 1e30) as i32 as f64;
        }
        boxed_rate /= num_tot as f64;
        if boxed_rate < 0.01 {
            max_abs_cost = f64_min(max_abs_cost, 1.0);
            crate::highs_log_dev!(
                log_options,
                HighsLogType::kInfo,
                "   Small boxedRate ({}) so set max_abs_cost = min(max_abs_cost, 1.0) = {}\n",
                c_format_g(boxed_rate, 6),
                c_format_g(max_abs_cost, 6),
            );
        }
        self.cost_perturbation_max_abs_cost_ = max_abs_cost;
        self.cost_perturbation_base_ = self.info_.dual_simplex_cost_perturbation_multiplier * 5e-7 * max_abs_cost;
        crate::highs_log_dev!(
            log_options,
            HighsLogType::kInfo,
            "   Perturbation column base = {}\n", c_format_g(self.cost_perturbation_base_, 6),
        );
        let info = &mut self.info_;
        for i in 0..num_col {
            let lower = self.lp_.col_lower_[i];
            let upper = self.lp_.col_upper_[i];
            let xpert = (1.0 + info.numTotRandomValue_[i]) * (info.workCost_[i].abs() + 1.0) * self.cost_perturbation_base_;
            if lower <= -kHighsInf && upper >= kHighsInf {
                // Free - no perturb
            } else if upper >= kHighsInf {
                info.workCost_[i] += xpert;
            } else if lower <= -kHighsInf {
                info.workCost_[i] += -xpert;
            } else if lower != upper {
                info.workCost_[i] += if info.workCost_[i] >= 0.0 { xpert } else { -xpert };
            }
        }
        let row_cost_perturbation_base = info.dual_simplex_cost_perturbation_multiplier * 1e-12;
        crate::highs_log_dev!(
            log_options,
            HighsLogType::kInfo,
            "   Perturbation row    base = {}\n", c_format_g(row_cost_perturbation_base, 6),
        );
        for i in num_col..num_tot {
            let perturbation2 = (0.5 - info.numTotRandomValue_[i]) * row_cost_perturbation_base;
            info.workCost_[i] += perturbation2;
        }
        info.costs_perturbed = true;
    }

    pub fn initialise_bound(&mut self, algorithm: SimplexAlgorithm, solve_phase: HighsInt, perturb: bool) {
        self.initialise_lp_col_bound();
        self.initialise_lp_row_bound();
        self.info_.bounds_shifted = false;
        self.info_.bounds_perturbed = false;
        let num_col = self.lp_.num_col_ as usize;
        let num_row = self.lp_.num_row_ as usize;
        let num_tot = num_col + num_row;
        if algorithm == SimplexAlgorithm::kPrimal {
            if !perturb || self.info_.primal_simplex_bound_perturbation_multiplier == 0.0 {
                return;
            }
            let info = &mut self.info_;
            let basis = &self.basis_;
            let base = info.primal_simplex_bound_perturbation_multiplier * 5e-7;
            for i_var in 0..num_tot {
                let mut lower = info.workLower_[i_var];
                let mut upper = info.workUpper_[i_var];
                let fixed = lower == upper;
                if basis.nonbasicFlag_[i_var] == kNonbasicFlagTrue && fixed {
                    continue;
                }
                let random_value = info.numTotRandomValue_[i_var];
                if lower > -kHighsInf {
                    if lower < -1.0 {
                        lower -= random_value * base * (-lower);
                    } else if lower < 1.0 {
                        lower -= random_value * base;
                    } else {
                        lower -= random_value * base * lower;
                    }
                    info.workLower_[i_var] = lower;
                }
                if upper < kHighsInf {
                    if upper < -1.0 {
                        upper += random_value * base * (-upper);
                    } else if upper < 1.0 {
                        upper += random_value * base;
                    } else {
                        upper += random_value * base * upper;
                    }
                    info.workUpper_[i_var] = upper;
                }
                info.workRange_[i_var] = info.workUpper_[i_var] - info.workLower_[i_var];
                if basis.nonbasicFlag_[i_var] == kNonbasicFlagFalse {
                    continue;
                }
                if basis.nonbasicMove_[i_var] > 0 {
                    info.workValue_[i_var] = lower;
                } else if basis.nonbasicMove_[i_var] < 0 {
                    info.workValue_[i_var] = upper;
                }
            }
            for i_row in 0..num_row {
                let i_var = basis.basicIndex_[i_row] as usize;
                info.baseLower_[i_row] = info.workLower_[i_var];
                info.baseUpper_[i_row] = info.workUpper_[i_var];
            }
            info.bounds_perturbed = true;
            return;
        }
        debug_assert!(algorithm == SimplexAlgorithm::kDual);
        if solve_phase == kSolvePhase2 {
            return;
        }
        let inf = kHighsInf;
        let info = &mut self.info_;
        for i_col in 0..num_tot {
            if info.workLower_[i_col] == -inf && info.workUpper_[i_col] == inf {
                info.workLower_[i_col] = -1000.0;
                info.workUpper_[i_col] = 1000.0;
            } else if info.workLower_[i_col] == -inf {
                info.workLower_[i_col] = -1.0;
                info.workUpper_[i_col] = 0.0;
            } else if info.workUpper_[i_col] == inf {
                info.workLower_[i_col] = 0.0;
                info.workUpper_[i_col] = 1.0;
            } else {
                info.workLower_[i_col] = 0.0;
                info.workUpper_[i_col] = 0.0;
            }
            info.workRange_[i_col] = info.workUpper_[i_col] - info.workLower_[i_col];
        }
    }

    pub fn initialise_lp_col_cost(&mut self) {
        let cost_scale_factor = 2.0f64.powf(self.options().cost_scale_factor as f64);
        let sense = (self.lp_.sense_ as HighsInt) as f64;
        for i_col in 0..self.lp_.num_col_ as usize {
            self.info_.workCost_[i_col] = sense * cost_scale_factor * self.lp_.col_cost_[i_col];
            self.info_.workShift_[i_col] = 0.0;
        }
    }

    pub fn initialise_lp_row_cost(&mut self) {
        for i_col in self.lp_.num_col_ as usize..(self.lp_.num_col_ + self.lp_.num_row_) as usize {
            self.info_.workCost_[i_col] = 0.0;
            self.info_.workShift_[i_col] = 0.0;
        }
    }

    pub fn initialise_nonbasic_value_and_move(&mut self) {
        let num_tot = (self.lp_.num_col_ + self.lp_.num_row_) as usize;
        for i_var in 0..num_tot {
            if self.basis_.nonbasicFlag_[i_var] == 0 {
                self.basis_.nonbasicMove_[i_var] = kNonbasicMoveZe;
                continue;
            }
            let lower = self.info_.workLower_[i_var];
            let upper = self.info_.workUpper_[i_var];
            let original_move = self.basis_.nonbasicMove_[i_var];
            let (value, move_) = if lower == upper {
                (lower, kNonbasicMoveZe)
            } else if !highs_is_infinity(-lower) {
                if !highs_is_infinity(upper) {
                    if original_move == kNonbasicMoveUp {
                        (lower, kNonbasicMoveUp)
                    } else if original_move == kNonbasicMoveDn {
                        (upper, kNonbasicMoveDn)
                    } else {
                        (lower, kNonbasicMoveUp)
                    }
                } else {
                    (lower, kNonbasicMoveUp)
                }
            } else if !highs_is_infinity(upper) {
                (upper, kNonbasicMoveDn)
            } else {
                (0.0, kNonbasicMoveZe)
            };
            self.basis_.nonbasicMove_[i_var] = move_;
            self.info_.workValue_[i_var] = value;
        }
    }

    pub fn pivot_column_ftran(&mut self, i_col: HighsInt, col_aq: &mut HVector) {
        self.analysis_.simplex_timer_start(FtranClock);
        col_aq.clear();
        col_aq.pack_flag = true;
        self.lp_.a_matrix_.collect_aj(col_aq, i_col, 1.0);
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_before(kSimplexNlaFtran, col_aq, self.info_.col_aq_density);
        }
        self.nla().ftran(col_aq, self.info_.col_aq_density, self.analysis_.pointer_serial_factor_clocks());
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_after(kSimplexNlaFtran, col_aq);
        }
        let local_col_aq_density = col_aq.count as f64 / self.lp_.num_row_ as f64;
        let mut d = self.info_.col_aq_density;
        self.update_operation_result_density(local_col_aq_density, &mut d);
        self.info_.col_aq_density = d;
        self.analysis_.simplex_timer_stop(FtranClock);
    }

    pub fn unit_btran(&mut self, i_row: HighsInt, row_ep: &mut HVector) {
        self.analysis_.simplex_timer_start(BtranClock);
        row_ep.clear();
        row_ep.count = 1;
        row_ep.index[0] = i_row;
        row_ep.array[i_row as usize] = 1.0;
        row_ep.pack_flag = true;
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_before(kSimplexNlaBtranEp, row_ep, self.info_.row_ep_density);
        }
        self.nla().btran(row_ep, self.info_.row_ep_density, self.analysis_.pointer_serial_factor_clocks());
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_after(kSimplexNlaBtranEp, row_ep);
        }
        let local_row_ep_density = row_ep.count as f64 / self.lp_.num_row_ as f64;
        let mut d = self.info_.row_ep_density;
        self.update_operation_result_density(local_row_ep_density, &mut d);
        self.info_.row_ep_density = d;
        self.analysis_.simplex_timer_stop(BtranClock);
    }

    pub fn full_btran(&mut self, buffer: &mut HVector) {
        self.analysis_.simplex_timer_start(BtranFullClock);
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_before(kSimplexNlaBtranFull, buffer, self.info_.dual_col_density);
        }
        self.nla().btran(buffer, self.info_.dual_col_density, self.analysis_.pointer_serial_factor_clocks());
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_after(kSimplexNlaBtranFull, buffer);
        }
        let local_dual_col_density = buffer.count as f64 / self.lp_.num_row_ as f64;
        let mut d = self.info_.dual_col_density;
        self.update_operation_result_density(local_dual_col_density, &mut d);
        self.info_.dual_col_density = d;
        self.analysis_.simplex_timer_stop(BtranFullClock);
    }

    pub fn choose_price_technique(
        &self,
        price_strategy: HighsInt,
        row_ep_density: f64,
        use_col_price: &mut bool,
        use_row_price_w_switch: &mut bool,
    ) {
        let density_for_column_price_switch = 0.75;
        *use_col_price = (price_strategy == kSimplexPriceStrategyCol)
            || (price_strategy == kSimplexPriceStrategyRowSwitchColSwitch
                && row_ep_density > density_for_column_price_switch);
        *use_row_price_w_switch = price_strategy == kSimplexPriceStrategyRowSwitch
            || price_strategy == kSimplexPriceStrategyRowSwitchColSwitch;
    }

    /// Both callers clear result before pricing. Group short columns by length
    /// so independent dot products have the same trip count and no uneven tails.
    pub fn price_by_column(&mut self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        use crate::util::highs_sparse_matrix::kDebugReportAll;
        let matrix = &self.lp_.a_matrix_;
        let num_col = matrix.num_col_;
        let start = &matrix.start_[..];
        if quad_precision
            || debug_report >= kDebugReportAll
            || num_col < 512
            || start[num_col as usize] / num_col >= K_LONG_COLUMN
        {
            matrix.price_by_column(quad_precision, result, column, debug_report);
            return;
        }

        // Only column boundaries determine the groups. Read indices and values
        // from the current LP even when its column lengths have not changed.
        let start = &start[..num_col as usize + 1];
        if self.price_start_[..] != *start {
            self.price_start_.clear();
            self.price_start_.extend_from_slice(start);
            for group in self.price_columns_.iter_mut() {
                group.clear();
            }
            for col in 0..num_col {
                let length = start[col as usize + 1] - start[col as usize];
                self.price_columns_[(if length < K_LONG_COLUMN { length } else { K_LONG_COLUMN }) as usize].push(col);
            }
        }

        let index = &matrix.index_[..];
        let value = &matrix.value_[..];
        let x = &column.array[..];
        let y = &mut result.array[..];
        for group in self.price_columns_.iter() {
            for &col in group {
                let mut sum = 0.0;
                for i in start[col as usize] as usize..start[col as usize + 1] as usize {
                    sum += x[index[i] as usize] * value[i];
                }
                y[col as usize] = sum;
            }
        }

        // Pack in original column order, independent of the order of evaluation.
        let mut count: HighsInt = 0;
        let result_index = &mut result.index[..];
        for col in 0..num_col as usize {
            let keep = y[col].abs() > kHighsTiny;
            y[col] = if keep { y[col] } else { 0.0 };
            result_index[count as usize] = col as HighsInt;
            count += keep as HighsInt;
        }
        result.count = count;
    }

    pub fn tableau_row_price(&mut self, quad_precision: bool, row_ep: &HVector, row_ap: &mut HVector, debug_report: HighsInt) {
        self.analysis_.simplex_timer_start(PriceClock);
        let solver_num_row = self.lp_.num_row_;
        let solver_num_col = self.lp_.num_col_;
        let local_density = 1.0 * row_ep.count as f64 / solver_num_row as f64;
        let mut use_col_price = false;
        let mut use_row_price_w_switch = false;
        self.choose_price_technique(self.info_.price_strategy, local_density, &mut use_col_price, &mut use_row_price_w_switch);
        if self.analysis_.analyse_simplex_summary_data {
            if use_col_price {
                self.analysis_.operation_record_before(kSimplexNlaPriceAp, row_ep, 1.0);
                self.analysis_.num_col_price += 1;
            } else if use_row_price_w_switch {
                self.analysis_.operation_record_before(kSimplexNlaPriceAp, row_ep, self.info_.row_ep_density);
                self.analysis_.num_row_price_with_switch += 1;
            } else {
                self.analysis_.operation_record_before(kSimplexNlaPriceAp, row_ep, self.info_.row_ep_density);
                self.analysis_.num_row_price += 1;
            }
        }
        row_ap.clear();
        if use_col_price {
            self.price_by_column(quad_precision, row_ap, row_ep, debug_report);
        } else if use_row_price_w_switch {
            let switch_density = kHyperPriceDensity;
            self.ar_matrix_.price_by_row_with_switch(
                quad_precision,
                row_ap,
                row_ep,
                self.info_.row_ap_density,
                0,
                switch_density,
                debug_report,
            );
        } else {
            self.ar_matrix_.price_by_row(quad_precision, row_ap, row_ep, debug_report);
        }
        if use_col_price {
            for i_col in 0..solver_num_col as usize {
                row_ap.array[i_col] *= self.basis_.nonbasicFlag_[i_col] as f64;
            }
        }
        let local_row_ap_density = row_ap.count as f64 / solver_num_col as f64;
        let mut d = self.info_.row_ap_density;
        self.update_operation_result_density(local_row_ap_density, &mut d);
        self.info_.row_ap_density = d;
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_after(kSimplexNlaPriceAp, row_ap);
        }
        self.analysis_.simplex_timer_stop(PriceClock);
    }

    pub fn full_price(&mut self, full_col: &HVector, full_row: &mut HVector) {
        self.analysis_.simplex_timer_start(PriceFullClock);
        full_row.clear();
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_before(kSimplexNlaPriceFull, full_col, 1.0);
        }
        let quad_precision = false;
        self.price_by_column(quad_precision, full_row, full_col, kDebugReportOff);
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.operation_record_after(kSimplexNlaPriceFull, full_row);
        }
        self.analysis_.simplex_timer_stop(PriceFullClock);
    }

    pub fn compute_primal(&mut self) {
        self.analysis_.simplex_timer_start(ComputePrimalClock);
        let num_row = self.lp_.num_row_;
        let num_col = self.lp_.num_col_;
        let mut primal_col = std::mem::take(&mut self.compute_primal_col_);
        setup_buffer_for_dim(&mut primal_col, num_row);
        primal_col.clear();
        for i in 0..(num_col + num_row) as usize {
            if self.basis_.nonbasicFlag_[i] != 0 && self.info_.workValue_[i] != 0.0 {
                self.lp_.a_matrix_.collect_aj(&mut primal_col, i as HighsInt, self.info_.workValue_[i]);
            }
        }
        if primal_col.count != 0 {
            self.nla().ftran(&mut primal_col, self.info_.primal_col_density, self.analysis_.pointer_serial_factor_clocks());
            let local_primal_col_density = primal_col.count as f64 / num_row as f64;
            let mut d = self.info_.primal_col_density;
            self.update_operation_result_density(local_primal_col_density, &mut d);
            self.info_.primal_col_density = d;
        }
        for i in 0..num_row as usize {
            let i_col = self.basis_.basicIndex_[i] as usize;
            self.info_.baseValue_[i] = -primal_col.array[i];
            self.info_.baseLower_[i] = self.info_.workLower_[i_col];
            self.info_.baseUpper_[i] = self.info_.workUpper_[i_col];
        }
        self.compute_primal_col_ = primal_col;
        self.info_.num_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.info_.max_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.info_.sum_primal_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.analysis_.simplex_timer_stop(ComputePrimalClock);
    }

    pub fn compute_dual(&mut self) {
        self.analysis_.simplex_timer_start(ComputeDualClock);
        let num_row = self.lp_.num_row_;
        let num_col = self.lp_.num_col_ as usize;
        let mut dual_col = std::mem::take(&mut self.compute_dual_col_);
        setup_buffer_for_dim(&mut dual_col, num_row);
        dual_col.clear();
        for i_row in 0..num_row as usize {
            let b = self.basis_.basicIndex_[i_row] as usize;
            let value = self.info_.workCost_[b] + self.info_.workShift_[b];
            if value != 0.0 {
                dual_col.index[dual_col.count as usize] = i_row as HighsInt;
                dual_col.count += 1;
                dual_col.array[i_row] = value;
            }
        }
        let num_tot = num_col + num_row as usize;
        for i in 0..num_tot {
            self.info_.workDual_[i] = self.info_.workCost_[i] + self.info_.workShift_[i];
        }
        if dual_col.count != 0 {
            self.full_btran(&mut dual_col);
            let mut dual_row = std::mem::take(&mut self.compute_dual_row_);
            setup_buffer_for_dim(&mut dual_row, num_col as HighsInt);
            self.full_price(&dual_col, &mut dual_row);
            for i in 0..num_col {
                self.info_.workDual_[i] -= dual_row.array[i];
            }
            for i in num_col..num_tot {
                self.info_.workDual_[i] -= dual_col.array[i - num_col];
            }
            self.compute_dual_row_ = dual_row;
        }
        self.compute_dual_col_ = dual_col;
        self.info_.num_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.info_.max_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.info_.sum_dual_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.analysis_.simplex_timer_stop(ComputeDualClock);
    }

    pub fn compute_dual_for_tableau_column(&self, i_var: HighsInt, tableau_column: &HVector) -> f64 {
        let mut dual = self.info_.workCost_[i_var as usize];
        for i in 0..tableau_column.count as usize {
            let i_row = tableau_column.index[i] as usize;
            dual -= tableau_column.array[i_row] * self.info_.workCost_[self.basis_.basicIndex_[i_row] as usize];
        }
        dual
    }

    pub fn reinvert_on_numerical_trouble(
        &mut self,
        method_name: &str,
        numerical_trouble_measure: &mut f64,
        alpha_from_col: f64,
        alpha_from_row: f64,
        numerical_trouble_tolerance: f64,
    ) -> bool {
        let abs_alpha_from_col = alpha_from_col.abs();
        let abs_alpha_from_row = alpha_from_row.abs();
        let min_abs_alpha = f64_min(abs_alpha_from_col, abs_alpha_from_row);
        let abs_alpha_diff = (abs_alpha_from_col - abs_alpha_from_row).abs();
        *numerical_trouble_measure = abs_alpha_diff / min_abs_alpha;
        let update_count = self.info_.update_count;
        let numerical_trouble = *numerical_trouble_measure > numerical_trouble_tolerance;
        let reinvert = numerical_trouble && update_count > 0;
        self.debug_report_reinvert_on_numerical_trouble(
            method_name,
            *numerical_trouble_measure,
            alpha_from_col,
            alpha_from_row,
            numerical_trouble_tolerance,
            reinvert,
        );
        if reinvert {
            let current_pivot_threshold = self.info_.factor_pivot_threshold;
            let mut new_pivot_threshold = 0.0;
            if current_pivot_threshold < kDefaultPivotThreshold {
                new_pivot_threshold = f64_min(current_pivot_threshold * kPivotThresholdChangeFactor, kDefaultPivotThreshold);
            } else if current_pivot_threshold < kMaxPivotThreshold {
                if update_count < 10 {
                    new_pivot_threshold = f64_min(current_pivot_threshold * kPivotThresholdChangeFactor, kMaxPivotThreshold);
                }
            }
            if new_pivot_threshold != 0.0 {
                highs_log_user(
                    &self.options().log_options,
                    HighsLogType::kWarning,
                    &format!("   Increasing Markowitz threshold to {}\n", c_format_g(new_pivot_threshold, 6)),
                );
                self.info_.factor_pivot_threshold = new_pivot_threshold;
                self.simplex_nla_.set_pivot_threshold(new_pivot_threshold);
            }
        }
        reinvert
    }

    pub fn transform_for_update(&mut self, column: &mut HVector, row_ep: &mut HVector, variable_in: HighsInt, row_out: &mut HighsInt) {
        self.nla().transform_for_update(column, row_ep, variable_in, *row_out);
    }

    pub fn flip_bound(&mut self, i_col: HighsInt) {
        let i = i_col as usize;
        self.basis_.nonbasicMove_[i] = -self.basis_.nonbasicMove_[i];
        let move_ = self.basis_.nonbasicMove_[i];
        self.info_.workValue_[i] = if move_ == 1 { self.info_.workLower_[i] } else { self.info_.workUpper_[i] };
    }

    pub fn update_factor(&mut self, pivots: &[(&HVector, &HVector, HighsInt)], hint: &mut HighsInt) {
        self.analysis_.simplex_timer_start(UpdateFactorClock);
        let matrix = Self::factor_matrix(&self.lp_, &self.scaled_a_matrix_);
        self.simplex_nla_.update(pivots, hint, matrix, &self.basis_.basicIndex_);
        self.status_.has_invert = true;
        if self.info_.update_count >= self.info_.update_limit {
            *hint = kRebuildReasonUpdateLimitReached;
        }
        let reinvert_synthetic_clock = self.total_synthetic_tick_ >= self.build_synthetic_tick_;
        let performed_min_updates = self.info_.update_count >= kSyntheticTickReinversionMinUpdateCount;
        if reinvert_synthetic_clock && performed_min_updates {
            *hint = kRebuildReasonSyntheticClockSaysInvert;
        }
        self.analysis_.simplex_timer_stop(UpdateFactorClock);
        let alt_debug_level = self.options().highs_debug_level - 1;
        let debug_status = self.debug_nla_check_invert(&self.lp_, "HEkk::updateFactor", alt_debug_level);
        if debug_status == HighsDebugStatus::kError {
            *hint = kRebuildReasonPossiblySingularBasis;
        }
    }

    pub fn update_pivots(&mut self, variable_in: HighsInt, row_out: HighsInt, move_out: HighsInt) {
        self.analysis_.simplex_timer_start(UpdatePivotsClock);
        let variable_out = self.basis_.basicIndex_[row_out as usize];
        HighsHashHelpers::sparse_inverse_combine_index(&mut self.basis_.hash, variable_out);
        HighsHashHelpers::sparse_combine_index(&mut self.basis_.hash, variable_in);
        self.visited_basis_.insert(self.basis_.hash, ());

        let vi = variable_in as usize;
        let vo = variable_out as usize;
        let ro = row_out as usize;
        let info = &mut self.info_;
        let basis = &mut self.basis_;
        basis.basicIndex_[ro] = variable_in;
        basis.nonbasicFlag_[vi] = 0;
        basis.nonbasicMove_[vi] = 0;
        info.baseLower_[ro] = info.workLower_[vi];
        info.baseUpper_[ro] = info.workUpper_[vi];

        basis.nonbasicFlag_[vo] = 1;
        if info.workLower_[vo] == info.workUpper_[vo] {
            info.workValue_[vo] = info.workLower_[vo];
            basis.nonbasicMove_[vo] = 0;
        } else if move_out == -1 {
            info.workValue_[vo] = info.workLower_[vo];
            basis.nonbasicMove_[vo] = 1;
        } else {
            info.workValue_[vo] = info.workUpper_[vo];
            basis.nonbasicMove_[vo] = -1;
        }
        let nw_value = info.workValue_[vo];
        let vr_dual = info.workDual_[vo];
        let dl_dual_objective_value = nw_value * vr_dual;
        info.updated_dual_objective_value += dl_dual_objective_value;
        info.update_count += 1;
        if variable_out < self.lp_.num_col_ {
            info.num_basic_logicals += 1;
        }
        if variable_in < self.lp_.num_col_ {
            info.num_basic_logicals -= 1;
        }
        self.status_.has_invert = false;
        self.status_.has_fresh_invert = false;
        self.status_.has_fresh_rebuild = false;
        self.analysis_.simplex_timer_stop(UpdatePivotsClock);
    }

    pub fn is_bad_basis_change(
        &mut self,
        algorithm: SimplexAlgorithm,
        variable_in: HighsInt,
        row_out: HighsInt,
        rebuild_reason: HighsInt,
    ) -> bool {
        if rebuild_reason != 0 {
            return false;
        }
        if variable_in == -1 || row_out == -1 {
            return false;
        }
        let mut currhash = self.basis_.hash;
        let variable_out = self.basis_.basicIndex_[row_out as usize];
        HighsHashHelpers::sparse_inverse_combine_index(&mut currhash, variable_out);
        HighsHashHelpers::sparse_combine_index(&mut currhash, variable_in);

        let mut cycling_detected = false;
        let posible_cycling = self.visited_basis_.find(&currhash).is_some();
        if posible_cycling {
            if self.iteration_count_ == self.previous_iteration_cycling_detected.wrapping_add(1) {
                cycling_detected = true;
            } else {
                self.previous_iteration_cycling_detected = self.iteration_count_;
            }
        }
        if cycling_detected {
            if algorithm == SimplexAlgorithm::kDual {
                self.analysis_.num_dual_cycling_detections += 1;
            } else {
                self.analysis_.num_primal_cycling_detections += 1;
            }
            crate::highs_log_dev!(
                &self.options().log_options,
                HighsLogType::kWarning,
                " basis change ({} out; {} in) is bad\n", variable_out, variable_in,
            );
            self.add_bad_basis_change(row_out, variable_out, variable_in, BadBasisChangeReason::kCycling, true);
            return true;
        } else {
            for change in self.bad_basis_change_.iter_mut() {
                if change.variable_out == variable_out && change.variable_in == variable_in && change.row_out == row_out {
                    change.taboo = true;
                    return true;
                }
            }
        }
        false
    }

    pub fn update_matrix(&mut self, variable_in: HighsInt, variable_out: HighsInt) {
        self.analysis_.simplex_timer_start(UpdateMatrixClock);
        self.ar_matrix_.update(variable_in, variable_out, &self.lp_.a_matrix_);
        self.analysis_.simplex_timer_stop(UpdateMatrixClock);
    }
}

/// Set up the buffer only if its dimension has changed
fn setup_buffer_for_dim(buffer: &mut HVector, dim: HighsInt) {
    if buffer.array.len() != dim as usize {
        buffer.setup(dim);
    }
}

// HEkk.cpp, from computeInfeasibilitiesForReporting() to the end, and solve().
impl HEkk {
    pub fn solve(&mut self, callback: &mut HighsCallback, force_phase2: bool) -> HighsStatus {
        self.debug_initialise();
        self.initialise_analysis();
        self.initialise_control();

        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_start(SimplexTotalClock);
        }
        self.dual_simplex_cleanup_level_ = 0;
        self.dual_simplex_phase1_cleanup_level_ = 0;
        self.previous_iteration_cycling_detected = -kHighsIInf;

        self.initialise_for_solve();

        let matrix = Self::factor_matrix(&self.lp_, &self.scaled_a_matrix_);
        let simplex_nla_status = self.nla().debug_check_data(self.options(), matrix, "Before HEkk::solve()");
        let simplex_nla_ok = simplex_nla_status == HighsDebugStatus::kOk;
        if !simplex_nla_ok {
            highs_log_user(&self.options().log_options, HighsLogType::kError, "Error in simplex NLA data\n");
            debug_assert!(simplex_nla_ok);
            return self.return_from_ekk_solve(HighsStatus::kError);
        }
        debug_assert!(self.status_.has_basis);
        debug_assert!(self.status_.has_invert);
        debug_assert!(self.status_.initialised_for_solve);
        if self.model_status_ == HighsModelStatus::kOptimal {
            return self.return_from_ekk_solve(HighsStatus::kOk);
        }

        let mut return_status = HighsStatus::kOk;
        let mut call_status;
        let algorithm_name;
        self.clear_ray_records();
        self.info_.allow_cost_shifting = true;
        self.info_.allow_cost_perturbation = true;
        self.info_.allow_bound_perturbation = true;

        let options = &self.options_;
        HEkk::choose_simplex_strategy_threads(options, &mut self.info_);
        let simplex_strategy = self.info_.simplex_strategy;
        let log_options = &options.log_options;

        if simplex_strategy == kSimplexStrategyPrimal {
            algorithm_name = "primal";
            report_simplex_phase_iterations(log_options, self.iteration_count_, &mut self.info_, true);
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!("Using {}\n", self.simplex_strategy_to_string(kSimplexStrategyPrimal)),
            );
            let mut primal_solver = HEkkPrimal::new(self);
            call_status = primal_solver.solve(self, callback, force_phase2);
            debug_assert!(self.called_return_from_solve_);
            return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "HEkkPrimal::solve");
        } else {
            algorithm_name = "dual";
            report_simplex_phase_iterations(log_options, self.iteration_count_, &mut self.info_, true);
            if simplex_strategy == kSimplexStrategyDualTasks {
                highs_log_user(
                    log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Using {} with concurrency of {}\n",
                        self.simplex_strategy_to_string(kSimplexStrategyDualTasks),
                        self.info_.num_concurrency
                    ),
                );
            } else if simplex_strategy == kSimplexStrategyDualMulti {
                highs_log_user(
                    log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Using {} with concurrency of {}\n",
                        self.simplex_strategy_to_string(kSimplexStrategyDualMulti),
                        self.info_.num_concurrency
                    ),
                );
            } else {
                debug_assert!(simplex_strategy == kSimplexStrategyChoose || simplex_strategy == kSimplexStrategyDual);
                let parallel_on = options.parallel == kHighsOnString;
                let mut ss = format!(
                    "Choosing to use {}{}",
                    if parallel_on { "serial " } else { "" },
                    self.simplex_strategy_to_string(kSimplexStrategyDual)
                );
                if parallel_on {
                    ss.push_str(" despite setting parallel = on\n");
                    ss.push_str(&format!(
                        "To force parallel dual simplex, set simplex_strategy to kSimplexStrategyDualTasks = {} or (preferably) kSimplexStrategyDualMulti = {}\n",
                        kSimplexStrategyDualTasks, kSimplexStrategyDualMulti
                    ));
                }
                highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", ss));
                highs_log_user(
                    log_options,
                    HighsLogType::kInfo,
                    &format!("Using {}\n", self.simplex_strategy_to_string(kSimplexStrategyDual)),
                );
            }
            let mut dual_solver = HEkkDual::new(self);
            call_status = dual_solver.solve(self, callback, force_phase2);
            dual_solver.release_workspace(self);
            drop(dual_solver);
            debug_assert!(self.called_return_from_solve_);
            return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "HEkkDual::solve");

            if self.model_status_ == HighsModelStatus::kUnboundedOrInfeasible && !self.options_.allow_unbounded_or_infeasible {
                let mut primal_solver = HEkkPrimal::new(self);
                call_status = primal_solver.solve(self, callback, false);
                drop(primal_solver);
                debug_assert!(self.called_return_from_solve_);
                return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "HEkkPrimal::solve");
            }
        }

        let log_options = &self.options_.log_options;
        report_simplex_phase_iterations(log_options, self.iteration_count_, &mut self.info_, false);
        if return_status == HighsStatus::kError {
            return self.return_from_ekk_solve(return_status);
        }
        if log_dev_enabled(log_options) {
            crate::highs_log_dev!(
                log_options,
                HighsLogType::kInfo,
                "{} simplex solver returns {} primal and {} dual infeasibilities: Status {}\n",
                algorithm_name,
                self.info_.num_primal_infeasibilities,
                self.info_.num_dual_infeasibilities,
                util_model_status_to_string(self.model_status_),
            );
        }
        debug_assert!(self.model_status_ != HighsModelStatus::kNotset);
        if self.analysis_.analyse_simplex_summary_data {
            self.analysis_.summary_report();
        }
        if self.analysis_.analyse_factor_data {
            self.analysis_.report_invert_form_data();
        }
        if self.analysis_.analyse_factor_time {
            self.analysis_.report_factor_timer();
        }
        self.return_from_ekk_solve(return_status)
    }

    pub fn compute_infeasibilities_for_reporting(&mut self, algorithm: SimplexAlgorithm, solve_phase: HighsInt) {
        if algorithm == SimplexAlgorithm::kPrimal {
            self.compute_simplex_infeasible();
        } else {
            self.compute_simplex_primal_infeasible();
            if solve_phase == kSolvePhase1 {
                self.compute_simplex_lp_dual_infeasible();
            } else {
                self.compute_simplex_dual_infeasible();
            }
        }
    }

    pub fn compute_simplex_infeasible(&mut self) {
        self.compute_simplex_primal_infeasible();
        self.compute_simplex_dual_infeasible();
    }

    pub fn compute_simplex_dual_infeasible(&mut self) {
        self.analysis_.simplex_timer_start(ComputeDuIfsClock);
        let tol = self.options().dual_feasibility_tolerance;
        let mut num: HighsInt = 0;
        let mut max: f64 = 0.0;
        let mut sum: f64 = 0.0;
        for i_col in 0..(self.lp_.num_col_ + self.lp_.num_row_) as usize {
            if self.basis_.nonbasicFlag_[i_col] == 0 {
                continue;
            }
            let dual = self.info_.workDual_[i_col];
            let lower = self.info_.workLower_[i_col];
            let upper = self.info_.workUpper_[i_col];
            let dual_infeasibility = if highs_is_infinity(-lower) && highs_is_infinity(upper) {
                dual.abs()
            } else {
                -(self.basis_.nonbasicMove_[i_col] as f64) * dual
            };
            if dual_infeasibility > 0.0 {
                if dual_infeasibility >= tol {
                    num += 1;
                }
                max = f64_max(dual_infeasibility, max);
                sum += dual_infeasibility;
            }
        }
        self.info_.num_dual_infeasibilities = num;
        self.info_.max_dual_infeasibility = max;
        self.info_.sum_dual_infeasibilities = sum;
        self.analysis_.simplex_timer_stop(ComputeDuIfsClock);
    }

    pub fn compute_simplex_lp_dual_infeasible(&mut self) {
        let tol = self.options().dual_feasibility_tolerance;
        let mut num: HighsInt = 0;
        let mut max: f64 = 0.0;
        let mut sum: f64 = 0.0;
        let mut tally = |dual: f64, lower: f64, upper: f64| {
            let dual_infeasibility = if highs_is_infinity(upper) {
                if highs_is_infinity(-lower) { dual.abs() } else { -dual }
            } else if highs_is_infinity(-lower) {
                dual
            } else {
                0.0
            };
            if dual_infeasibility > 0.0 {
                if dual_infeasibility >= tol {
                    num += 1;
                }
                max = f64_max(dual_infeasibility, max);
                sum += dual_infeasibility;
            }
        };
        let num_col = self.lp_.num_col_ as usize;
        for i_col in 0..num_col {
            if self.basis_.nonbasicFlag_[i_col] == 0 {
                continue;
            }
            tally(self.info_.workDual_[i_col], self.lp_.col_lower_[i_col], self.lp_.col_upper_[i_col]);
        }
        for i_row in 0..self.lp_.num_row_ as usize {
            let i_var = num_col + i_row;
            if self.basis_.nonbasicFlag_[i_var] == 0 {
                continue;
            }
            tally(-self.info_.workDual_[i_var], self.lp_.row_lower_[i_row], self.lp_.row_upper_[i_row]);
        }
        self.analysis_.num_dual_phase_1_lp_dual_infeasibility = num;
        self.analysis_.max_dual_phase_1_lp_dual_infeasibility = max;
        self.analysis_.sum_dual_phase_1_lp_dual_infeasibility = sum;
    }

    pub fn invalidate_primal_max_sum_infeasibility_record(&mut self) {
        self.info_.max_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.info_.sum_primal_infeasibilities = kHighsIllegalInfeasibilityMeasure;
    }

    pub fn invalidate_primal_infeasibility_record(&mut self) {
        self.info_.num_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.invalidate_primal_max_sum_infeasibility_record();
    }

    pub fn invalidate_dual_max_sum_infeasibility_record(&mut self) {
        self.info_.max_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.info_.sum_dual_infeasibilities = kHighsIllegalInfeasibilityMeasure;
    }

    pub fn invalidate_dual_infeasibility_record(&mut self) {
        self.info_.num_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.invalidate_dual_max_sum_infeasibility_record();
    }

    pub fn bailout(&mut self, callback: &mut HighsCallback) -> bool {
        let options = &self.options_;
        if self.solve_bailout_ {
            debug_assert!(matches!(
                self.model_status_,
                HighsModelStatus::kTimeLimit
                    | HighsModelStatus::kIterationLimit
                    | HighsModelStatus::kObjectiveBound
                    | HighsModelStatus::kObjectiveTarget
            ));
        } else if options.time_limit < kHighsInf && self.analysis_.timer_.read(0) > options.time_limit {
            self.solve_bailout_ = true;
            self.model_status_ = HighsModelStatus::kTimeLimit;
        } else if self.iteration_count_ >= options.simplex_iteration_limit {
            self.solve_bailout_ = true;
            self.model_status_ = HighsModelStatus::kIterationLimit;
        } else if options.simplex_work_limit < kHighsInf
            && self.cumulative_synthetic_tick_ + self.total_synthetic_tick_ >= options.simplex_work_limit
        {
            // A budget in synthetic ticks, which are counts, so the stop is
            // deterministic. It is reported as an iteration limit
            self.solve_bailout_ = true;
            self.model_status_ = HighsModelStatus::kIterationLimit;
        } else if callback.callback_active(kCallbackSimplexInterrupt)
            && self.iteration_count_ > self.info_.last_callback_iteration_count
            && self.iteration_count_ % options.simplex_callback_frequency == 0
        {
            callback.clear_highs_callback_output();
            callback.data_out.simplex_iteration_count = self.iteration_count_;
            if callback.callback_action(kCallbackSimplexInterrupt, "Simplex interrupt") {
                highs_log_dev(&options.log_options, HighsLogType::kInfo, "User interrupt\n");
                self.solve_bailout_ = true;
                self.model_status_ = HighsModelStatus::kInterrupt;
            }
            self.info_.last_callback_iteration_count = self.iteration_count_;
        }
        self.solve_bailout_
    }

    pub fn return_from_ekk_solve(&mut self, return_status: HighsStatus) -> HighsStatus {
        if self.analysis_.analyse_simplex_time {
            self.analysis_.simplex_timer_stop(SimplexTotalClock);
        }
        if self.debug_solve_report_ {
            self.debug_reporting(1, kHighsLogDevLevelInfo);
        }
        if self.time_report_ {
            self.time_reporting(1);
        }
        if self.analysis_.analyse_simplex_time {
            self.analysis_.report_simplex_timer();
        }
        self.simplex_stats_.valid = true;
        self.simplex_stats_.iteration_count += self.iteration_count_;
        self.simplex_stats_.last_invert_num_el = self.simplex_nla_.factor_.invert_num_el;
        self.simplex_stats_.last_factored_basis_num_el = self.simplex_nla_.factor_.basis_matrix_num_el;
        self.simplex_stats_.col_aq_density = self.analysis_.col_aq_density;
        self.simplex_stats_.row_ep_density = self.analysis_.row_ep_density;
        self.simplex_stats_.row_ap_density = self.analysis_.row_ap_density;
        self.simplex_stats_.row_DSE_density = self.analysis_.row_DSE_density;
        return_status
    }

    pub fn return_from_solve(&mut self, return_status: HighsStatus) -> HighsStatus {
        if self.solve_bailout_ {
            debug_assert!(matches!(
                self.model_status_,
                HighsModelStatus::kTimeLimit
                    | HighsModelStatus::kIterationLimit
                    | HighsModelStatus::kObjectiveBound
                    | HighsModelStatus::kObjectiveTarget
                    | HighsModelStatus::kInterrupt
            ));
        }
        debug_assert!(!self.called_return_from_solve_);
        self.called_return_from_solve_ = true;
        self.info_.valid_backtracking_basis_ = false;
        self.return_primal_solution_status_ = kSolutionStatusNone;
        self.return_dual_solution_status_ = kSolutionStatusNone;
        if return_status == HighsStatus::kError {
            return return_status;
        }
        debug_assert!(self.status_.has_invert);
        if self.model_status_ != HighsModelStatus::kOptimal {
            self.invalidate_primal_infeasibility_record();
            self.invalidate_dual_infeasibility_record();
        }
        debug_assert!(self.exit_algorithm_ != SimplexAlgorithm::kNone);
        match self.model_status_ {
            HighsModelStatus::kOptimal => {
                self.return_primal_solution_status_ = if self.info_.num_primal_infeasibilities != 0 {
                    kSolutionStatusInfeasible
                } else {
                    kSolutionStatusFeasible
                };
                self.return_dual_solution_status_ = if self.info_.num_dual_infeasibilities != 0 {
                    kSolutionStatusInfeasible
                } else {
                    kSolutionStatusFeasible
                };
            }
            HighsModelStatus::kInfeasible => {
                debug_assert!(!self.info_.bounds_shifted);
                debug_assert!(!self.info_.bounds_perturbed);
                if self.exit_algorithm_ == SimplexAlgorithm::kPrimal {
                    self.initialise_cost(SimplexAlgorithm::kDual, kSolvePhase2, false);
                    self.compute_dual();
                }
                self.compute_simplex_infeasible();
                debug_assert!(self.info_.num_primal_infeasibilities > 0);
            }
            HighsModelStatus::kUnboundedOrInfeasible => {
                debug_assert!(self.exit_algorithm_ == SimplexAlgorithm::kDual);
                debug_assert!(!self.info_.costs_shifted);
                debug_assert!(!self.info_.costs_perturbed);
                self.initialise_bound(SimplexAlgorithm::kDual, kSolvePhase2, false);
                self.compute_primal();
                self.compute_simplex_infeasible();
                debug_assert!(self.info_.num_dual_infeasibilities > 0);
            }
            HighsModelStatus::kUnbounded => {
                debug_assert!(self.exit_algorithm_ == SimplexAlgorithm::kPrimal);
                self.compute_simplex_infeasible();
                debug_assert!(self.info_.num_primal_infeasibilities == 0);
            }
            HighsModelStatus::kObjectiveBound
            | HighsModelStatus::kObjectiveTarget
            | HighsModelStatus::kTimeLimit
            | HighsModelStatus::kIterationLimit
            | HighsModelStatus::kInterrupt
            | HighsModelStatus::kUnknown => {
                self.initialise_bound(SimplexAlgorithm::kDual, kSolvePhase2, false);
                self.initialise_nonbasic_value_and_move();
                self.compute_primal();
                self.initialise_cost(SimplexAlgorithm::kDual, kSolvePhase2, false);
                self.compute_dual();
                self.compute_simplex_infeasible();
            }
            _ => {
                let log_options = &self.options().log_options;
                if log_dev_enabled(log_options) {
                    crate::highs_log_dev!(
                        log_options,
                        HighsLogType::kError,
                        "{} simplex solver returns status {}\n",
                        if self.exit_algorithm_ == SimplexAlgorithm::kPrimal { "primal" } else { "dual" },
                        util_model_status_to_string(self.model_status_),
                    );
                }
                return HighsStatus::kError;
            }
        }
        self.zero_basic_duals();
        debug_assert!(self.info_.num_primal_infeasibilities >= 0);
        debug_assert!(self.info_.num_dual_infeasibilities >= 0);
        self.return_primal_solution_status_ =
            if self.info_.num_primal_infeasibilities == 0 { kSolutionStatusFeasible } else { kSolutionStatusInfeasible };
        self.return_dual_solution_status_ =
            if self.info_.num_dual_infeasibilities == 0 { kSolutionStatusFeasible } else { kSolutionStatusInfeasible };
        debug_assert!(self.debug_no_shifts_or_perturbations());
        self.compute_primal_objective_value();
        if self.options().log_dev_level == 0 {
            self.analysis_.user_invert_report(true);
        }
        return_status
    }


    pub fn initialise_analysis(&mut self) {
        let options = &self.options_;
        self.analysis_.setup(&self.lp_name_, &self.lp_, options, self.iteration_count_);
    }

    pub fn rebuild_reason(&self, rebuild_reason: HighsInt) -> String {
        let s = match rebuild_reason {
            r if r == kRebuildReasonCleanup => "Perturbation cleanup",
            r if r == kRebuildReasonNo => "No reason",
            r if r == kRebuildReasonUpdateLimitReached => "Update limit reached",
            r if r == kRebuildReasonSyntheticClockSaysInvert => "Synthetic clock",
            r if r == kRebuildReasonPossiblyOptimal => "Possibly optimal",
            r if r == kRebuildReasonPossiblyPhase1Feasible => "Possibly phase 1 feasible",
            r if r == kRebuildReasonPossiblyPrimalUnbounded => "Possibly primal unbounded",
            r if r == kRebuildReasonPossiblyDualUnbounded => "Possibly dual unbounded",
            r if r == kRebuildReasonPossiblySingularBasis => "Possibly singular basis",
            r if r == kRebuildReasonPrimalInfeasibleInPrimalSimplex => "Primal infeasible in primal simplex",
            r if r == kRebuildReasonChooseColumnFail => "Choose column failure",
            r if r == kRebuildReasonExcessivePrimalValue => "Excessive primal value",
            _ => {
                debug_assert!(1 == 0);
                "Unidentified"
            }
        };
        s.to_string()
    }



    pub fn factor_solve_error(&mut self) -> f64 {
        let num_col = self.lp_.num_col_;
        let num_row = self.lp_.num_row_;
        let mut btran_rhs = std::mem::take(&mut self.factor_btran_rhs_);
        let mut ftran_rhs = std::mem::take(&mut self.factor_ftran_rhs_);
        btran_rhs.setup_fresh(num_row);
        ftran_rhs.setup_fresh(num_row);
        let mut random = HighsRandom::new(1);
        ftran_rhs.clear();
        let ideal_solution_num_nz: HighsInt = 50;
        let solution_num_nz = std::cmp::min(ideal_solution_num_nz, (num_row + 1) / 2);
        debug_assert!(solution_num_nz > 0);
        let mut solution_value: Vec<f64> = Vec::new();
        let mut solution_index: Vec<HighsInt> = Vec::new();
        let mut solution_nonzero = vec![0i8; num_row as usize];
        loop {
            let i_row = random.integer_sup(num_row);
            debug_assert!(i_row < num_row);
            if solution_nonzero[i_row as usize] != 0 {
                continue;
            }
            let value = random.fraction();
            solution_value.push(value);
            solution_index.push(i_row);
            solution_nonzero[i_row as usize] = 1;
            let i_col = self.basis_.basicIndex_[i_row as usize];
            self.lp_.a_matrix_.collect_aj(&mut ftran_rhs, i_col, value);
            if solution_value.len() as HighsInt == solution_num_nz {
                break;
            }
        }
        btran_rhs.clear();
        let mut btran_scattered_rhs = vec![0.0f64; (num_col + num_row) as usize];
        let ar = &self.ar_matrix_;
        for i_x in 0..solution_value.len() {
            let i_row = solution_index[i_x] as usize;
            for i_el in ar.p_end_[i_row] as usize..ar.start_[i_row + 1] as usize {
                let i_col = ar.index_[i_el] as usize;
                btran_scattered_rhs[i_col] += ar.value_[i_el] * solution_value[i_x];
            }
            let i_col = num_col as usize + i_row;
            if self.basis_.nonbasicFlag_[i_col] == 0 {
                btran_scattered_rhs[i_col] = solution_value[i_x];
            }
        }
        for i_row in 0..num_row as usize {
            let i_col = self.basis_.basicIndex_[i_row] as usize;
            if btran_scattered_rhs[i_col] == 0.0 {
                continue;
            }
            btran_rhs.array[i_row] = btran_scattered_rhs[i_col];
            btran_rhs.index[btran_rhs.count as usize] = i_row as HighsInt;
            btran_rhs.count += 1;
        }
        let expected_density = solution_num_nz as f64 * self.info_.col_aq_density;
        self.nla().ftran(&mut ftran_rhs, expected_density, None);
        self.nla().btran(&mut btran_rhs, expected_density, None);
        let mut ftran_solution_error = 0.0;
        for i_x in 0..solution_value.len() {
            ftran_solution_error = f64_max(
                (ftran_rhs.array[solution_index[i_x] as usize] - solution_value[i_x]).abs(),
                ftran_solution_error,
            );
        }
        let mut btran_solution_error = 0.0;
        for i_x in 0..solution_value.len() {
            btran_solution_error = f64_max(
                (btran_rhs.array[solution_index[i_x] as usize] - solution_value[i_x]).abs(),
                btran_solution_error,
            );
        }
        self.factor_btran_rhs_ = btran_rhs;
        self.factor_ftran_rhs_ = ftran_rhs;
        f64_max(ftran_solution_error, btran_solution_error)
    }

    pub fn clear_bad_basis_change(&mut self, reason: BadBasisChangeReason) {
        if reason == BadBasisChangeReason::kAll {
            self.bad_basis_change_.clear();
        } else {
            // remove_if keeps the order of the rest, as retain does
            self.bad_basis_change_.retain(|record| record.reason != reason);
        }
    }

    pub fn update_bad_basis_change(&mut self, col_aq: &HVector, theta_primal: f64) {
        if !self.bad_basis_change_.is_empty() {
            let tol = self.options().primal_feasibility_tolerance;
            self.bad_basis_change_
                .retain(|record| !((col_aq.array[record.row_out as usize] * theta_primal).abs() >= tol));
        }
    }

    pub fn add_bad_basis_change(
        &mut self,
        row_out: HighsInt,
        variable_out: HighsInt,
        variable_in: HighsInt,
        reason: BadBasisChangeReason,
        taboo: bool,
    ) -> HighsInt {
        debug_assert!(0 <= row_out && row_out <= self.lp_.num_row_);
        debug_assert!(0 <= variable_out && variable_out <= self.lp_.num_col_ + self.lp_.num_row_);
        let mut bad_basis_change_num: HighsInt = -1;
        for (ix, record) in self.bad_basis_change_.iter().enumerate() {
            if record.row_out == row_out
                && record.variable_out == variable_out
                && record.variable_in == variable_in
                && record.reason == reason
            {
                bad_basis_change_num = ix as HighsInt;
                break;
            }
        }
        if bad_basis_change_num < 0 {
            let record = HighsSimplexBadBasisChangeRecord {
                taboo,
                row_out,
                variable_out,
                variable_in,
                reason,
                ..Default::default()
            };
            self.bad_basis_change_.push(record);
            bad_basis_change_num = self.bad_basis_change_.len() as HighsInt - 1;
        } else {
            self.bad_basis_change_[bad_basis_change_num as usize].taboo = taboo;
        }
        bad_basis_change_num
    }

    pub fn clear_bad_basis_change_taboo_flag(&mut self) {
        for change in self.bad_basis_change_.iter_mut() {
            change.taboo = false;
        }
    }

    pub fn taboo_bad_basis_change(&self) -> bool {
        self.bad_basis_change_.iter().any(|change| change.taboo)
    }

    pub fn apply_taboo_row_out(&mut self, values: &mut [f64], overwrite_with: f64) {
        debug_assert!(values.len() >= self.lp_.num_row_ as usize);
        for change in self.bad_basis_change_.iter_mut() {
            if change.taboo {
                let i_row = change.row_out as usize;
                change.save_value = values[i_row];
                values[i_row] = overwrite_with;
            }
        }
    }

    pub fn unapply_taboo_row_out(&mut self, values: &mut [f64]) {
        for change in self.bad_basis_change_.iter().rev() {
            if change.taboo {
                values[change.row_out as usize] = change.save_value;
            }
        }
    }

    pub fn apply_taboo_variable_in(&mut self, values: &mut [f64], overwrite_with: f64) {
        debug_assert!(values.len() >= (self.lp_.num_col_ + self.lp_.num_row_) as usize);
        for change in self.bad_basis_change_.iter_mut() {
            if change.taboo {
                let i_col = change.variable_in as usize;
                change.save_value = values[i_col];
                values[i_col] = overwrite_with;
            }
        }
    }

    pub fn unapply_taboo_variable_in(&mut self, values: &mut [f64]) {
        for change in self.bad_basis_change_.iter().rev() {
            if change.taboo {
                values[change.variable_in as usize] = change.save_value;
            }
        }
    }

    pub fn logical_basis(&self) -> bool {
        for i_row in 0..self.lp_.num_row_ as usize {
            if self.basis_.basicIndex_[i_row] < self.lp_.num_col_ {
                return false;
            }
        }
        true
    }

    /// proofOfPrimalInfeasibility(): to be called from outside HEkk when row_ep is not known
    pub fn proof_of_primal_infeasibility(&mut self) -> bool {
        debug_assert!(self.dual_ray_record_.index >= 0);
        let move_out = self.dual_ray_record_.sign;
        let row_out = self.dual_ray_record_.index;
        let mut row_ep = HVector::default();
        row_ep.setup(self.lp_.num_row_);
        self.unit_btran(row_out, &mut row_ep);
        self.proof_of_primal_infeasibility_with(&mut row_ep, move_out, row_out)
    }

    /// proofOfPrimalInfeasibility(row_ep, move_out, row_out): from inside HEkkDual.
    pub fn proof_of_primal_infeasibility_with(&mut self, row_ep: &mut HVector, move_out: HighsInt, _row_out: HighsInt) -> bool {
        let debug_product_report = kDebugReportOff;
        let debug = self.debug_iteration_report_;
        let mut zeroed = [(0, 0.0); 3];
        let mut report_zeroed = |kind: usize, row: usize, value: f64| {
            let (count, max) = &mut zeroed[kind];
            if debug && *count < 25 && *max < value.abs() {
                let reason = ["being small in contribution", "infinite lower bound", "infinite upper bound"][kind];
                println!("Zeroed row_ep.array[{row:6}] = {:>11} due to {reason}", c_format_g(value, 4));
                *count += 1;
                *max = value.abs();
            }
        };
        let use_row_wise_matrix = self.status_.has_ar_matrix;
        let small_matrix_value = self.options().small_matrix_value;
        let mut proof_lower = HighsCDouble::from(0.0);
        for i_x in 0..row_ep.count as usize {
            let i_row = row_ep.index[i_x] as usize;
            let row_ep_value = row_ep.array[i_row];
            debug_assert!(row_ep_value != 0.0);
            if (row_ep_value * self.get_max_abs_row_value(i_row as HighsInt)).abs() <= small_matrix_value {
                report_zeroed(0, i_row, row_ep_value);
                row_ep.array[i_row] = 0.0;
                continue;
            }
            row_ep.array[i_row] *= move_out as f64;
            let row_bound;
            if row_ep.array[i_row] > 0.0 {
                row_bound = self.lp_.row_lower_[i_row];
                if highs_is_infinity(-row_bound) {
                    report_zeroed(1, i_row, row_ep_value);
                    row_ep.array[i_row] = 0.0;
                    continue;
                }
            } else {
                row_bound = self.lp_.row_upper_[i_row];
                if highs_is_infinity(row_bound) {
                    report_zeroed(2, i_row, row_ep_value);
                    row_ep.array[i_row] = 0.0;
                    continue;
                }
            }
            proof_lower += row_ep.array[i_row] * row_bound;
        }
        self.proof_value_.clear();
        self.proof_index_.clear();
        let mut proof_value = std::mem::take(&mut self.proof_value_);
        let mut proof_index = std::mem::take(&mut self.proof_index_);
        if use_row_wise_matrix {
            self.ar_matrix_.product_transpose_quad_sparse(&mut proof_value, &mut proof_index, row_ep, debug_product_report);
        } else {
            self.lp_.a_matrix_.product_transpose_quad_sparse(&mut proof_value, &mut proof_index, row_ep, debug_product_report);
        }
        let proof_num_nz = proof_index.len();
        if debug {
            self.simplex_nla_.report_array_offset("Row e_p", self.lp_.num_col_, row_ep, true);
            self.simplex_nla_.report_vector("Proof", proof_num_nz as HighsInt, &proof_value, &proof_index, true);
            println!("HEkk::proofOfPrimalInfeasibility row_ep.count = {}; proof_num_nz = {proof_num_nz}; row_ep_scale = 0", row_ep.count);
            let (mut count, mut max) = (0, 0.0);
            for (i, &col) in proof_index.iter().enumerate() {
                let value = proof_value[i];
                if self.basis_.nonbasicFlag_[col as usize] == 0 && max < value.abs() && count < 25 {
                    println!("Proof entry {i:6} (Column {col:6}) is basic with value {:>11}", c_format_g(value, 4));
                    max = value.abs();
                    count += 1;
                }
            }
        }
        let mut implied_upper = HighsCDouble::from(0.0);
        let mut sum_inf = HighsCDouble::from(0.0);
        for i in 0..proof_num_nz {
            let i_col = proof_index[i] as usize;
            let value = proof_value[i];
            if value > 0.0 {
                if highs_is_infinity(self.lp_.col_upper_[i_col]) {
                    sum_inf += value;
                    if sum_inf > small_matrix_value {
                        break;
                    }
                    continue;
                }
                implied_upper += value * self.lp_.col_upper_[i_col];
            } else {
                if highs_is_infinity(-self.lp_.col_lower_[i_col]) {
                    sum_inf += -value;
                    if sum_inf > small_matrix_value {
                        break;
                    }
                    continue;
                }
                implied_upper += value * self.lp_.col_lower_[i_col];
            }
        }
        self.proof_value_ = proof_value;
        self.proof_index_ = proof_index;
        let infinite_implied_upper = sum_inf > small_matrix_value;
        let gap = f64::from(proof_lower - implied_upper);
        let gap_ok = gap > self.options().primal_feasibility_tolerance;
        if debug {
            print!("HEkk::proofOfPrimalInfeasibility has {}finite implied upper bound", if infinite_implied_upper { "in" } else { "" });
            if !infinite_implied_upper { print!(" and gap = {}", c_format_g(gap, 6)); }
            println!(" so proof is {}", !infinite_implied_upper && gap_ok);
        }
        !infinite_implied_upper && gap_ok
    }

    pub fn get_value_scale(&self, count: HighsInt, value: &[f64]) -> f64 {
        if count <= 0 {
            return 1.0;
        }
        let mut max_abs_value = 0.0;
        for i_x in 0..count as usize {
            max_abs_value = f64_max(value[i_x].abs(), max_abs_value);
        }
        nearest_power_of_two_scale(max_abs_value)
    }

    pub fn get_max_abs_row_value(&mut self, row: HighsInt) -> f64 {
        if !self.status_.has_ar_matrix {
            self.initialise_partitioned_rowwise_matrix();
        }
        let mut val = -1.0;
        let r = row as usize;
        for i in self.ar_matrix_.start_[r] as usize..self.ar_matrix_.start_[r + 1] as usize {
            val = f64_max(val, self.ar_matrix_.value_[i].abs());
        }
        val
    }

    pub fn unit_btran_iterative_refinement(&mut self, row_out: HighsInt, row_ep: &mut HVector) {
        let num_row = self.lp_.num_row_;
        let mut residual = HVector::default();
        let mut residual_norm = 0.0;
        let expected_density = 1.0;
        residual.setup(num_row);
        self.unit_btran_residual(row_out, row_ep, &mut residual, &mut residual_norm);
        if residual_norm == 0.0 {
            return;
        }
        let residual_scale = nearest_power_of_two_scale(residual_norm);
        for i_el in 0..residual.count as usize {
            let i = residual.index[i_el] as usize;
            residual.array[i] *= residual_scale;
        }
        self.nla().btran(&mut residual, expected_density, None);
        row_ep.count = 0;
        for i_row in 0..num_row as usize {
            if residual.array[i_row] != 0.0 {
                let correction_value = residual.array[i_row] / residual_scale;
                row_ep.array[i_row] -= correction_value;
            }
            if row_ep.array[i_row].abs() < kHighsTiny {
                row_ep.array[i_row] = 0.0;
            } else {
                row_ep.index[row_ep.count as usize] = i_row as HighsInt;
                row_ep.count += 1;
            }
        }
    }

    pub fn unit_btran_residual(&self, row_out: HighsInt, row_ep: &HVector, residual: &mut HVector, residual_norm: &mut f64) {
        let lp = &self.lp_;
        let mut quad_residual = vec![HighsCDouble::from(0.0); lp.num_row_ as usize];
        quad_residual[row_out as usize] = HighsCDouble::from(-1.0);
        for i_row in 0..lp.num_row_ as usize {
            let i_var = self.basis_.basicIndex_[i_row];
            let mut value = quad_residual[i_row];
            if i_var < lp.num_col_ {
                let v = i_var as usize;
                for i_el in lp.a_matrix_.start_[v] as usize..lp.a_matrix_.start_[v + 1] as usize {
                    value += lp.a_matrix_.value_[i_el] * row_ep.array[lp.a_matrix_.index_[i_el] as usize];
                }
            } else {
                value += row_ep.array[(i_var - lp.num_col_) as usize];
            }
            quad_residual[i_row] = value;
        }
        residual.clear();
        residual.pack_flag = false;
        *residual_norm = 0.0;
        for i_row in 0..lp.num_row_ as usize {
            let value = f64::from(quad_residual[i_row]);
            if value != 0.0 {
                residual.array[i_row] = value;
                residual.index[residual.count as usize] = i_row as HighsInt;
                residual.count += 1;
            }
            *residual_norm = f64_max(residual.array[i_row].abs(), *residual_norm);
        }
    }
}

/// Whether highs_log_dev would write anything: lets a caller skip building
/// a message whose arguments call code another area has not ported yet.
pub(crate) fn log_dev_enabled(log_options: &HighsLogOptions) -> bool {
    log_options.output_flag && log_options.log_dev_level != 0
}

use std::io::Write as _;

// The methods of HEkk that face the factorisation, ported by the factor
// thread with simplex's agreement (see the coordinator).
mod nla_facing {
    use super::*;
    use crate::io::highs_io::{c_format_g, highs_log_user};
    use crate::lp_data::h_struct::HighsBasis;
    use crate::lp_data::highs_status::HighsStatus;

    impl HEkk {
        pub(crate) fn nla_for<'a>(&'a self, lp: &'a HighsLp) -> NlaSolve<'a> {
            debug_assert!(self.status_.has_nla);
            self.simplex_nla_.solve(lp, &self.basis_.basicIndex_)
        }

        pub fn get_highs_basis(&self, use_lp: &HighsLp) -> HighsBasis {
            let num_col = use_lp.num_col_;
            let num_row = use_lp.num_row_;
            let mut highs_basis = HighsBasis::default();
            highs_basis.col_status.resize(num_col as usize, HighsBasisStatus::default());
            highs_basis.row_status.resize(num_row as usize, HighsBasisStatus::default());
            debug_assert!(self.status_.has_basis);
            highs_basis.valid = false;
            let sense = self.lp_.sense_ as HighsInt as f64;
            for i_col in 0..num_col as usize {
                let i_var = i_col;
                let lower = use_lp.col_lower_[i_col];
                let upper = use_lp.col_upper_[i_col];
                let mut basis_status = HighsBasisStatus::kNonbasic;
                if self.basis_.nonbasicFlag_[i_var] == 0 {
                    basis_status = HighsBasisStatus::kBasic;
                } else if self.basis_.nonbasicMove_[i_var] == kNonbasicMoveUp {
                    basis_status = HighsBasisStatus::kLower;
                } else if self.basis_.nonbasicMove_[i_var] == kNonbasicMoveDn {
                    basis_status = HighsBasisStatus::kUpper;
                } else if self.basis_.nonbasicMove_[i_var] == kNonbasicMoveZe {
                    if lower == upper {
                        let dual = sense * self.info_.workDual_[i_col];
                        basis_status = if dual >= 0.0 { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
                    } else {
                        basis_status = HighsBasisStatus::kZero;
                    }
                }
                highs_basis.col_status[i_col] = basis_status;
            }
            for i_row in 0..num_row as usize {
                let i_var = num_col as usize + i_row;
                let lower = use_lp.row_lower_[i_row];
                let upper = use_lp.row_upper_[i_row];
                let mut basis_status = HighsBasisStatus::kNonbasic;
                if self.basis_.nonbasicFlag_[i_var] == 0 {
                    basis_status = HighsBasisStatus::kBasic;
                } else if self.basis_.nonbasicMove_[i_var] == kNonbasicMoveUp {
                    basis_status = HighsBasisStatus::kUpper;
                } else if self.basis_.nonbasicMove_[i_var] == kNonbasicMoveDn {
                    basis_status = HighsBasisStatus::kLower;
                } else if self.basis_.nonbasicMove_[i_var] == kNonbasicMoveZe {
                    if lower == upper {
                        let dual = sense * self.info_.workDual_[i_var];
                        basis_status = if dual >= 0.0 { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
                    } else {
                        basis_status = HighsBasisStatus::kZero;
                    }
                }
                highs_basis.row_status[i_row] = basis_status;
            }
            highs_basis.valid = true;
            highs_basis.alien = false;
            highs_basis.useful = true;
            highs_basis.was_alien = false;
            // The tick count can exceed the range of HighsInt
            highs_basis.debug_id =
                f64_min(self.build_synthetic_tick_ + self.total_synthetic_tick_, kHighsIInf as f64) as HighsInt;
            highs_basis.debug_update_count = self.info_.update_count;
            highs_basis.debug_origin_name = self.basis_.debug_origin_name.clone();
            highs_basis
        }

        pub fn compute_basis_condition(&self, lp: &HighsLp, exact: bool, report: bool) -> f64 {
            let solver_num_row = lp.num_row_;
            let solver_num_col = lp.num_col_;
            let n = solver_num_row as usize;
            let mut row_ep = HVector::default();
            row_ep.setup(solver_num_row);

            let a_start = &lp.a_matrix_.start_;
            let a_value = &lp.a_matrix_.value_;
            let mut exact_norm_b_inv = 0.0;
            if exact {
                // Compute the exact norm of B^{-1}
                for r_n in 0..solver_num_row {
                    row_ep.clear();
                    row_ep.index[row_ep.count as usize] = r_n;
                    row_ep.array[r_n as usize] = 1.0;
                    row_ep.count += 1;
                    row_ep.pack_flag = false;
                    self.nla_for(lp).ftran(&mut row_ep, 0.1, None);
                    debug_assert!(row_ep.count <= solver_num_row);
                    let mut c_norm = 0.0;
                    for i_x in 0..row_ep.count as usize {
                        c_norm += row_ep.array[row_ep.index[i_x] as usize].abs();
                    }
                    exact_norm_b_inv = f64_max(c_norm, exact_norm_b_inv);
                }
            }
            // Compute the Hager condition number estimate for the basis matrix
            let expected_density = 1.0;
            let mut bs_cond_x = vec![0.0; n];
            let mut bs_cond_y = vec![0.0; n];
            let mut bs_cond_z = vec![0.0; n];
            let mut bs_cond_w = vec![0.0; n];
            let mu = 1.0 / solver_num_row as f64;
            let mut norm_b_inv = 0.0;
            for r_n in 0..n {
                bs_cond_x[r_n] = mu;
            }
            row_ep.clear();
            for r_n in 0..n {
                let value = bs_cond_x[r_n];
                if value != 0.0 {
                    row_ep.index[row_ep.count as usize] = r_n as HighsInt;
                    row_ep.array[r_n] = value;
                    row_ep.count += 1;
                }
            }
            for _ps_n in 1..=5 {
                row_ep.pack_flag = false;
                self.nla_for(lp).ftran(&mut row_ep, expected_density, None);
                // zeta = sign(y);
                for r_n in 0..n {
                    bs_cond_y[r_n] = row_ep.array[r_n];
                    bs_cond_w[r_n] = if bs_cond_y[r_n] > 0.0 {
                        1.0
                    } else if bs_cond_y[r_n] < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                }
                // z=A'\zeta;
                row_ep.clear();
                for r_n in 0..n {
                    let value = bs_cond_w[r_n];
                    if value != 0.0 {
                        row_ep.index[row_ep.count as usize] = r_n as HighsInt;
                        row_ep.array[r_n] = value;
                        row_ep.count += 1;
                    }
                }
                row_ep.pack_flag = false;
                self.nla_for(lp).btran(&mut row_ep, expected_density, None);
                let mut norm_z = 0.0;
                let mut ztx = 0.0;
                norm_b_inv = 0.0;
                let mut argmax_z: HighsInt = -1;
                for r_n in 0..n {
                    bs_cond_z[r_n] = row_ep.array[r_n];
                    let abs_z_v = bs_cond_z[r_n].abs();
                    if abs_z_v > norm_z {
                        norm_z = abs_z_v;
                        argmax_z = r_n as HighsInt;
                    }
                    ztx += bs_cond_z[r_n] * bs_cond_x[r_n];
                    norm_b_inv += bs_cond_y[r_n].abs();
                }
                if norm_z <= ztx {
                    break;
                }
                // x = zeros(n,1); x(fd_i) = 1;
                for r_n in 0..n {
                    bs_cond_x[r_n] = 0.0;
                }
                row_ep.clear();
                row_ep.count = 1;
                row_ep.index[0] = argmax_z;
                row_ep.array[argmax_z as usize] = 1.0;
                bs_cond_x[argmax_z as usize] = 1.0;
            }
            let mut norm_b = 0.0;
            for r_n in 0..n {
                let vr_n = self.basis_.basicIndex_[r_n];
                let mut c_norm = 0.0;
                if vr_n < solver_num_col {
                    for el_n in a_start[vr_n as usize]..a_start[vr_n as usize + 1] {
                        c_norm += a_value[el_n as usize].abs();
                    }
                } else {
                    c_norm += 1.0;
                }
                norm_b = f64_max(c_norm, norm_b);
            }
            let cond_b = norm_b_inv * norm_b;
            let exact_cond_b = exact_norm_b_inv * norm_b;
            if exact {
                debug_assert!(exact_norm_b_inv > 0.0);
                if report {
                    highs_log_user(
                        &self.options().log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "HEkk::computeBasisCondition: grep_kappa model,||B||_1,approx ||B^{{-1}}||_1,approx_kappa,||B^{{-1}}||_1,kappa = ,{},{},{},{},{},{}\n",
                            lp.model_name_,
                            c_format_g(norm_b, 6),
                            c_format_g(norm_b_inv, 6),
                            c_format_g(cond_b, 6),
                            c_format_g(exact_norm_b_inv, 6),
                            c_format_g(exact_cond_b, 6)
                        ),
                    );
                }
                return exact_cond_b;
            }
            cond_b
        }

        pub fn put_iterate(&mut self) {
            debug_assert!(self.status_.has_invert);
            self.simplex_nla_.put_invert();
            self.simplex_nla_.simplex_iterate_.basis_ = self.basis_.clone();
            if self.status_.has_dual_steepest_edge_weights {
                // Copy the dual edge weights
                self.simplex_nla_.simplex_iterate_.dual_edge_weight_ = self.dual_edge_weight_.clone();
            } else {
                // Clear to indicate no weights
                self.simplex_nla_.simplex_iterate_.dual_edge_weight_.clear();
            }
        }

        pub fn get_iterate(&mut self) -> HighsStatus {
            if !self.simplex_nla_.simplex_iterate_.valid_ {
                return HighsStatus::kError;
            }
            self.simplex_nla_.get_invert();
            self.basis_ = self.simplex_nla_.simplex_iterate_.basis_.clone();
            if !self.simplex_nla_.simplex_iterate_.dual_edge_weight_.is_empty() {
                self.dual_edge_weight_ = self.simplex_nla_.simplex_iterate_.dual_edge_weight_.clone();
            } else {
                self.status_.has_dual_steepest_edge_weights = false;
            }
            self.status_.has_invert = true;
            HighsStatus::kOk
        }
    }
}
