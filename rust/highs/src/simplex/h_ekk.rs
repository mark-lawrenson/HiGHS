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
use crate::simplex::h_simplex_nla::HSimplexNla;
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

pub struct HEkk {
    // SAFETY: callback_, options_ and timer_ point into the Highs that owns
    // this HEkk; Highs sets them with set_pointers and outlives the HEkk.
    pub callback_: *mut HighsCallback,
    pub options_: *mut HighsOptions,
    pub timer_: *mut HighsTimer,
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
    pub debug_solve_call_num_: HighsInt,
    pub debug_basis_id_: HighsInt,
    pub time_report_: bool,
    pub debug_initial_build_synthetic_tick_: HighsInt,
    pub debug_solve_report_: bool,
    pub debug_iteration_report_: bool,
    pub debug_basis_report_: bool,
    pub debug_dual_feasible: bool,
    pub debug_max_relative_dual_steepest_edge_weight_error: f64,

    pub bad_basis_change_: Vec<HighsSimplexBadBasisChangeRecord>,
    pub primal_phase1_dual_: Vec<f64>,

    // Buffers kept between calls to computePrimal() and computeDual()
    pub compute_primal_col_: HVector,
    pub compute_dual_col_: HVector,
    pub compute_dual_row_: HVector,

    pub simplex_stats_: HighsSimplexStats,
}

impl Default for HEkk {
    /// The C++ constructor's member initialisers.
    fn default() -> Self {
        HEkk {
            callback_: std::ptr::null_mut(),
            options_: std::ptr::null_mut(),
            timer_: std::ptr::null_mut(),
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
            debug_solve_call_num_: 0,
            debug_basis_id_: 0,
            time_report_: false,
            debug_initial_build_synthetic_tick_: 0,
            debug_solve_report_: false,
            debug_iteration_report_: false,
            debug_basis_report_: false,
            debug_dual_feasible: false,
            debug_max_relative_dual_steepest_edge_weight_error: 0.0,
            bad_basis_change_: Vec::new(),
            primal_phase1_dual_: Vec::new(),
            compute_primal_col_: HVector::default(),
            compute_dual_col_: HVector::default(),
            compute_dual_row_: HVector::default(),
            simplex_stats_: HighsSimplexStats::default(),
        }
    }
}

impl HEkk {
    #[inline]
    pub fn options(&self) -> &HighsOptions {
        // SAFETY: see options_.
        unsafe { &*self.options_ }
    }

    #[inline]
    pub fn timer(&self) -> &mut HighsTimer {
        // SAFETY: see timer_.
        unsafe { &mut *self.timer_ }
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

use std::io::Write as _;
