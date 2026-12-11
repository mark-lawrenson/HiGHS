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

// The methods of HEkk that face the factorisation, ported by the factor
// thread with simplex's agreement (see the coordinator).
mod nla_facing {
    use super::*;
    use crate::io::highs_io::{c_format_g, highs_log_user};
    use crate::lp_data::h_struct::HighsBasis;
    use crate::lp_data::highs_status::HighsStatus;

    impl HEkk {
        pub fn set_nla_pointers_for_lp_and_scale(&mut self, lp: &HighsLp) {
            debug_assert!(self.status_.has_nla);
            self.simplex_nla_.set_lp_and_scale_pointers(lp);
        }

        pub fn btran(&mut self, rhs: &mut HVector, expected_density: f64) {
            debug_assert!(self.status_.has_nla);
            self.simplex_nla_.btran(rhs, expected_density, None);
        }

        pub fn ftran(&mut self, rhs: &mut HVector, expected_density: f64) {
            debug_assert!(self.status_.has_nla);
            self.simplex_nla_.ftran(rhs, expected_density, None);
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
                    self.simplex_nla_.ftran(&mut row_ep, 0.1, None);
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
                self.simplex_nla_.ftran(&mut row_ep, expected_density, None);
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
                self.simplex_nla_.btran(&mut row_ep, expected_density, None);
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
