//! Port of `highs/simplex/HEkkPrimal.cpp`, `highs/simplex/HEkkPrimal.h`
//! (ported by factor, with simplex's agreement).
//!
//! As in HEkkDualRow, the HEkk is reached through `ekk()` rather than the
//! C++ reference, and its arrays are read through it each time. The
//! hyper-sparse CHUZC is ported although the C++ leaves it switched off
//! (`use_hyper_chuzc` is always set false in rebuild).
use crate::io::highs_io::{c_format_g, highs_log_dev};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::simplex::h_ekk::{f64_max, f64_min, HEkk};
use crate::simplex::h_ekk_dual::HEkkDual;
use crate::simplex::highs_simplex_analysis::HighsSimplexAnalysis;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::*;
use crate::util::h_set::HSet;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::util::highs_sort::{add_to_decreasing_heap, sort_decreasing_heap};
use crate::util::highs_sparse_matrix::{kDebugReportOff, kHyperPriceDensity};

/// The C++ file-scope `const SimplexAlgorithm algorithm`
const algorithm: SimplexAlgorithm = SimplexAlgorithm::kPrimal;

const max_num_hyper_chuzc_candidates: HighsInt = 50;
const report_hyper_chuzc: bool = false;
const primal_correction_strategy: HighsInt = kSimplexPrimalCorrectionStrategyAlways;
const check_iter: HighsInt = 9999999;
const check_column: HighsInt = -2133;

/// `%g`
fn g(v: f64) -> String {
    c_format_g(v, 6)
}
/// `%<width>.4g`
fn gw(v: f64, width: usize) -> String {
    format!("{:>width$}", c_format_g(v, 4))
}

pub struct HEkkPrimal {
    // SAFETY: the HEkk that builds this HEkkPrimal on its stack outlives it.
    pub ekk_instance_: *mut HEkk,

    pub num_col: HighsInt,
    pub num_row: HighsInt,
    pub num_tot: HighsInt,
    pub solve_phase: HighsInt,
    pub edge_weight_mode: EdgeWeightMode,
    pub primal_feasibility_tolerance: f64,
    pub dual_feasibility_tolerance: f64,
    pub objective_target_: f64,
    pub rebuild_reason: HighsInt,
    pub variable_in: HighsInt,
    pub move_in: HighsInt,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub move_out: HighsInt,
    pub theta_dual: f64,
    pub theta_primal: f64,
    pub value_in: f64,
    pub alpha_col: f64,
    pub alpha_row: f64,
    pub numerical_trouble: f64,

    pub num_flip_since_rebuild: HighsInt,
    pub ph1_sorter_r: Vec<(f64, HighsInt)>,
    pub ph1_sorter_t: Vec<(f64, HighsInt)>,
    pub edge_weight_: Vec<f64>,
    pub num_devex_iterations_: HighsInt,
    pub num_bad_devex_weight_: HighsInt,
    pub devex_index_: Vec<HighsInt>,
    pub num_free_col: HighsInt,
    pub nonbasic_free_col_set: HSet,
    pub use_hyper_chuzc: bool,
    pub initialise_hyper_chuzc: bool,
    pub done_next_chuzc: bool,
    pub num_hyper_chuzc_candidates: HighsInt,
    pub hyper_chuzc_candidate: Vec<HighsInt>,
    pub hyper_chuzc_measure: Vec<f64>,
    pub hyper_chuzc_candidate_set: HSet,
    pub max_hyper_chuzc_non_candidate_measure: f64,
    pub max_changed_measure_value: f64,
    pub max_changed_measure_column: HighsInt,
    pub row_ep: HVector,
    pub row_ap: HVector,
    pub col_aq: HVector,
    pub col_basic_feasibility_change: HVector,
    pub row_basic_feasibility_change: HVector,
    pub col_steepest_edge: HVector,
    /// Just for checking PSE weights
    pub random_: HighsRandom,

    pub max_max_local_primal_infeasibility_: f64,
    pub max_max_ignored_violation_: f64,
    pub max_max_primal_correction_: f64,
    pub last_header_iteration_count_: HighsInt,

    pub debug_max_relative_primal_steepest_edge_weight_error: f64,
}

impl HEkkPrimal {
    pub fn new(simplex: &mut HEkk) -> Self {
        let mut primal = HEkkPrimal {
            ekk_instance_: simplex,
            num_col: 0,
            num_row: 0,
            num_tot: 0,
            solve_phase: 0,
            edge_weight_mode: EdgeWeightMode::default(),
            primal_feasibility_tolerance: 0.0,
            dual_feasibility_tolerance: 0.0,
            objective_target_: 0.0,
            rebuild_reason: 0,
            variable_in: 0,
            move_in: 0,
            row_out: 0,
            variable_out: 0,
            move_out: 0,
            theta_dual: 0.0,
            theta_primal: 0.0,
            value_in: 0.0,
            alpha_col: 0.0,
            alpha_row: 0.0,
            numerical_trouble: 0.0,
            num_flip_since_rebuild: 0,
            ph1_sorter_r: Vec::new(),
            ph1_sorter_t: Vec::new(),
            edge_weight_: Vec::new(),
            num_devex_iterations_: 0,
            num_bad_devex_weight_: 0,
            devex_index_: Vec::new(),
            num_free_col: 0,
            nonbasic_free_col_set: HSet::default(),
            use_hyper_chuzc: false,
            initialise_hyper_chuzc: false,
            done_next_chuzc: false,
            num_hyper_chuzc_candidates: 0,
            hyper_chuzc_candidate: Vec::new(),
            hyper_chuzc_measure: Vec::new(),
            hyper_chuzc_candidate_set: HSet::default(),
            max_hyper_chuzc_non_candidate_measure: 0.0,
            max_changed_measure_value: 0.0,
            max_changed_measure_column: 0,
            row_ep: HVector::default(),
            row_ap: HVector::default(),
            col_aq: HVector::default(),
            col_basic_feasibility_change: HVector::default(),
            row_basic_feasibility_change: HVector::default(),
            col_steepest_edge: HVector::default(),
            random_: HighsRandom::default(),
            max_max_local_primal_infeasibility_: 0.0,
            max_max_ignored_violation_: 0.0,
            max_max_primal_correction_: 0.0,
            last_header_iteration_count_: 0,
            debug_max_relative_primal_steepest_edge_weight_error: 0.0,
        };
        primal.initialise_instance();
        primal
    }

    #[allow(clippy::mut_from_ref)]
    fn ekk<'a>(&self) -> &'a mut HEkk {
        // SAFETY: see ekk_instance_.
        unsafe { &mut *self.ekk_instance_ }
    }

    /// The HEkk's options, which live behind its `options_` pointer
    fn options<'a>(&self) -> &'a HighsOptions {
        // SAFETY: see HEkk::options_.
        unsafe { &*self.ekk().options_ }
    }

    /// The C++ `analysis` pointer: the HEkk's analysis_
    #[allow(clippy::mut_from_ref)]
    fn analysis<'a>(&self) -> &'a mut HighsSimplexAnalysis {
        &mut self.ekk().analysis_
    }

    pub fn solve(&mut self, pass_force_phase2: bool) -> HighsStatus {
        // Initialise control data for a particular solve
        self.initialise_solve();
        let ekk = self.ekk();
        // Assumes that the LP has a positive number of rows
        if ekk.is_unconstrained_lp() {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        let options = self.options();

        if !ekk.status_.has_invert {
            highs_log_dev(&options.log_options, HighsLogType::kError, "HEkkPrimal::solve called without INVERT\n");
            debug_assert!(ekk.status_.has_fresh_invert);
            return ekk.return_from_solve(HighsStatus::kError);
        }

        if self.debug_primal_simplex("Initialise", true) == HighsDebugStatus::kLogicalError {
            return ekk.return_from_solve(HighsStatus::kError);
        }

        // Get the nonbasic free column set
        self.get_nonbasic_free_column_set();

        let primal_feasible_with_unperturbed_bounds = ekk.info_.num_primal_infeasibilities == 0;
        let force_phase2 = pass_force_phase2
            || ekk.info_.max_primal_infeasibility * ekk.info_.max_primal_infeasibility
                < options.primal_feasibility_tolerance;
        // Consider there to be no primal infeasibilities if there are none,
        // or if phase 2 is forced, in which case any primal infeasibilities
        // will be shifted
        let no_simplex_primal_infeasibilities = primal_feasible_with_unperturbed_bounds || force_phase2;
        let near_optimal = ekk.info_.num_dual_infeasibilities < 1000
            && ekk.info_.max_dual_infeasibility < 1e-3
            && no_simplex_primal_infeasibilities;
        // For reporting, save primal infeasibility data for the LP without
        // bound perturbations
        let unperturbed_num_infeasibilities = ekk.info_.num_primal_infeasibilities;
        let unperturbed_max_infeasibility = ekk.info_.max_primal_infeasibility;
        let unperturbed_sum_infeasibilities = ekk.info_.sum_primal_infeasibilities;
        if near_optimal {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kDetailed,
                &format!(
                    "Primal feasible and num / max / sum dual infeasibilities of {} / {} / {}, so near-optimal\n",
                    ekk.info_.num_dual_infeasibilities,
                    g(ekk.info_.max_dual_infeasibility),
                    g(ekk.info_.sum_dual_infeasibilities)
                ),
            );
        }

        // Perturb bounds according to whether the solution is near-optimal
        let perturb_bounds = !near_optimal;
        if !perturb_bounds {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kDetailed,
                "Near-optimal, so don't use bound perturbation\n",
            );
        }
        if perturb_bounds && ekk.info_.primal_simplex_bound_perturbation_multiplier != 0.0 {
            ekk.initialise_bound(SimplexAlgorithm::kPrimal, kSolvePhaseUnknown, perturb_bounds);
            ekk.initialise_nonbasic_value_and_move();
            ekk.compute_primal();
            ekk.compute_simplex_primal_infeasible();
        }

        // Check whether the time/iteration limit has been reached. First
        // point at which a non-error return can occur
        if ekk.bailout() {
            return ekk.return_from_solve(HighsStatus::kWarning);
        }

        // Now to do some iterations!
        let mut num_primal_infeasibility = ekk.info_.num_primal_infeasibilities;
        self.solve_phase = if num_primal_infeasibility > 0 { kSolvePhase1 } else { kSolvePhase2 };
        if force_phase2 {
            // Dual infeasibilities without cost perturbation involved fixed
            // variables or were (at most) small, so can easily be removed by
            // flips for and fixed variables shifts for the rest
            self.solve_phase = kSolvePhase2;
            let local_report = false;
            if !pass_force_phase2 && !primal_feasible_with_unperturbed_bounds && local_report {
                println!(
                    "Solve {}: Forcing phase 2 since near primal feasible with unperturbed costs\nnum / max / sum primal infeasibilities\n{} / {} / {} (  perturbed bounds)\n{} / {} / {} (unperturbed bounds)",
                    ekk.debug_solve_call_num_,
                    ekk.info_.num_primal_infeasibilities,
                    gw(ekk.info_.max_primal_infeasibility, 11),
                    gw(ekk.info_.sum_primal_infeasibilities, 11),
                    unperturbed_num_infeasibilities,
                    gw(unperturbed_max_infeasibility, 11),
                    gw(unperturbed_sum_infeasibilities, 11)
                );
            }
        }
        if ekk.debug_ok_for_solve(algorithm, self.solve_phase) == HighsDebugStatus::kLogicalError {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        // Resize the copy of scattered edge weights for backtracking
        ekk.info_.backtracking_basis_edge_weight_.resize(self.num_tot as usize, 0.0);

        // The major solving loop
        //
        // Possibly write out the column header for iteration reports, and
        // initialise records for primal correction reporting
        self.local_report_iter(true);
        self.correct_primal(true);
        while self.solve_phase != 0 {
            let it0 = ekk.iteration_count_;
            // When starting a new phase the (updated) primal objective
            // function value isn't known
            ekk.status_.has_primal_objective_value = false;
            if self.solve_phase == kSolvePhaseUnknown {
                // Determine the number of primal infeasibilities, and hence
                // the solve phase
                ekk.compute_simplex_primal_infeasible();
                num_primal_infeasibility = ekk.info_.num_primal_infeasibilities;
                self.solve_phase = if num_primal_infeasibility > 0 { kSolvePhase1 } else { kSolvePhase2 };
                if ekk.info_.backtracking_ {
                    // Backtracking
                    ekk.initialise_cost(SimplexAlgorithm::kPrimal, self.solve_phase, false);
                    ekk.initialise_nonbasic_value_and_move();
                    // Can now forget that we might have been backtracking
                    ekk.info_.backtracking_ = false;
                }
            }
            debug_assert!(self.solve_phase == kSolvePhase1 || self.solve_phase == kSolvePhase2);
            if self.solve_phase == kSolvePhase1 {
                // Phase 1
                self.solve_phase1();
                debug_assert!(
                    self.solve_phase == kSolvePhase1
                        || self.solve_phase == kSolvePhase2
                        || self.solve_phase == kSolvePhaseUnknown
                        || self.solve_phase == kSolvePhaseExit
                        || self.solve_phase == kSolvePhaseTabooBasis
                        || self.solve_phase == kSolvePhaseError
                );
                ekk.info_.primal_phase1_iteration_count += ekk.iteration_count_ - it0;
            } else if self.solve_phase == kSolvePhase2 {
                // Phase 2
                self.solve_phase2();
                debug_assert!(
                    self.solve_phase == kSolvePhaseOptimal
                        || self.solve_phase == kSolvePhase1
                        || self.solve_phase == kSolvePhase2
                        || self.solve_phase == kSolvePhaseOptimalCleanup
                        || self.solve_phase == kSolvePhaseUnknown
                        || self.solve_phase == kSolvePhaseExit
                        || self.solve_phase == kSolvePhaseTabooBasis
                        || self.solve_phase == kSolvePhaseError
                );
                debug_assert!(
                    self.solve_phase != kSolvePhaseExit || ekk.model_status_ == HighsModelStatus::kUnbounded
                );
                ekk.info_.primal_phase2_iteration_count += ekk.iteration_count_ - it0;
            } else {
                // Should only be kSolvePhase1 or kSolvePhase2
                ekk.model_status_ = HighsModelStatus::kSolveError;
                return ekk.return_from_solve(HighsStatus::kError);
            }
            // Return if bailing out from solve
            if ekk.solve_bailout_ {
                return ekk.return_from_solve(HighsStatus::kWarning);
            }
            // Can have all possible cases of solve_phase
            debug_assert!(self.solve_phase >= kSolvePhaseMin && self.solve_phase <= kSolvePhaseMax);
            // Look for scenarios when the major solving loop ends
            if self.solve_phase == kSolvePhaseTabooBasis {
                // Only basis change is taboo
                highs_log_dev(
                    &options.log_options,
                    HighsLogType::kInfo,
                    "HEkkPrimal::solve Only basis change is taboo\n",
                );
                ekk.model_status_ = HighsModelStatus::kUnknown;
                return ekk.return_from_solve(HighsStatus::kWarning);
            }
            if self.solve_phase == kSolvePhaseError {
                // Solver error so return HighsStatus::kError
                ekk.model_status_ = HighsModelStatus::kSolveError;
                return ekk.return_from_solve(HighsStatus::kError);
            }
            if self.solve_phase == kSolvePhaseExit {
                // LP identified as not having an optimal solution
                debug_assert!(
                    ekk.model_status_ == HighsModelStatus::kInfeasible
                        || ekk.model_status_ == HighsModelStatus::kUnbounded
                );
                // If infeasible, save the primal phase 1 dual values before
                // they are overwritten with the duals for the original
                // objective
                if ekk.model_status_ == HighsModelStatus::kInfeasible {
                    ekk.primal_phase1_dual_ = ekk.info_.workDual_.clone();
                }
                break;
            }
            if self.solve_phase == kSolvePhaseOptimalCleanup {
                // Primal infeasibilities after phase 2. Dual feasible with
                // primal infeasibilities so use dual simplex to clean up
                break;
            }
            // If solve_phase == kSolvePhaseOptimal == 0 then major solving
            // loop ends naturally since solve_phase is false
        }
        // If bailing out, should have returned already
        debug_assert!(!ekk.solve_bailout_);
        // Should only have these cases
        debug_assert!(
            self.solve_phase == kSolvePhaseExit
                || self.solve_phase == kSolvePhaseOptimal
                || self.solve_phase == kSolvePhaseOptimalCleanup
        );
        if self.solve_phase == kSolvePhaseOptimal {
            ekk.model_status_ = HighsModelStatus::kOptimal;
        }

        if self.solve_phase == kSolvePhaseOptimalCleanup {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kInfo,
                &format!(
                    "HEkkPrimal:: Using dual simplex to try to clean up num / max / sum = {} / {} / {} primal infeasibilities\n",
                    ekk.info_.num_primal_infeasibilities,
                    g(ekk.info_.max_primal_infeasibility),
                    g(ekk.info_.sum_primal_infeasibilities)
                ),
            );
            ekk.compute_primal_objective_value();
            // Use dual to clean up. This almost always yields optimality,
            // and shouldn't yield infeasibility - since the current point is
            // dual feasible - but can yield unboundedness. Time/iteration
            // limit return is, of course, possible, as are solver error
            let mut return_status = HighsStatus::kOk;
            // Switch off any bound perturbation
            let save_dual_simplex_cost_perturbation_multiplier = ekk.info_.dual_simplex_cost_perturbation_multiplier;
            ekk.info_.dual_simplex_cost_perturbation_multiplier = 0.0;
            let simplex_strategy = ekk.info_.simplex_strategy;
            ekk.info_.simplex_strategy = kSimplexStrategyDualPlain;
            let call_status = {
                let mut dual_solver = HEkkDual::new(self.ekk());
                dual_solver.solve(true)
            };
            // Restore any bound perturbation
            ekk.info_.dual_simplex_cost_perturbation_multiplier = save_dual_simplex_cost_perturbation_multiplier;
            ekk.info_.simplex_strategy = simplex_strategy;
            debug_assert!(ekk.called_return_from_solve_);
            return_status = interpret_call_status(&options.log_options, call_status, return_status, "HEkkDual::solve");
            // Reset called_return_from_solve_ to be false, since it's called
            // for this solve
            ekk.called_return_from_solve_ = false;
            if return_status != HighsStatus::kOk {
                return ekk.return_from_solve(return_status);
            }
            if ekk.model_status_ == HighsModelStatus::kOptimal
                && ekk.info_.num_primal_infeasibilities + ekk.info_.num_dual_infeasibilities != 0
            {
                highs_log_dev(
                    &options.log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "HEkkPrimal:: Dual simplex clean up yields  optimality, but with {} (max {}) primal infeasibilities and {} (max {}) dual infeasibilities\n",
                        ekk.info_.num_primal_infeasibilities,
                        g(ekk.info_.max_primal_infeasibility),
                        ekk.info_.num_dual_infeasibilities,
                        g(ekk.info_.max_dual_infeasibility)
                    ),
                );
            }
        }
        if ekk.debug_ok_for_solve(algorithm, self.solve_phase) == HighsDebugStatus::kLogicalError {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        ekk.return_from_solve(HighsStatus::kOk)
    }

    fn initialise_instance(&mut self) {
        // Called in constructor for HEkkPrimal class
        let ekk = self.ekk();
        self.num_col = ekk.lp_.num_col_;
        self.num_row = ekk.lp_.num_row_;
        self.num_tot = self.num_col + self.num_row;

        // Setup local vectors
        self.col_aq.setup(self.num_row);
        self.row_ep.setup(self.num_row);
        self.row_ap.setup(self.num_col);
        self.col_basic_feasibility_change.setup(self.num_row);
        self.row_basic_feasibility_change.setup(self.num_col);
        self.col_steepest_edge.setup(self.num_row);

        self.ph1_sorter_r.reserve(self.num_row as usize);
        self.ph1_sorter_t.reserve(self.num_row as usize);

        self.num_free_col = 0;
        for i_col in 0..self.num_tot as usize {
            if ekk.info_.workLower_[i_col] == -kHighsInf && ekk.info_.workUpper_[i_col] == kHighsInf {
                // Free column
                self.num_free_col += 1;
            }
        }
        // Set up the HSet instances, possibly using the internal error
        // reporting and debug option
        let options = self.options();
        let debug = options.highs_debug_level > kHighsDebugLevelCheap;
        if self.num_free_col != 0 {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kInfo,
                &format!("HEkkPrimal:: LP has {} free columns\n", self.num_free_col),
            );
            self.nonbasic_free_col_set.setup(self.num_free_col, self.num_tot, options.output_flag, debug, true);
        }
        // Set up the hyper-sparse CHUZC data
        self.hyper_chuzc_candidate.resize((1 + max_num_hyper_chuzc_candidates) as usize, 0);
        self.hyper_chuzc_measure.resize((1 + max_num_hyper_chuzc_candidates) as usize, 0.0);
        self.hyper_chuzc_candidate_set.setup(
            max_num_hyper_chuzc_candidates,
            self.num_tot,
            options.output_flag,
            debug,
            true,
        );
    }

    fn initialise_solve(&mut self) {
        let ekk = self.ekk();
        let options = self.options();
        // Copy values of simplex solver options to primal simplex options
        self.primal_feasibility_tolerance = options.primal_feasibility_tolerance;
        self.dual_feasibility_tolerance = options.dual_feasibility_tolerance;
        self.objective_target_ = (ekk.lp_.sense_ as HighsInt) as f64 * options.objective_target;

        ekk.status_.has_primal_objective_value = false;
        ekk.status_.has_dual_objective_value = false;

        ekk.model_status_ = HighsModelStatus::kNotset;
        ekk.solve_bailout_ = false;
        ekk.called_return_from_solve_ = false;
        ekk.exit_algorithm_ = SimplexAlgorithm::kPrimal;

        self.rebuild_reason = kRebuildReasonNo;
        if !ekk.status_.has_dual_steepest_edge_weights {
            // No dual weights to maintain, so ensure that the vectors are
            // assigned since they are used around factorization and when
            // setting up the backtracking information
            ekk.dual_edge_weight_.clear();
            ekk.dual_edge_weight_.resize(self.num_row as usize, 1.0);
            ekk.scattered_dual_edge_weight_.resize(self.num_tot as usize, 0.0);
        }
        let edge_weight_strategy = options.simplex_primal_edge_weight_strategy;
        if edge_weight_strategy == kSimplexEdgeWeightStrategyChoose
            || edge_weight_strategy == kSimplexEdgeWeightStrategyDevex
        {
            // By default, use Devex
            self.edge_weight_mode = EdgeWeightMode::kDevex;
        } else if edge_weight_strategy == kSimplexEdgeWeightStrategyDantzig {
            self.edge_weight_mode = EdgeWeightMode::kDantzig;
        } else {
            debug_assert!(edge_weight_strategy == kSimplexEdgeWeightStrategySteepestEdge);
            self.edge_weight_mode = EdgeWeightMode::kSteepestEdge;
        }
        if self.edge_weight_mode == EdgeWeightMode::kDantzig {
            self.edge_weight_.clear();
            self.edge_weight_.resize(self.num_tot as usize, 1.0);
        } else if self.edge_weight_mode == EdgeWeightMode::kDevex {
            self.initialise_devex_framework();
        } else if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            self.compute_primal_steepest_edge_weights();
        }
    }

    fn solve_phase1(&mut self) {
        let ekk = self.ekk();
        // When starting a new phase the (updated) primal objective function
        // value isn't known
        ekk.status_.has_primal_objective_value = false;
        ekk.status_.has_dual_objective_value = false;
        // Possibly bail out immediately if iteration limit is current value
        if ekk.bailout() {
            return;
        }
        highs_log_dev(&self.options().log_options, HighsLogType::kDetailed, "primal-phase1-start\n");
        // If there's no backtracking basis, save the initial basis in case
        // of backtracking
        if !ekk.info_.valid_backtracking_basis_ {
            ekk.put_backtracking_basis();
        }

        // Main solving structure
        loop {
            // Rebuild
            //
            // solve_phase = kSolvePhaseError is set if the basis matrix is
            // singular
            self.rebuild();
            if self.solve_phase == kSolvePhaseError {
                return;
            }
            if self.solve_phase == kSolvePhaseUnknown {
                return;
            }
            if ekk.bailout() {
                return;
            }
            debug_assert!(self.solve_phase == kSolvePhase1 || self.solve_phase == kSolvePhase2);
            // solve_phase = kSolvePhase2 is set if no primal infeasibilities
            // are found in rebuild(), in which case return for phase 2
            if self.solve_phase == kSolvePhase2 {
                break;
            }

            loop {
                self.iterate();
                if ekk.bailout() {
                    return;
                }
                if self.solve_phase == kSolvePhaseError {
                    return;
                }
                debug_assert!(self.solve_phase == kSolvePhase1);
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            // If the data are fresh from rebuild() and no flips have
            // occurred, possibly break out of the outer loop to see what's
            // occurred
            let finished = ekk.status_.has_fresh_rebuild
                && self.num_flip_since_rebuild == 0
                && !ekk.rebuild_refactor(self.rebuild_reason);
            if finished && ekk.taboo_bad_basis_change() {
                // A bad basis change has had to be made taboo without any
                // other basis changes or flips having been performed from a
                // fresh rebuild
                self.solve_phase = kSolvePhaseTabooBasis;
                return;
            }
            if finished {
                break;
            }
        }
        // If bailing out, should have returned already
        debug_assert!(!ekk.solve_bailout_);
        if self.debug_primal_simplex("End of solvePhase1", false) == HighsDebugStatus::kLogicalError {
            self.solve_phase = kSolvePhaseError;
            return;
        }
        if self.solve_phase == kSolvePhase1 {
            // Determine whether primal infeasibility has been identified
            if self.variable_in < 0 {
                // Optimal in phase 1, so should have primal infeasibilities
                debug_assert!(ekk.info_.num_primal_infeasibilities > 0);
                if ekk.info_.bounds_shifted || ekk.info_.bounds_perturbed {
                    // Remove any bound shifts or perturbations and return to
                    // phase 1
                    self.cleanup();
                } else {
                    ekk.model_status_ = HighsModelStatus::kInfeasible;
                    self.solve_phase = kSolvePhaseExit;
                }
            }
        }
        if self.solve_phase == kSolvePhase2 && !ekk.info_.allow_bound_perturbation {
            // Moving to phase 2 so comment if bound perturbation is not
            // permitted
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kWarning,
                "Moving to phase 2, but not allowing bound perturbation\n",
            );
        }
    }

    fn solve_phase2(&mut self) {
        let ekk = self.ekk();
        let log_options = &self.options().log_options;
        // When starting a new phase the (updated) primal objective function
        // value isn't known
        ekk.status_.has_primal_objective_value = false;
        ekk.status_.has_dual_objective_value = false;
        // Possibly bail out immediately if iteration limit is current value
        if ekk.bailout() {
            return;
        }
        highs_log_dev(log_options, HighsLogType::kDetailed, "primal-phase2-start\n");
        self.phase2_update_primal(true);

        // If there's no backtracking basis Save the initial basis in case of
        // backtracking
        if !ekk.info_.valid_backtracking_basis_ {
            ekk.put_backtracking_basis();
        }

        // Main solving structure
        loop {
            // Rebuild
            self.rebuild();
            if self.solve_phase == kSolvePhaseError {
                return;
            }
            if self.solve_phase == kSolvePhaseUnknown {
                return;
            }
            if ekk.bailout() {
                return;
            }
            debug_assert!(self.solve_phase == kSolvePhase1 || self.solve_phase == kSolvePhase2);
            // solve_phase = kSolvePhase1 is set if primal infeasibilities are
            // found in rebuild(), in which case return for phase 1
            if self.solve_phase == kSolvePhase1 {
                break;
            }

            loop {
                self.iterate();
                if ekk.bailout() {
                    return;
                }
                if self.solve_phase == kSolvePhaseError {
                    return;
                }
                debug_assert!(self.solve_phase == kSolvePhase2);
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            let finished = ekk.status_.has_fresh_rebuild
                && self.num_flip_since_rebuild == 0
                && !ekk.rebuild_refactor(self.rebuild_reason);
            if finished && ekk.taboo_bad_basis_change() {
                self.solve_phase = kSolvePhaseTabooBasis;
                return;
            }
            if finished {
                break;
            }
        }
        // If bailing out, should have returned already
        debug_assert!(!ekk.solve_bailout_);
        if self.debug_primal_simplex("End of solvePhase2", false) == HighsDebugStatus::kLogicalError {
            self.solve_phase = kSolvePhaseError;
            return;
        }
        if self.solve_phase == kSolvePhase1 {
            highs_log_dev(log_options, HighsLogType::kDetailed, "primal-return-phase1\n");
        } else if self.variable_in == -1 {
            // There is no candidate in CHUZC, even after rebuild so probably
            // optimal
            highs_log_dev(log_options, HighsLogType::kDetailed, "primal-phase-2-optimal\n");
            // Remove any bound perturbations and see if basis is still primal
            // feasible
            self.cleanup();
            if ekk.info_.num_primal_infeasibilities > 0 {
                // There are primal infeasibilities, so consider performing
                // dual simplex iterations to get primal feasibility
                self.solve_phase = kSolvePhaseOptimalCleanup;
            } else {
                // There are no primal infeasibilities so optimal!
                self.solve_phase = kSolvePhaseOptimal;
                highs_log_dev(log_options, HighsLogType::kDetailed, "problem-optimal\n");
                ekk.model_status_ = HighsModelStatus::kOptimal;
                ekk.compute_dual_objective_value(kSolvePhase2);
            }
        } else if self.row_out == kNoRowSought {
            // CHUZR has not been performed - because the chosen reduced cost
            // was unattractive when computed from scratch and no rebuild was
            // required. This is very rare and should be handled otherwise
            println!("HEkkPrimal::solvePhase2 row_out = {} solve {}", self.row_out, ekk.debug_solve_call_num_);
            debug_assert!(self.row_out != kNoRowSought);
        } else {
            // No candidate in CHUZR
            if self.row_out >= 0 {
                println!("HEkkPrimal::solvePhase2 row_out = {} solve {}", self.row_out, ekk.debug_solve_call_num_);
            }
            // Ensure that CHUZR was performed and found no row
            debug_assert!(self.row_out == kNoRowChosen);
            // There is no candidate in CHUZR, so probably primal unbounded
            highs_log_dev(log_options, HighsLogType::kInfo, "primal-phase-2-unbounded\n");
            if ekk.info_.bounds_shifted || ekk.info_.bounds_perturbed {
                // If the bounds have been shifted or perturbed, clean up and
                // return
                self.cleanup();
                // If there are primal infeasibilities, go back to phase 1
                if ekk.info_.num_primal_infeasibilities > 0 {
                    self.solve_phase = kSolvePhase1;
                }
            } else {
                // The bounds have not been perturbed, so primal unbounded
                self.solve_phase = kSolvePhaseExit;
                // Primal unbounded, so save primal ray
                self.save_primal_ray();
                // Model status should be unset
                debug_assert!(ekk.model_status_ == HighsModelStatus::kNotset);
                highs_log_dev(log_options, HighsLogType::kInfo, "problem-primal-unbounded\n");
                ekk.model_status_ = HighsModelStatus::kUnbounded;
            }
        }
    }

    fn cleanup(&mut self) {
        let ekk = self.ekk();
        if !ekk.info_.bounds_shifted && !ekk.info_.bounds_perturbed {
            return;
        }
        highs_log_dev(&self.options().log_options, HighsLogType::kDetailed, "primal-cleanup-shift\n");
        // Remove perturbation and don't permit further perturbation
        ekk.initialise_bound(SimplexAlgorithm::kPrimal, self.solve_phase, false);
        ekk.initialise_nonbasic_value_and_move();
        ekk.info_.allow_bound_perturbation = false;
        // Compute the primal values
        ekk.compute_primal();
        // Compute the primal infeasibilities
        ekk.compute_simplex_primal_infeasible();
        // Compute the primal objective value
        ekk.compute_primal_objective_value();
        // Now that there's a new primal_objective_value, reset the updated
        // value
        ekk.info_.updated_primal_objective_value = ekk.info_.primal_objective_value;
        // Report the dual infeasibilities
        ekk.compute_simplex_dual_infeasible();
        self.report_rebuild(kRebuildReasonCleanup);
    }

    fn rebuild(&mut self) {
        let ekk = self.ekk();
        // Clear taboo flag from any bad basis changes
        ekk.clear_bad_basis_change_taboo_flag();

        // Record whether the update objective value should be tested. If the
        // objective value is known, then the updated objective value should
        // be correct - once the correction due to recomputing the dual
        // values has been applied.
        let check_updated_objective_value = ekk.status_.has_primal_objective_value;
        let mut previous_primal_objective_value = -kHighsInf;
        if check_updated_objective_value {
            previous_primal_objective_value = ekk.info_.updated_primal_objective_value;
        }
        // Rebuild ekk_instance_.factor_ - only if we got updates
        let refactor_basis_matrix = ekk.rebuild_refactor(self.rebuild_reason);
        // Take a local copy of the rebuild reason and then reset the global
        // value
        let local_rebuild_reason = self.rebuild_reason;
        self.rebuild_reason = kRebuildReasonNo;
        if refactor_basis_matrix {
            if !ekk.get_nonsingular_inverse(self.solve_phase) {
                self.solve_phase = kSolvePhaseError;
                return;
            }
            ekk.reset_synthetic_clock();
        }
        if !ekk.status_.has_ar_matrix {
            // Don't have the row-wise matrix, so reinitialise it
            debug_assert!(ekk.info_.backtracking_);
            ekk.initialise_partitioned_rowwise_matrix();
        }
        debug_assert!(ekk.ar_matrix_.debug_partition_ok(&ekk.basis_.nonbasicFlag_));

        if ekk.info_.backtracking_ {
            // If backtracking, may change phase, so drop out
            self.solve_phase = kSolvePhaseUnknown;
            return;
        }

        ekk.compute_primal();
        if self.solve_phase == kSolvePhase2 {
            let correct_primal_ok = self.correct_primal(false);
            if kAllowDeveloperAssert {
                assert!(correct_primal_ok);
            }
        }
        self.get_basic_primal_infeasibility();
        if ekk.info_.num_primal_infeasibilities > 0 {
            // Primal infeasibilities so should be in phase 1
            if self.solve_phase == kSolvePhase2 {
                highs_log_dev(
                    &self.options().log_options,
                    HighsLogType::kWarning,
                    "HEkkPrimal::rebuild switching back to phase 1 from phase 2\n",
                );
                self.solve_phase = kSolvePhase1;
            }
            self.phase1_compute_dual();
        } else {
            // No primal infeasibilities so in phase 2. Reset costs if was
            // previously in phase 1
            if self.solve_phase == kSolvePhase1 {
                ekk.initialise_cost(SimplexAlgorithm::kPrimal, self.solve_phase, false);
                self.solve_phase = kSolvePhase2;
            }
            ekk.compute_dual();
        }
        ekk.compute_simplex_dual_infeasible();
        ekk.compute_primal_objective_value();
        if check_updated_objective_value {
            // Apply the objective value correction due to computing primal
            // values from scratch
            let primal_objective_value_correction =
                ekk.info_.primal_objective_value - previous_primal_objective_value;
            ekk.info_.updated_primal_objective_value += primal_objective_value_correction;
        }
        // Now that there's a new dual_objective_value, reset the updated
        // value
        ekk.info_.updated_primal_objective_value = ekk.info_.primal_objective_value;

        self.report_rebuild(local_rebuild_reason);

        // Record the synthetic clock for INVERT, and zero it for UPDATE
        ekk.reset_synthetic_clock();

        // Determine whether to use hyper-sparse CHUZC
        self.use_hyper_chuzc = false;
        self.hyper_choose_column_clear();

        self.num_flip_since_rebuild = 0;
        // Data are fresh from rebuild
        ekk.status_.has_fresh_rebuild = true;
        debug_assert!(self.solve_phase == kSolvePhase1 || self.solve_phase == kSolvePhase2);
    }
}

/// The C++ `-nonbasicMove[i] * x` and `-nonbasicFlag[i] * x`: the int8_t is
/// negated as an int, so a zero gives +0.0 times x
#[inline]
fn neg_i8_times(flag: i8, x: f64) -> f64 {
    (-(flag as HighsInt)) as f64 * x
}

impl HEkkPrimal {
    fn iterate(&mut self) {
        let ekk = self.ekk();
        let from_check_iter: HighsInt = 15;
        let to_check_iter = from_check_iter + 10;
        if ekk.debug_solve_report_ {
            ekk.debug_iteration_report_ =
                ekk.iteration_count_ >= from_check_iter && ekk.iteration_count_ <= to_check_iter;
            if ekk.debug_iteration_report_ {
                println!("HEkkPrimal::iterate Debug iteration {}", ekk.iteration_count_);
            }
        }

        if self.debug_primal_simplex("Before iteration", false) == HighsDebugStatus::kLogicalError {
            self.solve_phase = kSolvePhaseError;
            return;
        }
        // Initialise row_out so that aborting iteration before CHUZR can be
        // identified
        self.row_out = kNoRowSought;

        // Perform CHUZC
        self.chuzc();
        if self.variable_in == -1 {
            self.rebuild_reason = kRebuildReasonPossiblyOptimal;
            return;
        }

        // Perform FTRAN - and dual value cross-check to decide whether to
        // use the variable
        if !self.use_variable_in() {
            if self.rebuild_reason != 0 {
                debug_assert!(self.rebuild_reason == kRebuildReasonPossiblySingularBasis);
            }
            return;
        }
        debug_assert!(self.rebuild_reason == 0);

        // Perform CHUZR
        if self.solve_phase == kSolvePhase1 {
            self.phase1_choose_row();
            debug_assert!(self.row_out != kNoRowSought);
            if self.row_out == kNoRowChosen {
                highs_log_dev(&self.options().log_options, HighsLogType::kError, "Primal phase 1 choose row failed\n");
                self.solve_phase = kSolvePhaseError;
                return;
            }
        } else {
            self.choose_row();
        }
        debug_assert!(self.rebuild_reason == 0);

        // Consider whether to perform a bound swap - either because it's
        // shorter than the pivoting step or, in the case of Phase 2,
        // because there's no pivot
        debug_assert!(self.solve_phase == kSolvePhase2 || self.row_out >= 0);
        self.consider_bound_swap();
        if self.rebuild_reason == kRebuildReasonPossiblyPrimalUnbounded {
            return;
        }
        debug_assert!(self.rebuild_reason == 0);

        if self.row_out >= 0 {
            // Perform unit BTRAN and PRICE to get pivotal row - and do a
            // numerical check.
            self.assess_pivot();
            if self.rebuild_reason != 0 {
                debug_assert!(self.rebuild_reason == kRebuildReasonPossiblySingularBasis);
                return;
            }
        }
        // Any pivoting is numerically acceptable, so perform update.
        if self.is_bad_basis_change() {
            return;
        }

        self.update();
        // Force rebuild if there are no infeasibilities in phase 1
        if ekk.info_.num_primal_infeasibilities == 0 && self.solve_phase == kSolvePhase1 {
            self.rebuild_reason = kRebuildReasonPossiblyPhase1Feasible;
        }

        let ok_rebuild_reason = self.rebuild_reason == kRebuildReasonNo
            || self.rebuild_reason == kRebuildReasonPossiblyPhase1Feasible
            || self.rebuild_reason == kRebuildReasonPrimalInfeasibleInPrimalSimplex
            || self.rebuild_reason == kRebuildReasonSyntheticClockSaysInvert
            || self.rebuild_reason == kRebuildReasonUpdateLimitReached;
        if !ok_rebuild_reason {
            println!(
                "HEkkPrimal::rebuild Solve {}; Iter {}: rebuild_reason = {}",
                ekk.debug_solve_call_num_, ekk.iteration_count_, self.rebuild_reason
            );
        }
        debug_assert!(ok_rebuild_reason);
        debug_assert!(self.solve_phase == kSolvePhase1 || self.solve_phase == kSolvePhase2);
    }

    fn chuzc(&mut self) {
        if self.done_next_chuzc {
            debug_assert!(self.use_hyper_chuzc);
        }
        let ekk = self.ekk();
        let mut work_dual = std::mem::take(&mut ekk.info_.workDual_);
        ekk.apply_taboo_variable_in(&mut work_dual, 0.0);
        ekk.info_.workDual_ = work_dual;
        if self.use_hyper_chuzc {
            // Perform hyper-sparse CHUZC if it's not been done already
            if !self.done_next_chuzc {
                self.choose_column(true);
            }
            // Check the hyper-sparse CHUZC, comparing with the standard one
            let check_hyper_chuzc = true;
            if check_hyper_chuzc {
                let work_dual = &ekk.info_.workDual_;
                let hyper_sparse_variable_in = self.variable_in;
                self.choose_column(false);
                let mut hyper_sparse_measure = 0.0;
                if hyper_sparse_variable_in >= 0 {
                    let v = hyper_sparse_variable_in as usize;
                    let squared_dual_infeasibility = work_dual[v] * work_dual[v];
                    hyper_sparse_measure = squared_dual_infeasibility / self.edge_weight_[v];
                }
                let mut measure = 0.0;
                if self.variable_in >= 0 {
                    let v = self.variable_in as usize;
                    let squared_dual_infeasibility = work_dual[v] * work_dual[v];
                    measure = squared_dual_infeasibility / self.edge_weight_[v];
                }
                let abs_measure_error = (hyper_sparse_measure - measure).abs();
                let measure_error = abs_measure_error > 1e-12;
                debug_assert!(!measure_error);
                self.variable_in = hyper_sparse_variable_in;
            }
        } else {
            self.choose_column(false);
        }
        let mut work_dual = std::mem::take(&mut ekk.info_.workDual_);
        ekk.unapply_taboo_variable_in(&mut work_dual);
        ekk.info_.workDual_ = work_dual;
    }

    fn choose_column(&mut self, hyper_sparse: bool) {
        debug_assert!(!hyper_sparse || !self.done_next_chuzc);
        let ekk = self.ekk();
        let analysis = self.analysis();
        let nonbasic_move = &ekk.basis_.nonbasicMove_;
        let work_dual = &ekk.info_.workDual_;
        let mut best_measure = 0.0;
        self.variable_in = -1;

        let local_use_hyper_chuzc = hyper_sparse;
        let num_nonbasic_free_col = self.nonbasic_free_col_set.count();
        if local_use_hyper_chuzc {
            if !self.initialise_hyper_chuzc {
                self.hyper_choose_column();
            }
            if self.initialise_hyper_chuzc {
                analysis.simplex_timer_start(ChuzcHyperInitialiselClock);
                self.num_hyper_chuzc_candidates = 0;
                if num_nonbasic_free_col != 0 {
                    for ix in 0..num_nonbasic_free_col as usize {
                        let i_col = self.nonbasic_free_col_set.entry()[ix];
                        let c = i_col as usize;
                        let dual_infeasibility = work_dual[c].abs();
                        if dual_infeasibility > self.dual_feasibility_tolerance {
                            let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                            add_to_decreasing_heap(
                                &mut self.num_hyper_chuzc_candidates,
                                max_num_hyper_chuzc_candidates,
                                &mut self.hyper_chuzc_measure,
                                &mut self.hyper_chuzc_candidate,
                                measure,
                                i_col,
                            );
                        }
                    }
                }
                for i_col in 0..self.num_tot {
                    let c = i_col as usize;
                    // Ignore any free columns, since they've been dealt with
                    // above
                    let dual_infeasibility = neg_i8_times(nonbasic_move[c], work_dual[c]);
                    if dual_infeasibility > self.dual_feasibility_tolerance {
                        let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                        add_to_decreasing_heap(
                            &mut self.num_hyper_chuzc_candidates,
                            max_num_hyper_chuzc_candidates,
                            &mut self.hyper_chuzc_measure,
                            &mut self.hyper_chuzc_candidate,
                            measure,
                            i_col,
                        );
                    }
                }
                // Sort the heap
                sort_decreasing_heap(
                    self.num_hyper_chuzc_candidates,
                    &mut self.hyper_chuzc_measure,
                    &mut self.hyper_chuzc_candidate,
                );
                self.initialise_hyper_chuzc = false;
                analysis.simplex_timer_stop(ChuzcHyperInitialiselClock);
                // Choose the first entry - if there is one
                if self.num_hyper_chuzc_candidates != 0 {
                    self.variable_in = self.hyper_chuzc_candidate[1];
                    best_measure = self.hyper_chuzc_measure[1];
                    self.max_hyper_chuzc_non_candidate_measure =
                        self.hyper_chuzc_measure[self.num_hyper_chuzc_candidates as usize];
                    if report_hyper_chuzc {
                        println!(
                            "Full CHUZC: Max         measure is {} for column {:4}, and max non-candidate measure of  {}",
                            gw(best_measure, 9),
                            self.variable_in,
                            gw(self.max_hyper_chuzc_non_candidate_measure, 9)
                        );
                    }
                }
            }
        } else {
            analysis.simplex_timer_start(ChuzcPrimalClock);
            // Choose any attractive nonbasic free column
            if num_nonbasic_free_col != 0 {
                let entry = self.nonbasic_free_col_set.entry();
                for ix in 0..num_nonbasic_free_col as usize {
                    let i_col = entry[ix];
                    let c = i_col as usize;
                    let dual_infeasibility = work_dual[c].abs();
                    if dual_infeasibility > self.dual_feasibility_tolerance
                        && dual_infeasibility * dual_infeasibility > best_measure * self.edge_weight_[c]
                    {
                        self.variable_in = i_col;
                        best_measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                    }
                }
            }
            // Now look at other columns
            for i_col in 0..self.num_tot {
                let c = i_col as usize;
                let dual_infeasibility = neg_i8_times(nonbasic_move[c], work_dual[c]);
                if dual_infeasibility > self.dual_feasibility_tolerance
                    && dual_infeasibility * dual_infeasibility > best_measure * self.edge_weight_[c]
                {
                    self.variable_in = i_col;
                    best_measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                }
            }
            analysis.simplex_timer_stop(ChuzcPrimalClock);
        }
    }

    fn use_variable_in(&mut self) -> bool {
        // Determine whether the chosen column is to be used
        let ekk = self.ekk();
        let vi = self.variable_in as usize;
        let updated_theta_dual = ekk.info_.workDual_[vi];
        // Determine the move direction - can't use nonbasicMove_[variable_in]
        // due to free columns
        self.move_in = if updated_theta_dual > 0.0 { -1 } else { 1 };
        // Unless the variable is free, nonbasicMove[variable_in] should be
        // the same as move_in
        if ekk.basis_.nonbasicMove_[vi] != 0 {
            debug_assert!(ekk.basis_.nonbasicMove_[vi] as HighsInt == self.move_in);
        }
        // FTRAN
        ekk.pivot_column_ftran(self.variable_in, &mut self.col_aq);
        // Compute the dual for the pivot column and compare it with the
        // updated value
        let computed_theta_dual = ekk.compute_dual_for_tableau_column(self.variable_in, &self.col_aq);
        ekk.debug_updated_dual(updated_theta_dual, computed_theta_dual);

        // Feed in the computed dual value
        ekk.info_.workDual_[vi] = computed_theta_dual;
        // Reassign theta_dual to be the computed value
        self.theta_dual = ekk.info_.workDual_[vi];
        // Determine whether theta_dual is too small or has changed sign
        let theta_dual_small = self.theta_dual.abs() <= self.dual_feasibility_tolerance;
        let theta_dual_sign_error = updated_theta_dual * computed_theta_dual <= 0.0;

        // If theta_dual is small, then it's no longer a dual infeasibility,
        // so reduce the number of dual infeasibilities. Otherwise an error
        // is identified in debugSimplex
        if theta_dual_small {
            ekk.info_.num_dual_infeasibilities -= 1;
        }
        if theta_dual_small || theta_dual_sign_error {
            // The computed dual is small or has a sign error, so don't use it
            let theta_dual_size = if theta_dual_small { "; too small" } else { "" };
            let theta_dual_sign = if theta_dual_sign_error { "; sign error" } else { "" };
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "Chosen entering variable {} (Iter = {}; Update = {}) has computed (updated) dual of {} ({}) so don't use it{}{}\n",
                    self.variable_in,
                    ekk.iteration_count_,
                    ekk.info_.update_count,
                    gw(computed_theta_dual, 10),
                    gw(updated_theta_dual, 10),
                    theta_dual_size,
                    theta_dual_sign
                ),
            );
            // If a significant computed dual has sign error, consider
            // reinverting
            if !theta_dual_small && ekk.info_.update_count > 0 {
                self.rebuild_reason = kRebuildReasonPossiblySingularBasis;
            }
            self.hyper_choose_column_clear();
            return false;
        }
        true
    }

    fn phase1_choose_row(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        let info = &ekk.info_;
        let base_lower = &info.baseLower_;
        let base_upper = &info.baseUpper_;
        let base_value = &info.baseValue_;
        let num_row = self.num_row;
        let tol = self.primal_feasibility_tolerance;
        analysis.simplex_timer_start(Chuzr1Clock);
        // Collect phase 1 theta lists
        let d_pivot_tol = if info.update_count < 10 {
            1e-9
        } else if info.update_count < 20 {
            1e-8
        } else {
            1e-7
        };
        self.ph1_sorter_r.clear();
        self.ph1_sorter_t.clear();
        for i in 0..self.col_aq.count as usize {
            let i_row = self.col_aq.index[i];
            let r = i_row as usize;
            let d_alpha = self.col_aq.array[r] * self.move_in as f64;

            // When the basic variable x[i] decrease
            if d_alpha > d_pivot_tol {
                // Whether it can become feasible by going below its upper
                // bound
                if base_value[r] > base_upper[r] + tol {
                    let d_feas_theta = (base_value[r] - base_upper[r] - tol) / d_alpha;
                    self.ph1_sorter_r.push((d_feas_theta, i_row));
                    self.ph1_sorter_t.push((d_feas_theta, i_row));
                }
                // Whether it can become infeasible (again) by going below its
                // lower bound
                if base_value[r] > base_lower[r] - tol && base_lower[r] > -kHighsInf {
                    let d_relax_theta = (base_value[r] - base_lower[r] + tol) / d_alpha;
                    let d_tight_theta = (base_value[r] - base_lower[r]) / d_alpha;
                    self.ph1_sorter_r.push((d_relax_theta, i_row - num_row));
                    self.ph1_sorter_t.push((d_tight_theta, i_row - num_row));
                }
            }

            // When the basic variable x[i] increase
            if d_alpha < -d_pivot_tol {
                // Whether it can become feasible by going above its lower
                // bound
                if base_value[r] < base_lower[r] - tol {
                    let d_feas_theta = (base_value[r] - base_lower[r] + tol) / d_alpha;
                    self.ph1_sorter_r.push((d_feas_theta, i_row - num_row));
                    self.ph1_sorter_t.push((d_feas_theta, i_row - num_row));
                }
                // Whether it can become infeasible (again) by going above its
                // upper bound
                if base_value[r] < base_upper[r] + tol && base_upper[r] < kHighsInf {
                    let d_relax_theta = (base_value[r] - base_upper[r] - tol) / d_alpha;
                    let d_tight_theta = (base_value[r] - base_upper[r]) / d_alpha;
                    self.ph1_sorter_r.push((d_relax_theta, i_row));
                    self.ph1_sorter_t.push((d_tight_theta, i_row));
                }
            }
        }

        analysis.simplex_timer_stop(Chuzr1Clock);
        // When there are no candidates at all, we can leave it here
        if self.ph1_sorter_r.is_empty() {
            self.row_out = kNoRowChosen;
            self.variable_out = -1;
            return;
        }

        // Now sort the relaxed theta to find the final break point. The
        // pairs are distinct, so any sort gives the order of the C++
        // pdqsort.
        analysis.simplex_timer_start(Chuzr2Clock);
        let cmp = |a: &(f64, HighsInt), b: &(f64, HighsInt)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        self.ph1_sorter_r.sort_unstable_by(cmp);
        let mut d_max_theta = self.ph1_sorter_r[0].0;
        let mut d_gradient = self.theta_dual.abs();
        for &(d_my_theta, index) in self.ph1_sorter_r.iter() {
            let i_row = if index >= 0 { index } else { index + num_row };
            d_gradient -= self.col_aq.array[i_row as usize].abs();
            // Stop when the gradient start to decrease
            if d_gradient <= 0.0 {
                break;
            }
            d_max_theta = d_my_theta;
        }

        // Find out the biggest possible alpha for pivot
        self.ph1_sorter_t.sort_unstable_by(cmp);
        let mut d_max_alpha = 0.0;
        let mut i_last = self.ph1_sorter_t.len();
        for (i, &(d_my_theta, index)) in self.ph1_sorter_t.iter().enumerate() {
            let i_row = if index >= 0 { index } else { index + num_row };
            let d_abs_alpha = self.col_aq.array[i_row as usize].abs();
            // Stop when the theta is too large
            if d_my_theta > d_max_theta {
                i_last = i;
                break;
            }
            // Update the maximal possible alpha
            if d_max_alpha < d_abs_alpha {
                d_max_alpha = d_abs_alpha;
            }
        }

        // Finally choose a pivot with good enough alpha, working backwards
        self.row_out = kNoRowChosen;
        self.variable_out = -1;
        self.move_out = 0;
        for i in (1..=i_last).rev() {
            let index = self.ph1_sorter_t[i - 1].1;
            let i_row = if index >= 0 { index } else { index + num_row };
            let d_abs_alpha = self.col_aq.array[i_row as usize].abs();
            if d_abs_alpha > d_max_alpha * 0.1 {
                self.row_out = i_row;
                self.move_out = if index >= 0 { 1 } else { -1 };
                break;
            }
        }
        analysis.simplex_timer_stop(Chuzr2Clock);
    }

    fn choose_row(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        let info = &ekk.info_;
        let base_lower = &info.baseLower_;
        let base_upper = &info.baseUpper_;
        let base_value = &info.baseValue_;
        let tol = self.primal_feasibility_tolerance;
        analysis.simplex_timer_start(Chuzr1Clock);
        // Initialise row_out so that aborting iteration before CHUZR can be
        // identified
        self.row_out = kNoRowChosen;

        // Choose row pass 1
        let alpha_tol = if info.update_count < 10 {
            1e-9
        } else if info.update_count < 20 {
            1e-8
        } else {
            1e-7
        };

        let mut relax_theta = 1e100;
        let mut relax_space;
        for i in 0..self.col_aq.count as usize {
            let r = self.col_aq.index[i] as usize;
            let alpha = self.col_aq.array[r] * self.move_in as f64;
            if alpha > alpha_tol {
                relax_space = base_value[r] - base_lower[r] + tol;
                if relax_space < relax_theta * alpha {
                    relax_theta = relax_space / alpha;
                }
            } else if alpha < -alpha_tol {
                relax_space = base_value[r] - base_upper[r] - tol;
                if relax_space > relax_theta * alpha {
                    relax_theta = relax_space / alpha;
                }
            }
        }
        analysis.simplex_timer_stop(Chuzr1Clock);

        analysis.simplex_timer_start(Chuzr2Clock);
        let mut best_alpha = 0.0;
        for i in 0..self.col_aq.count as usize {
            let i_row = self.col_aq.index[i];
            let r = i_row as usize;
            let alpha = self.col_aq.array[r] * self.move_in as f64;
            if alpha > alpha_tol {
                // Positive pivotal column entry
                let tight_space = base_value[r] - base_lower[r];
                if tight_space < relax_theta * alpha && best_alpha < alpha {
                    best_alpha = alpha;
                    self.row_out = i_row;
                }
            } else if alpha < -alpha_tol {
                // Negative pivotal column entry
                let tight_space = base_value[r] - base_upper[r];
                if tight_space > relax_theta * alpha && best_alpha < -alpha {
                    best_alpha = -alpha;
                    self.row_out = i_row;
                }
            }
        }
        analysis.simplex_timer_stop(Chuzr2Clock);
    }

    fn consider_bound_swap(&mut self) {
        let ekk = self.ekk();
        let info = &ekk.info_;
        let move_in = self.move_in as f64;

        // Compute the primal theta and see if we should have done a bound
        // flip instead
        if self.row_out == kNoRowChosen {
            debug_assert!(self.solve_phase == kSolvePhase2);
            // No binding ratio in CHUZR, so flip or unbounded
            self.theta_primal = move_in * kHighsInf;
            self.move_out = 0;
        } else {
            // Determine the step to the leaving bound
            debug_assert!(self.row_out >= 0);
            let ro = self.row_out as usize;
            self.alpha_col = self.col_aq.array[ro];
            // In phase 1, move_out depends on whether the leaving variable
            // is becoming feasible - moves up to lower (down to upper) - or
            // remaining feasible - moves down to lower (up to upper) - so
            // can't be set so easily as in phase 2
            if self.solve_phase == kSolvePhase2 {
                self.move_out = if self.alpha_col * move_in > 0.0 { -1 } else { 1 };
            }
            self.theta_primal = 0.0;
            if self.move_out == 1 {
                self.theta_primal = (info.baseValue_[ro] - info.baseUpper_[ro]) / self.alpha_col;
            } else {
                self.theta_primal = (info.baseValue_[ro] - info.baseLower_[ro]) / self.alpha_col;
            }
            debug_assert!(self.theta_primal > -kHighsInf && self.theta_primal < kHighsInf);
        }

        // Look to see if there is a bound flip
        let mut flipped = false;
        let vi = self.variable_in as usize;
        let lower_in = info.workLower_[vi];
        let upper_in = info.workUpper_[vi];
        self.value_in = info.workValue_[vi] + self.theta_primal;
        if self.move_in > 0 {
            if self.value_in > upper_in + self.primal_feasibility_tolerance {
                flipped = true;
                self.row_out = kNoRowChosen;
                self.value_in = upper_in;
                self.theta_primal = upper_in - lower_in;
            }
        } else if self.value_in < lower_in - self.primal_feasibility_tolerance {
            flipped = true;
            self.row_out = kNoRowChosen;
            self.value_in = lower_in;
            self.theta_primal = lower_in - upper_in;
        }
        let pivot_or_flipped = self.row_out >= 0 || flipped;
        if self.solve_phase == kSolvePhase2 && !pivot_or_flipped {
            // Check for possible unboundedness
            self.rebuild_reason = kRebuildReasonPossiblyPrimalUnbounded;
            return;
        }
        // Check for possible error
        debug_assert!(pivot_or_flipped);
        debug_assert!(flipped == (self.row_out == kNoRowChosen));
    }

    fn assess_pivot(&mut self) {
        debug_assert!(self.row_out >= 0);
        let ekk = self.ekk();
        // Record the pivot entry
        self.alpha_col = self.col_aq.array[self.row_out as usize];
        self.variable_out = ekk.basis_.basicIndex_[self.row_out as usize];

        // Compute the tableau row - unit BTRAN and PRICE
        ekk.unit_btran(self.row_out, &mut self.row_ep);
        let quad_precision = false;
        ekk.tableau_row_price(quad_precision, &self.row_ep, &mut self.row_ap, kDebugReportOff);

        // Checks row-wise pivot against column-wise pivot for numerical
        // trouble
        self.update_verify();
    }

    fn update(&mut self) {
        let ekk = self.ekk();
        // Perform update operations that are independent of phase
        debug_assert!(self.rebuild_reason == 0);
        let flipped = self.row_out < 0;
        let vi = self.variable_in as usize;
        if flipped {
            self.variable_out = self.variable_in;
            self.alpha_col = 0.0;
            self.numerical_trouble = 0.0;
            ekk.info_.workValue_[vi] = self.value_in;
            debug_assert!(ekk.basis_.nonbasicMove_[vi] as HighsInt == self.move_in);
            ekk.basis_.nonbasicMove_[vi] = -self.move_in as i8;
        } else {
            // Adjust perturbation if leaving equation
            self.adjust_perturbed_equation_out();
        }

        // Start hyper-sparse CHUZC, that takes place through
        // phase1UpdatePrimal()
        self.hyper_choose_column_start();

        if self.solve_phase == kSolvePhase1 {
            // Update primal values, and identify any infeasibilities
            self.phase1_update_primal();
            // Update the duals with respect to feasibility changes
            self.basic_feasibility_change_update_dual();
            // For hyper-sparse CHUZC, analyse the duals that have just
            // changed
            self.hyper_choose_column_basic_feasibility_change();
        } else {
            // Update primal values, and identify any infeasibilities
            self.phase2_update_primal(false);
        }

        debug_assert!(
            self.rebuild_reason == kRebuildReasonNo
                || self.rebuild_reason == kRebuildReasonPrimalInfeasibleInPrimalSimplex
        );

        if flipped {
            ekk.info_.primal_bound_swap += 1;
            ekk.invalidate_dual_infeasibility_record();
            self.iteration_analysis();
            self.local_report_iter(false);
            self.num_flip_since_rebuild += 1;
            // Update the synthetic clock for UPDATE
            ekk.total_synthetic_tick_ += self.col_aq.synthetic_tick;
            return;
        }

        debug_assert!(self.row_out >= 0);
        // Now set the value of the entering variable
        ekk.info_.baseValue_[self.row_out as usize] = self.value_in;
        // Consider whether the entering value is feasible and, if not, take
        // action
        self.consider_infeasible_value_in();

        // Update the dual values
        self.theta_dual = ekk.info_.workDual_[vi];
        self.update_dual();

        // Update any non-unit primal edge weights
        if self.edge_weight_mode == EdgeWeightMode::kDevex {
            self.update_devex();
        } else if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            self.debug_primal_steepest_edge_weights_message("before update");
            self.update_primal_steepest_edge_weights();
        }

        // If entering column was nonbasic free, remove it from the set
        self.remove_nonbasic_free_column();

        // For hyper-sparse CHUZC, analyse the duals and weights that have
        // just changed
        self.hyper_choose_column_dual_change();

        if ekk.status_.has_dual_steepest_edge_weights {
            ekk.dev_debug_dual_steepest_edge_weights("before update");
            self.update_dual_steepest_edge_weights();
        }
        // Perform pivoting
        ekk.transform_for_update(&mut self.col_aq, &mut self.row_ep, self.variable_in, &mut self.row_out);
        ekk.update_pivots(self.variable_in, self.row_out, self.move_out);
        let row_out = [self.row_out];
        ekk.update_factor(&mut self.col_aq, &mut self.row_ep, &row_out, &mut self.rebuild_reason);
        if ekk.status_.has_dual_steepest_edge_weights {
            ekk.dev_debug_dual_steepest_edge_weights("after  update");
        }
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            self.debug_primal_steepest_edge_weights_message("after update");
        }
        ekk.update_matrix(self.variable_in, self.variable_out);
        if ekk.info_.update_count >= ekk.info_.update_limit {
            self.rebuild_reason = kRebuildReasonUpdateLimitReached;
        }

        // Update the iteration count
        ekk.iteration_count_ += 1;

        // Reset the devex when there are too many errors
        if self.edge_weight_mode == EdgeWeightMode::kDevex && self.num_bad_devex_weight_ > kAllowedNumBadDevexWeight {
            self.initialise_devex_framework();
        }

        // Report on the iteration
        self.iteration_analysis();
        self.local_report_iter(false);

        // Update the synthetic clock for UPDATE
        ekk.total_synthetic_tick_ += self.col_aq.synthetic_tick;
        ekk.total_synthetic_tick_ += self.row_ep.synthetic_tick;

        // Perform hyper-sparse CHUZC
        self.hyper_choose_column();
    }

    fn hyper_choose_column(&mut self) {
        if !self.use_hyper_chuzc {
            return;
        }
        if self.initialise_hyper_chuzc {
            return;
        }
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(ChuzcHyperClock);
        let nonbasic_move = &ekk.basis_.nonbasicMove_;
        let nonbasic_flag = &ekk.basis_.nonbasicFlag_;
        let work_dual = &ekk.info_.workDual_;
        if report_hyper_chuzc {
            print!(
                "H-S  CHUZC: Max changed measure is {} for column {:4}",
                gw(self.max_changed_measure_value, 9),
                self.max_changed_measure_column
            );
        }
        let mut best_measure = self.max_changed_measure_value;
        self.variable_in = -1;
        if self.max_changed_measure_column >= 0 && work_dual[self.max_changed_measure_column as usize] != 0.0 {
            // Use max_changed_measure_column if it is well defined and has
            // nonzero dual. It may have been set and then subsequently
            // become zero
            self.variable_in = self.max_changed_measure_column;
        }
        let consider_nonbasic_free_column = self.nonbasic_free_col_set.count() != 0;
        if self.num_hyper_chuzc_candidates != 0 {
            for i_entry in 1..=self.num_hyper_chuzc_candidates as usize {
                let i_col = self.hyper_chuzc_candidate[i_entry];
                let c = i_col as usize;
                if nonbasic_flag[c] == kNonbasicFlagFalse {
                    debug_assert!(nonbasic_move[c] == 0);
                    continue;
                }
                // Assess any dual infeasibility
                let mut dual_infeasibility = neg_i8_times(nonbasic_move[c], work_dual[c]);
                if consider_nonbasic_free_column && self.nonbasic_free_col_set.in_(i_col) {
                    dual_infeasibility = work_dual[c].abs();
                }
                if dual_infeasibility > self.dual_feasibility_tolerance
                    && dual_infeasibility * dual_infeasibility > best_measure * self.edge_weight_[c]
                {
                    best_measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[c];
                    self.variable_in = i_col;
                }
            }
        }
        if self.variable_in != self.max_changed_measure_column {
            if report_hyper_chuzc {
                print!(
                    ", and after HS CHUZC set it is now {} for column {:4}",
                    gw(best_measure, 9),
                    self.variable_in
                );
            }
            self.max_hyper_chuzc_non_candidate_measure =
                f64_max(self.max_changed_measure_value, self.max_hyper_chuzc_non_candidate_measure);
        }
        if best_measure >= self.max_hyper_chuzc_non_candidate_measure {
            // Candidate is at least as good as any unknown column, so accept
            // it
            self.done_next_chuzc = true;
            if report_hyper_chuzc {
                println!(
                    ", and no       has  measure >  {}",
                    gw(self.max_hyper_chuzc_non_candidate_measure, 9)
                );
            }
        } else {
            // Candidate isn't as good as best unknown column, so do a full
            // CHUZC. Shouldn't claim to have done the next CHUZC
            debug_assert!(!self.done_next_chuzc);
            self.done_next_chuzc = false;
            self.initialise_hyper_chuzc = true;
            if report_hyper_chuzc {
                println!(
                    ", but some may have measure >= {}",
                    gw(self.max_hyper_chuzc_non_candidate_measure, 9)
                );
            }
        }
        analysis.simplex_timer_stop(ChuzcHyperClock);
    }

    fn hyper_choose_column_start(&mut self) {
        self.max_changed_measure_value = 0.0;
        self.max_changed_measure_column = -1;
        self.done_next_chuzc = false;
    }

    fn hyper_choose_column_clear(&mut self) {
        self.initialise_hyper_chuzc = self.use_hyper_chuzc;
        self.max_hyper_chuzc_non_candidate_measure = -1.0;
        self.done_next_chuzc = false;
    }

    fn hyper_choose_column_changed_infeasibility(&mut self, infeasibility: f64, i_col: HighsInt) {
        let c = i_col as usize;
        if infeasibility * infeasibility > self.max_changed_measure_value * self.edge_weight_[c] {
            self.max_hyper_chuzc_non_candidate_measure =
                f64_max(self.max_changed_measure_value, self.max_hyper_chuzc_non_candidate_measure);
            self.max_changed_measure_value = infeasibility * infeasibility / self.edge_weight_[c];
            self.max_changed_measure_column = i_col;
        } else if infeasibility * infeasibility > self.max_hyper_chuzc_non_candidate_measure * self.edge_weight_[c] {
            self.max_hyper_chuzc_non_candidate_measure = infeasibility * infeasibility / self.edge_weight_[c];
        }
    }

    fn hyper_choose_column_basic_feasibility_change(&mut self) {
        if !self.use_hyper_chuzc {
            return;
        }
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(ChuzcHyperBasicFeasibilityChangeClock);
        let work_dual = &ekk.info_.workDual_;
        let nonbasic_move = &ekk.basis_.nonbasicMove_;
        let mut to_entry: HighsInt = 0;
        let use_row_indices =
            ekk.simplex_nla_.sparse_loop_style(self.row_basic_feasibility_change.count, self.num_col, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_col = if use_row_indices {
                self.row_basic_feasibility_change.index[i_entry as usize]
            } else {
                i_entry
            };
            let dual_infeasibility = neg_i8_times(nonbasic_move[i_col as usize], work_dual[i_col as usize]);
            if dual_infeasibility > self.dual_feasibility_tolerance {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        let use_col_indices =
            ekk.simplex_nla_.sparse_loop_style(self.col_basic_feasibility_change.count, self.num_row, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_col_indices {
                self.col_basic_feasibility_change.index[i_entry as usize]
            } else {
                i_entry
            };
            let i_col = self.num_col + i_row;
            let dual_infeasibility = neg_i8_times(nonbasic_move[i_col as usize], work_dual[i_col as usize]);
            if dual_infeasibility > self.dual_feasibility_tolerance {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        // Any nonbasic free columns will be handled explicitly in
        // hyperChooseColumnDualChange, so only look at them here if not
        // flipping
        let num_nonbasic_free_col = self.nonbasic_free_col_set.count();
        if self.row_out < 0 && num_nonbasic_free_col != 0 {
            for i_entry in 0..num_nonbasic_free_col as usize {
                let i_col = self.nonbasic_free_col_set.entry()[i_entry];
                let dual_infeasibility = work_dual[i_col as usize].abs();
                if dual_infeasibility > self.dual_feasibility_tolerance {
                    self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
                }
            }
        }
        analysis.simplex_timer_stop(ChuzcHyperBasicFeasibilityChangeClock);
    }

    fn hyper_choose_column_dual_change(&mut self) {
        if !self.use_hyper_chuzc {
            return;
        }
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(ChuzcHyperDualClock);
        let work_dual = &ekk.info_.workDual_;
        let nonbasic_move = &ekk.basis_.nonbasicMove_;
        let mut to_entry: HighsInt = 0;
        // Look at changes in the columns and assess any dual infeasibility
        let use_row_indices = ekk.simplex_nla_.sparse_loop_style(self.row_ap.count, self.num_col, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_col = if use_row_indices { self.row_ap.index[i_entry as usize] } else { i_entry };
            let dual_infeasibility = neg_i8_times(nonbasic_move[i_col as usize], work_dual[i_col as usize]);
            if i_col == check_column && ekk.iteration_count_ >= check_iter && report_hyper_chuzc {
                let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[i_col as usize];
                println!("Changing column {}: measure = {} ", check_column, g(measure));
            }
            if dual_infeasibility > self.dual_feasibility_tolerance {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        // Look at changes in the rows and assess any dual infeasibility
        let use_col_indices = ekk.simplex_nla_.sparse_loop_style(self.row_ep.count, self.num_row, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_col_indices { self.row_ep.index[i_entry as usize] } else { i_entry };
            let i_col = i_row + self.num_col;
            let dual_infeasibility = neg_i8_times(nonbasic_move[i_col as usize], work_dual[i_col as usize]);
            if i_col == check_column && ekk.iteration_count_ >= check_iter && report_hyper_chuzc {
                let measure = dual_infeasibility * dual_infeasibility / self.edge_weight_[i_col as usize];
                println!("Changing column {}: measure = {} ", check_column, g(measure));
            }
            if dual_infeasibility > self.dual_feasibility_tolerance {
                self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
            }
        }
        // Look for measure changes in any nonbasic free columns and assess
        // any dual infeasibility
        let num_nonbasic_free_col = self.nonbasic_free_col_set.count();
        if num_nonbasic_free_col != 0 {
            for i_entry in 0..num_nonbasic_free_col as usize {
                let i_col = self.nonbasic_free_col_set.entry()[i_entry];
                let dual_infeasibility = work_dual[i_col as usize].abs();
                if dual_infeasibility > self.dual_feasibility_tolerance {
                    self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
                }
            }
        }
        // Assess any dual infeasibility for the leaving column - should be
        // dual feasible!
        let i_col = self.variable_out;
        let dual_infeasibility = neg_i8_times(nonbasic_move[i_col as usize], work_dual[i_col as usize]);
        if dual_infeasibility > self.dual_feasibility_tolerance {
            println!("Dual infeasibility {} for leaving column!", g(dual_infeasibility));
            debug_assert!(dual_infeasibility <= self.dual_feasibility_tolerance);
            self.hyper_choose_column_changed_infeasibility(dual_infeasibility, i_col);
        }
        analysis.simplex_timer_stop(ChuzcHyperDualClock);
    }

    fn update_dual(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(UpdateDualClock);
        debug_assert!(self.alpha_col != 0.0);
        debug_assert!(self.row_out >= 0);
        let work_dual = &mut ekk.info_.workDual_;
        self.theta_dual = work_dual[self.variable_in as usize] / self.alpha_col;
        for i_el in 0..self.row_ap.count as usize {
            let i_col = self.row_ap.index[i_el] as usize;
            work_dual[i_col] -= self.theta_dual * self.row_ap.array[i_col];
        }
        for i_el in 0..self.row_ep.count as usize {
            let i_row = self.row_ep.index[i_el] as usize;
            let i_col = i_row + self.num_col as usize;
            work_dual[i_col] -= self.theta_dual * self.row_ep.array[i_row];
        }
        // Dual for the pivot
        work_dual[self.variable_in as usize] = 0.0;
        work_dual[self.variable_out as usize] = -self.theta_dual;

        ekk.invalidate_dual_infeasibility_record();
        // After dual update in primal simplex the dual objective value is
        // not known
        ekk.status_.has_dual_objective_value = false;
        analysis.simplex_timer_stop(UpdateDualClock);
    }
}

impl HEkkPrimal {
    fn phase1_compute_dual(&mut self) {
        let ekk = self.ekk();
        let num_row = self.num_row;
        let num_col = self.num_col;
        let num_tot = self.num_tot as usize;

        let mut buffer = HVector::default();
        buffer.setup(num_row);
        buffer.clear();
        buffer.count = 0;
        // Accumulate costs for checking
        ekk.info_.workCost_.clear();
        ekk.info_.workCost_.resize(num_tot, 0.0);
        // Zero the dual values
        ekk.info_.workDual_.clear();
        ekk.info_.workDual_.resize(num_tot, 0.0);
        // Determine the base value for cost perturbation
        let base = ekk.info_.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        for i_row in 0..num_row {
            let r = i_row as usize;
            let value = ekk.info_.baseValue_[r];
            let lower = ekk.info_.baseLower_[r];
            let upper = ekk.info_.baseUpper_[r];
            let mut bound_violated: HighsInt = 0;
            if value < lower - self.primal_feasibility_tolerance {
                bound_violated = -1;
            } else if value > upper + self.primal_feasibility_tolerance {
                bound_violated = 1;
            }
            if bound_violated == 0 {
                continue;
            }
            let mut cost = bound_violated as f64;
            if base != 0.0 {
                cost *= 1.0 + base * ekk.info_.numTotRandomValue_[r];
            }
            buffer.array[r] = cost;
            buffer.index[buffer.count as usize] = i_row;
            buffer.count += 1;
        }
        if buffer.count <= 0 {
            // Strange, should be a non-trivial RHS
            debug_assert!(buffer.count > 0);
            return;
        }
        for i_row in 0..num_row as usize {
            ekk.info_.workCost_[ekk.basis_.basicIndex_[i_row] as usize] = buffer.array[i_row];
        }
        // Full BTRAN
        ekk.full_btran(&mut buffer);
        // Full PRICE
        let mut buffer_long = HVector::default();
        buffer_long.setup(num_col);
        ekk.full_price(&buffer, &mut buffer_long);

        let nonbasic_flag = &ekk.basis_.nonbasicFlag_;
        for i_col in 0..num_col as usize {
            ekk.info_.workDual_[i_col] = neg_i8_times(nonbasic_flag[i_col], buffer_long.array[i_col]);
        }
        for i_row in 0..num_row as usize {
            let i_col = i_row + num_col as usize;
            ekk.info_.workDual_[i_col] = neg_i8_times(nonbasic_flag[i_col], buffer.array[i_row]);
        }
    }

    fn phase1_update_primal(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(UpdatePrimalClock);
        let info = &mut ekk.info_;
        self.col_basic_feasibility_change.clear();
        // Determine the base value for cost perturbation
        let base = info.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        for i_el in 0..self.col_aq.count as usize {
            let i_row = self.col_aq.index[i_el];
            let r = i_row as usize;
            info.baseValue_[r] -= self.theta_primal * self.col_aq.array[r];
            let i_col = ekk.basis_.basicIndex_[r];
            let c = i_col as usize;
            let was_cost = info.workCost_[c];
            let value = info.baseValue_[r];
            let lower = info.baseLower_[r];
            let upper = info.baseUpper_[r];
            let mut bound_violated: HighsInt = 0;
            if value < lower - self.primal_feasibility_tolerance {
                bound_violated = -1;
            } else if value > upper + self.primal_feasibility_tolerance {
                bound_violated = 1;
            }
            let mut cost = bound_violated as f64;
            if base != 0.0 {
                cost *= 1.0 + base * info.numTotRandomValue_[r];
            }
            info.workCost_[c] = cost;
            if was_cost != 0.0 {
                if cost == 0.0 {
                    info.num_primal_infeasibilities -= 1;
                }
            } else if cost != 0.0 {
                info.num_primal_infeasibilities += 1;
            }
            let delta_cost = cost - was_cost;
            if delta_cost != 0.0 {
                self.col_basic_feasibility_change.array[r] = delta_cost;
                let n = self.col_basic_feasibility_change.count as usize;
                self.col_basic_feasibility_change.index[n] = i_row;
                self.col_basic_feasibility_change.count += 1;
                if i_col >= self.num_col {
                    info.workDual_[c] += delta_cost;
                }
            }
        }
        // Don't set baseValue[row_out] yet so that dual update due to
        // feasibility changes is done correctly
        ekk.invalidate_primal_max_sum_infeasibility_record();
        analysis.simplex_timer_stop(UpdatePrimalClock);
    }

    fn consider_infeasible_value_in(&mut self) {
        debug_assert!(self.row_out >= 0);
        let ekk = self.ekk();
        let info = &mut ekk.info_;
        let vi = self.variable_in as usize;
        // Determine the base value for cost perturbation
        let base = info.primal_simplex_phase1_cost_perturbation_multiplier * 5e-7;
        let lower = info.workLower_[vi];
        let upper = info.workUpper_[vi];
        let mut bound_violated: HighsInt = 0;
        if self.value_in < lower - self.primal_feasibility_tolerance {
            bound_violated = -1;
        } else if self.value_in > upper + self.primal_feasibility_tolerance {
            bound_violated = 1;
        }
        if bound_violated == 0 {
            return;
        }
        // The primal value of the entering variable is not feasible
        if self.solve_phase == kSolvePhase1 {
            info.num_primal_infeasibilities += 1;
            let mut cost = bound_violated as f64;
            if base != 0.0 {
                cost *= 1.0 + base * info.numTotRandomValue_[self.row_out as usize];
            }
            info.workCost_[vi] = cost;
            info.workDual_[vi] += cost;
        } else if primal_correction_strategy == kSimplexPrimalCorrectionStrategyNone {
            let primal_infeasibility = if bound_violated < 0 { lower - self.value_in } else { self.value_in - upper };
            info.num_primal_infeasibilities += 1;
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kWarning,
                &format!(
                    "Entering variable has primal infeasibility of {} for [{}, {}, {}]\n",
                    g(primal_infeasibility),
                    g(lower),
                    g(self.value_in),
                    g(upper)
                ),
            );
            self.rebuild_reason = kRebuildReasonPrimalInfeasibleInPrimalSimplex;
        } else {
            let mut bound_shift = 0.0;
            let random_value = info.numTotRandomValue_[vi];
            if bound_violated > 0 {
                // Perturb the upper bound to accommodate the infeasibility
                self.shift_bound(false, self.variable_in, self.value_in, random_value, &mut info.workUpper_[vi], &mut bound_shift);
                info.workUpperShift_[vi] += bound_shift;
            } else {
                // Perturb the lower bound to accommodate the infeasibility
                self.shift_bound(true, self.variable_in, self.value_in, random_value, &mut info.workLower_[vi], &mut bound_shift);
                info.workLowerShift_[vi] += bound_shift;
            }
            info.bounds_perturbed = true;
        }
        ekk.invalidate_primal_max_sum_infeasibility_record();
    }

    fn phase2_update_primal(&mut self, initialise: bool) {
        if initialise {
            self.max_max_local_primal_infeasibility_ = 0.0;
            self.max_max_ignored_violation_ = 0.0;
            return;
        }
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(UpdatePrimalClock);
        let info = &mut ekk.info_;
        let mut primal_infeasible = false;
        let mut max_local_primal_infeasibility = 0.0;
        let mut max_ignored_violation = 0.0;
        let ignore_bounds = primal_correction_strategy == kSimplexPrimalCorrectionStrategyInRebuild;
        debug_assert!(primal_correction_strategy == kSimplexPrimalCorrectionStrategyAlways);
        let mut to_entry: HighsInt = 0;
        let use_col_indices = ekk.simplex_nla_.sparse_loop_style(self.col_aq.count, self.num_row, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_col_indices { self.col_aq.index[i_entry as usize] } else { i_entry };
            let r = i_row as usize;
            info.baseValue_[r] -= self.theta_primal * self.col_aq.array[r];
            // Determine whether a bound is violated and take action
            let lower = info.baseLower_[r];
            let upper = info.baseUpper_[r];
            let value = info.baseValue_[r];
            let mut bound_violated: HighsInt = 0;
            if value < lower - self.primal_feasibility_tolerance {
                bound_violated = -1;
            } else if value > upper + self.primal_feasibility_tolerance {
                bound_violated = 1;
            }
            if bound_violated == 0 {
                continue;
            }
            // A bound is violated
            if primal_correction_strategy == kSimplexPrimalCorrectionStrategyNone {
                // Not used
                debug_assert!(111 == 222);
                let primal_infeasibility = if bound_violated < 0 { lower - value } else { value - upper };
                max_local_primal_infeasibility = f64_max(primal_infeasibility, max_local_primal_infeasibility);
                if primal_infeasibility > self.primal_feasibility_tolerance {
                    info.num_primal_infeasibilities += 1;
                    primal_infeasible = true;
                }
            } else if ignore_bounds {
                // Not used
                debug_assert!(111 == 333);
                let ignored_violation = if bound_violated < 0 { lower - value } else { value - upper };
                max_ignored_violation = f64_max(ignored_violation, max_ignored_violation);
            } else {
                let i_col = ekk.basis_.basicIndex_[r];
                let c = i_col as usize;
                let mut bound_shift = 0.0;
                if bound_violated > 0 {
                    // Perturb the upper bound to accommodate the infeasibility
                    self.shift_bound(
                        false,
                        i_col,
                        info.baseValue_[r],
                        info.numTotRandomValue_[c],
                        &mut info.workUpper_[c],
                        &mut bound_shift,
                    );
                    info.baseUpper_[r] = info.workUpper_[c];
                    info.workUpperShift_[c] += bound_shift;
                } else {
                    // Perturb the lower bound to accommodate the infeasibility
                    self.shift_bound(
                        true,
                        i_col,
                        info.baseValue_[r],
                        info.numTotRandomValue_[c],
                        &mut info.workLower_[c],
                        &mut bound_shift,
                    );
                    info.baseLower_[r] = info.workLower_[c];
                    info.workLowerShift_[c] += bound_shift;
                }
                info.bounds_shifted = true;
                debug_assert!(bound_shift > 0.0);
            }
        }
        if primal_infeasible {
            self.rebuild_reason = kRebuildReasonPrimalInfeasibleInPrimalSimplex;
            if max_local_primal_infeasibility > self.max_max_local_primal_infeasibility_ * 2.0 {
                self.max_max_local_primal_infeasibility_ = max_local_primal_infeasibility;
                println!("phase2UpdatePrimal: max_local_primal_infeasibility = {}", g(max_local_primal_infeasibility));
            }
            ekk.invalidate_primal_max_sum_infeasibility_record();
        }
        if max_ignored_violation > self.max_max_ignored_violation_ * 2.0 {
            self.max_max_ignored_violation_ = max_ignored_violation;
            println!("phase2UpdatePrimal: max_ignored_violation = {}", g(max_ignored_violation));
        }
        let info = &mut ekk.info_;
        info.updated_primal_objective_value += info.workDual_[self.variable_in as usize] * self.theta_primal;

        analysis.simplex_timer_stop(UpdatePrimalClock);
    }

    fn correct_primal(&mut self, initialise: bool) -> bool {
        if primal_correction_strategy == kSimplexPrimalCorrectionStrategyNone {
            return true;
        }
        if initialise {
            self.max_max_primal_correction_ = 0.0;
            return true;
        }
        debug_assert!(self.solve_phase == kSolvePhase2);
        let ekk = self.ekk();
        let info = &mut ekk.info_;
        let mut num_primal_correction: HighsInt = 0;
        let mut max_primal_correction = 0.0;
        let mut sum_primal_correction = 0.0;
        let mut num_primal_correction_skipped: HighsInt = 0;
        for i_row in 0..self.num_row as usize {
            let lower = info.baseLower_[i_row];
            let upper = info.baseUpper_[i_row];
            let value = info.baseValue_[i_row];
            let mut bound_violated: HighsInt = 0;
            if value < lower - self.primal_feasibility_tolerance {
                bound_violated = -1;
            } else if value > upper + self.primal_feasibility_tolerance {
                bound_violated = 1;
            }
            if bound_violated != 0 {
                if info.allow_bound_perturbation {
                    let i_col = ekk.basis_.basicIndex_[i_row];
                    let c = i_col as usize;
                    let mut bound_shift = 0.0;
                    if bound_violated > 0 {
                        // Perturb the upper bound to accommodate the
                        // infeasibility
                        self.shift_bound(
                            false,
                            i_col,
                            info.baseValue_[i_row],
                            info.numTotRandomValue_[c],
                            &mut info.workUpper_[c],
                            &mut bound_shift,
                        );
                        info.baseUpper_[i_row] = info.workUpper_[c];
                        info.workUpperShift_[c] += bound_shift;
                    } else {
                        // Perturb the lower bound to accommodate the
                        // infeasibility
                        self.shift_bound(
                            true,
                            i_col,
                            info.baseValue_[i_row],
                            info.numTotRandomValue_[c],
                            &mut info.workLower_[c],
                            &mut bound_shift,
                        );
                        info.baseLower_[i_row] = info.workLower_[c];
                        info.workLowerShift_[c] += bound_shift;
                    }
                    debug_assert!(bound_shift > 0.0);
                    num_primal_correction += 1;
                    max_primal_correction = f64_max(bound_shift, max_primal_correction);
                    sum_primal_correction += bound_shift;
                    info.bounds_perturbed = true;
                } else {
                    // Bound perturbation is not permitted
                    num_primal_correction_skipped += 1;
                }
            }
        }
        if num_primal_correction_skipped != 0 {
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kError,
                &format!("correctPrimal: Missed {} bound shifts\n", num_primal_correction_skipped),
            );
            if kAllowDeveloperAssert {
                debug_assert!(num_primal_correction_skipped == 0);
            }
            return false;
        }
        if max_primal_correction > 2.0 * self.max_max_primal_correction_ {
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "phase2CorrectPrimal: num / max / sum primal corrections = {} / {} / {}\n",
                    num_primal_correction,
                    g(max_primal_correction),
                    g(sum_primal_correction)
                ),
            );
            self.max_max_primal_correction_ = max_primal_correction;
        }
        true
    }

    fn basic_feasibility_change_update_dual(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(UpdateDualBasicFeasibilityChangeClock);
        self.basic_feasibility_change_btran();
        self.basic_feasibility_change_price();
        let info = &mut ekk.info_;
        let mut to_entry: HighsInt = 0;
        let use_row_indices =
            ekk.simplex_nla_.sparse_loop_style(self.row_basic_feasibility_change.count, self.num_col, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_col = if use_row_indices {
                self.row_basic_feasibility_change.index[i_entry as usize]
            } else {
                i_entry
            } as usize;
            info.workDual_[i_col] -= self.row_basic_feasibility_change.array[i_col];
        }
        let use_col_indices =
            ekk.simplex_nla_.sparse_loop_style(self.col_basic_feasibility_change.count, self.num_row, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_col_indices {
                self.col_basic_feasibility_change.index[i_entry as usize]
            } else {
                i_entry
            } as usize;
            let i_col = self.num_col as usize + i_row;
            info.workDual_[i_col] -= self.col_basic_feasibility_change.array[i_row];
        }
        ekk.invalidate_dual_infeasibility_record();
        analysis.simplex_timer_stop(UpdateDualBasicFeasibilityChangeClock);
    }

    fn basic_feasibility_change_btran(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(BtranBasicFeasibilityChangeClock);
        let solver_num_row = ekk.lp_.num_row_;
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_before(
                kSimplexNlaBtranBasicFeasibilityChange,
                &self.col_basic_feasibility_change,
                ekk.info_.col_basic_feasibility_change_density,
            );
        }
        ekk.simplex_nla_.btran(
            &mut self.col_basic_feasibility_change,
            ekk.info_.col_basic_feasibility_change_density,
            analysis.pointer_serial_factor_clocks(),
        );
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_after(kSimplexNlaBtranBasicFeasibilityChange, &self.col_basic_feasibility_change);
        }
        let local_density = self.col_basic_feasibility_change.count as f64 / solver_num_row as f64;
        let mut density = ekk.info_.col_basic_feasibility_change_density;
        ekk.update_operation_result_density(local_density, &mut density);
        ekk.info_.col_basic_feasibility_change_density = density;
        analysis.simplex_timer_stop(BtranBasicFeasibilityChangeClock);
    }

    fn basic_feasibility_change_price(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(PriceBasicFeasibilityChangeClock);
        let local_density = 1.0 * self.col_basic_feasibility_change.count as f64 / self.num_row as f64;
        let mut use_col_price = false;
        let mut use_row_price_w_switch = false;
        ekk.choose_price_technique(
            ekk.info_.price_strategy,
            local_density,
            &mut use_col_price,
            &mut use_row_price_w_switch,
        );
        if analysis.analyse_simplex_summary_data {
            if use_col_price {
                let expected_density = 1.0;
                analysis.operation_record_before(
                    kSimplexNlaPriceBasicFeasibilityChange,
                    &self.col_basic_feasibility_change,
                    expected_density,
                );
                analysis.num_col_price += 1;
            } else if use_row_price_w_switch {
                analysis.operation_record_before(
                    kSimplexNlaPriceBasicFeasibilityChange,
                    &self.col_basic_feasibility_change,
                    ekk.info_.col_basic_feasibility_change_density,
                );
                analysis.num_row_price_with_switch += 1;
            } else {
                analysis.operation_record_before(
                    kSimplexNlaPriceBasicFeasibilityChange,
                    &self.col_basic_feasibility_change,
                    ekk.info_.col_basic_feasibility_change_density,
                );
                analysis.num_row_price += 1;
            }
        }
        self.row_basic_feasibility_change.clear();
        let quad_precision = false;
        if use_col_price {
            // Perform column-wise PRICE
            ekk.lp_.a_matrix_.price_by_column(
                quad_precision,
                &mut self.row_basic_feasibility_change,
                &self.col_basic_feasibility_change,
                kDebugReportOff,
            );
        } else if use_row_price_w_switch {
            // Perform hyper-sparse row-wise PRICE, but switch if the density
            // of row_basic_feasibility_change becomes extreme
            let switch_density = kHyperPriceDensity;
            ekk.ar_matrix_.price_by_row_with_switch(
                quad_precision,
                &mut self.row_basic_feasibility_change,
                &self.col_basic_feasibility_change,
                ekk.info_.row_basic_feasibility_change_density,
                0,
                switch_density,
                kDebugReportOff,
            );
        } else {
            // Perform hyper-sparse row-wise PRICE
            ekk.ar_matrix_.price_by_row(
                quad_precision,
                &mut self.row_basic_feasibility_change,
                &self.col_basic_feasibility_change,
                kDebugReportOff,
            );
        }
        if use_col_price {
            // Column-wise PRICE computes components corresponding to basic
            // variables, so zero these by exploiting the fact that, for basic
            // variables, nonbasicFlag[*]=0
            let nonbasic_flag = &ekk.basis_.nonbasicFlag_;
            for i_col in 0..self.num_col as usize {
                self.row_basic_feasibility_change.array[i_col] *= nonbasic_flag[i_col] as f64;
            }
        }
        // Update the record of average row_basic_feasibility_change density
        let local_row_density = self.row_basic_feasibility_change.count as f64 / self.num_col as f64;
        let mut density = ekk.info_.row_basic_feasibility_change_density;
        ekk.update_operation_result_density(local_row_density, &mut density);
        ekk.info_.row_basic_feasibility_change_density = density;
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_after(kSimplexNlaPriceBasicFeasibilityChange, &self.row_basic_feasibility_change);
        }
        analysis.simplex_timer_stop(PriceBasicFeasibilityChangeClock);
    }

    fn initialise_devex_framework(&mut self) {
        let ekk = self.ekk();
        let num_tot = self.num_tot as usize;
        self.edge_weight_.clear();
        self.edge_weight_.resize(num_tot, 1.0);
        self.devex_index_.clear();
        self.devex_index_.resize(num_tot, 0);
        for i_col in 0..num_tot {
            let nonbasic_flag = ekk.basis_.nonbasicFlag_[i_col] as HighsInt;
            self.devex_index_[i_col] = nonbasic_flag * nonbasic_flag;
        }
        self.num_devex_iterations_ = 0;
        self.num_bad_devex_weight_ = 0;
        if report_hyper_chuzc {
            println!("initialiseDevexFramework");
        }
        self.hyper_choose_column_clear();
    }

    fn update_devex(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(DevexUpdateWeightClock);
        // Compute the pivot weight from the reference set
        let mut d_pivot_weight = 0.0;
        let mut to_entry: HighsInt = 0;
        let use_col_indices = ekk.simplex_nla_.sparse_loop_style(self.col_aq.count, self.num_row, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_col_indices { self.col_aq.index[i_entry as usize] } else { i_entry } as usize;
            let i_col = ekk.basis_.basicIndex_[i_row] as usize;
            let d_alpha = self.devex_index_[i_col] as f64 * self.col_aq.array[i_row];
            d_pivot_weight += d_alpha * d_alpha;
        }
        let vi = self.variable_in as usize;
        d_pivot_weight += self.devex_index_[vi] as f64 * 1.0;

        // Check if the saved weight is too large
        if self.edge_weight_[vi] > kBadDevexWeightFactor * d_pivot_weight {
            self.num_bad_devex_weight_ += 1;
        }

        // Update the devex weight for all
        let d_pivot = self.col_aq.array[self.row_out as usize];
        d_pivot_weight /= d_pivot * d_pivot;

        for i_el in 0..self.row_ap.count as usize {
            let i_col = self.row_ap.index[i_el] as usize;
            let alpha = self.row_ap.array[i_col];
            let mut devex = d_pivot_weight * alpha * alpha;
            devex += self.devex_index_[i_col] as f64 * 1.0;
            if self.edge_weight_[i_col] < devex {
                self.edge_weight_[i_col] = devex;
            }
        }
        for i_el in 0..self.row_ep.count as usize {
            let i_row = self.row_ep.index[i_el] as usize;
            let i_col = i_row + self.num_col as usize;
            let alpha = self.row_ep.array[i_row];
            let mut devex = d_pivot_weight * alpha * alpha;
            devex += self.devex_index_[i_col] as f64 * 1.0;
            if self.edge_weight_[i_col] < devex {
                self.edge_weight_[i_col] = devex;
            }
        }
        // Update devex weight for the pivots
        self.edge_weight_[self.variable_out as usize] = f64_max(1.0, d_pivot_weight);
        self.edge_weight_[vi] = 1.0;
        self.num_devex_iterations_ += 1;
        analysis.simplex_timer_stop(DevexUpdateWeightClock);
    }

    fn compute_primal_steepest_edge_weights(&mut self) {
        let ekk = self.ekk();
        let report_var: HighsInt = -16;
        self.edge_weight_.resize(self.num_tot as usize, 0.0);
        if ekk.logical_basis() {
            let a_matrix = &ekk.lp_.a_matrix_;
            for i_col in 0..self.num_col as usize {
                self.edge_weight_[i_col] = 1.0;
                for i_el in a_matrix.start_[i_col]..a_matrix.start_[i_col + 1] {
                    let v = a_matrix.value_[i_el as usize];
                    self.edge_weight_[i_col] += v * v;
                }
            }
        } else {
            let mut local_col_aq = HVector::default();
            local_col_aq.setup(self.num_row);
            for i_var in 0..self.num_tot {
                if ekk.basis_.nonbasicFlag_[i_var as usize] != 0 {
                    self.edge_weight_[i_var as usize] = self.compute_primal_steepest_edge_weight(i_var, &mut local_col_aq);
                    if i_var == report_var {
                        println!("Tableau column {}\nRow       Value", report_var);
                        for i_row in 0..self.num_row as usize {
                            if local_col_aq.array[i_row] != 0.0 {
                                println!("{:3}  {:>10}", i_row, c_format_g(local_col_aq.array[i_row], 7));
                            }
                        }
                    }
                }
            }
        }
    }

    fn compute_primal_steepest_edge_weight(&self, i_var: HighsInt, local_col_aq: &mut HVector) -> f64 {
        let ekk = self.ekk();
        local_col_aq.clear();
        ekk.lp_.a_matrix_.collect_aj(local_col_aq, i_var, 1.0);
        local_col_aq.pack_flag = false;
        ekk.simplex_nla_.ftran(local_col_aq, ekk.info_.col_aq_density, ekk.analysis_.pointer_serial_factor_clocks());
        let local_col_aq_density = (1.0 * local_col_aq.count as f64) / ekk.lp_.num_row_ as f64;
        let mut density = ekk.info_.col_aq_density;
        ekk.update_operation_result_density(local_col_aq_density, &mut density);
        ekk.info_.col_aq_density = density;
        1.0 + local_col_aq.norm2()
    }

    fn update_primal_steepest_edge_weights(&mut self) {
        let ekk = self.ekk();
        let a_matrix = &ekk.lp_.a_matrix_;
        self.col_steepest_edge.copy(&self.col_aq);
        let mut col_steepest_edge = std::mem::take(&mut self.col_steepest_edge);
        self.update_btran_pse(&mut col_steepest_edge);
        self.col_steepest_edge = col_steepest_edge;
        let col_aq_squared_2norm = self.col_aq.norm2();
        let report_col_aq = false;
        if report_col_aq {
            println!(
                "updatePrimalSteepestEdgeWeights: in = {}; out = {}; ||col_aq||^2 = {}",
                self.variable_in,
                self.variable_out,
                g(col_aq_squared_2norm)
            );
            println!("Pivotal column {}\nRow       Value", self.variable_in);
            for i_row in 0..self.num_row as usize {
                if self.col_aq.array[i_row] != 0.0 {
                    println!("{:3}  {:>10}", i_row, c_format_g(self.col_aq.array[i_row], 7));
                }
            }
        }
        debug_assert!(ekk.basis_.nonbasicFlag_[self.variable_in as usize] != 0);
        let num_col = self.num_col;
        for i_x in 0..(self.row_ap.count + self.row_ep.count) {
            let i_var;
            let pivotal_row_value;
            if i_x < self.row_ap.count {
                i_var = self.row_ap.index[i_x as usize];
                pivotal_row_value = self.row_ap.array[i_var as usize];
            } else {
                let i_row = self.row_ep.index[(i_x - self.row_ap.count) as usize];
                i_var = num_col + i_row;
                pivotal_row_value = self.row_ep.array[i_row as usize];
            }
            if i_var == self.variable_in {
                continue;
            }
            if ekk.basis_.nonbasicFlag_[i_var as usize] == 0 {
                continue;
            }
            let lambda = pivotal_row_value / self.alpha_col;
            let mut mu_aj = 0.0;
            if i_var < num_col {
                let v = i_var as usize;
                for i_el in a_matrix.start_[v]..a_matrix.start_[v + 1] {
                    let e = i_el as usize;
                    mu_aj += self.col_steepest_edge.array[a_matrix.index_[e] as usize] * a_matrix.value_[e];
                }
            } else {
                mu_aj = self.col_steepest_edge.array[(i_var - num_col) as usize];
            }
            let min_weight = 1.0 + lambda * lambda;
            let w = &mut self.edge_weight_[i_var as usize];
            *w += lambda * lambda * col_aq_squared_2norm - 2.0 * lambda * mu_aj;
            *w += lambda * lambda;
            if *w < min_weight {
                *w = min_weight;
            }
        }
        // The tableau column for the variable leaving the basis is the
        // pivotal column, divided through by the pivot, except for the value
        // in the pivotal location, which is 1/pivot
        self.edge_weight_[self.variable_out as usize] = (1.0 + col_aq_squared_2norm) / (self.alpha_col * self.alpha_col);
        self.edge_weight_[self.variable_in as usize] = 0.0;
    }

    fn update_dual_steepest_edge_weights(&mut self) {
        let ekk = self.ekk();
        self.col_steepest_edge.copy(&self.row_ep);
        let mut col_steepest_edge = std::mem::take(&mut self.col_steepest_edge);
        self.update_ftran_dse(&mut col_steepest_edge);
        self.col_steepest_edge = col_steepest_edge;
        let ro = self.row_out as usize;
        // Compute the weight from row_ep and over-write the updated weight
        if ekk.simplex_in_scaled_space_ {
            ekk.dual_edge_weight_[ro] = self.row_ep.norm2();
        } else {
            ekk.dual_edge_weight_[ro] = ekk.simplex_nla_.row_ep2_norm_in_scaled_space(self.row_out, &self.row_ep);
        }
        let pivot_in_scaled_space = ekk.simplex_nla_.pivot_in_scaled_space(&self.col_aq, self.variable_in, self.row_out);
        if ekk.simplex_in_scaled_space_ {
            debug_assert!(pivot_in_scaled_space == self.alpha_col);
        }
        let new_pivotal_edge_weight = ekk.dual_edge_weight_[ro] / (pivot_in_scaled_space * pivot_in_scaled_space);
        let kai = -2.0 / pivot_in_scaled_space;
        ekk.update_dual_steepest_edge_weights(
            self.row_out,
            self.variable_in,
            &self.col_aq,
            new_pivotal_edge_weight,
            kai,
            &self.col_steepest_edge.array,
        );
        ekk.dual_edge_weight_[ro] = new_pivotal_edge_weight;
    }

    fn update_ftran_dse(&self, col_steepest_edge: &mut HVector) {
        // For comments on scaling actions, see HEkkDual::updateFtranDSE
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(FtranDseClock);
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_before(kSimplexNlaFtranDse, col_steepest_edge, ekk.info_.row_DSE_density);
        }
        // Apply R{-1}
        ekk.simplex_nla_.unapply_basis_matrix_row_scale(col_steepest_edge);
        // Perform FTRAN DSE
        ekk.simplex_nla_.ftran_in_scaled_space(
            col_steepest_edge,
            ekk.info_.row_DSE_density,
            analysis.pointer_serial_factor_clocks(),
        );
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_after(kSimplexNlaFtranDse, col_steepest_edge);
        }
        analysis.simplex_timer_stop(FtranDseClock);
        let local_row_dse_density = (1.0 * col_steepest_edge.count as f64) / self.num_row as f64;
        let mut density = ekk.info_.row_DSE_density;
        ekk.update_operation_result_density(local_row_dse_density, &mut density);
        ekk.info_.row_DSE_density = density;
    }

    fn update_btran_pse(&self, col_steepest_edge: &mut HVector) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(BtranPseClock);
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_before(kSimplexNlaBtranPse, col_steepest_edge, ekk.info_.col_steepest_edge_density);
        }
        // Perform BTRAN PSE
        ekk.simplex_nla_.btran(
            col_steepest_edge,
            ekk.info_.col_steepest_edge_density,
            analysis.pointer_serial_factor_clocks(),
        );
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_after(kSimplexNlaBtranPse, col_steepest_edge);
        }
        analysis.simplex_timer_stop(BtranPseClock);
        let local_density = (1.0 * col_steepest_edge.count as f64) / self.num_row as f64;
        let mut density = ekk.info_.col_steepest_edge_density;
        ekk.update_operation_result_density(local_density, &mut density);
        ekk.info_.col_steepest_edge_density = density;
    }

    fn update_verify(&mut self) {
        let ekk = self.ekk();
        let numerical_trouble_tolerance = 1e-7;
        self.numerical_trouble = 0.0;
        let abs_alpha_from_col = self.alpha_col.abs();
        let alpha_row_source;
        if self.variable_in < self.num_col {
            self.alpha_row = self.row_ap.array[self.variable_in as usize];
            alpha_row_source = "Col";
        } else {
            self.alpha_row = self.row_ep.array[(self.variable_in - self.num_col) as usize];
            alpha_row_source = "Row";
        }
        let abs_alpha_from_row = self.alpha_row.abs();
        let abs_alpha_diff = (abs_alpha_from_col - abs_alpha_from_row).abs();
        let min_abs_alpha = f64_min(abs_alpha_from_col, abs_alpha_from_row);
        self.numerical_trouble = abs_alpha_diff / min_abs_alpha;
        if self.numerical_trouble > numerical_trouble_tolerance {
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "Numerical check: Iter {:4}: alpha_col = {:>12}, (From {:>3} alpha_row = {:>12}), aDiff = {:>12}: measure = {:>12}\n",
                    ekk.iteration_count_,
                    g(self.alpha_col),
                    alpha_row_source,
                    g(self.alpha_row),
                    g(abs_alpha_diff),
                    g(self.numerical_trouble)
                ),
            );
        }
        if kAllowDeveloperAssert {
            debug_assert!(self.numerical_trouble < 1e-3);
        }
        // Reinvert if the relative difference is large enough, and updates
        // have been performed
        if self.numerical_trouble > 1e-7 && ekk.info_.update_count > 0 {
            self.rebuild_reason = kRebuildReasonPossiblySingularBasis;
        }
    }

    fn iteration_analysis_data(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        // Possibly compute the infeasibility data
        if analysis.analyse_simplex_runtime_data {
            ekk.compute_infeasibilities_for_reporting(SimplexAlgorithm::kPrimal, kSolvePhase2);
        }
        let info = &ekk.info_;
        analysis.simplex_strategy = kSimplexStrategyPrimal;
        analysis.edge_weight_mode = self.edge_weight_mode;
        analysis.solve_phase = self.solve_phase;
        analysis.simplex_iteration_count = ekk.iteration_count_;
        analysis.devex_iteration_count = self.num_devex_iterations_;
        analysis.pivotal_row_index = self.row_out;
        analysis.leaving_variable = self.variable_out;
        analysis.entering_variable = self.variable_in;
        analysis.rebuild_reason = self.rebuild_reason;
        analysis.reduced_rhs_value = 0.0;
        analysis.reduced_cost_value = 0.0;
        analysis.edge_weight = 0.0;
        analysis.primal_delta = 0.0;
        analysis.primal_step = self.theta_primal;
        analysis.dual_step = self.theta_dual;
        analysis.pivot_value_from_column = self.alpha_col;
        analysis.pivot_value_from_row = self.alpha_row;
        analysis.numerical_trouble = self.numerical_trouble;
        analysis.edge_weight_error = ekk.edge_weight_error_;
        analysis.objective_value = info.updated_primal_objective_value;
        analysis.num_primal_infeasibility = info.num_primal_infeasibilities;
        analysis.num_dual_infeasibility = info.num_dual_infeasibilities;
        analysis.sum_primal_infeasibility = info.sum_primal_infeasibilities;
        analysis.sum_dual_infeasibility = info.sum_dual_infeasibilities;
        if self.edge_weight_mode == EdgeWeightMode::kDevex && self.num_devex_iterations_ == 0 {
            analysis.num_devex_framework += 1;
        }
        analysis.col_aq_density = info.col_aq_density;
        analysis.row_ep_density = info.row_ep_density;
        analysis.row_ap_density = info.row_ap_density;
        analysis.row_DSE_density = info.row_DSE_density;
        analysis.col_steepest_edge_density = info.col_steepest_edge_density;
        analysis.col_basic_feasibility_change_density = info.col_basic_feasibility_change_density;
        analysis.row_basic_feasibility_change_density = info.row_basic_feasibility_change_density;
        analysis.col_BFRT_density = info.col_BFRT_density;
        analysis.primal_col_density = info.primal_col_density;
        analysis.dual_col_density = info.dual_col_density;
        analysis.num_costly_DSE_iteration = info.num_costly_DSE_iteration;
        analysis.costly_DSE_measure = info.costly_DSE_measure;
    }

    fn iteration_analysis(&mut self) {
        self.iteration_analysis_data();
        let analysis = self.analysis();
        analysis.iteration_report();
        if analysis.analyse_simplex_summary_data {
            analysis.iteration_record();
        }
    }

    fn local_report_iter_header(&self) {
        println!(" Iter ColIn Row_Out ColOut");
    }

    fn local_report_iter(&mut self, header: bool) {
        if !report_hyper_chuzc {
            return;
        }
        let ekk = self.ekk();
        let info = &ekk.info_;
        let iteration_count = ekk.iteration_count_;
        if header {
            self.local_report_iter_header();
            self.last_header_iteration_count_ = iteration_count;
        } else {
            if ekk.iteration_count_ > self.last_header_iteration_count_ + 10 {
                self.local_report_iter_header();
                self.last_header_iteration_count_ = iteration_count;
            }
            if self.row_out >= 0 {
                print!("{:5} {:5}  {:5}  {:5}", iteration_count, self.variable_in, self.row_out, self.variable_out);
            } else {
                print!("{:5} {:5} Bound flip   ", iteration_count, self.variable_in);
            }
            if check_column >= 0 && iteration_count >= check_iter {
                let cc = check_column as usize;
                let flag = ekk.basis_.nonbasicFlag_[cc] as HighsInt;
                let mv = ekk.basis_.nonbasicMove_[cc] as HighsInt;
                let lower = info.workLower_[cc];
                let upper = info.workUpper_[cc];
                let value;
                if flag == kNonbasicFlagTrue as HighsInt {
                    value = info.workValue_[cc];
                } else {
                    let mut i_row = 0;
                    while i_row < self.num_row {
                        if ekk.basis_.basicIndex_[i_row as usize] == check_column {
                            break;
                        }
                        i_row += 1;
                    }
                    debug_assert!(i_row < self.num_row);
                    value = info.baseValue_[i_row as usize];
                }
                print!(
                    ": Var {:2} ({:1}, {:2}) [{}, {}, {}]",
                    check_column,
                    flag,
                    mv,
                    gw(lower, 9),
                    gw(value, 9),
                    gw(upper, 9)
                );
                if flag == kNonbasicFlagTrue as HighsInt {
                    let dual = info.workDual_[cc];
                    let weight = self.edge_weight_[cc];
                    let mut infeasibility = -(mv as f64) * dual;
                    if lower == -kHighsInf && upper == kHighsInf {
                        infeasibility = dual.abs();
                    }
                    if infeasibility < self.dual_feasibility_tolerance {
                        infeasibility = 0.0;
                    }
                    let measure = infeasibility * infeasibility / weight;
                    print!(" Du = {}; Wt = {}; Ms = {}", gw(dual, 9), gw(weight, 9), gw(measure, 9));
                }
            }
            println!();
        }
    }

    fn report_rebuild(&mut self, reason_for_rebuild: HighsInt) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(ReportRebuildClock);
        self.iteration_analysis_data();
        analysis.rebuild_reason = reason_for_rebuild;
        analysis.rebuild_reason_string = ekk.rebuild_reason(reason_for_rebuild);
        if self.options().output_flag {
            analysis.invert_report();
        }
        analysis.simplex_timer_stop(ReportRebuildClock);
    }

    fn get_nonbasic_free_column_set(&mut self) {
        if self.num_free_col == 0 {
            return;
        }
        debug_assert!(self.num_free_col > 0);
        let ekk = self.ekk();
        let info = &ekk.info_;
        let basis = &ekk.basis_;
        self.nonbasic_free_col_set.clear();
        for i_col in 0..self.num_tot {
            let c = i_col as usize;
            let nonbasic_free = basis.nonbasicFlag_[c] == kNonbasicFlagTrue
                && info.workLower_[c] <= -kHighsInf
                && info.workUpper_[c] >= kHighsInf;
            if nonbasic_free {
                self.nonbasic_free_col_set.add(i_col);
            }
        }
    }

    fn remove_nonbasic_free_column(&mut self) {
        let ekk = self.ekk();
        let remove_nonbasic_free_column = ekk.basis_.nonbasicMove_[self.variable_in as usize] == 0;
        if remove_nonbasic_free_column {
            let removed_nonbasic_free_column = self.nonbasic_free_col_set.remove(self.variable_in);
            if !removed_nonbasic_free_column {
                highs_log_dev(
                    &self.options().log_options,
                    HighsLogType::kError,
                    &format!(
                        "HEkkPrimal::phase1update failed to remove nonbasic free column {}\n",
                        self.variable_in
                    ),
                );
                debug_assert!(removed_nonbasic_free_column);
            }
        }
    }

    fn adjust_perturbed_equation_out(&mut self) {
        let ekk = self.ekk();
        if !ekk.info_.bounds_perturbed {
            return;
        }
        let lp = &ekk.lp_;
        let info = &mut ekk.info_;
        let vo = self.variable_out as usize;
        let lp_lower;
        let lp_upper;
        if self.variable_out < self.num_col {
            lp_lower = lp.col_lower_[vo];
            lp_upper = lp.col_upper_[vo];
        } else {
            let r = (self.variable_out - self.num_col) as usize;
            lp_lower = -lp.row_upper_[r];
            lp_upper = -lp.row_lower_[r];
        }
        if lp_lower < lp_upper {
            return;
        }
        // Leaving variable is fixed
        let true_fixed_value = lp_lower;
        // Modify theta_primal so that variable leaves at true fixed value
        self.theta_primal = (info.baseValue_[self.row_out as usize] - true_fixed_value) / self.alpha_col;
        info.workLower_[vo] = true_fixed_value;
        info.workUpper_[vo] = true_fixed_value;
        info.workRange_[vo] = 0.0;
        self.value_in = info.workValue_[self.variable_in as usize] + self.theta_primal;
    }

    fn get_basic_primal_infeasibility(&mut self) {
        // Gets the num/max/sum of basic primal infeasibilities,
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(ComputePrIfsClock);
        let primal_feasibility_tolerance = self.options().primal_feasibility_tolerance;
        let info = &mut ekk.info_;
        let updated_num_primal_infeasibility = info.num_primal_infeasibilities;
        let mut num_primal_infeasibility: HighsInt = 0;
        let mut max_primal_infeasibility = 0.0;
        let mut sum_primal_infeasibility = 0.0;

        for i_row in 0..self.num_row as usize {
            let value = info.baseValue_[i_row];
            let lower = info.baseLower_[i_row];
            let upper = info.baseUpper_[i_row];
            // @primal_infeasibility calculation
            let mut primal_infeasibility = 0.0;
            if value < lower - primal_feasibility_tolerance {
                primal_infeasibility = lower - value;
            } else if value > upper + primal_feasibility_tolerance {
                primal_infeasibility = value - upper;
            }
            if primal_infeasibility > 0.0 {
                if primal_infeasibility > primal_feasibility_tolerance {
                    num_primal_infeasibility += 1;
                }
                max_primal_infeasibility = f64_max(primal_infeasibility, max_primal_infeasibility);
                sum_primal_infeasibility += primal_infeasibility;
            }
        }
        info.num_primal_infeasibilities = num_primal_infeasibility;
        info.max_primal_infeasibility = max_primal_infeasibility;
        info.sum_primal_infeasibilities = sum_primal_infeasibility;
        if updated_num_primal_infeasibility >= 0 {
            // The number of primal infeasibilities should be correct
            let num_primal_infeasibility_ok = num_primal_infeasibility == updated_num_primal_infeasibility;
            debug_assert!(num_primal_infeasibility_ok);
        }
        analysis.simplex_timer_stop(ComputePrIfsClock);
    }

    fn shift_bound(&self, lower: bool, i_var: HighsInt, value: f64, random_value: f64, bound: &mut f64, shift: &mut f64) {
        let feasibility = (1.0 + random_value) * self.primal_feasibility_tolerance;
        let old_bound = *bound;
        let type_;
        let infeasibility;
        let new_infeasibility;
        if lower {
            // Bound to shift is lower
            type_ = "lower";
            debug_assert!(value < *bound - self.primal_feasibility_tolerance);
            infeasibility = *bound - value;
            debug_assert!(infeasibility > 0.0);
            // Determine the amount by which value will be feasible - so that
            // (ideally) it's not degenerate
            *shift = infeasibility + feasibility;
            *bound -= *shift;
            new_infeasibility = *bound - value;
        } else {
            // Bound to shift is upper
            type_ = "upper";
            debug_assert!(value > *bound + self.primal_feasibility_tolerance);
            infeasibility = value - *bound;
            debug_assert!(infeasibility > 0.0);
            *shift = infeasibility + feasibility;
            *bound += *shift;
            new_infeasibility = value - *bound;
        }
        if new_infeasibility > 0.0 {
            // new_infeasibility should be non-positive, and negative unless
            // bound is excessively large, whereas feasibility is positive
            let error = (new_infeasibility + feasibility).abs();
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "HEkkPrimal::shiftBound Value({:4}) = {} exceeds {}: old_bound = {}; random_value = {}; value = {}; feasibility = {}; infeasibility = {}; shift = {}; bound = {}; new_infeasibility = {} with error {}\n",
                    i_var,
                    gw(value, 10),
                    type_,
                    g(old_bound),
                    g(random_value),
                    g(value),
                    g(feasibility),
                    g(infeasibility),
                    g(*shift),
                    g(*bound),
                    g(new_infeasibility),
                    g(error)
                ),
            );
        }
        debug_assert!(new_infeasibility <= 0.0);
    }

    fn save_primal_ray(&mut self) {
        debug_assert!(self.variable_in >= 0);
        debug_assert!(self.move_in != kNoRaySign);
        let ekk = self.ekk();
        ekk.primal_ray_record_.clear();
        ekk.primal_ray_record_.index = self.variable_in;
        ekk.primal_ray_record_.sign = -self.move_in;
    }

    fn debug_primal_simplex(&mut self, message: &str, initialise: bool) -> HighsDebugStatus {
        let ekk = self.ekk();
        let mut return_status = ekk.debug_simplex(message, algorithm, self.solve_phase, initialise);
        if return_status == HighsDebugStatus::kLogicalError {
            return return_status;
        }
        if initialise {
            return return_status;
        }
        return_status = ekk.debug_nonbasic_free_column_set(self.num_free_col, &self.nonbasic_free_col_set);
        if return_status == HighsDebugStatus::kLogicalError {
            return return_status;
        }
        HighsDebugStatus::kOk
    }

    /// The C++ `debugPrimalSteepestEdgeWeights(const std::string& message)`
    fn debug_primal_steepest_edge_weights_message(&mut self, _message: &str) -> HighsDebugStatus {
        // Possibly force the expensive check for development work
        let check_primal_edge_weights = true;
        if check_primal_edge_weights {
            let check_all_primal_edge_weights = false;
            let alt_debug_level =
                if check_all_primal_edge_weights { kHighsDebugLevelExpensive } else { kHighsDebugLevelCostly };
            self.debug_primal_steepest_edge_weights(alt_debug_level)
        } else {
            self.debug_primal_steepest_edge_weights(-1)
        }
    }

    /// The C++ `debugPrimalSteepestEdgeWeights(const HighsInt
    /// alt_debug_level = -1)`
    fn debug_primal_steepest_edge_weights(&mut self, alt_debug_level: HighsInt) -> HighsDebugStatus {
        let ekk = self.ekk();
        let use_debug_level =
            if alt_debug_level >= 0 { alt_debug_level } else { self.options().highs_debug_level };
        if use_debug_level < kHighsDebugLevelCostly {
            return HighsDebugStatus::kNotChecked;
        }
        let num_row = ekk.lp_.num_row_;
        let nonbasic_flag = ekk.basis_.nonbasicFlag_.clone();
        let mut primal_steepest_edge_weight_norm = 0.0;
        let mut primal_steepest_edge_weight_error = 0.0;
        let num_check_weight: HighsInt;
        let mut local_col_aq = HVector::default();
        local_col_aq.setup(num_row);
        if use_debug_level < kHighsDebugLevelExpensive {
            for i_var in 0..self.num_tot as usize {
                primal_steepest_edge_weight_norm += (nonbasic_flag[i_var] as f64 * self.edge_weight_[i_var]).abs();
            }
            // Just check a few weights
            num_check_weight = (1 as HighsInt).max((10 as HighsInt).min(self.num_tot / 10));
            for _ in 0..num_check_weight {
                let mut i_var;
                loop {
                    i_var = self.random_.integer_sup(self.num_tot);
                    if nonbasic_flag[i_var as usize] != 0 {
                        break;
                    }
                }
                let true_weight = self.compute_primal_steepest_edge_weight(i_var, &mut local_col_aq);
                primal_steepest_edge_weight_error += (self.edge_weight_[i_var as usize] - true_weight).abs();
            }
        } else {
            // Check all weights
            num_check_weight = self.num_col;
            let updated_primal_edge_weight = self.edge_weight_.clone();
            self.compute_primal_steepest_edge_weights();
            for i_var in 0..self.num_tot as usize {
                if nonbasic_flag[i_var] == 0 {
                    continue;
                }
                primal_steepest_edge_weight_norm += self.edge_weight_[i_var].abs();
                let error = (updated_primal_edge_weight[i_var] - self.edge_weight_[i_var]).abs();
                if error > 1e-4 {
                    println!(
                        "debugPrimalSteepestEdgeWeights: var = {:2}; weight (true = {}; updated = {}) error = {}",
                        i_var,
                        gw(self.edge_weight_[i_var], 10),
                        gw(updated_primal_edge_weight[i_var], 10),
                        gw(error, 10)
                    );
                }
                primal_steepest_edge_weight_error += error;
            }
            self.edge_weight_ = updated_primal_edge_weight;
        }
        // Now assess the relative error
        debug_assert!(primal_steepest_edge_weight_norm > 0.0);
        let relative_primal_steepest_edge_weight_error =
            primal_steepest_edge_weight_error / primal_steepest_edge_weight_norm;
        let large_relative_primal_steepest_edge_weight_error = 1e-3;
        if relative_primal_steepest_edge_weight_error > 10.0 * self.debug_max_relative_primal_steepest_edge_weight_error {
            println!(
                "HEkk::debugPrimalSteepestEdgeWeights Iteration {:5}: Checked {:2} weights: error = {}; norm = {}; relative error = {}",
                ekk.iteration_count_,
                num_check_weight,
                gw(primal_steepest_edge_weight_error, 10),
                gw(primal_steepest_edge_weight_norm, 10),
                gw(relative_primal_steepest_edge_weight_error, 10)
            );
            self.debug_max_relative_primal_steepest_edge_weight_error = relative_primal_steepest_edge_weight_error;
            if relative_primal_steepest_edge_weight_error > large_relative_primal_steepest_edge_weight_error {
                return HighsDebugStatus::kLargeError;
            }
        }
        HighsDebugStatus::kOk
    }

    fn is_bad_basis_change(&mut self) -> bool {
        self.ekk().is_bad_basis_change(SimplexAlgorithm::kPrimal, self.variable_in, self.row_out, self.rebuild_reason)
    }
}
