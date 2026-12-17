//! Port of `highs/simplex/HEkkDual.cpp`, `highs/simplex/HEkkDual.h`.
//!
//! The C++ keeps pointers into the HEkk's arrays (jMove, workDual,
//! baseValue, ...); here they are read through the HEkk each time, which
//! reads the same memory. SIP and PAMI share the sliced pricing step.
use crate::parallel::highs_parallel::TaskGroup;
use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
use crate::simplex::h_ekk::{f64_max, f64_min, HEkk};
use crate::simplex::h_ekk_dual_rhs::HEkkDualRHS;
use crate::simplex::h_ekk_dual_row::{HEkkDualRow, PricingData};
use crate::simplex::h_ekk_primal::HEkkPrimal;
use crate::simplex::highs_simplex_analysis::kIterationReportLogType;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::*;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::highs_is_infinity;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_sparse_matrix::{kDebugReportOff, kHyperPriceDensity, HighsSparseMatrix};
use crate::util::h_factor_const::kNumericalTroubleTolerance;
use crate::lp_data::highs_lp_utils::is_less_infeasible_dse_candidate;

pub const kHighsSlicedLimit: HighsInt = kSimplexConcurrencyLimit;

/// The C++ `HEkkDual::MChoice`: multiple CHUZR data
#[derive(Default)]
pub struct MChoice {
    pub row_out: HighsInt,
    pub baseValue: f64,
    pub baseLower: f64,
    pub baseUpper: f64,
    pub infeasValue: f64,
    pub infeasEdWt: f64,
    pub infeasLimit: f64,
    pub row_ep: HVector,
    pub col_aq: HVector,
    pub col_BFRT: HVector,
}

/// The C++ `HEkkDual::MFinish`: multiple minor iteration data. The C++
/// `row_ep`, `col_aq` and `col_BFRT` pointers always point at the vectors
/// of one `multi_choice` entry, so `choice` holds its index instead.
#[derive(Default, Clone)]
pub struct MFinish {
    pub move_in: i8,
    pub shiftOut: f64,
    pub flipList: Vec<HighsInt>,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub variable_in: HighsInt,
    pub alpha_row: f64,
    pub theta_primal: f64,
    pub basicBound: f64,
    pub basicValue: f64,
    pub EdWt: f64,
    pub choice: usize,
}

pub struct HEkkDual {
    pub algorithm: SimplexAlgorithm,
    pub num_devex_iterations: HighsInt,
    pub new_devex_framework: bool,
    pub minor_new_devex_framework: bool,
    pub solver_num_row: HighsInt,
    pub solver_num_col: HighsInt,
    pub solver_num_tot: HighsInt,
    pub inv_solver_num_row: f64,
    pub initial_basis_is_logical_: bool,
    pub edge_weight_mode: EdgeWeightMode,
    pub allow_dual_steepest_edge_to_devex_switch: bool,
    pub Tp: f64,
    pub Td: f64,
    pub objective_bound_: f64,
    pub force_phase2: bool,
    pub solve_phase: HighsInt,
    pub rebuild_reason: HighsInt,
    pub num_exact_objective_bound_call_: HighsInt,
    pub row_ep: HVector,
    pub row_ap: HVector,
    pub col_aq: HVector,
    pub col_BFRT: HVector,
    pub col_DSE: HVector,
    pub dualRow: HEkkDualRow,
    pub dualInfeasCount: HighsInt,
    pub dualRHS: HEkkDualRHS,
    pub row_out: HighsInt,
    pub variable_out: HighsInt,
    pub move_out: HighsInt,
    pub variable_in: HighsInt,
    pub delta_primal: f64,
    pub theta_dual: f64,
    pub theta_primal: f64,
    pub alpha_col: f64,
    pub alpha_row: f64,
    pub numericalTrouble: f64,
    pub computed_edge_weight: f64,
    pub check_invert_condition: bool,
    // Partitioned coefficient matrix
    pub slice_num: HighsInt,
    pub slice_PRICE: HighsInt,
    pub slice_start: [HighsInt; kHighsSlicedLimit as usize + 1],
    pub slice_a_matrix: Vec<HighsSparseMatrix>,
    pub slice_ar_matrix: Vec<HighsSparseMatrix>,
    pub slice_row_ap: Vec<HVector>,
    pub slice_dualRow: Vec<HEkkDualRow>,
    pub multi_num: HighsInt,
    pub multi_chosen: HighsInt,
    pub multi_iChoice: HighsInt,
    pub multi_nFinish: HighsInt,
    pub multi_iteration: HighsInt,
    pub multi_chooseAgain: HighsInt,
    pub multi_choice: Vec<MChoice>,
    pub multi_finish: Vec<MFinish>,
}

impl HEkkDual {
    pub fn new(simplex: &mut HEkk) -> Self {
        let mut dual = HEkkDual {
            algorithm: SimplexAlgorithm::kDual,
            num_devex_iterations: 0,
            new_devex_framework: false,
            minor_new_devex_framework: false,
            solver_num_row: 0,
            solver_num_col: 0,
            solver_num_tot: 0,
            inv_solver_num_row: 0.0,
            initial_basis_is_logical_: false,
            edge_weight_mode: EdgeWeightMode::kDantzig,
            allow_dual_steepest_edge_to_devex_switch: false,
            Tp: 0.0,
            Td: 0.0,
            objective_bound_: 0.0,
            force_phase2: false,
            solve_phase: 0,
            rebuild_reason: 0,
            num_exact_objective_bound_call_: 0,
            row_ep: HVector::default(),
            row_ap: HVector::default(),
            col_aq: HVector::default(),
            col_BFRT: HVector::default(),
            col_DSE: HVector::default(),
            dualRow: HEkkDualRow::new(),
            dualInfeasCount: 0,
            dualRHS: HEkkDualRHS::default(),
            row_out: 0,
            variable_out: 0,
            move_out: 0,
            variable_in: 0,
            delta_primal: 0.0,
            theta_dual: 0.0,
            theta_primal: 0.0,
            alpha_col: 0.0,
            alpha_row: 0.0,
            numericalTrouble: 0.0,
            computed_edge_weight: 0.0,
            check_invert_condition: false,
            slice_num: 0,
            slice_PRICE: 0,
            slice_start: [0; kHighsSlicedLimit as usize + 1],
            slice_a_matrix: Vec::new(),
            slice_ar_matrix: Vec::new(),
            slice_row_ap: Vec::new(),
            slice_dualRow: Vec::new(),
            multi_num: 0,
            multi_chosen: 0,
            multi_iChoice: 0,
            multi_nFinish: 0,
            multi_iteration: 0,
            multi_chooseAgain: 0,
            multi_choice: Vec::new(),
            multi_finish: Vec::new(),
        };
        // Take ownership so a nested cleanup solve gets its own buffers.
        let workspace = std::mem::take(&mut simplex.dual_workspace_);
        dual.row_ep = workspace.row_ep;
        dual.row_ap = workspace.row_ap;
        dual.col_aq = workspace.col_aq;
        dual.col_BFRT = workspace.col_BFRT;
        dual.col_DSE = workspace.col_DSE;
        dual.initialise_instance(simplex);
        dual.dualRow.setup(dual.solver_num_tot);
        dual.dualRHS.setup(dual.solver_num_row);
        if simplex.info_.simplex_strategy != kSimplexStrategyDualPlain {
            dual.initialise_instance_parallel(simplex);
        }
        dual
    }

    /// The C++ ~HEkkDual: give the vectors back to HEkk for the next solve.
    /// The callers call it where the C++ HEkkDual goes out of scope.
    pub fn release_workspace(&mut self, ekk: &mut HEkk) {
        ekk.dual_workspace_ = crate::simplex::h_ekk::HEkkDualWorkspace {
            row_ep: std::mem::take(&mut self.row_ep),
            row_ap: std::mem::take(&mut self.row_ap),
            col_aq: std::mem::take(&mut self.col_aq),
            col_BFRT: std::mem::take(&mut self.col_BFRT),
            col_DSE: std::mem::take(&mut self.col_DSE),
        };
    }

    pub fn solve(&mut self, ekk: &mut HEkk, callback: &mut HighsCallback, pass_force_phase2: bool) -> HighsStatus {
        self.initialise_solve(ekk);
        if self.debug_dual_simplex(ekk, "Initialise", true) == HighsDebugStatus::kLogicalError {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        if ekk.is_unconstrained_lp() {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        if !self.dual_info_ok(ekk) {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kError, "HPrimalDual::solve has error in dual information\n");
            return ekk.return_from_solve(HighsStatus::kError);
        }
        self.possibly_use_li_dual_steepest_edge(ekk);
        debug_assert!(ekk.status_.has_invert);
        if !ekk.status_.has_invert {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kError, "HDual:: Should enter solve with INVERT\n");
            return ekk.return_from_solve(HighsStatus::kError);
        }
        ekk.initialise_cost(SimplexAlgorithm::kDual, kSolvePhaseUnknown, false);
        ekk.compute_dual();
        ekk.compute_simplex_dual_infeasible();
        let dual_feasible_with_unperturbed_costs = ekk.info_.num_dual_infeasibilities == 0;
        self.force_phase2 = pass_force_phase2
            || ekk.info_.max_dual_infeasibility * ekk.info_.max_dual_infeasibility < ekk.options().dual_feasibility_tolerance;
        if ekk.debug_dual_feasible && !dual_feasible_with_unperturbed_costs {
            let info = &ekk.info_;
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kWarning,
                &format!(
                    "Basis should be dual feasible, but duals without cost perturbation have num / max / sum = {:4} / {} / {} infeasibilities",
                    info.num_dual_infeasibilities,
                    c_format_g(info.max_dual_infeasibility, 6),
                    c_format_g(info.sum_dual_infeasibilities, 6)
                ),
            );
            if !self.force_phase2 {
                let basis = &ekk.basis_;
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        " !!Not forcing phase 2!! basis Id = {}; update count = {}; name = {}\n",
                        basis.debug_id, basis.debug_update_count, basis.debug_origin_name
                    ),
                );
            } else {
                highs_log_dev(&ekk.options().log_options, HighsLogType::kWarning, "\n");
            }
        }
        let no_simplex_dual_infeasibilities = dual_feasible_with_unperturbed_costs || self.force_phase2;
        let near_optimal = no_simplex_dual_infeasibilities
            && ekk.info_.num_primal_infeasibilities < 1000
            && ekk.info_.max_primal_infeasibility < 1e-3;
        if near_optimal {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kDetailed,
                &format!(
                    "Dual feasible with unperturbed costs and num / max / sum primal infeasibilities of {} / {} / {}, so near-optimal\n",
                    ekk.info_.num_primal_infeasibilities,
                    c_format_g(ekk.info_.max_primal_infeasibility, 6),
                    c_format_g(ekk.info_.sum_primal_infeasibilities, 6)
                ),
            );
        }
        let perturb_costs = !near_optimal;
        if !perturb_costs {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "Near-optimal, so don't use cost perturbation\n");
        }
        ekk.initialise_cost(SimplexAlgorithm::kDual, kSolvePhaseUnknown, perturb_costs);
        if ekk.bailout(callback) {
            return ekk.return_from_solve(HighsStatus::kWarning);
        }
        if ekk.status_.has_dual_steepest_edge_weights {
            debug_assert!(ekk.dual_edge_weight_.len() as HighsInt >= self.solver_num_row);
            debug_assert!(ekk.scattered_dual_edge_weight_.len() as HighsInt >= self.solver_num_tot);
            ekk.dev_debug_dual_steepest_edge_weights("before solve");
        } else {
            ekk.dual_edge_weight_ = vec![1.0; self.solver_num_row as usize];
            ekk.scattered_dual_edge_weight_.resize(self.solver_num_tot as usize, 0.0);
            if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
                if ekk.logical_basis() {
                    ekk.status_.has_dual_steepest_edge_weights = true;
                } else if near_optimal {
                    highs_log_dev(
                        &ekk.options().log_options,
                        HighsLogType::kDetailed,
                        "Basis is not logical, but near-optimal, so use Devex rather than compute steepest edge weights\n",
                    );
                    self.edge_weight_mode = EdgeWeightMode::kDevex;
                    debug_assert!(!ekk.status_.has_dual_steepest_edge_weights);
                } else {
                    highs_log_dev(
                        &ekk.options().log_options,
                        HighsLogType::kDetailed,
                        "Basis is not logical, so compute steepest edge weights\n",
                    );
                    ekk.compute_dual_steepest_edge_weights(true);
                    ekk.status_.has_dual_steepest_edge_weights = true;
                }
            }
            if self.edge_weight_mode == EdgeWeightMode::kDevex {
                self.initialise_devex_framework(ekk);
            }
        }
        ekk.info_.backtracking_basis_edge_weight_.resize(self.solver_num_tot as usize, 0.0);

        if perturb_costs {
            ekk.compute_dual();
            self.compute_dual_infeasibilities_with_fixed_variable_flips(ekk);
            self.dualInfeasCount = ekk.info_.num_dual_infeasibilities;
        }
        if self.force_phase2 {
            self.solve_phase = kSolvePhase2;
        } else {
            self.solve_phase = if self.dualInfeasCount > 0 { kSolvePhase1 } else { kSolvePhase2 };
        }
        if ekk.debug_ok_for_solve(SimplexAlgorithm::kDual, self.solve_phase) == HighsDebugStatus::kLogicalError {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        while self.solve_phase != 0 {
            let it0 = ekk.iteration_count_;
            ekk.status_.has_dual_objective_value = false;
            if self.solve_phase == kSolvePhaseUnknown {
                ekk.initialise_bound(SimplexAlgorithm::kDual, kSolvePhaseUnknown, false);
                ekk.initialise_nonbasic_value_and_move();
                self.compute_dual_infeasibilities_with_fixed_variable_flips(ekk);
                self.dualInfeasCount = ekk.info_.num_dual_infeasibilities;
                self.solve_phase = if self.dualInfeasCount > 0 { kSolvePhase1 } else { kSolvePhase2 };
                if ekk.info_.backtracking_ {
                    ekk.initialise_bound(SimplexAlgorithm::kDual, self.solve_phase, false);
                    ekk.initialise_nonbasic_value_and_move();
                    ekk.info_.backtracking_ = false;
                }
            }
            debug_assert!(self.solve_phase == kSolvePhase1 || self.solve_phase == kSolvePhase2);
            if self.solve_phase == kSolvePhase1 {
                ekk.analysis_.simplex_timer_start(SimplexDualPhase1Clock);
                self.solve_phase1(ekk, callback);
                ekk.analysis_.simplex_timer_stop(SimplexDualPhase1Clock);
                ekk.info_.dual_phase1_iteration_count += ekk.iteration_count_ - it0;
            } else if self.solve_phase == kSolvePhase2 {
                ekk.analysis_.simplex_timer_start(SimplexDualPhase2Clock);
                self.solve_phase2(ekk, callback);
                ekk.analysis_.simplex_timer_stop(SimplexDualPhase2Clock);
                ekk.info_.dual_phase2_iteration_count += ekk.iteration_count_ - it0;
            } else {
                ekk.model_status_ = HighsModelStatus::kSolveError;
                return ekk.return_from_solve(HighsStatus::kError);
            }
            if ekk.solve_bailout_ {
                return ekk.return_from_solve(HighsStatus::kWarning);
            }
            debug_assert!(self.solve_phase >= kSolvePhaseMin && self.solve_phase <= kSolvePhaseMax);
            if self.solve_phase == kSolvePhaseTabooBasis {
                ekk.model_status_ = HighsModelStatus::kUnknown;
                return ekk.return_from_solve(HighsStatus::kWarning);
            }
            if self.solve_phase == kSolvePhaseError {
                debug_assert!(ekk.model_status_ == HighsModelStatus::kSolveError);
                return ekk.return_from_solve(HighsStatus::kError);
            }
            if self.solve_phase == kSolvePhaseExit {
                break;
            }
            if self.solve_phase == kSolvePhaseOptimalCleanup || self.solve_phase == kSolvePhasePrimalInfeasibleCleanup {
                break;
            }
        }
        debug_assert!(!ekk.solve_bailout_);
        if self.solve_phase == kSolvePhaseOptimalCleanup || self.solve_phase == kSolvePhasePrimalInfeasibleCleanup {
            ekk.dual_simplex_cleanup_level_ += 1;
            if self.solve_phase == kSolvePhasePrimalInfeasibleCleanup {
                ekk.compute_simplex_infeasible();
            }
            if ekk.dual_simplex_cleanup_level_ > ekk.options().max_dual_simplex_cleanup_level {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "HEkkDual:: Cannot use level {} primal simplex cleanup for {} dual infeasibilities\n",
                        ekk.dual_simplex_cleanup_level_, ekk.info_.num_dual_infeasibilities
                    ),
                );
                ekk.model_status_ = if self.solve_phase == kSolvePhaseOptimalCleanup {
                    HighsModelStatus::kOptimal
                } else {
                    HighsModelStatus::kInfeasible
                };
            } else {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "HEkkDual:: Using primal simplex to try to clean up num / max / sum = {} / {} / {} dual infeasibilities\n",
                        ekk.info_.num_dual_infeasibilities,
                        c_format_g(ekk.info_.max_dual_infeasibility, 6),
                        c_format_g(ekk.info_.sum_dual_infeasibilities, 6)
                    ),
                );
                let mut return_status = HighsStatus::kOk;
                ekk.analysis_.simplex_timer_start(SimplexPrimalPhase2Clock);
                let save = ekk.info_.primal_simplex_bound_perturbation_multiplier;
                ekk.info_.primal_simplex_bound_perturbation_multiplier = 0.0;
                let call_status = {
                    let mut primal_solver = HEkkPrimal::new(ekk);
                    primal_solver.solve(ekk, callback, true)
                };
                ekk.info_.primal_simplex_bound_perturbation_multiplier = save;
                ekk.analysis_.simplex_timer_stop(SimplexPrimalPhase2Clock);
                debug_assert!(ekk.called_return_from_solve_);
                return_status = interpret_call_status(&ekk.options().log_options, call_status, return_status, "HEkkPrimal::solve");
                ekk.called_return_from_solve_ = false;
                if return_status != HighsStatus::kOk {
                    return ekk.return_from_solve(return_status);
                }
                let info = &ekk.info_;
                if ekk.model_status_ == HighsModelStatus::kOptimal
                    && info.num_primal_infeasibilities + info.num_dual_infeasibilities != 0
                {
                    highs_log_dev(
                        &ekk.options().log_options,
                        HighsLogType::kWarning,
                        &format!(
                            "HEkkDual:: Primal simplex clean up yields optimality, but with {} (max {}) primal infeasibilities and {} (max {}) dual infeasibilities\n",
                            info.num_primal_infeasibilities,
                            c_format_g(info.max_primal_infeasibility, 6),
                            info.num_dual_infeasibilities,
                            c_format_g(info.max_dual_infeasibility, 6)
                        ),
                    );
                }
            }
        }
        if ekk.debug_ok_for_solve(SimplexAlgorithm::kDual, self.solve_phase) == HighsDebugStatus::kLogicalError {
            return ekk.return_from_solve(HighsStatus::kError);
        }
        ekk.return_from_solve(HighsStatus::kOk)
    }

    pub fn initialise_instance(&mut self, ekk: &mut HEkk) {
        self.solver_num_col = ekk.lp_.num_col_;
        self.solver_num_row = ekk.lp_.num_row_;
        self.solver_num_tot = self.solver_num_col + self.solver_num_row;
        self.inv_solver_num_row = 1.0 / self.solver_num_row as f64;
        self.col_DSE.setup_fresh(self.solver_num_row);
        self.col_BFRT.setup_fresh(self.solver_num_row);
        self.col_aq.setup_fresh(self.solver_num_row);
        self.row_ep.setup_fresh(self.solver_num_row);
        self.row_ap.setup_fresh(self.solver_num_col);
        self.dualRow.setup(self.solver_num_tot);
        self.dualRHS.setup(self.solver_num_row);
    }

    pub fn initialise_instance_parallel(&mut self, ekk: &mut HEkk) {
        // No need to call this with kSimplexStrategyDualPlain
        if ekk.info_.simplex_strategy == kSimplexStrategyDualPlain {
            return;
        }
        // Identify the (current) number of HiGHS tasks to be used
        let num_concurrency = ekk.info_.num_concurrency;
        let pass_num_slice;
        if ekk.info_.simplex_strategy == kSimplexStrategyDualTasks {
            // Initialize for tasks
            pass_num_slice = num_concurrency - 2;
            debug_assert!(pass_num_slice > 0);
            if pass_num_slice <= 0 {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "SIP trying to use using {} slices due to concurrency ({}) being too small: results unpredictable\n",
                        pass_num_slice, num_concurrency
                    ),
                );
            }
        } else {
            // Initialize for multi
            self.multi_num = num_concurrency;
            if self.multi_num < 1 {
                self.multi_num = 1;
            }
            if self.multi_num > kSimplexConcurrencyLimit {
                self.multi_num = kSimplexConcurrencyLimit;
            }
            self.multi_choice.resize_with(self.multi_num as usize, MChoice::default);
            self.multi_finish.resize_with(self.multi_num as usize, MFinish::default);
            for i in 0..self.multi_num as usize {
                self.multi_choice[i].row_out = -1;
                self.multi_choice[i].row_ep.setup(self.solver_num_row);
                self.multi_choice[i].col_aq.setup(self.solver_num_row);
                self.multi_choice[i].col_BFRT.setup(self.solver_num_row);
            }
            pass_num_slice = (self.multi_num - 1).max(1);
            debug_assert!(pass_num_slice > 0);
            if pass_num_slice <= 0 {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "PAMI trying to use using {} slices due to concurrency ({}) being too small: results unpredictable\n",
                        pass_num_slice, num_concurrency
                    ),
                );
            }
        }
        // Create the multiple HEkkDualRow instances: one for each column
        // slice
        self.slice_dualRow.resize_with(pass_num_slice as usize, HEkkDualRow::new);
        // Initialise the column slices
        self.init_slice(ekk, pass_num_slice);
        self.multi_iteration = 0;
    }

    pub fn init_slice(&mut self, ekk: &mut HEkk, initial_num_slice: HighsInt) {
        // Number of slices
        self.slice_num = initial_num_slice;
        if self.slice_num < 1 {
            self.slice_num = 1;
        }
        debug_assert!(self.slice_num <= kHighsSlicedLimit);
        if self.slice_num > kHighsSlicedLimit {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kWarning,
                &format!(
                    "WARNING: {} = slice_num > kHighsSlicedLimit = {} so truncating slice_num\n",
                    self.slice_num, kHighsSlicedLimit
                ),
            );
            self.slice_num = kHighsSlicedLimit;
        }

        // Alias to the matrix
        let a_start = &ekk.lp_.a_matrix_.start_;
        let solver_num_col = self.solver_num_col;
        let a_count_x = a_start[solver_num_col as usize];

        // Figure out partition weight
        let sliced_count_x = a_count_x as f64 / self.slice_num as f64;
        self.slice_start[0] = 0;
        for i in 0..(self.slice_num - 1).max(0) {
            let mut end_column = self.slice_start[i as usize] + 1; // At least one column
            let mut end_x = a_start[end_column as usize];
            let stop_x = ((i + 1) as f64 * sliced_count_x) as HighsInt;
            while end_x < stop_x {
                end_column += 1;
                end_x = a_start[end_column as usize];
            }
            self.slice_start[(i + 1) as usize] = end_column;
            if end_column >= solver_num_col {
                self.slice_num = i; // SHRINK
                break;
            }
        }
        self.slice_start[self.slice_num as usize] = solver_num_col;

        // Partition the matrix, row_ap and related packet
        self.slice_a_matrix.resize_with(self.slice_num as usize, HighsSparseMatrix::default);
        self.slice_ar_matrix.resize_with(self.slice_num as usize, HighsSparseMatrix::default);
        self.slice_row_ap.resize_with(self.slice_num as usize, HVector::default);
        for i in 0..self.slice_num as usize {
            // The matrix
            let from_col = self.slice_start[i];
            let to_col = self.slice_start[i + 1] - 1;
            let slice_num_col = self.slice_start[i + 1] - from_col;
            self.slice_a_matrix[i].create_slice(&ekk.lp_.a_matrix_, from_col, to_col);
            let (a, ar) = (&self.slice_a_matrix[i], &mut self.slice_ar_matrix[i]);
            ar.create_rowwise(a);

            // The row_ap and its packages
            self.slice_row_ap[i].setup(slice_num_col);
            self.slice_dualRow[i].setup_slice(slice_num_col);
        }
    }

    pub fn initialise_solve(&mut self, ekk: &mut HEkk) {
        let objective_bound = ekk.options().objective_bound;
        self.objective_bound_ = if objective_bound < kHighsInf {
            (ekk.lp_.sense_ as HighsInt) as f64 * objective_bound
        } else {
            kHighsInf
        };
        self.Tp = ekk.options().primal_feasibility_tolerance;
        self.Td = ekk.options().dual_feasibility_tolerance;
        self.num_exact_objective_bound_call_ = 0;
        self.initial_basis_is_logical_ = true;
        for i_row in 0..self.solver_num_row as usize {
            if ekk.basis_.basicIndex_[i_row] < self.solver_num_col {
                self.initial_basis_is_logical_ = false;
                break;
            }
        }
        self.interpret_dual_edge_weight_strategy(ekk, ekk.info_.dual_edge_weight_strategy);
        ekk.model_status_ = HighsModelStatus::kNotset;
        ekk.solve_bailout_ = false;
        ekk.called_return_from_solve_ = false;
        ekk.exit_algorithm_ = SimplexAlgorithm::kDual;
        self.rebuild_reason = kRebuildReasonNo;
    }

    fn iterate_by_strategy(&mut self, ekk: &mut HEkk) {
        match ekk.info_.simplex_strategy {
            s if s == kSimplexStrategyDualTasks => self.iterate_tasks(ekk),
            s if s == kSimplexStrategyDualMulti => self.iterate_multi(ekk),
            _ => self.iterate(ekk),
        }
    }

    fn report_not_solved(&self, ekk: &mut HEkk, rebuild_reason: HighsInt, phase_message: &str) {
        if rebuild_reason == kRebuildReasonChooseColumnFail {
            highs_log_user(
                &ekk.options().log_options,
                HighsLogType::kError,
                "Dual simplex ratio test failed due to excessive dual values: consider scaling down the LP objective coefficients\n",
            );
        } else {
            highs_log_user(
                &ekk.options().log_options,
                HighsLogType::kError,
                "Dual simplex detected excessive primal values: consider scaling down the LP bounds\n",
            );
        }
        highs_log_dev(&ekk.options().log_options, HighsLogType::kInfo, phase_message);
    }

    pub fn solve_phase1(&mut self, ekk: &mut HEkk, callback: &mut HighsCallback) {
        ekk.status_.has_primal_objective_value = false;
        ekk.status_.has_dual_objective_value = false;
        self.rebuild_reason = kRebuildReasonNo;
        debug_assert!(self.solve_phase == kSolvePhase1);
        debug_assert!(!ekk.solve_bailout_);
        if ekk.bailout(callback) {
            return;
        }
        highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "dual-phase-1-start\n");
        ekk.initialise_bound(SimplexAlgorithm::kDual, self.solve_phase, false);
        ekk.initialise_nonbasic_value_and_move();
        self.dualRow.free_list.clear();
        if !ekk.info_.valid_backtracking_basis_ {
            ekk.put_backtracking_basis();
        }
        ekk.analysis_.simplex_timer_start(IterateClock);
        loop {
            ekk.analysis_.simplex_timer_start(IterateDualRebuildClock);
            self.rebuild(ekk);
            ekk.analysis_.simplex_timer_stop(IterateDualRebuildClock);
            if self.solve_phase == kSolvePhaseError {
                ekk.model_status_ = HighsModelStatus::kSolveError;
                return;
            }
            if self.solve_phase == kSolvePhaseUnknown {
                ekk.analysis_.simplex_timer_stop(IterateClock);
                return;
            }
            if ekk.bailout(callback) {
                break;
            }
            loop {
                if self.debug_dual_simplex(ekk, "Before iteration", false) == HighsDebugStatus::kLogicalError {
                    self.solve_phase = kSolvePhaseError;
                    return;
                }
                self.iterate_by_strategy(ekk);
                if ekk.bailout(callback) {
                    break;
                }
                debug_assert!(self.solve_phase != kSolvePhaseTabooBasis);
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            if ekk.solve_bailout_ {
                break;
            }
            let finished = ekk.status_.has_fresh_rebuild && !ekk.rebuild_refactor(self.rebuild_reason);
            if finished && ekk.taboo_bad_basis_change() {
                self.solve_phase = kSolvePhaseTabooBasis;
                return;
            }
            if finished {
                break;
            }
        }
        ekk.analysis_.simplex_timer_stop(IterateClock);
        if ekk.solve_bailout_ {
            return;
        }
        if self.row_out == kNoRowChosen {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "dual-phase-1-optimal\n");
            if ekk.info_.dual_objective_value == 0.0 {
                self.solve_phase = kSolvePhase2;
            } else {
                self.assess_phase1_optimality(ekk);
            }
        } else if self.rebuild_reason == kRebuildReasonChooseColumnFail
            || self.rebuild_reason == kRebuildReasonExcessivePrimalValue
        {
            self.solve_phase = kSolvePhaseError;
            self.report_not_solved(ekk, self.rebuild_reason, "dual-phase-1-not-solved\n");
            ekk.model_status_ = HighsModelStatus::kSolveError;
        } else if self.variable_in == -1 {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kInfo, "dual-phase-1-unbounded\n");
            if ekk.info_.costs_perturbed {
                self.cleanup(ekk);
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    "Cleaning up cost perturbation when unbounded in phase 1\n",
                );
                if self.dualInfeasCount == 0 {
                    self.solve_phase = kSolvePhase2;
                }
            } else {
                self.solve_phase = kSolvePhaseError;
                highs_log_dev(&ekk.options().log_options, HighsLogType::kInfo, "dual-phase-1-not-solved\n");
                ekk.model_status_ = HighsModelStatus::kSolveError;
            }
        }
        let no_debug = ekk.info_.num_dual_infeasibilities > 0 && ekk.model_status_ == HighsModelStatus::kNotset;
        if !no_debug && self.debug_dual_simplex(ekk, "End of solvePhase1", false) == HighsDebugStatus::kLogicalError {
            self.solve_phase = kSolvePhaseError;
            return;
        }
        let solve_phase_ok = self.solve_phase == kSolvePhase1
            || self.solve_phase == kSolvePhase2
            || self.solve_phase == kSolvePhaseExit
            || self.solve_phase == kSolvePhaseError;
        if !solve_phase_ok {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "HEkkDual::solvePhase1 solve_phase == {} (solve call {}; iter {})\n",
                    self.solve_phase, ekk.debug_solve_call_num_, ekk.iteration_count_
                ),
            );
        }
        debug_assert!(solve_phase_ok);
        if self.solve_phase == kSolvePhase2 || self.solve_phase == kSolvePhaseExit || self.solve_phase == kSolvePhaseError {
            ekk.initialise_bound(SimplexAlgorithm::kDual, kSolvePhase2, false);
            ekk.initialise_nonbasic_value_and_move();
            if self.solve_phase == kSolvePhase2 {
                if ekk.dual_simplex_phase1_cleanup_level_ < ekk.options().max_dual_simplex_phase1_cleanup_level {
                    ekk.info_.allow_cost_shifting = true;
                    ekk.info_.allow_cost_perturbation = true;
                }
                if !ekk.info_.allow_cost_perturbation {
                    highs_log_dev(
                        &ekk.options().log_options,
                        HighsLogType::kWarning,
                        "Moving to phase 2, but not allowing cost perturbation\n",
                    );
                }
            }
        }
    }

    pub fn solve_phase2(&mut self, ekk: &mut HEkk, callback: &mut HighsCallback) {
        self.multi_chooseAgain = 1;
        ekk.status_.has_primal_objective_value = false;
        ekk.status_.has_dual_objective_value = false;
        self.rebuild_reason = kRebuildReasonNo;
        self.solve_phase = kSolvePhase2;
        ekk.solve_bailout_ = false;
        if ekk.bailout(callback) {
            return;
        }
        highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "dual-phase-2-start\n");
        self.dualRow.create_freelist(ekk);
        if !ekk.info_.valid_backtracking_basis_ {
            ekk.put_backtracking_basis();
        }
        ekk.analysis_.simplex_timer_start(IterateClock);
        loop {
            ekk.analysis_.simplex_timer_start(IterateDualRebuildClock);
            self.rebuild(ekk);
            ekk.analysis_.simplex_timer_stop(IterateDualRebuildClock);
            if self.solve_phase == kSolvePhaseError {
                ekk.model_status_ = HighsModelStatus::kSolveError;
                return;
            }
            if self.solve_phase == kSolvePhaseUnknown {
                ekk.analysis_.simplex_timer_stop(IterateClock);
                return;
            }
            if ekk.bailout(callback) {
                break;
            }
            if self.bailout_on_dual_objective(ekk) {
                break;
            }
            if self.dualInfeasCount > 0 {
                break;
            }
            loop {
                if self.debug_dual_simplex(ekk, "Before iteration", false) == HighsDebugStatus::kLogicalError {
                    self.solve_phase = kSolvePhaseError;
                    return;
                }
                self.iterate_by_strategy(ekk);
                if ekk.bailout(callback) {
                    break;
                }
                if self.bailout_on_dual_objective(ekk) {
                    break;
                }
                debug_assert!(self.solve_phase != kSolvePhaseTabooBasis);
                if self.rebuild_reason == kRebuildReasonPossiblyDualUnbounded {
                    self.assess_possibly_dual_unbounded(ekk);
                }
                if self.rebuild_reason != 0 {
                    break;
                }
            }
            if ekk.solve_bailout_ {
                break;
            }
            let finished = ekk.status_.has_fresh_rebuild && !ekk.rebuild_refactor(self.rebuild_reason);
            if finished && ekk.taboo_bad_basis_change() {
                self.solve_phase = kSolvePhaseTabooBasis;
                return;
            }
            if finished {
                break;
            }
        }
        ekk.analysis_.simplex_timer_stop(IterateClock);
        if ekk.solve_bailout_ {
            return;
        }
        if self.dualInfeasCount > 0 {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "dual-phase-2-found-free\n");
            self.solve_phase = kSolvePhase1;
        } else if self.row_out == kNoRowChosen {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "dual-phase-2-optimal\n");
            self.cleanup(ekk);
            if self.dualInfeasCount > 0 {
                self.solve_phase = kSolvePhaseOptimalCleanup;
            } else {
                self.solve_phase = kSolvePhaseOptimal;
                highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "problem-optimal\n");
                ekk.model_status_ = HighsModelStatus::kOptimal;
            }
        } else if self.rebuild_reason == kRebuildReasonChooseColumnFail
            || self.rebuild_reason == kRebuildReasonExcessivePrimalValue
        {
            self.solve_phase = kSolvePhaseError;
            self.report_not_solved(ekk, self.rebuild_reason, "dual-phase-2-not-solved\n");
            ekk.model_status_ = HighsModelStatus::kSolveError;
        } else {
            debug_assert!(ekk.model_status_ == HighsModelStatus::kInfeasible);
            debug_assert!(self.solve_phase == kSolvePhaseExit);
            highs_log_dev(&ekk.options().log_options, HighsLogType::kInfo, "problem-primal-infeasible\n");
        }
        if self.solve_phase != kSolvePhaseOptimalCleanup
            && self.debug_dual_simplex(ekk, "End of solvePhase2", false) == HighsDebugStatus::kLogicalError
        {
            self.solve_phase = kSolvePhaseError;
        }
    }

    pub fn rebuild(&mut self, ekk: &mut HEkk) {
        ekk.clear_bad_basis_change_taboo_flag();
        let refactor_basis_matrix = ekk.rebuild_refactor(self.rebuild_reason);
        let local_rebuild_reason = self.rebuild_reason;
        self.rebuild_reason = kRebuildReasonNo;
        if refactor_basis_matrix {
            if !ekk.get_nonsingular_inverse(self.solve_phase) {
                self.solve_phase = kSolvePhaseError;
                return;
            }
            ekk.reset_synthetic_clock();
        }
        ekk.debug_nla_check_invert(&ekk.lp_, "HEkkDual::rebuild", -1);
        if !ekk.status_.has_ar_matrix {
            debug_assert!(ekk.info_.backtracking_);
            ekk.initialise_partitioned_rowwise_matrix();
        }
        let check_updated_objective_value = ekk.status_.has_dual_objective_value;
        let mut previous_dual_objective_value = -kHighsInf;
        if check_updated_objective_value {
            previous_dual_objective_value = ekk.info_.updated_dual_objective_value;
        }
        ekk.compute_dual();
        if ekk.info_.backtracking_ {
            self.solve_phase = kSolvePhaseUnknown;
            return;
        }
        ekk.analysis_.simplex_timer_start(CorrectDualClock);
        let mut count = self.dualInfeasCount;
        self.correct_dual_infeasibilities(ekk, &mut count);
        self.dualInfeasCount = count;
        ekk.analysis_.simplex_timer_stop(CorrectDualClock);
        ekk.compute_primal();
        ekk.analysis_.simplex_timer_start(CollectPrIfsClock);
        self.dualRHS.create_array_of_primal_infeasibilities(ekk);
        self.dualRHS.create_infeas_list(ekk, ekk.info_.col_aq_density);
        ekk.analysis_.simplex_timer_stop(CollectPrIfsClock);
        ekk.compute_dual_objective_value(self.solve_phase);
        if check_updated_objective_value {
            let correction = ekk.info_.dual_objective_value - previous_dual_objective_value;
            ekk.info_.updated_dual_objective_value += correction;
        }
        ekk.info_.updated_dual_objective_value = ekk.info_.dual_objective_value;
        if !ekk.info_.run_quiet {
            ekk.compute_infeasibilities_for_reporting(SimplexAlgorithm::kDual, self.solve_phase);
            self.report_rebuild(ekk, local_rebuild_reason);
        }
        ekk.reset_synthetic_clock();
        ekk.invalidate_primal_infeasibility_record();
        ekk.invalidate_dual_infeasibility_record();
        ekk.status_.has_fresh_rebuild = true;
    }

    pub fn cleanup(&mut self, ekk: &mut HEkk) {
        if self.solve_phase == kSolvePhase1 {
            ekk.dual_simplex_phase1_cleanup_level_ += 1;
            let excessive = ekk.dual_simplex_phase1_cleanup_level_ > ekk.options().max_dual_simplex_phase1_cleanup_level;
            if excessive {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kError,
                    &format!(
                        "Dual simplex cleanup level has exceeded limit of {}\n",
                        ekk.options().max_dual_simplex_phase1_cleanup_level
                    ),
                );
                debug_assert!(!excessive);
            }
        }
        highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "dual-cleanup-shift\n");
        ekk.initialise_cost(SimplexAlgorithm::kDual, kSolvePhaseUnknown, false);
        ekk.info_.allow_cost_perturbation = false;
        ekk.initialise_bound(SimplexAlgorithm::kDual, self.solve_phase, false);
        ekk.compute_dual();
        ekk.compute_simplex_dual_infeasible();
        self.dualInfeasCount = ekk.info_.num_dual_infeasibilities;
        ekk.compute_dual_objective_value(self.solve_phase);
        ekk.info_.updated_dual_objective_value = ekk.info_.dual_objective_value;
        if !ekk.info_.run_quiet {
            ekk.compute_simplex_primal_infeasible();
            if self.solve_phase == kSolvePhase1 {
                ekk.compute_simplex_lp_dual_infeasible();
            }
            self.report_rebuild(ekk, kRebuildReasonCleanup);
        }
    }

    pub fn iterate(&mut self, ekk: &mut HEkk) {
        if ekk.debug_solve_report_ {
            ekk.debug_iteration_report_ = ekk.iteration_count_ >= 0 && ekk.iteration_count_ <= 100;
            if ekk.debug_iteration_report_ {
                print!("HEkkDual::iterate Debug iteration {}\n", ekk.iteration_count_);
            }
        }
        ekk.analysis_.simplex_timer_start(IterateChuzrClock);
        self.choose_row(ekk);
        ekk.analysis_.simplex_timer_stop(IterateChuzrClock);
        ekk.analysis_.simplex_timer_start(IterateChuzcClock);
        let mut row_ep = std::mem::take(&mut self.row_ep);
        self.choose_column(ekk, &mut row_ep);
        ekk.analysis_.simplex_timer_stop(IterateChuzcClock);
        if self.is_bad_basis_change(ekk) {
            self.row_ep = row_ep;
            return;
        }
        ekk.analysis_.simplex_timer_start(IterateFtranClock);
        self.update_ftran_bfrt(ekk);
        self.update_ftran(ekk);
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            self.update_ftran_dse(ekk, &mut row_ep);
        }
        ekk.analysis_.simplex_timer_stop(IterateFtranClock);
        ekk.analysis_.simplex_timer_start(IterateVerifyClock);
        self.update_verify(ekk);
        ekk.analysis_.simplex_timer_stop(IterateVerifyClock);
        ekk.analysis_.simplex_timer_start(IterateDualClock);
        self.update_dual(ekk);
        ekk.analysis_.simplex_timer_stop(IterateDualClock);
        ekk.analysis_.simplex_timer_start(IteratePrimalClock);
        self.update_primal(ekk, &mut row_ep);
        ekk.analysis_.simplex_timer_stop(IteratePrimalClock);
        self.row_ep = row_ep;
        ekk.status_.has_primal_objective_value = false;
        ekk.analysis_.simplex_timer_start(IteratePivotsClock);
        self.update_pivots(ekk);
        ekk.analysis_.simplex_timer_stop(IteratePivotsClock);
        if self.new_devex_framework {
            ekk.analysis_.simplex_timer_start(IterateDevexIzClock);
            self.initialise_devex_framework(ekk);
            ekk.analysis_.simplex_timer_stop(IterateDevexIzClock);
        }
        self.iteration_analysis(ekk);
    }

    pub fn iterate_tasks(&mut self, ekk: &mut HEkk) {
        self.slice_PRICE = 1;

        // Group 1
        self.choose_row(ekk);

        // Disable slice when too sparse
        if 1.0 * self.row_ep.count as f64 * self.inv_solver_num_row < 0.01 {
            self.slice_PRICE = 0;
        }

        ekk.analysis_.simplex_timer_start(Group1Clock);
        let mut row_ep = std::mem::take(&mut self.row_ep);
        if self.slice_PRICE != 0 {
            self.choose_column_slice(ekk, &row_ep);
        } else {
            self.choose_column(ekk, &mut row_ep);
        }
        self.row_ep = row_ep;
        self.col_DSE.copy(&self.row_ep);
        if self.rebuild_reason == 0 {
            // Prepare the flips before sharing the factor. Only the three
            // independent solves run concurrently, never writes to HEkk.
            self.dualRow.update_flip(ekk, &mut self.col_BFRT);
            let info = &ekk.info_;
            let nla = ekk.nla();
            self.col_aq.clear();
            self.col_aq.pack_flag = true;
            ekk.lp_.a_matrix_.collect_aj(&mut self.col_aq, self.variable_in, 1.0);
            TaskGroup::scope(|group| {
                group.spawn(|| {
                    nla.unapply_basis_matrix_row_scale(&mut self.col_DSE);
                    nla.ftran_in_scaled_space(&mut self.col_DSE, info.row_DSE_density, None);
                });
                if self.col_BFRT.count != 0 {
                    group.spawn(|| nla.ftran(&mut self.col_BFRT, info.col_BFRT_density, None));
                }
                nla.ftran(&mut self.col_aq, info.col_aq_density, None);
            });
            self.alpha_col = self.col_aq.array[self.row_out as usize];
            let mut aq = info.col_aq_density;
            let mut bfrt = info.col_BFRT_density;
            let mut dse = info.row_DSE_density;
            ekk.update_operation_result_density(self.col_aq.count as f64 * self.inv_solver_num_row, &mut aq);
            ekk.update_operation_result_density(self.col_BFRT.count as f64 * self.inv_solver_num_row, &mut bfrt);
            ekk.update_operation_result_density(self.col_DSE.count as f64 * self.inv_solver_num_row, &mut dse);
            ekk.info_.col_aq_density = aq;
            ekk.info_.col_BFRT_density = bfrt;
            ekk.info_.row_DSE_density = dse;
        }
        ekk.analysis_.simplex_timer_stop(Group1Clock);

        self.update_verify(ekk);
        self.update_dual(ekk);
        let mut col_dse = std::mem::take(&mut self.col_DSE);
        self.update_primal(ekk, &mut col_dse);
        self.col_DSE = col_dse;
        self.update_pivots(ekk);
    }

    pub fn iteration_analysis_data(&mut self, ekk: &mut HEkk) {
        let cost_scale_factor = 2.0f64.powf(-(ekk.options().cost_scale_factor as f64));
        let info = &ekk.info_;
        ekk.analysis_.simplex_strategy = info.simplex_strategy;
        ekk.analysis_.edge_weight_mode = self.edge_weight_mode;
        ekk.analysis_.solve_phase = self.solve_phase;
        ekk.analysis_.simplex_iteration_count = ekk.iteration_count_;
        ekk.analysis_.devex_iteration_count = self.num_devex_iterations;
        ekk.analysis_.pivotal_row_index = self.row_out;
        ekk.analysis_.leaving_variable = self.variable_out;
        ekk.analysis_.entering_variable = self.variable_in;
        ekk.analysis_.rebuild_reason = self.rebuild_reason;
        ekk.analysis_.reduced_rhs_value = 0.0;
        ekk.analysis_.reduced_cost_value = 0.0;
        ekk.analysis_.edge_weight = 0.0;
        ekk.analysis_.primal_delta = self.delta_primal;
        ekk.analysis_.primal_step = self.theta_primal;
        ekk.analysis_.dual_step = self.theta_dual * cost_scale_factor;
        ekk.analysis_.pivot_value_from_column = self.alpha_col;
        ekk.analysis_.pivot_value_from_row = self.alpha_row;
        ekk.analysis_.factor_pivot_threshold = info.factor_pivot_threshold;
        ekk.analysis_.numerical_trouble = self.numericalTrouble;
        ekk.analysis_.edge_weight_error = ekk.edge_weight_error_;
        ekk.analysis_.objective_value = info.updated_dual_objective_value;
        if self.solve_phase == kSolvePhase2 {
            ekk.analysis_.objective_value *= (ekk.lp_.sense_ as HighsInt) as f64;
        }
        ekk.analysis_.num_primal_infeasibility = info.num_primal_infeasibilities;
        ekk.analysis_.sum_primal_infeasibility = info.sum_primal_infeasibilities;
        if self.solve_phase == kSolvePhase1 {
            ekk.analysis_.num_dual_infeasibility = ekk.analysis_.num_dual_phase_1_lp_dual_infeasibility;
            ekk.analysis_.sum_dual_infeasibility = ekk.analysis_.sum_dual_phase_1_lp_dual_infeasibility;
        } else {
            ekk.analysis_.num_dual_infeasibility = info.num_dual_infeasibilities;
            ekk.analysis_.sum_dual_infeasibility = info.sum_dual_infeasibilities;
        }
        if self.edge_weight_mode == EdgeWeightMode::kDevex && self.num_devex_iterations == 0 {
            ekk.analysis_.num_devex_framework += 1;
        }
        ekk.analysis_.col_aq_density = info.col_aq_density;
        ekk.analysis_.row_ep_density = info.row_ep_density;
        ekk.analysis_.row_ap_density = info.row_ap_density;
        ekk.analysis_.row_DSE_density = info.row_DSE_density;
        ekk.analysis_.col_basic_feasibility_change_density = info.col_basic_feasibility_change_density;
        ekk.analysis_.row_basic_feasibility_change_density = info.row_basic_feasibility_change_density;
        ekk.analysis_.col_BFRT_density = info.col_BFRT_density;
        ekk.analysis_.primal_col_density = info.primal_col_density;
        ekk.analysis_.dual_col_density = info.dual_col_density;
        ekk.analysis_.num_costly_DSE_iteration = info.num_costly_DSE_iteration;
        ekk.analysis_.costly_DSE_measure = info.costly_DSE_measure;
    }

    pub fn iteration_analysis(&mut self, ekk: &mut HEkk) {
        let make_iteration_report = ekk.analysis_.analyse_simplex_runtime_data
            && ekk.options().log_dev_level >= kIterationReportLogType as HighsInt;
        if make_iteration_report {
            ekk.compute_infeasibilities_for_reporting(SimplexAlgorithm::kDual, self.solve_phase);
        }
        self.iteration_analysis_data(ekk);
        ekk.analysis_.iteration_report();
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            let switch_to_devex = ekk.switch_to_devex();
            if switch_to_devex {
                self.edge_weight_mode = EdgeWeightMode::kDevex;
                self.initialise_devex_framework(ekk);
            }
        }
        if ekk.analysis_.analyse_simplex_summary_data {
            ekk.analysis_.iteration_record();
        }
    }

    pub fn report_rebuild(&mut self, ekk: &mut HEkk, reason_for_rebuild: HighsInt) {
        ekk.analysis_.simplex_timer_start(ReportRebuildClock);
        self.iteration_analysis_data(ekk);
        ekk.analysis_.rebuild_reason = reason_for_rebuild;
        ekk.analysis_.rebuild_reason_string = ekk.rebuild_reason(reason_for_rebuild);
        if ekk.options().output_flag {
            ekk.analysis_.invert_report();
        }
        ekk.analysis_.simplex_timer_stop(ReportRebuildClock);
    }

    pub fn choose_row(&mut self, ekk: &mut HEkk) {
        if self.rebuild_reason != 0 {
            return;
        }
        ekk.apply_taboo_row_out(&mut self.dualRHS.work_infeasibility, 0.0);
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            let return_status = ekk.dev_debug_dual_steepest_edge_weights("chooseRow");
            debug_assert!(return_status == HighsDebugStatus::kNotChecked || return_status == HighsDebugStatus::kOk);
            let _ = return_status;
        }
        loop {
            let mut row_out = self.row_out;
            self.dualRHS.choose_normal(ekk, &mut row_out);
            self.row_out = row_out;
            if self.row_out == kNoRowChosen {
                self.rebuild_reason = kRebuildReasonPossiblyOptimal;
                return;
            }
            ekk.analysis_.simplex_timer_start(BtranClock);
            let row_ep = &mut self.row_ep;
            row_ep.clear();
            row_ep.count = 1;
            row_ep.index[0] = self.row_out;
            row_ep.array[self.row_out as usize] = 1.0;
            row_ep.pack_flag = true;
            if ekk.analysis_.analyse_simplex_summary_data {
                ekk.analysis_.operation_record_before(kSimplexNlaBtranEp, row_ep, ekk.info_.row_ep_density);
            }
            ekk.nla().btran(row_ep, ekk.info_.row_ep_density, ekk.analysis_.pointer_serial_factor_clocks());
            if ekk.analysis_.analyse_simplex_summary_data {
                ekk.analysis_.operation_record_after(kSimplexNlaBtranEp, row_ep);
            }
            ekk.analysis_.simplex_timer_stop(BtranClock);
            if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
                let ro = self.row_out as usize;
                let updated_edge_weight = ekk.dual_edge_weight_[ro];
                self.computed_edge_weight = if ekk.simplex_in_scaled_space_ {
                    row_ep.norm2()
                } else {
                    ekk.nla().row_ep2_norm_in_scaled_space(self.row_out, row_ep)
                };
                ekk.dual_edge_weight_[ro] = self.computed_edge_weight;
                if self.accept_dual_steepest_edge_weight(ekk, updated_edge_weight) {
                    break;
                }
            } else {
                break;
            }
        }
        ekk.unapply_taboo_row_out(&mut self.dualRHS.work_infeasibility);
        let ro = self.row_out as usize;
        self.variable_out = ekk.basis_.basicIndex_[ro];
        let info = &ekk.info_;
        if info.baseValue_[ro] < info.baseLower_[ro] {
            self.delta_primal = info.baseValue_[ro] - info.baseLower_[ro];
        } else {
            self.delta_primal = info.baseValue_[ro] - info.baseUpper_[ro];
        }
        self.move_out = if self.delta_primal < 0.0 { -1 } else { 1 };
        let local_row_ep_density = self.row_ep.count as f64 * self.inv_solver_num_row;
        let mut d = ekk.info_.row_ep_density;
        ekk.update_operation_result_density(local_row_ep_density, &mut d);
        ekk.info_.row_ep_density = d;
    }

    pub fn accept_dual_steepest_edge_weight(&mut self, ekk: &mut HEkk, updated_edge_weight: f64) -> bool {
        let accept_weight = updated_edge_weight >= kAcceptDseWeightThreshold * self.computed_edge_weight;
        ekk.assess_dse_weight_error(self.computed_edge_weight, updated_edge_weight);
        ekk.analysis_.dual_steepest_edge_weight_error(self.computed_edge_weight, updated_edge_weight);
        accept_weight
    }

    pub fn new_devex_framework_check(&self, updated_edge_weight: f64) -> bool {
        let k_min_abs_number_devex_iterations: HighsInt = 25;
        let k_min_rlv_number_devex_iterations = 1e-2;
        let k_max_allowed_devex_weight_ratio = 3.0;
        let devex_ratio = f64_max(
            updated_edge_weight / self.computed_edge_weight,
            self.computed_edge_weight / updated_edge_weight,
        );
        let mut i_te = (self.solver_num_row as f64 / k_min_rlv_number_devex_iterations) as HighsInt;
        i_te = std::cmp::max(k_min_abs_number_devex_iterations, i_te);
        let accept_ratio_threshold = k_max_allowed_devex_weight_ratio * k_max_allowed_devex_weight_ratio;
        let accept_ratio = devex_ratio <= accept_ratio_threshold;
        let accept_it = self.num_devex_iterations <= i_te;
        !accept_ratio || !accept_it
    }

    pub fn choose_column(&mut self, ekk: &mut HEkk, row_ep: &mut HVector) {
        if self.rebuild_reason != 0 {
            return;
        }
        let growth_tolerance = ekk.options().dual_simplex_pivot_growth_tolerance;
        ekk.tableau_row_price(false, row_ep, &mut self.row_ap, kDebugReportOff);
        ekk.analysis_.simplex_timer_start(Chuzc0Clock);
        self.dualRow.clear();
        self.dualRow.work_delta = self.delta_primal;
        self.dualRow.create_freemove(ekk, row_ep);
        ekk.analysis_.simplex_timer_stop(Chuzc0Clock);
        ekk.analysis_.simplex_timer_start(Chuzc1Clock);
        self.dualRow.choose_makepack(&self.row_ap, 0);
        self.dualRow.choose_makepack(row_ep, self.solver_num_col);
        let row_ep_scale = ekk.get_value_scale(self.dualRow.pack_count, &self.dualRow.pack_value);
        ekk.analysis_.simplex_timer_stop(Chuzc1Clock);
        let mut chuzc_pass: HighsInt = 0;
        loop {
            ekk.analysis_.simplex_timer_start(Chuzc2Clock);
            self.dualRow.choose_possible(PricingData::new(ekk));
            ekk.analysis_.simplex_timer_stop(Chuzc2Clock);
            self.variable_in = -1;
            if self.dualRow.work_theta <= 0.0 || self.dualRow.work_count == 0 {
                self.rebuild_reason = kRebuildReasonPossiblyDualUnbounded;
                return;
            }
            let choose_column_fail = self.dualRow.choose_final(ekk) != 0;
            if choose_column_fail {
                self.rebuild_reason = kRebuildReasonChooseColumnFail;
                return;
            }
            if self.dualRow.work_pivot >= 0 {
                let alpha_row = self.dualRow.work_alpha;
                debug_assert!(alpha_row != 0.0);
                let scaled_value = row_ep_scale * alpha_row;
                if scaled_value.abs() <= growth_tolerance {
                    if chuzc_pass == 0 {
                        ekk.analysis_.num_improve_choose_column_row_call += 1;
                        self.improve_choose_column_row(ekk, row_ep);
                    } else {
                        ekk.analysis_.num_remove_pivot_from_pack += 1;
                        let dr = &mut self.dualRow;
                        for i in 0..dr.pack_count as usize {
                            if dr.pack_index[i] == dr.work_pivot {
                                let last = (dr.pack_count - 1) as usize;
                                dr.pack_index[i] = dr.pack_index[last];
                                dr.pack_value[i] = dr.pack_value[last];
                                dr.pack_count -= 1;
                                break;
                            }
                        }
                    }
                    self.dualRow.work_pivot = -1;
                }
            } else {
                debug_assert!(self.dualRow.work_pivot == -1);
                break;
            }
            if self.dualRow.work_pivot >= 0 || self.dualRow.pack_count <= 0 {
                break;
            }
            chuzc_pass += 1;
        }
        ekk.analysis_.simplex_timer_start(Chuzc5Clock);
        self.dualRow.delete_freemove(ekk);
        ekk.analysis_.simplex_timer_stop(Chuzc5Clock);
        self.variable_in = self.dualRow.work_pivot;
        self.alpha_row = self.dualRow.work_alpha;
        self.theta_dual = self.dualRow.work_theta;
        if self.edge_weight_mode == EdgeWeightMode::kDevex && !self.new_devex_framework {
            ekk.analysis_.simplex_timer_start(DevexWtClock);
            self.dualRow.compute_devex_weight(ekk);
            self.computed_edge_weight = self.dualRow.computed_edge_weight;
            self.computed_edge_weight = f64_max(1.0, self.computed_edge_weight);
            ekk.analysis_.simplex_timer_stop(DevexWtClock);
        }
    }

    pub fn choose_column_slice(&mut self, ekk: &mut HEkk, row_ep: &HVector) {
        // Choose the index of a column to enter the basis (CHUZC) by
        // exploiting slices of the pivotal row - for SIP and PAMI
        //
        // If reinversion is needed then skip this method
        if self.rebuild_reason != 0 {
            return;
        }
        ekk.analysis_.simplex_timer_start(Chuzc0Clock);
        self.dualRow.clear();
        self.dualRow.work_delta = self.delta_primal;
        self.dualRow.create_freemove(ekk, row_ep);
        ekk.analysis_.simplex_timer_stop(Chuzc0Clock);

        let local_density = 1.0 * row_ep.count as f64 * self.inv_solver_num_row;
        let mut use_col_price = false;
        let mut use_row_price_w_switch = false;
        ekk.choose_price_technique(ekk.info_.price_strategy, local_density, &mut use_col_price, &mut use_row_price_w_switch);

        if ekk.analysis_.analyse_simplex_summary_data {
            let row_ep_count = row_ep.count;
            if use_col_price {
                ekk.analysis_.operation_record_before_count(kSimplexNlaPriceAp, row_ep_count, 0.0);
                ekk.analysis_.num_col_price += 1;
            } else if use_row_price_w_switch {
                ekk.analysis_.operation_record_before_count(kSimplexNlaPriceAp, row_ep_count, ekk.info_.row_ep_density);
                ekk.analysis_.num_row_price_with_switch += 1;
            } else {
                ekk.analysis_.operation_record_before_count(kSimplexNlaPriceAp, row_ep_count, ekk.info_.row_ep_density);
                ekk.analysis_.num_row_price += 1;
            }
        }
        ekk.analysis_.simplex_timer_start(PriceChuzc1Clock);
        // Row_ep:         PACK + CC1
        TaskGroup::scope(|group| {
            let data = PricingData::new(ekk);
            let row = &mut self.dualRow;
            let offset = self.solver_num_col;
            group.spawn(move || {
                row.choose_makepack(row_ep, offset);
                row.choose_possible(data);
            });
            // Row_ap: PRICE + PACK + CC1
            let density = ekk.info_.row_ap_density;
            for (i, (ap, row)) in self.slice_row_ap.iter_mut().zip(&mut self.slice_dualRow).enumerate().rev() {
                let a = &self.slice_a_matrix[i];
                let ar = &self.slice_ar_matrix[i];
                let start = self.slice_start[i];
                row.clear();
                row.work_delta = self.delta_primal;
                group.spawn(move || {
                    ap.clear();
                    if use_col_price {
                        a.price_by_column(false, ap, row_ep, kDebugReportOff);
                    } else if use_row_price_w_switch {
                        ar.price_by_row_with_switch(false, ap, row_ep, density, 0, kHyperPriceDensity, kDebugReportOff);
                    } else {
                        ar.price_by_row(false, ap, row_ep, kDebugReportOff);
                    }
                    row.choose_makepack(ap, start);
                    row.choose_possible(data);
                });
            }
        });

        if ekk.analysis_.analyse_simplex_summary_data {
            // Determine the nonzero count of the whole row
            let mut row_ap_count: HighsInt = 0;
            for i in 0..self.slice_num as usize {
                row_ap_count += self.slice_row_ap[i].count;
            }
            ekk.analysis_.operation_record_after_count(kSimplexNlaPriceAp, row_ap_count);
        }

        // Join CC1 results here
        for i in 0..self.slice_num as usize {
            self.dualRow.choose_joinpack(&self.slice_dualRow[i]);
        }

        ekk.analysis_.simplex_timer_stop(PriceChuzc1Clock);

        // Infeasible we created before
        self.variable_in = -1;
        if self.dualRow.work_theta <= 0.0 || self.dualRow.work_count == 0 {
            self.rebuild_reason = kRebuildReasonPossiblyDualUnbounded;
            return;
        }

        // Choose column 2, This only happens if didn't go out
        let return_code = self.dualRow.choose_final(ekk);
        if return_code != 0 {
            // Only returns -1, if not zero
            debug_assert!(return_code == -1);
            if return_code < 0 {
                self.rebuild_reason = kRebuildReasonChooseColumnFail;
            } else {
                self.rebuild_reason = kRebuildReasonPossiblyDualUnbounded;
            }
            return;
        }

        if self.slice_num == 0 {
            // This check is only done for serial code - since
            // packIndex/Value is distributed
            let num_infeasibility = self.dualRow.debug_choose_column_infeasibilities(ekk);
            if num_infeasibility != 0 {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kError,
                    &format!("chooseFinal would create {} dual infeasibilities\n", num_infeasibility),
                );
                ekk.analysis_.simplex_timer_stop(Chuzc4dClock);
                self.rebuild_reason = kRebuildReasonChooseColumnFail;
                return;
            }
        }

        ekk.analysis_.simplex_timer_start(Chuzc5Clock);
        self.dualRow.delete_freemove(ekk);
        ekk.analysis_.simplex_timer_stop(Chuzc5Clock);

        self.variable_in = self.dualRow.work_pivot;
        self.alpha_row = self.dualRow.work_alpha;
        self.theta_dual = self.dualRow.work_theta;

        if self.edge_weight_mode == EdgeWeightMode::kDevex && !self.new_devex_framework {
            // When using Devex, unless a new framework is to be used, get
            // the exact weight for the pivotal row
            ekk.analysis_.simplex_timer_start(DevexWtClock);
            // Determine the partial sums of the exact Devex weight. First
            // the partial sum for row_ep
            self.dualRow.compute_devex_weight(ekk);
            // Second the partial sums for the slices of row_ap
            for i in 0..self.slice_num as usize {
                self.slice_dualRow[i].compute_devex_weight(ekk);
            }
            // Accumulate the partial sums
            self.computed_edge_weight = self.dualRow.computed_edge_weight;
            for i in 0..self.slice_num as usize {
                self.computed_edge_weight += self.slice_dualRow[i].computed_edge_weight;
            }
            self.computed_edge_weight = f64_max(1.0, self.computed_edge_weight);
            ekk.analysis_.simplex_timer_stop(DevexWtClock);
        }
    }

    pub fn improve_choose_column_row(&mut self, ekk: &mut HEkk, row_ep: &mut HVector) {
        ekk.analysis_.simplex_timer_start(Chuzc5Clock);
        self.dualRow.delete_freemove(ekk);
        ekk.analysis_.simplex_timer_stop(Chuzc5Clock);
        ekk.unit_btran_iterative_refinement(self.row_out, row_ep);
        ekk.tableau_row_price(true, row_ep, &mut self.row_ap, kDebugReportOff);
        ekk.analysis_.simplex_timer_start(Chuzc0Clock);
        self.dualRow.clear();
        self.dualRow.work_delta = self.delta_primal;
        self.dualRow.create_freemove(ekk, row_ep);
        ekk.analysis_.simplex_timer_stop(Chuzc0Clock);
        ekk.analysis_.simplex_timer_start(Chuzc1Clock);
        self.dualRow.choose_makepack(&self.row_ap, 0);
        self.dualRow.choose_makepack(row_ep, self.solver_num_col);
        ekk.analysis_.simplex_timer_stop(Chuzc1Clock);
    }

    pub fn update_ftran(&mut self, ekk: &mut HEkk) {
        if self.rebuild_reason != 0 {
            return;
        }
        ekk.analysis_.simplex_timer_start(FtranClock);
        self.col_aq.clear();
        self.col_aq.pack_flag = true;
        ekk.lp_.a_matrix_.collect_aj(&mut self.col_aq, self.variable_in, 1.0);
        if ekk.analysis_.analyse_simplex_summary_data {
            ekk.analysis_.operation_record_before(kSimplexNlaFtran, &self.col_aq, ekk.info_.col_aq_density);
        }
        ekk.nla().ftran(&mut self.col_aq, ekk.info_.col_aq_density, ekk.analysis_.pointer_serial_factor_clocks());
        if ekk.analysis_.analyse_simplex_summary_data {
            ekk.analysis_.operation_record_after(kSimplexNlaFtran, &self.col_aq);
        }
        let local_col_aq_density = self.col_aq.count as f64 * self.inv_solver_num_row;
        let mut d = ekk.info_.col_aq_density;
        ekk.update_operation_result_density(local_col_aq_density, &mut d);
        ekk.info_.col_aq_density = d;
        self.alpha_col = self.col_aq.array[self.row_out as usize];
        ekk.analysis_.simplex_timer_stop(FtranClock);
    }

    pub fn update_ftran_bfrt(&mut self, ekk: &mut HEkk) {
        if self.rebuild_reason != 0 {
            return;
        }
        let time_update_ftran_bfrt = self.dualRow.work_count > 0;
        if time_update_ftran_bfrt {
            ekk.analysis_.simplex_timer_start(FtranBfrtClock);
        }
        self.dualRow.update_flip(ekk, &mut self.col_BFRT);
        if self.col_BFRT.count != 0 {
            if ekk.analysis_.analyse_simplex_summary_data {
                ekk.analysis_.operation_record_before(kSimplexNlaFtranBfrt, &self.col_BFRT, ekk.info_.col_BFRT_density);
            }
            ekk.nla().ftran(&mut self.col_BFRT, ekk.info_.col_BFRT_density, ekk.analysis_.pointer_serial_factor_clocks());
            if ekk.analysis_.analyse_simplex_summary_data {
                ekk.analysis_.operation_record_after(kSimplexNlaFtranBfrt, &self.col_BFRT);
            }
        }
        if time_update_ftran_bfrt {
            ekk.analysis_.simplex_timer_stop(FtranBfrtClock);
        }
        let local_col_bfrt_density = self.col_BFRT.count as f64 * self.inv_solver_num_row;
        let mut d = ekk.info_.col_BFRT_density;
        ekk.update_operation_result_density(local_col_bfrt_density, &mut d);
        ekk.info_.col_BFRT_density = d;
    }

    pub fn update_ftran_dse(&mut self, ekk: &mut HEkk, dse_vector: &mut HVector) {
        if self.rebuild_reason != 0 {
            return;
        }
        ekk.analysis_.simplex_timer_start(FtranDseClock);
        if ekk.analysis_.analyse_simplex_summary_data {
            ekk.analysis_.operation_record_before(kSimplexNlaFtranDse, dse_vector, ekk.info_.row_DSE_density);
        }
        ekk.nla().unapply_basis_matrix_row_scale(dse_vector);
        ekk.nla().ftran_in_scaled_space(dse_vector, ekk.info_.row_DSE_density, ekk.analysis_.pointer_serial_factor_clocks());
        if ekk.analysis_.analyse_simplex_summary_data {
            ekk.analysis_.operation_record_after(kSimplexNlaFtranDse, dse_vector);
        }
        ekk.analysis_.simplex_timer_stop(FtranDseClock);
        let local_row_dse_density = dse_vector.count as f64 * self.inv_solver_num_row;
        let mut d = ekk.info_.row_DSE_density;
        ekk.update_operation_result_density(local_row_dse_density, &mut d);
        ekk.info_.row_DSE_density = d;
    }

    pub fn update_verify(&mut self, ekk: &mut HEkk) {
        if self.rebuild_reason != 0 {
            return;
        }
        let mut numerical_trouble = self.numericalTrouble;
        if ekk.reinvert_on_numerical_trouble(
            "HEkkDual::updateVerify",
            &mut numerical_trouble,
            self.alpha_col,
            self.alpha_row,
            kNumericalTroubleTolerance,
        ) {
            self.rebuild_reason = kRebuildReasonPossiblySingularBasis;
        }
        self.numericalTrouble = numerical_trouble;
    }

    pub fn update_dual(&mut self, ekk: &mut HEkk) {
        if self.rebuild_reason != 0 {
            return;
        }
        let vi = self.variable_in as usize;
        let vo = self.variable_out as usize;
        if self.theta_dual == 0.0 {
            let amount = -ekk.info_.workDual_[vi];
            self.shift_cost(ekk, self.variable_in, amount);
        } else {
            self.dualRow.update_dual(ekk, self.theta_dual);
            if ekk.info_.simplex_strategy != kSimplexStrategyDualPlain && self.slice_PRICE != 0 {
                // Update the slice-by-slice copy of dual variables
                for i in 0..self.slice_num as usize {
                    self.slice_dualRow[i].update_dual(ekk, self.theta_dual);
                }
            }
        }
        let variable_in_delta_dual = ekk.info_.workDual_[vi];
        let variable_in_value = ekk.info_.workValue_[vi];
        let variable_in_nonbasic_flag = ekk.basis_.nonbasicFlag_[vi] as f64;
        let mut dual_objective_value_change = variable_in_nonbasic_flag * (-variable_in_value * variable_in_delta_dual);
        dual_objective_value_change *= ekk.cost_scale_;
        ekk.info_.updated_dual_objective_value += dual_objective_value_change;
        let variable_out_nonbasic_flag = ekk.basis_.nonbasicFlag_[vo];
        debug_assert!(variable_out_nonbasic_flag == 0);
        if variable_out_nonbasic_flag != 0 {
            let variable_out_delta_dual = ekk.info_.workDual_[vo] - self.theta_dual;
            let variable_out_value = ekk.info_.workValue_[vo];
            let mut change = variable_out_nonbasic_flag as f64 * (-variable_out_value * variable_out_delta_dual);
            change *= ekk.cost_scale_;
            ekk.info_.updated_dual_objective_value += change;
        }
        ekk.info_.workDual_[vi] = 0.0;
        ekk.info_.workDual_[vo] = -self.theta_dual;
        self.shift_back(ekk, self.variable_out);
    }

    pub fn update_primal(&mut self, ekk: &mut HEkk, dse_vector: &mut HVector) {
        if self.rebuild_reason != 0 {
            return;
        }
        let ro = self.row_out as usize;
        if self.edge_weight_mode == EdgeWeightMode::kDevex {
            let updated_edge_weight = ekk.dual_edge_weight_[ro];
            ekk.dual_edge_weight_[ro] = self.computed_edge_weight;
            self.new_devex_framework = self.new_devex_framework_check(updated_edge_weight);
        }
        self.dualRHS.update_primal(ekk, &self.col_BFRT, 1.0);
        self.dualRHS.update_infeas_list(ekk, &self.col_BFRT);
        let x_out = ekk.info_.baseValue_[ro];
        let l_out = ekk.info_.baseLower_[ro];
        let u_out = ekk.info_.baseUpper_[ro];
        self.theta_primal = (x_out - if self.delta_primal < 0.0 { l_out } else { u_out }) / self.alpha_col;
        let ok_update_primal = self.dualRHS.update_primal(ekk, &self.col_aq, self.theta_primal);
        if !ok_update_primal {
            self.rebuild_reason = kRebuildReasonExcessivePrimalValue;
            return;
        }
        ekk.update_bad_basis_change(&self.col_aq, self.theta_primal);
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            let pivot_in_scaled_space = ekk.nla().pivot_in_scaled_space(&self.col_aq, self.variable_in, self.row_out);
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
                &dse_vector.array,
            );
            ekk.dual_edge_weight_[ro] = new_pivotal_edge_weight;
        } else if self.edge_weight_mode == EdgeWeightMode::kDevex {
            let mut new_pivotal_edge_weight = ekk.dual_edge_weight_[ro] / (self.alpha_col * self.alpha_col);
            new_pivotal_edge_weight = f64_max(1.0, new_pivotal_edge_weight);
            ekk.update_dual_devex_weights(&self.col_aq, new_pivotal_edge_weight);
            ekk.dual_edge_weight_[ro] = new_pivotal_edge_weight;
            self.num_devex_iterations += 1;
        }
        self.dualRHS.update_infeas_list(ekk, &self.col_aq);
        ekk.total_synthetic_tick_ += self.col_aq.synthetic_tick;
        ekk.total_synthetic_tick_ += dse_vector.synthetic_tick;
    }

    pub fn shift_cost(&mut self, ekk: &mut HEkk, i_col: HighsInt, amount: f64) {
        let info = &mut ekk.info_;
        info.costs_shifted = true;
        debug_assert!(info.workShift_[i_col as usize] == 0.0);
        if amount == 0.0 {
            return;
        }
        info.workShift_[i_col as usize] = amount;
        let shift = amount.abs();
        ekk.analysis_.net_num_single_cost_shift += 1;
        ekk.analysis_.num_single_cost_shift += 1;
        ekk.analysis_.sum_single_cost_shift += shift;
        ekk.analysis_.max_single_cost_shift = f64_max(shift, ekk.analysis_.max_single_cost_shift);
    }

    pub fn shift_back(&mut self, ekk: &mut HEkk, i_col: HighsInt) {
        let info = &mut ekk.info_;
        let i = i_col as usize;
        if info.workShift_[i] == 0.0 {
            return;
        }
        info.workDual_[i] -= info.workShift_[i];
        info.workShift_[i] = 0.0;
        ekk.analysis_.net_num_single_cost_shift -= 1;
    }

    pub fn update_pivots(&mut self, ekk: &mut HEkk) {
        if self.rebuild_reason != 0 {
            return;
        }
        let mut row_out = self.row_out;
        ekk.transform_for_update(&mut self.col_aq, &mut self.row_ep, self.variable_in, &mut row_out);
        self.row_out = row_out;
        ekk.update_pivots(self.variable_in, self.row_out, self.move_out);
        ekk.iteration_count_ += 1;
        let mut rebuild_reason = self.rebuild_reason;
        ekk.update_factor(&[(&self.col_aq, &self.row_ep, self.row_out)], &mut rebuild_reason);
        self.rebuild_reason = rebuild_reason;
        ekk.update_matrix(self.variable_in, self.variable_out);
        self.dualRow.delete_freelist(self.variable_in);
        self.dualRHS
            .update_pivots(ekk, self.row_out, ekk.info_.workValue_[self.variable_in as usize] + self.theta_primal);
    }

    pub fn initialise_devex_framework(&mut self, ekk: &mut HEkk) {
        ekk.analysis_.simplex_timer_start(DevexIzClock);
        let n = self.solver_num_tot as usize;
        ekk.info_.devex_index_.resize(n, 0);
        for vr_n in 0..n {
            let f = ekk.basis_.nonbasicFlag_[vr_n] as HighsInt;
            ekk.info_.devex_index_[vr_n] = 1 - f * f;
        }
        ekk.dual_edge_weight_ = vec![1.0; self.solver_num_row as usize];
        self.num_devex_iterations = 0;
        self.new_devex_framework = false;
        self.minor_new_devex_framework = false;
        ekk.analysis_.simplex_timer_stop(DevexIzClock);
    }

    pub fn interpret_dual_edge_weight_strategy(&mut self, ekk: &mut HEkk, dual_edge_weight_strategy: HighsInt) {
        if dual_edge_weight_strategy == kSimplexEdgeWeightStrategyChoose {
            self.edge_weight_mode = EdgeWeightMode::kSteepestEdge;
            self.allow_dual_steepest_edge_to_devex_switch = true;
        } else if dual_edge_weight_strategy == kSimplexEdgeWeightStrategyDantzig {
            self.edge_weight_mode = EdgeWeightMode::kDantzig;
        } else if dual_edge_weight_strategy == kSimplexEdgeWeightStrategyDevex {
            self.edge_weight_mode = EdgeWeightMode::kDevex;
        } else if dual_edge_weight_strategy == kSimplexEdgeWeightStrategySteepestEdge {
            self.edge_weight_mode = EdgeWeightMode::kSteepestEdge;
            self.allow_dual_steepest_edge_to_devex_switch = false;
        } else {
            debug_assert!(1 == 0);
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "HEkkDual::interpretDualEdgeWeightStrategy: unrecognised dual_edge_weight_strategy = {} - using dual steepest edge with possible switch to Devex\n",
                    dual_edge_weight_strategy
                ),
            );
            self.edge_weight_mode = EdgeWeightMode::kSteepestEdge;
            self.allow_dual_steepest_edge_to_devex_switch = true;
        }
    }

    pub fn possibly_use_li_dual_steepest_edge(&mut self, ekk: &mut HEkk) {
        ekk.info_.store_squared_primal_infeasibility = true;
        if ekk.options().less_infeasible_DSE_check
            && is_less_infeasible_dse_candidate(&ekk.options().log_options, &ekk.lp_)
            && ekk.options().less_infeasible_DSE_choose_row
        {
            ekk.info_.store_squared_primal_infeasibility = false;
        }
    }

    pub fn compute_dual_infeasibilities_with_fixed_variable_flips(&mut self, ekk: &mut HEkk) {
        let mut num_dual_infeasibility: HighsInt = 0;
        let mut max_dual_infeasibility = 0.0;
        let mut sum_dual_infeasibility = 0.0;
        let dual_feasibility_tolerance = ekk.options().dual_feasibility_tolerance;
        let num_tot = (ekk.lp_.num_col_ + ekk.lp_.num_row_) as usize;
        let basis = &ekk.basis_;
        let info = &mut ekk.info_;
        for i_var in 0..num_tot {
            if basis.nonbasicFlag_[i_var] == 0 {
                continue;
            }
            let lower = info.workLower_[i_var];
            let upper = info.workUpper_[i_var];
            let dual = info.workDual_[i_var];
            let dual_infeasibility = if lower == -kHighsInf && upper == kHighsInf {
                dual.abs()
            } else {
                -(basis.nonbasicMove_[i_var] as f64) * dual
            };
            if dual_infeasibility > 0.0 {
                if dual_infeasibility >= dual_feasibility_tolerance {
                    num_dual_infeasibility += 1;
                }
                max_dual_infeasibility = f64_max(dual_infeasibility, max_dual_infeasibility);
                sum_dual_infeasibility += dual_infeasibility;
            }
        }
        info.num_dual_infeasibilities = num_dual_infeasibility;
        info.max_dual_infeasibility = max_dual_infeasibility;
        info.sum_dual_infeasibilities = sum_dual_infeasibility;
    }

    pub fn correct_dual_infeasibilities(&mut self, ekk: &mut HEkk, free_infeasibility_count: &mut HighsInt) {
        *free_infeasibility_count = 0;
        let dual_feasibility_tolerance = ekk.options().dual_feasibility_tolerance;
        let mut flip_dual_objective_value_change = 0.0;
        let mut shift_dual_objective_value_change = 0.0;
        let mut num_flip: HighsInt = 0;
        let mut num_shift: HighsInt = 0;
        let mut sum_flip = 0.0;
        let mut sum_shift = 0.0;
        let mut max_flip = 0.0;
        let mut max_shift = 0.0;
        let mut min_dual_infeasibility_for_flip = kHighsInf;
        let mut max_dual_infeasibility_for_flip = 0.0;
        let mut num_dual_infeasibilities_for_flip: HighsInt = 0;
        let mut sum_dual_infeasibilities_for_flip = 0.0;
        let mut num_dual_infeasibilities_for_shift: HighsInt = 0;
        let mut max_dual_infeasibility_for_shift = 0.0;
        let mut sum_dual_infeasibilities_for_shift = 0.0;
        let num_tot = (ekk.lp_.num_col_ + ekk.lp_.num_row_) as usize;
        for i_var in 0..num_tot {
            if ekk.basis_.nonbasicFlag_[i_var] == 0 {
                continue;
            }
            let lower = ekk.info_.workLower_[i_var];
            let upper = ekk.info_.workUpper_[i_var];
            let current_dual = ekk.info_.workDual_[i_var];
            let mov = ekk.basis_.nonbasicMove_[i_var] as HighsInt;
            let fixed = lower == upper;
            let boxed = lower > -kHighsInf && upper < kHighsInf;
            let free = lower == -kHighsInf && upper == kHighsInf;
            if free {
                let dual_infeasibility = current_dual.abs();
                if dual_infeasibility >= dual_feasibility_tolerance {
                    *free_infeasibility_count += 1;
                }
                continue;
            }
            let dual_infeasibility = -(mov as f64) * current_dual;
            if dual_infeasibility < dual_feasibility_tolerance {
                continue;
            }
            if fixed || (boxed && !self.force_phase2) {
                ekk.flip_bound(i_var as HighsInt);
                let flip = upper - lower;
                let mut local_dual_objective_change = mov as f64 * flip * current_dual;
                local_dual_objective_change *= ekk.cost_scale_;
                flip_dual_objective_value_change += local_dual_objective_change;
                num_flip += 1;
                max_flip = f64_max(flip.abs(), max_flip);
                sum_flip += flip.abs();
                if !fixed {
                    min_dual_infeasibility_for_flip = f64_min(dual_infeasibility, min_dual_infeasibility_for_flip);
                    if dual_infeasibility >= dual_feasibility_tolerance {
                        num_dual_infeasibilities_for_flip += 1;
                    }
                    sum_dual_infeasibilities_for_flip += dual_infeasibility;
                    max_dual_infeasibility_for_flip = f64_max(dual_infeasibility, max_dual_infeasibility_for_flip);
                }
                continue;
            }
            debug_assert!(ekk.info_.allow_cost_shifting);
            if dual_infeasibility >= dual_feasibility_tolerance {
                num_dual_infeasibilities_for_shift += 1;
            }
            sum_dual_infeasibilities_for_shift += dual_infeasibility;
            max_dual_infeasibility_for_shift = f64_max(dual_infeasibility, max_dual_infeasibility_for_shift);
            ekk.info_.costs_shifted = true;
            let shift;
            if mov == kNonbasicMoveUp as HighsInt {
                let new_dual = (1.0 + ekk.random_.fraction()) * dual_feasibility_tolerance;
                shift = new_dual - current_dual;
                ekk.info_.workDual_[i_var] = new_dual;
                ekk.info_.workCost_[i_var] = ekk.info_.workCost_[i_var] + shift;
            } else {
                let new_dual = -(1.0 + ekk.random_.fraction()) * dual_feasibility_tolerance;
                shift = new_dual - current_dual;
                ekk.info_.workDual_[i_var] = new_dual;
                ekk.info_.workCost_[i_var] = ekk.info_.workCost_[i_var] + shift;
            }
            let mut local_dual_objective_change = shift * ekk.info_.workValue_[i_var];
            local_dual_objective_change *= ekk.cost_scale_;
            shift_dual_objective_value_change += local_dual_objective_change;
            num_shift += 1;
            max_shift = f64_max(shift.abs(), max_shift);
            sum_shift += shift.abs();
            let direction = if mov == kNonbasicMoveUp as HighsInt { "  up" } else { "down" };
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kVerbose,
                &format!(
                    "Move {}: cost shift = {}; objective change = {}\n",
                    direction,
                    c_format_g(shift, 6),
                    c_format_g(local_dual_objective_change, 6)
                ),
            );
        }
        ekk.analysis_.num_correct_dual_primal_flip += num_flip;
        ekk.analysis_.max_correct_dual_primal_flip = f64_max(max_flip, ekk.analysis_.max_correct_dual_primal_flip);
        ekk.analysis_.min_correct_dual_primal_flip_dual_infeasibility = f64_min(
            min_dual_infeasibility_for_flip,
            ekk.analysis_.min_correct_dual_primal_flip_dual_infeasibility,
        );
        if num_flip != 0 && self.force_phase2 {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kDetailed,
                &format!(
                    "Performed num / max / sum = {} / {} / {} flip(s) for num / min / max / sum dual infeasibility of {} / {} / {} / {}; objective change = {}\n",
                    num_flip,
                    c_format_g(max_flip, 6),
                    c_format_g(sum_flip, 6),
                    num_dual_infeasibilities_for_flip,
                    c_format_g(min_dual_infeasibility_for_flip, 6),
                    c_format_g(max_dual_infeasibility_for_flip, 6),
                    c_format_g(sum_dual_infeasibilities_for_flip, 6),
                    c_format_g(flip_dual_objective_value_change, 6)
                ),
            );
        }
        ekk.analysis_.num_correct_dual_cost_shift += num_shift;
        ekk.analysis_.max_correct_dual_cost_shift = f64_max(max_shift, ekk.analysis_.max_correct_dual_cost_shift);
        ekk.analysis_.max_correct_dual_cost_shift_dual_infeasibility = f64_max(
            max_dual_infeasibility_for_shift,
            ekk.analysis_.max_correct_dual_cost_shift_dual_infeasibility,
        );
        if num_shift != 0 {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kDetailed,
                &format!(
                    "Performed num / max / sum = {} / {} / {} shift(s) for num / max / sum dual infeasibility of {} / {} / {}; objective change = {}\n",
                    num_shift,
                    c_format_g(max_shift, 6),
                    c_format_g(sum_shift, 6),
                    num_dual_infeasibilities_for_shift,
                    c_format_g(max_dual_infeasibility_for_shift, 6),
                    c_format_g(sum_dual_infeasibilities_for_shift, 6),
                    c_format_g(shift_dual_objective_value_change, 6)
                ),
            );
        }
        self.force_phase2 = false;
    }

    pub fn proof_of_primal_infeasibility(&mut self, ekk: &mut HEkk) -> bool {
        ekk.proof_of_primal_infeasibility_with(&mut self.row_ep, self.move_out, self.row_out)
    }

    pub fn save_dual_ray(&mut self, ekk: &mut HEkk) {
        debug_assert!(self.row_out >= 0);
        debug_assert!(self.move_out != kNoRaySign);
        ekk.dual_ray_record_.clear();
        ekk.dual_ray_record_.index = self.row_out;
        ekk.dual_ray_record_.sign = self.move_out;
    }

    pub fn assess_phase1_optimality(&mut self, ekk: &mut HEkk) {
        debug_assert!(self.solve_phase == kSolvePhase1);
        debug_assert!(self.row_out == kNoRowChosen);
        debug_assert!(ekk.info_.dual_objective_value != 0.0);
        debug_assert!(ekk.status_.has_fresh_rebuild);
        highs_log_dev(
            &ekk.options().log_options,
            HighsLogType::kInfo,
            &format!(
                "Optimal in phase 1 but not jumping to phase 2 since dual objective is {:>10}: Costs perturbed = {}\n",
                c_format_g(ekk.info_.dual_objective_value, 4),
                ekk.info_.costs_perturbed as HighsInt
            ),
        );
        if ekk.info_.costs_perturbed {
            self.cleanup(ekk);
            self.assess_phase1_optimality_unperturbed(ekk);
        } else {
            debug_assert!(self.dualInfeasCount == 0);
            debug_assert!(ekk.info_.dual_objective_value != 0.0);
            self.assess_phase1_optimality_unperturbed(ekk);
        }
        if self.dualInfeasCount > 0 {
            debug_assert!(self.solve_phase == kSolvePhase1);
        } else {
            debug_assert!(
                self.solve_phase == kSolvePhase2
                    || (self.solve_phase == kSolvePhaseExit
                        && ekk.model_status_ == HighsModelStatus::kUnboundedOrInfeasible)
            );
            if self.solve_phase == kSolvePhase2 {
                self.exit_phase1_reset_duals(ekk);
            }
        }
    }

    pub fn assess_phase1_optimality_unperturbed(&mut self, ekk: &mut HEkk) {
        debug_assert!(!ekk.info_.costs_perturbed);
        if self.dualInfeasCount == 0 {
            if ekk.info_.dual_objective_value == 0.0 {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kInfo,
                    "LP is dual feasible wrt Phase 2 bounds after removing cost perturbations so go to phase 2\n",
                );
                self.solve_phase = kSolvePhase2;
            } else {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "LP is dual feasible wrt Phase 1 bounds after removing cost perturbations: dual objective is {:>10}\n",
                        c_format_g(ekk.info_.dual_objective_value, 4)
                    ),
                );
                ekk.compute_simplex_lp_dual_infeasible();
                let num_lp_dual_infeasibilities = ekk.analysis_.num_dual_phase_1_lp_dual_infeasibility;
                if num_lp_dual_infeasibilities == 0 {
                    highs_log_dev(
                        &ekk.options().log_options,
                        HighsLogType::kInfo,
                        "LP is dual feasible wrt Phase 2 bounds after removing cost perturbations so go to phase 2\n",
                    );
                    self.solve_phase = kSolvePhase2;
                } else {
                    self.report_on_possible_lp_dual_infeasibility(ekk);
                    ekk.model_status_ = HighsModelStatus::kUnboundedOrInfeasible;
                    self.solve_phase = kSolvePhaseExit;
                }
            }
        } else {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "LP has {} dual feasibilities wrt Phase 1 bounds after removing cost perturbations so return to phase 1\n",
                    self.dualInfeasCount
                ),
            );
            debug_assert!(self.solve_phase == kSolvePhase1);
        }
    }

    pub fn exit_phase1_reset_duals(&mut self, ekk: &mut HEkk) {
        if ekk.info_.costs_perturbed {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kInfo, "Costs are already perturbed in exitPhase1ResetDuals\n");
        } else {
            highs_log_dev(&ekk.options().log_options, HighsLogType::kDetailed, "Re-perturbing costs when optimal in phase 1\n");
            ekk.initialise_cost(SimplexAlgorithm::kDual, kSolvePhase2, true);
            ekk.compute_dual();
        }
        let num_col = ekk.lp_.num_col_;
        let num_tot = ekk.lp_.num_col_ + ekk.lp_.num_row_;
        let mut num_shift: HighsInt = 0;
        let mut sum_shift = 0.0;
        for i_var in 0..num_tot {
            let iv = i_var as usize;
            if ekk.basis_.nonbasicFlag_[iv] != 0 {
                let (lp_lower, lp_upper) = if i_var < num_col {
                    (ekk.lp_.col_lower_[iv], ekk.lp_.col_upper_[iv])
                } else {
                    let i_row = (i_var - num_col) as usize;
                    (ekk.lp_.row_lower_[i_row], ekk.lp_.row_upper_[i_row])
                };
                if lp_lower <= -kHighsInf && lp_upper >= kHighsInf {
                    let shift = -ekk.info_.workDual_[iv];
                    ekk.info_.workDual_[iv] = 0.0;
                    ekk.info_.workCost_[iv] = ekk.info_.workCost_[iv] + shift;
                    num_shift += 1;
                    sum_shift += shift.abs();
                    highs_log_dev(
                        &ekk.options().log_options,
                        HighsLogType::kVerbose,
                        &format!(
                            "Variable {} is free: shift cost to zero dual of {}\n",
                            i_var,
                            c_format_g(shift, 6)
                        ),
                    );
                }
            }
        }
        if num_shift != 0 {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kDetailed,
                &format!(
                    "Performed {} cost shift(s) for free variables to zero dual values: total = {}\n",
                    num_shift,
                    c_format_g(sum_shift, 6)
                ),
            );
            ekk.info_.costs_shifted = true;
        }
    }

    pub fn report_on_possible_lp_dual_infeasibility(&mut self, ekk: &mut HEkk) {
        debug_assert!(self.solve_phase == kSolvePhase1);
        debug_assert!(self.row_out == kNoRowChosen);
        debug_assert!(!ekk.info_.costs_perturbed);
        let lp_dual_status = if ekk.analysis_.num_dual_phase_1_lp_dual_infeasibility != 0 {
            "infeasible"
        } else {
            "feasible"
        };
        highs_log_dev(
            &ekk.options().log_options,
            HighsLogType::kInfo,
            &format!(
                "LP is dual {} with dual phase 1 objective {:>10} and num / max / sum dual infeasibilities = {} / {:>9} / {:>9}\n",
                lp_dual_status,
                c_format_g(ekk.info_.dual_objective_value, 4),
                ekk.analysis_.num_dual_phase_1_lp_dual_infeasibility,
                c_format_g(ekk.analysis_.max_dual_phase_1_lp_dual_infeasibility, 4),
                c_format_g(ekk.analysis_.sum_dual_phase_1_lp_dual_infeasibility, 4)
            ),
        );
    }

    pub fn dual_info_ok(&self, ekk: &HEkk) -> bool {
        let lp = &ekk.lp_;
        let lp_num_col = lp.num_col_;
        let lp_num_row = lp.num_row_;
        let mut dimensions_ok = lp_num_col == self.solver_num_col && lp_num_row == self.solver_num_row;
        debug_assert!(dimensions_ok);
        if !dimensions_ok {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kError,
                &format!(
                    "LP-Solver dimension incompatibility ({}, {}) != ({}, {})\n",
                    lp_num_col, self.solver_num_col, lp_num_row, self.solver_num_row
                ),
            );
            return false;
        }
        let matrix = &ekk.lp_.a_matrix_;
        dimensions_ok = lp_num_col == matrix.num_col_ && lp_num_row == matrix.num_row_;
        debug_assert!(dimensions_ok);
        if !dimensions_ok {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kError,
                &format!(
                    "LP-Factor dimension incompatibility ({}, {}) != ({}, {})\n",
                    lp_num_col, matrix.num_col_, lp_num_row, matrix.num_row_
                ),
            );
            return false;
        }
        true
    }

    pub fn bailout_on_dual_objective(&mut self, ekk: &mut HEkk) -> bool {
        if ekk.solve_bailout_ {
            debug_assert!(
                ekk.model_status_ == HighsModelStatus::kTimeLimit
                    || ekk.model_status_ == HighsModelStatus::kIterationLimit
                    || ekk.model_status_ == HighsModelStatus::kObjectiveBound
            );
        } else if self.solve_phase == kSolvePhase2 {
            if ekk.info_.updated_dual_objective_value > self.objective_bound_ {
                ekk.solve_bailout_ = self.reached_exact_objective_bound(ekk);
            }
        }
        ekk.solve_bailout_
    }

    pub fn reached_exact_objective_bound(&mut self, ekk: &mut HEkk) -> bool {
        let use_row_ap_density = f64_min(f64_max(ekk.info_.row_ap_density, 0.01), 1.0);
        let check_frequency = (1.0 / use_row_ap_density) as HighsInt;
        debug_assert!(check_frequency > 0);
        let check_exact_dual_objective_value = self.num_exact_objective_bound_call_ % check_frequency == 0;
        self.num_exact_objective_bound_call_ += 1;
        if !check_exact_dual_objective_value {
            return false;
        }
        let mut reached_exact_objective_bound = false;
        let perturbed_dual_objective_value = ekk.info_.updated_dual_objective_value;
        let perturbed_value_residual = perturbed_dual_objective_value - self.objective_bound_;
        let mut dual_col = HVector::default();
        let mut dual_row = HVector::default();
        let exact_dual_objective_value = self.compute_exact_dual_objective_value(ekk, &mut dual_col, &mut dual_row);
        let exact_value_residual = exact_dual_objective_value - self.objective_bound_;
        let action;
        if exact_dual_objective_value > self.objective_bound_ {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kDetailed,
                &format!(
                    "HEkkDual::solvePhase2: {:>12} = Objective > ObjectiveUB = {:>12}\n",
                    c_format_g(ekk.info_.updated_dual_objective_value, 6),
                    c_format_g(self.objective_bound_, 6)
                ),
            );
            action = "Have DualUB bailout";
            if ekk.info_.costs_perturbed || ekk.info_.costs_shifted {
                ekk.initialise_cost(SimplexAlgorithm::kDual, kSolvePhase2, false);
            }
            let nc = self.solver_num_col as usize;
            for i in 0..nc {
                ekk.info_.workDual_[i] = ekk.info_.workCost_[i] - dual_row.array[i];
            }
            for i in nc..self.solver_num_tot as usize {
                ekk.info_.workDual_[i] = -dual_col.array[i - nc];
            }
            self.force_phase2 = false;
            let mut dual_infeas_count = self.dualInfeasCount;
            self.correct_dual_infeasibilities(ekk, &mut dual_infeas_count);
            self.dualInfeasCount = dual_infeas_count;
            debug_assert!(!ekk.info_.costs_shifted);
            reached_exact_objective_bound = true;
            ekk.model_status_ = HighsModelStatus::kObjectiveBound;
        } else {
            action = "No   DualUB bailout";
        }
        highs_log_dev(
            &ekk.options().log_options,
            HighsLogType::kInfo,
            &format!(
                "{} on iteration {}: Density {:>11}; Frequency {}: Residual(Perturbed = {}; Exact = {})\n",
                action,
                ekk.iteration_count_,
                c_format_g(use_row_ap_density, 4),
                check_frequency,
                c_format_g(perturbed_value_residual, 6),
                c_format_g(exact_value_residual, 6)
            ),
        );
        reached_exact_objective_bound
    }

    pub fn compute_exact_dual_objective_value(&mut self, ekk: &mut HEkk, dual_col: &mut HVector, dual_row: &mut HVector) -> f64 {
        let lp = &ekk.lp_;
        let sense: f64 = if lp.sense_ == ObjSense::kMinimize { 1.0 } else { -1.0 };
        dual_col.setup(lp.num_row_);
        dual_col.clear();
        for i_row in 0..lp.num_row_ as usize {
            let i_var = ekk.basis_.basicIndex_[i_row];
            if i_var < lp.num_col_ {
                let value = sense * lp.col_cost_[i_var as usize];
                if value != 0.0 {
                    dual_col.array[i_row] = value;
                    let c = dual_col.count as usize;
                    dual_col.index[c] = i_row as HighsInt;
                    dual_col.count += 1;
                }
            }
        }
        let num_tot = lp.num_col_ + lp.num_row_;
        dual_row.setup(lp.num_col_);
        dual_row.clear();
        if dual_col.count != 0 {
            let quad_precision = false;
            let expected_density = 1.0;
            ekk.nla().btran(dual_col, expected_density, None);
            lp.a_matrix_.price_by_column(quad_precision, dual_row, dual_col, kDebugReportOff);
        }
        ekk.compute_simplex_dual_infeasible();
        let lp = &ekk.lp_;
        let info = &ekk.info_;
        if info.num_dual_infeasibilities > 0 {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "When computing exact dual objective, the unperturbed costs yield num / max / sum dual infeasibilities = {} / {} / {}\n",
                    info.num_dual_infeasibilities,
                    c_format_g(info.max_dual_infeasibility, 6),
                    c_format_g(info.sum_dual_infeasibilities, 6)
                ),
            );
        }
        let mut dual_objective = HighsCDouble::from(sense * lp.offset_);
        let mut norm_dual = 0.0;
        let mut norm_delta_dual = 0.0;
        for i_col in 0..lp.num_col_ as usize {
            if ekk.basis_.nonbasicFlag_[i_col] == 0 {
                continue;
            }
            let exact_dual = sense * lp.col_cost_[i_col] - dual_row.array[i_col];
            let active_value = if exact_dual > ekk.options().small_matrix_value {
                lp.col_lower_[i_col]
            } else if exact_dual < -ekk.options().small_matrix_value {
                lp.col_upper_[i_col]
            } else {
                info.workValue_[i_col]
            };
            if highs_is_infinity(active_value.abs()) {
                return -kHighsInf;
            }
            let residual = (exact_dual - info.workDual_[i_col]).abs();
            norm_dual += exact_dual.abs();
            norm_delta_dual += residual;
            if residual > 1e10 {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Col {:>4}: ExactDual = {:>11}; WorkDual = {:>11}; Residual = {:>11}\n",
                        i_col,
                        c_format_g(exact_dual, 4),
                        c_format_g(info.workDual_[i_col], 4),
                        c_format_g(residual, 4)
                    ),
                );
            }
            dual_objective += active_value * exact_dual;
        }
        for i_var in lp.num_col_..num_tot {
            let iv = i_var as usize;
            if ekk.basis_.nonbasicFlag_[iv] == 0 {
                continue;
            }
            let i_row = (i_var - lp.num_col_) as usize;
            let exact_dual = dual_col.array[i_row];
            let active_value = if exact_dual > ekk.options().small_matrix_value {
                lp.row_lower_[i_row]
            } else if exact_dual < -ekk.options().small_matrix_value {
                lp.row_upper_[i_row]
            } else {
                -info.workValue_[iv]
            };
            if highs_is_infinity(active_value.abs()) {
                return -kHighsInf;
            }
            let residual = (exact_dual + info.workDual_[iv]).abs();
            norm_dual += exact_dual.abs();
            norm_delta_dual += residual;
            if residual > 1e10 {
                highs_log_dev(
                    &ekk.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Row {:>4}: ExactDual = {:>11}; WorkDual = {:>11}; Residual = {:>11}\n",
                        i_row,
                        c_format_g(exact_dual, 4),
                        c_format_g(info.workDual_[iv], 4),
                        c_format_g(residual, 4)
                    ),
                );
            }
            dual_objective += active_value * exact_dual;
        }
        let relative_delta = norm_delta_dual / f64_max(norm_dual, 1.0);
        if relative_delta > 1e-3 {
            highs_log_dev(
                &ekk.options().log_options,
                HighsLogType::kWarning,
                &format!(
                    "||exact dual vector|| = {}; ||delta dual vector|| = {}: ratio = {}\n",
                    c_format_g(norm_dual, 6),
                    c_format_g(norm_delta_dual, 6),
                    c_format_g(relative_delta, 6)
                ),
            );
        }
        f64::from(dual_objective)
    }

    pub fn debug_dual_simplex(&mut self, ekk: &mut HEkk, message: &str, initialise: bool) -> HighsDebugStatus {
        let return_status = ekk.debug_simplex(message, self.algorithm, self.solve_phase, initialise);
        if return_status == HighsDebugStatus::kLogicalError {
            return return_status;
        }
        if initialise {
            return return_status;
        }
        HighsDebugStatus::kOk
    }

    pub fn is_bad_basis_change(&mut self, ekk: &mut HEkk) -> bool {
        ekk
            .is_bad_basis_change(SimplexAlgorithm::kDual, self.variable_in, self.row_out, self.rebuild_reason)
    }

    pub fn assess_possibly_dual_unbounded(&mut self, ekk: &mut HEkk) {
        debug_assert!(self.rebuild_reason == kRebuildReasonPossiblyDualUnbounded);
        if self.solve_phase != kSolvePhase2 {
            return;
        }
        if !ekk.status_.has_fresh_rebuild {
            return;
        }
        let proof_of_infeasibility = self.proof_of_primal_infeasibility(ekk);
        if proof_of_infeasibility {
            self.solve_phase = kSolvePhaseExit;
            self.save_dual_ray(ekk);
            debug_assert!(ekk.model_status_ == HighsModelStatus::kNotset);
            ekk.model_status_ = HighsModelStatus::kInfeasible;
        } else {
            ekk.add_bad_basis_change(
                self.row_out,
                self.variable_out,
                self.variable_in,
                BadBasisChangeReason::kFailedInfeasibilityProof,
                true,
            );
            self.rebuild_reason = kRebuildReasonNo;
        }
    }
}
