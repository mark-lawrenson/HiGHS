//! Port of `mip/HighsMipSolverData.h` and `mip/HighsMipSolverData.cpp`.
//!
//! The C++ `std::deque`s of LP relaxations, cut pools, conflict pools,
//! domains, pseudocosts and workers are `Vec<Box<_>>`: other objects keep
//! pointers into them (a domain's propagation objects into the pools, a
//! worker into all of them), so an element must not move when one is added.
use crate::lp_data::h_const::{kHighsInf, HighsModelStatus, HighsPresolveStatus};
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_callback::ExternalMipSolutionQueryOrigin;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status as LpStatus};
use crate::mip::highs_mip_solver::{HighsMipSolver, MipViolation};
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::mip::highs_objective_function::HighsObjectiveFunction;
use crate::mip::highs_primal_heuristics::HighsPrimalHeuristics;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::mip::highs_separation::HighsSeparation;
use crate::parallel::highs_parallel::TaskGroup;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::presolve::highs_symmetry::{HighsSymmetries, HighsSymmetryDetection, StabilizerOrbits};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use std::sync::Arc;
use crate::util::highs_utils::highs_sparse_transpose;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsPrimaDualIntegral {
    pub value: f64,
    pub prev_lb: f64,
    pub prev_ub: f64,
    pub prev_gap: f64,
    pub prev_time: f64,
}

impl HighsPrimaDualIntegral {
    pub fn initialise(&mut self) {
        self.value = -kHighsInf;
    }
}

/// `enum MipSolutionSource : int`.
pub type MipSolutionSource = i32;
pub const kSolutionSourceNone: i32 = -1;
pub const kSolutionSourceMin: i32 = kSolutionSourceNone;
pub const kSolutionSourceBranching: i32 = 0; // B
pub const kSolutionSourceCentralRounding: i32 = 1; // C
pub const kSolutionSourceFeasibilityPump: i32 = 2; // F
pub const kSolutionSourceHeuristic: i32 = 3; // H
pub const kSolutionSourceShifting: i32 = 4; // I
pub const kSolutionSourceFeasibilityJump: i32 = 5; // J
pub const kSolutionSourceSubMip: i32 = 6; // L
pub const kSolutionSourceEmptyMip: i32 = 7; // P
pub const kSolutionSourceRandomizedRounding: i32 = 8; // R
pub const kSolutionSourceSolveLp: i32 = 9; // S
pub const kSolutionSourceEvaluateNode: i32 = 10; // T
pub const kSolutionSourceUnbounded: i32 = 11; // U
pub const kSolutionSourceUserSolution: i32 = 12; // X
pub const kSolutionSourceHighsSolution: i32 = 13; // Y
pub const kSolutionSourceZiRound: i32 = 14; // Z
pub const kSolutionSourceTrivialL: i32 = 15; // l
pub const kSolutionSourceTrivialP: i32 = 16; // p
pub const kSolutionSourceTrivialU: i32 = 17; // u
pub const kSolutionSourceTrivialZ: i32 = 18; // z
pub const kSolutionSourceCleanup: i32 = 19;
pub const kSolutionSourceCount: i32 = 20;

/// `HighsMipSolverData::SymmetryDetectionData`.
#[derive(Default)]
pub struct SymmetryDetectionData {
    pub sym_detection: HighsSymmetryDetection,
    pub symmetries: HighsSymmetries,
    pub detection_time: f64,
}

pub struct HighsMipSolverData {
    // SAFETY: the solver owns this data (`mipdata_`) and does not move while
    // it is set.
    pub mipsolver: *mut HighsMipSolver,

    pub lps: Vec<Box<HighsLpRelaxation>>,
    pub cutpools: Vec<Box<HighsCutPool>>,
    pub conflictpools: Vec<Box<HighsConflictPool>>,
    pub domains: Vec<Box<HighsDomain>>,
    pub pseudocosts: Vec<Box<HighsPseudocost>>,
    pub workers: Vec<Box<HighsMipWorker>>,
    pub parallel_lock: bool,
    pub worker_lp_iterations_stop: AtomicI64,
    // Set when the search finds a node whose integer columns are all fixed
    // and whose LP is unbounded at a feasible point: the MIP is unbounded
    pub unbounded_node_found: AtomicBool,

    pub heuristics: HighsPrimalHeuristics,
    pub cliquetable: HighsCliqueTable,
    pub implications: HighsImplications,
    pub redcostfixing: HighsRedcostFixing,
    pub objective_function: HighsObjectiveFunction,
    pub post_solve_stack: HighsPostsolveStack,
    pub presolve_status: HighsPresolveStatus,
    pub presolved_model: HighsLp,
    pub cliques_extracted: bool,
    pub row_matrix_set: bool,
    pub analytic_center_computed: bool,
    pub analytic_center_status: HighsModelStatus,
    pub detect_symmetries: bool,
    pub num_restarts: HighsInt,
    pub num_restarts_root: HighsInt,
    pub num_clique_entries_after_presolve: HighsInt,
    pub num_clique_entries_after_first_presolve: HighsInt,

    pub ar_start_: Vec<HighsInt>,
    pub ar_index_: Vec<HighsInt>,
    pub ar_value_: Vec<f64>,
    pub max_abs_row_coef: Vec<f64>,
    pub rowintegral: Vec<u8>,
    pub uplocks: Vec<HighsInt>,
    pub downlocks: Vec<HighsInt>,
    pub integer_cols: Vec<HighsInt>,
    pub implint_cols: Vec<HighsInt>,
    pub integral_cols: Vec<HighsInt>,
    pub continuous_cols: Vec<HighsInt>,

    pub symmetries: HighsSymmetries,
    pub global_orbits: Option<Arc<StabilizerOrbits>>,

    pub feastol: f64,
    pub epsilon: f64,
    pub heuristic_effort: f64,
    pub dispfreq: i64,
    pub analytic_center: Vec<f64>,
    pub firstlpsol: Vec<f64>,
    pub rootlpsol: Vec<f64>,
    pub firstlpsolobj: f64,
    pub firstrootbasis: HighsBasis,
    pub rootlpsolobj: f64,
    pub numintegercols: HighsInt,
    pub max_tree_size_log2: HighsInt,

    pub pruned_treeweight: HighsCDouble,
    pub avgrootlpiters: f64,
    pub disptime: f64,
    pub last_disptime: f64,
    pub firstrootlpiters: i64,
    pub num_nodes: i64,
    pub num_leaves: i64,
    pub num_leaves_before_run: i64,
    pub num_nodes_before_run: i64,
    pub total_repair_lp: i64,
    pub total_repair_lp_feasible: i64,
    pub total_repair_lp_iterations: i64,
    pub total_lp_iterations: i64,
    pub heuristic_lp_iterations: i64,
    pub sepa_lp_iterations: i64,
    pub sb_lp_iterations: i64,
    pub total_lp_iterations_before_run: i64,
    pub heuristic_lp_iterations_before_run: i64,
    pub sepa_lp_iterations_before_run: i64,
    pub sb_lp_iterations_before_run: i64,
    pub num_disp_lines: i64,

    pub num_improving_sols: HighsInt,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub upper_limit: f64,
    pub optimality_limit: f64,
    pub incumbent: Vec<f64>,

    pub nodequeue: HighsNodeQueue,

    pub primal_dual_integral: HighsPrimaDualIntegral,

    pub debug_solution: HighsDebugSol,
}

impl HighsMipSolverData {
    /// `HighsMipSolverData(HighsMipSolver& mipsolver)`: boxed, because the
    /// domains and pools it creates point back at it.
    pub fn new(mipsolver: *mut HighsMipSolver) -> Box<Self> {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*mipsolver };
        let mut d = Box::new(HighsMipSolverData {
            mipsolver,
            lps: Vec::new(),
            cutpools: Vec::new(),
            conflictpools: Vec::new(),
            domains: Vec::new(),
            pseudocosts: vec![Box::new(HighsPseudocost::default())],
            workers: Vec::new(),
            parallel_lock: false,
            worker_lp_iterations_stop: AtomicI64::new(0),
            unbounded_node_found: AtomicBool::new(false),
            heuristics: HighsPrimalHeuristics::new(ms),
            cliquetable: HighsCliqueTable::new(ms.num_col()),
            implications: HighsImplications::new(ms),
            redcostfixing: HighsRedcostFixing::default(),
            objective_function: HighsObjectiveFunction::new(ms),
            post_solve_stack: HighsPostsolveStack::default(),
            presolve_status: HighsPresolveStatus::kNotSet,
            presolved_model: HighsLp::default(),
            cliques_extracted: false,
            row_matrix_set: false,
            analytic_center_computed: false,
            analytic_center_status: HighsModelStatus::kNotset,
            detect_symmetries: false,
            num_restarts: 0,
            num_restarts_root: 0,
            num_clique_entries_after_presolve: 0,
            num_clique_entries_after_first_presolve: 0,
            ar_start_: Vec::new(),
            ar_index_: Vec::new(),
            ar_value_: Vec::new(),
            max_abs_row_coef: Vec::new(),
            rowintegral: Vec::new(),
            uplocks: Vec::new(),
            downlocks: Vec::new(),
            integer_cols: Vec::new(),
            implint_cols: Vec::new(),
            integral_cols: Vec::new(),
            continuous_cols: Vec::new(),
            symmetries: HighsSymmetries::default(),
            global_orbits: None,
            feastol: 0.0,
            epsilon: 0.0,
            heuristic_effort: 0.0,
            dispfreq: 0,
            analytic_center: Vec::new(),
            firstlpsol: Vec::new(),
            rootlpsol: Vec::new(),
            firstlpsolobj: -kHighsInf,
            firstrootbasis: HighsBasis::default(),
            rootlpsolobj: -kHighsInf,
            numintegercols: 0,
            max_tree_size_log2: 0,
            pruned_treeweight: HighsCDouble::from(0.0),
            avgrootlpiters: 0.0,
            disptime: 0.0,
            last_disptime: 0.0,
            firstrootlpiters: 0,
            num_nodes: 0,
            num_leaves: 0,
            num_leaves_before_run: 0,
            num_nodes_before_run: 0,
            total_repair_lp: 0,
            total_repair_lp_feasible: 0,
            total_repair_lp_iterations: 0,
            total_lp_iterations: 0,
            heuristic_lp_iterations: 0,
            sepa_lp_iterations: 0,
            sb_lp_iterations: 0,
            total_lp_iterations_before_run: 0,
            heuristic_lp_iterations_before_run: 0,
            sepa_lp_iterations_before_run: 0,
            sb_lp_iterations_before_run: 0,
            num_disp_lines: 0,
            num_improving_sols: 0,
            lower_bound: -kHighsInf,
            upper_bound: kHighsInf,
            upper_limit: kHighsInf,
            optimality_limit: kHighsInf,
            incumbent: Vec::new(),
            nodequeue: HighsNodeQueue::default(),
            primal_dual_integral: HighsPrimaDualIntegral::default(),
            debug_solution: HighsDebugSol::new(),
        });
        d.lps.push(Box::new(HighsLpRelaxation::new(ms)));
        d.domains.push(HighsDomain::new(mipsolver));
        let opts = ms.options();
        d.conflictpools.push(Box::new(HighsConflictPool::new(5 * opts.mip_pool_age_limit, opts.mip_pool_soft_limit)));
        d.cutpools.push(Box::new(HighsCutPool::new(ms.num_col(), opts.mip_pool_age_limit, opts.mip_pool_soft_limit, 0)));
        {
            let dd = &mut *d;
            let cutpool: &mut HighsCutPool = &mut dd.cutpools[0];
            dd.domains[0].add_cutpool(cutpool);
            let conflictpool: &mut HighsConflictPool = &mut dd.conflictpools[0];
            dd.domains[0].add_conflict_pool(conflictpool);
        }
        d.cliquetable.set_allow_parallel(!ms.submip);
        d.worker_lp_iterations_stop.store(i64::MAX, Ordering::Relaxed);
        d.unbounded_node_found.store(false, Ordering::Relaxed);
        d
    }

    #[inline]
    pub fn mipsolver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    pub fn solution_row_feasible(&self, solution: &[f64]) -> bool {
        todo!("HighsMipSolverData::solutionRowFeasible")
    }
    pub fn trivial_heuristics(&mut self) -> HighsModelStatus {
        todo!("HighsMipSolverData::trivialHeuristics")
    }

    pub fn start_analytic_center_computation(&mut self, task_group: &TaskGroup) {
        todo!("HighsMipSolverData::startAnalyticCenterComputation")
    }
    pub fn finish_analytic_center_computation(&mut self, task_group: &TaskGroup) {
        todo!("HighsMipSolverData::finishAnalyticCenterComputation")
    }

    pub fn start_symmetry_detection(&mut self, task_group: &TaskGroup, sym_data: &mut Option<Box<SymmetryDetectionData>>) {
        todo!("HighsMipSolverData::startSymmetryDetection")
    }
    pub fn finish_symmetry_detection(&mut self, task_group: &TaskGroup, sym_data: &mut Option<Box<SymmetryDetectionData>>) {
        todo!("HighsMipSolverData::finishSymmetryDetection")
    }

    /// `updatePrimalDualIntegral(..., check_bound_change = true, check_prev_data = true)`.
    pub fn update_primal_dual_integral(
        &mut self,
        from_lower_bound: f64,
        to_lower_bound: f64,
        from_upper_bound: f64,
        to_upper_bound: f64,
        check_bound_change: bool,
        check_prev_data: bool,
    ) {
        todo!("HighsMipSolverData::updatePrimalDualIntegral")
    }
    pub fn limits_to_gap(&self, use_lower_bound: f64, use_upper_bound: f64, lb: &mut f64, ub: &mut f64) -> f64 {
        todo!("HighsMipSolverData::limitsToGap")
    }

    pub fn compute_new_upper_limit(&self, upper_bound: f64, mip_abs_gap: f64, mip_rel_gap: f64) -> f64 {
        todo!("HighsMipSolverData::computeNewUpperLimit")
    }
    pub fn more_heuristics_allowed(&self) -> bool {
        todo!("HighsMipSolverData::moreHeuristicsAllowed")
    }
    pub fn remove_fixed_indices(&mut self) {
        todo!("HighsMipSolverData::removeFixedIndices")
    }
    pub fn init(&mut self) {
        todo!("HighsMipSolverData::init")
    }
    pub fn basis_transfer(&mut self) {
        todo!("HighsMipSolverData::basisTransfer")
    }
    pub fn check_obj_integrality(&mut self) {
        todo!("HighsMipSolverData::checkObjIntegrality")
    }
    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        todo!("HighsMipSolverData::runMipPresolve")
    }
    pub fn setup_domain_propagation(&mut self) {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        let model = ms.model();
        highs_sparse_transpose(
            model.num_row_,
            model.num_col_,
            &model.a_matrix_.start_,
            &model.a_matrix_.index_,
            &model.a_matrix_.value_,
            &mut self.ar_start_,
            &mut self.ar_index_,
            &mut self.ar_value_,
        );

        *self.pseudocosts[0] = *crate::mip::highs_mip_solver::new_pseudocost(ms);

        // compute the maximal absolute coefficients to filter propagation
        let nrow = ms.num_row();
        self.max_abs_row_coef.resize(nrow as usize, 0.0);
        for i in 0..nrow as usize {
            let mut maxabsval = 0.0f64;

            let start = self.ar_start_[i];
            let end = self.ar_start_[i + 1];
            for j in start..end {
                let a = self.ar_value_[j as usize].abs();
                if maxabsval < a {
                    maxabsval = a;
                }
            }

            self.max_abs_row_coef[i] = maxabsval;
        }

        let fresh = HighsDomain::new(self.mipsolver);
        self.domains[0].assign_from(&fresh);
        self.domains[0].compute_row_activities();
    }
    pub fn save_report_mip_solution(&mut self, new_upper_limit: f64) {
        todo!("HighsMipSolverData::saveReportMipSolution")
    }
    /// `checkAddSolution(from_cleanup_solve = false)`.
    pub fn check_add_solution(&mut self, from_cleanup_solve: bool) {
        todo!("HighsMipSolverData::checkAddSolution")
    }
    pub fn run_setup(&mut self) {
        todo!("HighsMipSolverData::runSetup")
    }
    pub fn feasible_in_original_space(
        &mut self,
        reduced_col_value: &[f64],
        transformed_solobj: &mut f64,
        original_space_solution: &mut HighsSolution,
        mipsolver_objective_value: &mut f64,
        violation: &mut MipViolation,
    ) -> bool {
        todo!("HighsMipSolverData::feasibleInOriginalSpace")
    }
    /// `transformNewIntegerFeasibleSolution(sol, possibly_store_as_new_incumbent = true)`.
    pub fn transform_new_integer_feasible_solution(&mut self, sol: &[f64], possibly_store_as_new_incumbent: bool) -> f64 {
        todo!("HighsMipSolverData::transformNewIntegerFeasibleSolution")
    }
    pub fn percentage_inactive_integers(&self) -> f64 {
        todo!("HighsMipSolverData::percentageInactiveIntegers")
    }
    pub fn perform_restart(&mut self) {
        todo!("HighsMipSolverData::performRestart")
    }
    pub fn check_solution(&self, solution: &[f64]) -> bool {
        todo!("HighsMipSolverData::checkSolution")
    }
    pub fn get_infeasible_rows(&self, solution: &[f64]) -> Vec<(HighsInt, HighsInt, f64)> {
        todo!("HighsMipSolverData::getInfeasibleRows")
    }
    /// `trySolution(solution, solution_source = kSolutionSourceNone)`.
    pub fn try_solution(&mut self, solution: &[f64], solution_source: i32) -> bool {
        todo!("HighsMipSolverData::trySolution")
    }
    pub fn root_separation_round(&mut self, worker: &mut HighsMipWorker, sepa: &mut HighsSeparation, ncuts: &mut HighsInt, status: &mut LpStatus) -> bool {
        todo!("HighsMipSolverData::rootSeparationRound")
    }
    pub fn evaluate_root_lp(&mut self, worker: &mut HighsMipWorker) -> LpStatus {
        todo!("HighsMipSolverData::evaluateRootLp")
    }
    pub fn evaluate_root_node(&mut self, worker: &mut HighsMipWorker) {
        todo!("HighsMipSolverData::evaluateRootNode")
    }

    /// `addIncumbent(sol, solobj, solution_source, print_display_line = true, is_user_solution = false)`.
    pub fn add_incumbent(&mut self, sol: &[f64], solobj: f64, solution_source: i32, print_display_line: bool, is_user_solution: bool) -> bool {
        todo!("HighsMipSolverData::addIncumbent")
    }

    pub fn get_solution(&self) -> &Vec<f64> {
        todo!("HighsMipSolverData::getSolution")
    }

    /// `solutionSourceToString(solution_source, code = true)`.
    pub fn solution_source_to_string(&self, solution_source: i32, code: bool) -> String {
        todo!("HighsMipSolverData::solutionSourceToString")
    }
    pub fn print_solution_source_key(&self) {
        todo!("HighsMipSolverData::printSolutionSourceKey")
    }
    /// `printDisplayLine(solution_source = kSolutionSourceNone)`.
    pub fn print_display_line(&mut self, solution_source: i32) {
        todo!("HighsMipSolverData::printDisplayLine")
    }

    /// `getRow(row, rowlen, rowinds, rowvals)`: the indices and values.
    pub fn get_row(&self, row: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.ar_start_[row as usize] as usize;
        let end = self.ar_start_[row as usize + 1] as usize;
        (&self.ar_index_[start..end], &self.ar_value_[start..end])
    }

    /// `checkLimits(nodeOffset = 0)`.
    pub fn check_limits(&self, node_offset: i64) -> bool {
        todo!("HighsMipSolverData::checkLimits")
    }
    pub fn limits_to_bounds(&self, dual_bound: &mut f64, primal_bound: &mut f64, mip_rel_gap: &mut f64) {
        todo!("HighsMipSolverData::limitsToBounds")
    }
    /// `updateLowerBound(new_lower_bound, check_bound_change = true, check_prev_data = true)`.
    pub fn update_lower_bound(&mut self, new_lower_bound: f64, check_bound_change: bool, check_prev_data: bool) {
        todo!("HighsMipSolverData::updateLowerBound")
    }
    pub fn set_callback_data_out(&self, mipsolver_objective_value: f64) {
        todo!("HighsMipSolverData::setCallbackDataOut")
    }
    /// `interruptFromCallbackWithData(callback_type, mipsolver_objective_value, message = "")`.
    pub fn interrupt_from_callback_with_data(&self, callback_type: i32, mipsolver_objective_value: f64, message: &str) -> bool {
        todo!("HighsMipSolverData::interruptFromCallbackWithData")
    }
    pub fn query_external_solution(&mut self, mipsolver_objective_value: f64, external_solution_query_origin: ExternalMipSolutionQueryOrigin) {
        todo!("HighsMipSolverData::queryExternalSolution")
    }

    pub fn terminator_concurrency(&self) -> HighsInt {
        todo!("HighsMipSolverData::terminatorConcurrency")
    }
    pub fn terminator_active(&self) -> bool {
        self.terminator_concurrency() > 0
    }
    pub fn terminator_my_instance(&self) -> HighsInt {
        todo!("HighsMipSolverData::terminatorMyInstance")
    }
    pub fn terminator_terminate(&mut self) {
        todo!("HighsMipSolverData::terminatorTerminate")
    }
    pub fn terminator_terminated(&self) -> bool {
        todo!("HighsMipSolverData::terminatorTerminated")
    }
    pub fn terminator_report(&self) {
        todo!("HighsMipSolverData::terminatorReport")
    }

    pub fn parallel_lock_active(&self) -> bool {
        self.parallel_lock && self.has_multiple_workers()
    }

    pub fn update_worker_early_termination(&self, worker: &mut HighsMipWorker) {
        let candidate = worker.search().lpiterations;
        // fetch_min is the C++ compare_exchange loop: store the smaller value
        self.worker_lp_iterations_stop.fetch_min(candidate, Ordering::Relaxed);
        worker.early_termination = true;
    }

    pub fn has_multiple_workers(&self) -> bool {
        self.workers.len() > 1
    }

    pub fn get_domain(&self) -> &HighsDomain {
        &self.domains[0]
    }
    pub fn get_domain_mut(&mut self) -> &mut HighsDomain {
        &mut self.domains[0]
    }
    pub fn get_conflict_pool(&self) -> &HighsConflictPool {
        &self.conflictpools[0]
    }
    pub fn get_conflict_pool_mut(&mut self) -> &mut HighsConflictPool {
        &mut self.conflictpools[0]
    }
    pub fn get_cut_pool(&self) -> &HighsCutPool {
        &self.cutpools[0]
    }
    pub fn get_cut_pool_mut(&mut self) -> &mut HighsCutPool {
        &mut self.cutpools[0]
    }
    pub fn get_lp(&self) -> &HighsLpRelaxation {
        &self.lps[0]
    }
    pub fn get_lp_mut(&mut self) -> &mut HighsLpRelaxation {
        &mut self.lps[0]
    }
    pub fn get_pseudo_cost(&self) -> &HighsPseudocost {
        &self.pseudocosts[0]
    }
    pub fn get_pseudo_cost_mut(&mut self) -> &mut HighsPseudocost {
        &mut self.pseudocosts[0]
    }

    pub fn report_original_presolved_col(&mut self, original_col: HighsInt, presolved_solution: &[f64]) {
        todo!("HighsMipSolverData::reportOriginalPresolvedCol")
    }
}
