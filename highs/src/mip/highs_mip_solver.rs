//! Port of `mip/HighsMipSolver.h` and `mip/HighsMipSolver.cpp`.
use crate::io::highs_io::HighsLogOptions;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::lp_data::h_const::{HighsModelStatus, HighsPresolveStatus, HighsVarType, kHighsInf, kHighsOffString, kNoThreadInstance};
use crate::lp_data::h_struct::{HighsBasis, HighsObjectiveSolution, HighsProfiling};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_clique_table::{CliqueUpdates, HighsCliqueTable};
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_mip_solver_data::{HeuristicBudget, HighsMipSolverData};
use crate::mip::highs_pseudocost::HighsPseudocostInitialization;
use crate::parallel::highs_parallel::{self, TaskGroup};
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_timer::HighsTimer;
use crate::io::highs_io::{c_format_g, highs_gap_to_string, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::{kChooseRecord,
    kCallbackMipGetCutPool, kMipRecord, kPostsolveTime, kPresolveTime, kSolveTime, kSubMipRecord, HighsLogType,
    ObjSense,
};
use crate::lp_data::highs_lp_utils::{assess_lp_primal_solution, calculate_row_values_quad};
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::mip::highs_mip_solver_data::kSolutionSourceCleanup;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::fractionality;
use crate::lp_data::h_const::{kHighsIInf, HighsBasisStatus};
use crate::lp_data::highs_callback::{kExternalMipSolutionQueryOriginAfterSetup, kExternalMipSolutionQueryOriginBeforeDive};
use crate::lp_data::highs_solution::is_basis_consistent;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::HighsBoundType;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status as LpStatus};
use crate::mip::highs_mip_solver_data::kSolutionSourceNone;
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker};
use crate::mip::highs_primal_heuristics::HighsPrimalHeuristics;
use crate::mip::highs_separation::{RoundSolver, SeparationRound};
use crate::mip::highs_search::{HighsSearch, NodeResult};
use crate::mip::mip_timer::*;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_integers::HighsIntegers;
use std::cell::{Cell, RefCell, RefMut};
use std::sync::{Arc, OnceLock, RwLock};

pub type TerminationRecord = Arc<[OnceLock<HighsModelStatus>]>;

#[derive(Clone, Debug)]
pub struct HighsTerminator {
    pub(super) my_instance: HighsInt,
    record: TerminationRecord,
}

impl Default for HighsTerminator {
    fn default() -> Self {
        Self { my_instance: kNoThreadInstance, record: Arc::default() }
    }
}

impl HighsTerminator {
    pub fn my_instance(&self) -> HighsInt {
        self.my_instance
    }
    pub fn concurrency(&self) -> HighsInt {
        self.record.len() as HighsInt
    }
    pub fn terminate(&self) {
        self.record[self.my_instance as usize].get_or_init(|| HighsModelStatus::kHighsInterrupt);
    }
    pub fn terminated(&self) -> bool {
        self.termination_status() != HighsModelStatus::kNotset
    }
    pub fn termination_status(&self) -> HighsModelStatus {
        self.record.iter().find_map(OnceLock::get).copied().unwrap_or(HighsModelStatus::kNotset)
    }

    pub(super) fn check(&self, destination: &OnceLock<HighsModelStatus>) -> bool {
        let status = self.termination_status();
        if status != HighsModelStatus::kNotset {
            destination.get_or_init(|| status);
        }
        destination.get().is_some()
    }
    pub fn report(&self, log_options: &HighsLogOptions) {
        highs_log_user(log_options, HighsLogType::kInfo, "\nTerminator:        ");
        for slot in self.record.iter() {
            let status = slot.get().copied().unwrap_or(HighsModelStatus::kNotset);
            highs_log_user(log_options, HighsLogType::kInfo, &format!(" {:20}", status as i32));
        }
        highs_log_user(log_options, HighsLogType::kInfo, "\n");
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MipViolation {
    pub bound_violation: f64,
    pub integrality_violation: f64,
    pub row_violation: f64,
    pub num_bound_violations: HighsInt,
    pub num_integrality_violations: HighsInt,
    pub num_row_violations: HighsInt,
    pub col_of_max_bound_violation: HighsInt,
    pub col_of_max_integrality_violation: HighsInt,
    pub row_of_max_row_violation: HighsInt,
}

impl MipViolation {
    pub fn clear(&mut self) {
        self.bound_violation = 0.0;
        self.integrality_violation = 0.0;
        self.row_violation = 0.0;
        self.num_bound_violations = 0;
        self.num_integrality_violations = 0;
        self.num_row_violations = 0;
        self.col_of_max_bound_violation = -1;
        self.col_of_max_integrality_violation = -1;
        self.row_of_max_row_violation = -1;
    }
    pub fn log(&self, log_options: &HighsLogOptions, objective_value: f64, source: &str) {
        if log_options.log_dev_level > 0 {
            crate::highs_log_dev!(
                log_options,
                HighsLogType::kWarning,
                "{} with objective {} has untransformed violations:\n",
                source,
                c_format_g(objective_value, 6),
            );
            if self.num_bound_violations != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kWarning,
                    "   variable bound   ({}) with max of {} in column {}\n",
                    self.num_bound_violations as i32,
                    c_format_g(self.bound_violation, 4),
                    self.col_of_max_bound_violation as i32,
                );
            }
            if self.num_row_violations != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kWarning,
                    "   constraint bound ({}) with max of {} in row {}\n",
                    self.num_row_violations as i32,
                    c_format_g(self.row_violation, 4),
                    self.row_of_max_row_violation as i32,
                );
            }
            if self.num_integrality_violations != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kWarning,
                    "   integrality      ({}) with max of {} in column {}\n",
                    self.num_integrality_violations as i32,
                    c_format_g(self.integrality_violation, 4),
                    self.col_of_max_integrality_violation as i32,
                );
            }
        } else {
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "{} with objective {} has untransformed violations: variable bound = {}; constraint bound = {}; integrality = {}\n",
                    source,
                    c_format_g(objective_value, 6),
                    c_format_g(self.bound_violation, 4),
                    c_format_g(self.row_violation, 4),
                    c_format_g(self.integrality_violation, 4)
                ),
            );
        }
    }
}
#[derive(Default)]
pub(crate) struct OriginalSolution {
    pub values: Vec<f64>,
    pub objective: f64,
    pub violation: MipViolation,
}

impl OriginalSolution {
    pub(super) fn feasible(&self, tol: f64) -> bool {
        self.objective != kHighsInf && self.violation.bound_violation <= tol
            && self.violation.integrality_violation <= tol && self.violation.row_violation <= tol
    }
}


pub struct HighsMipSolver {
    pub(super) callback: HighsCallback,
    options: HighsOptions,
    model: Box<HighsLp>,
    original: Option<Box<HighsLp>>,
    // Serial limit checks can set status through a shared solver borrow.
    // Parallel jobs have only their own termination records.
    pub modelstatus_: Cell<HighsModelStatus>,
    pub(crate) original_solution: RwLock<OriginalSolution>,
    // The following are only to return data to HiGHS, and are set in
    // HighsMipSolver::cleanupSolve
    pub dual_bound_: f64,
    pub primal_bound_: f64,
    pub gap_: f64,
    pub node_count_: i64,
    pub total_lp_iterations_: i64,
    pub primal_dual_integral_: f64,

    /// `FILE* improving_solution_file_`
    pub improving_solution_file_: Option<std::fs::File>,
    pub(crate) saved_objective_and_solution_: RwLock<Vec<HighsObjectiveSolution>>,

    pub submip: bool,
    pub submip_level: HighsInt,
    pub max_submip_level: HighsInt,
    pub(super) pscostinit: Option<HighsPseudocostInitialization>,

    /// Standalone presolve or a completed solve. Search owns its data locally.
    mipdata: Option<Box<HighsMipSolverData>>,

    pub(super) termination_status_: OnceLock<HighsModelStatus>,
    pub terminator_: HighsTerminator,

    /// `mutable HighsTimer timer_`
    pub timer_: HighsTimer,
    profiling_: Option<RefCell<HighsProfiling>>,
}

impl HighsMipSolver {
    /// `HighsMipSolver(callback, options, lp, solution, submip = false, submip_level = 0)`.
    pub fn new(
        callback: &HighsCallback,
        options: &HighsOptions,
        lp: &HighsLp,
        solution: &HighsSolution,
        submip: bool,
        submip_level: HighsInt,
    ) -> Self {
        let mut timer_ = HighsTimer::default();
        timer_.set_printf_flag(options.output_flag, options.log_to_console);
        let mut s = HighsMipSolver {
            callback: callback.registration(),
            options: options.clone(),
            model: Box::new(lp.clone()),
            original: None,
            modelstatus_: Cell::new(HighsModelStatus::kNotset),
            original_solution: RwLock::new(OriginalSolution { objective: kHighsInf, ..Default::default() }),
            dual_bound_: 0.0,
            primal_bound_: 0.0,
            gap_: 0.0,
            node_count_: 0,
            total_lp_iterations_: 0,
            primal_dual_integral_: 0.0,
            improving_solution_file_: None,
            saved_objective_and_solution_: RwLock::default(),
            submip,
            submip_level,
            max_submip_level: 0,
            pscostinit: None,
            mipdata: None,
            termination_status_: OnceLock::new(),
            terminator_: HighsTerminator::default(),
            timer_,
            profiling_: None,
        };
        debug_assert!(!submip || submip_level > 0);
        if solution.value_valid {
            if cfg!(debug_assertions) {
                // MIP solver doesn't check row residuals, but they should be
                // OK so validate using assert
                let (mut valid, mut integral, mut feasible) = (false, false, false);
                assess_lp_primal_solution(
                    "For debugging: ",
                    options,
                    lp,
                    solution,
                    &mut valid,
                    &mut integral,
                    &mut feasible,
                );
                debug_assert!(valid);
            }
            // Original comment: "Initial solution can be infeasible, but
            // need to set values for violation and objective"
            //
            // The initial solution shouldn't be infeasible in the original
            // space, since it's tested externally, but logging of
            // infeasibility has been added to
            // HighsMipSolverData::checkAddSolution()
            let mut violation = MipViolation::default();
            let mut quad_solution_objective_ = HighsCDouble::from(0.0);
            s.solution_feasible(
                lp,
                &solution.col_value,
                Some(&solution.row_value),
                &mut violation,
                &mut quad_solution_objective_,
            );
            *s.original_solution.get_mut().unwrap() = OriginalSolution {
                values: solution.col_value.clone(), objective: quad_solution_objective_.to_f64(), violation,
            };
        }
        s
    }
    pub(super) fn solution_objective(&self) -> f64 {
        self.original_solution.read().unwrap().objective
    }

    #[inline]
    pub fn options(&self) -> &HighsOptions {
        &self.options
    }

    #[inline]
    pub fn model(&self) -> &HighsLp {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut HighsLp {
        &mut self.model
    }

    #[inline]
    pub fn orig_model(&self) -> &HighsLp {
        self.original.as_deref().unwrap_or(&self.model)
    }

    #[inline]
    pub(super) fn profiling(&self) -> Option<RefMut<'_, HighsProfiling>> {
        self.profiling_.as_ref().map(RefCell::borrow_mut)
    }

    #[inline]
    pub fn mipdata(&self) -> &HighsMipSolverData {
        self.mipdata.as_deref().expect("initialized MIP data")
    }

    #[inline]
    pub fn mipdata_mut(&mut self) -> &mut HighsMipSolverData {
        self.model_and_data_mut().1
    }

    pub(crate) fn model_and_data_mut(&mut self) -> (&mut HighsLp, &mut HighsMipSolverData) {
        (&mut self.model, self.mipdata.as_deref_mut().expect("initialized MIP data"))
    }

    pub fn set_mipdata(&mut self, mipdata: Option<Box<HighsMipSolverData>>) {
        self.mipdata = mipdata;
    }

    pub fn run(&mut self) {
        self.run_with_start(None, None, None);
    }

    pub(super) fn run_with_start(
        &mut self,
        basis: Option<&HighsBasis>,
        cliques: Option<&HighsCliqueTable>,
        implications: Option<&HighsImplications>,
    ) {
        self.mipdata = None;
        self.modelstatus_.set(HighsModelStatus::kNotset);
        self.max_submip_level = std::cmp::max(self.submip_level, self.max_submip_level);
        // Start the timer local to HighsMipSolver - independent of the
        // timer passed from Highs as a pointer that's used in
        // HighsProfiling
        self.timer_.start(0);
        self.improving_solution_file_ = None;
        if !self.submip && !self.options().mip_improving_solution_file.is_empty() {
            self.improving_solution_file_ = std::fs::File::create(&self.options().mip_improving_solution_file).ok();
        }

        let mut data = HighsMipSolverData::new(self);
        // The solve time clock shouldn't be running on entry
        debug_assert!(!self.profiling().unwrap().running(kSolveTime as HighsInt, kChooseRecord as HighsInt));
        self.profiling().unwrap().start(kPresolveTime as HighsInt, false);
        self.profiling().unwrap().start(kMipClockInit as HighsInt, false);
        data.init_with_tables(self, cliques, implications);
        self.profiling().unwrap().stop(kMipClockInit as HighsInt);
        self.profiling().unwrap().start(kMipClockRunPresolve as HighsInt, false);
        self.presolve_with_data(Some(&mut data), self.options().presolve_reduction_limit);
        self.profiling().unwrap().stop(kMipClockRunPresolve as HighsInt);
        self.profiling().unwrap().stop(kPresolveTime as HighsInt);
        self.search(&mut data, basis);
        self.cleanup_solve(&mut data);
        self.mipdata = Some(data);
    }

    fn search(&mut self, md: &mut HighsMipSolverData, basis: Option<&HighsBasis>) {
        let options = &self.options;
        let log = &options.log_options;
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - completed presolve\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        if self.modelstatus_.get() == HighsModelStatus::kNotset {
            // Time limit has been reached (in presolve)
            let ps = md.presolve_status;
            if ps == HighsPresolveStatus::kTimeout {
                self.modelstatus_.set(HighsModelStatus::kTimeLimit);
            } else if ps == HighsPresolveStatus::kOutOfMemory
                || ps == HighsPresolveStatus::kException
                || ps == HighsPresolveStatus::kMatrixValueError
            {
                // Handle failures in presolve
                if ps == HighsPresolveStatus::kOutOfMemory {
                    self.modelstatus_.set(HighsModelStatus::kMemoryLimit);
                } else {
                    self.modelstatus_.set(HighsModelStatus::kPresolveError);
                }
            }
        }
        if self.modelstatus_.get() != HighsModelStatus::kNotset {
            let mut presolve_status = self.modelstatus_.get();
            if presolve_status == HighsModelStatus::kInfeasible
                && self.original_solution.read().unwrap().feasible(options.mip_feasibility_tolerance)
            {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                presolve_status = HighsModelStatus::kOptimal;
            }
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("Presolve: {}\n", util_model_status_to_string(presolve_status)),
            );
            if self.modelstatus_.get() == HighsModelStatus::kOptimal {
                // Model has been reduced to empty in presolve, so optimality
                // has been deduced
                md.progress.lower_bound = 0.0;
                md.progress.upper_bound = 0.0;
                let mut solution_objective = md.progress.transform_new_integer_feasible_solution(self, &[], true);
                if solution_objective == kHighsInf {
                    // Solution is not feasible (due to an error in presolve)
                    // so don't return a model status of
                    // HighsModelStatus::kOptimal!
                    self.modelstatus_.set(HighsModelStatus::kSolveError);
                } else {
                    // Set solution_objective = -kHighsInf, which ensures
                    // that the incumbent is viewed as an improving solution
                    // in saveReportMipSolution
                    solution_objective = -kHighsInf;
                }
                // Pass solution_objective as new_upper_limit
                md.progress.save_report_mip_solution(self, solution_objective);
            }
            return;
        }

        self.profiling().unwrap().start(kSolveTime as HighsInt, false);
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - starting  setup\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        self.profiling().unwrap().start(kMipClockRunSetup as HighsInt, false);
        md.run_setup(self, basis);
        self.profiling().unwrap().stop(kMipClockRunSetup as HighsInt);
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                &self.options.log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - completed setup\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        if md.get_domain().infeasible() {
            return;
        }
        // Initialise master worker.
        {
            let worker = HighsMipWorker::new(self, md.get_domain(), &md.progress, md.propagation());
            md.workers.push(worker);
        }

        'restart: loop {
            if self.modelstatus_.get() == HighsModelStatus::kNotset {
                let options = &self.options;
                let log = &options.log_options;
                // Check limits have not been reached before evaluating root
                // node
                if md.check_limits(self, 0) {
                    return;
                }
                // Possibly query existence of an external solution
                if !self.submip {
                    md.query_external_solution(self, kExternalMipSolutionQueryOriginAfterSetup);
                }

                // Apply the trivial heuristics
                self.profiling().unwrap().start(kMipClockTrivialHeuristics as HighsInt, false);
                let returned_model_status = md.trivial_heuristics(self);
                self.profiling().unwrap().stop(kMipClockTrivialHeuristics as HighsInt);
                if self.modelstatus_.get() == HighsModelStatus::kNotset
                    && returned_model_status == HighsModelStatus::kInfeasible
                {
                    // trivialHeuristics can spot trivial infeasibility, so
                    // act on it
                    self.modelstatus_.set(returned_model_status);
                    return;
                }
                // Apply the feasibility jump heuristic (if enabled)
                if options.mip_heuristic_run_feasibility_jump {
                    self.profiling().unwrap().start(kMipClockFeasibilityJump as HighsInt, false);
                    let returned_model_status = md.feasibility_jump(self);
                    self.profiling().unwrap().stop(kMipClockFeasibilityJump as HighsInt);
                    if self.modelstatus_.get() == HighsModelStatus::kNotset
                        && returned_model_status == HighsModelStatus::kInfeasible
                    {
                        // feasibilityJump can spot trivial infeasibility, so
                        // act on it
                        self.modelstatus_.set(returned_model_status);
                        return;
                    }
                }
                // End of pre-root-node heuristics
                if self.profiling().unwrap().mip_ && !self.submip {
                    highs_log_user(
                        log,
                        HighsLogType::kInfo,
                        &format!(
                            "MIP-Timing: {:>11} - starting evaluate root node\n",
                            c_format_g(self.timer_.read(0), 2)
                        ),
                    );
                }
                self.profiling().unwrap().start(kMipClockEvaluateRootNode as HighsInt, false);
                md.evaluate_root_node(self);
                self.profiling().unwrap().stop(kMipClockEvaluateRootNode as HighsInt);
                if self.modelstatus_.get() == HighsModelStatus::kSolveError { return; }
                if self.terminate() {
                    self.modelstatus_.set(self.termination_status());
                    return;
                }
                if self.profiling().unwrap().mip_ && !self.submip {
                    highs_log_user(
                        &self.options.log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "MIP-Timing: {:>11} - completed evaluate root node\n",
                            c_format_g(self.timer_.read(0), 2)
                        ),
                    );
                }
                // age 5 times to remove stored but never violated cuts after
                // root separation
                self.profiling().unwrap().start(kMipClockPerformAging0 as HighsInt, false);
                for _ in 0..5 {
                    md.get_cut_pool_mut().perform_aging();
                }
                self.profiling().unwrap().stop(kMipClockPerformAging0 as HighsInt);
            }
            if md.nodequeue.empty() || md.check_limits(self, 0) {
                return;
            }

            let best = md.nodequeue.get_best_lower_bound();
            md.progress.update_lower_bound(self, best, true, true);
            md.print_display_line(self, kSolutionSourceNone);

            let max_num_workers = self.get_max_num_workers();
            let mut st = RunState {
                num_workers: 1,
                // Maximum node processing budget for each worker in a batch
                // during parallel
                max_nodes_per_worker_lim: if max_num_workers > 1 { kMaxNodesPerWorker } else { 10000 },
                num_stall_nodes: 0,
                last_lb_leave: 0,
                num_queue_leaves: 0,
                num_huge_tree_estim: 0,
                num_nodes_last_check: md.progress.num_nodes,
                next_check: md.progress.num_nodes,
                treeweight_last_check: 0.0,
                upper_lim_last_check: md.progress.upper_limit,
                lower_bound_last_check: md.progress.lower_bound,
            };

            {
                let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
                let mw = &mut md.workers[0];
                mw.reset_search(self.submip, &md.domains[0], ctx);
                mw.reset_sepa(self);
                mw.upper_bound = md.progress.upper_bound;
                mw.upper_limit = md.progress.upper_limit;
                mw.optimality_limit = md.progress.optimality_limit;
            }
            RunState::destroy_old_workers(md);
            md.debug_solution.register_domain(md.workers[0].search().get_local_domain());

            self.profiling().unwrap().start(kMipClockSearch as HighsInt, false);

            // Main solve loop
            let mut search_indices: Vec<HighsInt> = vec![0];
            search_indices.reserve(max_num_workers as usize);
            let mut worker_restart_votes: Vec<RestartVote> =
                vec![RestartVote::kNoCheck; self.get_max_num_workers() as usize];
            let mut stall_nodes_per_worker: Vec<HighsInt> = vec![0; self.get_max_num_workers() as usize];
            let mut root_node = true; // Don't separate the root node again
            let mut node_lim: HighsInt = if max_num_workers > 1 { 1 } else { st.max_nodes_per_worker_lim }; // ramp-up
            while !md.nodequeue.empty() {
                // Possibly query existence of an external solution
                if !self.submip {
                    md.query_external_solution(self, kExternalMipSolutionQueryOriginBeforeDive);
                }

                // Update global pseudo-cost with worker information
                RunState::sync_global_pseudo_cost(md);

                // Get new candidate worker search indices
                st.get_search_indices_with_no_nodes(md, &mut search_indices, &mut worker_restart_votes);

                // Only update worker's pseudo-costs that have been assigned
                // a node
                RunState::reset_worker_pseudo_costs(self.options(), md, search_indices.len());

                // Assign nodes to workers
                let mut limit_reached;
                if root_node {
                    let node = md.nodequeue.pop_best_bound_node();
                    md.workers[0].prepared_nodes.push(node);
                } else {
                    st.prepare_nodes(md, &search_indices, opportunistic(self.options()));
                }

                if node_lim != st.max_nodes_per_worker_lim {
                    if st.num_workers >= max_num_workers {
                        node_lim = std::cmp::max(20 as HighsInt, 2 * node_lim);
                    }
                    if node_lim >= st.max_nodes_per_worker_lim {
                        node_lim = st.max_nodes_per_worker_lim;
                    }
                }

                // Process nodes (separation / heuristics / dives)
                let avgiter = md.get_lp().get_avg_solve_iters();
                st.process_nodes(
                    self,
                    md,
                    search_indices.len(),
                    &mut worker_restart_votes,
                    &mut stall_nodes_per_worker,
                    root_node,
                    node_lim,
                    100,
                    avgiter,
                );

                root_node = false;

                // A worker can stop with an unresolved node. Do not derive a
                // new global bound from the remaining queue in that case.
                if let Some(status) = md.workers.iter().filter_map(|w| w.lp_stop)
                    .max_by_key(|&s| s == HighsModelStatus::kSolveError)
                {
                    self.modelstatus_.set(status);
                    for worker in &mut md.workers { worker.solutions_.clear(); }
                    break;
                }

                // Check if one worker sent an early global termination signal
                let early_termination_lp_iterations =
                    md.worker_lp_iterations_stop.load(std::sync::atomic::Ordering::Relaxed);
                let mut early_terminated_worker: HighsInt = -1;
                if early_termination_lp_iterations != i64::MAX {
                    for &i in &search_indices {
                        let w = &md.workers[i as usize];
                        if w.early_termination && w.search().lpiterations == early_termination_lp_iterations {
                            early_terminated_worker = i;
                            break;
                        }
                    }
                    debug_assert!(early_terminated_worker != -1);
                    if early_terminated_worker == -1 {
                        md.worker_lp_iterations_stop.store(i64::MAX, std::sync::atomic::Ordering::Relaxed);
                        for &i in &search_indices {
                            md.workers[i as usize].early_termination = false;
                        }
                    } else {
                        // Clear all buffered solve information from workers
                        // that are not the earliest to terminate
                        for &i in &search_indices {
                            if i == early_terminated_worker {
                                continue;
                            }
                            let worker = &mut *md.workers[i as usize];
                            worker.processed_nodes.clear();
                            worker.search_mut().reset_statistics();
                            worker.reset_heur_stats();
                            worker.reset_sepa_stats();
                            worker.solutions_.clear();
                        }
                        search_indices.clear();
                        search_indices.push(early_terminated_worker);
                    }
                }

                // Sync statistics, check infeasibility, and flush nodes from
                // worker queues
                let mut infeasible = false;
                for &i in &search_indices {
                    let slot = i as usize + usize::from(md.has_multiple_workers());
                    let worker = &mut md.workers[i as usize];
                    if md.domains[slot].infeasible() {
                        infeasible = true;
                    }
                    self.profiling().unwrap().start(kMipClockOpenNodesToQueue0 as HighsInt, false);
                    debug_assert!(!worker.search().has_node());
                    let processed = std::mem::take(&mut worker.processed_nodes);
                    for (node, count) in processed {
                        let tmp_tree_weight = md.nodequeue.emplace_node(
                            node.domchgstack,
                            node.branchings,
                            node.lower_bound,
                            node.estimate,
                            node.depth,
                        );
                        if count {
                            worker.search_mut().treeweight += tmp_tree_weight;
                        }
                    }
                    self.profiling().unwrap().stop(kMipClockOpenNodesToQueue0 as HighsInt);
                    let search = worker.search_mut().take_statistics();
                    *md.cliquetable.get_num_neighbourhood_queries() += *worker.get_num_neighbourhood_queries();
                    md.sepa_lp_iterations += *worker.get_sepa_lp_iterations();
                    md.progress.total_lp_iterations += *worker.get_sepa_lp_iterations();
                    worker.reset_sepa_stats();
                    search.merge(&mut md.progress, &mut md.pruned_treeweight, &mut md.heuristic_lp_iterations, &mut md.sb_lp_iterations);
                    super::highs_primal_heuristics::HighsPrimalHeuristics::merge_statistics(self, md, i as usize);
                }

                if infeasible {
                    md.nodequeue.clear();
                    md.pruned_treeweight = HighsCDouble::from(1.0);
                    let ub = md.progress.upper_bound;
                    md.progress.update_lower_bound(self, min_f(kHighsInf, ub), true, true);
                    break;
                }

                RunState::sync_solutions(self, md);

                if early_terminated_worker == -1 {
                    let v = min_f(md.progress.upper_bound, md.nodequeue.get_best_lower_bound());
                    md.progress.update_lower_bound(self, v, true, true);
                }

                limit_reached = md.check_limits(self, 0);
                if limit_reached || early_terminated_worker != -1 {
                    md.print_display_line(self, kSolutionSourceNone);
                    break;
                }

                for &i in &search_indices {
                    let iu = i as usize;
                    if stall_nodes_per_worker[iu] == 0 {
                        st.num_stall_nodes = 0;
                    } else {
                        st.num_stall_nodes += stall_nodes_per_worker[iu] as i64;
                    }
                    stall_nodes_per_worker[iu] = 0;
                    let stall_limit = self.options.mip_max_stall_nodes;
                    if stall_limit != kHighsIInf && st.num_stall_nodes >= stall_limit.max(1) as i64 {
                        limit_reached = true;
                        self.modelstatus_.set(HighsModelStatus::kSolutionLimit);
                        break;
                    }
                }
                if limit_reached {
                    break;
                }

                debug_assert!(!md.workers.iter().any(|w| w.search().has_node()));

                // Sync global information
                self.profiling().unwrap().start(kMipClockDomainPropagate as HighsInt, false);
                RunState::sync_pools(self.model(), md, &search_indices);
                RunState::sync_global_domain(md, &search_indices);
                md.propagate_global();
                self.profiling().unwrap().stop(kMipClockDomainPropagate as HighsInt);

                self.profiling().unwrap().start(kMipClockPruneInfeasibleNodes as HighsInt, false);
                {
                    let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
                    let feastol = md.progress.feastol;
                    let pruned = md.nodequeue.prune_infeasible_nodes(ctx, &mut md.domains[0], feastol);
                    md.pruned_treeweight += pruned;
                }
                self.profiling().unwrap().stop(kMipClockPruneInfeasibleNodes as HighsInt);

                if md.get_domain().infeasible() {
                    md.nodequeue.clear();
                    md.pruned_treeweight = HighsCDouble::from(1.0);
                    let ub = md.progress.upper_bound;
                    md.progress.update_lower_bound(self, min_f(kHighsInf, ub), true, true);
                    md.print_display_line(self, kSolutionSourceNone);
                    break;
                }

                let v = min_f(md.progress.upper_bound, md.nodequeue.get_best_lower_bound());
                md.progress.update_lower_bound(self, v, true, true);
                md.print_display_line(self, kSolutionSourceNone);

                if md.nodequeue.empty() {
                    break;
                }

                // Reset global domain and sync worker's global domains.
                let spawn_more_workers =
                    st.num_workers < max_num_workers && md.nodequeue.num_nodes() > st.num_workers as i64;
                let reset_workers = md.has_multiple_workers();
                st.reset_global_domain(self, md, spawn_more_workers, reset_workers);

                for domain in &md.domains[usize::from(reset_workers)..] {
                    if domain.infeasible() {
                        infeasible = true;
                        break;
                    }
                }
                if infeasible {
                    md.nodequeue.clear();
                    md.pruned_treeweight = HighsCDouble::from(1.0);
                    let ub = md.progress.upper_bound;
                    md.progress.update_lower_bound(self, min_f(kHighsInf, ub), true, true);
                    md.print_display_line(self, kSolutionSourceNone);
                    break;
                }

                if node_lim == st.max_nodes_per_worker_lim && st.check_worker_restart_votes(self, md, &worker_restart_votes) {
                    highs_log_user(&self.options.log_options, HighsLogType::kInfo, "\nRestarting search from the root node\n");
                    md.perform_restart(self);
                    self.profiling().unwrap().stop(kMipClockSearch as HighsInt);
                    continue 'restart;
                }

                if spawn_more_workers {
                    let new_max_num_workers =
                        std::cmp::min(md.nodequeue.num_nodes() as HighsInt, max_num_workers);
                    md.get_pseudo_cost_mut().remove_changed();
                    if st.num_workers == 1 {
                        RunState::construct_additional_worker_data(self, md);
                    }
                    if let Err(status) = RunState::create_new_workers(self, md, new_max_num_workers - st.num_workers) {
                        self.modelstatus_.set(status);
                        break;
                    }
                    st.num_workers = new_max_num_workers;
                }
            }
            RunState::sync_solutions(self, md);
            self.profiling().unwrap().stop(kMipClockSearch as HighsInt);

            return;
        }
    }

    pub fn num_col(&self) -> HighsInt {
        self.model().num_col_
    }

    pub fn num_row(&self) -> HighsInt {
        self.model().num_row_
    }

    pub fn num_nonzero(&self) -> HighsInt {
        self.model().a_matrix_.num_nz()
    }

    /// `colCost()`: the whole vector.
    pub fn col_costs(&self) -> &[f64] {
        &self.model().col_cost_
    }

    pub fn col_cost(&self, col: HighsInt) -> f64 {
        self.model().col_cost_[col as usize]
    }

    pub fn row_lowers(&self) -> &[f64] {
        &self.model().row_lower_
    }

    pub fn row_lower(&self, row: HighsInt) -> f64 {
        self.model().row_lower_[row as usize]
    }

    pub fn row_uppers(&self) -> &[f64] {
        &self.model().row_upper_
    }

    pub fn row_upper(&self, row: HighsInt) -> f64 {
        self.model().row_upper_[row as usize]
    }

    pub fn variable_types(&self) -> &[HighsVarType] {
        &self.model().integrality_
    }

    pub fn variable_type(&self, col: HighsInt) -> HighsVarType {
        self.model().integrality_[col as usize]
    }

    pub fn is_col_integral(&self, col: HighsInt) -> bool {
        self.variable_type(col) != HighsVarType::kContinuous
    }

    pub fn is_col_integer(&self, col: HighsInt) -> bool {
        self.variable_type(col) == HighsVarType::kInteger
    }

    pub fn is_col_continuous(&self, col: HighsInt) -> bool {
        self.variable_type(col) == HighsVarType::kContinuous
    }

    pub fn set_model(&mut self, model: &HighsLp) {
        self.model_mut().clone_from(model);
        self.original = None;
        self.original_solution.get_mut().unwrap().objective = kHighsInf;
    }

    fn cleanup_solve(&mut self, mipdata: &mut HighsMipSolverData) {
        for worker in &mipdata.workers {
            debug_assert!(worker.solutions_.is_empty());
        }
        if self.modelstatus_.get() == HighsModelStatus::kSolveError {
            *self.original_solution.get_mut().unwrap() = OriginalSolution { objective: kHighsInf, ..Default::default() };
            self.saved_objective_and_solution_.get_mut().unwrap().clear();
            mipdata.progress.incumbent.clear();
            mipdata.progress.lower_bound = -kHighsInf;
            mipdata.progress.upper_bound = kHighsInf;
        } else if self.terminator_.concurrency() > 0 {
            if self.terminator_terminated() {
                // Indicate that this instance has been interrupted
                self.modelstatus_.set(HighsModelStatus::kHighsInterrupt);
            } else if !self.submip {
                // When sub-MIPs call cleanupSolve(), they generally don't
                // have a termination criterion for the whole MIP solver
                //
                // Possibly allow sub-MIPs to terminate if the time limit is
                // reached
                //
                // No other instance has terminated, so terminate
                self.terminator_.terminate();
            }
        }

        // Force a final logging line
        mipdata.print_display_line(self, kSolutionSourceCleanup);
        // Stop the solve clock - which won't be running if presolve
        // determines the model status
        if self.profiling().unwrap().running(kSolveTime as HighsInt, kChooseRecord as HighsInt) {
            self.profiling().unwrap().stop(kSolveTime as HighsInt);
        }
        // Need to complete the calculation of P-D integral, checking for NO
        // gap change
        let (lb, ub) = (mipdata.progress.lower_bound, mipdata.progress.upper_bound);
        mipdata.progress.update_primal_dual_integral(self, lb, lb, ub, ub, false, true);
        self.profiling().unwrap().start(kPostsolveTime as HighsInt, false);

        if mipdata.unbounded_node_found.load(std::sync::atomic::Ordering::Relaxed)
            && (self.modelstatus_.get() == HighsModelStatus::kNotset || self.modelstatus_.get() == HighsModelStatus::kInfeasible)
        {
            self.modelstatus_.set(if self.solution_objective() != kHighsInf {
                HighsModelStatus::kUnbounded
            } else {
                HighsModelStatus::kUnboundedOrInfeasible
            });
            mipdata.progress.lower_bound = -kHighsInf;
        }

        let options = &self.options;
        let havesolution = self.solution_objective() != kHighsInf;
        let feasible;
        if havesolution {
            feasible = self.original_solution.read().unwrap().feasible(options.mip_feasibility_tolerance);
            if feasible && mipdata.progress.upper_bound == kHighsInf {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                let from_cleanup_solve = true;
                mipdata.check_add_solution(self, from_cleanup_solve);
                if self.modelstatus_.get() == HighsModelStatus::kInfeasible && mipdata.progress.upper_bound != kHighsInf {
                    mipdata.progress.lower_bound = mipdata.progress.upper_bound;
                }
            }
        } else {
            feasible = false;
        }

        self.dual_bound_ = mipdata.progress.lower_bound;
        if mipdata.progress.objective_function.is_integral() {
            let scale = mipdata.progress.objective_function.integral_scale();
            let rounded_lower_bound = (mipdata.progress.lower_bound * scale - mipdata.progress.feastol).ceil() / scale;
            self.dual_bound_ = max_f(self.dual_bound_, rounded_lower_bound);
        }
        self.dual_bound_ += self.model().offset_;
        self.primal_bound_ = mipdata.progress.upper_bound + self.model().offset_;
        self.node_count_ = mipdata.progress.num_nodes;
        self.total_lp_iterations_ = mipdata.progress.total_lp_iterations;
        self.dual_bound_ = min_f(self.dual_bound_, self.primal_bound_);
        self.primal_dual_integral_ = mipdata.progress.primal_dual_integral.value;

        // adjust objective sense in case of maximization problem
        if self.orig_model().sense_ == ObjSense::kMaximize {
            self.dual_bound_ = -self.dual_bound_;
            self.primal_bound_ = -self.primal_bound_;
        }

        if self.modelstatus_.get() == HighsModelStatus::kNotset || self.modelstatus_.get() == HighsModelStatus::kInfeasible {
            if feasible && havesolution {
                self.modelstatus_.set(HighsModelStatus::kOptimal);
            } else {
                self.modelstatus_.set(HighsModelStatus::kInfeasible);
            }
        }

        self.profiling().unwrap().stop(kPostsolveTime as HighsInt);
        self.timer_.stop(0);

        if self.primal_bound_ == 0.0 {
            self.gap_ = if self.dual_bound_ == 0.0 { 0.0 } else { kHighsInf };
        } else if self.primal_bound_ != kHighsInf {
            self.gap_ = (self.primal_bound_ - self.dual_bound_).abs() / self.primal_bound_.abs();
        } else {
            self.gap_ = kHighsInf;
        }

        if options.output_flag {
            // solutionstatus is only used in solvingReport, but depends on
            // values of havesolution and feasible that are local to
            // HighsMipSolver::cleanupSolve
            let solutionstatus = if havesolution {
                if feasible { "feasible" } else { "infeasible" }
            } else {
                "-"
            };
            self.solving_report(mipdata, solutionstatus);
        }

        debug_assert!(self.modelstatus_.get() != HighsModelStatus::kNotset);

        self.improving_solution_file_ = None;
    }

    fn solving_report(&self, mipdata: &HighsMipSolverData, solutionstatus: &str) {
        let violation = self.original_solution.read().unwrap().violation;
        let options = self.options();
        let log = &options.log_options;
        let info = HighsLogType::kInfo;
        let gap_string = get_gap_string(self.gap_, self.primal_bound_, options);
        let timeless_log = options.timeless_log;
        highs_log_user(log, info, "\nSolving report\n");
        if !self.orig_model().model_name_.is_empty() {
            highs_log_user(log, info, &format!("  Model             {}\n", self.orig_model().model_name_));
        }
        highs_log_user(log, info, &format!("  Status            {}\n", util_model_status_to_string(self.modelstatus_.get())));
        if self.modelstatus_.get() != HighsModelStatus::kSolveError
            && self.modelstatus_.get() != HighsModelStatus::kMemoryLimit
            && self.modelstatus_.get() != HighsModelStatus::kPresolveError
        {
            highs_log_user(
                log,
                info,
                &format!(
                    "  Primal bound      {}\n  Dual bound        {}\n  Gap               {}\n",
                    c_format_g(self.primal_bound_, 12),
                    c_format_g(self.dual_bound_, 12),
                    gap_string
                ),
            );
            if !timeless_log {
                highs_log_user(log, info, &format!("  P-D integral      {:.2}\n", mipdata.progress.primal_dual_integral.value));
            }
        }
        highs_log_user(log, info, &format!("  Solution status   {}\n", solutionstatus));
        if solutionstatus != "-" {
            highs_log_user(
                log,
                info,
                &format!("                    {} (objective)\n", c_format_g(self.solution_objective(), 12)),
            );
            if violation.bound_violation != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!("                    {} (variable bound violation)\n", c_format_g(violation.bound_violation, 12)),
                );
            }
            if violation.row_violation != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!("                    {} (constraint bound violation)\n", c_format_g(violation.row_violation, 12)),
                );
            }
            if violation.integrality_violation != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!(
                        "                    {} (integrality violation)\n",
                        c_format_g(violation.integrality_violation, 12)
                    ),
                );
            }
        }
        if !timeless_log {
            let call_record = |clock: HighsInt| {
                let mut profiling = self.profiling().unwrap();
                let mip_time = profiling.read(clock, kMipRecord as HighsInt);
                let submip_time = profiling.read(clock, kSubMipRecord as HighsInt);
                let mip_calls = profiling.num_call(clock, kMipRecord as HighsInt);
                let submip_calls = profiling.num_call(clock, kSubMipRecord as HighsInt);
                let total_time = mip_time + submip_time;
                // Only log postsolve if it's written as nonzero
                highs_log_user(
                    log,
                    info,
                    &format!("                    {:.2} ({})\n", total_time, profiling.name[clock as usize]),
                );
                if mip_calls > 1 || submip_calls > 0 {
                    highs_log_user(
                        log,
                        info,
                        &format!("                        MIP    time [calls] = {:.2} [{}]\n", mip_time, mip_calls as i32),
                    );
                    if submip_calls > 0 {
                        highs_log_user(
                            log,
                            info,
                            &format!(
                                "                        subMIP time [calls] = {:.2} [{}]\n",
                                submip_time, submip_calls as i32
                            ),
                        );
                    }
                }
            };
            let total = self.timer_.read(0);
            highs_log_user(log, info, &format!("  Timing            {:.2}\n", total));
            call_record(kPresolveTime as HighsInt);
            call_record(kSolveTime as HighsInt);
            call_record(kPostsolveTime as HighsInt);
        }
        highs_log_user(
            log,
            info,
            &format!(
                "  Max sub-MIP depth {}\n  Nodes             {}\n",
                self.max_submip_level as i32, mipdata.progress.num_nodes as u64
            ),
        );
        if mipdata.progress.total_repair_lp != 0 {
            highs_log_user(
                log,
                info,
                &format!(
                    "  Repair LPs        {} ({} feasible; {} iterations)\n",
                    mipdata.progress.total_repair_lp as u64,
                    mipdata.progress.total_repair_lp_feasible as u64,
                    mipdata.progress.total_repair_lp_iterations as u64
                ),
            );
        } else {
            highs_log_user(log, info, "  Repair LPs        0\n");
        }
        highs_log_user(log, info, &format!("  LP iterations     {}\n", mipdata.progress.total_lp_iterations as u64));
        if mipdata.progress.total_lp_iterations != 0 {
            highs_log_user(
                log,
                info,
                &format!(
                    "                    {} (strong br.)\n                    {} (separation)\n                    {} (heuristics)\n",
                    mipdata.sb_lp_iterations as u64,
                    mipdata.sepa_lp_iterations as u64,
                    mipdata.heuristic_lp_iterations as u64
                ),
            );
        }
    }

    pub fn setup_domain_propagation(&mut self) {
        PresolveMip { solver: self, active: None }.setup_domain_propagation();
    }

    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        let mut data = HighsMipSolverData::new(self);
        data.init_with_tables(self, None, None);
        self.set_mipdata(Some(data));
        self.presolve_initialized_model(presolve_reduction_limit);
    }

    pub fn presolve_initialized_model(&mut self, presolve_reduction_limit: HighsInt) {
        self.presolve_with_data(None, presolve_reduction_limit);
    }

    pub(super) fn presolve_with_data(&mut self, active: Option<&mut HighsMipSolverData>, presolve_reduction_limit: HighsInt) {
        use crate::lp_data::highs_lp_utils::report_presolve_reductions;
        use crate::presolve::h_presolve::HPresolve;

        self.timer_.start(self.timer_.presolve_clock);
        let mip = PresolveMip { solver: self, active };
        let first_run = mip.mipdata().num_restarts == 0;
        let mut presolve = HPresolve::default();
        presolve.set_mip(mip, presolve_reduction_limit);
        let status = presolve.run_mip();
        let failed = presolve.failed();
        let presolve_status = presolve.get_presolve_status();
        self.modelstatus_.set(status);
        self.timer_.stop(self.timer_.presolve_clock);
        if !failed && self.options().presolve != kHighsOffString && first_run {
            report_presolve_reductions(&self.options().log_options, presolve_status, self.orig_model(), self.model());
        }
    }

    pub fn get_presolved_model(&self) -> &HighsLp {
        self.model()
    }

    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        self.mipdata().presolve_status
    }

    pub fn get_postsolve_stack(&self) -> HighsPostsolveStack {
        self.mipdata().progress.post_solve_stack.clone()
    }

    pub(super) fn callback_get_cut_pool(&self, data: &HighsMipSolverData) {
        let Some(mut callback) = self.callback.event(kCallbackMipGetCutPool) else { return };
        let data_out = &mut callback.data_out;

        let mut cut_matrix = HighsSparseMatrix::default();
        data.get_lp().get_cut_pool(self,
            &mut data_out.cutpool_num_col,
            &mut data_out.cutpool_num_cut,
            &mut data_out.cutpool_lower,
            &mut data_out.cutpool_upper,
            &mut cut_matrix,
        );

        // take ownership
        data_out.cutpool_start = std::mem::take(&mut cut_matrix.start_);
        data_out.cutpool_index = std::mem::take(&mut cut_matrix.index_);
        data_out.cutpool_value = std::mem::take(&mut cut_matrix.value_);

        let interrupt = data.progress.interrupt_from_callback_with_data(self, &mut callback,
            kCallbackMipGetCutPool,
            self.solution_objective(),
            "MIP cut pool",
        );
        debug_assert!(!interrupt);
        let _ = interrupt;
    }

    pub fn solution_feasible(
        &self,
        lp: &HighsLp,
        col_value: &[f64],
        pass_row_value: Option<&[f64]>,
        violation: &mut MipViolation,
        obj: &mut HighsCDouble,
    ) -> bool {
        Self::solution_feasible_with_tolerance(self.options().mip_feasibility_tolerance, lp, col_value, pass_row_value, violation, obj)
    }

    pub(super) fn solution_feasible_with_tolerance(
        mip_feasibility_tolerance: f64, lp: &HighsLp, col_value: &[f64], pass_row_value: Option<&[f64]>,
        violation: &mut MipViolation, obj: &mut HighsCDouble,
    ) -> bool {
        violation.clear();

        *obj = HighsCDouble::from(lp.offset_);

        // Updates a violation record: (num, max_v, max_index)
        let update_violation = |v: f64, index: HighsInt, num: &mut HighsInt, max_v: &mut f64, max_index: &mut HighsInt| {
            if v <= 0.0 {
                return;
            }
            if v > mip_feasibility_tolerance {
                *num += 1;
            }
            if v > *max_v {
                *max_v = v;
                *max_index = index;
            }
        };

        let update_primal_violation = |value: f64,
                                       lower: f64,
                                       upper: f64,
                                       index: HighsInt,
                                       num: &mut HighsInt,
                                       max_v: &mut f64,
                                       max_index: &mut HighsInt| {
            let primal_infeasibility;
            if value < lower - mip_feasibility_tolerance {
                primal_infeasibility = lower - value;
            } else if value > upper + mip_feasibility_tolerance {
                primal_infeasibility = value - upper;
            } else {
                return;
            }
            update_violation(primal_infeasibility, index, num, max_v, max_index);
        };

        // Check column integrality and feasibility
        for i in 0..lp.num_col_ as usize {
            let value = col_value[i];
            *obj += HighsCDouble::from(lp.col_cost_[i]) * value;
            if lp.integrality_[i] == HighsVarType::kInteger {
                update_violation(
                    fractionality(value, None),
                    i as HighsInt,
                    &mut violation.num_integrality_violations,
                    &mut violation.integrality_violation,
                    &mut violation.col_of_max_integrality_violation,
                );
            }
            update_primal_violation(
                value,
                lp.col_lower_[i],
                lp.col_upper_[i],
                i as HighsInt,
                &mut violation.num_bound_violations,
                &mut violation.bound_violation,
                &mut violation.col_of_max_bound_violation,
            );
        }

        // Check row feasibility if there is a positive number of rows
        if lp.num_row_ > 0 {
            let mut row_value: Vec<f64> = Vec::new();
            let row_value_p: &[f64] = match pass_row_value {
                Some(r) => r,
                None => {
                    calculate_row_values_quad(lp, col_value, &mut row_value, -1);
                    &row_value
                }
            };

            for i in 0..lp.num_row_ as usize {
                update_primal_violation(
                    row_value_p[i],
                    lp.row_lower_[i],
                    lp.row_upper_[i],
                    i as HighsInt,
                    &mut violation.num_row_violations,
                    &mut violation.row_violation,
                    &mut violation.row_of_max_row_violation,
                );
            }
        }

        violation.bound_violation <= mip_feasibility_tolerance
            && violation.integrality_violation <= mip_feasibility_tolerance
            && violation.row_violation <= mip_feasibility_tolerance
    }

    pub fn initialise_terminator_record(&self, num_instance: HighsInt) -> TerminationRecord {
        (0..num_instance).map(|_| OnceLock::new()).collect()
    }

    pub fn initialise_terminator(&mut self, my_instance: HighsInt, record: TerminationRecord) {
        assert!((my_instance as usize) < record.len());
        self.termination_status_.take();
        self.terminator_ = HighsTerminator { my_instance, record };
    }

    pub fn initialise_terminator_from(&mut self, mip_solver: &HighsMipSolver) {
        self.termination_status_.take();
        self.terminator_ = mip_solver.terminator_.clone();
    }

    pub fn terminate(&self) -> bool {
        self.termination_status_.get().is_some()
    }

    pub fn terminator_terminated(&self) -> bool {
        self.terminator_.check(&self.termination_status_)
    }

    pub fn termination_status(&self) -> HighsModelStatus {
        self.termination_status_.get().copied().unwrap_or(HighsModelStatus::kNotset)
    }

    fn set_parallel_lock(&self, mipdata: &mut HighsMipSolverData, lock: bool) {
        if !mipdata.has_multiple_workers() {
            return;
        }
        mipdata.parallel_lock = lock;
        for conflictpool in mipdata.conflictpools.iter_mut() {
            conflictpool.set_age_lock(lock);
        }
        mipdata.cliquetable.set_allow_parallel(!lock && !self.submip);
    }

    pub fn set_profiling(&mut self, profiling: HighsProfiling) {
        self.profiling_ = Some(RefCell::new(profiling));
    }

    /// Transfer the running clocks, including the caller's open intervals, to
    /// this solve. Return the records even if a callback unwinds.
    pub(crate) fn with_profiling(&mut self, profile: &mut HighsProfiling, solve: impl FnOnce(&mut Self)) {
        struct Restore<'a> {
            solver: &'a mut HighsMipSolver,
            caller: &'a mut HighsProfiling,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                *self.caller = self.solver.profiling_.take().unwrap().into_inner();
            }
        }
        self.set_profiling(std::mem::take(profile));
        let restore = Restore { solver: self, caller: profile };
        solve(restore.solver);
    }

    pub fn get_max_num_workers(&self) -> HighsInt {
        if self.options().parallel == kHighsOffString || self.submip {
            return 1;
        }
        highs_parallel::num_threads()
    }
}

/// `getGapString(gap_, primal_bound_, options_mip_)`: the C++ returns a
/// `std::array<char, 128>` holding a C string.
pub fn get_gap_string(gap_: f64, primal_bound_: f64, options_mip_: &HighsOptions) -> String {
    if gap_ == kHighsInf {
        return "inf".to_string();
    }
    let gap_val_string = highs_gap_to_string(gap_);
    let mut gap_tol = options_mip_.mip_rel_gap;

    if options_mip_.mip_abs_gap > options_mip_.mip_feasibility_tolerance {
        gap_tol = if primal_bound_ == 0.0 {
            kHighsInf
        } else {
            max_f(gap_tol, options_mip_.mip_abs_gap / primal_bound_.abs())
        };
    }

    if gap_tol == 0.0 {
        format!("{}%", gap_val_string)
    } else if gap_tol != kHighsInf {
        let gap_tol_string = highs_gap_to_string(gap_tol);
        format!("{}% (tolerance: {}%)", gap_val_string, gap_tol_string)
    } else {
        format!("{}% (tolerance: inf)", gap_val_string)
    }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
/// `mip_opportunistic_search`, which `mip_search_simulate_concurrency` overrides.
fn opportunistic(options: &HighsOptions) -> bool {
    options.mip_opportunistic_search && !options.mip_search_simulate_concurrency
}

/// Workers that have used up their nodes for the current round. With
/// opportunistic search, once half of the round's workers (and at least four)
/// are done, the others stop at their next node or dive instead of being
/// waited for; their remaining prepared nodes go back to the queue. When a
/// round ends then depends on timing, so node counts are not repeatable
/// between runs with several threads.
struct RoundEnd {
    done: AtomicUsize,
    workers_to_end: usize,
}

impl RoundEnd {
    fn over(&self) -> bool {
        self.done.load(Ordering::Relaxed) >= self.workers_to_end
    }
}

fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// Standalone presolve uses the solver's installed data. A restart already
/// holds the exclusive borrow and must use it for every presolve reduction.
pub(crate) struct PresolveMip<'a> {
    pub solver: &'a mut HighsMipSolver,
    pub active: Option<&'a mut HighsMipSolverData>,
}

impl PresolveMip<'_> {
    pub fn mipdata(&self) -> &HighsMipSolverData {
        self.active.as_deref().unwrap_or_else(|| self.solver.mipdata())
    }

    pub fn mipdata_mut(&mut self) -> &mut HighsMipSolverData {
        self.model_and_data_mut().1
    }

    pub fn model_and_data_mut(&mut self) -> (&mut HighsLp, &mut HighsMipSolverData) {
        match &mut self.active {
            Some(data) => (self.solver.model_mut(), data),
            None => self.solver.model_and_data_mut(),
        }
    }

    pub fn prepare_presolve(&mut self) {
        if self.solver.original.is_none() {
            self.solver.original = Some(self.solver.model.clone());
        } else {
            let (model, data) = self.model_and_data_mut();
            model.col_lower_.clone_from(&data.get_domain().col_lower_);
            model.col_upper_.clone_from(&data.get_domain().col_upper_);
        }
        let (model, data) = self.model_and_data_mut();
        data.implications.resize(model.num_col_, model.num_row_);
    }

    pub fn setup_domain_propagation(&mut self) {
        let (model, data) = self.model_and_data_mut();
        data.setup_propagation_rows(model);
        let mut domain = HighsDomain::new(self.solver);
        let data = self.mipdata();
        domain.setup_propagation(self.solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, None);
        let costs = new_pseudocost(self.solver, &data.progress.post_solve_stack);
        let data = self.mipdata_mut();
        data.pseudocosts[0] = costs;
        data.domains[0] = domain;
    }
}

/// `HighsPseudocost(const HighsMipSolver&)`.
pub(super) fn new_pseudocost(mipsolver: &HighsMipSolver, stack: &HighsPostsolveStack) -> Box<HighsPseudocost> {
    let mut pc = Box::new(HighsPseudocost::with_num_col(mipsolver.num_col(), mipsolver.options().mip_pscost_minreliable));
    if let Some(init) = &mipsolver.pscostinit {
        pc.apply_initialization(init, |i| stack.get_orig_col_index(i), &stack.get_orig_cols());
    }
    pc
}

fn reset_pseudo_costs(global: &HighsPseudocost, workers: &mut [Box<HighsPseudocost>], simulate: bool) {
    if simulate || workers.len() <= 1 {
        for worker in workers {
            global.sync_pseudo_cost(worker);
        }
    } else {
        TaskGroup::scope(|tasks| {
            for worker in workers {
                tasks.spawn(move || global.sync_pseudo_cost(worker));
            }
        });
    }
}

#[test]
fn worker_pseudo_costs_merge_each_observation_once() {
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    HighsTaskExecutor::initialize(2);
    for simulate in [false, true] {
        let mut global = HighsPseudocost::with_num_col(2, 1);
        global.add_observation(1, 0.5, 4.);
        let mut workers = [0, 1].map(|_| Box::new(HighsPseudocost::with_num_col(2, 1)));
        reset_pseudo_costs(&global, &mut workers, simulate);
        workers[0].add_observation(0, -0.25, 3.);
        workers[1].add_observation(1, 0.5, 2.);
        for worker in &mut workers {
            global.flush_pseudo_cost(worker);
        }
        reset_pseudo_costs(&global, &mut workers, simulate);
        for worker in &mut workers {
            assert_eq!(worker.get_num_observations_down(0), 1);
            assert_eq!(worker.get_num_observations_up(1), 2);
            assert_eq!(worker.get_avg_pseudocost(), 8.);
            global.flush_pseudo_cost(worker);
        }
        assert_eq!(global.get_num_observations(0), 1);
        assert_eq!(global.get_num_observations(1), 2);
    }
    HighsTaskExecutor::shutdown(true);
}

/// Maximum node processing budget for each worker in a batch during parallel
const kMaxNodesPerWorker: HighsInt = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestartVote {
    kNoCheck,
    kNoHugeTree,
    kHugeTree,
    kWouldRestart,
}

pub(super) struct NodeBatch<'a> {
    pub options: &'a HighsOptions,
    pub basis: &'a HighsBasis,
    pub stop: &'a std::sync::atomic::AtomicI64,
    pub lower_bound: f64,
    pub heuristics: NodeHeuristics<'a>,
}

/// Parallel jobs see the incumbent and work budget at the start of the batch.
/// Serial dives can publish a new incumbent and merge iterations immediately.
pub(super) enum NodeHeuristics<'a> {
    Serial { state: &'a mut HighsPrimalHeuristics, budget: HeuristicBudget, heur_iters: &'a mut i64, sb_iters: &'a mut i64 },
    Parallel { state: &'a HighsPrimalHeuristics, allowed: bool },
}

/// Search counters live until the next restart.
struct RunState {
    num_workers: HighsInt,
    max_nodes_per_worker_lim: HighsInt,
    num_stall_nodes: i64,
    last_lb_leave: i64,
    num_queue_leaves: i64,
    num_huge_tree_estim: HighsInt,
    num_nodes_last_check: i64,
    next_check: i64,
    treeweight_last_check: f64,
    upper_lim_last_check: f64,
    lower_bound_last_check: f64,
}

impl RunState {
    fn destroy_old_workers(md: &mut HighsMipSolverData) {
        if md.workers.len() <= 1 {
            return;
        }
        md.workers.truncate(1);
        md.pseudocosts.truncate(1);
        md.domains.truncate(1);
        md.cutpools.truncate(1);
        md.conflictpools.truncate(1);
        md.lps.truncate(1);
    }

    fn create_new_workers(ms: &HighsMipSolver, md: &mut HighsMipSolverData, num_new_workers: HighsInt) -> Result<(), HighsModelStatus> {
        if num_new_workers <= 0 {
            return Ok(());
        }
        let options = ms.options();
        // Remove all cuts from non-global pool for copied LP
        let mut copy = Box::new(HighsLpRelaxation::clone_from_other(md.get_lp())?);
        copy.remove_worker_rows(ms, || md.search_inputs());
        if copy.get_status() == LpStatus::kError && copy.failure_status() != HighsModelStatus::kSolveError { return Err(copy.failure_status()); }
        md.lps.push(copy);
        for i in 0..num_new_workers {
            if i != 0 {
                let copy = HighsLpRelaxation::clone_from_other(md.lps.last().unwrap())?;
                md.lps.push(Box::new(copy));
            }
            md.domains.push(HighsDomain::clone_boxed(md.get_domain(), md.locked_pools()));
            let index = md.cutpools.len() as HighsInt;
            md.cutpools.push(Box::new(HighsCutPool::new(
                ms.num_col(),
                options.mip_pool_age_limit,
                options.mip_pool_soft_limit,
                index,
            )));
            md.conflictpools.push(Box::new(HighsConflictPool::new(
                5 * options.mip_pool_age_limit,
                options.mip_pool_soft_limit,
            )));
            let cp = md.cutpools.last_mut().unwrap().as_mut();
            let cf = md.conflictpools.last_mut().unwrap().as_mut();
            let dom = md.domains.last_mut().unwrap().as_mut();
            dom.add_cutpool(cp);
            debug_assert!(dom.get_domain_change_stack().is_empty());
            dom.add_conflict_pool(cf);
            md.pseudocosts.push(new_pseudocost(ms, &md.progress.post_solve_stack));
            let mut worker = HighsMipWorker::new(ms, md.domains.last().unwrap(), &md.progress, md.propagation());
            for (pool, cut) in md.lps.last().unwrap().copied_cuts(ms.num_row()) {
                md.cutpools[pool].increase_num_lps(cut, 1);
            }
            worker.randgen.initialise(options.random_seed as HighsUInt + md.workers.len() as HighsUInt);
            md.debug_solution.register_domain(worker.search().get_local_domain());
            md.workers.push(worker);
        }
        Ok(())
    }

    /// Use case: Change pointers in master worker to local copies of global
    /// info
    fn construct_additional_worker_data(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        let options = ms.options();
        debug_assert!(md.cutpools.len() == 1 && md.conflictpools.len() == 1);
        md.cutpools.push(Box::new(HighsCutPool::new(
            ms.num_col(),
            options.mip_pool_age_limit,
            options.mip_pool_soft_limit,
            1,
        )));
        md.conflictpools.push(Box::new(HighsConflictPool::new(
            5 * options.mip_pool_age_limit,
            options.mip_pool_soft_limit,
        )));
        md.domains.push(HighsDomain::clone_boxed(md.get_domain(), md.locked_pools()));
        md.domains[1].add_cutpool(&mut md.cutpools[1]);
        debug_assert!(md.domains[1].get_domain_change_stack().is_empty());
        md.domains[1].add_conflict_pool(&mut md.conflictpools[1]);
        md.pseudocosts.push(new_pseudocost(ms, &md.progress.post_solve_stack));
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let worker = &mut md.workers[0];
        worker.reset_search(ms.submip, &md.domains[1], ctx);
        worker.reset_sepa(ms);
    }

    fn sync_solutions(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        // Note: Upper bound / limit of workers updated via addIncumbent
        for worker in 0..md.workers.len() {
            let sols = std::mem::take(&mut md.workers[worker].solutions_);
            for sol in sols {
                md.add_incumbent(ms, &sol.0, sol.1, sol.2, true, false);
            }
        }
    }

    fn sync_pools(model: &HighsLp, md: &mut HighsMipSolverData, indices: &[HighsInt]) {
        if !md.has_multiple_workers() || md.parallel_lock_active() {
            return;
        }
        let (conflicts, worker_conflicts) = md.conflictpools.split_first_mut().unwrap();
        let (cuts, worker_cuts) = md.cutpools.split_first_mut().unwrap();
        let mut updates = CliqueUpdates {
            parallel: false,
            upper_limit: md.progress.upper_limit,
            debug_solution: &md.debug_solution,
            nodequeue: &mut md.nodequeue,
            pruned_treeweight: &mut md.pruned_treeweight,
        };
        for &i in indices {
            worker_conflicts[i as usize].sync_conflict_pool(conflicts);
            worker_cuts[i as usize].sync_cut_pool(|inds, vals, rhs, integral| {
                let row = cuts.insert_cut(model, &md.debug_solution, None, inds, vals, rhs, integral, true, false);
                if row >= 0 && inds.len() <= 100 {
                    md.cliquetable.extract_cliques_from_cut(
                        &mut updates, &mut md.implications, &mut md.domains[0], md.progress.feastol,
                        md.num_clique_entries_after_presolve, inds, vals, rhs,
                    );
                }
            });
        }
        cuts.perform_aging();
        conflicts.perform_aging(false);
    }

    fn sync_global_domain(md: &mut HighsMipSolverData, indices: &[HighsInt]) {
        if !md.has_multiple_workers() {
            return;
        }
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let (global, workers) = md.domains.split_first_mut().unwrap();
        for &i in indices {
            for domchg in workers[i as usize].get_domain_change_stack() {
                let c = domchg.column as usize;
                if (domchg.boundtype == HighsBoundType::kLower && domchg.boundval > global.col_lower_[c])
                    || (domchg.boundtype == HighsBoundType::kUpper && domchg.boundval < global.col_upper_[c])
                {
                    global.change_bound(ctx, *domchg, Reason::unspecified());
                }
            }
        }
    }

    fn do_reset_worker_domain(md: &mut HighsMipSolverData, i: HighsInt) {
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let (global, workers) = md.domains.split_first_mut().unwrap();
        let domain = &mut workers[i as usize];
        for domchg in global.get_domain_change_stack() {
            domain.change_bound(ctx, *domchg, Reason::unspecified());
            if domain.infeasible() {
                return;
            }
        }
        debug_assert_eq!(global.col_lower_, domain.col_lower_);
        debug_assert_eq!(global.col_upper_, domain.col_upper_);
        domain.set_domain_change_stack(ctx, &[]);
        // Warning: Resetting local domain cannot be done in parallel
        // (changes propagationDomains of main pool)
        md.workers[i as usize].search_mut().reset_local_domain(domain, &mut md.lps[i as usize]);
        domain.clear_changed_cols();
    }

    fn reset_global_domain(&self, ms: &HighsMipSolver, md: &mut HighsMipSolverData, force: bool, reset_workers: bool) {
        // if global propagation found bound changes, we update the domain
        if !md.get_domain().get_changed_cols().is_empty() || force {
            ms.profiling().expect("serial MIP profile").start(kMipClockUpdateLocalDomain as HighsInt, false);
            crate::highs_log_dev!(
                &ms.options().log_options,
                HighsLogType::kInfo,
                "added {} global bound changes\n", md.get_domain().get_changed_cols().len() as HighsInt,
            );
            let state = md.implications.state(md.progress.upper_limit, md.parallel_lock_active());
            md.cliquetable.cleanup_fixed(state, &mut md.domains[0]);
            if md.has_multiple_workers() && reset_workers {
                // Sync worker domains here. cleanupFixed might have found
                // extra changes
                for i in 0..self.num_workers {
                    Self::do_reset_worker_domain(md, i);
                }
            }
            let changed: Vec<HighsInt> = md.get_domain().get_changed_cols().clone();
            for col in changed {
                md.cleanup_varbounds(col);
            }

            let (domain, ctx) = md.domain_for_propagation();
            domain.set_domain_change_stack(ctx, &[]);
            if !md.has_multiple_workers() {
                md.workers[0].search_mut().reset_local_domain(&md.domains[0], &mut md.lps[0]);
            }
            md.get_domain_mut().clear_changed_cols();
            md.remove_fixed_indices();
            ms.profiling().expect("serial MIP profile").stop(kMipClockUpdateLocalDomain as HighsInt);
        }
    }

    fn sync_global_pseudo_cost(md: &mut HighsMipSolverData) {
        if !md.has_multiple_workers() {
            return;
        }
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        for worker in workers {
            global.flush_pseudo_cost(worker);
        }
    }

    fn reset_worker_pseudo_costs(options: &HighsOptions, md: &mut HighsMipSolverData, active: usize) {
        if !md.has_multiple_workers() {
            return;
        }
        // get_search_indices_with_no_nodes assigns the first `active` workers.
        // In multi-worker mode even the master has its own copy after slot 0.
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        reset_pseudo_costs(global, &mut workers[..active], options.mip_search_simulate_concurrency);
    }

    fn check_restart(&self, ms: &HighsMipSolver, md: &HighsMipSolverData, worker: &HighsMipWorker, mut num_worker_votes: HighsInt, curr_tree_weight: HighsCDouble) -> RestartVote {
        let options = ms.options();
        let n_nodes = worker.search().nnodes + md.progress.num_nodes;
        if !ms.submip && n_nodes >= self.next_check && options.mip_allow_restart {
            let n_tree_restarts = md.num_restarts - md.num_restarts_root;
            let tree_weight = curr_tree_weight + md.pruned_treeweight;
            let curr_node_estim = (self.num_nodes_last_check - md.num_nodes_before_run) as f64
                + (n_nodes - self.num_nodes_last_check) as f64 * (HighsCDouble::from(1.0) - tree_weight).to_f64()
                    / max_f((tree_weight - self.treeweight_last_check).to_f64(), md.progress.epsilon);

            let mut do_restart = false;

            let mut active_integer_ratio = 1.0 - md.percentage_inactive_integers() / 100.0;
            active_integer_ratio *= active_integer_ratio;
            let mut huge_tree = false;

            if !do_restart {
                let mut gap_reduction = 1.0;
                if worker.upper_limit != kHighsInf {
                    let old_gap = self.upper_lim_last_check - self.lower_bound_last_check;
                    let new_gap = worker.upper_limit - md.progress.lower_bound;
                    gap_reduction = old_gap / new_gap;
                }

                if gap_reduction < 1.0 + (0.05 / active_integer_ratio)
                    && curr_node_estim >= active_integer_ratio * 20.0 * (n_nodes - md.num_nodes_before_run) as f64
                {
                    huge_tree = true;
                } else {
                    num_worker_votes = -kHighsIInf;
                }

                let min_huge_tree_offset =
                    (md.progress.num_leaves + worker.search().nleaves - md.progress.num_leaves_before_run) / 1000;
                let min_huge_tree_estim = HighsIntegers::nearest_integer(
                    active_integer_ratio * (10 + min_huge_tree_offset) as f64 * 1.5f64.powf(n_tree_restarts as f64),
                );

                do_restart = (self.num_huge_tree_estim + num_worker_votes) as i64 >= min_huge_tree_estim;
            }

            if do_restart {
                return RestartVote::kWouldRestart;
            }
            if huge_tree {
                return RestartVote::kHugeTree;
            }
            return RestartVote::kNoHugeTree;
        }
        RestartVote::kNoCheck
    }

    fn check_worker_restart_votes(&mut self, ms: &HighsMipSolver, md: &HighsMipSolverData, votes: &[RestartVote]) -> bool {
        let mut num_voters: HighsInt = 0;
        let mut num_huge_tree_votes: HighsInt = 0;
        let mut num_restart_votes: HighsInt = 0;
        for &vote in votes {
            if vote != RestartVote::kNoCheck {
                num_voters += 1;
                if vote == RestartVote::kWouldRestart {
                    num_restart_votes += 1;
                } else if vote == RestartVote::kHugeTree {
                    num_huge_tree_votes += 1;
                }
            }
        }
        // Force a restart if enough individual workers vote for it.
        if ms.options().mip_allow_restart && num_voters >= 2 && num_restart_votes as f64 / num_voters as f64 >= 0.25 {
            return true;
        }
        // Using joint information after workers are synced, query a restart
        let master = &md.workers[0];
        let vote = self.check_restart(
            ms,
            md,
            master,
            (num_restart_votes + num_huge_tree_votes + 2) / 2,
            master.search().treeweight,
        );
        if vote == RestartVote::kWouldRestart {
            return true;
        }

        // Update the appropriate values in case of no restart
        if vote == RestartVote::kHugeTree {
            self.next_check = md.progress.num_nodes + 100;
            self.num_huge_tree_estim += (num_restart_votes + num_huge_tree_votes + 2) / 2;
        } else if vote == RestartVote::kNoHugeTree {
            self.num_huge_tree_estim = 0;
            self.treeweight_last_check = md.pruned_treeweight.to_f64();
            self.num_nodes_last_check = md.progress.num_nodes;
            self.upper_lim_last_check = md.progress.upper_limit;
            self.lower_bound_last_check = md.progress.lower_bound;
        }
        false
    }

    fn get_search_indices_with_no_nodes(&self, md: &mut HighsMipSolverData, indices: &mut Vec<HighsInt>, restarts: &mut [RestartVote]) {
        indices.clear();
        restarts.fill(RestartVote::kNoCheck);
        let num_search_workers = std::cmp::min(self.num_workers, md.nodequeue.num_active_nodes() as HighsInt);

        for i in 0..num_search_workers {
            let worker = &mut md.workers[i as usize];
            debug_assert!(!worker.search().has_node());
            indices.push(i);
            worker.set_allow_heuristics(true);
        }
    }

    fn prepare_nodes(&mut self, md: &mut HighsMipSolverData, indices: &[HighsInt], opportunistic: bool) {
        // The deterministic default prepares two nodes per worker when the queue
        // holds enough. Opportunistic search, whose rounds need not wait for the
        // slowest worker, prepares up to eight, so a worker whose plunges end
        // early moves on to its next node; a node it does not reach goes back to
        // the queue.
        const MAX_NODES_PER_WORKER_PREPARED: usize = 8;
        let active_nodes = md.nodequeue.num_active_nodes() as usize;
        let num_nodes_per_worker = if indices.len() <= 1 {
            1
        } else if opportunistic {
            (active_nodes / indices.len()).min(MAX_NODES_PER_WORKER_PREPARED).max(1)
        } else if active_nodes >= 2 * indices.len() {
            2
        } else {
            1
        };
        for j in 0..num_nodes_per_worker {
            for &i in indices {
                if (indices.len() == 1 && self.num_queue_leaves - self.last_lb_leave >= 10)
                    || (indices.len() > 1 && i == 0 && j == 0)
                {
                    let node = md.nodequeue.pop_best_bound_node();
                    md.workers[i as usize].prepared_nodes.push(node);
                    self.last_lb_leave = self.num_queue_leaves;
                } else {
                    let best_bound_node_stack_size = md.nodequeue.get_best_bound_domchg_stack_size();
                    let best_bound_node_lb = md.nodequeue.get_best_lower_bound();
                    let node = md.nodequeue.pop_best_node();
                    if node.lower_bound == best_bound_node_lb
                        && node.domchgstack.len() as HighsInt == best_bound_node_stack_size
                    {
                        self.last_lb_leave = self.num_queue_leaves;
                    }
                    md.workers[i as usize].prepared_nodes.push(node);
                }
                self.num_queue_leaves += 1;
            }
        }
    }

}

impl NodeBatch<'_> {
    fn evaluate_node(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        if let RoundSolver::Serial(ms) = worker.context.solver {
            ms.profiling().unwrap().start(kMipClockEvaluateNode1 as HighsInt, false);
        }
        if worker.with_search(|search, worker| search.evaluate_node(worker, lp)) == NodeResult::kSubOptimal {
            worker.with_search(HighsSearch::stash_current_node);
        }
        if let RoundSolver::Serial(ms) = worker.context.solver {
            ms.profiling().unwrap().stop(kMipClockEvaluateNode1 as HighsInt);
        }
    }

    fn assign_early_termination(&self, worker: &mut ActiveWorker<'_>) {
        if worker.global.infeasible() || self.lower_bound > worker.get_optimality_limit() {
            self.stop.fetch_min(worker.state.search().lpiterations, std::sync::atomic::Ordering::Relaxed);
            worker.state.early_termination = true;
        }
    }

    fn prune_node(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, infeasible: &mut bool) -> bool {
        debug_assert!(!*infeasible);
        let serial = matches!(self.heuristics, NodeHeuristics::Serial { .. });
        if serial {
            worker.context.serial().profiling().unwrap().start(kMipClockNodePrunedLoop as HighsInt, false);
        }
        let mut pruned = false;
        if worker.state.search().current_node_pruned() {
            worker.with_search(|search, worker| search.backtrack(worker, lp, true));
            worker.global.propagate(worker.context.inputs().propagation());
            pruned = true;
            *worker.state.search_mut().get_local_nodes() += 1;
            *worker.state.search_mut().get_local_leaves() += 1;
            if worker.global.infeasible() {
                self.assign_early_termination(worker);
                *infeasible = true;
            }
        }
        if serial {
            worker.context.serial().profiling().unwrap().stop(kMipClockNodePrunedLoop as HighsInt);
        }
        pruned
    }

    fn separate_and_store_basis(&self, solver: RoundSolver<'_>, node: &mut SeparationRound<'_>, worker: &mut HighsMipWorker, stop: &mut bool) {
        if self.options.mip_allow_cut_separation_at_nodes {
            node.separate(solver, worker);
        } else {
            node.search(solver, worker).1.cutpool.perform_aging();
        }

        let (lp, mut active) = node.search(solver, worker);
        let worker = &mut active;
        let lpst = lp.get_status();
        if lpst == LpStatus::kError && lp.failure_status() != HighsModelStatus::kSolveError {
            worker.state.lp_stop = Some(lp.failure_status());
            *stop = true;
            return;
        }
        if worker.global.infeasible() {
            worker.state.search_mut().cutoff_node();
            worker.with_search(|search, worker| search.stash_open_nodes(worker, lp));
            self.assign_early_termination(worker);
            *stop = true;
            return;
        }
        if lpst != LpStatus::kError && lpst != LpStatus::kNotSet {
            lp.store_basis();
        }

        let basis = lp.get_stored_basis();
        let consistent = match &basis {
            Some(b) => is_basis_consistent(lp.get_lp(), b),
            None => false,
        };
        if !consistent {
            let mut b = self.basis.clone();
            b.row_status.resize(lp.num_rows() as usize, HighsBasisStatus::kBasic);
            lp.set_stored_basis(Some(Arc::new(b)));
        }
    }

    fn backtrack_plunge(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> bool {
        let serial = matches!(self.heuristics, NodeHeuristics::Serial { .. });
        if serial {
            worker.context.serial().profiling().unwrap().start(kMipClockBacktrackPlunge as HighsInt, false);
        }
        let backtrack_plunge = worker.with_search(|search, worker| search.backtrack_plunge(worker, lp));
        if serial {
            worker.context.serial().profiling().unwrap().stop(kMipClockBacktrackPlunge as HighsInt);
        }

        if !backtrack_plunge {
            return true;
        }

        debug_assert!(worker.state.search().has_node());

        if worker.conflicts.get_num_conflicts() > self.options.mip_pool_soft_limit {
            worker.conflicts.perform_aging(false);
        }
        false
    }

    fn run_heuristics(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, infeasible: &mut bool) -> bool {
        let options = self.options;
        let ms = worker.context.solver;
        let pla = worker.context.parallel();
        let prof = || ms.serial().profiling().unwrap();
        if !pla {
            prof().start(kMipClockDiveEvaluateNode as HighsInt, false);
        }
        let evaluate_node_result = worker.with_search(|search, worker| search.evaluate_node(worker, lp));
        if !pla {
            prof().stop(kMipClockDiveEvaluateNode as HighsInt);
        }

        if worker.state.lp_stop.is_some() || evaluate_node_result == NodeResult::kSubOptimal {
            return true;
        }

        if worker.state.search().current_node_pruned() {
            *worker.state.search_mut().get_local_leaves() += 1;
            return false;
        }

        // Parallel dives use the worker's RNG and accumulate observations
        // locally. Only serial dives update the master column order and RNG.
        let mut local;
        let heuristics = match &mut self.heuristics {
            NodeHeuristics::Parallel { state, .. } => {
                local = (**state).clone();
                &mut local
            }
            NodeHeuristics::Serial { state, .. } => &mut **state,
        };
        if !pla {
            prof().start(kMipClockDivePrimalHeuristics as HighsInt, false);
        }
        if worker.mipdata().progress.incumbent.is_empty() {
            if !pla {
                prof().start(kMipClockDiveRandomizedRounding as HighsInt, false);
            }
            let sol = lp.get_lp_solver().get_solution().col_value.clone();
            heuristics.randomized_rounding(worker, &sol);
            if !pla {
                prof().stop(kMipClockDiveRandomizedRounding as HighsInt);
            }
        }
        if worker.mipdata().progress.incumbent.is_empty() {
            if options.mip_heuristic_run_rens {
                if !pla {
                    prof().start(kMipClockDiveRens as HighsInt, false);
                }
                let sol = lp.get_lp_solver().get_solution().col_value.clone();
                heuristics.RENS(worker, lp, &sol);
                if !pla {
                    prof().stop(kMipClockDiveRens as HighsInt);
                }
            }
        } else if options.mip_heuristic_run_rins {
            if !pla {
                prof().start(kMipClockDiveRins as HighsInt, false);
            }
            let sol = lp.get_lp_solver().get_solution().col_value.clone();
            heuristics.RINS(worker, lp, &sol);
            if !pla {
                prof().stop(kMipClockDiveRins as HighsInt);
            }
        }

        if !pla {
            prof().stop(kMipClockDivePrimalHeuristics as HighsInt);
        }

        if worker.global.infeasible() {
            *infeasible = true;
        }
        false
    }

    fn dive(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, node_lim: HighsInt) -> bool {
        let ms = worker.context.solver;
        let dive_node_lim =
            if node_lim == kHighsIInf { i64::MAX } else { worker.state.search().nnodes + node_lim as i64 };
        if !worker.state.search().current_node_pruned() {
            if let RoundSolver::Serial(ms) = ms {
                ms.profiling().unwrap().start(kMipClockTheDive as HighsInt, false);
            }
            let search_dive_result = worker.with_search(|search, worker| search.dive(worker, lp, dive_node_lim));
            if let RoundSolver::Serial(ms) = ms {
                ms.profiling().unwrap().stop(kMipClockTheDive as HighsInt);
            }
            if worker.state.lp_stop.is_some() || search_dive_result == NodeResult::kSubOptimal {
                return true;
            }
            *worker.state.search_mut().get_local_leaves() += 1;
        }
        node_lim != kHighsIInf && worker.state.search().nnodes >= dive_node_lim
    }

    #[allow(unused_assignments)]
    fn process_worker_nodes(
        &mut self,
        solver: RoundSolver<'_>,
        round: &mut SeparationRound<'_>,
        worker: &mut HighsMipWorker,
        skip_separation: bool,
        node_lim: HighsInt,
        plunge_limit: HighsInt,
        iterlimit: HighsInt,
        full_batch: bool,
        round_end: &RoundEnd,
    ) -> HighsInt {
        let mut stalls = 0;
        worker.prep_node_idx = 0;
        let mut total_nodes_explored: i64 = 0;
        let mut consider_heuristics = true;
        let mut stop = false;
        while worker.prep_node_idx != worker.prepared_nodes.len() {
            let mut nodes_explored: i64 = 0;
            let mut last_local_node_count = worker.search().nnodes;
            let node = std::mem::take(&mut worker.prepared_nodes[worker.prep_node_idx]);
            if let NodeHeuristics::Serial { heur_iters, sb_iters, .. } = &self.heuristics {
                round.refresh_iterations(**heur_iters, **sb_iters);
            }
            let (lp, mut active) = round.search(solver, worker);
            active.with_search(|search, worker| search.install_node(worker, node));
            active.state.prep_node_idx += 1;
            if active.state.search().get_current_estimate() >= active.state.upper_limit {
                stalls += 1;
            }
            if !skip_separation {
                self.evaluate_node(&mut active, lp);
                self.assign_early_termination(&mut active);
                if self.prune_node(&mut active, lp, &mut stop) {
                    total_nodes_explored += 1;
                    if worker.early_termination {
                        stop = true;
                    }
                    if stop || total_nodes_explored >= node_lim as i64 || round_end.over() {
                        break;
                    }
                    continue;
                }
                if stop || active.state.search().check_limits(&active, 0) {
                    stop = true;
                    break;
                }
                active.display(lp);
                self.separate_and_store_basis(solver, round, worker, &mut stop);
                if stop {
                    break;
                }
            }
            let (lp, mut active) = round.search(solver, worker);
            let worker = &mut active;
            worker.conflicts.perform_aging(false);
            lp.set_iteration_limit(iterlimit);
            loop {
                if consider_heuristics
                    && (skip_separation || full_batch)
                    && worker.state.get_allow_heuristics()
                    && match &self.heuristics {
                        NodeHeuristics::Parallel { allowed, .. } => *allowed,
                        NodeHeuristics::Serial { budget, heur_iters, sb_iters, .. } => {
                            let c = worker.context.cliques.as_ref().expect("serial search has live progress");
                            budget.allows(solver.serial().submip, c.progress, *c.updates.pruned_treeweight, **heur_iters, **sb_iters)
                        }
                    }
                {
                    if self.run_heuristics(worker, lp, &mut stop) {
                        break;
                    }
                    if stop {
                        break;
                    }
                }
                consider_heuristics = false;
                if worker.global.infeasible() {
                    stop = true;
                    break;
                }
                if self.dive(worker, lp, node_lim) {
                    break;
                }
                let local_nodes = worker.state.search().nnodes;
                if worker.state.search().check_limits(worker, local_nodes) {
                    stop = true;
                    break;
                }

                nodes_explored += local_nodes - last_local_node_count;
                last_local_node_count = local_nodes;
                if nodes_explored >= plunge_limit as i64 || round_end.over() {
                    break;
                }
                if self.backtrack_plunge(worker, lp) {
                    break;
                }
                if let NodeHeuristics::Serial { heur_iters, sb_iters, .. } = &mut self.heuristics {
                    let stats = worker.state.search_mut().take_statistics();
                    let c = worker.context.cliques.as_mut().unwrap();
                    stats.merge(c.progress, c.updates.pruned_treeweight, heur_iters, sb_iters);
                    worker.context.heur_iters = **heur_iters;
                    worker.context.sb_iters = **sb_iters;
                    worker.display(lp);
                    last_local_node_count = 0;
                }
            }
            nodes_explored += worker.state.search().nnodes - last_local_node_count;
            total_nodes_explored += nodes_explored;
            self.assign_early_termination(worker);
            if worker.state.lp_stop.is_some() || worker.state.early_termination {
                stop = true;
            }
            worker.with_search(|search, worker| search.stash_open_nodes(worker, lp));
            if total_nodes_explored >= node_lim as i64 || stop || round_end.over() {
                break;
            }
        }
        if worker.search().has_node() {
            let (lp, mut active) = round.search(solver, worker);
            active.with_search(|search, worker| search.stash_open_nodes(worker, lp));
        }
        let count_tree_weight = worker.search().count_tree_weight;
        for j in worker.prep_node_idx..worker.prepared_nodes.len() {
            let node = std::mem::take(&mut worker.prepared_nodes[j]);
            worker.processed_nodes.push((node, count_tree_weight));
        }
        worker.prepared_nodes.clear();
        worker.prep_node_idx = 0;
        round_end.done.fetch_add(1, Ordering::Relaxed);
        stalls
    }
}

impl ActiveWorker<'_> {
    fn display(&mut self, lp: &HighsLpRelaxation) {
        let Some(c) = &mut self.context.cliques else { return };
        c.progress.print_display_line(self.context.solver.serial(), c.updates.nodequeue, *c.updates.pruned_treeweight,
            lp.num_rows(), self.cutpool.get_num_cuts(), self.conflicts.get_num_conflicts(), kSolutionSourceNone);
    }
}

impl RunState {
    fn worker_vote(&self, ms: &HighsMipSolver, md: &HighsMipSolverData, worker: &HighsMipWorker, node_lim: HighsInt) -> RestartVote {
        if node_lim == self.max_nodes_per_worker_lim {
            // Need to spoof tree weight
            let mut curr_tree_weight = worker.search().treeweight;
            for node_treeweight_pair in &worker.processed_nodes {
                if node_treeweight_pair.1 && node_treeweight_pair.0.lower_bound > worker.optimality_limit {
                    curr_tree_weight += std_ldexp(1.0, (1 - node_treeweight_pair.0.depth) as i32);
                }
            }
            return self.check_restart(ms, md, worker, 1, curr_tree_weight);
        }
        RestartVote::kNoCheck
    }

    fn process_nodes(
        &self,
        ms: &HighsMipSolver,
        md: &mut HighsMipSolverData,
        active: usize,
        restarts: &mut [RestartVote],
        stall_nodes: &mut [HighsInt],
        skip_separation: bool,
        node_lim: HighsInt,
        plunge_limit: HighsInt,
        avgiter: f64,
    ) {
        // An external incumbent can prune the queue before node assignment.
        if active == 0 {
            return;
        }
        let iterlimit = ((10.0 * max_f(avgiter, md.avgrootlpiters)) as HighsInt)
            .max(10000).max(((3 * md.firstrootlpiters) / 2) as HighsInt);
        let full_batch = node_lim == self.max_nodes_per_worker_lim;
        let workers_to_end = if active > 1 && opportunistic(ms.options()) { (active / 2).max(4) } else { usize::MAX };
        let round_end = RoundEnd { done: AtomicUsize::new(0), workers_to_end };
        let round_end = &round_end;
        if !md.has_multiple_workers() {
            debug_assert_eq!(active, 1);
            let (mut round, worker, mut batch) = SeparationRound::serial(ms, md, false);
            stall_nodes[0] += batch.process_worker_nodes(RoundSolver::Serial(ms), &mut round, worker, skip_separation, node_lim, plunge_limit, iterlimit, full_batch, round_end);
            restarts[0] = self.worker_vote(ms, md, &md.workers[0], node_lim);
            return;
        }
        let mut results: Vec<_> = (0..active)
            .map(|_| (RefCell::new(ms.profiling().unwrap().for_worker(ms.submip)), None))
            .collect();
        ms.set_parallel_lock(md, true);
        // Node preparation assigns a contiguous prefix. Each job borrows one
        // worker and one result slot until the group joins.
        let jobs = SeparationRound::parallel_workers(ms, md, active).zip(&mut results)
            .map(|((worker, mut round, mut batch, inputs), (profile, result))| move || {
                let stalls = batch.process_worker_nodes(RoundSolver::Parallel(&inputs, profile), &mut round, worker, skip_separation, node_lim, plunge_limit, iterlimit, full_batch, round_end);
                *result = Some((stalls, highs_parallel::thread_num() as usize));
            });
        if active > 1 && !ms.options().mip_search_simulate_concurrency {
            TaskGroup::scope(|tasks| {
                for job in jobs {
                    tasks.spawn(job);
                }
            });
        } else {
            for mut job in jobs {
                job();
            }
        }
        ms.set_parallel_lock(md, false);
        for (i, (profile, result)) in results.into_iter().enumerate() {
            let (stalls, thread) = result.expect("worker finished before merge");
            ms.profiling().unwrap().merge_worker(&mut profile.into_inner(), thread);
            restarts[i] = self.worker_vote(ms, md, &md.workers[i], node_lim);
            stall_nodes[i] += stalls;
        }
    }
}
