//! Port of `mip/HighsMipSolver.h` and `mip/HighsMipSolver.cpp`.
//!
//! The C++ references and pointers of `HighsMipSolver` (`callback_`,
//! `options_mip_`, `model_`, `orig_model_`, `rootbasis`, `pscostinit`,
//! `clqtableinit`, `implicinit`, `profiling_`) are raw pointers here, read
//! through accessors (`options()`, `model()`, ...). `mipdata_` is a box whose
//! data points back at the solver, so a solver must not move once
//! `mipdata_` is set.
use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_const::{HighsModelStatus, HighsPresolveStatus, HighsVarType, kHighsInf, kHighsOffString, kNoThreadInstance};
use crate::lp_data::h_struct::{HighsBasis, HighsObjectiveSolution, HighsProfiling};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::mip::highs_pseudocost::HighsPseudocostInitialization;
use crate::parallel::highs_parallel::{self, TaskGroup};
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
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
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_separation::SeparationRound;
use crate::mip::highs_search::NodeResult;
use crate::mip::mip_timer::*;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_integers::HighsIntegers;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct HighsTerminator {
    pub num_instance: HighsInt,
    pub my_instance: HighsInt,
    // SAFETY: an array of `num_instance` statuses shared by concurrent MIP
    // solvers, owned by whoever started them; null when there is none.
    pub record: *mut HighsModelStatus,
}

impl Default for HighsTerminator {
    fn default() -> Self {
        HighsTerminator { num_instance: 0, my_instance: kNoThreadInstance, record: std::ptr::null_mut() }
    }
}

impl HighsTerminator {
    pub fn clear(&mut self) {
        self.num_instance = 0;
        self.my_instance = kNoThreadInstance;
        self.record = std::ptr::null_mut();
    }
    pub fn initialise(&mut self, num_instance_: HighsInt, my_instance_: HighsInt, record_: *mut HighsModelStatus) {
        self.clear();
        self.num_instance = num_instance_;
        self.my_instance = my_instance_;
        self.record = record_;
    }
    pub fn concurrency(&self) -> HighsInt {
        self.num_instance
    }
    pub fn terminate(&mut self) {
        debug_assert!(!self.record.is_null());
        debug_assert!(self.my_instance < self.num_instance);
        // SAFETY: see the field.
        unsafe { *self.record.add(self.my_instance as usize) = HighsModelStatus::kHighsInterrupt };
    }
    pub fn terminated(&self) -> bool {
        // Declared but never defined in the C++, and never called.
        self.termination_status() != HighsModelStatus::kNotset
    }
    pub fn termination_status(&self) -> HighsModelStatus {
        debug_assert!(!self.record.is_null());
        for instance in 0..self.num_instance as usize {
            // SAFETY: see the field.
            let status = unsafe { *self.record.add(instance) };
            if status != HighsModelStatus::kNotset {
                return status;
            }
        }
        HighsModelStatus::kNotset
    }
    pub fn report(&self, log_options: &HighsLogOptions) {
        highs_log_user(log_options, HighsLogType::kInfo, "\nTerminator:        ");
        for instance in 0..self.num_instance as usize {
            // SAFETY: see the field.
            let status = unsafe { *self.record.add(instance) };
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
    pub fn copy(&self, bound_violation_: &mut f64, row_violation_: &mut f64, integrality_violation_: &mut f64) {
        *bound_violation_ = self.bound_violation;
        *row_violation_ = self.row_violation;
        *integrality_violation_ = self.integrality_violation;
    }
    pub fn log(&self, log_options: &HighsLogOptions, objective_value: f64, source: &str) {
        if log_options.log_dev_level > 0 {
            highs_log_dev(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "{} with objective {} has untransformed violations:\n",
                    source,
                    c_format_g(objective_value, 6)
                ),
            );
            if self.num_bound_violations != 0 {
                highs_log_dev(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   variable bound   ({}) with max of {} in column {}\n",
                        self.num_bound_violations as i32,
                        c_format_g(self.bound_violation, 4),
                        self.col_of_max_bound_violation as i32
                    ),
                );
            }
            if self.num_row_violations != 0 {
                highs_log_dev(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   constraint bound ({}) with max of {} in row {}\n",
                        self.num_row_violations as i32,
                        c_format_g(self.row_violation, 4),
                        self.row_of_max_row_violation as i32
                    ),
                );
            }
            if self.num_integrality_violations != 0 {
                highs_log_dev(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   integrality      ({}) with max of {} in column {}\n",
                        self.num_integrality_violations as i32,
                        c_format_g(self.integrality_violation, 4),
                        self.col_of_max_integrality_violation as i32
                    ),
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

pub struct HighsMipSolver {
    // SAFETY (all raw pointers below): they point at objects owned by the
    // caller of the MIP solve (Highs, or the MIP solver of a sub-MIP), which
    // outlive the solver, as the C++ references do.
    pub callback_: *mut HighsCallback,
    pub options_mip_: *const HighsOptions,
    pub model_: *const HighsLp,
    pub orig_model_: *const HighsLp,
    pub modelstatus_: HighsModelStatus,
    pub solution_: Vec<f64>,
    pub solution_objective_: f64,
    pub bound_violation_: f64,
    pub integrality_violation_: f64,
    pub row_violation_: f64,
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
    pub saved_objective_and_solution_: Vec<HighsObjectiveSolution>,

    pub submip: bool,
    pub submip_level: HighsInt,
    pub max_submip_level: HighsInt,
    pub rootbasis: *const HighsBasis,
    pub pscostinit: *const HighsPseudocostInitialization,
    pub clqtableinit: *const HighsCliqueTable,
    pub implicinit: *const HighsImplications,

    /// `std::unique_ptr<HighsMipSolverData>`: a pointer from `Box::into_raw`
    /// (null when unset), freed in `Drop` and by `set_mipdata`. The C++
    /// writes to `mipdata_->` through `const HighsMipSolver&` everywhere, so
    /// `mipdata_ptr` hands out the pointer; a reference taken through it must
    /// not outlive the next `set_mipdata`.
    pub mipdata_: *mut HighsMipSolverData,

    pub termination_status_: HighsModelStatus,
    pub terminator_: HighsTerminator,

    /// `mutable HighsTimer timer_`
    pub timer_: HighsTimer,
    pub profiling_: *mut HighsProfiling,
}

impl HighsMipSolver {
    /// `HighsMipSolver(callback, options, lp, solution, submip = false, submip_level = 0)`.
    pub fn new(
        callback: &mut HighsCallback,
        options: &HighsOptions,
        lp: &HighsLp,
        solution: &HighsSolution,
        submip: bool,
        submip_level: HighsInt,
    ) -> Self {
        let mut timer_ = HighsTimer::default();
        timer_.set_printf_flag(options.output_flag, options.log_to_console);
        let mut s = HighsMipSolver {
            callback_: callback,
            options_mip_: options,
            model_: lp,
            orig_model_: lp,
            modelstatus_: HighsModelStatus::kNotset,
            solution_: Vec::new(),
            solution_objective_: kHighsInf,
            // left uninitialised by the C++ constructor
            bound_violation_: 0.0,
            integrality_violation_: 0.0,
            row_violation_: 0.0,
            dual_bound_: 0.0,
            primal_bound_: 0.0,
            gap_: 0.0,
            node_count_: 0,
            total_lp_iterations_: 0,
            primal_dual_integral_: 0.0,
            improving_solution_file_: None,
            saved_objective_and_solution_: Vec::new(),
            submip,
            submip_level,
            max_submip_level: 0,
            rootbasis: std::ptr::null(),
            pscostinit: std::ptr::null(),
            clqtableinit: std::ptr::null(),
            implicinit: std::ptr::null(),
            mipdata_: std::ptr::null_mut(),
            termination_status_: HighsModelStatus::kNotset,
            terminator_: HighsTerminator::default(),
            timer_,
            profiling_: std::ptr::null_mut(),
        };
        debug_assert!(!submip || submip_level > 0);
        // Initialise empty terminator
        s.initialise_terminator(0, kNoThreadInstance, std::ptr::null_mut());
        debug_assert!(s.termination_status_ == HighsModelStatus::kNotset);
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
            violation.copy(&mut s.bound_violation_, &mut s.row_violation_, &mut s.integrality_violation_);
            s.solution_objective_ = quad_solution_objective_.to_f64();
            s.solution_ = solution.col_value.clone();
        }
        s
    }

    #[inline]
    pub fn options(&self) -> &HighsOptions {
        // SAFETY: see the field.
        unsafe { &*self.options_mip_ }
    }

    #[inline]
    pub fn model(&self) -> &HighsLp {
        // SAFETY: see the field.
        unsafe { &*self.model_ }
    }

    #[inline]
    pub fn orig_model(&self) -> &HighsLp {
        // SAFETY: see the field.
        unsafe { &*self.orig_model_ }
    }

    #[inline]
    pub fn callback(&self) -> &mut HighsCallback {
        // SAFETY: see the field; the C++ calls it through a non-const pointer
        // from const methods too.
        unsafe { &mut *self.callback_ }
    }

    #[inline]
    pub fn profiling(&self) -> Option<&mut HighsProfiling> {
        // SAFETY: see the field.
        unsafe { self.profiling_.as_mut() }
    }

    #[inline]
    pub fn mipdata(&self) -> &HighsMipSolverData {
        assert!(!self.mipdata_.is_null(), "mipdata_ is set");
        // SAFETY: see the field.
        unsafe { &*self.mipdata_ }
    }

    #[inline]
    pub fn mipdata_mut(&mut self) -> &mut HighsMipSolverData {
        assert!(!self.mipdata_.is_null(), "mipdata_ is set");
        // SAFETY: see the field.
        unsafe { &mut *self.mipdata_ }
    }

    /// The C++ `mipdata_.get()`: for writes through a shared solver.
    #[inline]
    pub fn mipdata_ptr(&self) -> *mut HighsMipSolverData {
        self.mipdata_
    }

    /// `mipdata_ = std::unique_ptr(...)`: frees the old data, if any.
    pub fn set_mipdata(&mut self, mipdata: Option<Box<HighsMipSolverData>>) {
        let old = std::mem::replace(&mut self.mipdata_, mipdata.map_or(std::ptr::null_mut(), Box::into_raw));
        if !old.is_null() {
            // SAFETY: it came from Box::into_raw and nothing else frees it.
            drop(unsafe { Box::from_raw(old) });
        }
    }

    pub fn run(&mut self) {
        let this: *mut HighsMipSolver = self;
        self.modelstatus_ = HighsModelStatus::kNotset;
        self.max_submip_level = std::cmp::max(self.submip_level, self.max_submip_level);
        // Start the timer local to HighsMipSolver - independent of the
        // timer passed from Highs as a pointer that's used in
        // HighsProfiling
        self.timer_.start(0);
        self.improving_solution_file_ = None;
        if !self.submip && !self.options().mip_improving_solution_file.is_empty() {
            self.improving_solution_file_ = std::fs::File::create(&self.options().mip_improving_solution_file).ok();
        }

        self.set_mipdata(Some(HighsMipSolverData::new(this)));
        debug_assert!(!self.profiling_.is_null());
        // SAFETY: the profiling of the Highs that runs this solve outlives it.
        let profiling = unsafe { &mut *self.profiling_ };
        // SAFETY: mipdata_ is set until the solver is dropped; the C++ reads
        // and writes it through a pointer as well.
        let md = self.mipdata_ptr();
        macro_rules! md {
            () => {{
                #[allow(unused_unsafe)]
                let r = unsafe { &mut *md };
                r
            }};
        }
        // The solve time clock shouldn't be running on entry
        debug_assert!(!profiling.running(kSolveTime, kChooseRecord));
        profiling.start(kPresolveTime, false);
        profiling.start(kMipClockInit, false);
        md!().init();
        profiling.stop(kMipClockInit);
        profiling.start(kMipClockRunPresolve, false);
        md!().run_mip_presolve(self.options().presolve_reduction_limit);
        profiling.stop(kMipClockRunPresolve);
        profiling.stop(kPresolveTime);
        let options: &HighsOptions = unsafe { &*self.options_mip_ };
        let log = &options.log_options;
        if profiling.mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - completed presolve\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        if self.modelstatus_ == HighsModelStatus::kNotset {
            // Time limit has been reached (in presolve)
            let ps = md!().presolve_status;
            if ps == HighsPresolveStatus::kTimeout {
                self.modelstatus_ = HighsModelStatus::kTimeLimit;
            } else if ps == HighsPresolveStatus::kOutOfMemory
                || ps == HighsPresolveStatus::kException
                || ps == HighsPresolveStatus::kMatrixValueError
            {
                // Handle failures in presolve
                if ps == HighsPresolveStatus::kOutOfMemory {
                    self.modelstatus_ = HighsModelStatus::kMemoryLimit;
                } else {
                    self.modelstatus_ = HighsModelStatus::kPresolveError;
                }
            }
        }
        if self.modelstatus_ != HighsModelStatus::kNotset {
            let mut presolve_status = self.modelstatus_;
            if presolve_status == HighsModelStatus::kInfeasible
                && self.solution_objective_ != kHighsInf
                && self.bound_violation_ <= options.mip_feasibility_tolerance
                && self.integrality_violation_ <= options.mip_feasibility_tolerance
                && self.row_violation_ <= options.mip_feasibility_tolerance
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
            if self.modelstatus_ == HighsModelStatus::kOptimal {
                // Model has been reduced to empty in presolve, so optimality
                // has been deduced
                md!().lower_bound = 0.0;
                md!().upper_bound = 0.0;
                let mut solution_objective = md!().transform_new_integer_feasible_solution(&[], true);
                if solution_objective == kHighsInf {
                    // Solution is not feasible (due to an error in presolve)
                    // so don't return a model status of
                    // HighsModelStatus::kOptimal!
                    self.modelstatus_ = HighsModelStatus::kSolveError;
                } else {
                    // Set solution_objective = -kHighsInf, which ensures
                    // that the incumbent is viewed as an improving solution
                    // in saveReportMipSolution
                    solution_objective = -kHighsInf;
                }
                // Pass solution_objective as new_upper_limit
                md!().save_report_mip_solution(solution_objective);
            }
            self.cleanup_solve();
            return;
        }

        profiling.start(kSolveTime, false);
        if profiling.mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - starting  setup\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        profiling.start(kMipClockRunSetup, false);
        md!().run_setup();
        profiling.stop(kMipClockRunSetup);
        if profiling.mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - completed setup\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        if md!().get_domain().infeasible() {
            self.cleanup_solve();
            return;
        }
        // Initialise master worker.
        {
            let d = md!();
            let lp: *mut HighsLpRelaxation = d.get_lp_mut();
            let dom: *mut HighsDomain = d.get_domain_mut();
            let cp: *mut HighsCutPool = d.get_cut_pool_mut();
            let cf: *mut HighsConflictPool = d.get_conflict_pool_mut();
            let ps: *mut HighsPseudocost = d.get_pseudo_cost_mut();
            let worker = HighsMipWorker::new(unsafe { &*this }, lp, dom, cp, cf, ps);
            d.workers.push(worker);
        }

        let master: *mut HighsMipWorker = &mut *md!().workers[0];

        'restart: loop {
            if self.modelstatus_ == HighsModelStatus::kNotset {
                // Check limits have not been reached before evaluating root
                // node
                if md!().check_limits(0) {
                    self.cleanup_solve();
                    return;
                }
                // Possibly query existence of an external solution
                if !self.submip {
                    md!().query_external_solution(self.solution_objective_, kExternalMipSolutionQueryOriginAfterSetup);
                }

                // Apply the trivial heuristics
                profiling.start(kMipClockTrivialHeuristics, false);
                let returned_model_status = md!().trivial_heuristics();
                profiling.stop(kMipClockTrivialHeuristics);
                if self.modelstatus_ == HighsModelStatus::kNotset
                    && returned_model_status == HighsModelStatus::kInfeasible
                {
                    // trivialHeuristics can spot trivial infeasibility, so
                    // act on it
                    self.modelstatus_ = returned_model_status;
                    self.cleanup_solve();
                    return;
                }
                // Apply the feasibility jump heuristic (if enabled)
                if options.mip_heuristic_run_feasibility_jump {
                    profiling.start(kMipClockFeasibilityJump, false);
                    let returned_model_status = md!().feasibility_jump();
                    profiling.stop(kMipClockFeasibilityJump);
                    if self.modelstatus_ == HighsModelStatus::kNotset
                        && returned_model_status == HighsModelStatus::kInfeasible
                    {
                        // feasibilityJump can spot trivial infeasibility, so
                        // act on it
                        self.modelstatus_ = returned_model_status;
                        self.cleanup_solve();
                        return;
                    }
                }
                // End of pre-root-node heuristics
                if profiling.mip_ && !self.submip {
                    highs_log_user(
                        log,
                        HighsLogType::kInfo,
                        &format!(
                            "MIP-Timing: {:>11} - starting evaluate root node\n",
                            c_format_g(self.timer_.read(0), 2)
                        ),
                    );
                }
                profiling.start(kMipClockEvaluateRootNode, false);
                md!().evaluate_root_node(unsafe { &mut *master });
                profiling.stop(kMipClockEvaluateRootNode);
                if self.terminate() {
                    self.modelstatus_ = self.termination_status();
                    self.cleanup_solve();
                    return;
                }
                if profiling.mip_ && !self.submip {
                    highs_log_user(
                        log,
                        HighsLogType::kInfo,
                        &format!(
                            "MIP-Timing: {:>11} - completed evaluate root node\n",
                            c_format_g(self.timer_.read(0), 2)
                        ),
                    );
                }
                // age 5 times to remove stored but never violated cuts after
                // root separation
                profiling.start(kMipClockPerformAging0, false);
                for _ in 0..5 {
                    md!().get_cut_pool_mut().perform_aging();
                }
                profiling.stop(kMipClockPerformAging0);
            }
            if md!().nodequeue.empty() || md!().check_limits(0) {
                self.cleanup_solve();
                return;
            }

            let best = md!().nodequeue.get_best_lower_bound();
            md!().update_lower_bound(best, true, true);
            md!().print_display_line(kSolutionSourceNone);

            let max_num_workers = self.get_max_num_workers();
            let mut st = RunState {
                ms: this,
                md,
                master,
                max_num_workers,
                num_workers: 1,
                // Maximum node processing budget for each worker in a batch
                // during parallel
                max_nodes_per_worker_lim: if max_num_workers > 1 { kMaxNodesPerWorker } else { 10000 },
                num_stall_nodes: 0,
                last_lb_leave: 0,
                num_queue_leaves: 0,
                num_huge_tree_estim: 0,
                num_nodes_last_check: md!().num_nodes,
                next_check: md!().num_nodes,
                treeweight_last_check: 0.0,
                upper_lim_last_check: md!().upper_limit,
                lower_bound_last_check: md!().lower_bound,
            };

            {
                let mw = unsafe { &mut *master };
                mw.reset_search();
                mw.reset_sepa();
                mw.upper_bound = md!().upper_bound;
                mw.upper_limit = md!().upper_limit;
                mw.optimality_limit = md!().optimality_limit;
            }
            st.destroy_old_workers();
            md!().debug_solution.register_domain(unsafe { &*master }.search().get_local_domain());

            profiling.start(kMipClockSearch, false);

            // Main solve loop
            let mut search_indices: Vec<HighsInt> = vec![0];
            search_indices.reserve(max_num_workers as usize);
            let mut worker_restart_votes: Vec<RestartVote> =
                vec![RestartVote::kNoCheck; self.get_max_num_workers() as usize];
            let mut stall_nodes_per_worker: Vec<HighsInt> = vec![0; self.get_max_num_workers() as usize];
            let mut root_node = true; // Don't separate the root node again
            let mut node_lim: HighsInt = if max_num_workers > 1 { 1 } else { st.max_nodes_per_worker_lim }; // ramp-up
            while !md!().nodequeue.empty() {
                // Possibly query existence of an external solution
                if !self.submip {
                    md!().query_external_solution(self.solution_objective_, kExternalMipSolutionQueryOriginBeforeDive);
                }

                // Update global pseudo-cost with worker information
                st.sync_global_pseudo_cost();

                // Get new candidate worker search indices
                st.get_search_indices_with_no_nodes(&mut search_indices, &mut worker_restart_votes);

                // Only update worker's pseudo-costs that have been assigned
                // a node
                st.reset_worker_pseudo_costs(search_indices.len());

                // Assign nodes to workers
                let mut limit_reached;
                if root_node {
                    let node = md!().nodequeue.pop_best_bound_node();
                    unsafe { &mut *master }.prepared_nodes.push(node);
                } else {
                    st.prepare_nodes(&search_indices);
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
                let avgiter = md!().get_lp().get_avg_solve_iters();
                st.process_nodes(
                    &search_indices,
                    &mut worker_restart_votes,
                    &mut stall_nodes_per_worker,
                    root_node,
                    node_lim,
                    100,
                    avgiter,
                );

                root_node = false;

                // Check if one worker sent an early global termination signal
                let early_termination_lp_iterations =
                    md!().worker_lp_iterations_stop.load(std::sync::atomic::Ordering::Relaxed);
                let mut early_terminated_worker: HighsInt = -1;
                if early_termination_lp_iterations != i64::MAX {
                    for &i in &search_indices {
                        let w = &md!().workers[i as usize];
                        if w.early_termination && w.search().lpiterations == early_termination_lp_iterations {
                            early_terminated_worker = i;
                            break;
                        }
                    }
                    debug_assert!(early_terminated_worker != -1);
                    if early_terminated_worker == -1 {
                        md!().worker_lp_iterations_stop.store(i64::MAX, std::sync::atomic::Ordering::Relaxed);
                        for &i in &search_indices {
                            md!().workers[i as usize].early_termination = false;
                        }
                    } else {
                        // Clear all buffered solve information from workers
                        // that are not the earliest to terminate
                        for &i in &search_indices {
                            if i == early_terminated_worker {
                                continue;
                            }
                            let worker = &mut *md!().workers[i as usize];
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
                    let worker: &mut HighsMipWorker = unsafe { &mut *(&mut *md!().workers[i as usize] as *mut _) };
                    if worker.get_global_domain().infeasible() {
                        infeasible = true;
                    }
                    profiling.start(kMipClockOpenNodesToQueue0, false);
                    debug_assert!(!worker.search().has_node());
                    let processed = std::mem::take(&mut worker.processed_nodes);
                    for (node, count) in processed {
                        let tmp_tree_weight = md!().nodequeue.emplace_node(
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
                    profiling.stop(kMipClockOpenNodesToQueue0);
                    worker.search_mut().flush_statistics(unsafe { &mut *this });
                    st.sync_sepa_stats(worker);
                    md!().heuristics.flush_statistics(unsafe { &mut *this }, worker);
                }

                if infeasible {
                    md!().nodequeue.clear();
                    md!().pruned_treeweight = HighsCDouble::from(1.0);
                    let ub = md!().upper_bound;
                    md!().update_lower_bound(min_f(kHighsInf, ub), true, true);
                    break;
                }

                st.sync_solutions();

                if early_terminated_worker == -1 {
                    let v = min_f(md!().upper_bound, md!().nodequeue.get_best_lower_bound());
                    md!().update_lower_bound(v, true, true);
                }

                limit_reached = md!().check_limits(0);
                if limit_reached || early_terminated_worker != -1 {
                    md!().print_display_line(kSolutionSourceNone);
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
                    if options.mip_max_stall_nodes != kHighsIInf
                        && st.num_stall_nodes >= std::cmp::max(1 as HighsInt, options.mip_max_stall_nodes) as i64
                    {
                        limit_reached = true;
                        self.modelstatus_ = HighsModelStatus::kSolutionLimit;
                        break;
                    }
                }
                if limit_reached {
                    break;
                }

                debug_assert!(!st.nodes_installed());

                // Sync global information
                profiling.start(kMipClockDomainPropagate, false);
                st.sync_pools(&search_indices);
                st.sync_global_domain(&search_indices);
                md!().propagate_global();
                profiling.stop(kMipClockDomainPropagate);

                profiling.start(kMipClockPruneInfeasibleNodes, false);
                {
                    let d = md!();
                    let ctx = d.implications.state(d.upper_limit, d.parallel_lock_active()).with_cliques(&d.cliquetable);
                    let feastol = d.feastol;
                    let pruned = d.nodequeue.prune_infeasible_nodes(ctx, &mut d.domains[0], feastol);
                    d.pruned_treeweight += pruned;
                }
                profiling.stop(kMipClockPruneInfeasibleNodes);

                if md!().get_domain().infeasible() {
                    md!().nodequeue.clear();
                    md!().pruned_treeweight = HighsCDouble::from(1.0);
                    let ub = md!().upper_bound;
                    md!().update_lower_bound(min_f(kHighsInf, ub), true, true);
                    md!().print_display_line(kSolutionSourceNone);
                    break;
                }

                let v = min_f(md!().upper_bound, md!().nodequeue.get_best_lower_bound());
                md!().update_lower_bound(v, true, true);
                md!().print_display_line(kSolutionSourceNone);

                if md!().nodequeue.empty() {
                    break;
                }

                // Reset global domain and sync worker's global domains.
                let spawn_more_workers =
                    st.num_workers < max_num_workers && md!().nodequeue.num_nodes() > st.num_workers as i64;
                let reset_workers = md!().has_multiple_workers();
                st.reset_global_domain(spawn_more_workers, reset_workers);

                for worker in md!().workers.iter() {
                    if worker.get_global_domain().infeasible() {
                        infeasible = true;
                        break;
                    }
                }
                if infeasible {
                    md!().nodequeue.clear();
                    md!().pruned_treeweight = HighsCDouble::from(1.0);
                    let ub = md!().upper_bound;
                    md!().update_lower_bound(min_f(kHighsInf, ub), true, true);
                    md!().print_display_line(kSolutionSourceNone);
                    break;
                }

                if node_lim == st.max_nodes_per_worker_lim && st.check_worker_restart_votes(&worker_restart_votes) {
                    continue 'restart;
                }

                if spawn_more_workers {
                    let new_max_num_workers =
                        std::cmp::min(md!().nodequeue.num_nodes() as HighsInt, max_num_workers);
                    md!().get_pseudo_cost_mut().remove_changed();
                    if st.num_workers == 1 {
                        st.construct_additional_worker_data(unsafe { &mut *master });
                    }
                    st.create_new_workers(new_max_num_workers - st.num_workers);
                    st.num_workers = new_max_num_workers;
                }
            }
            st.sync_solutions();
            profiling.stop(kMipClockSearch);

            drop(st);
            self.cleanup_solve();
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

    /// `runTask(f, tg, parallel_lock, force_serial, indices = {0})`.
    fn run_task(
        &self,
        f: &dyn Fn(HighsInt),
        parallel_lock: bool,
        force_serial: bool,
        indices: &[HighsInt],
    ) {
        if indices.is_empty() {
            return;
        }
        self.set_parallel_lock(parallel_lock);
        let tg = TaskGroup::new();
        let spawn_tasks = !force_serial && indices.len() > 1 && !self.options().mip_search_simulate_concurrency;
        /// The C++ captures `f` by reference in each task.
        struct SendFn(*const (dyn Fn(HighsInt) + 'static));
        // SAFETY: the tasks each touch their own worker, as in the C++, and
        // task_wait below returns only when every task has finished.
        unsafe impl Send for SendFn {}
        for &i in indices {
            if spawn_tasks {
                // SAFETY: f outlives the tasks (see SendFn).
                let fp = SendFn(unsafe {
                    std::mem::transmute::<*const (dyn Fn(HighsInt) + '_), *const (dyn Fn(HighsInt) + 'static)>(f)
                });
                tg.spawn(move || {
                    let fp = fp;
                    unsafe { (*fp.0)(i) }
                });
            } else {
                f(i);
            }
        }
        if spawn_tasks {
            tg.task_wait();
        }
        self.set_parallel_lock(false);
    }

    pub fn set_model(&mut self, model: &HighsLp) {
        self.model_ = model;
        self.solution_objective_ = kHighsInf;
    }

    pub fn cleanup_solve(&mut self) {
        // SAFETY: the profiling of the Highs that runs this solve outlives it.
        let profiling = unsafe { &mut *self.profiling_ };
        let md = self.mipdata_ptr();
        // SAFETY: mipdata_ is set while the solve runs.
        let mipdata = unsafe { &mut *md };
        for worker in &mipdata.workers {
            debug_assert!(worker.solutions_.is_empty());
        }
        if mipdata.terminator_active() {
            if mipdata.terminator_terminated() {
                // Indicate that this instance has been interrupted
                self.modelstatus_ = HighsModelStatus::kHighsInterrupt;
            } else if !self.submip {
                // When sub-MIPs call cleanupSolve(), they generally don't
                // have a termination criterion for the whole MIP solver
                //
                // Possibly allow sub-MIPs to terminate if the time limit is
                // reached
                //
                // No other instance has terminated, so terminate
                mipdata.terminator_terminate();
            }
        }

        // Force a final logging line
        mipdata.print_display_line(kSolutionSourceCleanup);
        // Stop the solve clock - which won't be running if presolve
        // determines the model status
        if profiling.running(kSolveTime, kChooseRecord) {
            profiling.stop(kSolveTime);
        }
        // Need to complete the calculation of P-D integral, checking for NO
        // gap change
        let (lb, ub) = (mipdata.lower_bound, mipdata.upper_bound);
        mipdata.update_primal_dual_integral(lb, lb, ub, ub, false, true);
        profiling.start(kPostsolveTime, false);

        if mipdata.unbounded_node_found.load(std::sync::atomic::Ordering::Relaxed)
            && (self.modelstatus_ == HighsModelStatus::kNotset || self.modelstatus_ == HighsModelStatus::kInfeasible)
        {
            self.modelstatus_ = if self.solution_objective_ != kHighsInf {
                HighsModelStatus::kUnbounded
            } else {
                HighsModelStatus::kUnboundedOrInfeasible
            };
            mipdata.lower_bound = -kHighsInf;
        }

        // SAFETY: see the field; detached from the borrow of self.
        let options: &HighsOptions = unsafe { &*self.options_mip_ };
        let havesolution = self.solution_objective_ != kHighsInf;
        let feasible;
        if havesolution {
            feasible = self.bound_violation_ <= options.mip_feasibility_tolerance
                && self.integrality_violation_ <= options.mip_feasibility_tolerance
                && self.row_violation_ <= options.mip_feasibility_tolerance;
            if feasible && mipdata.upper_bound == kHighsInf {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                let from_cleanup_solve = true;
                mipdata.check_add_solution(from_cleanup_solve);
                if self.modelstatus_ == HighsModelStatus::kInfeasible && mipdata.upper_bound != kHighsInf {
                    mipdata.lower_bound = mipdata.upper_bound;
                }
            }
        } else {
            feasible = false;
        }

        self.dual_bound_ = mipdata.lower_bound;
        if mipdata.objective_function.is_integral() {
            let scale = mipdata.objective_function.integral_scale();
            let rounded_lower_bound = (mipdata.lower_bound * scale - mipdata.feastol).ceil() / scale;
            self.dual_bound_ = max_f(self.dual_bound_, rounded_lower_bound);
        }
        self.dual_bound_ += self.model().offset_;
        self.primal_bound_ = mipdata.upper_bound + self.model().offset_;
        self.node_count_ = mipdata.num_nodes;
        self.total_lp_iterations_ = mipdata.total_lp_iterations;
        self.dual_bound_ = min_f(self.dual_bound_, self.primal_bound_);
        self.primal_dual_integral_ = mipdata.primal_dual_integral.value;

        // adjust objective sense in case of maximization problem
        if self.orig_model().sense_ == ObjSense::kMaximize {
            self.dual_bound_ = -self.dual_bound_;
            self.primal_bound_ = -self.primal_bound_;
        }

        if self.modelstatus_ == HighsModelStatus::kNotset || self.modelstatus_ == HighsModelStatus::kInfeasible {
            if feasible && havesolution {
                self.modelstatus_ = HighsModelStatus::kOptimal;
            } else {
                self.modelstatus_ = HighsModelStatus::kInfeasible;
            }
        }

        profiling.stop(kPostsolveTime);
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
            self.solving_report(solutionstatus);
        }

        debug_assert!(self.modelstatus_ != HighsModelStatus::kNotset);

        // fclose
        self.improving_solution_file_ = None;
    }

    pub fn solving_report(&self, solutionstatus: &str) {
        let options = self.options();
        let log = &options.log_options;
        let info = HighsLogType::kInfo;
        let gap_string = get_gap_string(self.gap_, self.primal_bound_, options);
        let mipdata = self.mipdata();
        // SAFETY: the profiling of the Highs that runs this solve outlives it.
        let profiling = unsafe { &mut *self.profiling_ };

        let timeless_log = options.timeless_log;
        highs_log_user(log, info, "\nSolving report\n");
        if !self.orig_model().model_name_.is_empty() {
            highs_log_user(log, info, &format!("  Model             {}\n", self.orig_model().model_name_));
        }
        highs_log_user(log, info, &format!("  Status            {}\n", util_model_status_to_string(self.modelstatus_)));
        if self.modelstatus_ != HighsModelStatus::kSolveError
            && self.modelstatus_ != HighsModelStatus::kMemoryLimit
            && self.modelstatus_ != HighsModelStatus::kPresolveError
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
                highs_log_user(log, info, &format!("  P-D integral      {:.2}\n", mipdata.primal_dual_integral.value));
            }
        }
        highs_log_user(log, info, &format!("  Solution status   {}\n", solutionstatus));
        if solutionstatus != "-" {
            highs_log_user(
                log,
                info,
                &format!("                    {} (objective)\n", c_format_g(self.solution_objective_, 12)),
            );
            if self.bound_violation_ != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!("                    {} (variable bound violation)\n", c_format_g(self.bound_violation_, 12)),
                );
            }
            if self.row_violation_ != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!("                    {} (constraint bound violation)\n", c_format_g(self.row_violation_, 12)),
                );
            }
            if self.integrality_violation_ != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!(
                        "                    {} (integrality violation)\n",
                        c_format_g(self.integrality_violation_, 12)
                    ),
                );
            }
        }
        if !timeless_log {
            let mut call_record = |clock: HighsInt| {
                let mip_time = profiling.read(clock, kMipRecord);
                let submip_time = profiling.read(clock, kSubMipRecord);
                let mip_calls = profiling.num_call(clock, kMipRecord);
                let submip_calls = profiling.num_call(clock, kSubMipRecord);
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
            call_record(kPresolveTime);
            call_record(kSolveTime);
            call_record(kPostsolveTime);
        }
        highs_log_user(
            log,
            info,
            &format!(
                "  Max sub-MIP depth {}\n  Nodes             {}\n",
                self.max_submip_level as i32, mipdata.num_nodes as u64
            ),
        );
        if mipdata.total_repair_lp != 0 {
            highs_log_user(
                log,
                info,
                &format!(
                    "  Repair LPs        {} ({} feasible; {} iterations)\n",
                    mipdata.total_repair_lp as u64,
                    mipdata.total_repair_lp_feasible as u64,
                    mipdata.total_repair_lp_iterations as u64
                ),
            );
        } else {
            highs_log_user(log, info, "  Repair LPs        0\n");
        }
        highs_log_user(log, info, &format!("  LP iterations     {}\n", mipdata.total_lp_iterations as u64));
        if mipdata.total_lp_iterations != 0 {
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

    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        let this: *mut HighsMipSolver = self;
        self.set_mipdata(Some(HighsMipSolverData::new(this)));
        self.mipdata_mut().init();
        self.mipdata_mut().run_mip_presolve(presolve_reduction_limit);
    }

    pub fn get_presolved_model(&self) -> &HighsLp {
        &self.mipdata().presolved_model
    }

    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        self.mipdata().presolve_status
    }

    pub fn get_postsolve_stack(&self) -> HighsPostsolveStack {
        self.mipdata().post_solve_stack.clone()
    }

    pub fn callback_get_cut_pool(&self) {
        let callback = self.callback();
        debug_assert!(callback.user_callback.is_some());
        debug_assert!(callback.callback_active(kCallbackMipGetCutPool));
        callback.clear_highs_callback_output();
        let data_out = &mut callback.data_out;

        let mut cut_matrix = HighsSparseMatrix::default();
        self.mipdata().get_lp().get_cut_pool(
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

        let interrupt = self.mipdata().interrupt_from_callback_with_data(
            kCallbackMipGetCutPool,
            self.solution_objective_,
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
        violation.clear();
        let mip_feasibility_tolerance = self.options().mip_feasibility_tolerance;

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

    pub fn initialise_terminator_record(&self, num_instance: HighsInt) -> Vec<HighsModelStatus> {
        vec![HighsModelStatus::kNotset; num_instance as usize]
    }

    /// `initialiseTerminator(num_instance_ = 0, my_instance_ = kNoThreadInstance, record_ = nullptr)`.
    pub fn initialise_terminator(&mut self, num_instance_: HighsInt, my_instance_: HighsInt, record_: *mut HighsModelStatus) {
        self.termination_status_ = HighsModelStatus::kNotset;
        self.terminator_.clear();
        self.terminator_.initialise(num_instance_, my_instance_, record_);
    }

    /// `initialiseTerminator(const HighsMipSolver& mip_solver)`.
    pub fn initialise_terminator_from(&mut self, mip_solver: &HighsMipSolver) {
        self.terminator_.clear();
        let other = mip_solver.mipdata();
        if !other.terminator_active() {
            return;
        }
        debug_assert!(other.terminator_concurrency() > 0);
        self.initialise_terminator(
            other.terminator_concurrency(),
            other.terminator_my_instance(),
            mip_solver.terminator_.record,
        );
    }

    pub fn terminate(&self) -> bool {
        self.termination_status_ != HighsModelStatus::kNotset
    }

    pub fn termination_status(&self) -> HighsModelStatus {
        self.termination_status_
    }

    pub fn set_parallel_lock(&self, lock: bool) {
        // SAFETY: the C++ writes mipdata_ from this const method; no
        // reference into it is held across this call.
        let mipdata = unsafe { &mut *self.mipdata_ptr() };
        if !mipdata.has_multiple_workers() {
            return;
        }
        mipdata.parallel_lock = lock;
        for conflictpool in mipdata.conflictpools.iter_mut() {
            conflictpool.set_age_lock(lock);
        }
        mipdata.cliquetable.set_allow_parallel(!lock && !self.submip);
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        debug_assert!(!profiling.is_null());
        self.profiling_ = profiling;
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
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `HighsPseudocost(const HighsMipSolver&)`.
pub fn new_pseudocost(mipsolver: &HighsMipSolver) -> Box<HighsPseudocost> {
    let mut pc = Box::new(HighsPseudocost::with_num_col(mipsolver.num_col(), mipsolver.options().mip_pscost_minreliable));
    if !mipsolver.pscostinit.is_null() {
        // SAFETY: see the field.
        let init = unsafe { &*mipsolver.pscostinit };
        let stack = &mipsolver.mipdata().post_solve_stack;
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

impl Drop for HighsMipSolver {
    fn drop(&mut self) {
        self.set_mipdata(None);
    }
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

/// The locals and lambdas of the search loop of `HighsMipSolver::run`.
///
/// SAFETY (all raw pointers): the solver, its `mipdata_`, the master worker
/// (a box in `mipdata_.workers`) outlive this state, which
/// lives only inside `run`. The C++ lambdas capture the same objects by
/// reference.
struct RunState {
    ms: *mut HighsMipSolver,
    md: *mut HighsMipSolverData,
    master: *mut HighsMipWorker,
    max_num_workers: HighsInt,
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
    #[inline]
    fn ms(&self) -> &'static mut HighsMipSolver {
        // SAFETY: see the struct.
        unsafe { &mut *self.ms }
    }

    #[inline]
    fn md(&self) -> &'static mut HighsMipSolverData {
        // SAFETY: see the struct.
        unsafe { &mut *self.md }
    }

    #[inline]
    fn prof(&self) -> &mut HighsProfiling {
        debug_assert!(!self.md().parallel_lock_active());
        self.ms().profiling().expect("serial MIP profile")
    }

    #[inline]
    fn worker(&self, i: HighsInt) -> &'static mut HighsMipWorker {
        // SAFETY: see the struct; workers are boxed and do not move.
        unsafe { &mut *(&mut *self.md().workers[i as usize] as *mut HighsMipWorker) }
    }

    #[inline]
    fn options(&self) -> &'static HighsOptions {
        // SAFETY: see the field of the solver.
        unsafe { &*self.ms().options_mip_ }
    }

    fn destroy_old_workers(&mut self) {
        let md = self.md();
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

    fn create_new_workers(&mut self, num_new_workers: HighsInt) {
        if num_new_workers <= 0 {
            return;
        }
        let md = self.md();
        let ms = self.ms();
        let options = self.options();
        // Remove all cuts from non-global pool for copied LP
        md.lps.push(Box::new(HighsLpRelaxation::clone_from_other(md.get_lp())));
        md.lps.last_mut().unwrap().remove_worker_specific_rows();
        for i in 0..num_new_workers {
            if i != 0 {
                let copy = HighsLpRelaxation::clone_from_other(md.lps.last().unwrap());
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
            let cp: *mut HighsCutPool = &mut **md.cutpools.last_mut().unwrap();
            let cf: *mut HighsConflictPool = &mut **md.conflictpools.last_mut().unwrap();
            let dom: *mut HighsDomain = &mut **md.domains.last_mut().unwrap();
            // SAFETY: boxed pools and domains do not move.
            unsafe {
                (*dom).add_cutpool(&mut *cp);
                debug_assert!((*dom).get_domain_change_stack().is_empty());
                (*dom).add_conflict_pool(&mut *cf);
            }
            md.pseudocosts.push(new_pseudocost(ms));
            let lp: *mut HighsLpRelaxation = &mut **md.lps.last_mut().unwrap();
            let ps: *mut HighsPseudocost = &mut **md.pseudocosts.last_mut().unwrap();
            md.workers.push(HighsMipWorker::new(ms, lp, dom, cp, cf, ps));
            let worker: *mut HighsMipWorker = &mut **md.workers.last_mut().unwrap();
            // SAFETY: boxed LPs and workers do not move.
            unsafe {
                (*lp).set_mip_worker(&mut *worker);
                (*lp).notify_cut_pools_lp_copied(1);
                (*worker).randgen.initialise(options.random_seed as u32 + md.workers.len() as u32 - 1);
                md.debug_solution.register_domain((*worker).search().get_local_domain());
            }
        }
    }

    /// Use case: Change pointers in master worker to local copies of global
    /// info
    fn construct_additional_worker_data(&mut self, worker: &mut HighsMipWorker) {
        let md = self.md();
        let ms = self.ms();
        let options = self.options();
        debug_assert!(md.cutpools.len() == 1 && md.conflictpools.len() == 1);
        debug_assert!(std::ptr::eq(worker as *const HighsMipWorker, &*md.workers[0]));
        md.cutpools.push(Box::new(HighsCutPool::new(
            ms.num_col(),
            options.mip_pool_age_limit,
            options.mip_pool_soft_limit,
            1,
        )));
        worker.set_cut_pool(&mut **md.cutpools.last_mut().unwrap());
        md.conflictpools.push(Box::new(HighsConflictPool::new(
            5 * options.mip_pool_age_limit,
            options.mip_pool_soft_limit,
        )));
        worker.set_conflict_pool(&mut **md.conflictpools.last_mut().unwrap());
        md.domains.push(HighsDomain::clone_boxed(md.get_domain(), md.locked_pools()));
        worker.set_global_domain(&mut **md.domains.last_mut().unwrap());
        worker.get_global_domain().add_cutpool(worker.get_cut_pool());
        debug_assert!(worker.get_global_domain().get_domain_change_stack().is_empty());
        worker.get_global_domain().add_conflict_pool(worker.get_conflict_pool());
        md.pseudocosts.push(new_pseudocost(ms));
        worker.set_pseudocost(&mut **md.pseudocosts.last_mut().unwrap());
        let wp: *mut HighsMipWorker = worker;
        // SAFETY: the worker is boxed and does not move.
        worker.get_lp_relaxation().set_mip_worker(unsafe { &mut *wp });
        worker.reset_search();
        worker.reset_sepa();
    }

    fn sync_solutions(&mut self) {
        let md = self.md();
        // Note: Upper bound / limit of workers updated via addIncumbent
        for i in 0..md.workers.len() {
            let worker = self.worker(i as HighsInt);
            let sols = std::mem::take(&mut worker.solutions_);
            for sol in &sols {
                md.add_incumbent(&sol.0, sol.1, sol.2, true, false);
            }
            worker.solutions_.clear();
        }
    }

    fn sync_pools(&mut self, indices: &[HighsInt]) {
        let md = self.md();
        if !md.has_multiple_workers() || md.parallel_lock_active() {
            return;
        }
        for &i in indices {
            let worker = self.worker(i);
            worker.get_conflict_pool().sync_conflict_pool(md.get_conflict_pool_mut());
            worker.get_cut_pool().sync_cut_pool(self.ms(), md.get_cut_pool_mut());
        }
        md.get_cut_pool_mut().perform_aging();
        md.get_conflict_pool_mut().perform_aging(false);
    }

    fn sync_global_domain(&mut self, indices: &[HighsInt]) {
        let md = self.md();
        if !md.has_multiple_workers() {
            return;
        }
        for &i in indices {
            let worker = self.worker(i);
            let domchgstack = worker.get_global_domain().get_domain_change_stack().clone();
            for domchg in &domchgstack {
                let c = domchg.column as usize;
                if (domchg.boundtype == HighsBoundType::kLower && domchg.boundval > md.get_domain().col_lower_[c])
                    || (domchg.boundtype == HighsBoundType::kUpper && domchg.boundval < md.get_domain().col_upper_[c])
                {
                    let (domain, ctx) = md.domain_for_propagation();
                    domain.change_bound(ctx, *domchg, Reason::unspecified());
                }
            }
        }
    }

    fn do_reset_worker_domain(&self, i: HighsInt) {
        let md = self.md();
        let worker = self.worker(i);
        for domchg in md.get_domain().get_domain_change_stack().iter() {
            worker.get_global_domain().change_bound(md.propagation(), *domchg, Reason::unspecified());
            if worker.get_global_domain().infeasible() {
                return;
            }
        }
        if cfg!(debug_assertions) {
            for col in 0..self.ms().num_col() as usize {
                debug_assert!(md.get_domain().col_lower_[col] == worker.get_global_domain().col_lower_[col]);
                debug_assert!(md.get_domain().col_upper_[col] == worker.get_global_domain().col_upper_[col]);
            }
        }
        worker.get_global_domain().set_domain_change_stack(md.propagation(), &[]);
        // Warning: Resetting local domain cannot be done in parallel
        // (changes propagationDomains of main pool)
        worker.search_mut().reset_local_domain();
        worker.get_global_domain().clear_changed_cols();
    }

    fn reset_global_domain(&mut self, force: bool, reset_workers: bool) {
        let md = self.md();
        // if global propagation found bound changes, we update the domain
        if !md.get_domain().get_changed_cols().is_empty() || force {
            self.prof().start(kMipClockUpdateLocalDomain, false);
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kInfo,
                &format!("added {} global bound changes\n", md.get_domain().get_changed_cols().len() as HighsInt),
            );
            let state = md.implications.state(md.upper_limit, md.parallel_lock_active());
            md.cliquetable.cleanup_fixed(state, &mut md.domains[0]);
            if md.has_multiple_workers() && reset_workers {
                // Sync worker domains here. cleanupFixed might have found
                // extra changes
                for i in 0..self.num_workers {
                    self.do_reset_worker_domain(i);
                }
            }
            let changed: Vec<HighsInt> = md.get_domain().get_changed_cols().clone();
            for col in changed {
                md.implications.cleanup_varbounds(col);
            }

            let (domain, ctx) = md.domain_for_propagation();
            domain.set_domain_change_stack(ctx, &[]);
            if !md.has_multiple_workers() {
                // SAFETY: see the struct.
                unsafe { &mut *self.master }.search_mut().reset_local_domain();
            }
            md.get_domain_mut().clear_changed_cols();
            md.remove_fixed_indices();
            self.prof().stop(kMipClockUpdateLocalDomain);
        }
    }

    fn sync_global_pseudo_cost(&mut self) {
        let md = self.md();
        if !md.has_multiple_workers() {
            return;
        }
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        for worker in workers {
            global.flush_pseudo_cost(worker);
        }
    }

    fn reset_worker_pseudo_costs(&mut self, active: usize) {
        let md = self.md();
        if !md.has_multiple_workers() {
            return;
        }
        // get_search_indices_with_no_nodes assigns the first `active` workers.
        // In multi-worker mode even the master has its own copy after slot 0.
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        reset_pseudo_costs(global, &mut workers[..active], self.options().mip_search_simulate_concurrency);
    }

    fn nodes_installed(&self) -> bool {
        self.md().workers.iter().any(|w| w.search().has_node())
    }

    fn check_restart(&self, worker: &HighsMipWorker, mut num_worker_votes: HighsInt, curr_tree_weight: HighsCDouble) -> RestartVote {
        let md = self.md();
        let ms = self.ms();
        let options = self.options();
        let n_nodes = worker.search().nnodes + md.num_nodes;
        if !ms.submip && n_nodes >= self.next_check && options.mip_allow_restart {
            let n_tree_restarts = md.num_restarts - md.num_restarts_root;
            let tree_weight = curr_tree_weight + md.pruned_treeweight;
            let curr_node_estim = (self.num_nodes_last_check - md.num_nodes_before_run) as f64
                + (n_nodes - self.num_nodes_last_check) as f64 * (HighsCDouble::from(1.0) - tree_weight).to_f64()
                    / max_f((tree_weight - self.treeweight_last_check).to_f64(), md.epsilon);

            let mut do_restart = false;

            let mut active_integer_ratio = 1.0 - md.percentage_inactive_integers() / 100.0;
            active_integer_ratio *= active_integer_ratio;
            let mut huge_tree = false;

            if !do_restart {
                let mut gap_reduction = 1.0;
                if worker.upper_limit != kHighsInf {
                    let old_gap = self.upper_lim_last_check - self.lower_bound_last_check;
                    let new_gap = worker.upper_limit - md.lower_bound;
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
                    (md.num_leaves + worker.search().nleaves - md.num_leaves_before_run) / 1000;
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

    fn perform_restart(&mut self) {
        highs_log_user(&self.options().log_options, HighsLogType::kInfo, "\nRestarting search from the root node\n");
        self.md().perform_restart();
        self.prof().stop(kMipClockSearch);
    }

    fn check_worker_restart_votes(&mut self, votes: &[RestartVote]) -> bool {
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
        let mut forced_restart = false;
        if self.options().mip_allow_restart && num_voters >= 2 && num_restart_votes as f64 / num_voters as f64 >= 0.25 {
            forced_restart = true;
        }
        // Force a restart if enough individual workers vote for it
        if forced_restart {
            self.perform_restart();
            return true;
        }
        // Using joint information after workers are synced, query a restart
        // SAFETY: see the struct.
        let master = unsafe { &*self.master };
        let vote = self.check_restart(
            master,
            (num_restart_votes + num_huge_tree_votes + 2) / 2,
            master.search().treeweight,
        );
        if vote == RestartVote::kWouldRestart {
            self.perform_restart();
            return true;
        }

        // Update the appropriate values in case of no restart
        let md = self.md();
        if vote == RestartVote::kHugeTree {
            self.next_check = md.num_nodes + 100;
            self.num_huge_tree_estim += (num_restart_votes + num_huge_tree_votes + 2) / 2;
        } else if vote == RestartVote::kNoHugeTree {
            self.num_huge_tree_estim = 0;
            self.treeweight_last_check = md.pruned_treeweight.to_f64();
            self.num_nodes_last_check = md.num_nodes;
            self.upper_lim_last_check = md.upper_limit;
            self.lower_bound_last_check = md.lower_bound;
        }
        false
    }

    fn get_search_indices_with_no_nodes(&mut self, indices: &mut Vec<HighsInt>, restarts: &mut [RestartVote]) {
        indices.clear();
        restarts.fill(RestartVote::kNoCheck);
        let num_search_workers = std::cmp::min(self.num_workers, self.md().nodequeue.num_active_nodes() as HighsInt);

        for i in 0..num_search_workers {
            debug_assert!(!self.worker(i).search().has_node());
            indices.push(i);
            self.worker(i).set_allow_heuristics(true);
        }
    }

    fn prepare_nodes(&mut self, indices: &[HighsInt]) {
        let md = self.md();
        let num_nodes_per_worker =
            if indices.len() > 1 && md.nodequeue.num_active_nodes() as usize >= 2 * indices.len() { 2 } else { 1 };
        for j in 0..num_nodes_per_worker {
            for &i in indices {
                if (indices.len() == 1 && self.num_queue_leaves - self.last_lb_leave >= 10)
                    || (indices.len() > 1 && i == 0 && j == 0)
                {
                    let node = md.nodequeue.pop_best_bound_node();
                    self.worker(i).prepared_nodes.push(node);
                    self.last_lb_leave = self.num_queue_leaves;
                } else {
                    let best_bound_node_stack_size = md.nodequeue.get_best_bound_domchg_stack_size();
                    let best_bound_node_lb = md.nodequeue.get_best_lower_bound();
                    let node = md.nodequeue.pop_best_node();
                    self.worker(i).prepared_nodes.push(node);
                    let next_node = self.worker(i).prepared_nodes.last().unwrap();
                    if next_node.lower_bound == best_bound_node_lb
                        && next_node.domchgstack.len() as HighsInt == best_bound_node_stack_size
                    {
                        self.last_lb_leave = self.num_queue_leaves;
                    }
                }
                self.num_queue_leaves += 1;
            }
        }
    }

    fn evaluate_node(&self, i: HighsInt) -> bool {
        let md = self.md();
        if !md.parallel_lock_active() {
            self.prof().start(kMipClockEvaluateNode1, false);
        }
        let worker = self.worker(i);
        if worker.search_mut().evaluate_node() == NodeResult::kSubOptimal {
            worker.search_mut().stash_current_node();
            if !md.parallel_lock_active() {
                self.prof().stop(kMipClockEvaluateNode1);
            }
            return true;
        }
        if !md.parallel_lock_active() {
            self.prof().stop(kMipClockEvaluateNode1);
        }
        false
    }

    fn assign_early_termination(&self, worker: &mut HighsMipWorker) {
        let md = self.md();
        if worker.get_global_domain().infeasible() || md.lower_bound > worker.get_optimality_limit() {
            md.update_worker_early_termination(worker);
        }
    }

    fn prune_node(&self, i: HighsInt, infeasible: &mut bool) -> bool {
        debug_assert!(!*infeasible);
        let md = self.md();
        if !md.parallel_lock_active() {
            self.prof().start(kMipClockNodePrunedLoop, false);
        }
        let mut pruned = false;
        let worker = self.worker(i);
        if worker.search().current_node_pruned() {
            worker.search_mut().backtrack(true);
            worker.get_global_domain().propagate(worker.get_mip_solver().mipdata().propagation());
            pruned = true;
            *worker.search_mut().get_local_nodes() += 1;
            *worker.search_mut().get_local_leaves() += 1;
            if worker.get_global_domain().infeasible() {
                self.assign_early_termination(worker);
                *infeasible = true;
            }
        }
        if !md.parallel_lock_active() {
            self.prof().stop(kMipClockNodePrunedLoop);
        }
        pruned
    }

    fn separate_and_store_basis(&self, i: HighsInt, infeasible: &mut bool) {
        let md = self.md();
        let worker = self.worker(i);
        if self.options().mip_allow_cut_separation_at_nodes {
            if !md.parallel_lock_active() {
                self.prof().start(kMipClockNodeSearchSeparation, false);
            }
            let localdom = worker.search_ptr_.as_mut().unwrap().get_local_domain_mut();
            SeparationRound::new(self.ms(), md, i as usize, worker.upper_limit, false).separate(
                &mut worker.separation, localdom, &mut worker.randgen, &mut worker.sepa_stats, worker.optimality_limit,
            );
            if !md.parallel_lock_active() {
                self.prof().stop(kMipClockNodeSearchSeparation);
            }
        } else {
            worker.get_cut_pool().perform_aging();
        }

        if worker.get_global_domain().infeasible() {
            worker.search_mut().cutoff_node();
            worker.search_mut().stash_open_nodes();
            self.assign_early_termination(worker);
            *infeasible = true;
            return;
        }

        let lpst = worker.get_lp_relaxation().get_status();
        if lpst != LpStatus::kError && lpst != LpStatus::kNotSet {
            worker.get_lp_relaxation().store_basis();
        }

        let basis = worker.get_lp_relaxation().get_stored_basis();
        let consistent = match &basis {
            Some(b) => is_basis_consistent(worker.get_lp_relaxation().get_lp(), b),
            None => false,
        };
        if !consistent {
            let mut b = md.firstrootbasis.clone();
            b.row_status.resize(worker.get_lp_relaxation().num_rows() as usize, HighsBasisStatus::kBasic);
            worker.get_lp_relaxation().set_stored_basis(Some(Arc::new(b)));
        }
    }

    fn backtrack_plunge(&self, i: HighsInt) -> bool {
        let md = self.md();
        if !md.parallel_lock_active() {
            self.prof().start(kMipClockBacktrackPlunge, false);
        }
        let worker = self.worker(i);
        let backtrack_plunge = worker.search_mut().backtrack_plunge();
        if !md.parallel_lock_active() {
            self.prof().stop(kMipClockBacktrackPlunge);
        }

        if !backtrack_plunge {
            return true;
        }

        debug_assert!(worker.search().has_node());

        if worker.get_conflict_pool().get_num_conflicts() > self.options().mip_pool_soft_limit {
            worker.get_conflict_pool().perform_aging(false);
        }
        false
    }

    fn run_heuristics(&self, i: HighsInt, infeasible: &mut bool) -> bool {
        let md = self.md();
        let options = self.options();
        let worker = self.worker(i);
        let pla = md.parallel_lock_active();
        if !pla {
            self.prof().start(kMipClockDiveEvaluateNode, false);
        }
        let evaluate_node_result = worker.search_mut().evaluate_node();
        if !pla {
            self.prof().stop(kMipClockDiveEvaluateNode);
        }

        if evaluate_node_result == NodeResult::kSubOptimal {
            return true;
        }

        if worker.search().current_node_pruned() {
            *worker.search_mut().get_local_leaves() += 1;
            return false;
        }

        let pla = md.parallel_lock_active();
        if !pla {
            self.prof().start(kMipClockDivePrimalHeuristics, false);
        }
        if md.incumbent.is_empty() {
            if !md.parallel_lock_active() {
                self.prof().start(kMipClockDiveRandomizedRounding, false);
            }
            let sol = worker.get_lp_relaxation().get_lp_solver().get_solution().col_value.clone();
            md.heuristics.randomized_rounding(worker, &sol);
            if !md.parallel_lock_active() {
                self.prof().stop(kMipClockDiveRandomizedRounding);
            }
        }
        if md.incumbent.is_empty() {
            if options.mip_heuristic_run_rens {
                if !md.parallel_lock_active() {
                    self.prof().start(kMipClockDiveRens, false);
                }
                let sol = worker.get_lp_relaxation().get_lp_solver().get_solution().col_value.clone();
                md.heuristics.RENS(worker, &sol);
                if !md.parallel_lock_active() {
                    self.prof().stop(kMipClockDiveRens);
                }
            }
        } else if options.mip_heuristic_run_rins {
            if !md.parallel_lock_active() {
                self.prof().start(kMipClockDiveRins, false);
            }
            let sol = worker.get_lp_relaxation().get_lp_solver().get_solution().col_value.clone();
            md.heuristics.RINS(worker, &sol);
            if !md.parallel_lock_active() {
                self.prof().stop(kMipClockDiveRins);
            }
        }

        if !md.parallel_lock_active() {
            self.prof().stop(kMipClockDivePrimalHeuristics);
        }

        if worker.get_global_domain().infeasible() {
            *infeasible = true;
        }
        false
    }

    fn dive(&self, i: HighsInt, node_lim: HighsInt) -> bool {
        let md = self.md();
        let worker = self.worker(i);
        let dive_node_lim =
            if node_lim == kHighsIInf { i64::MAX } else { worker.search().nnodes + node_lim as i64 };
        if !worker.search().current_node_pruned() {
            if !md.parallel_lock_active() {
                self.prof().start(kMipClockTheDive, false);
            }
            let search_dive_result = worker.search_mut().dive(dive_node_lim);
            if !md.parallel_lock_active() {
                self.prof().stop(kMipClockTheDive);
            }
            if search_dive_result == NodeResult::kSubOptimal {
                return true;
            }
            *worker.search_mut().get_local_leaves() += 1;
        }
        node_lim != kHighsIInf && worker.search().nnodes >= dive_node_lim
    }

    #[allow(unused_assignments)]
    fn process_worker_nodes(
        &self,
        i: HighsInt,
        skip_separation: bool,
        node_lim: HighsInt,
        plunge_limit: HighsInt,
        avgiter: f64,
    ) -> (RestartVote, HighsInt) {
        let md = self.md();
        let ms = self.ms();
        let worker = self.worker(i);
        let mut stalls = 0;
        worker.prep_node_idx = 0;
        let mut total_nodes_explored: i64 = 0;
        let mut consider_heuristics = true;
        let mut stop = false;
        while worker.prep_node_idx != worker.prepared_nodes.len() {
            let mut nodes_explored: i64 = 0;
            let mut last_local_node_count = *worker.search_mut().get_local_nodes();
            let node = std::mem::take(&mut worker.prepared_nodes[worker.prep_node_idx]);
            worker.search_mut().install_node(node);
            worker.prep_node_idx += 1;
            if worker.search().get_current_estimate() >= worker.upper_limit {
                stalls += 1;
            }
            if !skip_separation {
                self.evaluate_node(i);
                self.assign_early_termination(worker);
                if self.prune_node(i, &mut stop) {
                    total_nodes_explored += 1;
                    if worker.early_termination {
                        stop = true;
                    }
                    if stop || total_nodes_explored >= node_lim as i64 {
                        break;
                    }
                    continue;
                }
                if stop || worker.search().check_limits(0) {
                    stop = true;
                    break;
                }
                if !md.parallel_lock_active() {
                    md.print_display_line(kSolutionSourceNone);
                }
                self.separate_and_store_basis(i, &mut stop);
                if stop {
                    break;
                }
            }
            worker.get_conflict_pool().perform_aging(false);
            let mut iterlimit: HighsInt = (10.0 * max_f(avgiter, md.avgrootlpiters)) as HighsInt;
            iterlimit = std::cmp::max(
                std::cmp::max(10000 as HighsInt, iterlimit),
                ((3 * md.firstrootlpiters) / 2) as HighsInt,
            );
            worker.get_lp_relaxation().set_iteration_limit(iterlimit);
            loop {
                if consider_heuristics
                    && (skip_separation || node_lim == self.max_nodes_per_worker_lim)
                    && worker.get_allow_heuristics()
                    && md.more_heuristics_allowed()
                {
                    if self.run_heuristics(i, &mut stop) {
                        break;
                    }
                    if stop {
                        break;
                    }
                }
                consider_heuristics = false;
                if worker.get_global_domain().infeasible() {
                    stop = true;
                    break;
                }
                if self.dive(i, node_lim) {
                    break;
                }
                let local_nodes = *worker.search_mut().get_local_nodes();
                if worker.search().check_limits(local_nodes) {
                    stop = true;
                    break;
                }

                nodes_explored += *worker.search_mut().get_local_nodes() - last_local_node_count;
                last_local_node_count = *worker.search_mut().get_local_nodes();
                if nodes_explored >= plunge_limit as i64 {
                    break;
                }
                if self.backtrack_plunge(i) {
                    break;
                }
                if !md.parallel_lock_active() {
                    worker.search_mut().flush_statistics(ms);
                    md.print_display_line(kSolutionSourceNone);
                    last_local_node_count = 0;
                }
            }
            nodes_explored += *worker.search_mut().get_local_nodes() - last_local_node_count;
            total_nodes_explored += nodes_explored;
            self.assign_early_termination(worker);
            if worker.early_termination {
                stop = true;
            }
            worker.search_mut().stash_open_nodes();
            if total_nodes_explored >= node_lim as i64 || stop {
                break;
            }
        }
        if worker.search().has_node() {
            worker.search_mut().stash_open_nodes();
        }
        let count_tree_weight = worker.search().count_tree_weight;
        for j in worker.prep_node_idx..worker.prepared_nodes.len() {
            let node = std::mem::take(&mut worker.prepared_nodes[j]);
            worker.processed_nodes.push((node, count_tree_weight));
        }
        worker.prepared_nodes.clear();
        worker.prep_node_idx = 0;
        if node_lim == self.max_nodes_per_worker_lim {
            // Need to spoof tree weight
            let mut curr_tree_weight = worker.search().treeweight;
            for node_treeweight_pair in &worker.processed_nodes {
                if node_treeweight_pair.1 && node_treeweight_pair.0.lower_bound > worker.optimality_limit {
                    curr_tree_weight += std_ldexp(1.0, 1 - node_treeweight_pair.0.depth);
                }
            }
            return (self.check_restart(worker, 1, curr_tree_weight), stalls);
        }
        (RestartVote::kNoCheck, stalls)
    }

    fn process_nodes(
        &self,
        indices: &[HighsInt],
        restarts: &mut [RestartVote],
        stall_nodes: &mut [HighsInt],
        skip_separation: bool,
        node_lim: HighsInt,
        plunge_limit: HighsInt,
        avgiter: f64,
    ) {
        let mut results = vec![std::sync::OnceLock::new(); restarts.len()];
        if self.md().has_multiple_workers() {
            for &i in indices {
                let profile = self.prof().for_worker(self.ms().submip);
                self.md().lps[i as usize].worker_profile = Some(Arc::new(std::sync::Mutex::new(profile)));
            }
        }
        let process_worker_nodes = |i: HighsInt| {
            let result = self.process_worker_nodes(i, skip_separation, node_lim, plunge_limit, avgiter);
            let thread = highs_parallel::thread_num() as usize;
            results[i as usize].set((result, thread)).expect("one result per active worker");
        };
        self.ms().run_task(&process_worker_nodes, true, false, indices);
        for &i in indices {
            let i = i as usize;
            let ((vote, stalls), thread) = results[i].take().expect("worker finished before merge");
            if let Some(profile) = self.md().lps[i].worker_profile.take() {
                let mut profile = Arc::try_unwrap(profile).expect("temporary LPs dropped").into_inner().unwrap();
                self.prof().merge_worker(&mut profile, thread);
            }
            restarts[i] = vote;
            stall_nodes[i] += stalls;
        }
    }

    fn sync_sepa_stats(&self, worker: &mut HighsMipWorker) {
        let md = self.md();
        *md.cliquetable.get_num_neighbourhood_queries() += *worker.get_num_neighbourhood_queries();
        md.sepa_lp_iterations += *worker.get_sepa_lp_iterations();
        md.total_lp_iterations += *worker.get_sepa_lp_iterations();
        worker.reset_sepa_stats();
    }
}
