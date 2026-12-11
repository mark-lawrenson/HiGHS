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
        todo!("HighsTerminator::clear")
    }
    pub fn initialise(&mut self, num_instance_: HighsInt, my_instance_: HighsInt, record_: *mut HighsModelStatus) {
        todo!("HighsTerminator::initialise")
    }
    pub fn concurrency(&self) -> HighsInt {
        todo!("HighsTerminator::concurrency")
    }
    pub fn terminate(&mut self) {
        todo!("HighsTerminator::terminate")
    }
    pub fn terminated(&self) -> bool {
        todo!("HighsTerminator::terminated")
    }
    pub fn termination_status(&self) -> HighsModelStatus {
        todo!("HighsTerminator::terminationStatus")
    }
    pub fn report(&self, log_options: &HighsLogOptions) {
        todo!("HighsTerminator::report")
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
        todo!("MipViolation::clear")
    }
    pub fn copy(&self, bound_violation_: &mut f64, row_violation_: &mut f64, integrality_violation_: &mut f64) {
        todo!("MipViolation::copy")
    }
    pub fn log(&self, log_options: &HighsLogOptions, objective_value: f64, source: &str) {
        todo!("MipViolation::log")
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
        todo!("HighsMipSolver::HighsMipSolver")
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
        todo!("HighsMipSolver::run")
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
    pub fn run_task<F: Fn(HighsInt) + Sync>(&self, f: F, tg: &mut TaskGroup, parallel_lock: bool, force_serial: bool, indices: &[HighsInt]) {
        if indices.is_empty() {
            return;
        }
        self.set_parallel_lock(parallel_lock);
        let spawn_tasks = !force_serial && indices.len() > 1 && !self.options().mip_search_simulate_concurrency;
        if spawn_tasks {
            todo!("HighsMipSolver::runTask: spawning tasks needs TaskGroup::spawn")
        }
        for &i in indices {
            f(i);
        }
        self.set_parallel_lock(false);
    }

    pub fn set_model(&mut self, model: &HighsLp) {
        self.model_ = model;
        self.solution_objective_ = kHighsInf;
    }

    pub fn cleanup_solve(&mut self) {
        todo!("HighsMipSolver::cleanupSolve")
    }

    pub fn solving_report(&self, solutionstatus: &str) {
        todo!("HighsMipSolver::solvingReport")
    }

    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        todo!("HighsMipSolver::runMipPresolve")
    }

    pub fn get_presolved_model(&self) -> &HighsLp {
        todo!("HighsMipSolver::getPresolvedModel")
    }

    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        todo!("HighsMipSolver::getPresolveStatus")
    }

    pub fn get_postsolve_stack(&self) -> HighsPostsolveStack {
        todo!("HighsMipSolver::getPostsolveStack")
    }

    pub fn callback_get_cut_pool(&self) {
        todo!("HighsMipSolver::callbackGetCutPool")
    }

    pub fn solution_feasible(
        &self,
        lp: &HighsLp,
        col_value: &[f64],
        pass_row_value: Option<&[f64]>,
        violation: &mut MipViolation,
        obj: &mut HighsCDouble,
    ) -> bool {
        todo!("HighsMipSolver::solutionFeasible")
    }

    pub fn initialise_terminator_record(&self, num_instance: HighsInt) -> Vec<HighsModelStatus> {
        todo!("HighsMipSolver::initialiseTerminatorRecord")
    }

    /// `initialiseTerminator(num_instance_ = 0, my_instance_ = kNoThreadInstance, record_ = nullptr)`.
    pub fn initialise_terminator(&mut self, num_instance_: HighsInt, my_instance_: HighsInt, record_: *mut HighsModelStatus) {
        todo!("HighsMipSolver::initialiseTerminator")
    }

    /// `initialiseTerminator(const HighsMipSolver& mip_solver)`.
    pub fn initialise_terminator_from(&mut self, mip_solver: &HighsMipSolver) {
        todo!("HighsMipSolver::initialiseTerminator")
    }

    pub fn terminate(&self) -> bool {
        self.termination_status_ != HighsModelStatus::kNotset
    }

    pub fn termination_status(&self) -> HighsModelStatus {
        self.termination_status_
    }

    pub fn set_parallel_lock(&self, lock: bool) {
        todo!("HighsMipSolver::setParallelLock")
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        todo!("HighsMipSolver::setProfiling")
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
    todo!("getGapString")
}

impl Drop for HighsMipSolver {
    fn drop(&mut self) {
        self.set_mipdata(None);
    }
}
