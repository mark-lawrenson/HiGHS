//! Port of `mip/HighsLpRelaxation.h` and `mip/HighsLpRelaxation.cpp`.
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutSet;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use std::sync::Arc;

/// `HighsLpRelaxation::Status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    kNotSet,
    kOptimal,
    kInfeasible,
    kUnscaledDualFeasible,
    kUnscaledPrimalFeasible,
    kUnscaledInfeasible,
    kUnbounded,
    kError,
}

/// `HighsLpRelaxation::LpRow::Origin` (an unscoped enum).
pub const kModel: HighsInt = 0;
pub const kCutPool: HighsInt = 1;

/// `HighsLpRelaxation::LpRow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LpRow {
    pub origin: HighsInt,
    pub index: HighsInt,
    pub age: HighsInt,
    pub cutpoolindex: HighsInt,
}

impl LpRow {
    pub fn cut(index: HighsInt, cutpoolindex: HighsInt) -> LpRow {
        LpRow { origin: kCutPool, index, age: 0, cutpoolindex }
    }
    pub fn model(index: HighsInt) -> LpRow {
        LpRow { origin: kModel, index, age: 0, cutpoolindex: -1 }
    }
    /// `get(mipsolver, len, inds, vals)`.
    pub fn get<'a>(&self, mipsolver: &'a HighsMipSolver) -> (&'a [HighsInt], &'a [f64]) {
        todo!("HighsLpRelaxation::LpRow::get")
    }
    pub fn get_row_len(&self, mipsolver: &HighsMipSolver) -> HighsInt {
        todo!("HighsLpRelaxation::LpRow::getRowLen")
    }
    pub fn is_integral(&self, mipsolver: &HighsMipSolver) -> bool {
        todo!("HighsLpRelaxation::LpRow::isIntegral")
    }
    pub fn get_max_abs_val(&self, mipsolver: &HighsMipSolver) -> f64 {
        todo!("HighsLpRelaxation::LpRow::getMaxAbsVal")
    }
}

pub struct HighsLpRelaxation {
    // SAFETY: the solver that owns the `mipdata_` holding this relaxation.
    pub mipsolver: *const HighsMipSolver,
    pub lpsolver: Highs,
    pub lprows: Vec<LpRow>,
    pub fractionalints: Vec<(HighsInt, f64)>,
    pub dualproofvals: Vec<f64>,
    pub dualproofinds: Vec<HighsInt>,
    pub dualproofbuffer: Vec<f64>,
    pub col_lb_buffer: Vec<f64>,
    pub col_ub_buffer: Vec<f64>,
    pub row_ep: HVector,
    pub row_ap: HighsSparseVectorSum,
    pub dualproofrhs: f64,
    pub hasdualproof: bool,
    pub objective: f64,
    pub basischeckpoint: Option<Arc<HighsBasis>>,
    pub currentbasisstored: bool,
    pub numlpiters: i64,
    pub last_age_call: i64,
    pub avg_solve_iters: f64,
    pub num_solved: i64,
    pub epochs: usize,
    pub max_num_fractional: HighsInt,
    pub status: Status,
    pub adjust_sym_branching_col: bool,
    pub solved_first_lp: bool,
    pub retrying_after_error: bool,
    // SAFETY: null, or the worker that currently uses this relaxation.
    pub worker_: *mut HighsMipWorker,
}

impl HighsLpRelaxation {
    pub fn new(mip: &HighsMipSolver) -> Self {
        todo!("HighsLpRelaxation::HighsLpRelaxation")
    }

    /// The C++ copy constructor.
    pub fn clone_from_other(other: &HighsLpRelaxation) -> Self {
        todo!("HighsLpRelaxation::HighsLpRelaxation(const HighsLpRelaxation&)")
    }

    #[inline]
    pub fn mipsolver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    fn store_dual_inf_proof(&mut self) {
        todo!("HighsLpRelaxation::storeDualInfProof")
    }
    fn store_dual_ub_proof(&mut self) {
        todo!("HighsLpRelaxation::storeDualUBProof")
    }
    fn check_dual_proof(&self) -> bool {
        todo!("HighsLpRelaxation::checkDualProof")
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        todo!("HighsLpRelaxation::setProfiling")
    }

    pub fn get_cut_pool(&self, num_col: &mut HighsInt, num_cut: &mut HighsInt, cut_lower: &mut Vec<f64>, cut_upper: &mut Vec<f64>, cut_matrix: &mut HighsSparseMatrix) {
        todo!("HighsLpRelaxation::getCutPool")
    }

    pub fn load_model(&mut self) {
        todo!("HighsLpRelaxation::loadModel")
    }

    /// `getRow(row, len, inds, vals)`.
    pub fn get_row(&self, row: HighsInt) -> (&[HighsInt], &[f64]) {
        debug_assert!((row as usize) < self.lprows.len());
        self.lprows[row as usize].get(self.mipsolver())
    }

    pub fn is_row_integral(&self, row: HighsInt) -> bool {
        debug_assert!((row as usize) < self.lprows.len());
        self.lprows[row as usize].is_integral(self.mipsolver())
    }

    pub fn set_adjust_symmetric_branching_col(&mut self, adjust_sym_branching_col: bool) {
        self.adjust_sym_branching_col = adjust_sym_branching_col;
    }

    pub fn reset_to_global_domain(&mut self, globaldom: &HighsDomain) {
        todo!("HighsLpRelaxation::resetToGlobalDomain")
    }

    pub fn compute_basic_degenerate_duals(
        &mut self,
        threshold: f64,
        localdom: &mut HighsDomain,
        globaldom: &mut HighsDomain,
        conflictpool: &mut HighsConflictPool,
        pseudocost: &mut HighsPseudocost,
        getdualproof: bool,
    ) {
        todo!("HighsLpRelaxation::computeBasicDegenerateDuals")
    }

    pub fn get_avg_solve_iters(&self) -> f64 {
        self.avg_solve_iters
    }

    pub fn get_row_len(&self, row: HighsInt) -> HighsInt {
        self.lprows[row as usize].get_row_len(self.mipsolver())
    }

    pub fn get_max_abs_row_val(&self, row: HighsInt) -> f64 {
        self.lprows[row as usize].get_max_abs_val(self.mipsolver())
    }

    pub fn get_lp(&self) -> &HighsLp {
        self.lpsolver.get_lp()
    }

    pub fn get_solution(&self) -> &HighsSolution {
        self.lpsolver.get_solution()
    }

    pub fn slack_upper(&self, row: HighsInt, globaldom: &HighsDomain) -> f64 {
        todo!("HighsLpRelaxation::slackUpper")
    }

    pub fn slack_lower(&self, row: HighsInt, globaldom: &HighsDomain) -> f64 {
        todo!("HighsLpRelaxation::slackLower")
    }

    pub fn row_lower(&self, row: HighsInt) -> f64 {
        self.get_lp().row_lower_[row as usize]
    }

    pub fn row_upper(&self, row: HighsInt) -> f64 {
        self.get_lp().row_upper_[row as usize]
    }

    pub fn col_lower(&self, col: HighsInt, globaldom: &HighsDomain) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_lp().col_lower_[col as usize] } else { self.slack_lower(col - num_col, globaldom) }
    }

    pub fn col_upper(&self, col: HighsInt, globaldom: &HighsDomain) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_lp().col_upper_[col as usize] } else { self.slack_upper(col - num_col, globaldom) }
    }

    pub fn is_col_integral(&self, col: HighsInt) -> bool {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.mipsolver().is_col_integral(col) } else { self.is_row_integral(col - num_col) }
    }

    pub fn solution_value(&self, col: HighsInt) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_solution().col_value[col as usize] } else { self.get_solution().row_value[(col - num_col) as usize] }
    }

    pub fn get_status(&self) -> Status {
        self.status
    }

    pub fn get_solver_info(&self) -> &HighsInfo {
        self.lpsolver.get_info()
    }

    pub fn get_num_lp_iterations(&self) -> i64 {
        self.numlpiters
    }

    pub fn integer_feasible(&self) -> bool {
        todo!("HighsLpRelaxation::integerFeasible")
    }

    pub fn set_mip_worker(&mut self, worker: &mut HighsMipWorker) {
        self.worker_ = worker;
    }

    pub fn compute_best_estimate(&self, ps: &HighsPseudocost) -> f64 {
        todo!("HighsLpRelaxation::computeBestEstimate")
    }

    pub fn compute_lp_degneracy(&self, localdomain: &HighsDomain) -> f64 {
        todo!("HighsLpRelaxation::computeLPDegneracy")
    }

    pub fn scaled_optimal(status: Status) -> bool {
        todo!("HighsLpRelaxation::scaledOptimal")
    }

    pub fn unscaled_primal_feasible(status: Status) -> bool {
        todo!("HighsLpRelaxation::unscaledPrimalFeasible")
    }

    pub fn unscaled_dual_feasible(status: Status) -> bool {
        todo!("HighsLpRelaxation::unscaledDualFeasible")
    }

    pub fn recover_basis(&mut self) {
        todo!("HighsLpRelaxation::recoverBasis")
    }

    /// `setObjectiveLimit(objlim = kHighsInf)`.
    pub fn set_objective_limit(&mut self, objlim: f64) {
        todo!("HighsLpRelaxation::setObjectiveLimit")
    }

    pub fn store_basis(&mut self) {
        todo!("HighsLpRelaxation::storeBasis")
    }

    pub fn get_stored_basis(&self) -> Option<Arc<HighsBasis>> {
        self.basischeckpoint.clone()
    }

    pub fn set_stored_basis(&mut self, basis: Option<Arc<HighsBasis>>) {
        self.basischeckpoint = basis;
        self.currentbasisstored = false;
    }

    pub fn get_mip_solver(&self) -> &HighsMipSolver {
        self.mipsolver()
    }

    pub fn get_num_model_rows(&self) -> HighsInt {
        self.mipsolver().num_row()
    }

    pub fn num_rows(&self) -> HighsInt {
        self.lpsolver.get_num_row()
    }

    pub fn num_cols(&self) -> HighsInt {
        self.lpsolver.get_num_col()
    }

    pub fn num_nonzeros(&self) -> HighsInt {
        self.lpsolver.get_num_nz()
    }

    pub fn add_cuts(&mut self, cutset: &mut HighsCutSet) {
        todo!("HighsLpRelaxation::addCuts")
    }

    /// `performAging(deleteRows = false)`.
    pub fn perform_aging(&mut self, delete_rows: bool) {
        todo!("HighsLpRelaxation::performAging")
    }

    pub fn reset_ages(&mut self) {
        todo!("HighsLpRelaxation::resetAges")
    }

    pub fn notify_cut_pools_lp_copied(&mut self, n: HighsInt) {
        todo!("HighsLpRelaxation::notifyCutPoolsLpCopied")
    }

    /// `removeObsoleteRows(notifyPool = true)`.
    pub fn remove_obsolete_rows(&mut self, notify_pool: bool) {
        todo!("HighsLpRelaxation::removeObsoleteRows")
    }

    pub fn remove_worker_specific_rows(&mut self) {
        todo!("HighsLpRelaxation::removeWorkerSpecificRows")
    }

    /// `removeCuts(ndelcuts, deletemask)`.
    pub fn remove_cuts_masked(&mut self, ndelcuts: HighsInt, deletemask: &mut Vec<HighsInt>) {
        todo!("HighsLpRelaxation::removeCuts")
    }

    /// `removeCuts()`.
    pub fn remove_cuts(&mut self) {
        todo!("HighsLpRelaxation::removeCuts")
    }

    /// `flushDomain(domain, continuous = false)`.
    pub fn flush_domain(&mut self, domain: &mut HighsDomain, continuous: bool) {
        todo!("HighsLpRelaxation::flushDomain")
    }

    /// `getDualProof(inds, vals, rhs, len)`: (inds, vals, rhs).
    pub fn get_dual_proof(&self) -> (&[HighsInt], &[f64], f64) {
        (&self.dualproofinds, &self.dualproofvals, self.dualproofrhs)
    }

    /// `computeDualProof(globaldomain, upperbound, inds, vals, rhs, extractCliques = true)`.
    pub fn compute_dual_proof(
        &self,
        globaldomain: &HighsDomain,
        upperbound: f64,
        inds: &mut Vec<HighsInt>,
        vals: &mut Vec<f64>,
        rhs: &mut f64,
        extract_cliques: bool,
    ) -> bool {
        todo!("HighsLpRelaxation::computeDualProof")
    }

    pub fn compute_dual_inf_proof(&self, globaldomain: &HighsDomain, inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, rhs: &mut f64) -> bool {
        todo!("HighsLpRelaxation::computeDualInfProof")
    }

    /// `resolveLp(domain = nullptr)`.
    pub fn resolve_lp(&mut self, domain: Option<&mut HighsDomain>) -> Status {
        todo!("HighsLpRelaxation::resolveLp")
    }

    /// `run(resolve_on_error = true)`.
    pub fn run(&mut self, resolve_on_error: bool) -> Status {
        todo!("HighsLpRelaxation::run")
    }

    pub fn get_lp_solver(&self) -> &Highs {
        &self.lpsolver
    }

    pub fn get_lp_solver_mut(&mut self) -> &mut Highs {
        &mut self.lpsolver
    }

    pub fn get_fractional_integers(&self) -> &Vec<(HighsInt, f64)> {
        &self.fractionalints
    }

    pub fn get_fractional_integers_mut(&mut self) -> &mut Vec<(HighsInt, f64)> {
        &mut self.fractionalints
    }

    pub fn get_objective(&self) -> f64 {
        self.objective
    }

    /// `setIterationLimit(limit = kHighsIInf)`.
    pub fn set_iteration_limit(&mut self, limit: HighsInt) {
        todo!("HighsLpRelaxation::setIterationLimit")
    }

    pub fn set_solved_first_lp(&mut self, solved_first_lp: bool) {
        self.solved_first_lp = solved_first_lp;
    }
}
