//! Port of `mip/HighsMipWorker.h` and `mip/HighsMipWorker.cpp`.
#![forbid(unsafe_code)]
use crate::lp_data::h_const::{HighsModelStatus, HighsVarType};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_timer::HighsTimer;
use crate::lp_data::h_struct::{HighsProfiling, HighsSolution};
use std::cell::{RefCell, RefMut};
use crate::lp_data::highs_lp_utils::calculate_row_values_quad_solution;
use crate::mip::highs_mip_solver::MipViolation;
use crate::util::highs_c_double::HighsCDouble;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::{HighsDomain, Propagation};
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::{CutCliques, MipProgress, SearchInputs, SearchPlan};
use crate::mip::highs_node_queue::OpenNode;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_search::HighsSearch;
use crate::mip::highs_separation::{HighsSeparation, RoundSolver};
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;

/// `HighsMipWorker::SepaStatistics`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SepaStatistics {
    pub num_neighbourhood_queries: i64,
    pub sepa_lp_iterations: i64,
}

/// `HighsMipWorker::HeurStatistics`.
#[derive(Clone, Copy, Debug)]
pub struct HeurStatistics {
    pub total_repair_lp: i64,
    pub total_repair_lp_feasible: i64,
    pub total_repair_lp_iterations: i64,
    pub lp_iterations: i64,
    pub success_observations: f64,
    pub num_success_observations: HighsInt,
    pub infeas_observations: f64,
    pub num_infeas_observations: HighsInt,
    pub max_submip_level: HighsInt,
    pub termination_status_: HighsModelStatus,
}

impl Default for HeurStatistics {
    fn default() -> Self {
        HeurStatistics {
            total_repair_lp: 0,
            total_repair_lp_feasible: 0,
            total_repair_lp_iterations: 0,
            lp_iterations: 0,
            success_observations: 0.0,
            num_success_observations: 0,
            infeas_observations: 0.0,
            num_infeas_observations: 0,
            max_submip_level: 0,
            termination_status_: HighsModelStatus::kNotset,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ParallelSearch<'a> {
    pub inputs: SearchInputs<'a>,
    pub domain: &'a HighsDomain,
    pub cuts: &'a HighsCutPool,
    pub conflicts: &'a HighsConflictPool,
    pub options: &'a HighsOptions,
    pub model: &'a HighsLp,
    pub original: &'a HighsLp,
    pub timer: &'a HighsTimer,
    pub submip: bool,
    pub submip_level: HighsInt,
    pub worker_count: usize,
    pub terminator: &'a super::highs_mip_solver::HighsTerminator,
    pub termination_status: &'a std::sync::OnceLock<HighsModelStatus>,
}

/// Jobs receive only ParallelSearch. The common view is constructed inside
/// the job so a serial solver reference never has to cross a thread boundary.
#[derive(Clone, Copy)]
pub(super) enum MipView<'a> {
    Serial(&'a HighsMipSolver, &'a SearchInputs<'a>),
    Parallel(&'a ParallelSearch<'a>, &'a RefCell<HighsProfiling>),
}

impl<'a> MipView<'a> {
    pub fn serial(self) -> &'a HighsMipSolver {
        match self {
            Self::Serial(s, _) => s,
            Self::Parallel(..) => unreachable!("serial operation in a parallel job"),
        }
    }
    pub fn parallel(self) -> bool { matches!(self, Self::Parallel(..)) }
    pub fn profiling(self) -> RefMut<'a, HighsProfiling> {
        match self {
            Self::Serial(s, _) => s.profiling().expect("serial MIP profile"),
            Self::Parallel(_, profile) => profile.borrow_mut(),
        }
    }
    pub fn mipdata(self) -> SearchInputs<'a> {
        match self {
            Self::Serial(_, inputs) => *inputs,
            Self::Parallel(p, _) => p.inputs,
        }
    }
    pub fn master_domain(self, live: &'a HighsDomain) -> &'a HighsDomain {
        match self { Self::Parallel(p, _) => p.domain, _ => live }
    }
    pub fn parallel_master_cuts(self) -> Option<&'a HighsCutPool> {
        match self { Self::Parallel(p, _) => Some(p.cuts), _ => None }
    }
    pub fn model(self) -> &'a HighsLp {
        match self { Self::Parallel(p, _) => p.model, _ => self.serial().model() }
    }
    pub fn orig_model(self) -> &'a HighsLp {
        match self { Self::Parallel(p, _) => p.original, _ => self.serial().orig_model() }
    }
    pub fn options(self) -> &'a HighsOptions {
        match self { Self::Parallel(p, _) => p.options, _ => self.serial().options() }
    }
    pub fn timer(self) -> &'a HighsTimer {
        match self { Self::Parallel(p, _) => p.timer, _ => &self.serial().timer_ }
    }
    pub fn submip(self) -> bool {
        match self { Self::Parallel(p, _) => p.submip, _ => self.serial().submip }
    }
    pub fn submip_level(self) -> HighsInt {
        match self { Self::Parallel(p, _) => p.submip_level, _ => self.serial().submip_level }
    }
    pub fn node_reduction_factor(self) -> HighsInt {
        match self { Self::Parallel(p, _) => (p.worker_count as HighsInt / 4).max(1), _ => 1 }
    }
    pub fn terminator(self) -> &'a super::highs_mip_solver::HighsTerminator {
        match self { Self::Parallel(p, _) => p.terminator, _ => &self.serial().terminator_ }
    }
    pub fn terminator_terminated(self) -> bool {
        let destination = match self { Self::Parallel(p, _) => p.termination_status, _ => &self.serial().termination_status_ };
        self.terminator().check(destination)
    }
    pub fn num_col(self) -> HighsInt { self.model().num_col_ }
    pub fn num_row(self) -> HighsInt { self.model().num_row_ }
    pub fn num_nonzero(self) -> HighsInt { self.model().a_matrix_.num_nz() }
    pub fn col_costs(self) -> &'a [f64] { &self.model().col_cost_ }
    pub fn col_cost(self, col: HighsInt) -> f64 { self.col_costs()[col as usize] }
    pub fn row_lowers(self) -> &'a [f64] { &self.model().row_lower_ }
    pub fn row_uppers(self) -> &'a [f64] { &self.model().row_upper_ }
    pub fn row_lower(self, row: HighsInt) -> f64 { self.row_lowers()[row as usize] }
    pub fn row_upper(self, row: HighsInt) -> f64 { self.row_uppers()[row as usize] }
    pub fn variable_types(self) -> &'a [HighsVarType] { &self.model().integrality_ }
    pub fn variable_type(self, col: HighsInt) -> HighsVarType { self.variable_types()[col as usize] }
    pub fn is_col_integral(self, col: HighsInt) -> bool { !self.is_col_continuous(col) }
    pub fn is_col_integer(self, col: HighsInt) -> bool { self.variable_type(col) == HighsVarType::kInteger }
    pub fn is_col_continuous(self, col: HighsInt) -> bool { self.variable_type(col) == HighsVarType::kContinuous }
}

/// Reborrow live serial state only for the duration of a read. Publication
/// and proof extraction need exclusive access to those same fields.
pub(super) struct WorkerContext<'a> {
    pub solver: RoundSolver<'a>,
    pub cliques: Option<CutCliques<'a>>,
    pub plan: Option<SearchPlan<'a>>,
    pub heur_iters: i64,
    pub sb_iters: i64,
}

impl<'a> WorkerContext<'a> {
    pub fn serial(&self) -> &'a HighsMipSolver {
        let RoundSolver::Serial(ms) = self.solver else { unreachable!("serial operation in parallel search") };
        ms
    }

    pub fn parallel(&self) -> bool { matches!(self.solver, RoundSolver::Parallel(..)) }

    pub fn plan(&self) -> SearchPlan<'a> {
        match self.solver {
            RoundSolver::Serial(_) => self.plan.expect("serial search plan"),
            RoundSolver::Parallel(batch, _) => batch.inputs.plan,
        }
    }

    pub fn model(&self) -> &'a HighsLp {
        match self.solver {
            RoundSolver::Serial(ms) => ms.model(),
            RoundSolver::Parallel(batch, _) => batch.model,
        }
    }

    pub fn inputs(&self) -> SearchInputs<'_> {
        if let RoundSolver::Parallel(batch, _) = self.solver { return batch.inputs; }
        let c = self.cliques.as_ref().expect("serial search state");
        SearchInputs {
            plan: self.plan(), progress: c.progress, nodequeue: c.updates.nodequeue,
            cliquetable: c.table, implications: c.implications, heuristic_lp_iterations: self.heur_iters,
            sb_lp_iterations: self.sb_iters, parallel: false,
        }
    }

    pub fn view<'s>(&'s self, inputs: &'s SearchInputs<'s>) -> MipView<'s> {
        match self.solver {
            RoundSolver::Serial(ms) => MipView::Serial(ms, inputs),
            RoundSolver::Parallel(batch, profile) => MipView::Parallel(batch, profile),
        }
    }
}

/// Borrow the global slots for serial work or one private set for a parallel job.
pub struct ActiveWorker<'a> {
    pub(super) context: WorkerContext<'a>,
    pub state: &'a mut HighsMipWorker,
    pub global: &'a mut HighsDomain,
    pub cutpool: &'a mut HighsCutPool,
    pub conflicts: &'a mut HighsConflictPool,
    pub pc: &'a mut HighsPseudocost,
}

impl<'a> ActiveWorker<'a> {
    pub(super) fn try_solution(&mut self, sol: &[f64], source: i32) -> bool {
        let inputs = self.context.inputs();
        let Some(obj) = inputs.feasible_objective(self.context.view(&inputs), sol) else { return false };
        self.publish(sol, obj, source, true)
    }

    pub(super) fn publish(&mut self, sol: &[f64], obj: f64, source: i32, display: bool) -> bool {
        match self.context.solver {
            RoundSolver::Serial(ms) => self.context.cliques.as_mut().unwrap().publish(ms, self.global, Some(self.state),
                self.cutpool.get_num_cuts(), self.conflicts.get_num_conflicts(), sol, obj, source, display, false),
            RoundSolver::Parallel(batch, profile) => self.state.add_incumbent(MipView::Parallel(batch, profile), batch.inputs.progress, sol, obj, source),
        }
    }

    pub(super) fn mipdata(&self) -> SearchInputs<'_> {
        self.context.inputs()
    }

    pub(super) fn locked_pools(&self) -> Option<(&'a HighsCutPool, &'a HighsConflictPool)> {
        match self.context.solver {
            RoundSolver::Parallel(batch, _) => Some((batch.cuts, batch.conflicts)),
            RoundSolver::Serial(_) => None,
        }
    }

    pub(super) fn get_upper_limit(&self) -> f64 {
        if self.context.parallel() { self.state.upper_limit } else { self.mipdata().progress.upper_limit }
    }

    pub(super) fn get_optimality_limit(&self) -> f64 {
        if self.context.parallel() { self.state.optimality_limit } else { self.mipdata().progress.optimality_limit }
    }

    pub(super) fn with_search<R>(&mut self, run: impl FnOnce(&mut HighsSearch, &mut Self) -> R) -> R {
        let mut search = self.state.search_ptr_.take().expect("search already active");
        let result = run(&mut search, self);
        self.state.search_ptr_ = Some(search);
        result
    }
}

pub struct HighsMipWorker {
    pub heuristics_allowed: bool,
    pub heur_stats: HeurStatistics,
    pub sepa_stats: SepaStatistics,

    pub search_ptr_: Option<Box<HighsSearch>>,
    pub separation: HighsSeparation,
    pub processed_nodes: Vec<(OpenNode, bool)>,
    pub prepared_nodes: Vec<OpenNode>,
    pub prep_node_idx: usize,

    pub upper_bound: f64,
    pub upper_limit: f64,
    pub optimality_limit: f64,
    pub early_termination: bool,
    pub(super) lp_stop: Option<HighsModelStatus>,

    pub solutions_: Vec<(Vec<f64>, f64, i32)>,

    pub randgen: HighsRandom,
}

impl HighsMipWorker {
    pub fn new(mipsolver: &HighsMipSolver, domain: &HighsDomain, progress: &MipProgress, propagation: Propagation<'_>) -> Box<Self> {
        let mut w = Box::new(HighsMipWorker {
            heuristics_allowed: true,
            heur_stats: HeurStatistics::default(),
            sepa_stats: SepaStatistics::default(),
            search_ptr_: None,
            separation: HighsSeparation::new(mipsolver),
            processed_nodes: Vec::new(),
            prepared_nodes: Vec::new(),
            prep_node_idx: 0,
            upper_bound: progress.upper_bound,
            upper_limit: progress.upper_limit,
            optimality_limit: progress.optimality_limit,
            early_termination: false,
            lp_stop: None,
            solutions_: Vec::new(),
            randgen: HighsRandom::new(mipsolver.options().random_seed as HighsUInt),
        });
        w.reset_search(mipsolver.submip, domain, propagation);
        w
    }

    pub fn search(&self) -> &HighsSearch {
        self.search_ptr_.as_deref().expect("search_ptr_ is set")
    }

    pub fn search_mut(&mut self) -> &mut HighsSearch {
        self.search_ptr_.as_deref_mut().expect("search_ptr_ is set")
    }

    /// Detach the search while it operates on its worker. Heuristic searches
    /// are already separate and pass the worker directly.
    pub(super) fn with_search<R>(&mut self, run: impl FnOnce(&mut HighsSearch, &mut Self) -> R) -> R {
        let mut search = self.search_ptr_.take().expect("search already active");
        let result = run(&mut search, self);
        self.search_ptr_ = Some(search);
        result
    }

    pub fn reset_search(&mut self, submip: bool, domain: &HighsDomain, propagation: Propagation<'_>) {
        self.search_ptr_ = None;
        self.search_ptr_ = Some(Box::new(HighsSearch::new(submip, domain, propagation)));
    }

    pub fn reset_sepa(&mut self, solver: &HighsMipSolver) {
        self.separation = HighsSeparation::new(solver);
    }

    fn add_incumbent(&mut self, mipsolver: MipView<'_>, progress: &MipProgress, sol: &[f64], solobj: f64, solution_source: i32) -> bool {
        if solobj < self.upper_bound {
            // Get the transformed objective and solution if required
            let transformed_solobj = Self::transform_new_integer_feasible_solution(mipsolver, progress, sol);
            if transformed_solobj.0 && transformed_solobj.1 < self.upper_bound {
                self.upper_bound = transformed_solobj.1;
                let new_upper_limit = progress.upper_limit_with_offset(mipsolver.model().offset_, self.upper_bound, 0.0, 0.0);
                if new_upper_limit < self.upper_limit {
                    self.upper_limit = new_upper_limit;
                    let o = mipsolver.options();
                    self.optimality_limit = progress.upper_limit_with_offset(mipsolver.model().offset_, self.upper_bound, o.mip_abs_gap, o.mip_rel_gap);
                }
            }
            // Can't repair solutions locally, so also buffer infeasible ones
            self.solutions_.push((sol.to_vec(), solobj, solution_source));
        }
        true
    }

    fn transform_new_integer_feasible_solution(mipsolver: MipView<'_>, progress: &MipProgress, sol: &[f64]) -> (bool, f64) {
        let mut solution = HighsSolution::default();
        solution.col_value = sol.to_vec();
        solution.value_valid = true;

        // Perform primal postsolve to get the original column values
        progress.post_solve_stack.undo_primal_shared(mipsolver.options(), &mut solution);

        // Determine the row values, as they aren't computed in primal postsolve
        let _return_status = calculate_row_values_quad_solution(mipsolver.orig_model(), &mut solution, -1);

        // compute the objective value in the original space
        let mut violation = MipViolation::default();
        let mut quad_objective_value = HighsCDouble::from(0.0);
        let feasible = HighsMipSolver::solution_feasible_with_tolerance(
            mipsolver.options().mip_feasibility_tolerance,
            mipsolver.orig_model(),
            &solution.col_value,
            Some(&solution.row_value),
            &mut violation,
            &mut quad_objective_value,
        );
        let sense = mipsolver.orig_model().sense_ as HighsInt as f64;
        let transformed_solobj = f64::from(sense * quad_objective_value - mipsolver.model().offset_);
        (feasible, transformed_solobj)
    }


    pub fn set_allow_heuristics(&mut self, allowed: bool) {
        self.heuristics_allowed = allowed;
    }

    pub fn get_allow_heuristics(&self) -> bool {
        self.heuristics_allowed
    }

    pub fn get_num_neighbourhood_queries(&mut self) -> &mut i64 {
        &mut self.sepa_stats.num_neighbourhood_queries
    }

    pub fn get_sepa_lp_iterations(&mut self) -> &mut i64 {
        &mut self.sepa_stats.sepa_lp_iterations
    }

    pub fn reset_sepa_stats(&mut self) {
        self.sepa_stats.num_neighbourhood_queries = 0;
        self.sepa_stats.sepa_lp_iterations = 0;
    }

    pub fn update_heur_stats_lp_iters(&mut self, lp_iters: i64, total_repair_lp: i64, total_repair_lp_feasible: i64, total_repair_lp_iters: i64) {
        self.heur_stats.lp_iterations += lp_iters;
        self.heur_stats.total_repair_lp += total_repair_lp;
        self.heur_stats.total_repair_lp_feasible += total_repair_lp_feasible;
        self.heur_stats.total_repair_lp_iterations += total_repair_lp_iters;
    }

    pub fn update_heur_stats_infeas_observations(&mut self, fixing_rate: f64) {
        self.heur_stats.infeas_observations += fixing_rate;
        self.heur_stats.num_infeas_observations += 1;
    }

    pub fn update_heur_stats_success_observations(&mut self, fixing_rate: f64) {
        self.heur_stats.success_observations += fixing_rate;
        self.heur_stats.num_success_observations += 1;
    }

    pub fn get_heur_lp_iterations(&mut self) -> &mut i64 {
        &mut self.heur_stats.lp_iterations
    }

    pub fn get_heur_num_success_observations(&mut self) -> &mut HighsInt {
        &mut self.heur_stats.num_success_observations
    }

    pub fn get_heur_num_infeas_observations(&mut self) -> &mut HighsInt {
        &mut self.heur_stats.num_infeas_observations
    }

    pub fn get_heur_success_observations(&mut self) -> &mut f64 {
        &mut self.heur_stats.success_observations
    }

    pub fn get_heur_infeas_observations(&mut self) -> &mut f64 {
        &mut self.heur_stats.infeas_observations
    }

    pub fn set_heur_termination_status(&mut self, status: HighsModelStatus) {
        self.heur_stats.termination_status_ = status;
    }

    pub fn get_heur_termination_status(&self) -> HighsModelStatus {
        self.heur_stats.termination_status_
    }

    pub fn terminator_terminated(&self) -> bool {
        self.heur_stats.termination_status_ != HighsModelStatus::kNotset
    }

    pub fn update_heur_stats_max_sub_mip_level(&mut self, new_level: HighsInt) {
        self.heur_stats.max_submip_level = new_level.max(self.heur_stats.max_submip_level);
    }

    pub fn get_heur_stats_values(&self) -> HeurStatistics {
        self.heur_stats
    }

    pub fn reset_heur_stats(&mut self) {
        self.heur_stats = HeurStatistics::default();
    }
}
