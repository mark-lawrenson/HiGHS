//! Port of `mip/HighsMipWorker.h` and `mip/HighsMipWorker.cpp`.
use crate::lp_data::h_const::HighsModelStatus;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_node_queue::OpenNode;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_search::HighsSearch;
use crate::mip::highs_separation::HighsSeparation;
use crate::util::highs_int::HighsInt;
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

pub struct HighsMipWorker {
    // SAFETY (raw pointers): the solver and its `mipdata_` own the worker and
    // the objects it points at, and outlive it; `setX` repoints them, as in
    // the C++.
    pub mipsolver_: *const HighsMipSolver,
    pub lp_: *mut HighsLpRelaxation,
    pub globaldom_: *mut HighsDomain,
    pub cutpool_: *mut HighsCutPool,
    pub conflictpool_: *mut HighsConflictPool,
    pub pseudocost_: *mut HighsPseudocost,

    pub heuristics_allowed: bool,
    pub heur_stats: HeurStatistics,
    pub sepa_stats: SepaStatistics,

    pub search_ptr_: Option<Box<HighsSearch>>,
    pub sepa_ptr_: Option<Box<HighsSeparation>>,
    pub processed_nodes: Vec<(OpenNode, bool)>,
    pub prepared_nodes: Vec<OpenNode>,
    pub prep_node_idx: usize,

    pub upper_bound: f64,
    pub upper_limit: f64,
    pub optimality_limit: f64,
    pub early_termination: bool,

    pub solutions_: Vec<(Vec<f64>, f64, i32)>,

    pub randgen: HighsRandom,
}

impl HighsMipWorker {
    /// Boxed: the search and the separation point back at the worker.
    pub fn new(
        mipsolver: &HighsMipSolver,
        lp: *mut HighsLpRelaxation,
        domain: *mut HighsDomain,
        cutpool: *mut HighsCutPool,
        conflictpool: *mut HighsConflictPool,
        pseudocost: *mut HighsPseudocost,
    ) -> Box<Self> {
        todo!("HighsMipWorker::HighsMipWorker")
    }

    pub fn get_mip_solver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver_ }
    }

    pub fn search(&self) -> &HighsSearch {
        self.search_ptr_.as_deref().expect("search_ptr_ is set")
    }

    pub fn search_mut(&mut self) -> &mut HighsSearch {
        self.search_ptr_.as_deref_mut().expect("search_ptr_ is set")
    }

    pub fn reset_search(&mut self) {
        todo!("HighsMipWorker::resetSearch")
    }

    pub fn reset_sepa(&mut self) {
        todo!("HighsMipWorker::resetSepa")
    }

    pub fn get_global_domain(&self) -> &mut HighsDomain {
        // SAFETY: see the field; the C++ returns a non-const reference from a
        // const method.
        unsafe { &mut *self.globaldom_ }
    }

    pub fn set_global_domain(&mut self, globaldom: *mut HighsDomain) {
        self.globaldom_ = globaldom;
    }

    pub fn get_pseudocost(&self) -> &mut HighsPseudocost {
        // SAFETY: as for `get_global_domain`.
        unsafe { &mut *self.pseudocost_ }
    }

    pub fn set_pseudocost(&mut self, pseudocost: *mut HighsPseudocost) {
        self.pseudocost_ = pseudocost;
    }

    pub fn get_conflict_pool(&self) -> &mut HighsConflictPool {
        // SAFETY: as for `get_global_domain`.
        unsafe { &mut *self.conflictpool_ }
    }

    pub fn set_conflict_pool(&mut self, conflictpool: *mut HighsConflictPool) {
        self.conflictpool_ = conflictpool;
    }

    pub fn get_cut_pool(&self) -> &mut HighsCutPool {
        // SAFETY: as for `get_global_domain`.
        unsafe { &mut *self.cutpool_ }
    }

    pub fn set_cut_pool(&mut self, cutpool: *mut HighsCutPool) {
        self.cutpool_ = cutpool;
    }

    pub fn get_lp_relaxation(&self) -> &mut HighsLpRelaxation {
        // SAFETY: as for `get_global_domain`.
        unsafe { &mut *self.lp_ }
    }

    pub fn set_lp_relaxation(&mut self, lp: *mut HighsLpRelaxation) {
        self.lp_ = lp;
    }

    pub fn add_incumbent(&mut self, sol: &[f64], solobj: f64, solution_source: i32) -> bool {
        todo!("HighsMipWorker::addIncumbent")
    }

    pub fn transform_new_integer_feasible_solution(&self, sol: &[f64]) -> (bool, f64) {
        todo!("HighsMipWorker::transformNewIntegerFeasibleSolution")
    }

    pub fn try_solution(&mut self, solution: &[f64], solution_source: i32) -> bool {
        todo!("HighsMipWorker::trySolution")
    }

    pub fn set_allow_heuristics(&mut self, allowed: bool) {
        self.heuristics_allowed = allowed;
    }

    pub fn get_allow_heuristics(&self) -> bool {
        self.heuristics_allowed
    }

    pub fn get_optimality_limit(&self) -> f64 {
        todo!("HighsMipWorker::getOptimalityLimit")
    }

    pub fn get_num_neighbourhood_queries(&mut self) -> &mut i64 {
        &mut self.sepa_stats.num_neighbourhood_queries
    }

    pub fn get_sepa_lp_iterations(&mut self) -> &mut i64 {
        &mut self.sepa_stats.sepa_lp_iterations
    }

    pub fn reset_sepa_stats(&mut self) {
        todo!("HighsMipWorker::resetSepaStats")
    }

    pub fn update_heur_stats_lp_iters(&mut self, lp_iters: i64, total_repair_lp: i64, total_repair_lp_feasible: i64, total_repair_lp_iters: i64) {
        todo!("HighsMipWorker::updateHeurStatsLpIters")
    }

    pub fn update_heur_stats_infeas_observations(&mut self, fixing_rate: f64) {
        todo!("HighsMipWorker::updateHeurStatsInfeasObservations")
    }

    pub fn update_heur_stats_success_observations(&mut self, fixing_rate: f64) {
        todo!("HighsMipWorker::updateHeurStatsSuccessObservations")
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
        todo!("HighsMipWorker::resetHeurStats")
    }
}
