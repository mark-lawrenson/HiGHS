//! Port of `mip/HighsMipWorker.h` and `mip/HighsMipWorker.cpp`.
use crate::lp_data::h_const::{HighsModelStatus, HighsVarType};
use crate::lp_data::h_struct::HighsSolution;
use crate::lp_data::highs_lp_utils::calculate_row_values_quad_solution;
use crate::mip::highs_mip_solver::MipViolation;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_utils::fractionality;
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
        let mipdata = mipsolver.mipdata();
        let mut w = Box::new(HighsMipWorker {
            mipsolver_: mipsolver,
            lp_: lp,
            globaldom_: domain,
            cutpool_: cutpool,
            conflictpool_: conflictpool,
            pseudocost_: pseudocost,
            heuristics_allowed: true,
            heur_stats: HeurStatistics::default(),
            sepa_stats: SepaStatistics::default(),
            search_ptr_: None,
            sepa_ptr_: None,
            processed_nodes: Vec::new(),
            prepared_nodes: Vec::new(),
            prep_node_idx: 0,
            upper_bound: mipdata.upper_bound,
            upper_limit: mipdata.upper_limit,
            optimality_limit: mipdata.optimality_limit,
            early_termination: false,
            solutions_: Vec::new(),
            randgen: HighsRandom::new(mipsolver.options().random_seed as u32),
        });
        w.reset_search();
        let sepa = Box::new(HighsSeparation::new(&mut w));
        w.sepa_ptr_ = Some(sepa);
        let lp = w.lp_;
        w.sepa_ptr_.as_mut().unwrap().set_lp_relaxation(lp);
        w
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
        self.search_ptr_ = None;
        // SAFETY: the pseudocost is a separate object (see the field).
        let pseudocost = unsafe { &mut *self.pseudocost_ };
        let mut search = Box::new(HighsSearch::new(self, pseudocost));
        search.set_lp_relaxation(self.lp_);
        self.search_ptr_ = Some(search);
    }

    pub fn reset_sepa(&mut self) {
        self.sepa_ptr_ = None;
        let mut sepa = Box::new(HighsSeparation::new(self));
        sepa.set_lp_relaxation(self.lp_);
        self.sepa_ptr_ = Some(sepa);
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
        if solobj < self.upper_bound {
            // Get the transformed objective and solution if required
            let transformed_solobj = self.transform_new_integer_feasible_solution(sol);
            if transformed_solobj.0 && transformed_solobj.1 < self.upper_bound {
                self.upper_bound = transformed_solobj.1;
                let mipsolver = unsafe { &*self.mipsolver_ }; // SAFETY: a separate object (see the field)
                let mipdata = mipsolver.mipdata();
                let new_upper_limit = mipdata.compute_new_upper_limit(self.upper_bound, 0.0, 0.0);
                if new_upper_limit < self.upper_limit {
                    self.upper_limit = new_upper_limit;
                    let o = mipsolver.options();
                    self.optimality_limit = mipdata.compute_new_upper_limit(self.upper_bound, o.mip_abs_gap, o.mip_rel_gap);
                }
            }
            // Can't repair solutions locally, so also buffer infeasible ones
            self.solutions_.push((sol.to_vec(), solobj, solution_source));
        }
        true
    }

    pub fn transform_new_integer_feasible_solution(&self, sol: &[f64]) -> (bool, f64) {
        let mipsolver = self.get_mip_solver();
        let mut solution = HighsSolution::default();
        solution.col_value = sol.to_vec();
        solution.value_valid = true;

        // Perform primal postsolve to get the original column values
        // SAFETY: the postsolve stack is a field of `mipdata_`, apart from the
        // worker; the C++ calls it through the same non-const pointer.
        let md = mipsolver.mipdata_ptr();
        unsafe { (*md).post_solve_stack.undo_primal(mipsolver.options(), &mut solution, -1, true) };

        // Determine the row values, as they aren't computed in primal postsolve
        let _return_status = calculate_row_values_quad_solution(mipsolver.orig_model(), &mut solution, -1);

        // compute the objective value in the original space
        let mut violation = MipViolation::default();
        let mut quad_objective_value = HighsCDouble::from(0.0);
        let feasible = mipsolver.solution_feasible(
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

    pub fn try_solution(&mut self, solution: &[f64], solution_source: i32) -> bool {
        let mipsolver = self.get_mip_solver();
        let model = mipsolver.model();
        let mipdata = mipsolver.mipdata();
        if solution.len() as HighsInt != model.num_col_ {
            return false;
        }

        let mut obj = HighsCDouble::from(0.0);
        for i in 0..model.num_col_ as usize {
            if solution[i] < model.col_lower_[i] - mipdata.feastol {
                return false;
            }
            if solution[i] > model.col_upper_[i] + mipdata.feastol {
                return false;
            }
            if mipsolver.variable_type(i as HighsInt) == HighsVarType::kInteger && fractionality(solution[i], None) > mipdata.feastol {
                return false;
            }
            obj += HighsCDouble::from(mipsolver.col_cost(i as HighsInt)) * solution[i];
        }

        for i in 0..model.num_row_ {
            let mut rowactivity = 0.0;
            let start = mipdata.ar_start_[i as usize];
            let end = mipdata.ar_start_[i as usize + 1];
            for j in start as usize..end as usize {
                rowactivity += solution[mipdata.ar_index_[j] as usize] * mipdata.ar_value_[j];
            }
            if rowactivity > mipsolver.row_upper(i) + mipdata.feastol {
                return false;
            }
            if rowactivity < mipsolver.row_lower(i) - mipdata.feastol {
                return false;
            }
        }

        self.add_incumbent(solution, f64::from(obj), solution_source)
    }

    pub fn set_allow_heuristics(&mut self, allowed: bool) {
        self.heuristics_allowed = allowed;
    }

    pub fn get_allow_heuristics(&self) -> bool {
        self.heuristics_allowed
    }

    pub fn get_optimality_limit(&self) -> f64 {
        let mipdata = self.get_mip_solver().mipdata();
        if !mipdata.parallel_lock_active() { mipdata.optimality_limit } else { self.optimality_limit }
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
