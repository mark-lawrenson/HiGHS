//! Port of `highs/mip/HighsPrimalHeuristics.cpp`, `highs/mip/HighsPrimalHeuristics.h`.

use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_search::HighsSearch;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

/// `std::tuple<double, u64, HighsInt>` compared with `>` (lexicographic).
#[inline]
fn tuple_greater(a: (f64, u64, HighsInt), b: (f64, u64, HighsInt)) -> bool {
    if b.0 < a.0 {
        return true;
    }
    if a.0 < b.0 {
        return false;
    }
    if b.1 < a.1 {
        return true;
    }
    if a.1 < b.1 {
        return false;
    }
    b.2 < a.2
}

pub struct HighsPrimalHeuristics {
    // SAFETY: the C++ holds `const HighsMipSolver&`. The heuristics live in the
    // solver's mipdata, so the solver outlives them. Null only in `Default`,
    // which mipdata's declaration uses until its constructor sets it.
    mipsolver: *const HighsMipSolver,
    intcols: Vec<HighsInt>,
    success_observations: f64,
    num_success_observations: HighsInt,
    infeas_observations: f64,
    num_infeas_observations: HighsInt,

    randgen: HighsRandom,
}

impl Default for HighsPrimalHeuristics {
    fn default() -> Self {
        HighsPrimalHeuristics {
            mipsolver: std::ptr::null(),
            intcols: Vec::new(),
            success_observations: 0.0,
            num_success_observations: 0,
            infeas_observations: 0.0,
            num_infeas_observations: 0,
            randgen: HighsRandom::default(),
        }
    }
}

impl HighsPrimalHeuristics {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsPrimalHeuristics {
        HighsPrimalHeuristics {
            mipsolver,
            intcols: Vec::new(),
            success_observations: 0.0,
            num_success_observations: 0,
            infeas_observations: 0.0,
            num_infeas_observations: 0,
            randgen: HighsRandom::new(mipsolver.options().random_seed as u32),
        }
    }

    fn mipsolver(&self) -> &'static HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    fn sub_mip_should_retry(
        &mut self,
        worker: &mut HighsMipWorker,
        heur: &HighsSearch,
        fixingrate: f64,
        maxfixingrate: &mut f64,
        targetdepth: &mut HighsInt,
    ) -> bool {
        let mipdata = self.mipsolver().mipdata();
        let new_lp_iterations = *worker.get_heur_lp_iterations() + heur.get_local_lp_iterations();
        if new_lp_iterations + mipdata.heuristic_lp_iterations
            > 100000
                + ((mipdata.total_lp_iterations - mipdata.heuristic_lp_iterations - mipdata.sb_lp_iterations) >> 1)
        {
            *worker.get_heur_lp_iterations() = new_lp_iterations;
            return false;
        }

        *targetdepth = heur.get_current_depth() / 2;
        if *targetdepth <= 1 || worker.search_ptr_.as_ref().expect("search_ptr_").check_limits(0) {
            *worker.get_heur_lp_iterations() = new_lp_iterations;
            return false;
        }
        *maxfixingrate = fixingrate * 0.5;
        true
    }

    pub fn setup_int_cols(&mut self) {
        let mipdata = self.mipsolver().mipdata();
        self.intcols = mipdata.integer_cols.clone();
        let feastol = mipdata.feastol;

        pdqsort_by(&mut self.intcols, |&c1, &c2| {
            let (u1, u2) = (c1 as usize, c2 as usize);
            let lock_score1 = (feastol + mipdata.uplocks[u1] as f64) * (feastol + mipdata.downlocks[u1] as f64);
            let lock_score2 = (feastol + mipdata.uplocks[u2] as f64) * (feastol + mipdata.downlocks[u2] as f64);

            if lock_score1 > lock_score2 {
                return true;
            }
            if lock_score2 > lock_score1 {
                return false;
            }

            let ct = &mipdata.cliquetable;
            let clique_score1 = (feastol + ct.get_num_implications_val(c1, true) as f64)
                * (feastol + ct.get_num_implications_val(c1, false) as f64);
            let clique_score2 = (feastol + ct.get_num_implications_val(c2, true) as f64)
                * (feastol + ct.get_num_implications_val(c2, false) as f64);

            tuple_greater(
                (clique_score1, HighsHashHelpers::hash(&(c1 as u64)), c1),
                (clique_score2, HighsHashHelpers::hash(&(c2 as u64)), c2),
            )
        });
    }

    pub fn solve_sub_mip(
        &mut self,
        worker: &mut HighsMipWorker,
        lp: &HighsLp,
        basis: &HighsBasis,
        fixing_rate: f64,
        col_lower: Vec<f64>,
        col_upper: Vec<f64>,
        maxleaves: HighsInt,
        maxnodes: HighsInt,
        stallnodes: HighsInt,
    ) -> bool {
        todo!("HighsPrimalHeuristics::solveSubMip")
    }

    pub fn determine_target_fixing_rate(&mut self, worker: &mut HighsMipWorker) -> f64 {
        todo!("HighsPrimalHeuristics::determineTargetFixingRate")
    }

    pub fn root_reduced_cost(&mut self, worker: &mut HighsMipWorker) {
        todo!("HighsPrimalHeuristics::rootReducedCost")
    }

    pub fn RENS(&mut self, worker: &mut HighsMipWorker, relaxationsol: &[f64]) {
        todo!("HighsPrimalHeuristics::RENS")
    }

    pub fn RINS(&mut self, worker: &mut HighsMipWorker, relaxationsol: &[f64]) {
        todo!("HighsPrimalHeuristics::RINS")
    }

    pub fn feasibility_pump(&mut self, worker: &mut HighsMipWorker) {
        todo!("HighsPrimalHeuristics::feasibilityPump")
    }

    pub fn central_rounding(&mut self, worker: &mut HighsMipWorker) {
        todo!("HighsPrimalHeuristics::centralRounding")
    }

    pub fn flush_statistics(&mut self, mipsolver: &mut HighsMipSolver, worker: &mut HighsMipWorker) {
        let stats = worker.get_heur_stats_values();

        let mipdata = mipsolver.mipdata_mut();
        mipdata.total_repair_lp += stats.total_repair_lp;
        mipdata.total_repair_lp_feasible += stats.total_repair_lp_feasible;
        mipdata.total_repair_lp_iterations += stats.total_repair_lp_iterations;
        mipdata.heuristic_lp_iterations += stats.lp_iterations;
        mipdata.total_lp_iterations += stats.lp_iterations;
        mipsolver.max_submip_level = std::cmp::max(mipsolver.max_submip_level, stats.max_submip_level);
        if stats.termination_status_ != HighsModelStatus::kNotset
            && mipsolver.termination_status_ == HighsModelStatus::kNotset
        {
            mipsolver.termination_status_ = stats.termination_status_;
        }
        self.success_observations += stats.success_observations;
        self.num_success_observations += stats.num_success_observations;
        self.infeas_observations += stats.infeas_observations;
        self.num_infeas_observations += stats.num_infeas_observations;
        worker.reset_heur_stats();
    }

    pub fn try_rounded_point(&mut self, worker: &mut HighsMipWorker, point: &[f64], solution_source: i32) -> bool {
        todo!("HighsPrimalHeuristics::tryRoundedPoint")
    }

    pub fn linesearch_rounding(
        &mut self,
        worker: &mut HighsMipWorker,
        point1: &[f64],
        point2: &[f64],
        solution_source: i32,
    ) -> bool {
        todo!("HighsPrimalHeuristics::linesearchRounding")
    }

    pub fn randomized_rounding(&mut self, worker: &mut HighsMipWorker, relaxationsol: &[f64]) {
        todo!("HighsPrimalHeuristics::randomizedRounding")
    }

    pub fn shifting(&mut self, worker: &mut HighsMipWorker, relaxationsol: &[f64]) {
        todo!("HighsPrimalHeuristics::shifting")
    }

    pub fn zi_round(&mut self, worker: &mut HighsMipWorker, relaxationsol: &[f64]) {
        todo!("HighsPrimalHeuristics::ziRound")
    }

    pub fn add_incumbent(&mut self, sol: &[f64], solobj: f64, solution_source: i32, worker: &mut HighsMipWorker) -> bool {
        let mipsolver = self.mipsolver();
        if mipsolver.mipdata().parallel_lock_active() {
            worker.add_incumbent(sol, solobj, solution_source)
        } else {
            // SAFETY: the C++ writes mipdata through the const solver.
            unsafe { (*mipsolver.mipdata_ptr()).add_incumbent(sol, solobj, solution_source, true, false) }
        }
    }

    pub fn try_solution(&mut self, solution: &[f64], solution_source: i32, worker: &mut HighsMipWorker) -> bool {
        let mipsolver = self.mipsolver();
        if mipsolver.mipdata().parallel_lock_active() {
            worker.try_solution(solution, solution_source)
        } else {
            // SAFETY: see add_incumbent.
            unsafe { (*mipsolver.mipdata_ptr()).try_solution(solution, solution_source) }
        }
    }

    pub fn get_num_success_observations(&self, worker: &mut HighsMipWorker) -> HighsInt {
        self.num_success_observations + *worker.get_heur_num_success_observations()
    }

    pub fn get_num_infeas_observations(&self, worker: &mut HighsMipWorker) -> HighsInt {
        self.num_infeas_observations + *worker.get_heur_num_infeas_observations()
    }

    pub fn get_success_observations(&self, worker: &mut HighsMipWorker) -> f64 {
        self.success_observations + *worker.get_heur_success_observations()
    }

    pub fn get_infeas_observations(&self, worker: &mut HighsMipWorker) -> f64 {
        self.infeas_observations + *worker.get_heur_infeas_observations()
    }

    pub fn get_heuristic_random(&mut self, sup: HighsInt) -> HighsInt {
        self.randgen.integer_sup(sup)
    }
}
