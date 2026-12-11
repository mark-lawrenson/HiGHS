//! Port of `highs/mip/HighsPrimalHeuristics.cpp`, `highs/mip/HighsPrimalHeuristics.h`.

use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::{kHighsOffString, kHighsOnString, HighsModelStatus};
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status};
use crate::mip::highs_mip_solver_data::kSolutionSourceRandomizedRounding;
use crate::util::highs_utils::fractionality;
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_search::HighsSearch;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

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

/// Fixes `col` to `val` in `localdom` and propagates; on infeasibility runs
/// conflict analysis and returns false (the repeated block of the C++).
fn fix_and_propagate(localdom: &mut HighsDomain, worker: &mut HighsMipWorker, col: HighsInt, val: f64) -> bool {
    localdom.fix_col(col, val, Reason::branching());
    if localdom.infeasible() {
        localdom.conflict_analysis(worker.get_conflict_pool(), worker.get_global_domain(), worker.get_pseudocost());
        return false;
    }
    localdom.propagate();
    if localdom.infeasible() {
        localdom.conflict_analysis(worker.get_conflict_pool(), worker.get_global_domain(), worker.get_pseudocost());
        return false;
    }
    true
}

/// The LP of tryRoundedPoint and randomizedRounding: the model with the
/// bounds of `localdom`, its iteration limit and presolve or root basis.
fn setup_rounding_lp(
    mipsolver: &HighsMipSolver,
    worker: &mut HighsMipWorker,
    localdom: &HighsDomain,
    numintcols: usize,
    origin: &str,
) -> HighsLpRelaxation {
    let mipdata = mipsolver.mipdata();
    // LP relaxation instantiation
    let mut lprelax = HighsLpRelaxation::new(mipsolver);
    lprelax.set_mip_worker(worker);
    lprelax.set_profiling(mipsolver.profiling_);
    lprelax.load_model();
    lprelax.set_iteration_limit(std::cmp::max(10000i64, 2 * mipdata.firstrootlpiters) as HighsInt);
    lprelax.get_lp_solver_mut().change_cols_bounds_by_range(
        0,
        mipsolver.num_col() - 1,
        &localdom.col_lower_,
        &localdom.col_upper_,
    );

    // check if only root presolve is allowed
    let options = mipsolver.options();
    if options.mip_root_presolve_only {
        lprelax.get_lp_solver_mut().set_option_value("presolve", kHighsOffString);
    }
    if !options.mip_root_presolve_only && (5 * numintcols) / mipsolver.num_col() as usize >= 1 {
        // LP to solve is very much smaller, so use presolve rather than the
        // root basis
        lprelax.get_lp_solver_mut().set_option_value("presolve", kHighsOnString);
    } else {
        lprelax.get_lp_solver_mut().set_basis(&mipdata.firstrootbasis, origin);
    }
    lprelax
}

/// The C++ block that turns an infeasible LP into a conflict.
fn conflict_from_infeasible_lp(lprelax: &HighsLpRelaxation, worker: &mut HighsMipWorker, localdom: &HighsDomain) {
    let mut inds: Vec<HighsInt> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    let mut rhs = 0.0;
    if lprelax.compute_dual_inf_proof(worker.get_global_domain(), &mut inds, &mut vals, &mut rhs) {
        let mut cut_gen = HighsCutGeneration::new(lprelax, worker.get_cut_pool());
        cut_gen.generate_conflict(localdom, worker.get_global_domain(), &mut inds, &mut vals, &mut rhs);
    }
}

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
        let mipsolver = self.mipsolver();
        let feastol = mipsolver.mipdata().feastol;
        let mut localdom = HighsDomain::clone_boxed(worker.get_global_domain());
        let mut integer_feasible = true;

        let numintcols = self.intcols.len();
        for i in 0..numintcols {
            let col = self.intcols[i];
            let c = col as usize;
            let mut intval = point[c];
            let mut rounded = 0.0;
            // check if solution value of integer-constrained variable is
            // actually integral
            let feasible = fractionality(intval, Some(&mut rounded)) <= feastol;
            integer_feasible = integer_feasible && feasible;
            if !feasible {
                continue;
            }
            // use rounded solution value and check against bounds
            intval = rounded;
            intval = min_f(localdom.col_upper_[c], intval);
            intval = max_f(localdom.col_lower_[c], intval);

            if !fix_and_propagate(&mut localdom, worker, col, intval) {
                return false;
            }
        }

        if numintcols as HighsInt != mipsolver.num_col() {
            let mut lprelax =
                setup_rounding_lp(mipsolver, worker, &localdom, numintcols, "HighsPrimalHeuristics::tryRoundedPoint");

            let st = lprelax.resolve_lp(None);

            if st == Status::kInfeasible {
                conflict_from_infeasible_lp(&lprelax, worker, &localdom);
                return false;
            } else if HighsLpRelaxation::unscaled_primal_feasible(st) {
                let lpsol = lprelax.get_lp_solver().get_solution().col_value.clone();
                if !integer_feasible {
                    // there may be fractional integer variables -> try ziRound
                    // heuristic
                    self.zi_round(worker, &lpsol);
                    return self.try_solution(&lpsol, solution_source, worker);
                } else {
                    // all integer variables are fixed -> add incumbent
                    self.add_incumbent(&lpsol, lprelax.get_objective(), solution_source, worker);
                    return true;
                }
            }
        }

        let sol = localdom.col_lower_.clone();
        self.try_solution(&sol, solution_source, worker)
    }

    pub fn linesearch_rounding(
        &mut self,
        worker: &mut HighsMipWorker,
        point1: &[f64],
        point2: &[f64],
        solution_source: i32,
    ) -> bool {
        let mipsolver = self.mipsolver();
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.feastol;
        let numintcols = self.intcols.len();
        let mut roundedpoint: Vec<f64> = vec![0.0; mipsolver.num_col() as usize];

        let mut alpha = 0.0;
        debug_assert!(mipdata.uplocks.len() as HighsInt == mipsolver.num_col());
        debug_assert!(point1.len() as HighsInt == mipsolver.num_col());
        debug_assert!(point2.len() as HighsInt == mipsolver.num_col());

        while alpha < 1.0 {
            let mut nextalpha = 1.0;
            let mut reachedpoint2 = true;
            for i in 0..numintcols {
                let c = self.intcols[i] as usize;
                if mipdata.uplocks[c] == 0 {
                    roundedpoint[c] = (max_f(point1[c], point2[c]) - feastol).ceil();
                    continue;
                }

                if mipdata.downlocks[c] == 0 {
                    roundedpoint[c] = (min_f(point1[c], point2[c]) + feastol).floor();
                    continue;
                }

                let convexcomb = (1.0 - alpha) * point1[c] + alpha * point2[c];
                let intpoint2 = (point2[c] + 0.5).floor();
                roundedpoint[c] = (convexcomb + 0.5).floor();

                if roundedpoint[c] == intpoint2 {
                    continue;
                }

                reachedpoint2 = false;
                let tmpalpha = (roundedpoint[c] + 0.5 + feastol - point1[c]) / (point2[c] - point1[c]).abs();
                if tmpalpha < nextalpha && tmpalpha > alpha + 1e-2 {
                    nextalpha = tmpalpha;
                }
            }

            if self.try_rounded_point(worker, &roundedpoint, solution_source) {
                return true;
            }

            if reachedpoint2 {
                return false;
            }

            alpha = nextalpha;
        }

        false
    }

    pub fn randomized_rounding(&mut self, worker: &mut HighsMipWorker, relaxationsol: &[f64]) {
        let mipsolver = self.mipsolver();
        if relaxationsol.len() != mipsolver.num_col() as usize {
            return;
        }
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.feastol;

        let mut localdom = HighsDomain::clone_boxed(worker.get_global_domain());
        let use_worker_randgen = mipdata.parallel_lock_active();

        for k in 0..self.intcols.len() {
            let i = self.intcols[k];
            let iu = i as usize;
            let mut intval;
            if mipdata.uplocks[iu] == 0 {
                intval = (relaxationsol[iu] - feastol).ceil();
            } else if mipdata.downlocks[iu] == 0 {
                intval = (relaxationsol[iu] + feastol).floor();
            } else {
                let randgen = if use_worker_randgen { &mut worker.randgen } else { &mut self.randgen };
                intval = (relaxationsol[iu] + randgen.real(0.1, 0.9)).floor();
            }

            intval = min_f(localdom.col_upper_[iu], intval);
            intval = max_f(localdom.col_lower_[iu], intval);

            if !fix_and_propagate(&mut localdom, worker, i, intval) {
                return;
            }
        }

        if mipdata.integer_cols.len() != mipsolver.num_col() as usize {
            let mut lprelax = setup_rounding_lp(
                mipsolver,
                worker,
                &localdom,
                self.intcols.len(),
                "HighsPrimalHeuristics::randomizedRounding",
            );

            let st = lprelax.resolve_lp(None);

            if st == Status::kInfeasible {
                conflict_from_infeasible_lp(&lprelax, worker, &localdom);
            } else if HighsLpRelaxation::unscaled_primal_feasible(st) {
                let sol = lprelax.get_lp_solver().get_solution().col_value.clone();
                self.add_incumbent(&sol, lprelax.get_objective(), kSolutionSourceRandomizedRounding, worker);
            }
        } else {
            let sol = localdom.col_lower_.clone();
            self.try_solution(&sol, kSolutionSourceRandomizedRounding, worker);
        }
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
