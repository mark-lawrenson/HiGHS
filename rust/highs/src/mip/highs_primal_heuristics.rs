//! Port of `highs/mip/HighsPrimalHeuristics.cpp`, `highs/mip/HighsPrimalHeuristics.h`.
#![forbid(unsafe_code)]

use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::{kHighsOffString, kHighsOnString, HighsModelStatus};
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status};
use crate::lp_data::h_const::{kHighsInf, HighsVarType, ObjSense};
use crate::lp_data::highs_lp_utils::{calculate_row_values_quad, get_lp_row_bounds};
use crate::mip::highs_mip_solver_data::{
    kSolutionSourceCentralRounding, kSolutionSourceFeasibilityPump, kSolutionSourceRandomizedRounding,
    kSolutionSourceShifting, kSolutionSourceZiRound, CutCliques, HighsMipSolverData,
};
use crate::simplex::simplex_const::kSimplexStrategyPrimal;
use std::collections::HashSet;
use crate::util::highs_c_double::HighsCDouble;
use std::collections::HashMap;
use crate::util::highs_utils::fractionality;
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::{ActiveWorker, MipView};
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_search::HighsSearch;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use crate::io::highs_io::highs_bool_to_string;
use crate::lp_data::h_const::{kChooseRecord, kSolveTime, kSubSolverSubMip};
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_mip_solver_data::kSolutionSourceSubMip;
use crate::mip::highs_pseudocost::HighsPseudocostInitialization;
use crate::mip::mip_timer::kMipClockSubMipSolve;
use crate::util::highs_integers::HighsIntegers;
use crate::util::std_algo::partition;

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
fn fix_and_propagate(localdom: &mut HighsDomain, worker: &mut ActiveWorker<'_>, col: HighsInt, val: f64) -> bool {
    localdom.fix_col(worker.solver.mipdata().propagation(), col, val, Reason::branching());
    if localdom.infeasible() {
        localdom.conflict_analysis(worker.solver.mipdata().conflict_inputs(), worker.conflicts, worker.global, worker.pc);
        return false;
    }
    localdom.propagate(worker.solver.mipdata().propagation());
    if localdom.infeasible() {
        localdom.conflict_analysis(worker.solver.mipdata().conflict_inputs(), worker.conflicts, worker.global, worker.pc);
        return false;
    }
    true
}

/// The LP of tryRoundedPoint and randomizedRounding: the model with the
/// bounds of `localdom`, its iteration limit and presolve or root basis.
fn setup_rounding_lp(
    mipsolver: MipView<'_>,
    worker: &mut ActiveWorker<'_>,
    localdom: &HighsDomain,
    numintcols: usize,
    origin: &str,
) -> HighsLpRelaxation {
    let mipdata = mipsolver.mipdata();
    // LP relaxation instantiation
    let mut lprelax = HighsLpRelaxation::new(mipsolver.options());
    lprelax.load_model(mipsolver, worker.global);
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
fn conflict_from_infeasible_lp(
    lprelax: &HighsLpRelaxation, worker: &mut ActiveWorker<'_>, cliques: Option<&mut CutCliques<'_>>, localdom: &HighsDomain,
) {
    let mut inds: Vec<HighsInt> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    let mut rhs = 0.0;
    if lprelax.compute_dual_inf_proof(worker.global, &mut inds, &mut vals, &mut rhs) {
        let mut cut_gen = HighsCutGeneration::new(worker.solver, lprelax, worker.cutpool);
        let domain = &mut *worker.global;
        if cut_gen.generate_conflict(localdom, domain, &mut inds, &mut vals, &mut rhs) {
            let serial = cliques.expect("only serial rounding inserts into the global pool");
            serial.extract(domain, &inds, &vals, rhs);
        }
    }
}

/// `std::pair<double, u64>` operator<.
#[inline]
fn pair_less(a: (f64, u64), b: (f64, u64)) -> bool {
    a.0 < b.0 || (!(b.0 < a.0) && a.1 < b.1)
}

/// `HeuristicNeighbourhood`: the fixing rate of a local domain.
struct HeuristicNeighbourhood {
    fixed_cols: HashSet<HighsInt>,
    start_checked_changes: usize,
    n_checked_changes: usize,
    num_total: HighsInt,
}

impl HeuristicNeighbourhood {
    fn new(mipsolver: MipView<'_>, dom: &HighsDomain) -> Self {
        let start = dom.get_domain_change_stack().len();
        let mut num_fixed: HighsInt = 0;
        for &i in mipsolver.mipdata().integral_cols {
            if dom.col_lower_[i as usize] == dom.col_upper_[i as usize] {
                num_fixed += 1;
            }
        }
        let num_total = mipsolver.mipdata().integral_cols.len() as HighsInt - num_fixed;
        HeuristicNeighbourhood {
            fixed_cols: HashSet::new(),
            start_checked_changes: start,
            n_checked_changes: start,
            num_total,
        }
    }

    fn get_fixing_rate(&mut self, dom: &HighsDomain) -> f64 {
        while self.n_checked_changes < dom.get_domain_change_stack().len() {
            let col = dom.get_domain_change_stack()[self.n_checked_changes].column;
            self.n_checked_changes += 1;
            if dom.variable_type(col) == HighsVarType::kContinuous {
                continue;
            }
            if dom.is_fixed(col) {
                self.fixed_cols.insert(col);
            }
        }

        if self.num_total != 0 { self.fixed_cols.len() as f64 / self.num_total as f64 } else { 0.0 }
    }

    fn backtracked(&mut self) {
        self.n_checked_changes = self.start_checked_changes;
        if !self.fixed_cols.is_empty() {
            self.fixed_cols.clear();
        }
    }
}

fn calc_fix_val(rootchange: f64, fracval: f64, cost: f64) -> f64 {
    // reinforce direction of this solution away from root
    // solution if the change is at least 0.4
    // otherwise take the direction where the objective gets worse
    // if objective is zero round to nearest integer
    if rootchange >= 0.4 {
        fracval.ceil()
    } else if rootchange <= -0.4 {
        fracval.floor()
    } else if cost > 0.0 {
        fracval.ceil()
    } else if cost < 0.0 {
        fracval.floor()
    } else {
        (fracval + 0.5).floor()
    }
}

const kDepthFirstNodeLimit: i64 = 1000;

/// Propagates `localdom` after a branching; on infeasibility runs conflict
/// analysis and returns false.
fn propagate_or_conflict(localdom: &mut HighsDomain, worker: &mut ActiveWorker<'_>) -> bool {
    localdom.propagate(worker.solver.mipdata().propagation());
    if localdom.infeasible() {
        localdom.conflict_analysis(worker.solver.mipdata().conflict_inputs(), worker.conflicts, worker.global, worker.pc);
        return false;
    }
    true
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

#[derive(Clone, Default)]
pub struct HighsPrimalHeuristics {
    intcols: Vec<HighsInt>,
    success_observations: f64,
    num_success_observations: HighsInt,
    infeas_observations: f64,
    num_infeas_observations: HighsInt,

    randgen: HighsRandom,
}

impl HighsPrimalHeuristics {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsPrimalHeuristics {
        HighsPrimalHeuristics {
            randgen: HighsRandom::new(mipsolver.options().random_seed as u32),
            ..Self::default()
        }
    }

    fn sub_mip_should_retry(
        &mut self,
        worker: &mut ActiveWorker<'_>,
        heur: &HighsSearch,
        fixingrate: f64,
        maxfixingrate: &mut f64,
        targetdepth: &mut HighsInt,
    ) -> bool {
        let mipdata = worker.solver.mipdata();
        let new_lp_iterations = *worker.state.get_heur_lp_iterations() + heur.get_local_lp_iterations();
        if new_lp_iterations + mipdata.heuristic_lp_iterations
            > 100000
                + ((mipdata.progress.total_lp_iterations - mipdata.heuristic_lp_iterations - mipdata.sb_lp_iterations) >> 1)
        {
            *worker.state.get_heur_lp_iterations() = new_lp_iterations;
            return false;
        }

        *targetdepth = heur.get_current_depth() / 2;
        if *targetdepth <= 1 || worker.state.search().check_limits(worker, 0) {
            *worker.state.get_heur_lp_iterations() = new_lp_iterations;
            return false;
        }
        *maxfixingrate = fixingrate * 0.5;
        true
    }

    pub fn setup_int_cols(&mut self, cols: &[HighsInt], uplocks: &[HighsInt], downlocks: &[HighsInt], ct: &HighsCliqueTable, feastol: f64) {
        self.intcols = cols.to_vec();

        pdqsort_by(&mut self.intcols, |&c1, &c2| {
            let (u1, u2) = (c1 as usize, c2 as usize);
            let lock_score1 = (feastol + uplocks[u1] as f64) * (feastol + downlocks[u1] as f64);
            let lock_score2 = (feastol + uplocks[u2] as f64) * (feastol + downlocks[u2] as f64);

            if lock_score1 > lock_score2 {
                return true;
            }
            if lock_score2 > lock_score1 {
                return false;
            }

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

    fn solve_sub_mip(
        &mut self,
        worker: &mut ActiveWorker<'_>,
        mut cliques: Option<&mut CutCliques<'_>>,
        lp: &HighsLp,
        basis: &HighsBasis,
        fixing_rate: f64,
        col_lower: Vec<f64>,
        col_upper: Vec<f64>,
        maxleaves: HighsInt,
        maxnodes: HighsInt,
        stallnodes: HighsInt,
    ) -> bool {
        let mipsolver = worker.solver;
        let mipdata = mipsolver.mipdata();
        let mut submipoptions = mipsolver.options().clone();
        let mut submip = lp.clone();

        // set bounds and restore integrality of the lp relaxation copy
        submip.col_lower_ = col_lower;
        submip.col_upper_ = col_upper;
        submip.integrality_ = mipsolver.model().integrality_.clone();
        submip.offset_ = 0.0;

        // set limits
        submipoptions.mip_max_leaves = maxleaves;
        submipoptions.output_flag = false;

        let mut profiling = mipsolver.profiling();

        let allow_submip_log = true;
        if allow_submip_log && lp.num_col_ == -54 && lp.num_row_ == -172 {
            submipoptions.output_flag = true;
            if profiling.sub_solver_ {
                print!(
                    "HighsPrimalHeuristics::solveSubMip ({}, {}) with output_flag = {}\n",
                    lp.num_col_ as i32,
                    lp.num_row_ as i32,
                    highs_bool_to_string(submipoptions.output_flag, 2)
                );
            }
        }
        submipoptions.set_log_options();

        submipoptions.mip_max_nodes = maxnodes;
        submipoptions.mip_max_stall_nodes = stallnodes;
        submipoptions.mip_pscost_minreliable = 0;
        submipoptions.time_limit -= mipsolver.timer().read(0);
        submipoptions.objective_bound = worker.state.upper_limit;

        if !mipsolver.submip() {
            let mut curr_abs_gap = worker.state.upper_limit - mipdata.progress.lower_bound;

            if curr_abs_gap == kHighsInf {
                curr_abs_gap = mipdata.progress.lower_bound.abs();
                if curr_abs_gap == kHighsInf {
                    curr_abs_gap = 0.0;
                }
            }

            submipoptions.mip_rel_gap = 0.0;
            submipoptions.mip_abs_gap = mipdata.progress.feastol * max_f(curr_abs_gap, 1000.0);
        }

        // check if only root presolve is allowed
        if submipoptions.mip_root_presolve_only {
            submipoptions.presolve = kHighsOffString.to_string();
        } else {
            submipoptions.presolve = kHighsOnString.to_string();
        }
        submipoptions.mip_detect_symmetry = false;
        submipoptions.mip_heuristic_effort = 0.8;
        // setup solver and run it

        let mut solution = HighsSolution::default();
        solution.value_valid = false;
        solution.dual_valid = false;
        if !mipsolver.submip() && !mipsolver.parallel() {
            profiling.start(kMipClockSubMipSolve, false);
        }
        profiling.solve_call("MIP", mipsolver.submip());
        // Only the parent dispatches MIP callbacks. Concurrent sub-MIPs must
        // not take mutable references to the parent's callback buffers.
        let mut callback = Default::default();
        let mut submipsolver =
            HighsMipSolver::new(&mut callback, &submipoptions, &submip, &solution, true, mipsolver.submip_level() + 1);
        submipsolver.terminator_ = mipsolver.terminator().clone();
        submipsolver.pscostinit = Some(HighsPseudocostInitialization::new(worker.pc, 1));
        // Stop the solve timer so that presolve/solve/postsolve for the
        // sub-MIP are timed independently
        let was_running_solve = profiling.running(kSolveTime as HighsInt, kChooseRecord as HighsInt);
        if was_running_solve {
            profiling.stop(kSolveTime as HighsInt);
        }
        // Only start timing the submip if the calling MIP isn't a sub-MIP
        if profiling.sub_solver_ {
            let thread = profiling.my_thread();
            print!(
                "\nHighsPrimalHeuristics::solveSubMip Before run() for {}MIP at depth {:2} on thread {:2}\n",
                if mipsolver.submip() { "sub-" } else { "    " },
                mipsolver.submip_level() as i32,
                thread as i32
            );
        }
        if !mipsolver.submip() {
            profiling.start(kSubSolverSubMip as HighsInt, false);
        }
        // Ensure that sub-solver call time data accumulate in the sub-MIP record
        profiling.set_sub_mip(true);
        submipsolver.with_profiling(&mut profiling, |solver| {
            solver.run_with_start(Some(basis), Some(&mipdata.cliquetable), Some(&mipdata.implications));
        });
        if profiling.sub_solver_ {
            let thread = profiling.my_thread();
            print!(
                "HighsPrimalHeuristics::solveSubMip After  run() for {}MIP at depth {:2} on thread {:2}\n\n",
                if mipsolver.submip() { "sub-" } else { "    " },
                mipsolver.submip_level() as i32,
                thread as i32
            );
        }
        // Ensure that further sub-solver call time data accumulate in the
        // MIP or sub-MIP record, according to whether the calling MIP is a
        // sub-MIP
        profiling.set_sub_mip(mipsolver.submip());
        if !mipsolver.submip() {
            profiling.stop(kSubSolverSubMip as HighsInt);
        }
        worker.state.update_heur_stats_max_sub_mip_level(submipsolver.max_submip_level + 1);
        if !mipsolver.submip() && !mipsolver.parallel() {
            // Only stop timing the submip if the calling MIP isn't a sub-MIP
            profiling.stop(kMipClockSubMipSolve);
        }
        if was_running_solve {
            // Re-start the solve timer now that presolve/solve/postsolve for
            // the sub-MIP have been timed independently
            let restart = true;
            profiling.start(kSolveTime as HighsInt, restart);
        }
        drop(profiling);
        if submipsolver.mipdata_.is_null() {
            print!("HighsPrimalHeuristics::solveSubMip: submipsolver.mipdata_ is nullptr\n");
            debug_assert!(!submipsolver.mipdata_.is_null());
        }
        if submipsolver.terminate() {
            worker.state.set_heur_termination_status(submipsolver.termination_status());
            return false;
        }
        if !submipsolver.mipdata_.is_null() {
            let subdata = submipsolver.mipdata();
            let num_unfixed = (mipdata.integral_cols.len() + mipdata.continuous_cols.len()) as f64;
            let adjustmentfactor = ((1.0 - fixing_rate) * mipdata.integral_cols.len() as f64
                + mipdata.continuous_cols.len() as f64)
                / max_f(1.0, num_unfixed);
            let adjusted_lp_iterations = (adjustmentfactor * subdata.progress.total_lp_iterations as f64) as usize as i64;
            worker.state.update_heur_stats_lp_iters(
                adjusted_lp_iterations,
                subdata.progress.total_repair_lp,
                subdata.progress.total_repair_lp_feasible,
                subdata.progress.total_repair_lp_iterations,
            );
            if mipsolver.submip() {
                let serial = cliques.as_deref_mut().expect("sub-MIPs run serially");
                serial.progress.num_nodes += std::cmp::max(1i64, (adjustmentfactor * submipsolver.node_count_ as f64) as i64);
            }
        }

        if submipsolver.modelstatus_.get() == HighsModelStatus::kInfeasible {
            worker.state.update_heur_stats_infeas_observations(fixing_rate);
        }
        if submipsolver.node_count_ <= 1 && submipsolver.modelstatus_.get() == HighsModelStatus::kInfeasible {
            return false;
        }
        let old_upper_limit = worker.state.upper_limit;
        if submipsolver.modelstatus_.get() != HighsModelStatus::kInfeasible && !submipsolver.original_solution.read().unwrap().values.is_empty() {
            let sol = submipsolver.original_solution.read().unwrap().values.clone();
            worker.try_solution(cliques, &sol, kSolutionSourceSubMip);
        }

        if worker.state.upper_limit < old_upper_limit {
            // remember fixing rate as good
            worker.state.update_heur_stats_success_observations(fixing_rate);
        }

        true
    }

    pub fn determine_target_fixing_rate(&mut self, worker: &mut ActiveWorker<'_>) -> f64 {
        let mut low_fixing_rate = 0.6;
        let mut high_fixing_rate = 0.6;

        if self.get_num_infeas_observations(worker) != 0 {
            let infeas_rate =
                self.get_infeas_observations(worker) / self.get_num_infeas_observations(worker) as f64;
            high_fixing_rate = 0.9 * infeas_rate;
            low_fixing_rate = min_f(low_fixing_rate, high_fixing_rate);
        }

        if self.get_num_success_observations(worker) != 0 {
            let success_fixing_rate =
                self.get_success_observations(worker) / self.get_num_success_observations(worker) as f64;
            low_fixing_rate = min_f(low_fixing_rate, 0.9 * success_fixing_rate);
            high_fixing_rate = max_f(success_fixing_rate * 1.1, high_fixing_rate);
        }

        let randgen =
            if worker.solver.parallel() { &mut worker.state.randgen } else { &mut self.randgen };
        randgen.real(low_fixing_rate, high_fixing_rate)
    }

    pub(super) fn root_reduced_cost(&mut self, worker: &mut ActiveWorker<'_>, cliques: &mut CutCliques<'_>) {
        let mipsolver = worker.solver;
        let mipdata = mipsolver.mipdata();
        let mut lurking_bounds = cliques.redcost.get_lurking_bounds(mipsolver.serial(), worker.global);
        if 10 * lurking_bounds.len() < mipdata.integral_cols.len() {
            return;
        }
        pdqsort_by(&mut lurking_bounds, |a, b| a.0 > b.0);

        let mut localdom = HighsDomain::clone_boxed(worker.global, worker.locked_pools());

        let mut neighbourhood = HeuristicNeighbourhood::new(mipsolver, &localdom);

        let mut curr_cutoff;
        let lower_bound = mipdata.progress.lower_bound + mipdata.progress.feastol;

        for domchg in &lurking_bounds {
            curr_cutoff = domchg.0;

            if curr_cutoff <= lower_bound {
                break;
            }

            if localdom.is_active(&domchg.1) {
                continue;
            }
            localdom.change_bound(worker.solver.mipdata().propagation(), domchg.1, Reason::branching());

            loop {
                localdom.propagate(worker.solver.mipdata().propagation());
                if localdom.infeasible() {
                    localdom.conflict_analysis(
                        worker.solver.mipdata().conflict_inputs(),
                        worker.conflicts,
                        worker.global,
                        worker.pc,
                    );

                    let newlb = max_f(cliques.progress.lower_bound, curr_cutoff);
                    cliques.progress.update_lower_bound(mipsolver.serial(), newlb, true, true);

                    localdom.backtrack(worker.solver.mipdata().progress.upper_limit);
                    if localdom.get_branch_depth() == 0 {
                        break;
                    }
                    neighbourhood.backtracked();
                    continue;
                }
                break;
            }
            let fixing_rate = neighbourhood.get_fixing_rate(&localdom);
            if fixing_rate >= 0.5 {
                break;
            }
        }

        let fixing_rate = neighbourhood.get_fixing_rate(&localdom);
        if fixing_rate < 0.3 {
            return;
        }

        self.solve_sub_mip(
            worker,
            Some(cliques),
            mipsolver.model(),
            &mipdata.firstrootbasis,
            fixing_rate,
            localdom.col_lower_.clone(),
            localdom.col_upper_.clone(),
            500, // std::max(50, int(0.05 * (mipsolver.mipdata_->num_leaves))),
            200 + (mipdata.progress.num_nodes / 20) as HighsInt,
            12,
        );
    }

    pub(super) fn RENS(&mut self, worker: &mut ActiveWorker<'_>, active_lp: &HighsLpRelaxation, cliques: &mut Option<CutCliques<'_>>, relaxationsol: &[f64]) {
        let mipsolver = worker.solver;
        // return if domain is infeasible
        if worker.global.infeasible() {
            return;
        }

        let mut heur = HighsSearch::heuristic(worker);

        // The C++ works on a copy of intcols when the parallel lock is
        // active and on this->intcols otherwise; either way it then only
        // reads it, so erase the fixed columns from a copy and store it back
        // when the C++ would have erased in place.
        let globaldom = &mut *worker.global;
        let mut intcols: Vec<HighsInt> = self.intcols.clone();
        intcols.retain(|&i| !globaldom.is_fixed(i));
        if !mipsolver.parallel() {
            self.intcols.clone_from(&intcols);
        }

        // LP relaxation instantiation
        let mut heurlp = HighsLpRelaxation::clone_from_other(active_lp);
        // only use the global upper limit as LP limit so that dual proofs are
        // valid
        heurlp.set_objective_limit(mipsolver, worker.state.upper_limit);
        heurlp.set_adjust_symmetric_branching_col(false);

        heurlp.get_lp_solver_mut().change_cols_bounds_by_range(
            0,
            mipsolver.num_col() - 1,
            &heur.localdom.col_lower_,
            &heur.localdom.col_upper_,
        );
        heur.localdom.clear_changed_cols();
        heur.create_new_node();

        // determine the initial number of unfixed variables fixing rate to
        // decide if the problem is restricted enough to be considered for
        // solving a submip
        let mut maxfixingrate = self.determine_target_fixing_rate(worker);
        let mut fixingrate;
        let stop = false;
        let mut targetdepth: HighsInt = 1;
        let mut nbacktracks: HighsInt = -1;
        let mut neighbourhood = HeuristicNeighbourhood::new(mipsolver, &heur.localdom);
        'retry: loop {
        nbacktracks += 1;
        neighbourhood.backtracked();
        if heur.get_current_depth() > targetdepth {
            if !heur.backtrack_until_depth(worker, &mut heurlp, targetdepth) {
                *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
                return;
            }
        }

        debug_assert!(heur.has_node());
        loop {
            heur.evaluate_node(mipsolver, worker, &mut heurlp, cliques);
            if heur.current_node_pruned() {
                nbacktracks += 1;
                if worker.global.infeasible() {
                    *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
                    return;
                }

                if !heur.backtrack(worker, &mut heurlp, true) {
                    break;
                }
                neighbourhood.backtracked();
                continue;
            }

            fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
            if fixingrate >= maxfixingrate {
                break;
            }
            if stop {
                break;
            }
            if nbacktracks >= 10 {
                break;
            }

            let mut num_branched: HighsInt = 0;
            let stop_fixing_rate = min_f(1.0 - (1.0 - neighbourhood.get_fixing_rate(&heur.localdom)) * 0.9, maxfixingrate);
            let relaxationsol = heurlp.get_solution().col_value.clone();
            let feastol = mipsolver.mipdata().progress.feastol;
            for &i in &intcols {
                let iu = i as usize;
                if heur.localdom.col_lower_[iu] == heur.localdom.col_upper_[iu] {
                    continue;
                }

                let mut downval = (relaxationsol[iu] + feastol).floor();
                let mut upval = (relaxationsol[iu] - feastol).ceil();

                downval = min_f(downval, heur.localdom.col_upper_[iu]);
                upval = max_f(upval, heur.localdom.col_lower_[iu]);
                if heur.localdom.col_lower_[iu] < downval {
                    num_branched += 1;
                    heur.branch_upwards(worker, i, downval, downval - 0.5);
                    if !propagate_or_conflict(&mut heur.localdom, worker) {
                        break;
                    }
                }
                if heur.localdom.col_upper_[iu] > upval {
                    num_branched += 1;
                    heur.branch_downwards(worker, i, upval, upval + 0.5);
                    if !propagate_or_conflict(&mut heur.localdom, worker) {
                        break;
                    }
                }

                if neighbourhood.get_fixing_rate(&heur.localdom) >= stop_fixing_rate {
                    break;
                }
            }

            if num_branched == 0 {
                    let get_fix_val = |dom: &HighsDomain, col: HighsInt, fracval: f64| -> f64 {
                        let c = col as usize;
                        let mipdata = mipsolver.mipdata();
                        let mut fixval = calc_fix_val(
                            if mipdata.rootlpsol.is_empty() { 0.0 } else { fracval - mipdata.rootlpsol[c] },
                            fracval,
                            mipsolver.model().col_cost_[c],
                        );
                        // make sure we do not set an infeasible domain
                        fixval = min_f(dom.col_upper_[c], fixval);
                        fixval = max_f(dom.col_lower_[c], fixval);
                        fixval
                    };

                let nfrac = heurlp.get_fractional_integers().len() as u64;
                pdqsort_by(&mut heurlp.fractionalints, |a, b| {
                    pair_less(
                        ((get_fix_val(&heur.localdom, a.0, a.1) - a.1).abs(), HighsHashHelpers::hash(&(((a.0 as u64) << 32) + nfrac))),
                        ((get_fix_val(&heur.localdom, b.0, b.1) - b.1).abs(), HighsHashHelpers::hash(&(((b.0 as u64) << 32) + nfrac))),
                    )
                });

                let mut change = 0.0;
                // select a set of fractional variables to fix
                let fracints = heurlp.get_fractional_integers().clone();
                for fracint in fracints {
                    let fixval = get_fix_val(&heur.localdom, fracint.0, fracint.1);
                    let c = fracint.0 as usize;

                    if heur.localdom.col_lower_[c] < fixval {
                        num_branched += 1;
                        heur.branch_upwards(worker, fracint.0, fixval, fracint.1);
                        if !propagate_or_conflict(&mut heur.localdom, worker) {
                            break;
                        }

                        fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                    }

                    if heur.localdom.col_upper_[c] > fixval {
                        num_branched += 1;
                        heur.branch_downwards(worker, fracint.0, fixval, fracint.1);
                        if !propagate_or_conflict(&mut heur.localdom, worker) {
                            break;
                        }

                        fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                    }

                    if fixingrate >= maxfixingrate {
                        break;
                    }

                    change += (fixval - fracint.1).abs();
                    if change >= 0.5 {
                        break;
                    }
                }
            }

            if num_branched == 0 {
                break;
            }
            heurlp.flush_domain(&mut heur.localdom, false);
        }

        // if there is no node left it means we backtracked to the global
        // domain and the subproblem was solved with the dive
        if !heur.has_node() {
            *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
            return;
        }
        // determine the fixing rate to decide if the problem is restricted
        // enough to be considered for solving a submip

        fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
        if fixingrate < 0.1 || (mipsolver.submip() && mipsolver.mipdata().progress.num_improving_sols != 0) {
            // heur.childselrule = ChildSelectionRule::kBestCost;
            heur.pc_mut(worker).set_min_reliable(0);
            heur.solve_depth_first(mipsolver, worker, &mut heurlp, cliques, 10, kDepthFirstNodeLimit);
            *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
            if mipsolver.submip() {
                let nodes = *heur.get_local_nodes();
                cliques.as_mut().expect("sub-MIPs run serially").progress.num_nodes += nodes;
            }
            return;
        }

        heurlp.remove_obsolete_rows(mipsolver, None);
        let mipdata = mipsolver.mipdata();
        let node_reduction_factor: HighsInt = if mipsolver.parallel() {
            std::cmp::max(1 as HighsInt, mipsolver.worker_count() as HighsInt / 4)
        } else {
            1
        };
        let maxnodes = (200 + mipdata.progress.num_nodes / (node_reduction_factor as i64 * 20)) as HighsInt;
        let solve_sub_mip_return = self.solve_sub_mip(
            worker,
            cliques.as_mut(),
            heurlp.get_lp(),
            heurlp.get_lp_solver().get_basis(),
            fixingrate,
            heur.localdom.col_lower_.clone(),
            heur.localdom.col_upper_.clone(),
            500, // std::max(50, int(0.05 * (mipsolver.mipdata_->num_leaves))),
            maxnodes,
            12,
        );
        if worker.state.terminator_terminated() {
            return;
        }
        if !solve_sub_mip_return {
            if self.sub_mip_should_retry(worker, &heur, fixingrate, &mut maxfixingrate, &mut targetdepth) {
                continue 'retry;
            }
            return;
        }

        *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
        return;
        }

    }

    pub(super) fn RINS(&mut self, worker: &mut ActiveWorker<'_>, active_lp: &HighsLpRelaxation, cliques: &mut Option<CutCliques<'_>>, relaxationsol: &[f64]) {
        let mipsolver = worker.solver;
        // return if domain is infeasible
        if worker.global.infeasible() {
            return;
        }

        if relaxationsol.len() != mipsolver.num_col() as usize {
            return;
        }

        // The C++ works on a copy of intcols when the parallel lock is
        // active and on this->intcols otherwise; either way it then only
        // reads it, so erase the fixed columns from a copy and store it back
        // when the C++ would have erased in place.
        let globaldom = &mut *worker.global;
        let mut intcols: Vec<HighsInt> = self.intcols.clone();
        intcols.retain(|&i| !globaldom.is_fixed(i));
        if !mipsolver.parallel() {
            self.intcols.clone_from(&intcols);
        }

        let mut heur = HighsSearch::heuristic(worker);

        // LP relaxation instantiation
        let mut heurlp = HighsLpRelaxation::clone_from_other(active_lp);
        // only use the global upper limit as LP limit so that dual proofs are
        // valid
        heurlp.set_objective_limit(mipsolver, worker.state.upper_limit);
        heurlp.set_adjust_symmetric_branching_col(false);

        heurlp.get_lp_solver_mut().change_cols_bounds_by_range(
            0,
            mipsolver.num_col() - 1,
            &heur.localdom.col_lower_,
            &heur.localdom.col_upper_,
        );
        heur.localdom.clear_changed_cols();
        heur.create_new_node();

        // determine the initial number of unfixed variables fixing rate to
        // decide if the problem is restricted enough to be considered for
        // solving a submip
        let mut maxfixingrate = self.determine_target_fixing_rate(worker);
        let minfixingrate = 0.25;
        let mut fixingrate;
        let stop = false;
        let mut nbacktracks: HighsInt = -1;
        let mut targetdepth: HighsInt = 1;
        let mut neighbourhood = HeuristicNeighbourhood::new(mipsolver, &heur.localdom);
        'retry: loop {
        nbacktracks += 1;
        neighbourhood.backtracked();
        if heur.get_current_depth() > targetdepth {
            if !heur.backtrack_until_depth(worker, &mut heurlp, targetdepth) {
                *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
                return;
            }
        }

        debug_assert!(heur.has_node());
        loop {
            heur.evaluate_node(mipsolver, worker, &mut heurlp, cliques);
            if heur.current_node_pruned() {
                nbacktracks += 1;
                if worker.global.infeasible() {
                    *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
                    return;
                }

                if !heur.backtrack(worker, &mut heurlp, true) {
                    break;
                }
                neighbourhood.backtracked();
                continue;
            }

            fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
            if stop {
                break;
            }
            if fixingrate >= maxfixingrate {
                break;
            }
            if nbacktracks >= 10 {
                break;
            }

            let feastol = mipsolver.mipdata().progress.feastol;
            // partition the fractional variables to consider which ones
            // should we fix in this dive first if there is an incumbent, we
            // dive towards the RINS neighbourhood
            let mut fixcandend = {
                let incumbent = &mipsolver.mipdata().progress.incumbent;
                partition(&mut heurlp.fractionalints, |fracvar| {
                    let c = fracvar.0 as usize;
                    (relaxationsol[c] - incumbent[c]).abs() <= feastol
                })
            };

            let mut fixtolpsol = true;

            let get_fix_val = |dom: &HighsDomain, fixtolpsol: bool, col: HighsInt, fracval: f64| -> f64 {
                let c = col as usize;
                let mut fixval;
                if fixtolpsol {
                    // RINS neighbourhood (with extension)
                    fixval = (relaxationsol[c] + 0.5).floor();
                } else {
                    // reinforce direction of this solution away from root
                    // solution if the change is at least 0.4
                    // otherwise take the direction where the objective gets
                    // worse if objective is zero round to nearest integer
                    fixval = calc_fix_val(
                        fracval - mipsolver.mipdata().rootlpsol[c],
                        fracval,
                        mipsolver.model().col_cost_[c],
                    );
                }
                // make sure we do not set an infeasible domain
                fixval = min_f(dom.col_upper_[c], fixval);
                fixval = max_f(dom.col_lower_[c], fixval);
                fixval
            };

            // no candidates left to fix for getting to the neighbourhood,
            // therefore we switch to a different diving strategy until the
            // minimal fixing rate is reached
            let mut num_branched: HighsInt = 0;
            if fixcandend == 0 {
                fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                let stop_fixing_rate = min_f(maxfixingrate, 1.0 - (1.0 - fixingrate) * 0.9);
                let currlpsol = heurlp.get_solution().col_value.clone();
                for &i in &intcols {
                    let iu = i as usize;
                    if heur.localdom.col_lower_[iu] == heur.localdom.col_upper_[iu] {
                        continue;
                    }

                    if (currlpsol[iu] - mipsolver.mipdata().progress.incumbent[iu]).abs() <= feastol {
                        let fixval = HighsIntegers::nearest_integer(currlpsol[iu]) as f64;
                        if heur.localdom.col_lower_[iu] < fixval {
                            num_branched += 1;
                            heur.branch_upwards(worker, i, fixval, fixval - 0.5);
                            if !propagate_or_conflict(&mut heur.localdom, worker) {
                                break;
                            }

                            fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                        }
                        if heur.localdom.col_upper_[iu] > fixval {
                            num_branched += 1;
                            heur.branch_downwards(worker, i, fixval, fixval + 0.5);
                            if !propagate_or_conflict(&mut heur.localdom, worker) {
                                break;
                            }

                            fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                        }

                        if fixingrate >= stop_fixing_rate {
                            break;
                        }
                    }
                }

                if num_branched != 0 {
                    heurlp.flush_domain(&mut heur.localdom, false);
                    continue;
                }

                if fixingrate >= minfixingrate {
                    // if the RINS neighbourhood achieved a high enough
                    // fixing rate by itself we stop here
                    break;
                }
                fixcandend = heurlp.get_fractional_integers().len();
                // now sort the variables by their distance towards the value
                // they will be fixed to
                fixtolpsol = false;
            }

            // now sort the variables by their distance towards the value they
            // will be fixed to
            let nfrac = heurlp.get_fractional_integers().len() as u64;
            pdqsort_by(&mut heurlp.fractionalints[..fixcandend], |a, b| {
                pair_less(
                    (
                        (get_fix_val(&heur.localdom, fixtolpsol, a.0, a.1) - a.1).abs(),
                        HighsHashHelpers::hash(&(((a.0 as u64) << 32) + nfrac)),
                    ),
                    (
                        (get_fix_val(&heur.localdom, fixtolpsol, b.0, b.1) - b.1).abs(),
                        HighsHashHelpers::hash(&(((b.0 as u64) << 32) + nfrac)),
                    ),
                )
            });

            let mut change = 0.0;
            // select a set of fractional variables to fix
            let fracints: Vec<(HighsInt, f64)> = heurlp.get_fractional_integers()[..fixcandend].to_vec();
            for fracint in fracints {
                let fixval = get_fix_val(&heur.localdom, fixtolpsol, fracint.0, fracint.1);
                let c = fracint.0 as usize;

                if heur.localdom.col_lower_[c] < fixval {
                    num_branched += 1;
                    heur.branch_upwards(worker, fracint.0, fixval, fracint.1);
                    if heur.localdom.infeasible() {
                        heur.localdom.conflict_analysis(
                            worker.solver.mipdata().conflict_inputs(),
                            worker.conflicts,
                            worker.global,
                            worker.pc,
                        );
                        break;
                    }

                    fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                }

                if heur.localdom.col_upper_[c] > fixval {
                    num_branched += 1;
                    heur.branch_downwards(worker, fracint.0, fixval, fracint.1);
                    if heur.localdom.infeasible() {
                        heur.localdom.conflict_analysis(
                            worker.solver.mipdata().conflict_inputs(),
                            worker.conflicts,
                            worker.global,
                            worker.pc,
                        );
                        break;
                    }

                    fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
                }

                if fixingrate >= maxfixingrate {
                    break;
                }

                change += (fixval - fracint.1).abs();
                if change >= 0.5 {
                    break;
                }
            }

            if num_branched == 0 {
                break;
            }

            heurlp.flush_domain(&mut heur.localdom, false);
        }

        // if there is no node left it means we backtracked to the global
        // domain and the subproblem was solved with the dive
        if !heur.has_node() {
            *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
            return;
        }
        // determine the fixing rate to decide if the problem is restricted
        // enough to be considered for solving a submip

        fixingrate = neighbourhood.get_fixing_rate(&heur.localdom);
        if fixingrate < 0.1 || (mipsolver.submip() && mipsolver.mipdata().progress.num_improving_sols != 0) {
            // heur.childselrule = ChildSelectionRule::kBestCost;
            heur.pc_mut(worker).set_min_reliable(0);
            heur.solve_depth_first(mipsolver, worker, &mut heurlp, cliques, 10, kDepthFirstNodeLimit);
            *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
            if mipsolver.submip() {
                let nodes = *heur.get_local_nodes();
                cliques.as_mut().expect("sub-MIPs run serially").progress.num_nodes += nodes;
            }
            return;
        }

        heurlp.remove_obsolete_rows(mipsolver, None);
        let mipdata = mipsolver.mipdata();
        let node_reduction_factor: HighsInt = if mipsolver.parallel() {
            std::cmp::max(1 as HighsInt, mipsolver.worker_count() as HighsInt / 4)
        } else {
            1
        };
        let maxnodes = (200 + mipdata.progress.num_nodes / (node_reduction_factor as i64 * 20)) as HighsInt;
        let solve_sub_mip_return = self.solve_sub_mip(
            worker,
            cliques.as_mut(),
            heurlp.get_lp(),
            heurlp.get_lp_solver().get_basis(),
            fixingrate,
            heur.localdom.col_lower_.clone(),
            heur.localdom.col_upper_.clone(),
            500, // std::max(50, int(0.05 * (mipsolver.mipdata_->num_leaves))),
            maxnodes,
            12,
        );
        if worker.state.terminator_terminated() {
            return;
        }
        if !solve_sub_mip_return {
            if self.sub_mip_should_retry(worker, &heur, fixingrate, &mut maxfixingrate, &mut targetdepth) {
                continue 'retry;
            }
            return;
        }

        *worker.state.get_heur_lp_iterations() += heur.get_local_lp_iterations();
        return;
        }

    }

    pub(super) fn feasibility_pump(&mut self, worker: &mut ActiveWorker<'_>, active_lp: &HighsLpRelaxation, cliques: &mut CutCliques<'_>) {
        let mipsolver = worker.solver;
        let mipdata = mipsolver.serial().mipdata();
        // LP relaxation instantiation
        let mut lprelax = HighsLpRelaxation::clone_from_other(active_lp);
        // Never iterated, so the hash order does not matter.
        let mut referencepoints: HashSet<Vec<HighsInt>> = HashSet::new();
        let mut roundedsol: Vec<f64>;
        let mut status = lprelax.resolve_lp(mipsolver, worker.cutpool, None, Some((worker.state, worker.global)))
                .finish_worker(worker, Some(cliques));
        *worker.state.get_heur_lp_iterations() += lprelax.get_num_lp_iterations();

        let use_worker_randgen = mipsolver.parallel();
        macro_rules! randgen {
            () => {
                if use_worker_randgen { &mut worker.state.randgen } else { &mut self.randgen }
            };
        }

        let mask: Vec<HighsInt> = vec![1; mipsolver.num_col() as usize];
        let mut cost: Vec<f64> = vec![0.0; mipsolver.num_col() as usize];

        lprelax.get_lp_solver_mut().set_option_value("simplex_strategy", kSimplexStrategyPrimal);
        lprelax.set_objective_limit(mipsolver, kHighsInf);
        lprelax.get_lp_solver_mut().set_option_value("primal_simplex_bound_perturbation_multiplier", 0.0);

        lprelax.set_iteration_limit((5.0 * mipdata.avgrootlpiters) as HighsInt);

        while !lprelax.get_fractional_integers().is_empty() {
            // The C++ holds a reference; the solution does not change until
            // the resolve at the end of the iteration, after its last use.
            let lpsol: Vec<f64> = lprelax.get_lp_solver().get_solution().col_value.clone();
            roundedsol = lpsol.clone();

            let mut referencepoint: Vec<HighsInt> = Vec::with_capacity(mipdata.integer_cols.len());

            let mut localdom = HighsDomain::clone_boxed(worker.global, worker.locked_pools());
            for &i in &mipdata.integer_cols {
                debug_assert!(mipsolver.is_col_integer(i));
                let iu = i as usize;
                let mut intval = (roundedsol[iu] + randgen!().real(0.4, 0.6)).floor();
                intval = max_f(intval, localdom.col_lower_[iu]);
                intval = min_f(intval, localdom.col_upper_[iu]);
                roundedsol[iu] = intval;
                referencepoint.push(intval as HighsInt);
                if !localdom.infeasible() {
                    fix_and_propagate(&mut localdom, worker, i, intval);
                }
            }

            let mut havecycle = !referencepoints.insert(referencepoint.clone());
            let mut k = 0;
            while havecycle && k < 2 {
                for _ in 0..10 {
                    let flippos = randgen!().integer_sup(mipdata.integer_cols.len() as HighsInt) as usize;
                    let col = mipdata.integer_cols[flippos] as usize;
                    if roundedsol[col] > lpsol[col] {
                        roundedsol[col] = lpsol[col].floor() as HighsInt as f64;
                    } else if roundedsol[col] < lpsol[col] {
                        roundedsol[col] = lpsol[col].ceil() as HighsInt as f64;
                    } else if roundedsol[col] < worker.global.col_upper_[col] {
                        roundedsol[col] = worker.global.col_upper_[col];
                    } else {
                        roundedsol[col] = worker.global.col_lower_[col];
                    }

                    referencepoint[flippos] = roundedsol[col] as HighsInt;
                }
                havecycle = !referencepoints.insert(referencepoint.clone());
                k += 1;
            }

            if havecycle {
                return;
            }

            if self.linesearch_rounding(worker, cliques, &lpsol, &roundedsol, kSolutionSourceFeasibilityPump) {
                return;
            }

            if lprelax.get_num_lp_iterations() as f64 >= 1000.0 + mipdata.avgrootlpiters * 5.0 {
                break;
            }

            for &i in &mipdata.integer_cols {
                debug_assert!(mipsolver.is_col_integer(i));
                let iu = i as usize;

                if mipdata.uplocks[iu] == 0 || mipdata.downlocks[iu] == 0 {
                    cost[iu] = 0.0;
                } else if lpsol[iu] > roundedsol[iu] - mipdata.progress.feastol {
                    cost[iu] = -1.0 + randgen!().real(-1e-4, 1e-4);
                } else {
                    cost[iu] = 1.0 + randgen!().real(-1e-4, 1e-4);
                }
            }

            lprelax.get_lp_solver_mut().change_cols_cost_by_mask(&mask, &cost);
            let mut niters = -lprelax.get_num_lp_iterations();
            status = lprelax.resolve_lp(mipsolver, worker.cutpool, None, Some((worker.state, worker.global)))
                .finish_worker(worker, Some(cliques));
            niters += lprelax.get_num_lp_iterations();
            if niters == 0 {
                break;
            }
            *worker.state.get_heur_lp_iterations() += niters;
        }

        if lprelax.get_fractional_integers().is_empty() && HighsLpRelaxation::unscaled_primal_feasible(status) {
            let sol = lprelax.get_lp_solver().get_solution().col_value.clone();
            worker.publish(Some(cliques), &sol, lprelax.get_objective(), kSolutionSourceFeasibilityPump, true);
        }
    }

    pub(super) fn central_rounding(&mut self, worker: &mut ActiveWorker<'_>, cliques: &mut CutCliques<'_>) {
        let mipdata = worker.solver.serial().mipdata();
        if mipdata.analytic_center.len() != worker.solver.num_col() as usize {
            return;
        }

        if !mipdata.firstlpsol.is_empty() {
            self.linesearch_rounding(worker, cliques, &mipdata.firstlpsol, &mipdata.analytic_center, kSolutionSourceCentralRounding);
        } else if !mipdata.rootlpsol.is_empty() {
            self.linesearch_rounding(worker, cliques, &mipdata.rootlpsol, &mipdata.analytic_center, kSolutionSourceCentralRounding);
        } else {
            self.linesearch_rounding(worker, cliques, &mipdata.analytic_center, &mipdata.analytic_center, kSolutionSourceCentralRounding);
        }
    }

    pub(super) fn merge_statistics(mipsolver: &mut HighsMipSolver, mipdata: &mut HighsMipSolverData, worker: usize) {
        let stats = std::mem::take(&mut mipdata.workers[worker].heur_stats);
        mipdata.progress.total_repair_lp += stats.total_repair_lp;
        mipdata.progress.total_repair_lp_feasible += stats.total_repair_lp_feasible;
        mipdata.progress.total_repair_lp_iterations += stats.total_repair_lp_iterations;
        mipdata.heuristic_lp_iterations += stats.lp_iterations;
        mipdata.progress.total_lp_iterations += stats.lp_iterations;
        mipdata.heuristics.success_observations += stats.success_observations;
        mipdata.heuristics.num_success_observations += stats.num_success_observations;
        mipdata.heuristics.infeas_observations += stats.infeas_observations;
        mipdata.heuristics.num_infeas_observations += stats.num_infeas_observations;
        mipsolver.max_submip_level = std::cmp::max(mipsolver.max_submip_level, stats.max_submip_level);
        if stats.termination_status_ != HighsModelStatus::kNotset {
            mipsolver.termination_status_.get_or_init(|| stats.termination_status_);
        }
    }

    fn try_rounded_point(&mut self, worker: &mut ActiveWorker<'_>, cliques: &mut CutCliques<'_>, point: &[f64], solution_source: i32) -> bool {
        let mipsolver = worker.solver;
        let feastol = mipsolver.mipdata().progress.feastol;
        let mut localdom = HighsDomain::clone_boxed(worker.global, worker.locked_pools());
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

            let st = lprelax.resolve_lp(mipsolver, worker.cutpool, None, Some((worker.state, worker.global)))
                .finish_worker(worker, Some(cliques));

            if st == Status::kInfeasible {
                conflict_from_infeasible_lp(&lprelax, worker, Some(cliques), &localdom);
                return false;
            } else if HighsLpRelaxation::unscaled_primal_feasible(st) {
                let lpsol = lprelax.get_lp_solver().get_solution().col_value.clone();
                if !integer_feasible {
                    // there may be fractional integer variables -> try ziRound
                    // heuristic
                    self.zi_round(worker, cliques, &lpsol);
                    return worker.try_solution(Some(cliques), &lpsol, solution_source);
                } else {
                    // all integer variables are fixed -> add incumbent
                    worker.publish(Some(cliques), &lpsol, lprelax.get_objective(), solution_source, true);
                    return true;
                }
            }
        }

        let sol = localdom.col_lower_.clone();
        worker.try_solution(Some(cliques), &sol, solution_source)
    }

    fn linesearch_rounding(
        &mut self,
        worker: &mut ActiveWorker<'_>,
        cliques: &mut CutCliques<'_>,
        point1: &[f64],
        point2: &[f64],
        solution_source: i32,
    ) -> bool {
        let mipsolver = worker.solver;
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.progress.feastol;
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

            if self.try_rounded_point(worker, cliques, &roundedpoint, solution_source) {
                return true;
            }

            if reachedpoint2 {
                return false;
            }

            alpha = nextalpha;
        }

        false
    }

    pub(super) fn randomized_rounding(&mut self, worker: &mut ActiveWorker<'_>, mut cliques: Option<&mut CutCliques<'_>>, relaxationsol: &[f64]) {
        let mipsolver = worker.solver;
        if relaxationsol.len() != mipsolver.num_col() as usize {
            return;
        }
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.progress.feastol;

        let mut localdom = HighsDomain::clone_boxed(worker.global, worker.locked_pools());
        let use_worker_randgen = mipsolver.parallel();

        for k in 0..self.intcols.len() {
            let i = self.intcols[k];
            let iu = i as usize;
            let mut intval;
            if mipdata.uplocks[iu] == 0 {
                intval = (relaxationsol[iu] - feastol).ceil();
            } else if mipdata.downlocks[iu] == 0 {
                intval = (relaxationsol[iu] + feastol).floor();
            } else {
                let randgen = if use_worker_randgen { &mut worker.state.randgen } else { &mut self.randgen };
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

            let st = lprelax.resolve_lp(mipsolver, worker.cutpool, None, Some((worker.state, worker.global)))
                .finish_worker(worker, cliques.as_deref_mut());

            if st == Status::kInfeasible {
                conflict_from_infeasible_lp(&lprelax, worker, cliques, &localdom);
            } else if HighsLpRelaxation::unscaled_primal_feasible(st) {
                let sol = lprelax.get_lp_solver().get_solution().col_value.clone();
                worker.publish(cliques, &sol, lprelax.get_objective(), kSolutionSourceRandomizedRounding, true);
            }
        } else {
            let sol = localdom.col_lower_.clone();
            worker.try_solution(cliques, &sol, kSolutionSourceRandomizedRounding);
        }
    }

    pub(super) fn shifting(&mut self, worker: &mut ActiveWorker<'_>, active_lp: &HighsLpRelaxation, cliques: &mut CutCliques<'_>, relaxationsol: &[f64]) {
        let mipsolver = worker.solver;
        if relaxationsol.len() != mipsolver.num_col() as usize {
            return;
        }
        let mipdata = mipsolver.serial().mipdata();
        let feastol = mipdata.progress.feastol;

        let mut current_relax_solution: Vec<f64> = relaxationsol.to_vec();
        let mut t: HighsInt = 0;
        let current_lp = mipsolver.model();
        // The C++ copies the worker's LP relaxation here only to read its
        // fractional integers, which the copy constructor copies unchanged.
        let mut current_fractional_integers: Vec<(HighsInt, f64)> =
            active_lp.get_fractional_integers().clone();
        let use_worker_randgen = mipsolver.parallel();
        let mut current_infeasible_rows = mipdata.get_infeasible_rows(mipsolver.serial(), &current_relax_solution);
        let mut previous_infeasible_rows_size = current_infeasible_rows.len();
        let mut has_infeasible_constraints = !current_infeasible_rows.is_empty();
        let mut iterations_without_reductions: HighsInt = 0;
        let max_iterations_without_reductions: HighsInt = 5;
        let mut shift_iterations_set: HashMap<HighsInt, Vec<HighsInt>> = HashMap::new();

        let find_pair_by_index =
            |vec: &Vec<(HighsInt, f64)>, k: HighsInt| -> Option<usize> { vec.iter().position(|p| p.0 == k) };

        let is_maximization = mipsolver.orig_model().sense_ == ObjSense::kMaximize;

        while (!current_fractional_integers.is_empty() || has_infeasible_constraints)
            && iterations_without_reductions <= max_iterations_without_reductions
            && t <= mipdata.integer_cols.len() as HighsInt
        {
            t += 1;
            let mut fractional_integers_reduced = false;
            iterations_without_reductions += 1;
            if has_infeasible_constraints {
                // find an infeasible row that has a non-zero coefficient
                // a(row,col) where col in currentFractInt
                let mut fractional_integer_found = false;
                let mut r_index: usize = 0;
                while !fractional_integer_found && r_index != current_infeasible_rows.len() {
                    let r = current_infeasible_rows[r_index].0 as usize;
                    let start = mipdata.ar_start_[r] as usize;
                    let end = mipdata.ar_start_[r + 1] as usize;
                    for j_ind in start..end {
                        fractional_integer_found =
                            find_pair_by_index(&current_fractional_integers, mipdata.ar_index_[j_ind]).is_some();
                        if fractional_integer_found {
                            break;
                        }
                    }
                    r_index += 1;
                }
                let mut row_index = r_index as HighsInt - 1;
                if !fractional_integer_found {
                    // otherwise select a random infeasible row
                    let randgen = if use_worker_randgen { &mut worker.state.randgen } else { &mut self.randgen };
                    row_index = randgen.integer_sup(current_infeasible_rows.len() as HighsInt);
                }

                let (row, row_sense, infeasibility) = current_infeasible_rows[row_index as usize];
                let mut score_min = kHighsInf;
                let mut j_min = HighsInt::MAX;
                let mut x_j_min = kHighsInf;
                let mut aij_min = 0.0;
                let mut move_value_up = false;
                let start = mipdata.ar_start_[row as usize] as usize;
                let end = mipdata.ar_start_[row as usize + 1] as usize;
                for j_ind in start..end {
                    let j = mipdata.ar_index_[j_ind];
                    let ju = j as usize;

                    // skip fixed variables
                    if current_lp.col_lower_[ju] == current_lp.col_upper_[ju] {
                        continue;
                    }

                    let coef = mipdata.ar_value_[j_ind];
                    let cost = current_lp.col_cost_[ju];
                    let is_integer = current_lp.integrality_[ju] == HighsVarType::kInteger;
                    // repair with up-rounding, then with down-rounding
                    let candidates = [
                        (
                            1 as HighsInt,
                            mipdata.downlocks[ju],
                            (current_lp.col_upper_[ju] - current_relax_solution[ju]).abs() <= feastol,
                        ),
                        (
                            -1 as HighsInt,
                            mipdata.uplocks[ju],
                            (current_relax_solution[ju] - current_lp.col_lower_[ju]).abs() <= feastol,
                        ),
                    ];
                    for (direction, num_locks, is_at_bound) in candidates {
                        let dir = direction as f64;
                        if (row_sense < 0 || dir * coef > 0.0) && (row_sense > 0 || dir * coef < 0.0) {
                            continue;
                        }

                        // skip variables at bounds
                        if is_at_bound {
                            continue;
                        }

                        // search for column
                        let found = find_pair_by_index(&current_fractional_integers, j).is_some();

                        let mut score;
                        if found {
                            score = -1.0 + 1.0 / (num_locks + 1) as f64;
                        } else {
                            match shift_iterations_set.get(&j) {
                                Some(shifts) if !shifts.is_empty() => {
                                    score = 0.0;
                                    for &shift in shifts {
                                        let shift = shift as f64;
                                        if dir * shift > 0.0 {
                                            score += 1.1f64.powf(dir * shift - t as f64);
                                        }
                                    }
                                }
                                _ => score = dir * (if is_maximization { -cost } else { cost }),
                            }
                            if is_integer {
                                score += 1.0;
                            }
                        }

                        if score < score_min {
                            score_min = score;
                            j_min = j;
                            aij_min = coef;
                            x_j_min = current_relax_solution[ju];
                            move_value_up = direction > 0;
                        }
                    }
                }

                if j_min != HighsInt::MAX {
                    let jm = j_min as usize;
                    // Update current_fractional_integers
                    if let Some(pos) = find_pair_by_index(&current_fractional_integers, j_min) {
                        current_fractional_integers.remove(pos);
                        fractional_integers_reduced = true;
                    }
                    // Update current_relax_solution and shift_iterations_set
                    // (for not fractional integers)
                    if move_value_up {
                        if fractional_integers_reduced {
                            current_relax_solution[jm] = (x_j_min - feastol).ceil();
                        } else {
                            if current_lp.integrality_[jm] == HighsVarType::kInteger {
                                // variable is integer and not at the upper
                                // bound, so increment by 1.
                                current_relax_solution[jm] = x_j_min + 1.0;
                            } else {
                                current_relax_solution[jm] = min_f(
                                    x_j_min + infeasibility / aij_min.abs(),
                                    current_lp.col_upper_[jm] + feastol,
                                );
                            }
                            shift_iterations_set.entry(j_min).or_default().push(t);
                        }
                    } else {
                        if fractional_integers_reduced {
                            current_relax_solution[jm] = (x_j_min + feastol).floor();
                        } else {
                            if current_lp.integrality_[jm] == HighsVarType::kInteger {
                                // variable is integer and not at the lower
                                // bound, so decrement by 1.
                                current_relax_solution[jm] = x_j_min - 1.0;
                            } else {
                                current_relax_solution[jm] = max_f(
                                    x_j_min - infeasibility / aij_min.abs(),
                                    current_lp.col_lower_[jm] - feastol,
                                );
                            }

                            shift_iterations_set.entry(j_min).or_default().push(-t);
                        }
                    }
                }
            } else {
                let mut xi_max = -1.0;
                let mut delta_c_min = kHighsInf;
                let mut pind_j_min = HighsInt::MAX;
                let mut j_min = HighsInt::MAX;
                let mut x_j_min = kHighsInf;
                let mut sigma: HighsInt = 0;
                for i in 0..current_fractional_integers.len() {
                    let it = current_fractional_integers[i];
                    let col = it.0;
                    debug_assert!(col >= 0);
                    debug_assert!(col < mipsolver.num_col());
                    let cu = col as usize;

                    // (xi, roundedval, direction): down-rounding, then up
                    let candidates = [
                        (mipdata.uplocks[cu] as f64, (it.1 + feastol).floor(), -1 as HighsInt),
                        (mipdata.downlocks[cu] as f64, (it.1 - feastol).ceil(), 1 as HighsInt),
                    ];
                    for (xi, roundedval, direction) in candidates {
                        let c_min = current_lp.col_cost_[cu] * (roundedval - it.1);
                        if xi > xi_max || (xi == xi_max && c_min < delta_c_min) {
                            xi_max = xi;
                            delta_c_min = c_min;
                            pind_j_min = i as HighsInt;
                            j_min = col;
                            x_j_min = roundedval;
                            sigma = direction;
                        }
                    }
                }
                if sigma != 0 {
                    current_relax_solution[j_min as usize] = x_j_min;
                }
                if pind_j_min != HighsInt::MAX {
                    current_fractional_integers.remove(pind_j_min as usize);
                    fractional_integers_reduced = true;
                }
            }
            current_infeasible_rows = mipdata.get_infeasible_rows(mipsolver.serial(), &current_relax_solution);
            has_infeasible_constraints = !current_infeasible_rows.is_empty();
            if current_infeasible_rows.len() < previous_infeasible_rows_size || fractional_integers_reduced {
                iterations_without_reductions = 0;
            }
            previous_infeasible_rows_size = current_infeasible_rows.len();
        }
        // re-check for feasibility and add incumbent
        if has_infeasible_constraints {
            self.try_rounded_point(worker, cliques, &current_relax_solution, kSolutionSourceShifting);
        } else {
            if !current_fractional_integers.is_empty() {
                self.zi_round(worker, cliques, &current_relax_solution);
            } else {
                worker.try_solution(Some(cliques), &current_relax_solution, kSolutionSourceShifting);
            }
        }
    }

    pub(super) fn zi_round(&mut self, worker: &mut ActiveWorker<'_>, cliques: &mut CutCliques<'_>, relaxationsol: &[f64]) {
        let mipsolver = worker.solver;
        if relaxationsol.len() != mipsolver.num_col() as usize {
            return;
        }
        let feastol = mipsolver.mipdata().progress.feastol;

        let mut current_relax_solution: Vec<f64> = relaxationsol.to_vec();

        let zi = |x: f64| -> f64 { min_f((x - feastol).ceil() - x, x - (x + feastol).floor()) };

        let mut zi_total = HighsCDouble::from(0.0);
        for &i in &self.intcols {
            zi_total += zi(current_relax_solution[i as usize]);
        }

        if zi_total <= feastol {
            return;
        }

        let current_lp = mipsolver.model();
        let num_row = current_lp.num_row_ as usize;

        let mut row_activities: Vec<f64> = vec![0.0; num_row];
        let mut xrow_lower: Vec<f64> = vec![0.0; num_row];
        let mut xrow_upper: Vec<f64> = vec![0.0; num_row];

        let mut loop_count: HighsInt = 0;
        let max_loop_count: HighsInt = 5;
        let mut previous_zi_total;
        let mut improvement_in_feasibility = HighsCDouble::from(kHighsInf);

        while zi_total > feastol && improvement_in_feasibility > feastol && loop_count <= max_loop_count {
            previous_zi_total = zi_total;
            loop_count += 1;

            if current_lp.num_row_ > 0 {
                get_lp_row_bounds(current_lp, 0, current_lp.num_row_ - 1, &mut xrow_lower, &mut xrow_upper);
            }

            for &j in &self.intcols {
                let ju = j as usize;
                let relax_solution = current_relax_solution[ju];
                if fractionality(relax_solution, None) <= feastol {
                    continue;
                }

                row_activities.clear();
                row_activities.resize(num_row, 0.0);
                calculate_row_values_quad(current_lp, &current_relax_solution, &mut row_activities, -1);

                let mut min_row_ratio_for_upper = kHighsInf;
                let mut min_row_ratio_for_lower = kHighsInf;

                let a = &current_lp.a_matrix_;
                for el in a.start_[ju] as usize..a.start_[ju + 1] as usize {
                    let i = a.index_[el] as usize;
                    let aij = a.value_[el];

                    let slack_upper = xrow_upper[i] - row_activities[i];
                    let slack_lower = row_activities[i] - xrow_lower[i];
                    min_row_ratio_for_upper = min_f(
                        min_row_ratio_for_upper,
                        (if aij > 0.0 { slack_upper } else { -slack_lower }) / aij,
                    );
                    min_row_ratio_for_lower = min_f(
                        min_row_ratio_for_lower,
                        (if aij > 0.0 { slack_lower } else { -slack_upper }) / aij,
                    );
                }

                let upper_bound = min_f(current_lp.col_upper_[ju] - relax_solution, min_row_ratio_for_upper);
                let lower_bound = min_f(relax_solution - current_lp.col_lower_[ju], min_row_ratio_for_lower);

                let mut change = None;
                if (zi(relax_solution + upper_bound) - zi(relax_solution - lower_bound)).abs() <= feastol
                    && zi(relax_solution + upper_bound) < zi(relax_solution)
                {
                    let xcol_cost = current_lp.col_cost_[ju];
                    let ub_obj_change_smaller =
                        xcol_cost * (relax_solution + upper_bound) <= xcol_cost * (relax_solution - lower_bound);
                    let is_minimization = current_lp.sense_ == ObjSense::kMinimize;
                    if (is_minimization && ub_obj_change_smaller) || (!is_minimization && !ub_obj_change_smaller) {
                        change = Some(upper_bound);
                    } else {
                        change = Some(-lower_bound);
                    }
                } else if zi(relax_solution + upper_bound) < zi(relax_solution - lower_bound)
                    && zi(relax_solution + upper_bound) < zi(relax_solution)
                {
                    change = Some(upper_bound);
                } else if zi(relax_solution + upper_bound) > zi(relax_solution - lower_bound)
                    && zi(relax_solution - lower_bound) < zi(relax_solution)
                {
                    change = Some(-lower_bound);
                }
                if let Some(change) = change {
                    // performUpdates
                    let old_relax_solution = current_relax_solution[ju];
                    current_relax_solution[ju] += change;
                    zi_total = zi_total - zi(old_relax_solution) + zi(current_relax_solution[ju]);
                }
            }
            improvement_in_feasibility = previous_zi_total - zi_total;
        }
        // re-check for feasibility and add incumbent
        worker.try_solution(Some(cliques), &current_relax_solution, kSolutionSourceZiRound);
    }

    pub fn get_num_success_observations(&self, worker: &mut ActiveWorker<'_>) -> HighsInt {
        self.num_success_observations + *worker.state.get_heur_num_success_observations()
    }

    pub fn get_num_infeas_observations(&self, worker: &mut ActiveWorker<'_>) -> HighsInt {
        self.num_infeas_observations + *worker.state.get_heur_num_infeas_observations()
    }

    pub fn get_success_observations(&self, worker: &mut ActiveWorker<'_>) -> f64 {
        self.success_observations + *worker.state.get_heur_success_observations()
    }

    pub fn get_infeas_observations(&self, worker: &mut ActiveWorker<'_>) -> f64 {
        self.infeas_observations + *worker.state.get_heur_infeas_observations()
    }

    pub fn get_heuristic_random(&mut self, sup: HighsInt) -> HighsInt {
        self.randgen.integer_sup(sup)
    }
}
