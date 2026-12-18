//! Port of `highs/mip/HighsSeparation.cpp`, `highs/mip/HighsSeparation.h`.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::kHighsInf;
use crate::mip::highs_clique_table::{CliqueUpdates, HighsCliqueTable};
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::{HighsCutPool, HighsCutSet};
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::{HighsImplications, Probing};
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::{DualProofTargets, HighsLpRelaxation, LpCutPools, LpDomain, Status};
use crate::mip::highs_machine_sched_separator::HighsMachineSchedSeparator;
use crate::mip::highs_mip_solver::{HighsMipSolver, NodeBatch, NodeHeuristics};
use crate::mip::highs_mip_solver_data::{CutCliques, HighsMipSolverData, MipProgress};
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker, MipView, ParallelSearch, WorkerContext};
use crate::mip::highs_mip_solver_data::{SearchInputs, SearchPlan, search_inputs, search_plan};
use crate::mip::mip_timer::kMipClockNodeSearchSeparation;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::mip::highs_modk_separator::HighsModkSeparator;
use crate::mip::highs_path_separator::HighsPathSeparator;
use crate::mip::highs_separator::{CutView, Separator};
use crate::mip::highs_tableau_separator::HighsTableauSeparator;
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[derive(Default)]
pub struct HighsSeparation {
    impl_bound_clock: HighsInt,
    clique_clock: HighsInt,
    separators: Vec<Box<dyn Separator + Send>>,
    cutset: HighsCutSet,
}

impl HighsSeparation {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsSeparation {
        // The C++ asks the profiling for clocks only in code that is commented
        // out, and always sets 990 and 991.
        let separators: Vec<Box<dyn Separator + Send>> = vec![
            Box::new(HighsTableauSeparator::new(mipsolver)),
            Box::new(HighsPathSeparator::new(mipsolver)),
            Box::new(HighsModkSeparator::new(mipsolver)),
            Box::new(HighsMachineSchedSeparator::new(mipsolver)),
        ];
        HighsSeparation {
            impl_bound_clock: 990,
            clique_clock: 991,
            separators,
            cutset: HighsCutSet::default(),
        }
    }
}

/// Probing and clique subsumption can change the tables only between batches.
pub(crate) enum SeparationInput<'a, T> {
    Serial(&'a mut T),
    Parallel(&'a T),
}

impl<T> std::ops::Deref for SeparationInput<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Serial(input) => input,
            Self::Parallel(input) => input,
        }
    }
}

/// Only separator state survives between rounds. The master switches from the
/// global domain and pools to private copies when the second worker starts.
pub(crate) struct SeparationRound<'a> {
    pub(super) lp: &'a mut HighsLpRelaxation,
    global: &'a mut HighsDomain,
    cutpool: &'a mut HighsCutPool,
    global_pool: Option<&'a HighsCutPool>,
    conflicts: &'a mut HighsConflictPool,
    pc: &'a mut HighsPseudocost,
    cliques: SeparationInput<'a, HighsCliqueTable>,
    implications: SeparationInput<'a, HighsImplications>,
    updates: Option<CliqueUpdates<'a>>,
    master_domain: Option<&'a mut HighsDomain>,
    initial_entries: HighsInt,
    redcost: Option<&'a mut HighsRedcostFixing>,
    integral_cols: &'a [HighsInt],
    lower_bound: f64,
    pub(super) serial: Option<SerialRound<'a>>,
    feastol: f64,
    root_obj: f64,
    upper_limit: f64,
    global_limit: f64,
}

pub(super) struct SerialRound<'a> {
    pub(super) plan: SearchPlan<'a>,
    heuristic_lp_iterations: i64,
    sb_lp_iterations: i64,
    entries_after_presolve: &'a HighsInt,
    progress: &'a mut MipProgress,
    others: &'a mut [Box<HighsMipWorker>],
    sepa_iters: &'a mut i64,
    root: bool,
}

#[derive(Clone, Copy)]
pub(super) enum RoundSolver<'a> {
    Serial(&'a HighsMipSolver),
    Parallel(&'a ParallelSearch<'a>, &'a std::cell::RefCell<crate::lp_data::h_struct::HighsProfiling>),
}

impl<'a> RoundSolver<'a> {
    pub(super) fn serial(self) -> &'a HighsMipSolver {
        let Self::Serial(ms) = self else { unreachable!("serial operation in parallel separation") };
        ms
    }

    fn cuts(self, serial: Option<&'a SerialRound<'_>>) -> CutView<'a> {
        match self {
            Self::Serial(ms) => {
                let s = serial.unwrap();
                CutView::Serial(ms, &s.plan, s.progress, s.heuristic_lp_iterations)
            }
            Self::Parallel(batch, profile) => CutView::Search(MipView::Parallel(batch, profile)),
        }
    }
}

// Borrow only the read fields, leaving the LP, pools and domains available
// for the solve. Each view ends before the next write to the master state.
macro_rules! round_view {
    ($view:ident, $round:ident, $solver:ident) => {
        let inputs;
        let $view = match $solver {
            RoundSolver::Serial(ms) => {
                let s = $round.serial.as_ref().unwrap();
                inputs = SearchInputs {
                    plan: s.plan, progress: s.progress, nodequeue: $round.updates.as_ref().unwrap().nodequeue,
                    cliquetable: &$round.cliques, implications: &$round.implications,
                    heuristic_lp_iterations: s.heuristic_lp_iterations, sb_lp_iterations: s.sb_lp_iterations, parallel: false,
                };
                MipView::Serial(ms, &inputs)
            }
            RoundSolver::Parallel(batch, profile) => MipView::Parallel(batch, profile),
        };
    };
}

impl<'a> SeparationRound<'a> {
    pub(super) fn refresh_iterations(&mut self, heur: i64, sb: i64) {
        if let Some(s) = &mut self.serial {
            s.heuristic_lp_iterations = heur;
            s.sb_lp_iterations = sb;
        }
    }

    pub(super) fn search<'s>(&'s mut self, solver: RoundSolver<'s>, state: &'s mut HighsMipWorker) -> (&'s mut HighsLpRelaxation, ActiveWorker<'s>) {
        let mut context = WorkerContext { solver, plan: None, cliques: None, heur_iters: 0, sb_iters: 0 };
        let cliques = self.serial.as_mut().map(|serial| {
            context.plan = Some(serial.plan);
            context.heur_iters = serial.heuristic_lp_iterations;
            context.sb_iters = serial.sb_lp_iterations;
            let (SeparationInput::Serial(table), SeparationInput::Serial(implications)) =
                (&mut self.cliques, &mut self.implications) else { unreachable!() };
            let updates = self.updates.as_mut().unwrap();
            CutCliques {
                entries_after_presolve: serial.entries_after_presolve,
                updates: CliqueUpdates {
                    parallel: false, upper_limit: serial.progress.upper_limit, debug_solution: updates.debug_solution,
                    nodequeue: updates.nodequeue, pruned_treeweight: updates.pruned_treeweight,
                },
                progress: serial.progress, others: serial.others, redcost: self.redcost.as_deref_mut().unwrap(),
                integral_cols: self.integral_cols, rows: self.lp.num_rows(), table, implications,
            }
        });
        context.cliques = cliques;
        (self.lp, ActiveWorker {
            context, state, global: self.global, cutpool: self.cutpool,
            conflicts: self.conflicts, pc: self.pc,
        })
    }

    pub(super) fn serial(solver: &'a HighsMipSolver, md: &'a mut HighsMipSolverData, root: bool)
        -> (Self, &'a mut HighsMipWorker, NodeBatch<'a>) {
        debug_assert!(!md.parallel_lock_active());
        debug_assert!(root || !md.has_multiple_workers());
        let budget = md.heuristic_budget();
        let heuristic_lp_iterations = md.heuristic_lp_iterations;
        let sb_lp_iterations = md.sb_lp_iterations;
        let (worker, others) = md.workers.split_first_mut().unwrap();
        let batch = NodeBatch {
            options: solver.options(), basis: &md.firstrootbasis, stop: &md.worker_lp_iterations_stop,
            lower_bound: md.progress.lower_bound,
            heuristics: NodeHeuristics::Serial {
                budget, state: &mut md.heuristics, heur_iters: &mut md.heuristic_lp_iterations, sb_iters: &mut md.sb_lp_iterations,
            },
        };
        let upper_limit = worker.upper_limit;
        (Self {
            lp: &mut md.lps[0], global: &mut md.domains[0], cutpool: &mut md.cutpools[0],
            conflicts: &mut md.conflictpools[0], pc: &mut md.pseudocosts[0],
            global_pool: None,
            master_domain: None,
            initial_entries: md.num_clique_entries_after_first_presolve,
            updates: Some(CliqueUpdates {
                parallel: false,
                upper_limit: md.progress.upper_limit,
                debug_solution: &md.debug_solution,
                nodequeue: &mut md.nodequeue,
                pruned_treeweight: &mut md.pruned_treeweight,
            }),
            cliques: SeparationInput::Serial(&mut md.cliquetable),
            implications: SeparationInput::Serial(&mut md.implications),
            redcost: Some(&mut md.redcostfixing),
            integral_cols: &md.integral_cols,
            lower_bound: md.progress.lower_bound,
            feastol: md.progress.feastol,
            root_obj: md.rootlpsolobj,
            upper_limit,
            global_limit: md.progress.upper_limit,
            serial: Some(SerialRound {
                plan: search_plan!(md), heuristic_lp_iterations, sb_lp_iterations,
                entries_after_presolve: &md.num_clique_entries_after_presolve, progress: &mut md.progress,
                others, sepa_iters: &mut md.sepa_lp_iterations, root,
            }),
        }, worker, batch)
    }

    /// LPs start at zero. The other arrays reserve slot zero for global data,
    /// even when only one worker in a parallel batch has a node.
    pub(super) fn parallel_workers(
        solver: &'a HighsMipSolver, md: &'a mut HighsMipSolverData, active: usize,
    ) -> impl Iterator<Item = (&'a mut HighsMipWorker, Self, NodeBatch<'a>, ParallelSearch<'a>)> {
        debug_assert!(md.parallel_lock_active());
        let allowed = md.more_heuristics_allowed(solver.submip);
        let state = &md.heuristics;
        let basis = &md.firstrootbasis;
        let stop = &md.worker_lp_iterations_stop;
        let options = solver.options();
        let (pool, pools) = md.cutpools.split_first_mut().unwrap();
        let global_pool = &**pool;
        let cliques = &md.cliquetable;
        let implications = &md.implications;
        let integral_cols = &md.integral_cols;
        let initial_entries = md.num_clique_entries_after_first_presolve;
        let lower_bound = md.progress.lower_bound;
        let feastol = md.progress.feastol;
        let root_obj = md.rootlpsolobj;
        let global_limit = md.progress.upper_limit;
        let (domain, domains) = md.domains.split_first_mut().unwrap();
        let (conflicts, conflict_pools) = md.conflictpools.split_first_mut().unwrap();
        let parallel = ParallelSearch {
            inputs: search_inputs!(md, true), domain, cuts: global_pool, conflicts,
            options, model: solver.model(), original: solver.orig_model(), timer: &solver.timer_, submip: solver.submip,
            submip_level: solver.submip_level, worker_count: md.workers.len(),
            terminator: &solver.terminator_, termination_status: &solver.termination_status_,
        };
        let domains = domains[..active].iter_mut().zip(&mut md.pseudocosts[1..=active]);
        let pools = pools[..active].iter_mut().zip(&mut conflict_pools[..active]);
        md.workers[..active].iter_mut().zip(&mut md.lps[..active]).zip(domains).zip(pools)
            .map(move |(((worker, lp), (global, pc)), (cutpool, conflicts))| {
                let round = Self {
                    lp, global, pc, cutpool, conflicts, integral_cols,
                    global_pool: Some(global_pool),
                    cliques: SeparationInput::Parallel(cliques),
                    implications: SeparationInput::Parallel(implications),
                    updates: None,
                    master_domain: None,
                    initial_entries,
                    redcost: None,
                    lower_bound,
                    serial: None,
                    feastol,
                    root_obj,
                    upper_limit: worker.upper_limit,
                    global_limit,
                };
                let batch = NodeBatch {
                    options, basis, stop, lower_bound,
                    heuristics: NodeHeuristics::Parallel { state, allowed },
                };
                (worker.as_mut(), round, batch, parallel)
            })
    }

    fn resolve(&mut self, solver: RoundSolver<'_>, local: Option<&mut HighsDomain>, worker: &mut HighsMipWorker) -> Status {
        if let RoundSolver::Parallel(..) = solver {
            let (lp, mut active) = self.search(solver, worker);
            return lp.resolve_worker_lp(&active, local).finish_worker(&mut active);
        }
        let rows = self.lp.num_rows();
        let domain = match local {
            Some(changes) => LpDomain::Local { changes: Some(changes), global: self.global },
            None => LpDomain::Root(self.global),
        };
        round_view!(ms, self, solver);
        let result = self.lp.resolve_lp(ms, self.cutpool, domain, ms.mipdata().progress.upper_limit);
        let serial = self.serial.as_mut().unwrap();
        let (SeparationInput::Serial(table), SeparationInput::Serial(implications)) =
            (&mut self.cliques, &mut self.implications) else { unreachable!() };
        let updates = self.updates.as_mut().unwrap();
        let mut resources = CutCliques {
            entries_after_presolve: serial.entries_after_presolve,
            updates: CliqueUpdates {
                parallel: false, upper_limit: serial.progress.upper_limit, debug_solution: updates.debug_solution,
                nodequeue: updates.nodequeue, pruned_treeweight: updates.pruned_treeweight,
            },
            progress: serial.progress, others: serial.others, redcost: self.redcost.as_deref_mut().unwrap(),
            integral_cols: self.integral_cols, rows, table, implications,
        };
        if let Some((sol, obj, source)) = &result.candidate {
            resources.publish(solver.serial(), self.global, Some(worker), self.cutpool.get_num_cuts(),
                self.conflicts.get_num_conflicts(), sol, *obj, *source, true, false);
        }
        let status = result.finish(self.global, Some(&mut resources));
        updates.upper_limit = resources.updates.upper_limit;
        // C++ reads mipdata.upper_limit and the worker's limit live, so an
        // incumbent found by this resolve applies to the rest of the round.
        self.global_limit = serial.progress.upper_limit;
        self.upper_limit = worker.upper_limit;
        status
    }

    /// The C++ lambda `propagateAndResolve`.
    fn propagate_and_resolve(&mut self, solver: RoundSolver<'_>, mut local: Option<&mut HighsDomain>, worker: &mut HighsMipWorker, status: &mut Status) -> HighsInt {
        let global_infeasible = self.global.infeasible();
        let propdomain = local.as_deref_mut().unwrap_or(self.global);
        if propdomain.infeasible() || global_infeasible {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        let state = self.implications.state(self.global_limit, self.serial.is_none());
        propdomain.propagate(state.with_cliques(&self.cliques));
        if propdomain.infeasible() {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        // only modify cliquetable for master worker.
        if local.is_none() && let SeparationInput::Serial(cliques) = &mut self.cliques {
            cliques.cleanup_fixed(state, self.global);
        }

        let global_infeasible = self.global.infeasible();
        let propdomain = local.as_deref_mut().unwrap_or(self.global);
        if global_infeasible {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        let num_bound_chgs = propdomain.get_changed_cols().len() as HighsInt;

        while !local.as_deref().unwrap_or(self.global).get_changed_cols().is_empty() {
            round_view!(ms, self, solver);
            self.lp.set_objective_limit(ms, self.upper_limit);
            *status = self.resolve(solver, local.as_deref_mut(), worker);
            if !HighsLpRelaxation::scaled_optimal(*status) {
                return -1;
            }

            if self.serial.as_ref().is_some_and(|s| s.root) && let Some(fixing) = &mut self.redcost && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                let propdomain = local.as_deref_mut().unwrap_or(self.global);
                round_view!(mipsolver, self, solver);
                fixing.add_root_redcost_with_view(mipsolver, self.cutpool, self.lp, propdomain, self.integral_cols, self.lower_bound, self.feastol);
                if self.upper_limit != kHighsInf {
                    let state = self.implications.state(self.global_limit, self.serial.is_none());
                    fixing.propagate_root_redcost(propdomain, state.with_cliques(&self.cliques), self.integral_cols, self.lower_bound);
                }
            }
        }

        num_bound_chgs
    }

    pub(super) fn separation_round(
        &mut self, mipsolver: RoundSolver<'_>, state: &mut HighsSeparation, mut local: Option<&mut HighsDomain>,
        worker: &mut HighsMipWorker, status: &mut Status,
    ) -> HighsInt {
        let parallel = self.serial.is_none();
        let feastol = self.feastol;
        if !parallel && let Some(mut profiling) = mipsolver.serial().profiling() {
            profiling.start(state.impl_bound_clock, false);
        }
        let feasible = if let (SeparationInput::Serial(implications), SeparationInput::Serial(cliquetable)) =
            (&mut self.implications, &mut self.cliques)
        {
            let probing = Probing {
                updates: self.updates.as_mut().unwrap(),
                cliquetable,
                pseudocost: self.pc,
            };
            implications.probe_fractional_columns(
                mipsolver.serial(), self.lp, self.global, probing, self.master_domain.as_deref_mut(), self.initial_entries,
            )
        } else {
            true
        };
        if feasible {
            round_view!(ms, self, mipsolver);
            self.implications.separate_implied_bounds(ms, self.lp, self.cutpool, feastol, self.global);
        }
        if !parallel && let Some(mut profiling) = mipsolver.serial().profiling() {
            profiling.stop(state.impl_bound_clock);
        }

        let mut ncuts: HighsInt = 0;
        let mut numboundchgs = self.propagate_and_resolve(mipsolver, local.as_deref_mut(), worker, status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        if !parallel && let Some(mut profiling) = mipsolver.serial().profiling() {
            profiling.start(state.clique_clock, false);
        }
        let sol = &self.lp.get_lp_solver().get_solution().col_value;
        let cuts = mipsolver.cuts(self.serial.as_ref());
        match &mut self.cliques {
            SeparationInput::Serial(table) => table.separate_cliques(cuts, self.global, sol, self.cutpool, feastol),
            SeparationInput::Parallel(table) => {
                table.find_clique_cuts(cuts, sol, self.cutpool, feastol, &mut worker.randgen, &mut worker.sepa_stats.num_neighbourhood_queries);
            }
        }
        if !parallel && let Some(mut profiling) = mipsolver.serial().profiling() {
            profiling.stop(state.clique_clock);
        }

        numboundchgs = self.propagate_and_resolve(mipsolver, local.as_deref_mut(), worker, status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        let lp = &mut *self.lp;
        if let Some(domain) = local.as_deref_mut() {
            round_view!(ms, self, mipsolver);
            lp.compute_basic_degenerate_duals(ms, self.cutpool, feastol, Some(DualProofTargets {
                local: domain, global: self.global, conflicts: self.conflicts, pseudocost: self.pc,
            }));
        }

        let cuts = mipsolver.cuts(self.serial.as_ref());
        let queue = match mipsolver {
            RoundSolver::Serial(_) => &*self.updates.as_ref().unwrap().nodequeue,
            RoundSolver::Parallel(batch, _) => batch.inputs.nodequeue,
        };
        let mut trans_lp = HighsTransformedLp::new(cuts, queue, self.cutpool, lp, &mut self.implications, self.global, self.master_domain.as_deref_mut(), &self.cliques);
        if self.global.infeasible() {
            *status = Status::kInfeasible;
            return 0;
        }
        let mut lp_aggregator = HighsLpAggregator::new(lp);
        let serial = match (&mut self.cliques, &mut self.implications, self.updates.as_mut()) {
            (SeparationInput::Serial(table), SeparationInput::Serial(implications), Some(updates)) => {
                Some(crate::mip::highs_separator::SerialCliques {
                    table, implications, updates, master: self.master_domain.as_deref_mut(),
                })
            }
            (SeparationInput::Parallel(_), SeparationInput::Parallel(_), None) => None,
            _ => unreachable!("cliques and implications share the round's access mode"),
        };
        let mut domain = crate::mip::highs_separator::SeparatorDomain {
            solver: cuts,
            global: self.global, global_pool: self.global_pool.as_deref(), serial,
        };

        for separator in &mut state.separators {
            separator.run(lp, &mut lp_aggregator, &mut trans_lp, &mut domain, self.cutpool);
            if domain.global.infeasible() {
                *status = Status::kInfeasible;
                return 0;
            }
        }

        numboundchgs = self.propagate_and_resolve(mipsolver, local.as_deref_mut(), worker, status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        let lp = &mut *self.lp;
        let propdomain = local.as_deref_mut().unwrap_or(self.global);
        let sol = &lp.get_lp_solver().get_solution().col_value;
        self.cutpool.separate(sol, propdomain, &mut state.cutset, feastol);
        if let Some(pool) = self.global_pool {
            pool.separate_global(sol, propdomain, &mut state.cutset, feastol, self.cutpool);
        }

        if state.cutset.num_cuts() > 0 {
            ncuts += state.cutset.num_cuts();
            lp.add_cuts(&mut state.cutset);
            *status = self.resolve(mipsolver, local.as_deref_mut(), worker);
            // As in C++, the cuts age even when the resolve failed
            let lp = &mut *self.lp;
            let propdomain = local.unwrap_or(self.global);
            round_view!(mipsolver, self, mipsolver);
            lp.perform_aging(mipsolver, Some(LpCutPools { local: self.cutpool, global: self.global_pool }));
            if lp.get_status() == Status::kError {
                *status = Status::kError;
                return ncuts;
            }

            // only for the master domain.
            if self.serial.as_ref().is_some_and(|s| s.root) && let Some(fixing) = &mut self.redcost && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                fixing.add_root_redcost_with_view(mipsolver, self.cutpool, lp, propdomain, self.integral_cols, self.lower_bound, self.feastol);
                if self.global_limit != kHighsInf {
                    let ctx = self.implications.state(self.global_limit, self.serial.is_none()).with_cliques(&self.cliques);
                    fixing.propagate_root_redcost(propdomain, ctx, self.integral_cols, self.lower_bound);
                }
            }
        }

        ncuts
    }

    pub(super) fn separate(&mut self, mipsolver: RoundSolver<'_>, worker: &mut HighsMipWorker) {
        if let Some(serial) = &self.serial {
            mipsolver.serial().profiling().unwrap().start(kMipClockNodeSearchSeparation as HighsInt, false);
            self.global_limit = serial.progress.upper_limit;
            self.updates.as_mut().unwrap().upper_limit = self.global_limit;
        }
        self.upper_limit = worker.upper_limit;
        let optimality_limit = worker.optimality_limit;
        let mut status = self.lp.get_status();
        if HighsLpRelaxation::scaled_optimal(status) && !self.lp.get_fractional_integers().is_empty() {
            let firstobj = self.root_obj;
            while self.lp.get_objective() < optimality_limit {
                let lastobj = self.lp.get_objective();
                let mut nlpiters = -self.lp.get_num_lp_iterations();
                let ncuts = worker.with_search(|search, worker| {
                    let mut state = std::mem::take(&mut worker.separation);
                    let ncuts = self.separation_round(mipsolver, &mut state, Some(search.get_local_domain_mut()), worker, &mut status);
                    worker.separation = state;
                    ncuts
                });
                nlpiters += self.lp.get_num_lp_iterations();

                if let Some(serial) = &mut self.serial {
                    *serial.sepa_iters += nlpiters;
                    serial.progress.total_lp_iterations += nlpiters;
                } else {
                    worker.sepa_stats.sepa_lp_iterations += nlpiters;
                }

                if ncuts == 0 || !HighsLpRelaxation::scaled_optimal(status) || self.lp.get_fractional_integers().is_empty() {
                    break;
                }

                // if the objective improved considerably we continue
                if (self.lp.get_objective() - firstobj) <= max_f(lastobj - firstobj, self.feastol) * 1.01 {
                    break;
                }
            }
        } else {
            round_view!(ms, self, mipsolver);
            self.lp.perform_aging(ms, Some(LpCutPools { local: self.cutpool, global: self.global_pool }));
            self.cutpool.perform_aging();
        }
        if self.serial.is_some() {
            mipsolver.serial().profiling().unwrap().stop(kMipClockNodeSearchSeparation as HighsInt);
        }
    }
}

#[test]
fn separation_uses_the_live_round_without_installed_data() {
    use crate::highs_api::highs::Highs;
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::h_struct::HighsSolution;
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::lp_data::highs_lp::HighsLp;

    crate::parallel::highs_parallel::initialize_scheduler(1);
    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    // The relaxation allows x = 1.5, but propagation must enforce x <= 1.
    let mut model = HighsLp::default();
    model.num_col_ = 1;
    model.num_row_ = 1;
    model.col_cost_ = vec![-1.0];
    model.col_lower_ = vec![0.0];
    model.col_upper_ = vec![2.0];
    model.row_lower_ = vec![0.0];
    model.row_upper_ = vec![3.0];
    model.integrality_ = vec![HighsVarType::kInteger];
    model.a_matrix_.start_ = vec![0, 1];
    model.a_matrix_.index_ = vec![0];
    model.a_matrix_.value_ = vec![2.0];
    model.set_matrix_dimensions();
    let solution = HighsSolution::default();
    let mut solver = HighsMipSolver::new(&mut callback, highs.get_options(), &model, &solution, false, 0);
    solver.set_profiling(crate::lp_data::h_struct::HighsProfiling::default().for_worker(false));
    let mut data = HighsMipSolverData::new(&solver);
    data.progress.feastol = 1e-6;
    data.progress.epsilon = 1e-9;
    data.integral_cols.push(0);
    data.integer_cols.push(0);
    data.uplocks.push(1);
    data.downlocks.push(1);
    data.rowintegral.push(1);
    data.setup_propagation_rows(&model);
    data.domains[0].setup_propagation(&solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, None);
    let worker = HighsMipWorker::new(&solver, data.get_domain(), &data.progress, data.propagation());
    data.workers.push(worker);
    let ms = RoundSolver::Serial(&solver);
    for root in [false, true] {
        let (mut round, worker, _) = SeparationRound::serial(&solver, &mut data, root);
        round_view!(view, round, ms);
        round.lp.load_model(view, round.global).unwrap();
        let mut status = round.resolve(ms, None, worker);
        assert!(HighsLpRelaxation::scaled_optimal(status));
        assert_eq!(round.lp.get_objective(), -1.5);
        if root {
            let mut state = HighsSeparation::new(&solver);
            assert_eq!(round.separation_round(ms, &mut state, None, worker, &mut status), 1);
            assert!(state.separators.iter().all(|s| s.get_num_calls() == 1));
            assert_eq!(round.global.col_upper_[0], 1.0);
        } else {
            round.separate(ms, worker);
            assert_eq!(worker.search().get_local_domain().col_upper_[0], 1.0);
            assert_eq!(round.global.col_upper_[0], 2.0);
        }
        assert_eq!(round.lp.get_objective(), -1.0);
    }
}
