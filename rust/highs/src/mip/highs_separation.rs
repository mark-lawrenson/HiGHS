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
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker, MipView, ParallelSearch};
use crate::mip::highs_mip_solver_data::search_inputs;
use crate::mip::mip_timer::kMipClockNodeSearchSeparation;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::mip::highs_modk_separator::HighsModkSeparator;
use crate::mip::highs_path_separator::HighsPathSeparator;
use crate::mip::highs_separator::Separator;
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
    serial: Option<SerialRound<'a>>,
    feastol: f64,
    root_obj: f64,
    upper_limit: f64,
    global_limit: f64,
}

struct SerialRound<'a> {
    entries_after_presolve: &'a HighsInt,
    progress: &'a mut MipProgress,
    others: &'a mut [Box<HighsMipWorker>],
    sepa_iters: &'a mut i64,
    root: bool,
}

impl<'a> SeparationRound<'a> {
    pub(super) fn search<'s>(&'s mut self, mipsolver: MipView<'s>, state: &'s mut HighsMipWorker) -> (&'s mut HighsLpRelaxation, ActiveWorker<'s>, Option<CutCliques<'s>>) {
        let cliques = self.serial.as_mut().map(|serial| {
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
        (self.lp, ActiveWorker {
            solver: mipsolver, state, global: self.global, cutpool: self.cutpool,
            conflicts: self.conflicts, pc: self.pc,
        }, cliques)
    }

    pub(super) fn serial(solver: &'a HighsMipSolver, md: &'a mut HighsMipSolverData, root: bool)
        -> (Self, &'a mut HighsMipWorker, NodeBatch<'a>) {
        debug_assert!(!md.parallel_lock_active());
        debug_assert!(root || !md.has_multiple_workers());
        let budget = md.heuristic_budget();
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
        let no_incumbent = md.progress.incumbent.is_empty();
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
                    heuristics: NodeHeuristics::Parallel { state, allowed, no_incumbent },
                };
                (worker.as_mut(), round, batch, parallel)
            })
    }

    fn resolve(&mut self, mipsolver: MipView<'_>, local: Option<&mut HighsDomain>, worker: &mut HighsMipWorker) -> Status {
        let (lp, mut active, mut serial) = self.search(mipsolver, worker);
        let result = match local {
            Some(domain) => lp.resolve_worker_lp(&active, Some(domain)),
            None => {
                let upper_limit = serial.as_ref().expect("root separation is serial").progress.upper_limit;
                lp.resolve_lp(mipsolver, active.cutpool, LpDomain::Root(active.global), upper_limit)
            }
        };
        let status = result.finish_worker(&mut active, serial.as_mut());
        if let Some(resources) = serial {
            let limit = resources.updates.upper_limit;
            self.updates.as_mut().unwrap().upper_limit = limit;
        }
        status
    }

    /// The C++ lambda `propagateAndResolve`.
    fn propagate_and_resolve(&mut self, mipsolver: MipView<'_>, mut local: Option<&mut HighsDomain>, worker: &mut HighsMipWorker, status: &mut Status) -> HighsInt {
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
            self.lp.set_objective_limit(mipsolver, self.upper_limit);
            *status = self.resolve(mipsolver, local.as_deref_mut(), worker);
            if !HighsLpRelaxation::scaled_optimal(*status) {
                return -1;
            }

            if self.serial.as_ref().is_some_and(|s| s.root) && let Some(fixing) = &mut self.redcost && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                let propdomain = local.as_deref_mut().unwrap_or(self.global);
                fixing.add_root_redcost(mipsolver.serial(), self.cutpool, self.lp, propdomain, self.integral_cols, self.lower_bound, self.feastol);
                if self.upper_limit != kHighsInf {
                    let state = self.implications.state(self.global_limit, self.serial.is_none());
                    fixing.propagate_root_redcost(propdomain, state.with_cliques(&self.cliques), self.integral_cols, self.lower_bound);
                }
            }
        }

        num_bound_chgs
    }

    pub(super) fn separation_round(
        &mut self, mipsolver: MipView<'_>, state: &mut HighsSeparation, mut local: Option<&mut HighsDomain>,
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
            self.implications.separate_implied_bounds(mipsolver, self.lp, self.cutpool, feastol, self.global);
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
        match &mut self.cliques {
            SeparationInput::Serial(table) => table.separate_cliques(mipsolver, self.global, sol, self.cutpool, feastol),
            SeparationInput::Parallel(table) => {
                table.find_clique_cuts(mipsolver, sol, self.cutpool, feastol, &mut worker.randgen, &mut worker.sepa_stats.num_neighbourhood_queries);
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
            lp.compute_basic_degenerate_duals(mipsolver, self.cutpool, feastol, Some(DualProofTargets {
                local: domain, global: self.global, conflicts: self.conflicts, pseudocost: self.pc,
            }));
        }

        let mut trans_lp = HighsTransformedLp::new(mipsolver, self.cutpool, lp, &mut self.implications, self.global, self.master_domain.as_deref_mut(), &self.cliques);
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
            solver: mipsolver,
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
            let lp = &mut *self.lp;
            let propdomain = local.unwrap_or(self.global);
            lp.perform_aging(mipsolver, Some(LpCutPools { local: self.cutpool, global: self.global_pool }));

            // only for the master domain.
            if self.serial.as_ref().is_some_and(|s| s.root) && let Some(fixing) = &mut self.redcost && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                fixing.add_root_redcost(mipsolver.serial(), self.cutpool, lp, propdomain, self.integral_cols, self.lower_bound, self.feastol);
                if self.global_limit != kHighsInf {
                    let ctx = self.implications.state(self.global_limit, self.serial.is_none()).with_cliques(&self.cliques);
                    fixing.propagate_root_redcost(propdomain, ctx, self.integral_cols, self.lower_bound);
                }
            }
        }

        ncuts
    }

    pub(super) fn separate(&mut self, mipsolver: MipView<'_>, worker: &mut HighsMipWorker) {
        if let Some(serial) = &self.serial {
            mipsolver.serial().profiling().unwrap().start(kMipClockNodeSearchSeparation, false);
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
            self.lp.perform_aging(mipsolver, Some(LpCutPools { local: self.cutpool, global: self.global_pool }));
            self.cutpool.perform_aging();
        }
        if self.serial.is_some() {
            mipsolver.serial().profiling().unwrap().stop(kMipClockNodeSearchSeparation);
        }
    }
}
