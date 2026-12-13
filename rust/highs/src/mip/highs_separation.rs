//! Port of `highs/mip/HighsSeparation.cpp`, `highs/mip/HighsSeparation.h`.

use crate::lp_data::h_const::kHighsInf;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::{HighsCutPool, HighsCutSet};
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status};
use crate::mip::highs_machine_sched_separator::HighsMachineSchedSeparator;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::mip::highs_mip_worker::SepaStatistics;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::util::highs_random::HighsRandom;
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

/// Only separator state survives between rounds. The master switches from the
/// global domain and pools to private copies when the second worker starts.
pub(crate) struct SeparationRound<'a> {
    solver: &'a HighsMipSolver,
    lp: &'a mut HighsLpRelaxation,
    global: &'a mut HighsDomain,
    cutpool: &'a mut HighsCutPool,
    global_pool: Option<&'a mut HighsCutPool>,
    conflicts: &'a mut HighsConflictPool,
    pc: &'a mut HighsPseudocost,
    cliques: &'a mut HighsCliqueTable,
    implications: &'a mut HighsImplications,
    redcost: Option<&'a mut HighsRedcostFixing>,
    serial_iters: Option<(&'a mut i64, &'a mut i64)>,
    feastol: f64,
    root_obj: f64,
    upper_limit: f64,
    global_limit: f64,
}

impl<'a> SeparationRound<'a> {
    pub(crate) fn new(solver: &'a HighsMipSolver, md: &'a mut HighsMipSolverData, i: usize, upper_limit: f64, root: bool) -> Self {
        let parallel = md.parallel_lock_active();
        let slot = i + usize::from(!root && md.has_multiple_workers());
        let (previous, pools) = md.cutpools.split_at_mut(slot);
        Self {
            solver,
            lp: &mut md.lps[i],
            global: &mut md.domains[slot],
            cutpool: &mut pools[0],
            global_pool: previous.first_mut().map(Box::as_mut),
            conflicts: &mut md.conflictpools[slot],
            pc: &mut md.pseudocosts[slot],
            cliques: &mut md.cliquetable,
            implications: &mut md.implications,
            redcost: root.then_some(&mut md.redcostfixing),
            serial_iters: (!parallel).then(|| (&mut md.sepa_lp_iterations, &mut md.total_lp_iterations)),
            feastol: md.feastol,
            root_obj: md.rootlpsolobj,
            upper_limit,
            global_limit: md.upper_limit,
        }
    }

    /// The C++ lambda `propagateAndResolve`.
    fn propagate_and_resolve(&mut self, mut local: Option<&mut HighsDomain>, status: &mut Status) -> HighsInt {
        let global_infeasible = self.global.infeasible();
        let propdomain = local.as_deref_mut().unwrap_or(self.global);
        if propdomain.infeasible() || global_infeasible {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        let state = self.implications.state(self.global_limit, self.serial_iters.is_none());
        propdomain.propagate(state.with_cliques(self.cliques));
        if propdomain.infeasible() {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        // only modify cliquetable for master worker.
        if local.is_none() {
            self.cliques.cleanup_fixed(state, self.global);
        }

        let global_infeasible = self.global.infeasible();
        let propdomain = local.unwrap_or(self.global);
        if global_infeasible {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        let num_bound_chgs = propdomain.get_changed_cols().len() as HighsInt;

        while !propdomain.get_changed_cols().is_empty() {
            let lp = &mut *self.lp;
            lp.set_objective_limit(self.upper_limit);
            *status = lp.resolve_lp(Some(&mut *propdomain));
            if !HighsLpRelaxation::scaled_optimal(*status) {
                return -1;
            }

            if let Some(fixing) = &mut self.redcost && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                fixing.add_root_redcost(self.solver, &lp.get_solution().col_dual, lp.get_objective());
                if self.upper_limit != kHighsInf {
                    fixing.propagate_root_redcost(self.solver);
                }
            }
        }

        num_bound_chgs
    }

    pub(crate) fn separation_round(
        &mut self, state: &mut HighsSeparation, mut local: Option<&mut HighsDomain>,
        randgen: &mut HighsRandom, stats: &mut SepaStatistics, status: &mut Status,
    ) -> HighsInt {
        let mipsolver = self.solver;
        let parallel = self.serial_iters.is_none();
        let feastol = self.feastol;
        if !parallel && let Some(profiling) = mipsolver.profiling() {
            profiling.start(state.impl_bound_clock, false);
        }
        self.implications.separate_implied_bounds(
            self.lp, &self.lp.get_solution().col_value, self.cutpool, feastol, self.global, parallel,
        );
        if !parallel && let Some(profiling) = mipsolver.profiling() {
            profiling.stop(state.impl_bound_clock);
        }

        let mut ncuts: HighsInt = 0;
        let mut numboundchgs = self.propagate_and_resolve(local.as_deref_mut(), status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        if !parallel && let Some(profiling) = mipsolver.profiling() {
            profiling.start(state.clique_clock, false);
        }
        let sol = &self.lp.get_lp_solver().get_solution().col_value;
        let randgen_and_queries = parallel.then_some((randgen, &mut stats.num_neighbourhood_queries));
        self.cliques.separate_cliques(mipsolver, sol, self.cutpool, feastol, randgen_and_queries);
        if !parallel && let Some(profiling) = mipsolver.profiling() {
            profiling.stop(state.clique_clock);
        }

        numboundchgs = self.propagate_and_resolve(local.as_deref_mut(), status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        let lp = &mut *self.lp;
        if let Some(domain) = local.as_deref_mut() {
            lp.compute_basic_degenerate_duals(feastol, domain, self.global, self.conflicts, self.pc, true);
        }

        let mut trans_lp = HighsTransformedLp::new(lp, self.implications, self.global);
        if self.global.infeasible() {
            *status = Status::kInfeasible;
            return 0;
        }
        let mut lp_aggregator = HighsLpAggregator::new(lp);

        for separator in &mut state.separators {
            separator.run(lp, &mut lp_aggregator, &mut trans_lp, self.cutpool);
            if self.global.infeasible() {
                *status = Status::kInfeasible;
                return 0;
            }
        }

        numboundchgs = self.propagate_and_resolve(local.as_deref_mut(), status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        let lp = &mut *self.lp;
        let propdomain = local.unwrap_or(self.global);
        let sol = &lp.get_lp_solver().get_solution().col_value;
        self.cutpool.separate(sol, propdomain, &mut state.cutset, feastol, None, false);
        if let Some(pool) = &mut self.global_pool {
            pool.separate(sol, propdomain, &mut state.cutset, feastol, Some(self.cutpool), true);
        }

        if state.cutset.num_cuts() > 0 {
            ncuts += state.cutset.num_cuts();
            lp.add_cuts(&mut state.cutset);
            *status = lp.resolve_lp(Some(&mut *propdomain));
            lp.perform_aging(true);

            // only for the master domain.
            if let Some(fixing) = &mut self.redcost && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                fixing.add_root_redcost(mipsolver, &lp.get_solution().col_dual, lp.get_objective());
                if self.global_limit != kHighsInf {
                    fixing.propagate_root_redcost(mipsolver);
                }
            }
        }

        ncuts
    }

    pub(crate) fn separate(
        &mut self, state: &mut HighsSeparation, propdomain: &mut HighsDomain,
        randgen: &mut HighsRandom, stats: &mut SepaStatistics, optimality_limit: f64,
    ) {
        let mut status = self.lp.get_status();
        if HighsLpRelaxation::scaled_optimal(status) && !self.lp.get_fractional_integers().is_empty() {
            let firstobj = self.root_obj;
            while self.lp.get_objective() < optimality_limit {
                let lastobj = self.lp.get_objective();
                let mut nlpiters = -self.lp.get_num_lp_iterations();
                let ncuts = self.separation_round(state, Some(propdomain), randgen, stats, &mut status);
                nlpiters += self.lp.get_num_lp_iterations();

                if let Some((sepa, total)) = &mut self.serial_iters {
                    **sepa += nlpiters;
                    **total += nlpiters;
                } else {
                    stats.sepa_lp_iterations += nlpiters;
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
            self.lp.perform_aging(true);
            self.cutpool.perform_aging();
        }
    }
}
