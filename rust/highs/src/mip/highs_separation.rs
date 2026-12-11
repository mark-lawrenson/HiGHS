//! Port of `highs/mip/HighsSeparation.cpp`, `highs/mip/HighsSeparation.h`.

use crate::lp_data::h_const::kHighsInf;
use crate::mip::highs_cut_pool::HighsCutSet;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status};
use crate::mip::highs_machine_sched_separator::HighsMachineSchedSeparator;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::HighsMipWorker;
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
    // SAFETY: the C++ holds `HighsMipWorker&`. The worker owns this separation
    // (sepa_ptr_) and so outlives it.
    mipworker_: *mut HighsMipWorker,
    impl_bound_clock: HighsInt,
    clique_clock: HighsInt,
    separators: Vec<Box<dyn Separator>>,
    cutset: HighsCutSet,
    // SAFETY: set by set_lp_relaxation to the worker's LP, which outlives every
    // call of separate.
    lp: *mut HighsLpRelaxation,
}

impl HighsSeparation {
    pub fn new(mipworker: &mut HighsMipWorker) -> HighsSeparation {
        // The C++ asks the profiling for clocks only in code that is commented
        // out, and always sets 990 and 991.
        let mipsolver = mipworker.get_mip_solver();
        let separators: Vec<Box<dyn Separator>> = vec![
            Box::new(HighsTableauSeparator::new(mipsolver)),
            Box::new(HighsPathSeparator::new(mipsolver)),
            Box::new(HighsModkSeparator::new(mipsolver)),
            Box::new(HighsMachineSchedSeparator::new(mipsolver)),
        ];
        HighsSeparation {
            mipworker_: mipworker,
            impl_bound_clock: 990,
            clique_clock: 991,
            separators,
            cutset: HighsCutSet::default(),
            lp: std::ptr::null_mut(),
        }
    }

    pub fn set_lp_relaxation(&mut self, lp: *mut HighsLpRelaxation) {
        self.lp = lp;
    }

    fn mipworker(&self) -> &'static mut HighsMipWorker {
        // SAFETY: see the field.
        unsafe { &mut *self.mipworker_ }
    }

    fn lp(&self) -> &'static mut HighsLpRelaxation {
        // SAFETY: see the field.
        unsafe { &mut *self.lp }
    }

    /// The C++ lambda `propagateAndResolve`.
    fn propagate_and_resolve(&mut self, propdomain: &mut HighsDomain, status: &mut Status) -> HighsInt {
        let mipworker = self.mipworker();
        let lp = self.lp();
        // SAFETY: the C++ writes mipdata through the const solver; see
        // HighsMipSolver::mipdata_ptr.
        let mipdata = unsafe { &mut *lp.get_mip_solver().mipdata_ptr() };

        if propdomain.infeasible() || mipworker.get_global_domain().infeasible() {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        propdomain.propagate();
        if propdomain.infeasible() {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        // only modify cliquetable for master worker.
        let is_master = std::ptr::eq(propdomain as *const HighsDomain, mipdata.get_domain());
        if is_master {
            let domain: *mut HighsDomain = mipdata.get_domain_mut();
            // SAFETY: the clique table and the domain are distinct fields of mipdata.
            mipdata.cliquetable.cleanup_fixed(unsafe { &mut *domain });
        }

        if mipworker.get_global_domain().infeasible() {
            *status = Status::kInfeasible;
            propdomain.clear_changed_cols();
            return -1;
        }

        let num_bound_chgs = propdomain.get_changed_cols().len() as HighsInt;

        while !propdomain.get_changed_cols().is_empty() {
            lp.set_objective_limit(mipworker.upper_limit);
            *status = lp.resolve_lp(Some(&mut *propdomain));
            if !HighsLpRelaxation::scaled_optimal(*status) {
                return -1;
            }

            if is_master && HighsLpRelaxation::unscaled_dual_feasible(*status) {
                let mipsolver = lp.get_mip_solver();
                mipdata.redcostfixing.add_root_redcost(mipsolver, &lp.get_solution().col_dual, lp.get_objective());
                if mipworker.upper_limit != kHighsInf {
                    mipdata.redcostfixing.propagate_root_redcost(mipsolver);
                }
            }
        }

        num_bound_chgs
    }

    pub fn separation_round(&mut self, propdomain: &mut HighsDomain, status: &mut Status) -> HighsInt {
        let mipworker = self.mipworker();
        let lp = self.lp();
        // SAFETY: the solver owns the LP relaxation (through mipdata or a
        // worker) and outlives it, so the reference need not borrow from lp.
        let mipsolver: &HighsMipSolver = unsafe { &*(lp.get_mip_solver() as *const HighsMipSolver) };
        // SAFETY: see propagate_and_resolve.
        let mipdata = unsafe { &mut *mipsolver.mipdata_ptr() };

        if !mipdata.parallel_lock_active() {
            if let Some(profiling) = mipsolver.profiling() {
                profiling.start(self.impl_bound_clock, false);
            }
        }
        let parallel_lock_active = mipdata.parallel_lock_active();
        let feastol = mipdata.feastol;
        mipdata.implications.separate_implied_bounds(
            lp,
            &lp.get_solution().col_value,
            mipworker.get_cut_pool(),
            feastol,
            mipworker.get_global_domain(),
            parallel_lock_active,
        );
        if !mipdata.parallel_lock_active() {
            if let Some(profiling) = mipsolver.profiling() {
                profiling.stop(self.impl_bound_clock);
            }
        }

        let mut ncuts: HighsInt = 0;
        let mut numboundchgs = self.propagate_and_resolve(propdomain, status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        if !mipdata.parallel_lock_active() {
            if let Some(profiling) = mipsolver.profiling() {
                profiling.start(self.clique_clock, false);
            }
        }
        {
            // sol is lp->getLpSolver().getSolution(), the same object as
            // lp->getSolution()
            let sol = &lp.get_lp_solver().get_solution().col_value;
            // the cut pool is not owned by the worker (it points at it)
            // SAFETY: cutpool_ points outside the worker; see HighsMipWorker.
            let cutpool = unsafe { &mut *mipworker.cutpool_ };
            // without the parallel lock the table uses its own randgen and counter
            let randgen_and_queries = if parallel_lock_active {
                let queries: *mut i64 = mipworker.get_num_neighbourhood_queries();
                // SAFETY: the counter and randgen are distinct fields of the worker.
                Some((&mut mipworker.randgen, unsafe { &mut *queries }))
            } else {
                None
            };
            mipdata.cliquetable.separate_cliques(mipsolver, sol, cutpool, feastol, randgen_and_queries);
        }
        if !mipdata.parallel_lock_active() {
            if let Some(profiling) = mipsolver.profiling() {
                profiling.stop(self.clique_clock);
            }
        }

        numboundchgs = self.propagate_and_resolve(propdomain, status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        let globaldom: *mut HighsDomain = mipworker.get_global_domain();
        if !std::ptr::eq(propdomain as *const HighsDomain, globaldom) {
            lp.compute_basic_degenerate_duals(
                feastol,
                propdomain,
                mipworker.get_global_domain(),
                mipworker.get_conflict_pool(),
                mipworker.get_pseudocost(),
                true,
            );
        }

        let mut trans_lp = HighsTransformedLp::new(lp, &mut mipdata.implications, mipworker.get_global_domain());
        if mipworker.get_global_domain().infeasible() {
            *status = Status::kInfeasible;
            return 0;
        }
        let mut lp_aggregator = HighsLpAggregator::new(lp);

        for separator in self.separators.iter_mut() {
            separator.run(lp, &mut lp_aggregator, &mut trans_lp, mipworker.get_cut_pool());
            if mipworker.get_global_domain().infeasible() {
                *status = Status::kInfeasible;
                return 0;
            }
        }

        numboundchgs = self.propagate_and_resolve(propdomain, status);
        if numboundchgs == -1 {
            return 0;
        } else {
            ncuts += numboundchgs;
        }

        let sol = &lp.get_lp_solver().get_solution().col_value;
        mipworker.get_cut_pool().separate(sol, propdomain, &mut self.cutset, feastol, &mipdata.cutpools, false);
        // Also separate the global cut pool
        let worker_pool: *const _ = mipworker.get_cut_pool();
        if !std::ptr::eq(worker_pool, mipdata.get_cut_pool()) {
            let global_pool: *mut _ = mipdata.get_cut_pool_mut();
            // SAFETY: the global pool is one of mipdata.cutpools, which the C++
            // passes alongside while calling its method.
            unsafe { (*global_pool).separate(sol, propdomain, &mut self.cutset, feastol, &mipdata.cutpools, true) };
        }

        if self.cutset.num_cuts() > 0 {
            ncuts += self.cutset.num_cuts();
            lp.add_cuts(&mut self.cutset);
            *status = lp.resolve_lp(Some(&mut *propdomain));
            lp.perform_aging(true);

            // only for the master domain.
            if std::ptr::eq(propdomain as *const HighsDomain, mipdata.get_domain())
                && HighsLpRelaxation::unscaled_dual_feasible(*status)
            {
                mipdata.redcostfixing.add_root_redcost(mipsolver, &lp.get_solution().col_dual, lp.get_objective());
                if mipdata.upper_limit != kHighsInf {
                    mipdata.redcostfixing.propagate_root_redcost(mipsolver);
                }
            }
        }

        ncuts
    }

    pub fn separate(&mut self, propdomain: &mut HighsDomain) {
        let lp = self.lp();
        let mipworker = self.mipworker();
        let mut status = lp.get_status();
        let mipsolver = lp.get_mip_solver();

        if HighsLpRelaxation::scaled_optimal(status) && !lp.get_fractional_integers().is_empty() {
            let firstobj = mipsolver.mipdata().rootlpsolobj;

            while lp.get_objective() < mipworker.optimality_limit {
                let lastobj = lp.get_objective();

                let mut nlpiters: i64 = -lp.get_num_lp_iterations();
                let ncuts = self.separation_round(propdomain, &mut status);
                nlpiters += lp.get_num_lp_iterations();

                if mipsolver.mipdata().parallel_lock_active() {
                    *mipworker.get_sepa_lp_iterations() += nlpiters;
                } else {
                    // SAFETY: see propagate_and_resolve.
                    let mipdata = unsafe { &mut *mipsolver.mipdata_ptr() };
                    mipdata.sepa_lp_iterations += nlpiters;
                    mipdata.total_lp_iterations += nlpiters;
                }

                if ncuts == 0 || !HighsLpRelaxation::scaled_optimal(status) || lp.get_fractional_integers().is_empty() {
                    break;
                }

                // if the objective improved considerably we continue
                if (lp.get_objective() - firstobj) <= max_f(lastobj - firstobj, mipsolver.mipdata().feastol) * 1.01 {
                    break;
                }
            }
        } else {
            lp.perform_aging(true);

            mipworker.get_cut_pool().perform_aging();
        }
    }
}
