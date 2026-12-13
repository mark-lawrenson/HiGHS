//! Port of `highs/mip/HighsSeparator.cpp`, `highs/mip/HighsSeparator.h`.
//!
//! The C++ base class with a pure virtual `separateLpSolution` becomes the struct
//! `HighsSeparator` (its counters) and the trait `Separator`, whose provided
//! method `run` is the base class's `run`.
#![forbid(unsafe_code)]

use crate::mip::highs_clique_table::{CliqueUpdates, HighsCliqueTable};
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;

pub const kImplboundSepaString: &str = "Separation: Implied bounds";
pub const kCliqueSepaString: &str = "Separation: Clique";
pub const kTableauSepaString: &str = "Separation: Tableau";
pub const kPathAggrSepaString: &str = "Separation: Path aggregation";
pub const kModKSepaString: &str = "Separation: Mod-k";
pub const kMachineSchedSepaString: &str = "Separation: Single Machine Scheduling";

#[derive(Clone, Debug)]
pub struct HighsSeparator {
    num_cuts_found: HighsInt,
    num_calls: HighsInt,
    clock_index: i32,
}

impl HighsSeparator {
    pub fn new(_mipsolver: &HighsMipSolver, _name: &str) -> HighsSeparator {
        // The C++ asks the analysis for a clock only in code that is commented
        // out, and always sets 999.
        HighsSeparator { num_cuts_found: 0, num_calls: 0, clock_index: 999 }
    }

    pub fn get_num_cuts_found(&self) -> HighsInt {
        self.num_cuts_found
    }

    pub fn get_num_calls(&self) -> HighsInt {
        self.num_calls
    }

    pub fn get_clock_index(&self) -> HighsInt {
        self.clock_index
    }
}

/// Separators read the worker's current bounds. Only a serial round can
/// change the master clique table and propagate those changes immediately.
pub struct SeparatorDomain<'a, 'b> {
    pub(super) solver: MipView<'a>,
    pub(super) global: &'a mut HighsDomain,
    pub(super) global_pool: Option<&'a HighsCutPool>,
    pub(super) serial: Option<SerialCliques<'a, 'b>>,
}

pub(super) struct SerialCliques<'a, 'b> {
    pub updates: &'a mut CliqueUpdates<'b>,
    pub table: &'a mut HighsCliqueTable,
    pub implications: &'a mut HighsImplications,
    pub master: Option<&'a mut HighsDomain>,
}

impl SeparatorDomain<'_, '_> {
    pub(super) fn add_cut(
        &mut self, pool: &mut HighsCutPool,
        inds: &mut [HighsInt], vals: &mut [f64], rhs: f64, integral: bool,
    ) -> HighsInt {
        let data = self.solver.mipdata();
        let row = pool.insert_cut(self.solver.model(), data.debug_solution, self.global_pool, inds, vals, rhs, integral, true, false);
        if row >= 0 && self.global_pool.is_none() && inds.len() <= 100 {
            let serial = self.serial.as_mut().expect("only serial separation inserts into the global pool");
            serial.table.extract_cliques_from_cut(
                serial.updates, serial.implications, self.global, data.progress.feastol, data.num_clique_entries_after_presolve, inds, vals, rhs,
            );
        }
        row
    }
}

pub trait Separator {
    fn base(&self) -> &HighsSeparator;
    fn base_mut(&mut self) -> &mut HighsSeparator;

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        cutpool: &mut HighsCutPool,
    );

    fn run(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        cutpool: &mut HighsCutPool,
    ) {
        self.base_mut().num_calls += 1;
        let curr_num_cuts = cutpool.get_num_cuts();

        let clock_index = self.base().clock_index;
        if !domain.solver.parallel() && let Some(mut profiling) = domain.solver.serial().profiling() {
            profiling.start(clock_index, false);
        }
        self.separate_lp_solution(lp_relaxation, lp_aggregator, trans_lp, domain, cutpool);
        if !domain.solver.parallel() && let Some(mut profiling) = domain.solver.serial().profiling() {
            profiling.stop(clock_index);
        }

        self.base_mut().num_cuts_found += cutpool.get_num_cuts() - curr_num_cuts;
    }

    fn get_num_cuts_found(&self) -> HighsInt {
        self.base().num_cuts_found
    }

    fn get_num_calls(&self) -> HighsInt {
        self.base().num_calls
    }

    fn get_clock_index(&self) -> HighsInt {
        self.base().clock_index
    }
}
