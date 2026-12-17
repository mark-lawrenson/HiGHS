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
use crate::mip::highs_mip_solver_data::{MipProgress, SearchPlan};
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
        self.clock_index as HighsInt
    }
}

/// Serial separators can insert cliques while generating cuts. Their read
/// view must not borrow the queue, implications or clique table.
#[derive(Clone, Copy)]
pub(super) enum CutView<'a> {
    Serial(&'a HighsMipSolver, &'a SearchPlan<'a>, &'a MipProgress, i64),
    Search(MipView<'a>),
}

impl<'a> From<MipView<'a>> for CutView<'a> {
    fn from(ms: MipView<'a>) -> Self { Self::Search(ms) }
}

impl<'a> CutView<'a> {
    pub fn plan(self) -> SearchPlan<'a> {
        match self { Self::Serial(_, plan, ..) => *plan, Self::Search(ms) => ms.mipdata().plan }
    }
    pub fn progress(self) -> &'a MipProgress {
        match self { Self::Serial(_, _, progress, _) => progress, Self::Search(ms) => ms.mipdata().progress }
    }
    pub fn heuristic_lp_iterations(self) -> i64 {
        match self { Self::Serial(_, _, _, n) => n, Self::Search(ms) => ms.mipdata().heuristic_lp_iterations }
    }
    pub fn model(self) -> &'a crate::lp_data::highs_lp::HighsLp {
        match self { Self::Serial(ms, ..) => ms.model(), Self::Search(ms) => ms.model() }
    }
    pub fn options(self) -> &'a crate::lp_data::highs_options::HighsOptions {
        match self { Self::Serial(ms, ..) => ms.options(), Self::Search(ms) => ms.options() }
    }
    pub fn master_domain(self, live: &'a HighsDomain) -> &'a HighsDomain {
        match self { Self::Serial(..) => live, Self::Search(ms) => ms.master_domain(live) }
    }
    pub fn parallel_master_cuts(self) -> Option<&'a HighsCutPool> {
        match self { Self::Serial(..) => None, Self::Search(ms) => ms.parallel_master_cuts() }
    }
    pub fn num_col(self) -> HighsInt { self.model().num_col_ }
    pub fn num_row(self) -> HighsInt { self.model().num_row_ }
    pub fn is_col_continuous(self, col: HighsInt) -> bool {
        self.model().integrality_[col as usize] == crate::lp_data::h_const::HighsVarType::kContinuous
    }
    pub fn is_col_integral(self, col: HighsInt) -> bool { !self.is_col_continuous(col) }
}

/// Separators read the worker's current bounds. Only a serial round can
/// change the master clique table and propagate those changes immediately.
pub struct SeparatorDomain<'a, 'b> {
    pub(super) solver: CutView<'a>,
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
        let data = self.solver.plan();
        let row = pool.insert_cut(self.solver.model(), data.debug_solution, self.global_pool, inds, vals, rhs, integral, true, false);
        if row >= 0 && self.global_pool.is_none() && inds.len() <= 100 {
            let serial = self.serial.as_mut().expect("only serial separation inserts into the global pool");
            serial.table.extract_cliques_from_cut(
                serial.updates, serial.implications, self.global, self.solver.progress().feastol, data.num_clique_entries_after_presolve, inds, vals, rhs,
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
        if let CutView::Serial(ms, ..) = domain.solver && let Some(mut profiling) = ms.profiling() {
            profiling.start(clock_index as HighsInt, false);
        }
        self.separate_lp_solution(lp_relaxation, lp_aggregator, trans_lp, domain, cutpool);
        if let CutView::Serial(ms, ..) = domain.solver && let Some(mut profiling) = ms.profiling() {
            profiling.stop(clock_index as HighsInt);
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
        self.base().clock_index as HighsInt
    }
}
