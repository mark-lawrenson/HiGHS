//! Port of `highs/mip/HighsSeparator.cpp`, `highs/mip/HighsSeparator.h`.
//!
//! The C++ base class with a pure virtual `separateLpSolution` becomes the struct
//! `HighsSeparator` (its counters) and the trait `Separator`, whose provided
//! method `run` is the base class's `run`.

use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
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

pub trait Separator {
    fn base(&self) -> &HighsSeparator;
    fn base_mut(&mut self) -> &mut HighsSeparator;

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        cutpool: &mut HighsCutPool,
    );

    fn run(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        cutpool: &mut HighsCutPool,
    ) {
        self.base_mut().num_calls += 1;
        let curr_num_cuts = cutpool.get_num_cuts();

        let clock_index = self.base().clock_index;
        if !lp_relaxation.get_mip_solver().mipdata().parallel_lock_active() {
            if let Some(profiling) = lp_relaxation.get_mip_solver().profiling() {
                profiling.start(clock_index, false);
            }
        }
        self.separate_lp_solution(lp_relaxation, lp_aggregator, trans_lp, cutpool);
        if !lp_relaxation.get_mip_solver().mipdata().parallel_lock_active() {
            if let Some(profiling) = lp_relaxation.get_mip_solver().profiling() {
                profiling.stop(clock_index);
            }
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
