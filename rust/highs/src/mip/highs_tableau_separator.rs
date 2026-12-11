//! Port of `highs/mip/HighsTableauSeparator.cpp`, `highs/mip/HighsTableauSeparator.h`.

use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kTableauSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

pub struct HighsTableauSeparator {
    base: HighsSeparator,
    num_tries: i64,
}

impl HighsTableauSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsTableauSeparator {
        HighsTableauSeparator {
            base: HighsSeparator::new(mipsolver, kTableauSepaString),
            num_tries: 0,
        }
    }
}

impl Separator for HighsTableauSeparator {
    fn base(&self) -> &HighsSeparator {
        &self.base
    }
    fn base_mut(&mut self) -> &mut HighsSeparator {
        &mut self.base
    }

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        cutpool: &mut HighsCutPool,
    ) {
        todo!("HighsTableauSeparator::separateLpSolution")
    }
}
