//! Port of `highs/mip/HighsModkSeparator.cpp`, `highs/mip/HighsModkSeparator.h`.

use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kModKSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

pub struct HighsModkSeparator {
    base: HighsSeparator,
}

impl HighsModkSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsModkSeparator {
        HighsModkSeparator {
            base: HighsSeparator::new(mipsolver, kModKSepaString),
            
        }
    }
}

impl Separator for HighsModkSeparator {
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
        todo!("HighsModkSeparator::separateLpSolution")
    }
}
