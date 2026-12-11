//! Port of `highs/mip/HighsPathSeparator.cpp`, `highs/mip/HighsPathSeparator.h`.

use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kPathAggrSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

pub struct HighsPathSeparator {
    base: HighsSeparator,
    randgen: HighsRandom,
}

impl HighsPathSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsPathSeparator {
        HighsPathSeparator {
            base: HighsSeparator::new(mipsolver, kPathAggrSepaString),
            randgen: HighsRandom::new(mipsolver.options().random_seed as u32),
        }
    }
}

impl Separator for HighsPathSeparator {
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
        todo!("HighsPathSeparator::separateLpSolution")
    }
}
