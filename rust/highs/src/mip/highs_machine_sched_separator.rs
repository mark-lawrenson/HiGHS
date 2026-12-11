//! Port of `highs/mip/HighsMachineSchedSeparator.cpp`, `highs/mip/HighsMachineSchedSeparator.h`.

use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kMachineSchedSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

pub struct HighsMachineSchedSeparator {
    base: HighsSeparator,
    randgen: HighsRandom,
    has_single_machine_schedule: bool,
    already_tried: bool,
}

impl HighsMachineSchedSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsMachineSchedSeparator {
        HighsMachineSchedSeparator {
            base: HighsSeparator::new(mipsolver, kMachineSchedSepaString),
            randgen: HighsRandom::new(mipsolver.options().random_seed as u32),
            has_single_machine_schedule: false,
            already_tried: false,
        }
    }
}

impl Separator for HighsMachineSchedSeparator {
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
        todo!("HighsMachineSchedSeparator::separateLpSolution")
    }
}
