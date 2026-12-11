//! Port of `mip/HighsRedcostFixing.h` and `mip/HighsRedcostFixing.cpp`:
//! reduced cost fixing using the current cutoff bound.
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain_change::HighsDomainChange;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::highs_int::HighsInt;
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// A `double` key of a `std::map`/`std::multimap`, ordered by `operator<`.
/// The keys are never NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrdF64(pub f64);

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.0 < other.0 {
            Ordering::Less
        } else if other.0 < self.0 {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

/// `std::multimap<double, HighsInt>`: the values of one key in insertion
/// order, as the multimap keeps them.
pub type DoubleMultimap = BTreeMap<OrdF64, Vec<HighsInt>>;

#[derive(Clone, Debug, Default)]
pub struct HighsRedcostFixing {
    pub lurking_col_upper: Vec<DoubleMultimap>,
    pub lurking_col_lower: Vec<DoubleMultimap>,
}

impl HighsRedcostFixing {
    pub fn get_lurking_bounds(&self, mipsolver: &HighsMipSolver, globaldom: &HighsDomain) -> Vec<(f64, HighsDomainChange)> {
        todo!("HighsRedcostFixing::getLurkingBounds")
    }

    pub fn propagate_root_redcost(&mut self, mipsolver: &HighsMipSolver) {
        todo!("HighsRedcostFixing::propagateRootRedcost")
    }

    pub fn propagate_red_cost(
        mipsolver: &HighsMipSolver,
        localdomain: &mut HighsDomain,
        globaldom: &mut HighsDomain,
        lp: &HighsLpRelaxation,
        conflictpool: &mut HighsConflictPool,
        pseudocost: &mut HighsPseudocost,
        upper_limit: f64,
    ) {
        todo!("HighsRedcostFixing::propagateRedCost")
    }

    pub fn add_root_redcost(&mut self, mipsolver: &HighsMipSolver, lpredcost: &[f64], lpobjective: f64) {
        todo!("HighsRedcostFixing::addRootRedcost")
    }
}
