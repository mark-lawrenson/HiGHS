//! Port of `mip/HighsDebugSol.h` and `mip/HighsDebugSol.cpp`.
//!
//! The default C++ build does not define `HIGHS_DEBUGSOL`, so `HighsDebugSol`
//! is the variant whose methods do nothing. That is the one ported.
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_clique_table::CliqueVar;
use crate::mip::highs_domain::{Frontier, HighsDomain, LocalDomChg};
use crate::mip::highs_domain_change::HighsDomainChange;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsDebugSol;

impl HighsDebugSol {
    pub fn new() -> Self {
        HighsDebugSol
    }
    pub fn new_incumbent_found(&self) {}
    pub fn activate(&self) {}
    pub fn shrink(&self, _new_col_index: &[HighsInt]) {}
    pub fn register_domain(&self, _domain: &HighsDomain) {}
    /// `boundChangeAdded(domain, domchg, branching = false)`.
    pub fn bound_change_added(&self, _domain: &HighsDomain, _domchg: &HighsDomainChange, _branching: bool) {}
    pub fn bound_change_removed(&self, _domain: &HighsDomain, _domchg: &HighsDomainChange) {}
    pub fn reset_domain(&self, _domain: &HighsDomain) {}
    /// `nodePruned(localdomain, cutoff = kHighsInf)`.
    pub fn node_pruned(&self, _localdomain: &HighsDomain, _cutoff: f64) {}
    pub fn check_cut(&self, _rindex: &[HighsInt], _rvalue: &[f64], _rhs: f64) {}
    pub fn check_row(&self, _rindex: &[HighsInt], _rvalue: &[f64], _rlower: f64, _rupper: f64) {}
    pub fn check_row_aggregation(&self, _lp: &HighsLp, _rindex: &[HighsInt], _rvalue: &[f64]) {}
    pub fn check_clique(&self, _clq: &[CliqueVar]) {}
    pub fn check_vub(&self, _col: HighsInt, _vubcol: HighsInt, _vubcoef: f64, _vubconstant: f64) {}
    pub fn check_vlb(&self, _col: HighsInt, _vlbcol: HighsInt, _vlbcoef: f64, _vlbconstant: f64) {}
    pub fn check_conflict_reason_frontier(&self, _reason_side_frontier: &Frontier, _domchgstack: &[HighsDomainChange]) {}
    pub fn check_conflict_reconvergence_frontier(
        &self,
        _reconvergence_frontier: &Frontier,
        _reconv_domchg_pos: &LocalDomChg,
        _domchgstack: &[HighsDomainChange],
    ) {
    }
}
