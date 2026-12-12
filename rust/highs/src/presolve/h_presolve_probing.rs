//! Port of `highs/presolve/HPresolveProbing.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort;
use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

impl HPresolve {
    pub(super) fn compute_probing_score(&self, col: HighsInt) -> (i64, HighsInt) {
        // SAFETY: used only between preparation and finalisation of a MIP probe.
        let table = unsafe { &(*(*self.mipsolver).mipdata_).cliquetable };
        let up = table.get_num_implications_val(col, true);
        let down = table.get_num_implications_val(col, false);
        (
            (i64::from(up) * i64::from(down)).min(5000) / (1 + i64::from(self.num_probes[col as usize])),
            (up + down).min(100),
        )
    }

    pub(super) fn run_probing(&mut self, stack: &mut HighsPostsolveStack, enumerate: bool) -> Result {
        // SAFETY: the solver retains its table across shrink. Restore its flag
        // even on early exit for a limit or an infeasible domain.
        let data = unsafe { (*self.mipsolver).mipdata_ };
        unsafe {
            (*data).cliquetable.set_in_presolve_probing_flag(true);
        }
        let result = if enumerate {
            self.enumerate_solutions(stack)
        } else {
            self.probe_binaries(stack)
        };
        unsafe {
            (*data).cliquetable.set_in_presolve_probing_flag(false);
        }
        result
    }

    fn probe_binaries(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        self.probing_early_abort = false;
        let old = self.num_probed;
        let mut first = false;
        checked!(self.prepare_probing(stack, &mut first));
        // SAFETY: solver data and options remain live and probing does not shrink again.
        let (solver, options) = unsafe { (&*self.mipsolver, &*self.options) };
        let data = unsafe { &mut *solver.mipdata_ };
        let domain = &mut data.domains[0];
        let table = &data.cliquetable;
        let impls = &mut data.implications;
        let mut binaries = Vec::new();
        if !table.is_full() {
            let mut random = HighsRandom::new(options.random_seed as u32);
            for col in 0..self.model().num_col_ {
                if domain.is_binary(col) {
                    let (a, b) = self.compute_probing_score(col);
                    binaries.push((-a, -b, random.integer(), col));
                }
            }
        }
        if binaries.is_empty() {
            return self.check_limits(stack);
        }
        pdqsort(&mut binaries);
        let mut changed = 0;
        let mut count_fixed = |domain: &crate::mip::highs_domain::HighsDomain| {
            let cols = domain.get_changed_cols();
            let fixed = cols[changed..].iter().filter(|&&c| domain.is_fixed(c)).count();
            changed = cols.len();
            fixed as HighsInt
        };
        self.probing_num_del_col += count_fixed(domain);
        let start = self.probing_num_del_col;
        let cliques = table.num_cliques();
        let implications = impls.get_num_implications();
        let mut deleted = (impls.substitutions.len() + table.get_substitutions().len()) as HighsInt;
        let nz = (self.a_value.len() - self.freeslots.len()) as i64;
        let mut budget = table.num_neighbourhood_queries + (10 * nz).max(if solver.submip { 0 } else { 100000 });
        let mut fail = 0;
        let dual = self.allow_rule_[kPresolveRuleDualFixProbing as usize] && !solver.submip;
        if dual {
            domain.get_dual_fix_probing_propagation().recompute_locks();
        }
        for (_, _, _, col) in binaries {
            if table.get_substitution(col).is_some() || !domain.is_binary(col) {
                continue;
            }
            checked!(self.check_time_limit());
            let tight = self.num_probed - old >= 2500;
            let size = (self.model().num_row_ + self.model().num_col_) / 20;
            self.probing_early_abort = deleted > if tight { size.min(1000) } else { size.max(1000) };
            let limit = (2 * nz).max(1000000);
            if self.probing_early_abort
                || table.is_full()
                || i64::from(table.num_cliques() - cliques) > limit
                || i64::from(impls.get_num_implications() - implications) > limit
                || table.num_neighbourhood_queries > budget
                || self.probing_contingent < self.num_probed
            {
                break;
            }
            let mut changes = 0;
            let before = table.num_cliques();
            domain.set_dual_fix_probing_active(dual);
            let probed = impls.run_probing(col, &mut changes);
            domain.set_dual_fix_probing_active(false);
            if !probed {
                continue;
            }
            self.probing_contingent += i64::from(changes);
            let added = i64::from((table.num_cliques() - before).max(0));
            self.probing_num_del_col += count_fixed(domain);
            let new_deleted = self.probing_num_del_col - start
                + (impls.substitutions.len() + table.get_substitutions().len()) as HighsInt;
            if new_deleted > deleted {
                self.probing_contingent += i64::from(deleted);
                if !solver.submip {
                    budget += 100 * i64::from(new_deleted + start) + 1000 * added;
                }
                deleted = new_deleted;
                fail = 0;
            } else if solver.submip || added == 0 {
                budget -= if tight { 250 } else { 100 } * fail;
                fail += 1;
            } else {
                budget += 1000 * added;
                fail = 0;
            }
            self.num_probed += 1;
            self.num_probes[col as usize] = self.num_probes[col as usize].wrapping_add(1);
            if domain.infeasible() {
                return Result::kPrimalInfeasible;
            }
        }
        let mut substituted = 0;
        let mut lifted = 0;
        checked!(self.finalise_probing(stack, first, &mut substituted, &mut lifted));
        self.probing_num_del_col += substituted;
        self.check_limits(stack)
    }
}
