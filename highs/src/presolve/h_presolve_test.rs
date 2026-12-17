//! Port of `highs/presolve/HPresolveTest.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    pub(super) fn presolve_rule_test(&mut self, stack: &mut HighsPostsolveStack, rule: HighsInt) -> Result {
        match rule {
            r if r == kPresolveRuleColStuffing as HighsInt => {
                for c in 0..self.colsize.len() {
                    checked!(self.singleton_col_stuffing(stack, c));
                }
                self.row_presolve(stack, 0)
            }
            r if r == kPresolveRuleParallelRowsAndCols as HighsInt => self.detect_parallel_rows_and_cols(stack),
            r if (r == kPresolveRuleProbing as HighsInt || r == kPresolveRuleEnumeration as HighsInt) && self.input.is_mip() => {
                self.run_probing(stack, rule == kPresolveRuleEnumeration as HighsInt)
            }
            r if r == kPresolveRuleFourierMotzkin as HighsInt => self.fourier_motzkin(stack),
            r if r == kPresolveRuleAggregator as HighsInt => {
                // Compute the implied row dual bounds, which may make rows dual
                // implied free, so that substitution opportunities are identified
                for c in 0..self.colsize.len() {
                    if !self.col_deleted[c] {
                        self.update_row_dual_implied_bounds(c as HighsInt);
                    }
                }
                self.aggregator(stack)
            }
            _ => Result::kOk,
        }
    }
}
