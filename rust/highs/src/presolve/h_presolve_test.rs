//! Port of `highs/presolve/HPresolveTest.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn presolve_rule_test(&mut self, stack: &mut HighsPostsolveStack, rule: HighsInt) -> Result {
        match rule {
            kPresolveRuleColStuffing => {
                for c in 0..self.colsize.len() {
                    checked!(self.singleton_col_stuffing(stack, c));
                }
                self.row_presolve(stack, 0)
            }
            kPresolveRuleParallelRowsAndCols => self.detect_parallel_rows_and_cols(stack),
            kPresolveRuleProbing | kPresolveRuleEnumeration if !self.mipsolver.is_null() => {
                self.run_probing(stack, rule == kPresolveRuleEnumeration)
            }
            kPresolveRuleFourierMotzkin => self.fourier_motzkin(stack),
            kPresolveRuleAggregator => self.aggregator(stack),
            _ => Result::kOk,
        }
    }
}
