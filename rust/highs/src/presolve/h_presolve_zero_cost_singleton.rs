//! Port of `highs/presolve/HPresolveZeroCostSingleton.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn zero_cost_singleton(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let lp = self.model();
        if lp.integrality_[c] == HighsVarType::kInteger || lp.col_cost_[c] != 0.0 || self.colsize[c] != 1 {
            return Result::kOk;
        }
        let p = self.colhead[c] as usize;
        let (r, coef) = (self.a_row[p] as usize, self.a_value[p]);
        let (lower, upper) = (lp.row_lower_[r], lp.row_upper_[r]);
        if lower == -kHighsInf || upper == kHighsInf || coef.abs() == kHighsInf {
            return Result::kOk;
        }
        let (lb, ub) = (lp.col_lower_[c], lp.col_upper_[c]);
        let on = self.start_rule(kPresolveRuleZeroCostSingleton);
        let new_lower = lower - (coef * lb).max(coef * ub);
        let new_upper = upper - (coef * lb).min(coef * ub);
        stack.zero_cost_singleton(
            r as HighsInt,
            c as HighsInt,
            lower,
            upper,
            new_lower,
            new_upper,
            lb,
            ub,
            coef,
            self.get_row_positions(r)
                .into_iter()
                .map(|j| (self.a_col[j], self.a_value[j])),
        );
        // SAFETY: row sides belong to the LP held by set_input.
        let lp = unsafe { &mut *self.model };
        lp.row_lower_[r] = new_lower;
        lp.row_upper_[r] = new_upper;
        if new_lower < lower || new_upper > upper {
            self.reset_bounds_from_row(r);
        }
        if lower == upper && new_lower != new_upper {
            self.equations.remove(&(self.rowsize[r], r));
        }
        self.mark_col_deleted(c);
        self.unlink(p);
        self.stop_rule(kPresolveRuleZeroCostSingleton, on);
        self.check_limits(stack)
    }
}
