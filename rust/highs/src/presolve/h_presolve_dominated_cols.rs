//! Port of `highs/presolve/HPresolveDominatedCols.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn detect_dominated_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        c: usize,
        handle_singletons: bool,
    ) -> Result {
        // With original row dual bounds every contribution is zero or infinite.
        let lp = self.model();
        let (mut down, mut up) = (false, false);
        let (mut min, mut max) = (kHighsInf, 0f64);
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            let lhs = lp.row_lower_[r] != -kHighsInf;
            let rhs = lp.row_upper_[r] != kHighsInf;
            down |= if nz.value() > 0. { lhs } else { rhs };
            up |= if nz.value() > 0. { rhs } else { lhs };
            if down && up {
                return Result::kOk;
            }
            min = min.min(nz.value().abs());
            max = max.max(nz.value().abs());
        }
        let (cost, lb, ub) = (lp.col_cost_[c], lp.col_lower_[c], lp.col_upper_[c]);
        let integral = lp.integrality_[c] == HighsVarType::kInteger;
        // SAFETY: options remain valid throughout presolve.
        let tol = unsafe { (*self.options).dual_feasibility_tolerance };
        for weak in [false, true] {
            if weak && !self.allow_rule_[kPresolveRuleWeaklyDominatedCol as usize] {
                break;
            }
            for (lower, locked, bound, other, dir) in [(true, down, lb, ub, 1.), (false, up, ub, lb, -1.)] {
                if locked || if weak { dir * cost < -tol } else { dir * cost <= tol } {
                    continue;
                }
                if bound.is_finite() {
                    let rule = if weak {
                        kPresolveRuleWeaklyDominatedCol
                    } else {
                        kPresolveRuleDominatedCol
                    };
                    let on = self.start_rule(rule);
                    checked!(self.fix_col_to_bound(stack, c, lower));
                    self.stop_rule(rule, on);
                    if handle_singletons {
                        checked!(self.remove_row_singletons(stack));
                    }
                    return self.check_limits(stack);
                }
                if !weak {
                    return Result::kDualInfeasible;
                }
                let dynamism = HighsCDouble::from(max) / HighsCDouble::from(min);
                if !self.allow_rule_[kPresolveRuleForcingCol as usize]
                    || cost.abs() > (tol / dynamism).to_f64().max(f64::EPSILON)
                {
                    continue;
                }
                let col = c as HighsInt;
                let on = self.start_rule(kPresolveRuleForcingCol);
                stack.forcing_column(
                    col,
                    self.get_column_vector(c).map(|v| (v.index(), v.value())),
                    cost,
                    other,
                    !lower,
                    integral,
                );
                self.mark_col_deleted(c);
                while self.colhead[c] != -1 {
                    let p = self.colhead[c] as usize;
                    let row = self.a_row[p];
                    let r = row as usize;
                    let rhs = if dir * self.a_value[p] > 0. {
                        self.model().row_upper_[r]
                    } else {
                        self.model().row_lower_[r]
                    };
                    stack.forcing_column_removed_row(
                        col,
                        row,
                        rhs,
                        self.get_row_vector(r).map(|v| (v.index(), v.value())),
                    );
                    self.remove_row(r);
                }
                self.stop_rule(kPresolveRuleForcingCol, on);
                return self.check_limits(stack);
            }
        }
        Result::kOk
    }
}
