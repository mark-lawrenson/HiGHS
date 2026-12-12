//! Port of `highs/presolve/HPresolveInitialSweep.cpp`, `highs/presolve/HPresolveInitialSweep.h`.
use super::h_presolve::Result;
use super::h_presolve_utils::{compute_singleton_row_bounds, SingletonRowResult::*};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::{h_const::*, highs_lp::HighsLp, highs_options::HighsOptions};
use crate::util::{highs_c_double::HighsCDouble, highs_int::HighsInt};

pub struct HPresolveInitialSweep<'a> {
    pub lp_: &'a mut HighsLp,
    pub options_: &'a HighsOptions,
    pub allow_rule_: &'a [bool],
    pub primal_feastol_: f64,
    pub num_deleted_rows_: HighsInt,
    pub num_deleted_cols_: HighsInt,
}

impl HPresolveInitialSweep<'_> {
    pub fn run(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let lp = &mut self.lp_;
        let allow = |rule: HighsInt| self.allow_rule_[rule as usize];
        let tol = self.primal_feastol_;
        let n = lp.num_row_ as usize;
        let mut new_col_index = vec![-1; lp.num_col_ as usize];
        let mut row_count = vec![0; n];
        let mut col_of_row = vec![-1; n];
        let mut val_of_row = vec![0.0; n];
        let compute = allow(kPresolveRuleRedundantRow);
        let mut implied_lower = vec![HighsCDouble::from(0.0); if compute { n } else { 0 }];
        let mut implied_upper = implied_lower.clone();
        let mut num_col = 0;
        let mut nnz = 0;
        let a = &mut lp.a_matrix_;
        for c in 0..lp.num_col_ as usize {
            let start = a.start_[c] as usize;
            let end = a.start_[c + 1] as usize;
            let (lower, upper) = (lp.col_lower_[c], lp.col_upper_[c]);
            let mut cost = lp.col_cost_[c];
            let fixed = upper - lower <= 0.0;
            if fixed && lower.abs() == kHighsInf {
                return Result::kDualInfeasible;
            }
            if allow(kPresolveRuleEmptyCol) && start == end {
                if (cost > 0.0 && lower == -kHighsInf) || (cost < 0.0 && upper == kHighsInf) {
                    if cost.abs() > self.options_.dual_feasibility_tolerance {
                        return Result::kDualInfeasible;
                    }
                    cost = 0.0;
                }
                let fixval = if cost > 0.0 {
                    lower
                } else if cost < 0.0 || upper.abs() < lower.abs() {
                    upper
                } else if lower != -kHighsInf {
                    lower
                } else {
                    0.0
                };
                stack.removed_model_fixed_col(c as HighsInt, fixval, cost, 0, &[], &[]);
                lp.offset_ += cost * fixval;
                self.num_deleted_cols_ += 1;
            } else if allow(kPresolveRuleFixedCol) && fixed {
                stack.removed_model_fixed_col(
                    c as HighsInt,
                    lower,
                    cost,
                    (end - start) as HighsInt,
                    &a.index_[start..end],
                    &a.value_[start..end],
                );
                for p in start..end {
                    let r = a.index_[p] as usize;
                    if lp.row_lower_[r] != -kHighsInf {
                        lp.row_lower_[r] -= a.value_[p] * lower;
                    }
                    if lp.row_upper_[r] != kHighsInf {
                        lp.row_upper_[r] -= a.value_[p] * lower;
                    }
                }
                lp.offset_ += cost * lower;
                lp.col_cost_[c] = 0.0;
                self.num_deleted_cols_ += 1;
            } else {
                new_col_index[c] = num_col as HighsInt;
                if num_col < c {
                    lp.col_cost_[num_col] = cost;
                    lp.col_lower_[num_col] = lower;
                    lp.col_upper_[num_col] = upper;
                    lp.integrality_[num_col] = lp.integrality_[c];
                    if !lp.col_names_.is_empty() {
                        lp.col_names_.swap(num_col, c);
                    }
                }
                a.start_[num_col] = nnz as HighsInt;
                for p in start..end {
                    let r = a.index_[p] as usize;
                    let v = a.value_[p];
                    row_count[r] += 1;
                    col_of_row[r] = num_col as HighsInt;
                    val_of_row[r] = v;
                    a.index_[nnz] = r as HighsInt;
                    a.value_[nnz] = v;
                    nnz += 1;
                    if compute {
                        let (lo, hi) = if v > 0.0 { (lower, upper) } else { (upper, lower) };
                        if lo.abs() == kHighsInf {
                            implied_lower[r] = (-kHighsInf).into();
                        } else if implied_lower[r].to_f64() > -kHighsInf {
                            implied_lower[r] += HighsCDouble::from(v) * lo;
                        }
                        if hi.abs() == kHighsInf {
                            implied_upper[r] = kHighsInf.into();
                        } else if implied_upper[r].to_f64() < kHighsInf {
                            implied_upper[r] += HighsCDouble::from(v) * hi;
                        }
                    }
                }
                num_col += 1;
            }
        }
        a.start_[num_col] = nnz as HighsInt;
        lp.col_cost_.truncate(num_col);
        lp.col_lower_.truncate(num_col);
        lp.col_upper_.truncate(num_col);
        lp.integrality_.truncate(num_col);
        lp.col_names_.truncate(num_col);
        lp.num_col_ = num_col as HighsInt;
        a.num_col_ = lp.num_col_;
        a.start_.truncate(num_col + 1);
        a.index_.truncate(nnz);
        a.value_.truncate(nnz);
        if lp.fme_obj_col_ >= 0 {
            lp.fme_obj_col_ = new_col_index[lp.fme_obj_col_ as usize];
        }
        stack.compress_col_index_map(&new_col_index);

        let mut new_row_index = vec![-1; n];
        let mut num_row = 0;
        let mut redundant = false;
        for r in 0..n {
            let (lower, upper) = (lp.row_lower_[r], lp.row_upper_[r]);
            if allow(kPresolveRuleEmptyRow) && row_count[r] == 0 {
                if upper < -tol || lower > tol {
                    return Result::kPrimalInfeasible;
                }
                stack.redundant_row(r as HighsInt);
            } else if allow(kPresolveRuleSingletonRow) && row_count[r] == 1 {
                let c = col_of_row[r] as usize;
                let v = val_of_row[r];
                match compute_singleton_row_bounds(
                    v,
                    lower,
                    upper,
                    lp.col_lower_[c],
                    lp.col_upper_[c],
                    tol,
                    lp.integrality_[c] != HighsVarType::kContinuous,
                ) {
                    kRedundant => stack.redundant_row(r as HighsInt),
                    kPrimalInfeasible => return Result::kPrimalInfeasible,
                    kBoundsTightened {
                        lb,
                        ub,
                        lower_tightened,
                        upper_tightened,
                    } => {
                        stack.singleton_row(r as HighsInt, c as HighsInt, v, lower_tightened, upper_tightened);
                        lp.col_lower_[c] = lb;
                        lp.col_upper_[c] = ub;
                    }
                }
            } else if compute && implied_lower[r].to_f64() >= lower - tol && implied_upper[r].to_f64() <= upper + tol {
                redundant = true;
                stack.redundant_row(r as HighsInt);
            } else {
                new_row_index[r] = num_row as HighsInt;
                if num_row < r {
                    lp.row_lower_[num_row] = lower;
                    lp.row_upper_[num_row] = upper;
                    if !lp.row_names_.is_empty() {
                        lp.row_names_.swap(num_row, r);
                    }
                }
                num_row += 1;
                continue;
            }
            self.num_deleted_rows_ += 1;
        }
        if num_row == n {
            return Result::kOk;
        }
        nnz = 0;
        if redundant {
            a.ensure_rowwise();
            for r in 0..n {
                let new = new_row_index[r];
                if new < 0 {
                    continue;
                }
                let start = a.start_[r] as usize;
                let end = a.start_[r + 1] as usize;
                a.start_[new as usize] = nnz as HighsInt;
                a.index_.copy_within(start..end, nnz);
                a.value_.copy_within(start..end, nnz);
                nnz += end - start;
            }
            a.start_[num_row] = nnz as HighsInt;
            a.num_row_ = num_row as HighsInt;
            a.ensure_colwise();
        } else {
            for c in 0..num_col {
                let start = a.start_[c] as usize;
                a.start_[c] = nnz as HighsInt;
                for p in start..a.start_[c + 1] as usize {
                    let new = new_row_index[a.index_[p] as usize];
                    if new < 0 {
                        continue;
                    }
                    a.index_[nnz] = new;
                    a.value_[nnz] = a.value_[p];
                    nnz += 1;
                }
            }
            a.start_[num_col] = nnz as HighsInt;
        }
        lp.row_lower_.truncate(num_row);
        lp.row_upper_.truncate(num_row);
        lp.row_names_.truncate(num_row);
        lp.num_row_ = num_row as HighsInt;
        a.num_row_ = lp.num_row_;
        a.index_.truncate(nnz);
        a.value_.truncate(nnz);
        stack.compress_row_index_map(&new_row_index);
        Result::kOk
    }
}
