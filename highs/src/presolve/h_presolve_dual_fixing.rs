//! Port of `highs/presolve/HPresolveDualFixing.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    pub(super) fn dual_fixing(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let on = self.start_rule(kPresolveRuleDualFixing as HighsInt);
        let result = self.dual_fixing_locks(stack, c);
        self.stop_rule(kPresolveRuleDualFixing as HighsInt, on);
        result
    }

    fn dual_fixing_locks(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let lp = self.model();
        let (lb, ub, cost) = (lp.col_lower_[c], lp.col_upper_[c], lp.col_cost_[c]);
        if lb == ub {
            return Result::kOk;
        }
        let mut down = (cost < 0.) as usize;
        let mut up = (cost > 0.) as usize;
        let (mut down_row, mut up_row) = (-1, -1);
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            let lhs = lp.row_lower_[r] != -kHighsInf;
            let rhs = lp.row_upper_[r] != kHighsInf;
            if if nz.value() > 0. { lhs } else { rhs } {
                down += 1;
                down_row = nz.index();
            }
            if if nz.value() > 0. { rhs } else { lhs } {
                up += 1;
                up_row = nz.index();
            }
            if up > 1 && down > 1 {
                break;
            }
        }
        let tol = self.options.dual_feasibility_tolerance;
        if down == 0 || up == 0 {
            if down == 0 {
                if cost > tol || lb > -kHighsInf {
                    return self.fix_col_to_bound(stack, c, true);
                }
            } else if cost < -tol || ub < kHighsInf {
                return self.fix_col_to_bound(stack, c, false);
            }
            return Result::kOk;
        }
        let single_down = down == 1 && down_row != -1;
        let single_up = up == 1 && up_row != -1;
        if single_down || single_up {
            let is_equation = |row: HighsInt| self.model().row_lower_[row as usize] == self.model().row_upper_[row as usize];
            let equation_row = if single_down && is_equation(down_row) {
                down_row
            } else if single_up && is_equation(up_row) {
                up_row
            } else {
                -1
            };
            if equation_row != -1 && !self.single_equation_checked[equation_row as usize] {
                let r = equation_row as usize;
                let result = self.handle_single_equation(stack, r);
                self.single_equation_checked[r] = true;
                self.num_single_equation_checked += 1;
                if result != Result::kOk || self.col_deleted[c] {
                    return result;
                }
            } else if self.input.is_mip() && lb != -kHighsInf && ub != kHighsInf {
                // try substitution
                if single_down {
                    checked!(self.substitute_col(stack, c, down_row as usize, 1, ub, lb));
                    if self.col_deleted[c] {
                        return Result::kOk;
                    }
                }
                if single_up {
                    checked!(self.substitute_col(stack, c, up_row as usize, -1, lb, ub));
                    if self.col_deleted[c] {
                        return Result::kOk;
                    }
                }
            }
        }
        for dir in [1., -1.] {
            if dir * cost < 0. {
                continue;
            }
            let current = if dir > 0. { ub } else { lb };
            let mut bound = self.worst_case_bound(c, dir);
            if bound != -kHighsInf
                && (bound >= dir * current - self.primal_feastol || bound.abs() > self.primal_feastol / kHighsTiny)
            {
                continue;
            }
            let other = if dir > 0. { lb } else { -ub };
            bound = bound.max(other);
            if bound < dir * current - self.primal_feastol {
                if bound == other {
                    return self.fix_col_to_bound(stack, c, dir > 0.);
                }
                if self.model().integrality_[c] != HighsVarType::kContinuous {
                    return self.change_col_bound(c, dir * bound, dir < 0.);
                }
            }
            break;
        }
        Result::kOk
    }

    /// The `substituteCol` lambda of `HPresolve::dualFixing`: substitute `col`
    /// by a binary column of `row` whose upper bound implies `col`'s bound.
    fn substitute_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        col: usize,
        row: usize,
        direction: HighsInt,
        col_bound: f64,
        other_col_bound: f64,
    ) -> Result {
        debug_assert!(self.model().col_lower_[col] != -kHighsInf && self.model().col_upper_[col] != kHighsInf);
        const MAX_SUBST_ROW_SIZE: HighsInt = 1000;
        // `rowsizeInteger[row]`: the number of columns of the row of type kInteger
        let rowsize_integer = self
            .get_row_vector(row)
            .filter(|nz| self.model().integrality_[nz.index() as usize] == HighsVarType::kInteger)
            .count();
        if rowsize_integer == 0 || self.rowsize[row] > MAX_SUBST_ROW_SIZE {
            return Result::kOk;
        }
        // check lhs and rhs for finiteness
        let lhs_finite = self.model().row_lower_[row] != -kHighsInf;
        let rhs_finite = self.model().row_upper_[row] != kHighsInf;
        if lhs_finite && rhs_finite {
            // Row cannot be redundant if the column to be substituted can
            // account for all row activity
            let pos = self.find_nonzero(row, col as HighsInt).expect("column is in the row");
            let col_coef = self.a_value[pos];
            let lp = self.model();
            let activity_range = col_coef.abs() * (HighsCDouble::from(lp.col_upper_[col]) - lp.col_lower_[col]);
            if activity_range > HighsCDouble::from(lp.row_upper_[row]) - lp.row_lower_[row] + 2.0 * self.primal_feastol {
                return Result::kOk;
            }
        }

        // the residual activities checked below exclude one binary column, so
        // they are least restrictive for its largest positive (upper side) and
        // most negative (lower side) coefficient. skip the row if even those
        // cannot make it redundant, by a margin far above the rounding error of
        // the residuals
        if rhs_finite || lhs_finite {
            let lp = self.model();
            let is_binary =
                |j: usize| lp.integrality_[j] == HighsVarType::kInteger && lp.col_lower_[j] == 0.0 && lp.col_upper_[j] == 1.0;
            let mut max_coef = 0.0f64;
            let mut min_coef = 0.0f64;
            for nz in self.get_row_vector(row) {
                let j = nz.index() as usize;
                if j == col || !is_binary(j) {
                    continue;
                }
                max_coef = max_coef.max(nz.value());
                min_coef = min_coef.min(nz.value());
            }
            let r = row as HighsInt;
            let bounds = &self.implied_row_bounds;
            let upper_side_kept = || {
                if bounds.get_num_inf_sum_upper_orig(r) > 0 {
                    return true;
                }
                let max_act = bounds.get_sum_upper_orig(r, 0.0);
                max_act - max_coef > lp.row_upper_[row] + self.primal_feastol + 1e-9 * (1.0 + max_act.abs() + max_coef)
            };
            let lower_side_kept = || {
                if bounds.get_num_inf_sum_lower_orig(r) > 0 {
                    return true;
                }
                let min_act = bounds.get_sum_lower_orig(r, 0.0);
                min_act - min_coef < lp.row_lower_[row] - self.primal_feastol - 1e-9 * (1.0 + min_act.abs() - min_coef)
            };
            if (rhs_finite && upper_side_kept()) || (lhs_finite && lower_side_kept()) {
                return Result::kOk;
            }
        }

        // storeRow / getStoredRow: findNonzero below splays the row
        let stored: Vec<(HighsInt, f64)> =
            self.get_row_positions(row).into_iter().map(|p| (self.a_col[p], self.a_value[p])).collect();
        for (index, value) in stored {
            // skip column index that was passed to this lambda
            if index == col as HighsInt {
                continue;
            }
            let i = index as usize;
            // only consider non-fixed binary variables
            if self.model().integrality_[i] != HighsVarType::kInteger
                || self.model().col_lower_[i] != 0.0
                || self.model().col_upper_[i] != 1.0
            {
                continue;
            }
            // skip binary variable if setting it to its lower bound does not
            // make the row redundant
            let row_upper = self.model().row_upper_[row];
            let row_lower = self.model().row_lower_[row];
            if (rhs_finite
                && self.implied_row_bounds.get_residual_sum_upper_orig(
                    row as HighsInt,
                    self.var_bounds(index),
                    value,
                    None,
                    -kHighsInf,
                    -kHighsInf,
                ) > row_upper + self.primal_feastol)
                || (lhs_finite
                    && self.implied_row_bounds.get_residual_sum_lower_orig(
                        row as HighsInt,
                        self.var_bounds(index),
                        value,
                        None,
                        -kHighsInf,
                        -kHighsInf,
                    ) < row_lower - self.primal_feastol)
            {
                continue;
            }
            // now compute the implied lower bound (direction = 1) or implied
            // upper bound (direction = -1) provided that the binary variable is
            // set to its upper bound.
            let bin_upper = self.model().col_upper_[i];
            let best_bound = if direction > 0 {
                self.compute_implied_bound(col, i, bin_upper, true)
            } else {
                -self.compute_implied_bound(col, i, bin_upper, false)
            };
            // check if lower / upper bound is implied
            if best_bound >= direction as f64 * col_bound - self.primal_feastol {
                // substitute variable
                let offset = other_col_bound;
                let scale = col_bound - other_col_bound;
                let (lower, upper) = (self.model().col_lower_[col], self.model().col_upper_[col]);
                stack.doubleton_equation(
                    -1,
                    col as HighsInt,
                    index,
                    1.0,
                    -scale,
                    offset,
                    lower,
                    upper,
                    0.0,
                    false,
                    false,
                    RowType::kEq,
                    [],
                );
                checked!(self.substitute(col, i, offset, scale, None));
                checked!(self.check_limits(stack));
                break;
            }
        }
        Result::kOk
    }

    /// `computeImpliedLowerBound(col, boundCol, boundColValue)` (`lower`) or
    /// `computeImpliedUpperBound(...)`, with `boundColCoeffPattern = 0`: the
    /// part of `computeColBounds` they use.
    fn compute_implied_bound(&mut self, col: usize, bound_col: usize, bound_col_value: f64, lower: bool) -> f64 {
        debug_assert!(!self.col_deleted[col] && !self.col_deleted[bound_col] && col != bound_col);
        // skip non-zeros that do not yield the requested bound
        let yields_implied_lower = |h: &Self, row: HighsInt, val: f64| {
            (val < 0.0 && h.model().row_upper_[row as usize] != kHighsInf)
                || (val > 0.0 && h.model().row_lower_[row as usize] != -kHighsInf)
        };
        let skip_non_zero =
            |h: &Self, row: HighsInt, val: f64| !if lower { yields_implied_lower(h, row, val) } else { yields_implied_lower(h, row, -val) };

        // store triplets (row, nonzero, nonzero)
        let mut nzs: Vec<(HighsInt, f64, f64)> = Vec::with_capacity(self.colsize[col] as usize);
        if self.colsize[col] < self.colsize[bound_col] {
            let entries: Vec<(HighsInt, f64)> = self.get_column_vector(col).map(|nz| (nz.index(), nz.value())).collect();
            for (row, jval) in entries {
                if skip_non_zero(self, row, jval) {
                    continue;
                }
                let Some(pos) = self.find_nonzero(row as usize, bound_col as HighsInt) else { continue };
                nzs.push((row, jval, self.a_value[pos]));
            }
        } else {
            let entries: Vec<(HighsInt, f64)> =
                self.get_column_vector(bound_col).map(|nz| (nz.index(), nz.value())).collect();
            for (row, kval) in entries {
                let Some(pos) = self.find_nonzero(row as usize, col as HighsInt) else { continue };
                let jval = self.a_value[pos];
                if skip_non_zero(self, row, jval) {
                    continue;
                }
                nzs.push((row, jval, kval));
            }
        }

        let mut bound = if lower { -kHighsInf } else { kHighsInf };
        let col_bounds = self.var_bounds(col as HighsInt);
        let bound_col_bounds = self.var_bounds(bound_col as HighsInt);
        let compute_bound = |h: &Self, (row, jval, kval): (HighsInt, f64, f64), rhs: f64, direction: f64| {
            let residual = if direction > 0.0 {
                let r = h.implied_row_bounds.get_residual_sum_lower_orig(
                    row,
                    col_bounds,
                    jval,
                    Some(bound_col_bounds),
                    kval,
                    bound_col_value,
                );
                if r == -kHighsInf {
                    return kHighsInf.copysign(jval);
                }
                r
            } else {
                let r = h.implied_row_bounds.get_residual_sum_upper_orig(
                    row,
                    col_bounds,
                    jval,
                    Some(bound_col_bounds),
                    kval,
                    bound_col_value,
                );
                if r == kHighsInf {
                    return -kHighsInf.copysign(jval);
                }
                r
            };
            let mut b = ((HighsCDouble::from(rhs) - residual) / jval).to_f64();
            if h.model().integrality_[col] != HighsVarType::kContinuous {
                b = if lower { (b - h.primal_feastol).ceil() } else { (b + h.primal_feastol).floor() };
            }
            b
        };
        for triplet in nzs {
            // right-hand side (direction = 1) and left-hand side (direction = -1)
            for (rhs, direction) in [(self.model().row_upper_[triplet.0 as usize], 1.0), (self.model().row_lower_[triplet.0 as usize], -1.0)] {
                if direction * rhs == kHighsInf {
                    continue;
                }
                if (direction * triplet.1 < 0.0) == lower {
                    let b = compute_bound(self, triplet, rhs, direction);
                    bound = if lower { bound.max(b) } else { bound.min(b) };
                }
            }
        }
        bound
    }

    fn worst_case_bound(&self, c: usize, dir: f64) -> f64 {
        let lp = self.model();
        let mut bound = -kHighsInf;
        for nz in self.get_column_vector(c) {
            let (row, val) = (nz.index(), nz.value());
            let lhs = dir * val > 0.;
            let side = if lhs {
                lp.row_lower_[row as usize]
            } else {
                lp.row_upper_[row as usize]
            };
            if side.abs() == kHighsInf {
                continue;
            }
            let residual = if lhs {
                self.implied_row_bounds
                    .get_residual_sum_lower(row, self.var_bounds(c as HighsInt), val, None, -kHighsInf, 0.)
            } else {
                self.implied_row_bounds
                    .get_residual_sum_upper(row, self.var_bounds(c as HighsInt), val, None, -kHighsInf, 0.)
            };
            if residual.abs() == kHighsInf {
                return kHighsInf;
            }
            let mut b = dir * ((HighsCDouble::from(side) - HighsCDouble::from(residual)) / val).to_f64();
            if lp.integrality_[c] != HighsVarType::kContinuous {
                b = (b - self.primal_feastol / val.abs().max(1.)).ceil();
            }
            bound = bound.max(b);
        }
        bound
    }

    fn handle_single_equation(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let lp = self.model();
        let check_column = |c: usize, d: f64| {
            if d * lp.col_cost_[c] < 0. {
                return false;
            }
            for nz in self.get_column_vector(c) {
                let i = nz.index() as usize;
                if i == r {
                    continue;
                }
                let (lo, hi) = (lp.row_lower_[i], lp.row_upper_[i]);
                if self.implied_row_bounds.get_sum_lower(nz.index(), 0.) >= lo - self.primal_feastol
                    && self.implied_row_bounds.get_sum_upper(nz.index(), 0.) <= hi + self.primal_feastol
                {
                    continue;
                }
                if lo != -kHighsInf && hi != kHighsInf {
                    return false;
                }
                let sign = if lo == -kHighsInf && hi != kHighsInf { 1. } else { -1. };
                if d * sign * nz.value() < 0. {
                    return false;
                }
            }
            true
        };
        let mut entries = Vec::with_capacity(self.rowsize[r] as usize);
        for nz in self.get_row_vector(r) {
            let (c, v) = (nz.index() as usize, nz.value());
            let mark = if check_column(c, v.signum()) {
                1.
            } else if check_column(c, -v.signum()) {
                -1.
            } else {
                0.
            };
            entries.push((c, v, mark));
        }
        'direction: for d in [1., -1.] {
            if !entries.iter().any(|&(_, _, m)| d * m < 0.) {
                continue;
            }
            let mut activity = [HighsCDouble::from(0.); 2];
            for &(c, v, m) in &entries {
                let sc = d * m > 0. && lp.integrality_[c] == HighsVarType::kContinuous;
                let bound = if (d * v > 0.) != sc {
                    lp.col_upper_[c]
                } else {
                    lp.col_lower_[c]
                };
                if bound.abs() == kHighsInf {
                    continue 'direction;
                }
                activity[sc as usize] += HighsCDouble::from(v) * bound;
            }
            if d * (activity[0] + activity[1]) > d * lp.row_lower_[r] + self.primal_feastol {
                continue;
            }
            for &(c, v, m) in &entries {
                if d * m >= 0. {
                    continue;
                }
                let result = self.fix_col_to_bound(stack, c, d * v < 0.);
                if result != Result::kOk {
                    return result;
                }
            }
            return Result::kOk;
        }
        Result::kOk
    }
}
