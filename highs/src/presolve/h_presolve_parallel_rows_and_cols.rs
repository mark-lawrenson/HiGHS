//! Port of `highs/presolve/HPresolveParallelRowsAndCols.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::fractionality;
use std::collections::BTreeMap;

impl HPresolve<'_> {
    pub(super) fn detect_parallel_rows_and_cols(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleParallelRowsAndCols as HighsInt);
        let options = self.options;
        let small = options.small_matrix_value;
        let mut maxima = vec![(0.0_f64, 0); self.colsize.len()];
        let mut hashes: Vec<_> = self.colsize.iter().map(|&n| n as u64).collect();
        let mut row_max = vec![(0.0_f64, 0); self.rowsize.len()];
        let mut row_hashes: Vec<_> = self.rowsize.iter().map(|&n| n as u64).collect();
        for (p, &v) in self.a_value.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let c = self.a_col[p] as usize;
            let r = self.a_row[p] as usize;
            if self.colsize[c] == 1 {
                row_hashes[r] -= 1;
            } else {
                let (best, index) = row_max[r];
                if v.abs() >= best.abs() - small && (v.abs() > best.abs() + small || self.a_col[p] < index) {
                    row_max[r] = (v, self.a_col[p]);
                }
            }
            let (best, index) = maxima[c];
            if self.colsize[c] == 1
                || (v.abs() >= best.abs() - small && (v.abs() > best.abs() + small || self.a_row[p] < index))
            {
                maxima[c] = (v, self.a_row[p]);
            }
        }
        for (p, &v) in self.a_value.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let c = self.a_col[p] as usize;
            if self.colsize[c] == 1 {
                hashes[c] = self.a_row[p] as u64;
            } else {
                let r = self.a_row[p] as usize;
                HighsHashHelpers::sparse_combine(
                    &mut row_hashes[r],
                    self.a_col[p],
                    HighsHashHelpers::double_hash_code(v / row_max[r].0) as u64,
                );
                HighsHashHelpers::sparse_combine(
                    &mut hashes[c],
                    self.a_row[p],
                    HighsHashHelpers::double_hash_code(v / maxima[c].0) as u64,
                );
            }
        }
        // Only equal keys are traversed. emplace_hint inserts before the last candidate.
        let mut buckets = BTreeMap::<u64, Vec<usize>>::new();
        for i in 0..self.colsize.len() {
            if self.col_deleted[i] {
                continue;
            }
            if self.colsize[i] == 0 {
                let result = self.col_presolve(stack, i);
                if result != Result::kOk {
                    return result;
                }
                continue;
            }
            let bucket = buckets.entry(hashes[i]).or_default();
            let mut deleted = None;
            'candidate: for (index, &j) in bucket.iter().enumerate() {
                if self.col_deleted[j] || self.colsize[i] != self.colsize[j] {
                    continue;
                }
                let lp = self.model();
                let int_i = lp.integrality_[i] == HighsVarType::kInteger;
                let int_j = lp.integrality_[j] == HighsVarType::kInteger;
                let (c, d) = if int_i && (!int_j || maxima[i].0.abs() < maxima[j].0.abs()) {
                    (i, j)
                } else {
                    (j, i)
                };
                let mut scale = maxima[d].0 / maxima[c].0;
                if int_i && int_j && fractionality(scale, Some(&mut scale)) > small {
                    continue;
                }
                let diff = (lp.col_cost_[c] * HighsCDouble::from(scale) - lp.col_cost_[d]).to_f64();
                let (lo, hi) = (lp.col_lower_[c], lp.col_upper_[c]);
                let (dl, du) = (lp.col_lower_[d], lp.col_upper_[d]);
                // A compensating integer column must be able to represent the
                // entire grid of the other column after scaling.
                let c_compensates = int_i == int_j;
                let d_compensates = !(int_i && int_j) || scale == 1.;
                let (scaled_lo, scaled_hi) = if scale > 0. { (lo, hi) } else { (-hi, -lo) };
                // LP dual postsolve needs strict redundancy. MIP only needs a feasible replacement.
                let redundant = |col: usize| {
                    let (lb, ub) = (lp.col_lower_[col], lp.col_upper_[col]);
                    let (implied_lb, implied_ub) = (self.impl_col_lower[col], self.impl_col_upper[col]);
                    if !self.input.is_mip() {
                        (
                            lb == -kHighsInf || implied_lb > lb + self.primal_feastol,
                            ub == kHighsInf || implied_ub < ub - self.primal_feastol,
                        )
                    } else {
                        (
                            lb == -kHighsInf || implied_lb >= lb - self.primal_feastol,
                            ub == kHighsInf || implied_ub <= ub + self.primal_feastol,
                        )
                    }
                };
                let (mut lower, mut upper) = redundant(c);
                if scale < 0. {
                    std::mem::swap(&mut lower, &mut upper);
                }
                let (duplicate_lower, duplicate_upper) = redundant(d);
                let tol = options.dual_feasibility_tolerance;
                let fix = if diff <= tol && c_compensates && upper && dl != -kHighsInf {
                    Some((d, true))
                } else if diff >= -tol && c_compensates && lower && du != kHighsInf {
                    Some((d, false))
                } else if diff >= -tol && d_compensates && duplicate_upper && scaled_lo != -kHighsInf {
                    Some((c, scale > 0.))
                } else if diff <= tol && d_compensates && duplicate_lower && scaled_hi != kHighsInf {
                    Some((c, scale < 0.))
                } else {
                    None
                };
                if fix.is_none() && diff.abs() > tol {
                    continue;
                }
                if fix.is_none() && int_i && int_j {
                    if scale.abs() > hi - lo + 1. + self.primal_feastol {
                        continue;
                    }
                } else if fix.is_none() && (int_i || int_j) && (scale * (du - dl)).abs() < 1. - self.primal_feastol {
                    continue;
                }
                let mut cursor = self.column_cursor(c);
                while let Some(nz) = self.next_column_entry(&mut cursor) {
                    let Some(p) = self.find_nonzero(nz.index() as usize, d as HighsInt) else {
                        continue 'candidate;
                    };
                    if (self.a_value[p] - HighsCDouble::from(scale) * nz.value()).abs() > small {
                        continue 'candidate;
                    }
                }
                if let Some((col, lower)) = fix {
                    let result = self.fix_col_to_bound(stack, col, lower);
                    if result != Result::kOk {
                        return result;
                    }
                    deleted = Some((index, col));
                    break;
                }
                if !stack.duplicate_column(
                    scale,
                    lo,
                    hi,
                    dl,
                    du,
                    c as HighsInt,
                    d as HighsInt,
                    int_i || int_j,
                    int_i && int_j,
                    options.mip_feasibility_tolerance,
                ) {
                    continue;
                }
                if int_i != int_j {
                    self.input.model_mut().integrality_[c] = HighsVarType::kContinuous;
                }
                self.mark_changed_col(c);
                self.eliminate_clique_col(c as HighsInt);
                let (a, b) = if scale > 0. { (dl, du) } else { (du, dl) };
                // changeColBounds expands the old interval before moving past it.
                let mut bounds = [(lo + scale * a, true), (hi + scale * b, false)];
                if bounds[0].0 > hi {
                    bounds.swap(0, 1);
                }
                for (bound, lower) in bounds {
                    let result = self.change_col_bound(c, bound, lower);
                    if result != Result::kOk {
                        return result;
                    }
                }
                self.mark_col_deleted(d);
                while self.colhead[d] != -1 {
                    let p = self.colhead[d] as usize;
                    let r = self.a_row[p] as usize;
                    let eq = self.equations.remove(&(self.rowsize[r], r));
                    self.unlink(p);
                    if eq {
                        self.equations.insert((self.rowsize[r], r));
                    }
                }
                self.input.model_mut().col_cost_[d] = 0.;
                self.reset_col_implied_bounds(c, -1);
                deleted = Some((index, d));
                break;
            }
            if let Some((index, d)) = deleted {
                if d != i {
                    bucket.remove(index);
                }
                let result = self.check_limits(stack);
                if result != Result::kOk {
                    return result;
                }
                let result = self.remove_row_singletons(stack);
                if result != Result::kOk {
                    return result;
                }
            } else {
                bucket.insert(bucket.len().saturating_sub(1), i);
            }
        }
        buckets.clear();
        // A cut cannot absorb a permanent constraint: it may later move back to the cut pool.
        let mut order: Vec<_> = (0..self.rowsize.len()).collect();
        crate::ext::pdqsort::pdqsort::pdqsort_by(&mut order, |&a, &b| {
            (stack.is_cut_row(a as HighsInt), a) < (stack.is_cut_row(b as HighsInt), b)
        });
        for i in order {
            if self.row_deleted[i] {
                continue;
            }
            let mut positions = self.get_row_positions(i);
            let mut singletons = self.count_row_singletons(&positions);
            if self.rowsize[i] <= 1 || (self.rowsize[i] == 2 && self.is_equation(i)) || self.rowsize[i] == singletons {
                let result = self.row_presolve(stack, i);
                if result != Result::kOk {
                    return result;
                }
                continue;
            }
            if self.may_require_basis_postsolve_ && singletons != 0 {
                continue;
            }
            let bucket = buckets.entry(row_hashes[i]).or_default();
            let mut deleted = None;
            let mut next = 0;
            let mut last = 0;
            while next < bucket.len() {
                let j = bucket[next];
                last = next;
                next += 1;
                if self.row_deleted[j] {
                    continue;
                }
                // Earlier reductions may have changed either row since the hashes were computed.
                let candidate = self.get_row_positions(j);
                let other = self.count_row_singletons(&candidate);
                if self.may_require_basis_postsolve_ && other != 0 {
                    continue;
                }
                if self.rowsize[i] - singletons != self.rowsize[j] - other {
                    continue;
                }
                if other > 1 || singletons > 1 {
                    if (singletons != 0 || !self.is_equation(i)) && (other != 0 || !self.is_equation(j)) {
                        continue;
                    }
                } else if other != singletons && !self.is_equation(i) && !self.is_equation(j) {
                    continue;
                }
                let scale = row_max[j].0 / row_max[i].0;
                // C++ looks each column up with findNonzero, which splays row j's tree and
                // so decides the order of later pre-order walks of row j.
                let mut parallel = true;
                for &p in &positions {
                    let c = self.a_col[p];
                    if self.colsize[c as usize] == 1 {
                        continue;
                    }
                    parallel = self.find_nonzero(j, c).is_some_and(|q| {
                        (self.a_value[q] - HighsCDouble::from(scale) * self.a_value[p]).abs() <= small
                    });
                    if !parallel {
                        break;
                    }
                }
                if !parallel {
                    continue;
                }
                if singletons == 0 && other == 0 {
                    // remove the implied row dual bounds of both rows, since
                    // they might in general not be valid anymore
                    self.reset_row_dual_implied_bounds(i, -1);
                    self.reset_row_dual_implied_bounds(j, -1);
                    let mut tighten_lower = false;
                    let mut tighten_upper = false;
                    let lp = self.model();
                    let (mut lower, mut upper) = if scale > 0.0 {
                        (lp.row_lower_[i] * scale, lp.row_upper_[i] * scale)
                    } else {
                        (lp.row_upper_[i] * scale, lp.row_lower_[i] * scale)
                    };
                    if upper < self.model().row_upper_[j] {
                        if upper < self.model().row_lower_[j] - self.primal_feastol {
                            return Result::kPrimalInfeasible;
                        }
                        if upper < self.model().row_lower_[j] {
                            upper = self.model().row_lower_[j];
                        }
                        if upper < self.model().row_upper_[j] {
                            tighten_upper = true;
                            if scale > 0.0 {
                                let tmp = self.row_dual_lower[i] / scale;
                                self.row_dual_lower[i] = self.row_dual_lower[j] * scale;
                                self.row_dual_lower[j] = tmp;
                            } else {
                                let tmp = self.row_dual_upper[i] / scale;
                                self.row_dual_upper[i] = self.row_dual_lower[j] * scale;
                                self.row_dual_lower[j] = tmp;
                            }
                            self.change_row_upper(j, upper, true);
                        }
                    }
                    if lower > self.model().row_lower_[j] {
                        if lower > self.model().row_upper_[j] + self.primal_feastol {
                            return Result::kPrimalInfeasible;
                        }
                        if lower > self.model().row_upper_[j] {
                            lower = self.model().row_upper_[j];
                        }
                        if lower > self.model().row_lower_[j] {
                            tighten_lower = true;
                            if scale > 0.0 {
                                let tmp = self.row_dual_upper[i] / scale;
                                self.row_dual_upper[i] = self.row_dual_upper[j] * scale;
                                self.row_dual_upper[j] = tmp;
                            } else {
                                let tmp = self.row_dual_lower[i] / scale;
                                self.row_dual_lower[i] = self.row_dual_upper[j] * scale;
                                self.row_dual_upper[j] = tmp;
                            }
                            self.change_row_lower(j, lower, true);
                        }
                    }
                    stack.duplicate_row(j as HighsInt, tighten_upper, tighten_lower, i as HighsInt, scale);
                    deleted = Some(i);
                    self.remove_row(i);
                    break;
                } else if self.is_equation(i) {
                    let result = self.equality_row_addition(stack, i, j, -scale, &positions);
                    if result != Result::kOk {
                        return result;
                    }
                    deleted = Some(j);
                    bucket.remove(last);
                    next = last;
                    if self.row_deleted[i] {
                        break;
                    }
                    positions = self.get_row_positions(i);
                    singletons = self.count_row_singletons(&positions);
                    if self.rowsize[i] == singletons {
                        break;
                    }
                } else if self.is_equation(j) {
                    let result = self.equality_row_addition(stack, j, i, -row_max[i].0 / row_max[j].0, &candidate);
                    if result != Result::kOk {
                        return result;
                    }
                    deleted = Some(i);
                    break;
                }
            }
            if deleted != Some(i) && !self.row_deleted[i] && self.rowsize[i] != singletons {
                bucket.insert(last, i);
            }
            if deleted.is_some() {
                let result = self.check_limits(stack);
                if result != Result::kOk {
                    return result;
                }
            }
        }
        self.stop_rule(kPresolveRuleParallelRowsAndCols as HighsInt, on);
        Result::kOk
    }

    fn is_equation(&self, r: usize) -> bool {
        self.model().row_lower_[r] == self.model().row_upper_[r]
    }

    fn count_row_singletons(&self, positions: &[usize]) -> HighsInt {
        positions
            .iter()
            .filter(|&&p| self.colsize[self.a_col[p] as usize] == 1)
            .count() as HighsInt
    }

    fn equality_row_addition(
        &mut self,
        stack: &mut HighsPostsolveStack,
        stay: usize,
        remove: usize,
        scale: f64,
        positions: &[usize],
    ) -> Result {
        debug_assert!(!self.may_require_basis_postsolve_);
        stack.equality_row_addition(
            remove as HighsInt,
            stay as HighsInt,
            scale,
            positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
        );
        let equation = self.equations.remove(&(self.rowsize[remove], remove));
        for &p in positions {
            let c = self.a_col[p];
            let root = crate::util::highs_splay::highs_splay(
                &c,
                self.rowroot[remove],
                &mut self.ar_left,
                &mut self.ar_right,
                |i| self.a_col[i as usize],
            );
            self.rowroot[remove] = root;
            if root != -1 && self.a_col[root as usize] == c {
                self.unlink(root as usize);
            } else {
                self.add_to_matrix(remove as HighsInt, c, scale * self.a_value[p]);
            }
        }
        let delta = HighsCDouble::from(scale) * self.model().row_upper_[stay];
        self.add_to_row_lower(remove, delta);
        self.add_to_row_upper(remove, delta);
        if equation {
            self.equations.insert((self.rowsize[remove], remove));
        }
        self.row_presolve(stack, remove)
    }
}
