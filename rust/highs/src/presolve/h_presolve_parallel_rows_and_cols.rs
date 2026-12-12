//! Port of `highs/presolve/HPresolveParallelRowsAndCols.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::fractionality;
use std::collections::BTreeMap;

impl HPresolve {
    pub(super) fn detect_parallel_rows_and_cols(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleParallelRowsAndCols);
        // SAFETY: set_input holds immutable options throughout presolve.
        let options = unsafe { &*self.options };
        let small = options.small_matrix_value;
        let mut maxima = vec![(0.0_f64, 0); self.colsize.len()];
        let mut hashes: Vec<_> = self.colsize.iter().map(|&n| n as u64).collect();
        for (p, &v) in self.a_value.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let c = self.a_col[p] as usize;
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
                let tol = options.dual_feasibility_tolerance;
                let fix = if diff <= tol && c_compensates && scaled_hi == kHighsInf && dl != -kHighsInf {
                    Some((d, true))
                } else if diff >= -tol && c_compensates && scaled_lo == -kHighsInf && du != kHighsInf {
                    Some((d, false))
                } else if diff >= -tol && d_compensates && du == kHighsInf && scaled_lo != -kHighsInf {
                    Some((c, scale > 0.))
                } else if diff <= tol && d_compensates && dl == -kHighsInf && scaled_hi != kHighsInf {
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
                for nz in self.get_column_vector(c) {
                    let positions = self.get_row_positions(nz.index() as usize);
                    let Ok(k) = positions.binary_search_by_key(&(d as HighsInt), |&p| self.a_col[p]) else {
                        continue 'candidate;
                    };
                    if (self.a_value[positions[k]] - HighsCDouble::from(scale) * nz.value()).abs() > small {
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
                // SAFETY: the LP is owned by the caller for the duration of run.
                if int_i != int_j {
                    unsafe {
                        (&mut *self.model).integrality_[c] = HighsVarType::kContinuous;
                    }
                }
                if !self.changed_col_flag[c] {
                    self.changed_col_flag[c] = true;
                    self.changed_col_indices.push(c as HighsInt);
                }
                self.presolve_clique_table.eliminate_col(c as HighsInt);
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
                // SAFETY: the removed column is no longer referenced by the matrix.
                unsafe {
                    (&mut *self.model).col_cost_[d] = 0.;
                }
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
        self.stop_rule(kPresolveRuleParallelRowsAndCols, on);
        Result::kOk
    }
}
