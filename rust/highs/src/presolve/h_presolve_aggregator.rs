//! Port of `highs/presolve/HPresolveAggregator.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn implied_bounds(&self, stack: &HighsPostsolveStack, c: usize) -> (f64, f64) {
        let (mut lower, mut upper) = (-kHighsInf, kHighsInf);
        let mut pos = self.colhead[c];
        while pos != -1 {
            let p = pos as usize;
            if !stack.is_cut_row(self.a_row[p]) {
                let (lo, hi) = self.col_bounds_from_row(p);
                if lo > lower + 1000. * self.primal_feastol {
                    lower = lo;
                }
                if hi < upper - 1000. * self.primal_feastol {
                    upper = hi;
                }
            }
            pos = self.a_next[p];
        }
        (lower, upper)
    }

    pub(super) fn aggregation_side(&self, r: usize, c: usize, (lower, upper): (f64, f64)) -> Option<RowType> {
        let lp = self.model();
        if lower < lp.col_lower_[c] - self.primal_feastol || upper > lp.col_upper_[c] + self.primal_feastol {
            return None;
        }
        let (lo, hi) = (lp.row_lower_[r], lp.row_upper_[r]);
        if lo == hi {
            return Some(RowType::kEq);
        }
        // Original row dual bounds are zero or infinite. A residual side is
        // finite precisely when all its infinite contributions are at the pivot.
        let margin = if self.colsize[c] == 1 {
            -self.primal_feastol
        } else {
            self.primal_feastol
        };
        let mut lower_finite = lp.col_upper_[c] == kHighsInf || upper < lp.col_upper_[c] - margin;
        let mut upper_finite = lp.col_lower_[c] == -kHighsInf || lower > lp.col_lower_[c] + margin;
        let mut pivot = 0.0;
        for nz in self.get_column_vector(c) {
            let i = nz.index() as usize;
            if i == r {
                pivot = nz.value();
                continue;
            }
            lower_finite &= if nz.value() > 0. {
                lp.row_upper_[i] == kHighsInf
            } else {
                lp.row_lower_[i] == -kHighsInf
            };
            upper_finite &= if nz.value() > 0. {
                lp.row_lower_[i] == -kHighsInf
            } else {
                lp.row_upper_[i] == kHighsInf
            };
            if !lower_finite && !upper_finite {
                return None;
            }
        }
        if pivot == 0. {
            return None;
        }
        let dual = (HighsCDouble::from(lp.col_cost_[c]) / pivot).to_f64();
        if pivot < 0. {
            std::mem::swap(&mut lower_finite, &mut upper_finite);
        }
        // SAFETY: set_input retains options for this solve.
        let tol = unsafe { (*self.options).dual_feasibility_tolerance };
        if dual.abs() * kHighsTiny > tol {
            None
        } else if lower_finite && hi != kHighsInf && dual <= tol {
            Some(RowType::kLeq)
        } else if upper_finite && lo != -kHighsInf && dual >= -tol {
            Some(RowType::kGeq)
        } else {
            None
        }
    }

    pub(super) fn aggregator(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleAggregator);
        // SAFETY: options are immutable throughout presolve.
        let options = unsafe { &*self.options };
        let mut opportunities = Vec::new();
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] {
                continue;
            }
            let bounds = self.implied_bounds(stack, c);
            for nz in self.get_column_vector(c) {
                let r = nz.index() as usize;
                if self.aggregation_side(r, c, bounds).is_some() {
                    opportunities.push((r, c));
                }
            }
        }
        let key = |&(r, c): &(usize, usize)| {
            let len = self.rowsize[r].min(self.colsize[c]);
            (
                len != 2,
                self.rowsize[r] as i64 * self.colsize[c] as i64,
                len,
                HighsHashHelpers::hash(&(r as u32, c as u32)),
                r,
                c,
            )
        };
        pdqsort_by(&mut opportunities, |a, b| key(a) < key(b));
        let mut failures = 0;
        for (r, c) in opportunities {
            if self.row_deleted[r] || self.col_deleted[c] {
                continue;
            }
            let Some(kind) = self.aggregation_side(r, c, self.implied_bounds(stack, c)) else {
                continue;
            };
            let positions = self.get_row_positions(r);
            let Some(&pivot) = positions.iter().find(|&&p| self.a_col[p] as usize == c) else {
                continue;
            };
            if self.model().integrality_[c] == HighsVarType::kInteger {
                match self.is_implied_integral(c) {
                    Err(status) => return status,
                    Ok(false) => continue,
                    Ok(true) => (),
                }
            }
            if self.rowsize[r] != 2 && self.colsize[c] != 2 {
                let row_max = positions.iter().fold(0.0_f64, |m, &p| m.max(self.a_value[p].abs()));
                let col_max = self.get_column_vector(c).fold(0.0_f64, |m, nz| m.max(nz.value().abs()));
                if self.a_value[pivot].abs() < row_max.min(col_max) * options.presolve_pivot_threshold {
                    continue;
                }
                let mut fill = 1 - self.rowsize[r] - self.colsize[c];
                for nz in self.get_column_vector(c) {
                    if nz.index() as usize == r {
                        continue;
                    }
                    let other = self.get_row_positions(nz.index() as usize);
                    for &p in &positions {
                        if other.binary_search_by_key(&self.a_col[p], |&q| self.a_col[q]).is_err() {
                            fill += 1;
                        }
                    }
                    if fill > options.presolve_substitution_maxfillin {
                        break;
                    }
                }
                if fill > options.presolve_substitution_maxfillin {
                    failures += 1;
                    if failures == 3 {
                        break;
                    }
                    continue;
                }
                failures = 0;
            }
            self.substitute_free_col(stack, r, c, kind);
            let result = self.remove_row_singletons(stack);
            if result != Result::kOk {
                return result;
            }
            let result = self.check_limits(stack);
            if result != Result::kOk {
                return result;
            }
        }
        self.stop_rule(kPresolveRuleAggregator, on);
        Result::kOk
    }

    pub(super) fn substitute_free_col(&mut self, stack: &mut HighsPostsolveStack, r: usize, c: usize, kind: RowType) {
        // The integrality check may have rounded the selected side.
        let rhs = if kind == RowType::kLeq {
            self.model().row_upper_[r]
        } else {
            self.model().row_lower_[r]
        };
        let positions = self.get_row_positions(r);
        let cost = self.model().col_cost_[c];
        stack.free_col_substitution(
            r as HighsInt,
            c as HighsInt,
            rhs,
            cost,
            kind,
            positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
            self.get_column_vector(c).map(|v| (v.index(), v.value())),
        );
        let pivot = *positions.iter().find(|&&p| self.a_col[p] as usize == c).unwrap();
        let scale = -1.0 / self.a_value[pivot];
        self.mark_col_deleted(c);
        let mut pos = self.colhead[c];
        while pos != -1 {
            let p = pos as usize;
            pos = self.a_next[p];
            if p == pivot {
                continue;
            }
            let row = self.a_row[p];
            let i = row as usize;
            let factor = self.a_value[p] * scale;
            let eq = self.equations.remove(&(self.rowsize[i], i));
            self.unlink(p);
            let shift = HighsCDouble::from(factor) * rhs;
            // SAFETY: only the external LP's sides change before updating the triplets.
            let lp = unsafe { &mut *self.model };
            if lp.row_lower_[i] != -kHighsInf {
                lp.row_lower_[i] = (lp.row_lower_[i] + shift).to_f64();
            }
            if lp.row_upper_[i] != kHighsInf {
                lp.row_upper_[i] = (lp.row_upper_[i] + shift).to_f64();
            }
            for &q in &positions {
                if q != pivot {
                    self.add_to_matrix(row, self.a_col[q], factor * self.a_value[q]);
                }
            }
            if eq {
                self.equations.insert((self.rowsize[i], i));
            }
        }
        if cost != 0.0 {
            let objscale = HighsCDouble::from(cost) * scale;
            // SAFETY: set_input keeps the LP and options live during presolve.
            let (lp, small) = unsafe { (&mut *self.model, (*self.options).small_matrix_value) };
            lp.offset_ = (lp.offset_ - objscale * rhs).to_f64();
            for p in positions {
                let price = &mut lp.col_cost_[self.a_col[p] as usize];
                *price = (*price + objscale * self.a_value[p]).to_f64();
                if price.abs() <= small {
                    *price = 0.0;
                }
            }
            lp.col_cost_[c] = 0.0;
        }
        self.remove_row(r);
    }
}
