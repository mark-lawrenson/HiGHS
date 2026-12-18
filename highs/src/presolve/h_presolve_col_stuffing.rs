//! Port of `highs/presolve/HPresolveColStuffing.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    pub(super) fn singleton_col_stuffing(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let lp = self.model();
        if self.col_deleted[c] || self.colsize[c] != 1 || lp.col_lower_[c] == lp.col_upper_[c] {
            return Result::kOk;
        }
        let r = self.a_row[self.colhead[c] as usize] as usize;
        if self.rowsize[r] <= 1
            || self.rowsize[r] > 1000
            || (lp.row_lower_[r] != -kHighsInf && lp.row_upper_[r] != kHighsInf)
        {
            return Result::kOk;
        }
        let (direction, rhs) = if lp.row_upper_[r] != kHighsInf {
            (1., lp.row_upper_[r])
        } else if lp.row_lower_[r] != -kHighsInf {
            (-1., lp.row_lower_[r])
        } else {
            return Result::kOk;
        };
        // C++ walks getRowVector (pre-order); the order breaks ties in the sort below.
        let row: Vec<(usize, f64)> = self.get_row_vector(r).map(|nz| (nz.index() as usize, nz.value())).collect();
        let mut candidates = Vec::with_capacity(row.len());
        let mut sums;
        let mut finite;
        let mut allow_integer = true;
        loop {
            candidates.clear();
            sums = [HighsCDouble::from(0.); 2];
            finite = [true; 2];
            let (mut min_weight, mut max_weight) = (kHighsInf, -kHighsInf);
            let mut num_integer = 0;
            for &(j, a) in &row {
                let val = direction * a;
                let mut bounds = [lp.col_lower_[j], lp.col_upper_[j]];
                if val < 0. {
                    bounds.swap(0, 1);
                }
                if self.colsize[j] == 1 && bounds[0] != bounds[1] {
                    let integer = lp.integrality_[j] == HighsVarType::kInteger;
                    if val.signum() * lp.col_cost_[j] >= 0. {
                        bounds[1] = bounds[0];
                    } else if allow_integer || !integer {
                        bounds[1] = bounds[0];
                        candidates.push((j, val));
                        num_integer += integer as usize;
                        min_weight = min_weight.min(val.abs());
                        max_weight = max_weight.max(val.abs());
                    }
                }
                for i in 0..2 {
                    finite[i] &= bounds[i].abs() != kHighsInf;
                    if finite[i] {
                        sums[i] += val * HighsCDouble::from(bounds[i]);
                    }
                }
                if !finite[0] && !finite[1] {
                    break;
                }
            }
            if finite[0] || finite[1] {
                if num_integer == 0 {
                    break;
                }
                if num_integer == candidates.len() {
                    if min_weight != max_weight {
                        return Result::kOk;
                    }
                    break;
                }
            }
            if num_integer == 0 {
                return Result::kOk;
            }
            allow_integer = false;
        }
        pdqsort_by(&mut candidates, |&(i, a), &(j, b)| {
            lp.col_cost_[i] / a < lp.col_cost_[j] / b
        });
        for (j, val) in candidates {
            let (lo, hi) = (self.model().col_lower_[j], self.model().col_upper_[j]);
            if lo == -kHighsInf || hi == kHighsInf {
                break;
            }
            let delta = val.abs() * (HighsCDouble::from(hi) - HighsCDouble::from(lo));
            let lower = if finite[1] && delta - (direction * rhs - sums[1]) <= self.primal_feastol {
                Some(val < 0.)
            } else if finite[0] && delta - (sums[0] - direction * rhs) <= self.primal_feastol {
                Some(val > 0.)
            } else {
                None
            };
            if let Some(lower) = lower {
                // Clique propagation would invalidate the remaining candidates and activity bounds.
                self.eliminate_clique_col(j as HighsInt);
                let result = self.fix_col_to_bound(stack, j, lower);
                if result != Result::kOk {
                    return result;
                }
            }
            for i in 0..2 {
                if finite[i] {
                    sums[i] += delta;
                }
            }
        }
        Result::kOk
    }
}
