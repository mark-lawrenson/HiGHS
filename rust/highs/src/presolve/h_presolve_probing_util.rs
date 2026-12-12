//! Port of `highs/presolve/HPresolveProbingUtil.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

impl HPresolve {
    pub fn normalise_clique_rows(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        // SAFETY: options are held by the MIP solver throughout probing.
        let small = unsafe { (*self.options).small_matrix_value };
        let mut coefs = Vec::new();
        let mut perm = Vec::new();
        'rows: for r in 0..self.rowsize.len() {
            if self.row_deleted[r] || self.rowsize[r] <= 1 {
                continue;
            }
            let row = r as HighsInt;
            let lp = self.model();
            let mut lhs = lp.row_lower_[r];
            let mut rhs = lp.row_upper_[r];
            if self.implied_row_bounds.get_sum_lower(row, 0.) >= lhs - self.primal_feastol {
                lhs = -kHighsInf;
            }
            if self.implied_row_bounds.get_sum_upper(row, 0.) <= rhs + self.primal_feastol {
                rhs = kHighsInf;
            }
            if lhs == -kHighsInf && rhs == kHighsInf {
                continue;
            }
            let positions = self.get_row_positions(r);
            coefs.clear();
            let (mut min, mut max) = (kHighsInf, -kHighsInf);
            let mut complements = 0;
            for &p in &positions {
                let c = self.a_col[p] as usize;
                if lp.integrality_[c] != HighsVarType::kInteger || lp.col_lower_[c] != 0. || lp.col_upper_[c] != 1. {
                    continue 'rows;
                }
                let v = self.a_value[p];
                min = min.min(v.abs());
                max = max.max(v.abs());
                coefs.push(v);
                if v < 0. {
                    complements += 1;
                }
            }
            if min == 1. && max == 1. && lp.row_upper_[r] == 1. - complements as f64 {
                continue;
            }
            if HighsCDouble::from(max) / HighsCDouble::from(min) > 1e5 {
                continue;
            }
            let mut scale = HighsIntegers::integral_scale(&coefs, small, small);
            if scale == 0. || scale > 1e3 {
                continue;
            }
            if rhs == kHighsInf {
                scale = -scale;
                std::mem::swap(&mut lhs, &mut rhs);
            }
            let mut update = HighsCDouble::from(0.);
            for coef in &mut coefs {
                *coef *= scale;
                if *coef < 0. {
                    update += HighsCDouble::from(*coef);
                }
            }
            if lhs.is_finite() {
                lhs = (lhs * scale - update - self.primal_feastol).ceil().to_f64();
            } else {
                lhs = -kHighsInf;
            }
            rhs = (rhs * scale - update + self.primal_feastol).floor().to_f64();
            let equation = lhs == rhs;
            if lhs > -kHighsInf && !equation {
                continue;
            }
            perm.clear();
            perm.extend(0..positions.len());
            pdqsort_by(&mut perm, |&a, &b| coefs[a].abs() > coefs[b].abs());
            let mut start = 0;
            for &j in &perm {
                if coefs[j].abs() <= rhs + self.primal_feastol {
                    break;
                }
                let result = self.fix_col_to_bound(stack, self.a_col[positions[j]] as usize, coefs[j] > 0.);
                if result != Result::kOk {
                    return result;
                }
                start += 1;
            }
            let n = perm.len();
            if n - start < 2 || coefs[perm[n - 2]].abs() + coefs[perm[n - 1]].abs() <= rhs + self.primal_feastol {
                continue;
            }
            if equation && (coefs[perm[start]].abs() != coefs[perm[n - 1]].abs() || coefs[perm[start]].abs() != rhs) {
                continue;
            }
            self.scale_stored_row(r, self.get_row_positions(r), scale, true);
            complements = 0;
            for &j in &perm[start..] {
                let p = positions[j];
                let delta = coefs[j].signum() - self.a_value[p];
                if delta != 0. {
                    self.add_to_matrix(row, self.a_col[p], delta);
                }
                if coefs[j] < 0. {
                    complements += 1;
                }
            }
            // SAFETY: the solver owns the model and no row sides are borrowed here.
            let lp = unsafe { &mut *self.model };
            lp.row_upper_[r] = 1. - complements as f64;
            if equation {
                lp.row_lower_[r] = lp.row_upper_[r];
            }
        }
        Result::kOk
    }
}
