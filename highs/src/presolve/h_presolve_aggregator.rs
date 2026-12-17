//! Port of `highs/presolve/HPresolveAggregator.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_matrix_slice::PreOrderCursor;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    /// `setupSubstitutionOpportunities()`.
    pub(super) fn setup_substitution_opportunities(&mut self) {
        for r in 0..self.model().num_row_ as usize {
            let row = r as HighsInt;
            if !self.is_dual_implied_free(row) {
                continue;
            }
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                if self.is_implied_free(self.a_col[p]) {
                    self.substitution_opportunities.push((row, self.a_col[p]));
                }
            }
        }
    }

    /// `getMaxAbsRowVal(row)`.
    fn get_max_abs_row_val(&self, r: usize) -> f64 {
        let mut max_val = 0.0f64;
        for nz in self.get_row_vector(r) {
            let v = nz.value().abs();
            // std::max(std::abs(nz.value()), maxVal)
            if v < max_val {
            } else {
                max_val = v;
            }
        }
        max_val
    }

    /// `getMaxAbsColVal(col)`.
    fn get_max_abs_col_val(&self, c: usize) -> f64 {
        let mut max_val = 0.0f64;
        for nz in self.get_column_vector(c) {
            let v = nz.value().abs();
            if v < max_val {
            } else {
                max_val = v;
            }
        }
        max_val
    }

    /// `countFillin(row)` for the stored row `positions`.
    fn count_fillin(&mut self, r: usize, positions: &[usize]) -> HighsInt {
        let mut fillin = 0;
        for &p in positions {
            if self.find_nonzero(r, self.a_col[p]).is_none() {
                fillin += 1;
            }
        }
        fillin
    }

    pub(super) fn aggregator(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleAggregator as HighsInt);
        let options = self.options;
        let mut opps = std::mem::take(&mut self.substitution_opportunities);
        opps.retain(|&(row, col)| {
            !(self.row_deleted[row as usize]
                || self.col_deleted[col as usize]
                || !self.is_implied_free(col)
                || !self.is_dual_implied_free(row))
        });
        let less = |nz1: &(HighsInt, HighsInt), nz2: &(HighsInt, HighsInt)| -> bool {
            let (r1, c1) = (nz1.0 as usize, nz1.1 as usize);
            let (r2, c2) = (nz2.0 as usize, nz2.1 as usize);
            let min_len1 = self.rowsize[r1].min(self.colsize[c1]);
            let min_len2 = self.rowsize[r2].min(self.colsize[c2]);
            if min_len1 == 2 && min_len2 != 2 {
                return true;
            }
            if min_len2 == 2 && min_len1 != 2 {
                return false;
            }
            let size_prod1 = self.rowsize[r1] as i64 * self.colsize[c1] as i64;
            let size_prod2 = self.rowsize[r2] as i64 * self.colsize[c2] as i64;
            if size_prod1 < size_prod2 {
                return true;
            }
            if size_prod2 < size_prod1 {
                return false;
            }
            if min_len1 < min_len2 {
                return true;
            }
            if min_len2 < min_len1 {
                return false;
            }
            (HighsHashHelpers::hash(&(nz1.0 as u32, nz1.1 as u32)), nz1.0, nz1.1)
                < (HighsHashHelpers::hash(&(nz2.0 as u32, nz2.1 as u32)), nz2.0, nz2.1)
        };
        pdqsort_by(&mut opps, less);
        self.substitution_opportunities = opps;

        let mut nfail = 0;
        let mut i = 0;
        while i < self.substitution_opportunities.len() {
            let (row, col) = self.substitution_opportunities[i];
            i += 1;
            let (r, c) = (row as usize, col as usize);
            if self.row_deleted[r] || self.col_deleted[c] || !self.is_implied_free(col) || !self.is_dual_implied_free(row) {
                self.substitution_opportunities[i - 1].0 = -1;
                continue;
            }
            let Some(nz_pos) = self.find_nonzero(r, col) else {
                self.substitution_opportunities[i - 1].0 = -1;
                continue;
            };
            if self.model().integrality_[c] == HighsVarType::kInteger {
                match self.is_implied_integral(c) {
                    Err(status) => return status,
                    Ok(false) => continue,
                    Ok(true) => (),
                }
            }
            // in the case where the row has length two or the column has
            // length two we always do the substitution
            if self.rowsize[r] == 2 || self.colsize[c] == 2 {
                self.substitute_free_col(stack, r, c, true);
                self.substitution_opportunities[i - 1].0 = -1;
                checked!(self.remove_row_singletons(stack));
                checked!(self.check_limits(stack));
                continue;
            }
            let mut max_val = if self.rowsize[r] < self.colsize[c] {
                self.get_max_abs_row_val(r)
            } else {
                self.get_max_abs_col_val(c)
            };
            if self.a_value[nz_pos].abs() < max_val * options.presolve_pivot_threshold {
                max_val = if self.rowsize[r] < self.colsize[c] {
                    self.get_max_abs_col_val(c)
                } else {
                    self.get_max_abs_row_val(r)
                };
                if self.a_value[nz_pos].abs() < max_val * options.presolve_pivot_threshold {
                    self.substitution_opportunities[i - 1].0 = -1;
                    continue;
                }
            }
            let positions = self.get_row_positions(r);
            let mut fillin = -(self.rowsize[r] + self.colsize[c] - 1);
            let rows: Vec<HighsInt> = self.get_column_vector(c).map(|nz| nz.index()).collect();
            for other in rows {
                if other == row {
                    continue;
                }
                fillin += self.count_fillin(other as usize, &positions);
                if fillin > options.presolve_substitution_maxfillin {
                    break;
                }
            }
            if fillin > options.presolve_substitution_maxfillin {
                nfail += 1;
                // if the fill in is too much for multiple tries, then we stop
                if nfail == 3 {
                    break;
                }
                continue;
            }
            nfail = 0;
            self.substitute_free_col(stack, r, c, true);
            self.substitution_opportunities[i - 1].0 = -1;
            checked!(self.remove_row_singletons(stack));
            checked!(self.check_limits(stack));
        }
        self.substitution_opportunities.retain(|p| p.0 != -1);
        self.stop_rule(kPresolveRuleAggregator as HighsInt, on);
        Result::kOk
    }

    /// `substituteFreeCol(row, col, relaxRowDualBounds)` with the
    /// `substitute(row, col, rhs)` it calls.
    pub(super) fn substitute_free_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        c: usize,
        relax_row_dual_bounds: bool,
    ) {
        let (row, col) = (r as HighsInt, c as HighsInt);
        let positions = self.get_row_positions(r);
        let (rhs, row_type) = self.dual_implied_free_get_rhs_and_row_type(row, relax_row_dual_bounds);
        let cost = self.model().col_cost_[c];
        stack.free_col_substitution(
            row,
            col,
            rhs,
            cost,
            row_type,
            positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
            self.get_column_vector(c).map(|v| (v.index(), v.value())),
        );
        // substitute(row, col, rhs)
        let pos = self.find_nonzero(r, col).unwrap();
        let substrowscale = -1.0 / self.a_value[pos];
        self.mark_row_deleted(r);
        self.mark_col_deleted(c);
        let mut coliter = self.colhead[c];
        while coliter != -1 {
            let colpos = coliter as usize;
            let colrow = self.a_row[colpos];
            let colval = self.a_value[colpos];
            coliter = self.a_next[colpos];
            if colrow == row {
                continue;
            }
            let i = colrow as usize;
            let old_size = self.rowsize[i];
            self.unlink(colpos);
            let scale = colval * substrowscale;
            self.add_to_row_lower(i, HighsCDouble::from(scale) * rhs);
            self.add_to_row_upper(i, HighsCDouble::from(scale) * rhs);
            for &q in &positions {
                if self.a_col[q] != col {
                    self.add_to_matrix(colrow, self.a_col[q], scale * self.a_value[q]);
                }
            }
            // reinsertEquation
            self.reinsert_equation(i, old_size);
        }
        if self.model().col_cost_[c] != 0.0 {
            let objscale = HighsCDouble::from(self.model().col_cost_[c]) * substrowscale;
            let small = self.options.small_matrix_value;
            let lp = self.input.model_mut();
            lp.offset_ = (lp.offset_ - objscale * rhs).to_f64();
            for &p in &positions {
                let price = &mut lp.col_cost_[self.a_col[p] as usize];
                *price = (*price + objscale * self.a_value[p]).to_f64();
                if price.abs() <= small {
                    *price = 0.0;
                }
            }
            lp.col_cost_[c] = 0.0;
        }
        // finally remove the entries of the row that was used for substitution
        for p in positions {
            self.unlink(p);
        }
    }
}
