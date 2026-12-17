//! Port of `highs/presolve/HPresolveImpliedInts.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use crate::lp_data::h_const::*;
use crate::util::highs_utils::fractionality;

impl HPresolve<'_> {
    pub(super) fn row_coefficients_integral(&self, row: usize, scale: f64) -> bool {
        let small = self.options.small_matrix_value;
        self.get_row_positions(row)
            .iter()
            .all(|&p| fractionality(self.a_value[p] * scale, None) <= small)
    }

    pub(super) fn is_implied_integral(&mut self, c: usize) -> std::result::Result<bool, Result> {
        let mut dual = true;
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            if self.rowsize[r] < 2
                || self
                    .get_row_positions(r)
                    .iter()
                    .any(|&p| self.model().integrality_[self.a_col[p] as usize] != HighsVarType::kInteger)
            {
                dual = false;
                continue;
            }
            let (row_lower, row_upper) = self.implied_row_sides(nz.index());
            if row_upper == row_lower {
                dual = false;
                let scale = 1. / nz.value();
                if !self.row_coefficients_integral(r, scale) {
                    continue;
                }
                if fractionality(row_lower * scale, None) > self.primal_feastol {
                    return Err(Result::kPrimalInfeasible);
                }
                return Ok(true);
            }
        }
        if !dual {
            return Ok(false);
        }
        let small = self.options.small_matrix_value;
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            let r = nz.index() as usize;
            let scale = 1. / nz.value();
            if !self.row_coefficients_integral(r, scale) {
                return Ok(false);
            }
            let upper = self.model().row_upper_[r];
            if upper != kHighsInf {
                // right-hand side: scale, round down and unscale again
                let r_upper = nz.value().abs() * (upper * scale.abs() + self.primal_feastol).floor();
                if (upper - r_upper).abs() > small {
                    self.change_row_upper(r, r_upper, false);
                }
            }
            let lower = self.model().row_lower_[r];
            if lower != -kHighsInf {
                // left-hand side: scale, round up and unscale again
                let r_lower = nz.value().abs() * (lower * scale.abs() - self.primal_feastol).ceil();
                if (lower - r_lower).abs() > small {
                    self.change_row_lower(r, r_lower, false);
                }
            }
        }
        Ok(true)
    }

    fn is_implied_integer(&self, c: usize) -> bool {
        let lp = self.model();
        let mut dual = true;
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            if self.rowsize[r] < 2
                || self.get_row_positions(r).iter().any(|&p| {
                    let j = self.a_col[p] as usize;
                    j != c && lp.integrality_[j] == HighsVarType::kContinuous
                })
            {
                dual = false;
                continue;
            }
            let (row_lower, row_upper) = self.implied_row_sides(nz.index());
            if row_upper == row_lower {
                dual = false;
                let scale = 1. / nz.value();
                if fractionality(row_lower * scale, None) <= self.primal_feastol
                    && self.row_coefficients_integral(r, scale)
                {
                    return true;
                }
            }
        }
        let small = self.options.small_matrix_value;
        if !dual
            || (lp.col_lower_[c] != -kHighsInf && fractionality(lp.col_lower_[c], None) > small)
            || (lp.col_upper_[c] != kHighsInf && fractionality(lp.col_upper_[c], None) > small)
        {
            return false;
        }
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            let scale = 1. / nz.value();
            if (lp.row_upper_[r] != kHighsInf && fractionality(lp.row_upper_[r] * scale, None) > self.primal_feastol)
                || (lp.row_lower_[r] != -kHighsInf
                    && fractionality(lp.row_lower_[r] * scale, None) > self.primal_feastol)
                || !self.row_coefficients_integral(r, scale)
            {
                return false;
            }
        }
        true
    }

    /// The row sides `(rowLower, rowUpper)` with an implied equation
    /// applied, as `isImpliedIntegral` and `isImpliedInteger` compute them.
    fn implied_row_sides(&self, row: crate::util::highs_int::HighsInt) -> (f64, f64) {
        let r = row as usize;
        let lp = self.model();
        let row_lower = if self.is_implied_equation_at_upper(row) { lp.row_upper_[r] } else { lp.row_lower_[r] };
        let row_upper = if self.is_implied_equation_at_lower(row) { lp.row_lower_[r] } else { lp.row_upper_[r] };
        (row_lower, row_upper)
    }

    pub(super) fn convert_implied_integer(&mut self, c: usize) -> Result {
        self.convert_implied_integer_checked(c, false)
    }

    /// `convertImpliedInteger(col, row, skipInputChecks)`.
    pub(super) fn convert_implied_integer_checked(&mut self, c: usize, skip_input_checks: bool) -> Result {
        if self.col_deleted[c] {
            return Result::kOk;
        }
        if !skip_input_checks
            && (self.model().integrality_[c] != HighsVarType::kContinuous || !self.is_implied_integer(c))
        {
            return Result::kOk;
        }
        self.input.model_mut().integrality_[c] = HighsVarType::kImplicitInteger;
        let (mut lo, mut hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
        let (lower, upper) = (self.impl_col_lower[c], self.impl_col_upper[c]);
        if lower > lo + self.primal_feastol {
            lo = lower;
        }
        if upper < hi - self.primal_feastol {
            hi = upper;
        }
        self.change_col_bounds(c, lo, hi)
    }
}
