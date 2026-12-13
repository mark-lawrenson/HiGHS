//! Port of `highs/presolve/HPresolveImpliedInts.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use crate::lp_data::h_const::*;
use crate::util::highs_utils::fractionality;

impl HPresolve {
    pub(super) fn row_coefficients_integral(&self, row: usize, scale: f64) -> bool {
        // SAFETY: set_input retains the caller's immutable options for this solve.
        let small = unsafe { (*self.options).small_matrix_value };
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
            if self.model().row_lower_[r] == self.model().row_upper_[r] {
                dual = false;
                let scale = 1. / nz.value();
                if !self.row_coefficients_integral(r, scale) {
                    continue;
                }
                if fractionality(self.model().row_lower_[r] * scale, None) > self.primal_feastol {
                    return Err(Result::kPrimalInfeasible);
                }
                return Ok(true);
            }
        }
        if !dual {
            return Ok(false);
        }
        // SAFETY: this check runs only on integer columns of the active MIP.
        let small = unsafe { (*self.options).small_matrix_value };
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            let r = nz.index() as usize;
            let scale = 1. / nz.value();
            if !self.row_coefficients_integral(r, scale) {
                return Ok(false);
            }
            // SAFETY: only row sides change; the column iterator reads the triplets.
            let lp = unsafe { &mut *self.model };
            for dir in [1., -1.] {
                let side = if dir > 0. {
                    &mut lp.row_upper_[r]
                } else {
                    &mut lp.row_lower_[r]
                };
                if *side == dir * kHighsInf {
                    continue;
                }
                let rounded = dir * nz.value().abs() * (dir * *side * scale.abs() + self.primal_feastol).floor();
                if (*side - rounded).abs() > small {
                    *side = rounded;
                    // SAFETY: MIP data owns the implication cache until presolve returns.
                    unsafe {
                        (*self.mipsolver).mipdata_mut().implications.row_modified(nz.index());
                    }
                    self.mark_changed_row(r);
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
            if lp.row_lower_[r] == lp.row_upper_[r] {
                dual = false;
                let scale = 1. / nz.value();
                if fractionality(lp.row_lower_[r] * scale, None) <= self.primal_feastol
                    && self.row_coefficients_integral(r, scale)
                {
                    return true;
                }
            }
        }
        // SAFETY: options are fixed for the duration of presolve.
        let small = unsafe { (*self.options).small_matrix_value };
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

    pub(super) fn convert_implied_integer(&mut self, c: usize) -> Result {
        if self.col_deleted[c]
            || self.model().integrality_[c] != HighsVarType::kContinuous
            || !self.is_implied_integer(c)
        {
            return Result::kOk;
        }
        // SAFETY: the external LP's integrality vector remains allocated throughout presolve.
        unsafe {
            (&mut *self.model).integrality_[c] = HighsVarType::kImplicitInteger;
        }
        let (mut lo, mut hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
        let (lower, upper) = (self.impl_col_lower[c], self.impl_col_upper[c]);
        if lower > lo + self.primal_feastol {
            lo = lower;
        }
        if upper < hi - self.primal_feastol {
            hi = upper;
        }
        if lo > self.model().col_upper_[c] {
            checked!(self.change_col_bound(c, hi, false));
            self.change_col_bound(c, lo, true)
        } else {
            checked!(self.change_col_bound(c, lo, true));
            self.change_col_bound(c, hi, false)
        }
    }
}
