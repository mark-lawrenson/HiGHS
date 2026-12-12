//! Port of `highs/presolve/HPresolveAggregator.cpp`.
use super::h_presolve::HPresolve;
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn substitute_free_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        c: usize,
        rhs: f64,
        kind: RowType,
    ) {
        debug_assert_eq!(self.colsize[c], 1);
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
        let scale = -1.0 / self.a_value[self.colhead[c] as usize];
        self.mark_col_deleted(c);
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
