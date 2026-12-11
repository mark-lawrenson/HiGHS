//! Port of `highs/mip/HighsLpAggregator.cpp`, `highs/mip/HighsLpAggregator.h`.

use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::term_is_zero;

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
pub struct HighsLpAggregator {
    // SAFETY: the C++ holds `const HighsLpRelaxation&`. The aggregator is created
    // by HighsSeparation for one separation round, during which the relaxation
    // outlives it; the separators get the same relaxation by `&mut` alongside, so
    // a reference would alias.
    lprelaxation: *const HighsLpRelaxation,

    vectorsum: HighsSparseVectorSum,
}

impl HighsLpAggregator {
    pub fn new(lprelaxation: &HighsLpRelaxation) -> HighsLpAggregator {
        let mut vectorsum = HighsSparseVectorSum::default();
        vectorsum.set_dimension(lprelaxation.get_lp_solver().get_lp().num_row_ + lprelaxation.get_lp_solver().get_lp().num_col_);
        HighsLpAggregator { lprelaxation, vectorsum }
    }

    fn lprelaxation(&self) -> &HighsLpRelaxation {
        // SAFETY: see the field.
        unsafe { &*self.lprelaxation }
    }

    /// add an LP row to the aggregation using the given weight
    pub fn add_row(&mut self, row: HighsInt, weight: f64) {
        // SAFETY: see the field.
        let lprelaxation = unsafe { &*self.lprelaxation };
        let (inds, vals) = lprelaxation.get_row(row);
        let len = inds.len();

        for i in 0..len {
            self.vectorsum.add(inds[i], weight * vals[i]);
        }

        self.vectorsum.add(lprelaxation.get_lp_solver().get_lp().num_col_ + row, -weight);
    }

    /// returns the current aggregation of LP rows. The aggregation includes slack
    /// variables so that it is always an equation with right hand side 0.
    pub fn get_current_aggregation(&mut self, inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, negate: bool) {
        // SAFETY: see the field.
        let lprelaxation = unsafe { &*self.lprelaxation };
        let mipsolver = lprelaxation.get_mip_solver();
        let droptol = mipsolver.options().small_matrix_value;
        let domain = mipsolver.mipdata().get_domain();
        let num_col = lprelaxation.num_cols();
        self.vectorsum.cleanup(|col: HighsInt, val: f64| {
            // only drop values for columns and not for slack variables of rows as
            // the former are the only ones which might be subject to numerical
            // error. The values for row slack variables are exact copies of the
            // weights used (assuming that separators only add each row once). Also
            // all the separators will only allow rows that do have meaningful
            // coefficient contributions with the used weight
            col < num_col
                && term_is_zero(
                    val,
                    domain.col_lower_[col as usize],
                    domain.col_upper_[col as usize],
                    droptol,
                )
        });

        inds.clear();
        inds.extend_from_slice(self.vectorsum.get_nonzeros());
        let len = inds.len();
        vals.resize(len, 0.0);

        if negate {
            for i in 0..len {
                vals[i] = -self.vectorsum.get_value(inds[i]);
            }
        } else {
            for i in 0..len {
                vals[i] = self.vectorsum.get_value(inds[i]);
            }
        }
    }

    /// clear the current aggregation
    pub fn clear(&mut self) {
        self.vectorsum.clear();
    }

    /// checks whether the current aggregation is empty
    pub fn is_empty(&self) -> bool {
        self.vectorsum.nonzeroinds.is_empty()
    }
}
