//! Port of `highs/mip/HighsLpAggregator.cpp`, `highs/mip/HighsLpAggregator.h`.
#![forbid(unsafe_code)]

use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_separator::CutView;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::term_is_zero;

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
pub struct HighsLpAggregator {
    vectorsum: HighsSparseVectorSum,
}

impl HighsLpAggregator {
    pub fn new(lprelaxation: &HighsLpRelaxation) -> HighsLpAggregator {
        let mut vectorsum = HighsSparseVectorSum::default();
        vectorsum.set_dimension(lprelaxation.get_lp_solver().get_lp().num_row_ + lprelaxation.get_lp_solver().get_lp().num_col_);
        HighsLpAggregator { vectorsum }
    }

    /// add an LP row to the aggregation using the given weight
    pub(super) fn add_row(
        &mut self, mipsolver: CutView<'_>, local: &HighsCutPool, lprelaxation: &HighsLpRelaxation, row: HighsInt, weight: f64,
    ) {
        let (inds, vals) = lprelaxation.get_row(mipsolver, local, row);
        let len = inds.len();

        // Record first touches in row order without branching on each column.
        // Leave one scratch slot even when every index is already in the sum.
        let vectorsum = &mut self.vectorsum;
        let nz = &mut vectorsum.nonzeroinds;
        let mut count = nz.len();
        nz.resize((count + len).min(vectorsum.values.len() + 1), 0);
        for i in 0..len {
            let col = inds[i];
            let sum = &mut vectorsum.values[col as usize];
            nz[count] = col;
            count += (*sum == 0.0) as usize;
            // An untouched sum has both parts zero, so adding the first term is
            // equivalent to assigning it.
            *sum += weight * vals[i];
            // Keep cancellations marked, as in HighsSparseVectorSum::add.
            if *sum == 0.0 {
                *sum = HighsCDouble::new(f64::MIN_POSITIVE);
            }
        }
        nz.truncate(count);

        self.vectorsum.add(lprelaxation.get_lp_solver().get_lp().num_col_ + row, -weight);
    }

    /// returns the current aggregation of LP rows. The aggregation includes slack
    /// variables so that it is always an equation with right hand side 0.
    pub(super) fn get_current_aggregation(
        &mut self, mipsolver: CutView<'_>, global: &HighsDomain, lprelaxation: &HighsLpRelaxation, inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, negate: bool,
    ) {
        let droptol = mipsolver.options().small_matrix_value;
        let domain = mipsolver.master_domain(global);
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
