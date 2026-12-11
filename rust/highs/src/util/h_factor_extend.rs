//! Port of `highs/util/HFactorExtend.cpp`.
use crate::util::h_factor::HFactor;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

impl HFactor {
    /// Updates instance with respect to new columns in the constraint
    /// matrix (assuming columns are nonbasic)
    pub fn add_cols(&mut self, num_new_col: HighsInt) {
        self.invalid_a_matrix_action();
        self.num_col += num_new_col;
    }

    /// Updates instance with respect to nonbasic columns in the constraint
    /// matrix being deleted
    pub fn delete_nonbasic_cols(&mut self, num_deleted_col: HighsInt) {
        self.invalid_a_matrix_action();
        self.num_col -= num_deleted_col;
    }

    /// Updates instance with respect to new rows in the constraint matrix
    /// (assuming slacks are basic)
    pub fn add_rows(&mut self, ar_matrix: &HighsSparseMatrix) {
        todo!()
    }
}
