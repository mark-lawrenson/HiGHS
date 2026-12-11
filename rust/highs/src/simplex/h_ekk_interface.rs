//! Port of `highs/simplex/HEkkInterface.cpp`.
//!
//! `debugBasisCorrect` and `debugNonbasicMove`, which the C++ defines here, are
//! with the other HEkk debug methods in `h_ekk_debug.rs`.

use crate::lp_data::highs_lp_utils::{append_cols_to_lp_vectors, append_rows_to_lp_vectors};
use crate::simplex::h_ekk::HEkk;
use crate::util::highs_int::HighsInt;

impl HEkk {
    pub fn append_cols_to_vectors(&mut self, num_new_col: HighsInt, col_cost: &[f64], col_lower: &[f64], col_upper: &[f64]) {
        append_cols_to_lp_vectors(&mut self.lp_, num_new_col, col_cost, col_lower, col_upper);
    }

    pub fn append_rows_to_vectors(&mut self, num_new_row: HighsInt, row_lower: &[f64], row_upper: &[f64]) {
        append_rows_to_lp_vectors(&mut self.lp_, num_new_row, row_lower, row_upper);
    }
}
