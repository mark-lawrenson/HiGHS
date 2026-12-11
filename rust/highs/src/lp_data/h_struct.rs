//! Port of `highs/lp_data/HStruct.h`.

use crate::util::highs_int::HighsInt;

// Declared by util so that HighsSparseMatrix compiles; api owns this file.
#[derive(Clone, Debug, Default)]
pub struct HighsScale {
    pub strategy: HighsInt,
    pub has_scaling: bool,
    pub num_col: HighsInt,
    pub num_row: HighsInt,
    pub cost: f64,
    pub col: Vec<f64>,
    pub row: Vec<f64>,
}
