//! Port of `highs/lp_data/HConst.h`.

// Declared by util so that HighsSparseMatrix compiles; api owns this file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MatrixFormat {
    #[default]
    kColwise = 1,
    kRowwise,
    kRowwisePartitioned,
}
