//! Port of `highs/util/HighsSolverSelect.cpp`, `highs/util/HighsSolverSelect.h`.

// Added by the api thread for HighsOptions; api-checks owns this file.
use crate::util::highs_int::HighsInt;

/// Whether LPs go through solver selection with this strategy (kSimplexOnly = 0)
pub fn use_solver_selection(strategy: HighsInt) -> bool {
    strategy > 0
}

/// Whether solver selection with this strategy may choose IPM (kDualSimplex = 4)
pub fn solver_selection_may_choose_ipm(strategy: HighsInt) -> bool {
    use_solver_selection(strategy) && strategy != 4
}
