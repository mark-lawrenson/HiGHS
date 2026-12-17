//! Port of `highs/ipm/basiclu/lu_initialize.c`.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_internal::*;

pub fn lu_initialize(m: lu_int, istore: View<'_, lu_int>, xstore: View<'_, f64>) {
    let mut this = lu::default();

    // set constant entries
    istore.set(0, BASICLU_HASH);
    xstore.set(0, BASICLU_HASH as f64);
    xstore.set(BASICLU_DIM, m as f64);

    // set default parameters
    xstore.set(BASICLU_MEMORYL, 0.0);
    xstore.set(BASICLU_MEMORYU, 0.0);
    xstore.set(BASICLU_MEMORYW, 0.0);
    xstore.set(BASICLU_DROP_TOLERANCE, 1e-20);
    xstore.set(BASICLU_ABS_PIVOT_TOLERANCE, 1e-14);
    xstore.set(BASICLU_REL_PIVOT_TOLERANCE, 0.1);
    xstore.set(BASICLU_BIAS_NONZEROS, 1.0);
    xstore.set(BASICLU_MAXN_SEARCH_PIVOT, 3.0);
    xstore.set(BASICLU_PAD, 4.0);
    xstore.set(BASICLU_STRETCH, 0.3);
    xstore.set(BASICLU_COMPRESSION_THRESHOLD, 0.5);
    xstore.set(BASICLU_SPARSE_THRESHOLD, 0.05);
    xstore.set(BASICLU_REMOVE_COLUMNS, 0.0);
    xstore.set(BASICLU_SEARCH_ROWS, 1.0);
    xstore.set(BASICLU_TIME_START, 0.0);
    xstore.set(BASICLU_TIME_LIMIT, LU_DOUBLE_INFINITY);

    // initialize global counters
    xstore.set(BASICLU_NFACTORIZE, 0.0);
    xstore.set(BASICLU_NUPDATE_TOTAL, 0.0);
    xstore.set(BASICLU_NFORREST_TOTAL, 0.0);
    xstore.set(BASICLU_NSYMPERM_TOTAL, 0.0);
    xstore.set(BASICLU_TIME_FACTORIZE_TOTAL, 0.0);
    xstore.set(BASICLU_TIME_SOLVE_TOTAL, 0.0);
    xstore.set(BASICLU_TIME_UPDATE_TOTAL, 0.0);

    // lu_reset() and lu_save() initialize the remaining slots
    lu_load(&mut this, istore, xstore, View::Missing, View::Missing, View::Missing, View::Missing, View::Missing, View::Missing);
    lu_reset(&mut this);
    lu_save(&this, istore, xstore, BASICLU_OK);
}
