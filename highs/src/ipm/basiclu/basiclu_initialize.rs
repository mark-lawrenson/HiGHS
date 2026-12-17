//! Port of `highs/ipm/basiclu/basiclu_initialize.c`.

use super::basiclu::*;
use super::lu_initialize::lu_initialize;

pub fn basiclu_initialize(m: lu_int, istore: View<'_, lu_int>, xstore: View<'_, f64>) -> lu_int {
    if istore.is_missing() || xstore.is_missing() {
        return BASICLU_ERROR_argument_missing;
    }
    if m <= 0 {
        return BASICLU_ERROR_invalid_argument;
    }
    lu_initialize(m, istore, xstore);
    BASICLU_OK
}
