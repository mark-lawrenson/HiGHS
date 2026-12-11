//! Port of `highs/ipm/basiclu/basiclu_solve_dense.c`.

use super::basiclu::*;
use super::lu_internal::*;
use super::lu_solve_dense::lu_solve_dense;

pub fn basiclu_solve_dense(
    istore: P<lu_int>,
    xstore: P<f64>,
    Li: P<lu_int>,
    Lx: P<f64>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    Wi: P<lu_int>,
    Wx: P<f64>,
    rhs: P<f64>,
    lhs: P<f64>,
    trans: u8,
) -> lu_int {
    let mut this = lu::default();
    let mut status = lu_load(&mut this, istore, xstore, Li, Lx, Ui, Ux, Wi, Wx);
    if status != BASICLU_OK {
        return status;
    }
    if Li.is_null() || Lx.is_null() || Ui.is_null() || Ux.is_null() || Wi.is_null() || Wx.is_null() || rhs.is_null() || lhs.is_null() {
        status = BASICLU_ERROR_argument_missing;
    } else if this.nupdate < 0 {
        status = BASICLU_ERROR_invalid_call;
    } else {
        lu_solve_dense(&mut this, rhs, lhs, trans);
    }
    lu_save(&this, istore, xstore, status)
}
