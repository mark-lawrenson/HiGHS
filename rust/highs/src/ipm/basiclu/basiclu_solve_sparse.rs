//! Port of `highs/ipm/basiclu/basiclu_solve_sparse.c`.

use super::basiclu::*;
use super::lu_internal::*;
use super::lu_solve_sparse::lu_solve_sparse;

pub fn basiclu_solve_sparse(
    istore: P<lu_int>,
    xstore: P<f64>,
    Li: P<lu_int>,
    Lx: P<f64>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    Wi: P<lu_int>,
    Wx: P<f64>,
    nzrhs: lu_int,
    irhs: P<lu_int>,
    xrhs: P<f64>,
    p_nzlhs: Option<&mut lu_int>,
    ilhs: P<lu_int>,
    lhs: P<f64>,
    trans: u8,
) -> lu_int {
    let mut this = lu::default();
    let mut status = lu_load(&mut this, istore, xstore, Li, Lx, Ui, Ux, Wi, Wx);
    if status != BASICLU_OK {
        return status;
    }
    if Li.is_null()
        || Lx.is_null()
        || Ui.is_null()
        || Ux.is_null()
        || Wi.is_null()
        || Wx.is_null()
        || irhs.is_null()
        || xrhs.is_null()
        || p_nzlhs.is_none()
        || ilhs.is_null()
        || lhs.is_null()
    {
        status = BASICLU_ERROR_argument_missing;
    } else if this.nupdate < 0 {
        status = BASICLU_ERROR_invalid_call;
    } else {
        let mut ok = nzrhs >= 0 && nzrhs <= this.m;
        let mut n = 0;
        while n < nzrhs && ok {
            ok = ok && irhs[n] >= 0 && irhs[n] < this.m;
            n += 1;
        }
        if !ok {
            status = BASICLU_ERROR_invalid_argument;
        }
    }
    if status == BASICLU_OK {
        lu_solve_sparse(&mut this, nzrhs, irhs, xrhs, p_nzlhs.unwrap(), ilhs, lhs, trans);
    }
    lu_save(&this, istore, xstore, status)
}
