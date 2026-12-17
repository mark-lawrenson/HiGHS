//! Port of `highs/ipm/basiclu/basiclu_solve_for_update.c`.

use super::basiclu::*;
use super::lu_internal::*;
use super::lu_solve_for_update::lu_solve_for_update;

pub fn basiclu_solve_for_update(
    istore: View<'_, lu_int>,
    xstore: View<'_, f64>,
    Li: View<'_, lu_int>,
    Lx: View<'_, f64>,
    Ui: View<'_, lu_int>,
    Ux: View<'_, f64>,
    Wi: View<'_, lu_int>,
    Wx: View<'_, f64>,
    nzrhs: lu_int,
    irhs: View<'_, lu_int>,
    xrhs: View<'_, f64>,
    p_nzlhs: Option<&mut lu_int>,
    ilhs: View<'_, lu_int>,
    lhs: View<'_, f64>,
    trans: u8,
) -> lu_int {
    let mut this = lu::default();
    let mut status = lu_load(&mut this, istore, xstore, Li, Lx, Ui, Ux, Wi, Wx);
    if status != BASICLU_OK {
        return status;
    }
    let is_trans = trans == b't' || trans == b'T';
    if Li.is_missing() || Lx.is_missing() || Ui.is_missing() || Ux.is_missing() || Wi.is_missing() || Wx.is_missing() || irhs.is_missing() {
        status = BASICLU_ERROR_argument_missing;
    } else if !is_trans && xrhs.is_missing() {
        status = BASICLU_ERROR_argument_missing;
    } else if this.nupdate < 0 {
        status = BASICLU_ERROR_invalid_call;
    } else if this.nforrest == this.m {
        status = BASICLU_ERROR_maximum_updates;
    } else {
        let ok;
        if is_trans {
            ok = irhs.get(0) >= 0 && irhs.get(0) < this.m;
        } else {
            let mut o = nzrhs >= 0 && nzrhs <= this.m;
            let mut n = 0;
            while n < nzrhs && o {
                o = o && irhs.get(n) >= 0 && irhs.get(n) < this.m;
                n += 1;
            }
            ok = o;
        }
        if !ok {
            status = BASICLU_ERROR_invalid_argument;
        }
    }
    if status == BASICLU_OK {
        status = lu_solve_for_update(&mut this, nzrhs, irhs, xrhs, p_nzlhs, ilhs, lhs, trans);
    }
    lu_save(&this, istore, xstore, status)
}
