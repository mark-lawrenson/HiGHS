//! Port of `highs/ipm/basiclu/basiclu_update.c`.

use super::basiclu::*;
use super::lu_internal::*;
use super::lu_update::lu_update;

pub fn basiclu_update(
    istore: View<'_, lu_int>,
    xstore: View<'_, f64>,
    Li: View<'_, lu_int>,
    Lx: View<'_, f64>,
    Ui: View<'_, lu_int>,
    Ux: View<'_, f64>,
    Wi: View<'_, lu_int>,
    Wx: View<'_, f64>,
    xtbl: f64,
) -> lu_int {
    let mut this = lu::default();
    let mut status = lu_load(&mut this, istore, xstore, Li, Lx, Ui, Ux, Wi, Wx);
    if status != BASICLU_OK {
        return status;
    }
    if Li.is_missing() || Lx.is_missing() || Ui.is_missing() || Ux.is_missing() || Wi.is_missing() || Wx.is_missing() {
        status = BASICLU_ERROR_argument_missing;
    } else if this.nupdate < 0 || this.ftran_for_update < 0 || this.btran_for_update < 0 {
        status = BASICLU_ERROR_invalid_call;
    } else {
        status = lu_update(&mut this, xtbl);
    }
    lu_save(&this, istore, xstore, status)
}
