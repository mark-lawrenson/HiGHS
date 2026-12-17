//! Port of `highs/ipm/basiclu/basiclu_get_factors.c`.

use super::basiclu::*;
use super::lu_internal::*;

pub fn basiclu_get_factors(
    istore: View<'_, lu_int>,
    xstore: View<'_, f64>,
    Li: View<'_, lu_int>,
    Lx: View<'_, f64>,
    Ui: View<'_, lu_int>,
    Ux: View<'_, f64>,
    Wi: View<'_, lu_int>,
    Wx: View<'_, f64>,
    rowperm: View<'_, lu_int>,
    colperm: View<'_, lu_int>,
    Lcolptr: View<'_, lu_int>,
    Lrowidx: View<'_, lu_int>,
    Lvalue_: View<'_, f64>,
    Ucolptr: View<'_, lu_int>,
    Urowidx: View<'_, lu_int>,
    Uvalue_: View<'_, f64>,
) -> lu_int {
    let mut this = lu::default();
    let mut status = lu_load(&mut this, istore, xstore, Li, Lx, Ui, Ux, Wi, Wx);
    if status != BASICLU_OK {
        return status;
    }
    if this.nupdate != 0 {
        status = BASICLU_ERROR_invalid_call;
        return lu_save(&this, istore, xstore, status);
    }
    let m = this.m;

    if !rowperm.is_missing() {
        rowperm.copy_from(this.pivotrow, m);
    }
    if !colperm.is_missing() {
        colperm.copy_from(this.pivotcol, m);
    }

    if !Lcolptr.is_missing() && !Lrowidx.is_missing() && !Lvalue_.is_missing() {
        let Lbegin_p = this.Lbegin_p;
        let Ltbegin_p = this.Ltbegin_p;
        let Lindex = this.Lindex;
        let Lvalue = this.Lvalue;
        let p = this.p;
        let colptr = this.iwork1; // size m workspace

        // L[:,k] will hold the elimination factors from the k-th pivot step.
        // First set the column pointers and store the unit diagonal elements
        // at the front of each column. Then scatter each row of L' into the
        // columnwise L so that the row indices become sorted.
        let mut put: lu_int = 0;
        for k in 0..m {
            Lcolptr.set(k, put);
            Lrowidx.set(put, k);
            Lvalue_.set(put, 1.0);
            put += 1;
            colptr.set(p.get(k), put); // next free position in column
            put += Lbegin_p.get(k + 1) - Lbegin_p.get(k) - 1; // subtract -1 from end marker
        }
        Lcolptr.set(m, put);
        debug_assert!(put == this.Lnz + m);
        for k in 0..m {
            let mut pos = Ltbegin_p.get(k);
            loop {
                let i = Lindex.get(pos);
                if i < 0 {
                    break;
                }
                let put = colptr.get(i);
                colptr.set(i, colptr.get(i) + 1);
                Lrowidx.set(put, k);
                Lvalue_.set(put, Lvalue.get(pos));
                pos += 1;
            }
        }
        #[cfg(debug_assertions)]
        for k in 0..m {
            debug_assert!(colptr.get(p.get(k)) == Lcolptr.get(k + 1));
        }
    }

    if !Ucolptr.is_missing() && !Urowidx.is_missing() && !Uvalue_.is_missing() {
        let Wbegin = this.Wbegin;
        let Wend = this.Wend;
        let Windex = this.Windex;
        let Wvalue = this.Wvalue;
        let col_pivot = this.col_pivot;
        let pivotcol = this.pivotcol;
        let colptr = this.iwork1; // size m workspace

        // U[:,k] will hold the column of B from the k-th pivot step.
        // First count the number of entries in each column of U, set the
        // column pointers and store the pivot elements at the end of each
        // column. Then scatter each row of U' into the columnwise U so that
        // the row indices become sorted.
        colptr.fill(0, m); // column counts
        for j in 0..m {
            for pos in Wbegin.get(j)..Wend.get(j) {
                colptr.set(Windex.get(pos), colptr.get(Windex.get(pos)) + 1);
            }
        }
        let mut put: lu_int = 0;
        for k in 0..m {
            // set column pointers
            let j = pivotcol.get(k);
            Ucolptr.set(k, put);
            put += colptr.get(j);
            colptr.set(j, Ucolptr.get(k)); // next free position in column
            Urowidx.set(put, k);
            Uvalue_.set(put, col_pivot.get(j));
            put += 1;
        }
        Ucolptr.set(m, put);
        debug_assert!(put == this.Unz + m);
        for k in 0..m {
            // scatter row k
            let j = pivotcol.get(k);
            for pos in Wbegin.get(j)..Wend.get(j) {
                let put = colptr.get(Windex.get(pos));
                colptr.set(Windex.get(pos), colptr.get(Windex.get(pos)) + 1);
                Urowidx.set(put, k);
                Uvalue_.set(put, Wvalue.get(pos));
            }
        }
        #[cfg(debug_assertions)]
        {
            for k in 0..m {
                debug_assert!(colptr.get(pivotcol.get(k)) == Ucolptr.get(k + 1) - 1);
            }
            for k in 0..m {
                debug_assert!(Urowidx.get(Ucolptr.get(k + 1) - 1) == k);
            }
        }
    }
    BASICLU_OK
}
