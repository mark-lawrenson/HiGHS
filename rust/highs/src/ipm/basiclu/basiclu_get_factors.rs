//! Port of `highs/ipm/basiclu/basiclu_get_factors.c`.

use super::basiclu::*;
use super::lu_internal::*;

pub fn basiclu_get_factors(
    istore: P<lu_int>,
    xstore: P<f64>,
    Li: P<lu_int>,
    Lx: P<f64>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    Wi: P<lu_int>,
    Wx: P<f64>,
    rowperm: P<lu_int>,
    colperm: P<lu_int>,
    mut Lcolptr: P<lu_int>,
    mut Lrowidx: P<lu_int>,
    mut Lvalue_: P<f64>,
    mut Ucolptr: P<lu_int>,
    mut Urowidx: P<lu_int>,
    mut Uvalue_: P<f64>,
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

    if !rowperm.is_null() {
        rowperm.copy_from(this.pivotrow, m);
    }
    if !colperm.is_null() {
        colperm.copy_from(this.pivotcol, m);
    }

    if !Lcolptr.is_null() && !Lrowidx.is_null() && !Lvalue_.is_null() {
        let Lbegin_p = this.Lbegin_p;
        let Ltbegin_p = this.Ltbegin_p;
        let Lindex = this.Lindex;
        let Lvalue = this.Lvalue;
        let p = this.p;
        let mut colptr = this.iwork1; // size m workspace

        // L[:,k] will hold the elimination factors from the k-th pivot step.
        // First set the column pointers and store the unit diagonal elements
        // at the front of each column. Then scatter each row of L' into the
        // columnwise L so that the row indices become sorted.
        let mut put: lu_int = 0;
        for k in 0..m {
            Lcolptr[k] = put;
            Lrowidx[put] = k;
            Lvalue_[put] = 1.0;
            put += 1;
            colptr[p[k]] = put; // next free position in column
            put += Lbegin_p[k + 1] - Lbegin_p[k] - 1; // subtract -1 from end marker
        }
        Lcolptr[m] = put;
        debug_assert!(put == this.Lnz + m);
        for k in 0..m {
            let mut pos = Ltbegin_p[k];
            loop {
                let i = Lindex[pos];
                if i < 0 {
                    break;
                }
                let put = colptr[i];
                colptr[i] += 1;
                Lrowidx[put] = k;
                Lvalue_[put] = Lvalue[pos];
                pos += 1;
            }
        }
        #[cfg(debug_assertions)]
        for k in 0..m {
            debug_assert!(colptr[p[k]] == Lcolptr[k + 1]);
        }
    }

    if !Ucolptr.is_null() && !Urowidx.is_null() && !Uvalue_.is_null() {
        let Wbegin = this.Wbegin;
        let Wend = this.Wend;
        let Windex = this.Windex;
        let Wvalue = this.Wvalue;
        let col_pivot = this.col_pivot;
        let pivotcol = this.pivotcol;
        let mut colptr = this.iwork1; // size m workspace

        // U[:,k] will hold the column of B from the k-th pivot step.
        // First count the number of entries in each column of U, set the
        // column pointers and store the pivot elements at the end of each
        // column. Then scatter each row of U' into the columnwise U so that
        // the row indices become sorted.
        colptr.fill(0, m); // column counts
        for j in 0..m {
            for pos in Wbegin[j]..Wend[j] {
                colptr[Windex[pos]] += 1;
            }
        }
        let mut put: lu_int = 0;
        for k in 0..m {
            // set column pointers
            let j = pivotcol[k];
            Ucolptr[k] = put;
            put += colptr[j];
            colptr[j] = Ucolptr[k]; // next free position in column
            Urowidx[put] = k;
            Uvalue_[put] = col_pivot[j];
            put += 1;
        }
        Ucolptr[m] = put;
        debug_assert!(put == this.Unz + m);
        for k in 0..m {
            // scatter row k
            let j = pivotcol[k];
            for pos in Wbegin[j]..Wend[j] {
                let put = colptr[Windex[pos]];
                colptr[Windex[pos]] += 1;
                Urowidx[put] = k;
                Uvalue_[put] = Wvalue[pos];
            }
        }
        #[cfg(debug_assertions)]
        {
            for k in 0..m {
                debug_assert!(colptr[pivotcol[k]] == Ucolptr[k + 1] - 1);
            }
            for k in 0..m {
                debug_assert!(Urowidx[Ucolptr[k + 1] - 1] == k);
            }
        }
    }
    BASICLU_OK
}
