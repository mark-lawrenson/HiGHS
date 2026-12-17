//! Port of `highs/ipm/basiclu/lu_build_factors.c`.
//!
//! Complete the permutations, build L rowwise, and rearrange U from pivot
//! order into the row and column files used by solves and updates.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_file::*;
use super::lu_internal::*;
use super::lu_list::*;

pub fn lu_build_factors(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let Lmem = this.Lmem;
    let Umem = this.Umem;
    let Wmem = this.Wmem;
    let pad = this.pad;
    let stretch = this.stretch;
    let pinv = this.pinv;
    let qinv = this.qinv;
    let pmap = this.pmap; // shares memory with pinv
    let qmap = this.qmap; // shares memory with qinv
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let Lbegin = this.Lbegin;
    let Lbegin_p = this.Lbegin_p;
    let Ltbegin = this.Ltbegin;
    let Ltbegin_p = this.Ltbegin_p;
    let Ubegin = this.Ubegin;
    let Rbegin = this.Rbegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let col_pivot = this.col_pivot;
    let row_pivot = this.row_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let iwork1 = this.iwork1;

    let mut status = BASICLU_OK;

    let mut Lnz = Lbegin_p.get(rank);
    Lnz -= rank;
    let mut Unz = Ubegin.get(rank);

    // Calculate memory and reallocate.
    let mut need = 2 * (Lnz + m);
    if Lmem < need {
        this.addmemL = need - Lmem;
        status = BASICLU_REALLOCATE;
    }
    need = Unz + m + 1;
    if Umem < need {
        this.addmemU = need - Umem;
        status = BASICLU_REALLOCATE;
    }
    need = (Unz as f64 + stretch * Unz as f64 + (m * pad) as f64) as lu_int;
    if Wmem < need {
        this.addmemW = need - Wmem;
        status = BASICLU_REALLOCATE;
    }
    if status != BASICLU_OK {
        return status;
    }

    // Build pivot sequence and complete permutations. Replace singular
    // columns by slack columns.
    #[cfg(debug_assertions)]
    {
        for k in 0..m {
            pivotrow.set(k, -1);
        }
        for k in 0..m {
            pivotcol.set(k, -1);
        }
    }
    let mut lrank = rank;
    for i in 0..m {
        if pinv.get(i) < 0 {
            pinv.set(i, lrank);
            lrank += 1;
        }
        pivotrow.set(pinv.get(i), i);
    }
    debug_assert!(lrank == m);
    lrank = rank;
    for j in 0..m {
        if qinv.get(j) < 0 {
            qinv.set(j, lrank);
            lrank += 1;
        }
        pivotcol.set(qinv.get(j), j);
    }
    debug_assert!(lrank == m);
    #[cfg(debug_assertions)]
    {
        for k in 0..m {
            debug_assert!(pivotrow.get(k) >= 0);
        }
        for k in 0..m {
            debug_assert!(pivotcol.get(k) >= 0);
        }
    }

    // Dependent columns get unit pivot elements.
    for k in rank..m {
        col_pivot.set(pivotcol.get(k), 1.0);
    }

    // Lower triangular factor: L is stored columnwise in Lindex, Lvalue
    // pointed to by Lbegin_p. Append empty columns for k = rank..m-1.
    let mut put = Lbegin_p.get(rank);
    for k in rank..m {
        Lindex.set(put, -1);
        put += 1;
        Lbegin_p.set(k + 1, put);
    }
    debug_assert!(Lbegin_p.get(m) == Lnz + m);
    for i in 0..m {
        Lbegin.set(i, Lbegin_p.get(pinv.get(i)));
    }

    // Store L rowwise after the columnwise copy.
    iwork1.fill(0, m); // count nz per row
    for get in 0..Lnz + m {
        let i = Lindex.get(get);
        if i >= 0 {
            iwork1.set(i, iwork1.get(i) + 1);
        }
    }
    put = Lnz + m; // L rowwise starts here
    for k in 0..m {
        let i = pivotrow.get(k);
        Ltbegin_p.set(k, put);
        Ltbegin.set(i, put);
        put += iwork1.get(i);
        Lindex.set(put, -1); // terminate row
        put += 1;
        iwork1.set(i, Ltbegin_p.get(k));
    }
    debug_assert!(put == 2 * (Lnz + m));
    for k in 0..m {
        // fill rows
        let ipivot = pivotrow.get(k);
        let mut get = Lbegin_p.get(k);
        loop {
            let i = Lindex.get(get);
            if i < 0 {
                break;
            }
            let put = iwork1.get(i);
            iwork1.set(i, iwork1.get(i) + 1); // put into row i
            Lindex.set(put, ipivot);
            Lvalue.set(put, Lvalue.get(get));
            get += 1;
        }
    }
    #[cfg(debug_assertions)]
    for i in 0..m {
        debug_assert!(Lindex.get(iwork1.get(i)) == -1);
    }
    Rbegin.set(0, 2 * (Lnz + m)); // set up empty row file

    // Upper triangular factor: build U columnwise in W, rowwise in Uindex,
    // Uvalue. If singular, drop the entries in dependent columns.
    lu_file_empty(m, Wbegin, Wend, Wflink, Wblink, Wmem);
    iwork1.fill(0, m); // count nz per column
    put = 0;
    if rank == m {
        // U has a full row/column set: copy rows into W columnwise.
        for k in 0..m {
            let jpivot = pivotcol.get(k);
            Wbegin.set(jpivot, put);
            let mut nz: lu_int = 0;
            for pos in Ubegin.get(k)..Ubegin.get(k + 1) {
                let j = Uindex.get(pos);
                Windex.set(put, j);
                Wvalue.set(put, Uvalue.get(pos));
                put += 1;
                iwork1.set(j, iwork1.get(j) + 1);
                nz += 1;
            }
            Wend.set(jpivot, put);
            put = add_f(put, stretch * nz as f64 + pad as f64);
            lu_list_move(jpivot, 0, Wflink, Wblink, m, None);
        }
    } else {
        Unz = 0; // actual number of nonzeros
        for k in 0..rank {
            let jpivot = pivotcol.get(k);
            Wbegin.set(jpivot, put);
            let mut nz: lu_int = 0;
            for pos in Ubegin.get(k)..Ubegin.get(k + 1) {
                let j = Uindex.get(pos);
                if qinv.get(j) < rank {
                    Windex.set(put, j);
                    Wvalue.set(put, Uvalue.get(pos));
                    put += 1;
                    iwork1.set(j, iwork1.get(j) + 1);
                    nz += 1;
                }
            }
            Wend.set(jpivot, put);
            put = add_f(put, stretch * nz as f64 + pad as f64);
            lu_list_move(jpivot, 0, Wflink, Wblink, m, None);
            Unz += nz;
        }
        for k in rank..m {
            let jpivot = pivotcol.get(k);
            Wbegin.set(jpivot, put);
            Wend.set(jpivot, put);
            put += pad;
            lu_list_move(jpivot, 0, Wflink, Wblink, m, None);
        }
    }
    debug_assert!(put <= Wend.get(m));
    Wbegin.set(m, put); // beginning of free space

    // Build U rowwise (U is stored by rows, indexed by row of pivot element).
    Uindex.set(0, -1);
    put = 1;
    for k in 0..m {
        // set row pointers
        let j = pivotcol.get(k);
        let i = pivotrow.get(k);
        let nz = iwork1.get(j);
        if nz == 0 {
            Ubegin.set(i, 0); // empty row
        } else {
            Ubegin.set(i, put);
            put += nz;
            Uindex.set(put, -1); // terminate row
            put += 1;
        }
        iwork1.set(j, Ubegin.get(i));
    }
    Ubegin.set(m, put);
    for k in 0..m {
        // fill rows
        let jpivot = pivotcol.get(k);
        let i = pivotrow.get(k);
        for pos in Wbegin.get(jpivot)..Wend.get(jpivot) {
            let j = Windex.get(pos);
            let put = iwork1.get(j);
            iwork1.set(j, iwork1.get(j) + 1);
            debug_assert!(put >= 1);
            Uindex.set(put, i);
            Uvalue.set(put, Wvalue.get(pos));
        }
    }
    #[cfg(debug_assertions)]
    for j in 0..m {
        debug_assert!(Uindex.get(iwork1.get(j)) == -1);
    }

    // Build pivot maps (overwrite pinv, qinv) and row_pivot.
    for k in 0..m {
        let i = pivotrow.get(k);
        let j = pivotcol.get(k);
        pmap.set(j, i);
        qmap.set(i, j);
    }
    let mut max_pivot: f64 = 0.0;
    let mut min_pivot: f64 = f64::INFINITY;
    for i in 0..m {
        row_pivot.set(i, col_pivot.get(qmap.get(i)));
        let pivot = row_pivot.get(i).abs();
        max_pivot = fmax(pivot, max_pivot);
        min_pivot = fmin(pivot, min_pivot);
    }

    this.p.copy_from(pivotrow, m);

    this.min_pivot = min_pivot;
    this.max_pivot = max_pivot;
    this.pivotlen = m;
    this.Lnz = Lnz;
    this.Unz = Unz;
    this.Rnz = 0;

    if luTime() - this.basiclu_time_start > this.basiclu_time_limit {
        return BASICLU_WARNING_timeout;
    }
    status
}
