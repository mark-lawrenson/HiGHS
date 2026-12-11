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
    let mut pinv = this.pinv;
    let mut qinv = this.qinv;
    let mut pmap = this.pmap; // shares memory with pinv
    let mut qmap = this.qmap; // shares memory with qinv
    let mut pivotcol = this.pivotcol;
    let mut pivotrow = this.pivotrow;
    let mut Lbegin = this.Lbegin;
    let mut Lbegin_p = this.Lbegin_p;
    let mut Ltbegin = this.Ltbegin;
    let mut Ltbegin_p = this.Ltbegin_p;
    let mut Ubegin = this.Ubegin;
    let mut Rbegin = this.Rbegin;
    let mut Wbegin = this.Wbegin;
    let mut Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let mut col_pivot = this.col_pivot;
    let mut row_pivot = this.row_pivot;
    let mut Lindex = this.Lindex;
    let mut Lvalue = this.Lvalue;
    let mut Uindex = this.Uindex;
    let mut Uvalue = this.Uvalue;
    let mut Windex = this.Windex;
    let mut Wvalue = this.Wvalue;
    let mut iwork1 = this.iwork1;

    let mut status = BASICLU_OK;

    let mut Lnz = Lbegin_p[rank];
    Lnz -= rank;
    let mut Unz = Ubegin[rank];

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
            pivotrow[k] = -1;
        }
        for k in 0..m {
            pivotcol[k] = -1;
        }
    }
    let mut lrank = rank;
    for i in 0..m {
        if pinv[i] < 0 {
            pinv[i] = lrank;
            lrank += 1;
        }
        pivotrow[pinv[i]] = i;
    }
    debug_assert!(lrank == m);
    lrank = rank;
    for j in 0..m {
        if qinv[j] < 0 {
            qinv[j] = lrank;
            lrank += 1;
        }
        pivotcol[qinv[j]] = j;
    }
    debug_assert!(lrank == m);
    #[cfg(debug_assertions)]
    {
        for k in 0..m {
            debug_assert!(pivotrow[k] >= 0);
        }
        for k in 0..m {
            debug_assert!(pivotcol[k] >= 0);
        }
    }

    // Dependent columns get unit pivot elements.
    for k in rank..m {
        col_pivot[pivotcol[k]] = 1.0;
    }

    // Lower triangular factor: L is stored columnwise in Lindex, Lvalue
    // pointed to by Lbegin_p. Append empty columns for k = rank..m-1.
    let mut put = Lbegin_p[rank];
    for k in rank..m {
        Lindex[put] = -1;
        put += 1;
        Lbegin_p[k + 1] = put;
    }
    debug_assert!(Lbegin_p[m] == Lnz + m);
    for i in 0..m {
        Lbegin[i] = Lbegin_p[pinv[i]];
    }

    // Store L rowwise after the columnwise copy.
    iwork1.fill(0, m); // count nz per row
    for get in 0..Lnz + m {
        let i = Lindex[get];
        if i >= 0 {
            iwork1[i] += 1;
        }
    }
    put = Lnz + m; // L rowwise starts here
    for k in 0..m {
        let i = pivotrow[k];
        Ltbegin_p[k] = put;
        Ltbegin[i] = put;
        put += iwork1[i];
        Lindex[put] = -1; // terminate row
        put += 1;
        iwork1[i] = Ltbegin_p[k];
    }
    debug_assert!(put == 2 * (Lnz + m));
    for k in 0..m {
        // fill rows
        let ipivot = pivotrow[k];
        let mut get = Lbegin_p[k];
        loop {
            let i = Lindex[get];
            if i < 0 {
                break;
            }
            let put = iwork1[i];
            iwork1[i] += 1; // put into row i
            Lindex[put] = ipivot;
            Lvalue[put] = Lvalue[get];
            get += 1;
        }
    }
    #[cfg(debug_assertions)]
    for i in 0..m {
        debug_assert!(Lindex[iwork1[i]] == -1);
    }
    Rbegin[0] = 2 * (Lnz + m); // set up empty row file

    // Upper triangular factor: build U columnwise in W, rowwise in Uindex,
    // Uvalue. If singular, drop the entries in dependent columns.
    lu_file_empty(m, Wbegin, Wend, Wflink, Wblink, Wmem);
    iwork1.fill(0, m); // count nz per column
    put = 0;
    if rank == m {
        // U has a full row/column set: copy rows into W columnwise.
        for k in 0..m {
            let jpivot = pivotcol[k];
            Wbegin[jpivot] = put;
            let mut nz: lu_int = 0;
            for pos in Ubegin[k]..Ubegin[k + 1] {
                let j = Uindex[pos];
                Windex[put] = j;
                Wvalue[put] = Uvalue[pos];
                put += 1;
                iwork1[j] += 1;
                nz += 1;
            }
            Wend[jpivot] = put;
            put = add_f(put, stretch * nz as f64 + pad as f64);
            lu_list_move(jpivot, 0, Wflink, Wblink, m, None);
        }
    } else {
        Unz = 0; // actual number of nonzeros
        for k in 0..rank {
            let jpivot = pivotcol[k];
            Wbegin[jpivot] = put;
            let mut nz: lu_int = 0;
            for pos in Ubegin[k]..Ubegin[k + 1] {
                let j = Uindex[pos];
                if qinv[j] < rank {
                    Windex[put] = j;
                    Wvalue[put] = Uvalue[pos];
                    put += 1;
                    iwork1[j] += 1;
                    nz += 1;
                }
            }
            Wend[jpivot] = put;
            put = add_f(put, stretch * nz as f64 + pad as f64);
            lu_list_move(jpivot, 0, Wflink, Wblink, m, None);
            Unz += nz;
        }
        for k in rank..m {
            let jpivot = pivotcol[k];
            Wbegin[jpivot] = put;
            Wend[jpivot] = put;
            put += pad;
            lu_list_move(jpivot, 0, Wflink, Wblink, m, None);
        }
    }
    debug_assert!(put <= Wend[m]);
    Wbegin[m] = put; // beginning of free space

    // Build U rowwise (U is stored by rows, indexed by row of pivot element).
    Uindex[0] = -1;
    put = 1;
    for k in 0..m {
        // set row pointers
        let j = pivotcol[k];
        let i = pivotrow[k];
        let nz = iwork1[j];
        if nz == 0 {
            Ubegin[i] = 0; // empty row
        } else {
            Ubegin[i] = put;
            put += nz;
            Uindex[put] = -1; // terminate row
            put += 1;
        }
        iwork1[j] = Ubegin[i];
    }
    Ubegin[m] = put;
    for k in 0..m {
        // fill rows
        let jpivot = pivotcol[k];
        let i = pivotrow[k];
        for pos in Wbegin[jpivot]..Wend[jpivot] {
            let j = Windex[pos];
            let put = iwork1[j];
            iwork1[j] += 1;
            debug_assert!(put >= 1);
            Uindex[put] = i;
            Uvalue[put] = Wvalue[pos];
        }
    }
    #[cfg(debug_assertions)]
    for j in 0..m {
        debug_assert!(Uindex[iwork1[j]] == -1);
    }

    // Build pivot maps (overwrite pinv, qinv) and row_pivot.
    for k in 0..m {
        let i = pivotrow[k];
        let j = pivotcol[k];
        pmap[j] = i;
        qmap[i] = j;
    }
    let mut max_pivot: f64 = 0.0;
    let mut min_pivot: f64 = f64::INFINITY;
    for i in 0..m {
        row_pivot[i] = col_pivot[qmap[i]];
        let pivot = row_pivot[i].abs();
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
