//! Port of `highs/ipm/basiclu/lu_singletons.c`.
//!
//! Build a row-wise copy of B, then find singleton columns and singleton rows
//! and pivot on them. The order (cols first or rows first) follows nzbias.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_internal::*;

pub fn lu_singletons(
    this: &mut lu,
    Bbegin: View<'_, lu_int>,
    Bend: View<'_, lu_int>,
    Bi: View<'_, lu_int>,
    Bx: View<'_, f64>,
) -> lu_int {
    let m = this.m;
    let Lmem = this.Lmem;
    let Umem = this.Umem;
    let Wmem = this.Wmem;
    let abstol = this.abstol;
    let nzbias = this.nzbias;
    let pinv = this.pinv;
    let qinv = this.qinv;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let col_pivot = this.col_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let iwork1 = this.iwork1;
    let iwork2 = iwork1.tail(m);

    let Btp = this.Wbegin; // build B rowwise in W
    let Bti = this.Windex;
    let Btx = this.Wvalue;

    // Check matrix and allocate memory.
    let mut Bnz: lu_int = 0;
    let mut ok = true;
    let mut j = 0;
    while j < m && ok {
        if Bend.get(j) < Bbegin.get(j) {
            ok = false;
        } else {
            Bnz += Bend.get(j) - Bbegin.get(j);
        }
        j += 1;
    }
    if !ok {
        return BASICLU_ERROR_invalid_argument;
    }

    ok = true;
    if Lmem < Bnz {
        this.addmemL = Bnz - Lmem;
        ok = false;
    }
    if Umem < Bnz {
        this.addmemU = Bnz - Umem;
        ok = false;
    }
    if Wmem < Bnz {
        this.addmemW = Bnz - Wmem;
        ok = false;
    }
    if !ok {
        return BASICLU_REALLOCATE;
    }

    // Count nz per row, check row indices.
    iwork1.fill(0, m);
    ok = true;
    let mut j = 0;
    while j < m && ok {
        let mut pos = Bbegin.get(j);
        while pos < Bend.get(j) && ok {
            let i = Bi.get(pos);
            if i < 0 || i >= m {
                ok = false;
            } else {
                iwork1.set(i, iwork1.get(i) + 1);
            }
            pos += 1;
        }
        j += 1;
    }
    if !ok {
        return BASICLU_ERROR_invalid_argument;
    }

    // Pack matrix rowwise, check for duplicates.
    let mut put: lu_int = 0;
    for i in 0..m {
        Btp.set(i, put);
        put += iwork1.get(i);
        iwork1.set(i, Btp.get(i));
    }
    Btp.set(m, put);
    debug_assert!(put == Bnz);
    ok = true;
    for j in 0..m {
        for pos in Bbegin.get(j)..Bend.get(j) {
            let i = Bi.get(pos);
            let put = iwork1.get(i);
            iwork1.set(i, iwork1.get(i) + 1);
            Bti.set(put, j);
            Btx.set(put, Bx.get(pos));
            if put > Btp.get(i) && Bti.get(put - 1) == j {
                ok = false;
            }
        }
    }
    if !ok {
        return BASICLU_ERROR_invalid_argument;
    }

    // Pivot singletons.
    for i in 0..m {
        pinv.set(i, -1);
    }
    for j in 0..m {
        qinv.set(j, -1);
    }
    let mut rank: lu_int;
    if nzbias >= 0 {
        // put more in U
        Lbegin_p.set(0, 0);
        Ubegin.set(0, 0);
        rank = 0;
        rank = singleton_cols(
            m, Bbegin, Bend, Bi, Bx, Btp, Bti, Btx, Ubegin, Uindex, Uvalue, Lbegin_p, Lindex, Lvalue,
            col_pivot, pinv, qinv, iwork1, iwork2, rank, abstol,
        );
        rank = singleton_rows(
            m, Bbegin, Bend, Bi, Bx, Btp, Bti, Btx, Ubegin, Uindex, Uvalue, Lbegin_p, Lindex, Lvalue,
            col_pivot, pinv, qinv, iwork1, iwork2, rank, abstol,
        );
    } else {
        // put more in L
        Lbegin_p.set(0, 0);
        Ubegin.set(0, 0);
        rank = 0;
        rank = singleton_rows(
            m, Bbegin, Bend, Bi, Bx, Btp, Bti, Btx, Ubegin, Uindex, Uvalue, Lbegin_p, Lindex, Lvalue,
            col_pivot, pinv, qinv, iwork1, iwork2, rank, abstol,
        );
        rank = singleton_cols(
            m, Bbegin, Bend, Bi, Bx, Btp, Bti, Btx, Ubegin, Uindex, Uvalue, Lbegin_p, Lindex, Lvalue,
            col_pivot, pinv, qinv, iwork1, iwork2, rank, abstol,
        );
    }

    // pinv, qinv were used as nonzero counters. Reset to -1 if not pivoted.
    for i in 0..m {
        if pinv.get(i) < 0 {
            pinv.set(i, -1);
        }
    }
    for j in 0..m {
        if qinv.get(j) < 0 {
            qinv.set(j, -1);
        }
    }

    if luTime() - this.basiclu_time_start > this.basiclu_time_limit {
        return BASICLU_WARNING_timeout;
    }

    this.matrix_nz = Bnz;
    this.rank = rank;
    BASICLU_OK
}

/// Pivot on singleton columns; put their rows into U.
fn singleton_cols(
    m: lu_int,
    Bbegin: View<'_, lu_int>,
    Bend: View<'_, lu_int>,
    Bi: View<'_, lu_int>,
    Bx: View<'_, f64>,
    Btp: View<'_, lu_int>,
    Bti: View<'_, lu_int>,
    Btx: View<'_, f64>,
    Up: View<'_, lu_int>,
    Ui: View<'_, lu_int>,
    Ux: View<'_, f64>,
    Lp: View<'_, lu_int>,
    Li: View<'_, lu_int>,
    Lx: View<'_, f64>,
    col_pivot: View<'_, f64>,
    pinv: View<'_, lu_int>,
    qinv: View<'_, lu_int>,
    iset: View<'_, lu_int>,
    queue: View<'_, lu_int>,
    mut rank: lu_int,
    abstol: f64,
) -> lu_int {
    let mut rk = rank;

    // Initialize: iset[j] = XOR of row indices of column j; qinv[j] = -nz-1.
    let mut tail: lu_int = 0;
    for j in 0..m {
        if qinv.get(j) < 0 {
            let nz = Bend.get(j) - Bbegin.get(j);
            let mut i = 0;
            for pos in Bbegin.get(j)..Bend.get(j) {
                i ^= Bi.get(pos);
            }
            iset.set(j, i);
            qinv.set(j, -nz - 1);
            if nz == 1 {
                queue.set(tail, j);
                tail += 1;
            }
        }
    }

    // Pivot singleton columns.
    let mut put = Up.get(rank);
    let mut front = 0;
    while front < tail {
        let j = queue.get(front);
        front += 1;
        debug_assert!(qinv.get(j) == -2 || qinv.get(j) == -1);
        if qinv.get(j) == -1 {
            continue; // empty column
        }
        let i = iset.get(j);
        debug_assert!(i >= 0 && i < m);
        debug_assert!(pinv.get(i) < 0);
        let end = Btp.get(i + 1);
        let mut pos = Btp.get(i);
        while Bti.get(pos) != j {
            debug_assert!(pos < end - 1);
            pos += 1;
        }
        let piv = Btx.get(pos);
        if piv == 0.0 || piv.abs() < abstol {
            continue; // skip singleton col with small pivot
        }
        qinv.set(j, rank);
        pinv.set(i, rank);
        for pos in Btp.get(i)..end {
            let j2 = Bti.get(pos);
            if qinv.get(j2) < 0 {
                // test is mandatory because the initial U may be nonempty
                Ui.set(put, j2);
                Ux.set(put, Btx.get(pos));
                put += 1;
                iset.set(j2, iset.get(j2) ^ i);
                qinv.set(j2, qinv.get(j2) + 1);
                if qinv.get(j2) == -2 {
                    queue.set(tail, j2);
                    tail += 1;
                }
            }
        }
        Up.set(rank + 1, put);
        col_pivot.set(j, piv);
        rank += 1;
    }

    // Put empty columns into L.
    let mut pos = Lp.get(rk);
    while rk < rank {
        Li.set(pos, -1);
        pos += 1;
        Lp.set(rk + 1, pos);
        rk += 1;
    }
    rank
}

/// Pivot on singleton rows; put their columns into L.
fn singleton_rows(
    m: lu_int,
    Bbegin: View<'_, lu_int>,
    Bend: View<'_, lu_int>,
    Bi: View<'_, lu_int>,
    Bx: View<'_, f64>,
    Btp: View<'_, lu_int>,
    Bti: View<'_, lu_int>,
    Btx: View<'_, f64>,
    Up: View<'_, lu_int>,
    Ui: View<'_, lu_int>,
    Ux: View<'_, f64>,
    Lp: View<'_, lu_int>,
    Li: View<'_, lu_int>,
    Lx: View<'_, f64>,
    col_pivot: View<'_, f64>,
    pinv: View<'_, lu_int>,
    qinv: View<'_, lu_int>,
    iset: View<'_, lu_int>,
    queue: View<'_, lu_int>,
    mut rank: lu_int,
    abstol: f64,
) -> lu_int {
    let mut rk = rank;

    let mut tail: lu_int = 0;
    for i in 0..m {
        if pinv.get(i) < 0 {
            let nz = Btp.get(i + 1) - Btp.get(i);
            let mut j = 0;
            for pos in Btp.get(i)..Btp.get(i + 1) {
                j ^= Bti.get(pos);
            }
            iset.set(i, j);
            pinv.set(i, -nz - 1);
            if nz == 1 {
                queue.set(tail, i);
                tail += 1;
            }
        }
    }

    let mut put = Lp.get(rank);
    let mut front = 0;
    while front < tail {
        let i = queue.get(front);
        front += 1;
        debug_assert!(pinv.get(i) == -2 || pinv.get(i) == -1);
        if pinv.get(i) == -1 {
            continue; // empty row
        }
        let j = iset.get(i);
        debug_assert!(j >= 0 && j < m);
        debug_assert!(qinv.get(j) < 0);
        let end = Bend.get(j);
        let mut pos = Bbegin.get(j);
        while Bi.get(pos) != i {
            debug_assert!(pos < end - 1);
            pos += 1;
        }
        let piv = Bx.get(pos);
        if piv == 0.0 || piv.abs() < abstol {
            continue; // skip singleton row with small pivot
        }
        qinv.set(j, rank);
        pinv.set(i, rank);
        for pos in Bbegin.get(j)..end {
            let i2 = Bi.get(pos);
            if pinv.get(i2) < 0 {
                // test is mandatory because the initial L may be nonempty
                Li.set(put, i2);
                Lx.set(put, Bx.get(pos) / piv);
                put += 1;
                iset.set(i2, iset.get(i2) ^ j);
                pinv.set(i2, pinv.get(i2) + 1);
                if pinv.get(i2) == -2 {
                    queue.set(tail, i2);
                    tail += 1;
                }
            }
        }
        Li.set(put, -1); // terminate column
        put += 1;
        Lp.set(rank + 1, put);
        col_pivot.set(j, piv);
        rank += 1;
    }

    // Put empty rows into U.
    let pos = Up.get(rk);
    while rk < rank {
        Up.set(rk + 1, pos);
        rk += 1;
    }
    rank
}
