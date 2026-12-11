//! Port of `highs/ipm/basiclu/lu_singletons.c`.
//!
//! Build a row-wise copy of B, then find singleton columns and singleton rows
//! and pivot on them. The order (cols first or rows first) follows nzbias.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_internal::*;

pub fn lu_singletons(
    this: &mut lu,
    Bbegin: P<lu_int>,
    Bend: P<lu_int>,
    Bi: P<lu_int>,
    Bx: P<f64>,
) -> lu_int {
    let m = this.m;
    let Lmem = this.Lmem;
    let Umem = this.Umem;
    let Wmem = this.Wmem;
    let abstol = this.abstol;
    let nzbias = this.nzbias;
    let mut pinv = this.pinv;
    let mut qinv = this.qinv;
    let mut Lbegin_p = this.Lbegin_p;
    let mut Ubegin = this.Ubegin;
    let col_pivot = this.col_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let mut iwork1 = this.iwork1;
    let iwork2 = iwork1.add(m);

    let mut Btp = this.Wbegin; // build B rowwise in W
    let mut Bti = this.Windex;
    let mut Btx = this.Wvalue;

    // Check matrix and allocate memory.
    let mut Bnz: lu_int = 0;
    let mut ok = true;
    let mut j = 0;
    while j < m && ok {
        if Bend[j] < Bbegin[j] {
            ok = false;
        } else {
            Bnz += Bend[j] - Bbegin[j];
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
        let mut pos = Bbegin[j];
        while pos < Bend[j] && ok {
            let i = Bi[pos];
            if i < 0 || i >= m {
                ok = false;
            } else {
                iwork1[i] += 1;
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
        Btp[i] = put;
        put += iwork1[i];
        iwork1[i] = Btp[i];
    }
    Btp[m] = put;
    debug_assert!(put == Bnz);
    ok = true;
    for j in 0..m {
        for pos in Bbegin[j]..Bend[j] {
            let i = Bi[pos];
            let put = iwork1[i];
            iwork1[i] += 1;
            Bti[put] = j;
            Btx[put] = Bx[pos];
            if put > Btp[i] && Bti[put - 1] == j {
                ok = false;
            }
        }
    }
    if !ok {
        return BASICLU_ERROR_invalid_argument;
    }

    // Pivot singletons.
    for i in 0..m {
        pinv[i] = -1;
    }
    for j in 0..m {
        qinv[j] = -1;
    }
    let mut rank: lu_int;
    if nzbias >= 0 {
        // put more in U
        Lbegin_p[0] = 0;
        Ubegin[0] = 0;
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
        Lbegin_p[0] = 0;
        Ubegin[0] = 0;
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
        if pinv[i] < 0 {
            pinv[i] = -1;
        }
    }
    for j in 0..m {
        if qinv[j] < 0 {
            qinv[j] = -1;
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
    Bbegin: P<lu_int>,
    Bend: P<lu_int>,
    Bi: P<lu_int>,
    Bx: P<f64>,
    Btp: P<lu_int>,
    Bti: P<lu_int>,
    Btx: P<f64>,
    mut Up: P<lu_int>,
    mut Ui: P<lu_int>,
    mut Ux: P<f64>,
    mut Lp: P<lu_int>,
    mut Li: P<lu_int>,
    Lx: P<f64>,
    mut col_pivot: P<f64>,
    mut pinv: P<lu_int>,
    mut qinv: P<lu_int>,
    mut iset: P<lu_int>,
    mut queue: P<lu_int>,
    mut rank: lu_int,
    abstol: f64,
) -> lu_int {
    let mut rk = rank;

    // Initialize: iset[j] = XOR of row indices of column j; qinv[j] = -nz-1.
    let mut tail: lu_int = 0;
    for j in 0..m {
        if qinv[j] < 0 {
            let nz = Bend[j] - Bbegin[j];
            let mut i = 0;
            for pos in Bbegin[j]..Bend[j] {
                i ^= Bi[pos];
            }
            iset[j] = i;
            qinv[j] = -nz - 1;
            if nz == 1 {
                queue[tail] = j;
                tail += 1;
            }
        }
    }

    // Pivot singleton columns.
    let mut put = Up[rank];
    let mut front = 0;
    while front < tail {
        let j = queue[front];
        front += 1;
        debug_assert!(qinv[j] == -2 || qinv[j] == -1);
        if qinv[j] == -1 {
            continue; // empty column
        }
        let i = iset[j];
        debug_assert!(i >= 0 && i < m);
        debug_assert!(pinv[i] < 0);
        let end = Btp[i + 1];
        let mut pos = Btp[i];
        while Bti[pos] != j {
            debug_assert!(pos < end - 1);
            pos += 1;
        }
        let piv = Btx[pos];
        if piv == 0.0 || piv.abs() < abstol {
            continue; // skip singleton col with small pivot
        }
        qinv[j] = rank;
        pinv[i] = rank;
        for pos in Btp[i]..end {
            let j2 = Bti[pos];
            if qinv[j2] < 0 {
                // test is mandatory because the initial U may be nonempty
                Ui[put] = j2;
                Ux[put] = Btx[pos];
                put += 1;
                iset[j2] ^= i;
                qinv[j2] += 1;
                if qinv[j2] == -2 {
                    queue[tail] = j2;
                    tail += 1;
                }
            }
        }
        Up[rank + 1] = put;
        col_pivot[j] = piv;
        rank += 1;
    }

    // Put empty columns into L.
    let mut pos = Lp[rk];
    while rk < rank {
        Li[pos] = -1;
        pos += 1;
        Lp[rk + 1] = pos;
        rk += 1;
    }
    rank
}

/// Pivot on singleton rows; put their columns into L.
fn singleton_rows(
    m: lu_int,
    Bbegin: P<lu_int>,
    Bend: P<lu_int>,
    Bi: P<lu_int>,
    Bx: P<f64>,
    Btp: P<lu_int>,
    Bti: P<lu_int>,
    Btx: P<f64>,
    mut Up: P<lu_int>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    mut Lp: P<lu_int>,
    mut Li: P<lu_int>,
    mut Lx: P<f64>,
    mut col_pivot: P<f64>,
    mut pinv: P<lu_int>,
    mut qinv: P<lu_int>,
    mut iset: P<lu_int>,
    mut queue: P<lu_int>,
    mut rank: lu_int,
    abstol: f64,
) -> lu_int {
    let mut rk = rank;

    let mut tail: lu_int = 0;
    for i in 0..m {
        if pinv[i] < 0 {
            let nz = Btp[i + 1] - Btp[i];
            let mut j = 0;
            for pos in Btp[i]..Btp[i + 1] {
                j ^= Bti[pos];
            }
            iset[i] = j;
            pinv[i] = -nz - 1;
            if nz == 1 {
                queue[tail] = i;
                tail += 1;
            }
        }
    }

    let mut put = Lp[rank];
    let mut front = 0;
    while front < tail {
        let i = queue[front];
        front += 1;
        debug_assert!(pinv[i] == -2 || pinv[i] == -1);
        if pinv[i] == -1 {
            continue; // empty row
        }
        let j = iset[i];
        debug_assert!(j >= 0 && j < m);
        debug_assert!(qinv[j] < 0);
        let end = Bend[j];
        let mut pos = Bbegin[j];
        while Bi[pos] != i {
            debug_assert!(pos < end - 1);
            pos += 1;
        }
        let piv = Bx[pos];
        if piv == 0.0 || piv.abs() < abstol {
            continue; // skip singleton row with small pivot
        }
        qinv[j] = rank;
        pinv[i] = rank;
        for pos in Bbegin[j]..end {
            let i2 = Bi[pos];
            if pinv[i2] < 0 {
                // test is mandatory because the initial L may be nonempty
                Li[put] = i2;
                Lx[put] = Bx[pos] / piv;
                put += 1;
                iset[i2] ^= j;
                pinv[i2] += 1;
                if pinv[i2] == -2 {
                    queue[tail] = i2;
                    tail += 1;
                }
            }
        }
        Li[put] = -1; // terminate column
        put += 1;
        Lp[rank + 1] = put;
        col_pivot[j] = piv;
        rank += 1;
    }

    // Put empty rows into U.
    let pos = Up[rk];
    while rk < rank {
        Up[rk + 1] = pos;
        rk += 1;
    }
    rank
}
