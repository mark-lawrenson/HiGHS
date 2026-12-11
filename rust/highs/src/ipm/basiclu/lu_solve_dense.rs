//! Port of `highs/ipm/basiclu/lu_solve_dense.c`.

use super::lu_def::*;
use super::lu_garbage_perm::lu_garbage_perm;
use super::lu_internal::lu;

pub fn lu_solve_dense(this: &mut lu, rhs: P<f64>, mut lhs: P<f64>, trans: u8) {
    lu_garbage_perm(this);
    let m = this.m;
    let nforrest = this.nforrest;
    let p = this.p;
    let eta_row = this.eta_row;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let Lbegin_p = this.Lbegin_p;
    let Ltbegin_p = this.Ltbegin_p;
    let Ubegin = this.Ubegin;
    let Rbegin = this.Rbegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let col_pivot = this.col_pivot;
    let row_pivot = this.row_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let mut work1 = this.work1;

    debug_assert!(this.pivotlen == m);

    if trans == b't' || trans == b'T' {
        // Solve with U'.
        work1.copy_from(rhs, m);
        for k in 0..m {
            let jpivot = pivotcol[k];
            let ipivot = pivotrow[k];
            let x = work1[jpivot] / col_pivot[jpivot];
            for pos in Wbegin[jpivot]..Wend[jpivot] {
                work1[Windex[pos]] -= x * Wvalue[pos];
            }
            lhs[ipivot] = x;
        }

        // Solve with update etas in reverse order.
        for t in (0..nforrest).rev() {
            let ipivot = eta_row[t];
            let x = lhs[ipivot];
            for pos in Rbegin[t]..Rbegin[t + 1] {
                let i = Lindex[pos];
                lhs[i] -= x * Lvalue[pos];
            }
        }

        // Solve with L'.
        for k in (0..m).rev() {
            let mut x = 0.0;
            let mut pos = Lbegin_p[k];
            loop {
                let i = Lindex[pos];
                if i < 0 {
                    break;
                }
                x += lhs[i] * Lvalue[pos];
                pos += 1;
            }
            lhs[p[k]] -= x;
        }
    } else {
        // Solve with L.
        work1.copy_from(rhs, m);
        for k in 0..m {
            let mut x = 0.0;
            let mut pos = Ltbegin_p[k];
            loop {
                let i = Lindex[pos];
                if i < 0 {
                    break;
                }
                x += work1[i] * Lvalue[pos];
                pos += 1;
            }
            work1[p[k]] -= x;
        }

        // Solve with update etas.
        let mut pos = Rbegin[0];
        for t in 0..nforrest {
            let ipivot = eta_row[t];
            let mut x = 0.0;
            while pos < Rbegin[t + 1] {
                x += work1[Lindex[pos]] * Lvalue[pos];
                pos += 1;
            }
            work1[ipivot] -= x;
        }

        // Solve with U.
        for k in (0..m).rev() {
            let jpivot = pivotcol[k];
            let ipivot = pivotrow[k];
            let x = work1[ipivot] / row_pivot[ipivot];
            let mut pos = Ubegin[ipivot];
            loop {
                let i = Uindex[pos];
                if i < 0 {
                    break;
                }
                work1[i] -= x * Uvalue[pos];
                pos += 1;
            }
            lhs[jpivot] = x;
        }
    }
}
