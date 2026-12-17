//! Port of `highs/ipm/basiclu/lu_solve_dense.c`.

use super::lu_def::*;
use super::lu_garbage_perm::lu_garbage_perm;
use super::lu_internal::lu;

pub fn lu_solve_dense(this: &mut lu, rhs: View<'_, f64>, lhs: View<'_, f64>, trans: u8) {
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
    let work1 = this.work1;

    debug_assert!(this.pivotlen == m);

    if trans == b't' || trans == b'T' {
        // Solve with U'.
        work1.copy_from(rhs, m);
        for k in 0..m {
            let jpivot = pivotcol.get(k);
            let ipivot = pivotrow.get(k);
            let x = work1.get(jpivot) / col_pivot.get(jpivot);
            for pos in Wbegin.get(jpivot)..Wend.get(jpivot) {
                work1.set(Windex.get(pos), work1.get(Windex.get(pos)) - (x * Wvalue.get(pos)));
            }
            lhs.set(ipivot, x);
        }

        // Solve with update etas in reverse order.
        for t in (0..nforrest).rev() {
            let ipivot = eta_row.get(t);
            let x = lhs.get(ipivot);
            for pos in Rbegin.get(t)..Rbegin.get(t + 1) {
                let i = Lindex.get(pos);
                lhs.set(i, lhs.get(i) - (x * Lvalue.get(pos)));
            }
        }

        // Solve with L'.
        for k in (0..m).rev() {
            let mut x = 0.0;
            let mut pos = Lbegin_p.get(k);
            loop {
                let i = Lindex.get(pos);
                if i < 0 {
                    break;
                }
                x += lhs.get(i) * Lvalue.get(pos);
                pos += 1;
            }
            lhs.set(p.get(k), lhs.get(p.get(k)) - (x));
        }
    } else {
        // Solve with L.
        work1.copy_from(rhs, m);
        for k in 0..m {
            let mut x = 0.0;
            let mut pos = Ltbegin_p.get(k);
            loop {
                let i = Lindex.get(pos);
                if i < 0 {
                    break;
                }
                x += work1.get(i) * Lvalue.get(pos);
                pos += 1;
            }
            work1.set(p.get(k), work1.get(p.get(k)) - (x));
        }

        // Solve with update etas.
        let mut pos = Rbegin.get(0);
        for t in 0..nforrest {
            let ipivot = eta_row.get(t);
            let mut x = 0.0;
            while pos < Rbegin.get(t + 1) {
                x += work1.get(Lindex.get(pos)) * Lvalue.get(pos);
                pos += 1;
            }
            work1.set(ipivot, work1.get(ipivot) - (x));
        }

        // Solve with U.
        for k in (0..m).rev() {
            let jpivot = pivotcol.get(k);
            let ipivot = pivotrow.get(k);
            let x = work1.get(ipivot) / row_pivot.get(ipivot);
            let mut pos = Ubegin.get(ipivot);
            loop {
                let i = Uindex.get(pos);
                if i < 0 {
                    break;
                }
                work1.set(i, work1.get(i) - (x * Uvalue.get(pos)));
                pos += 1;
            }
            lhs.set(jpivot, x);
        }
    }
}
