//! Port of `highs/ipm/basiclu/lu_setup_bump.c`.
//!
//! Store the active submatrix (bump) column-wise and row-wise in the file W
//! and set up the column and row count lists.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_file::*;
use super::lu_internal::*;
use super::lu_list::*;

pub fn lu_setup_bump(
    this: &mut lu,
    Bbegin: View<'_, lu_int>,
    Bend: View<'_, lu_int>,
    Bi: View<'_, lu_int>,
    Bx: View<'_, f64>,
) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let Wmem = this.Wmem;
    let Bnz = this.matrix_nz;
    let Lnz = this.Lbegin_p.get(rank) - rank;
    let Unz = this.Ubegin.get(rank);
    let abstol = this.abstol;
    let pad = this.pad;
    let stretch = this.stretch;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let pinv = this.pinv;
    let qinv = this.qinv;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wbegin2 = Wbegin.tail(m); // alias for row file
    let Wend2 = Wend.tail(m);
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let colmax = this.col_pivot;
    let iwork0 = this.iwork0;

    let mut bump_nz = Bnz - Lnz - Unz - rank; // will change if columns are dropped
    let mut min_rownz: lu_int = 0;
    let mut min_colnz: lu_int = 0;

    debug_assert!(Lnz >= 0);
    debug_assert!(Unz >= 0);
    debug_assert!(bump_nz >= 0);
    #[cfg(debug_assertions)]
    for i in 0..m {
        debug_assert!(iwork0.get(i) == 0);
    }

    // Calculate memory and reallocate. The bump column-wise is stored at the
    // beginning of W, row-wise after it.
    let mut need = (bump_nz as f64 + stretch * bump_nz as f64 + ((m - rank) * pad) as f64) as lu_int;
    need *= 2;
    if need > Wmem {
        this.addmemW = need - Wmem;
        return BASICLU_REALLOCATE;
    }
    lu_file_empty(2 * m, Wbegin, Wend, Wflink, Wblink, Wmem);

    // Build columns in W, setup column count lists.
    lu_list_init(colcount_flink, colcount_blink, m, m + 2, Some(&mut min_colnz));
    let mut put: lu_int = 0;
    for j in 0..m {
        if qinv.get(j) >= 0 {
            continue;
        }
        let mut cnz: lu_int = 0; // count nz per column
        let mut cmx: f64 = 0.0; // find column maximum
        for pos in Bbegin.get(j)..Bend.get(j) {
            let i = Bi.get(pos);
            if pinv.get(i) >= 0 {
                continue;
            }
            cmx = fmax(cmx, Bx.get(pos).abs());
            cnz += 1;
        }
        if cmx == 0.0 || cmx < abstol {
            // Leave column of active submatrix empty.
            colmax.set(j, 0.0);
            lu_list_add(j, 0, colcount_flink, colcount_blink, m, Some(&mut min_colnz));
            bump_nz -= cnz;
        } else {
            // Copy column into active submatrix.
            colmax.set(j, cmx);
            lu_list_add(j, cnz, colcount_flink, colcount_blink, m, Some(&mut min_colnz));
            Wbegin.set(j, put);
            for pos in Bbegin.get(j)..Bend.get(j) {
                let i = Bi.get(pos);
                if pinv.get(i) >= 0 {
                    continue;
                }
                Windex.set(put, i);
                Wvalue.set(put, Bx.get(pos));
                put += 1;
                iwork0.set(i, iwork0.get(i) + 1);
            }
            Wend.set(j, put);
            put = add_f(put, stretch * cnz as f64 + pad as f64);
            // reappend line to list end
            lu_list_move(j, 0, Wflink, Wblink, 2 * m, None);
        }
    }

    // Setup row count lists, set up row space.
    lu_list_init(rowcount_flink, rowcount_blink, m, m + 2, Some(&mut min_rownz));
    for i in 0..m {
        if pinv.get(i) >= 0 {
            continue;
        }
        let rnz = iwork0.get(i);
        iwork0.set(i, 0);
        lu_list_add(i, rnz, rowcount_flink, rowcount_blink, m, Some(&mut min_rownz));
        Wbegin2.set(i, put);
        Wend2.set(i, put);
        put += rnz;
        // reappend line to list end
        lu_list_move(m + i, 0, Wflink, Wblink, 2 * m, None);
        put = add_f(put, stretch * rnz as f64 + pad as f64);
    }

    // Fill rows with column indices.
    for j in 0..m {
        for pos in Wbegin.get(j)..Wend.get(j) {
            let i = Windex.get(pos);
            let e = Wend2.get(i);
            Wend2.set(i, Wend2.get(i) + 1);
            Windex.set(e, j);
        }
    }
    Wbegin.set(2 * m, put); // beginning of free space
    debug_assert!(Wbegin.get(2 * m) <= Wend.get(2 * m));

    debug_assert!(lu_file_diff(m, Wbegin, Wend, Wbegin2, Wend2, Windex, View::Missing) == 0);
    debug_assert!(lu_file_diff(m, Wbegin2, Wend2, Wbegin, Wend, Windex, View::Missing) == 0);

    #[cfg(debug_assertions)]
    for i in 0..m {
        debug_assert!(iwork0.get(i) == 0);
    }

    this.bump_nz = bump_nz;
    this.bump_size = m - rank;
    this.min_colnz = min_colnz;
    this.min_rownz = min_rownz;

    if luTime() - this.basiclu_time_start > this.basiclu_time_limit {
        return BASICLU_WARNING_timeout;
    }
    BASICLU_OK
}
