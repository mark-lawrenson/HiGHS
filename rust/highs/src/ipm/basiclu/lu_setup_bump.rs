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
    Bbegin: P<lu_int>,
    Bend: P<lu_int>,
    Bi: P<lu_int>,
    Bx: P<f64>,
) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let Wmem = this.Wmem;
    let Bnz = this.matrix_nz;
    let Lnz = this.Lbegin_p[rank] - rank;
    let Unz = this.Ubegin[rank];
    let abstol = this.abstol;
    let pad = this.pad;
    let stretch = this.stretch;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let pinv = this.pinv;
    let qinv = this.qinv;
    let mut Wbegin = this.Wbegin;
    let mut Wend = this.Wend;
    let mut Wbegin2 = Wbegin.add(m); // alias for row file
    let mut Wend2 = Wend.add(m);
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let mut Windex = this.Windex;
    let mut Wvalue = this.Wvalue;
    let mut colmax = this.col_pivot;
    let mut iwork0 = this.iwork0;

    let mut bump_nz = Bnz - Lnz - Unz - rank; // will change if columns are dropped
    let mut min_rownz: lu_int = 0;
    let mut min_colnz: lu_int = 0;

    debug_assert!(Lnz >= 0);
    debug_assert!(Unz >= 0);
    debug_assert!(bump_nz >= 0);
    #[cfg(debug_assertions)]
    for i in 0..m {
        debug_assert!(iwork0[i] == 0);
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
        if qinv[j] >= 0 {
            continue;
        }
        let mut cnz: lu_int = 0; // count nz per column
        let mut cmx: f64 = 0.0; // find column maximum
        for pos in Bbegin[j]..Bend[j] {
            let i = Bi[pos];
            if pinv[i] >= 0 {
                continue;
            }
            cmx = fmax(cmx, Bx[pos].abs());
            cnz += 1;
        }
        if cmx == 0.0 || cmx < abstol {
            // Leave column of active submatrix empty.
            colmax[j] = 0.0;
            lu_list_add(j, 0, colcount_flink, colcount_blink, m, Some(&mut min_colnz));
            bump_nz -= cnz;
        } else {
            // Copy column into active submatrix.
            colmax[j] = cmx;
            lu_list_add(j, cnz, colcount_flink, colcount_blink, m, Some(&mut min_colnz));
            Wbegin[j] = put;
            for pos in Bbegin[j]..Bend[j] {
                let i = Bi[pos];
                if pinv[i] >= 0 {
                    continue;
                }
                Windex[put] = i;
                Wvalue[put] = Bx[pos];
                put += 1;
                iwork0[i] += 1;
            }
            Wend[j] = put;
            put = add_f(put, stretch * cnz as f64 + pad as f64);
            // reappend line to list end
            lu_list_move(j, 0, Wflink, Wblink, 2 * m, None);
        }
    }

    // Setup row count lists, set up row space.
    lu_list_init(rowcount_flink, rowcount_blink, m, m + 2, Some(&mut min_rownz));
    for i in 0..m {
        if pinv[i] >= 0 {
            continue;
        }
        let rnz = iwork0[i];
        iwork0[i] = 0;
        lu_list_add(i, rnz, rowcount_flink, rowcount_blink, m, Some(&mut min_rownz));
        Wbegin2[i] = put;
        Wend2[i] = put;
        put += rnz;
        // reappend line to list end
        lu_list_move(m + i, 0, Wflink, Wblink, 2 * m, None);
        put = add_f(put, stretch * rnz as f64 + pad as f64);
    }

    // Fill rows with column indices.
    for j in 0..m {
        for pos in Wbegin[j]..Wend[j] {
            let i = Windex[pos];
            let e = Wend2[i];
            Wend2[i] += 1;
            Windex[e] = j;
        }
    }
    Wbegin[2 * m] = put; // beginning of free space
    debug_assert!(Wbegin[2 * m] <= Wend[2 * m]);

    debug_assert!(lu_file_diff(m, Wbegin, Wend, Wbegin2, Wend2, Windex, P::null()) == 0);
    debug_assert!(lu_file_diff(m, Wbegin2, Wend2, Wbegin, Wend, Windex, P::null()) == 0);

    #[cfg(debug_assertions)]
    for i in 0..m {
        debug_assert!(iwork0[i] == 0);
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
