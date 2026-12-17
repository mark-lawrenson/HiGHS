//! Port of `highs/ipm/basiclu/lu_markowitz.c`.
//!
//! Search for a pivot element with small Markowitz cost. An eligible pivot must
//! be nonzero and satisfy |piv| >= abstol and |piv| >= reltol * max|col|.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_internal::*;
use super::lu_list::*;

pub fn lu_markowitz(this: &mut lu) -> lu_int {
    let m = this.m;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let colcount_flink = this.colcount_flink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let abstol = this.abstol;
    let reltol = this.reltol;
    let maxsearch = this.maxsearch;
    let search_rows = this.search_rows;
    let nz_start = if search_rows != 0 { this.min_colnz.min(this.min_rownz) } else { this.min_colnz };

    let M: i64 = m as i64;
    let mut pivot_row: lu_int = -1; // the pivot best so far
    let mut pivot_col: lu_int = -1;
    let mut MC: i64 = M * M; // Markowitz cost of best pivot so far
    let mut nsearch: lu_int = 0; // count rows/columns searched
    let mut min_colnz: lu_int = -1; // minimum col count in active submatrix
    let mut min_rownz: lu_int = -1; // minimum row count in active submatrix
    debug_assert!(nz_start >= 1);

    'done: {
        // If the active submatrix contains empty columns, choose one and
        // return with pivot_row = -1.
        if colcount_flink.get(m) != m {
            pivot_col = colcount_flink.get(m);
            debug_assert!(pivot_col >= 0 && pivot_col < m);
            debug_assert!(Wend.get(pivot_col) == Wbegin.get(pivot_col));
            break 'done;
        }

        for nz in nz_start..=m {
            // Search columns with nz nonzeros.
            let mut j = colcount_flink.get(m + nz);
            while j < m {
                if min_colnz == -1 {
                    min_colnz = nz;
                }
                debug_assert!(Wend.get(j) - Wbegin.get(j) == nz);
                let cmx = colmax.get(j);
                debug_assert!(cmx >= 0.0);
                if cmx == 0.0 || cmx < abstol {
                    j = colcount_flink.get(j);
                    continue;
                }
                let tol = fmax(abstol, reltol * cmx);
                for pos in Wbegin.get(j)..Wend.get(j) {
                    let x = Wvalue.get(pos).abs();
                    if x == 0.0 || x < tol {
                        continue;
                    }
                    let i = Windex.get(pos);
                    debug_assert!(i >= 0 && i < m);
                    let nz1 = nz as i64;
                    let nz2 = (Wend.get(m + i) - Wbegin.get(m + i)) as i64;
                    debug_assert!(nz2 >= 1);
                    let mc = (nz1 - 1) * (nz2 - 1);
                    if mc < MC {
                        MC = mc;
                        pivot_row = i;
                        pivot_col = j;
                        if search_rows != 0 && MC <= (nz1 - 1) * (nz1 - 1) {
                            break 'done;
                        }
                    }
                }
                // We have seen at least one eligible pivot in column j.
                debug_assert!(MC < M * M);
                nsearch += 1;
                if nsearch >= maxsearch {
                    break 'done;
                }
                j = colcount_flink.get(j);
            }
            debug_assert!(j == m + nz);

            if search_rows == 0 {
                continue;
            }

            // Search rows with nz nonzeros.
            let mut i = rowcount_flink.get(m + nz);
            while i < m {
                if min_rownz == -1 {
                    min_rownz = nz;
                }
                // Select inext before row i is possibly moved.
                let inext = rowcount_flink.get(i);
                debug_assert!(Wend.get(m + i) - Wbegin.get(m + i) == nz);
                let mut cheap = false; // row has entries with Markowitz cost < MC?
                let mut found = false; // eligible pivot found?
                for pos in Wbegin.get(m + i)..Wend.get(m + i) {
                    let j = Windex.get(pos);
                    debug_assert!(j >= 0 && j < m);
                    let nz1 = nz as i64;
                    let nz2 = (Wend.get(j) - Wbegin.get(j)) as i64;
                    debug_assert!(nz2 >= 1);
                    let mc = (nz1 - 1) * (nz2 - 1);
                    if mc >= MC {
                        continue;
                    }
                    cheap = true;
                    let cmx = colmax.get(j);
                    debug_assert!(cmx >= 0.0);
                    if cmx == 0.0 || cmx < abstol {
                        continue;
                    }
                    // find position of pivot in column file
                    let mut where_ = Wbegin.get(j);
                    while Windex.get(where_) != i {
                        debug_assert!(where_ < Wend.get(j) - 1);
                        where_ += 1;
                    }
                    let x = Wvalue.get(where_).abs();
                    if x >= abstol && x >= reltol * cmx {
                        found = true;
                        MC = mc;
                        pivot_row = i;
                        pivot_col = j;
                        if MC <= nz1 * (nz1 - 1) {
                            break 'done;
                        }
                    }
                }
                // If row i has cheap entries but none of them is numerically
                // acceptable, then don't search the row again until updated.
                if cheap && !found {
                    lu_list_move(i, m + 1, rowcount_flink, rowcount_blink, m, None);
                } else {
                    debug_assert!(MC < M * M);
                    nsearch += 1;
                    if nsearch >= maxsearch {
                        break 'done;
                    }
                }
                i = inext;
            }
            debug_assert!(i == m + nz);
        }
    }

    this.pivot_row = pivot_row;
    this.pivot_col = pivot_col;
    this.nsearch_pivot += nsearch;
    if min_colnz >= 0 {
        this.min_colnz = min_colnz;
    }
    if min_rownz >= 0 {
        this.min_rownz = min_rownz;
    }
    BASICLU_OK
}
