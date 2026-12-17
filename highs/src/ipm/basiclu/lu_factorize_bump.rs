//! Port of `highs/ipm/basiclu/lu_factorize_bump.c`.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_internal::*;
use super::lu_list::*;
use super::lu_markowitz::lu_markowitz;
use super::lu_pivot::lu_pivot;

/// Bump factorization driver: pick pivots by Markowitz search and eliminate.
pub fn lu_factorize_bump(this: &mut lu) -> lu_int {
    let m = this.m;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let pinv = this.pinv;
    let qinv = this.qinv;
    let mut status = BASICLU_OK;

    while this.rank + this.rankdef < m {
        // Find pivot element. Markowitz search need not be called if the
        // previous call to lu_pivot() returned for reallocation. In this case
        // this.pivot_col is valid.
        if this.pivot_col < 0 {
            lu_markowitz(this);
        }
        debug_assert!(this.pivot_col >= 0);

        if this.pivot_row < 0 {
            // Eliminate empty column without choosing a pivot.
            lu_list_remove(colcount_flink, colcount_blink, this.pivot_col);
            this.pivot_col = -1;
            this.rankdef += 1;
        } else {
            // Eliminate pivot. This may require reallocation.
            debug_assert!(pinv.get(this.pivot_row) == -1);
            debug_assert!(qinv.get(this.pivot_col) == -1);
            status = lu_pivot(this);
            if status != BASICLU_OK {
                break;
            }
            pinv.set(this.pivot_row, this.rank);
            qinv.set(this.pivot_col, this.rank);
            this.pivot_col = -1;
            this.pivot_row = -1;
            this.rank += 1;
        }
        if (this.rank + this.rankdef) % 20 == 0
            && luTime() - this.basiclu_time_start > this.basiclu_time_limit
        {
            return BASICLU_WARNING_timeout;
        }
    }
    status
}
