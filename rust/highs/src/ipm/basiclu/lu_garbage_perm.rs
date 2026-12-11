//! Port of `highs/ipm/basiclu/lu_garbage_perm.c`.

use super::lu_def::*;
use super::lu_internal::lu;

/// The sequence of row and column pivots (pivotrow, pivotcol) is appended to by
/// every update. Remove all but the last occurrence of each column index.
pub fn lu_garbage_perm(this: &mut lu) {
    let m = this.m;
    let pivotlen = this.pivotlen;
    let mut pivotcol = this.pivotcol;
    let mut pivotrow = this.pivotrow;
    let mut marked = this.marked;

    if pivotlen > m {
        this.marker += 1;
        let marker = this.marker;
        let mut put = pivotlen;
        let mut get = pivotlen - 1;
        while get >= 0 {
            let j = pivotcol[get];
            if marked[j] != marker {
                marked[j] = marker;
                put -= 1;
                pivotcol[put] = j;
                pivotrow[put] = pivotrow[get];
            }
            get -= 1;
        }
        debug_assert!(put + m == pivotlen);
        pivotcol.copy_from(pivotcol.add(put), m);
        pivotrow.copy_from(pivotrow.add(put), m);
        this.pivotlen = m;
    }
}
