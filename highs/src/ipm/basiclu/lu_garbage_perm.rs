//! Port of `highs/ipm/basiclu/lu_garbage_perm.c`.

use super::lu_def::*;
use super::lu_internal::lu;

/// The sequence of row and column pivots (pivotrow, pivotcol) is appended to by
/// every update. Remove all but the last occurrence of each column index.
pub fn lu_garbage_perm(this: &mut lu) {
    let m = this.m;
    let pivotlen = this.pivotlen;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let marked = this.marked;

    if pivotlen > m {
        this.marker += 1;
        let marker = this.marker;
        let mut put = pivotlen;
        let mut get = pivotlen - 1;
        while get >= 0 {
            let j = pivotcol.get(get);
            if marked.get(j) != marker {
                marked.set(j, marker);
                put -= 1;
                pivotcol.set(put, j);
                pivotrow.set(put, pivotrow.get(get));
            }
            get -= 1;
        }
        debug_assert!(put + m == pivotlen);
        pivotcol.copy_from(pivotcol.tail(put), m);
        pivotrow.copy_from(pivotrow.tail(put), m);
        this.pivotlen = m;
    }
}
