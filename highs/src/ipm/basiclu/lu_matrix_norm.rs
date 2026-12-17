//! Port of `highs/ipm/basiclu/lu_matrix_norm.c`.

use super::lu_def::*;
use super::lu_internal::lu;

/// 1-norm and inf-norm of the basis matrix after factorization, with the
/// dependent columns replaced by unit columns.
pub fn lu_matrix_norm(
    this: &mut lu,
    Bbegin: View<'_, lu_int>,
    Bend: View<'_, lu_int>,
    Bi: View<'_, lu_int>,
    Bx: View<'_, f64>,
) {
    let m = this.m;
    let rank = this.rank;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let rowsum = this.work1;

    debug_assert!(this.nupdate == 0);

    for i in 0..m {
        rowsum.set(i, 0.0);
    }
    let mut onenorm: f64 = 0.0;
    let mut infnorm: f64 = 0.0;
    for k in 0..rank {
        let jpivot = pivotcol.get(k);
        let mut colsum = 0.0;
        for pos in Bbegin.get(jpivot)..Bend.get(jpivot) {
            colsum += Bx.get(pos).abs();
            rowsum.set(Bi.get(pos), rowsum.get(Bi.get(pos)) + (Bx.get(pos).abs()));
        }
        onenorm = fmax(onenorm, colsum);
    }
    for k in rank..m {
        let ipivot = pivotrow.get(k);
        rowsum.set(ipivot, rowsum.get(ipivot) + (1.0));
        onenorm = fmax(onenorm, 1.0);
    }
    for i in 0..m {
        infnorm = fmax(infnorm, rowsum.get(i));
    }

    this.onenorm = onenorm;
    this.infnorm = infnorm;
}
