//! Port of `highs/ipm/basiclu/lu_matrix_norm.c`.

use super::lu_def::*;
use super::lu_internal::lu;

/// 1-norm and inf-norm of the basis matrix after factorization, with the
/// dependent columns replaced by unit columns.
pub fn lu_matrix_norm(
    this: &mut lu,
    Bbegin: P<lu_int>,
    Bend: P<lu_int>,
    Bi: P<lu_int>,
    Bx: P<f64>,
) {
    let m = this.m;
    let rank = this.rank;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let mut rowsum = this.work1;

    debug_assert!(this.nupdate == 0);

    for i in 0..m {
        rowsum[i] = 0.0;
    }
    let mut onenorm: f64 = 0.0;
    let mut infnorm: f64 = 0.0;
    for k in 0..rank {
        let jpivot = pivotcol[k];
        let mut colsum = 0.0;
        for pos in Bbegin[jpivot]..Bend[jpivot] {
            colsum += Bx[pos].abs();
            rowsum[Bi[pos]] += Bx[pos].abs();
        }
        onenorm = fmax(onenorm, colsum);
    }
    for k in rank..m {
        let ipivot = pivotrow[k];
        rowsum[ipivot] += 1.0;
        onenorm = fmax(onenorm, 1.0);
    }
    for i in 0..m {
        infnorm = fmax(infnorm, rowsum[i]);
    }

    this.onenorm = onenorm;
    this.infnorm = infnorm;
}
