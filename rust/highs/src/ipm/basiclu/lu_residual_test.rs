//! Port of `highs/ipm/basiclu/lu_residual_test.c`.

use super::lu_def::*;
use super::lu_internal::lu;
use super::lu_matrix_norm::lu_matrix_norm;

fn lu_onenorm(m: lu_int, x: P<f64>) -> f64 {
    let mut d = 0.0;
    for i in 0..m {
        d += x[i].abs();
    }
    d
}

/// Stability test of a fresh LU factorization: the relative residuals of
/// one forward and one transposed solve with a right-hand side of +-1.
pub fn lu_residual_test(
    this: &mut lu,
    Bbegin: P<lu_int>,
    Bend: P<lu_int>,
    Bi: P<lu_int>,
    Bx: P<f64>,
) {
    let m = this.m;
    let rank = this.rank;
    let p = this.p;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let Lbegin_p = this.Lbegin_p;
    let Ltbegin_p = this.Ltbegin_p;
    let Ubegin = this.Ubegin;
    let row_pivot = this.row_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let mut rhs = this.work0;
    let mut lhs = this.work1;

    debug_assert!(this.nupdate == 0);

    // Residual test with lhs = B\rhs: construct rhs = +-1 such that the
    // entries of the solution with L grow.
    for k in 0..m {
        let mut d = 0.0;
        let mut pos = Ltbegin_p[k];
        loop {
            let i = Lindex[pos];
            if i < 0 {
                break;
            }
            d += lhs[i] * Lvalue[pos];
            pos += 1;
        }
        let ipivot = p[k];
        rhs[ipivot] = if d <= 0.0 { 1.0 } else { -1.0 };
        lhs[ipivot] = rhs[ipivot] - d;
    }
    for k in (0..m).rev() {
        let ipivot = pivotrow[k];
        lhs[ipivot] /= row_pivot[ipivot];
        let d = lhs[ipivot];
        let mut pos = Ubegin[ipivot];
        loop {
            let i = Uindex[pos];
            if i < 0 {
                break;
            }
            lhs[i] -= d * Uvalue[pos];
            pos += 1;
        }
    }

    // rhs -= B*lhs
    for k in 0..rank {
        let ipivot = pivotrow[k];
        let jpivot = pivotcol[k];
        let d = lhs[ipivot];
        for pos in Bbegin[jpivot]..Bend[jpivot] {
            rhs[Bi[pos]] -= d * Bx[pos];
        }
    }
    for k in rank..m {
        let ipivot = pivotrow[k];
        rhs[ipivot] -= lhs[ipivot];
    }

    let norm_ftran = lu_onenorm(m, lhs);
    let norm_ftran_res = lu_onenorm(m, rhs);

    // Residual test with lhs = B'\rhs.
    for k in 0..m {
        let ipivot = pivotrow[k];
        let mut d = 0.0;
        let mut pos = Ubegin[ipivot];
        loop {
            let i = Uindex[pos];
            if i < 0 {
                break;
            }
            d += lhs[i] * Uvalue[pos];
            pos += 1;
        }
        rhs[ipivot] = if d <= 0.0 { 1.0 } else { -1.0 };
        lhs[ipivot] = (rhs[ipivot] - d) / row_pivot[ipivot];
    }
    for k in (0..m).rev() {
        let mut d = 0.0;
        let mut pos = Lbegin_p[k];
        loop {
            let i = Lindex[pos];
            if i < 0 {
                break;
            }
            d += lhs[i] * Lvalue[pos];
            pos += 1;
        }
        lhs[p[k]] -= d;
    }

    // rhs -= B'*lhs
    for k in 0..rank {
        let ipivot = pivotrow[k];
        let jpivot = pivotcol[k];
        let mut d = 0.0;
        for pos in Bbegin[jpivot]..Bend[jpivot] {
            d += lhs[Bi[pos]] * Bx[pos];
        }
        rhs[ipivot] -= d;
    }
    for k in rank..m {
        let ipivot = pivotrow[k];
        rhs[ipivot] -= lhs[ipivot];
    }

    let norm_btran = lu_onenorm(m, lhs);
    let norm_btran_res = lu_onenorm(m, rhs);

    lu_matrix_norm(this, Bbegin, Bend, Bi, Bx);
    debug_assert!(this.onenorm > 0.0);
    debug_assert!(this.infnorm > 0.0);
    this.residual_test = fmax(
        norm_ftran_res / (m as f64 + this.onenorm * norm_ftran),
        norm_btran_res / (m as f64 + this.infnorm * norm_btran),
    );

    // rhs is a workspace that must be zero on exit
    for i in 0..m {
        rhs[i] = 0.0;
    }
}
