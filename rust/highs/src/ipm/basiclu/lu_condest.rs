//! Port of `highs/ipm/basiclu/lu_condest.c`.

use super::lu_def::*;

/// Estimate the 1-norm condition number of a triangular matrix stored by
/// columns (each terminated by a negative index), optionally with a separate
/// pivot. Store the norm and the estimate of the inverse norm if given.
pub fn lu_condest(
    m: lu_int,
    Ubegin: P<lu_int>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    pivot: P<f64>,
    perm: P<lu_int>,
    upper: i32,
    work: P<f64>,
    norm: Option<&mut f64>,
    norminv: Option<&mut f64>,
) -> f64 {
    // compute 1-norm of U
    let mut Unorm: f64 = 0.0;
    for j in 0..m {
        let mut colsum = if !pivot.is_null() { pivot[j].abs() } else { 1.0 };
        let mut p = Ubegin[j];
        while Ui[p] >= 0 {
            colsum += Ux[p].abs();
            p += 1;
        }
        Unorm = fmax(Unorm, colsum);
    }

    // estimate 1-norm of U^{-1}
    let Uinvnorm = lu_normest(m, Ubegin, Ui, Ux, pivot, perm, upper, work);

    if let Some(norm) = norm {
        *norm = Unorm;
    }
    if let Some(norminv) = norminv {
        *norminv = Uinvnorm;
    }

    Unorm * Uinvnorm
}

/// Estimate the 1-norm of the inverse of a triangular matrix.
pub fn lu_normest(
    m: lu_int,
    Ubegin: P<lu_int>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    pivot: P<f64>,
    perm: P<lu_int>,
    upper: i32,
    mut work: P<f64>,
) -> f64 {
    let mut x1norm: f64 = 0.0;
    let mut xinfnorm: f64 = 0.0;
    let (kbeg, kend, kinc) = if upper != 0 { (0, m, 1) } else { (m - 1, -1, -1) };
    let mut k = kbeg;
    while k != kend {
        let j = if !perm.is_null() { perm[k] } else { k };
        let mut temp = 0.0;
        let mut p = Ubegin[j];
        loop {
            let i = Ui[p];
            if i < 0 {
                break;
            }
            temp -= work[i] * Ux[p];
            p += 1;
        }
        temp += if temp >= 0.0 { 1.0 } else { -1.0 }; // choose b[i] = 1 or -1
        if !pivot.is_null() {
            temp /= pivot[j];
        }
        work[j] = temp;
        x1norm += temp.abs();
        xinfnorm = fmax(xinfnorm, temp.abs());
        k += kinc;
    }

    let mut y1norm: f64 = 0.0;
    let (kbeg, kend, kinc) = if upper != 0 { (m - 1, -1, -1) } else { (0, m, 1) };
    let mut k = kbeg;
    while k != kend {
        let j = if !perm.is_null() { perm[k] } else { k };
        if !pivot.is_null() {
            work[j] /= pivot[j];
        }
        let temp = work[j];
        let mut p = Ubegin[j];
        loop {
            let i = Ui[p];
            if i < 0 {
                break;
            }
            work[i] -= temp * Ux[p];
            p += 1;
        }
        y1norm += temp.abs();
        k += kinc;
    }

    fmax(y1norm / x1norm, xinfnorm)
}
