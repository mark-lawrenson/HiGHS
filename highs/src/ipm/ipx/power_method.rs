//! Port of `highs/ipm/ipx/power_method.h`.

use super::ipx_internal::*;
use super::utils::twonorm;

/// `PowerMethod(func, v)`: estimates the largest eigenvalue of the symmetric
/// positive semidefinite operator func, leaving its eigenvector in v.
pub fn power_method<F: FnMut(&[f64], &mut [f64])>(mut func: F, v: &mut Vector) -> f64 {
    let maxiter: Int = 100;
    let tol = 1e-3;
    let dim = v.len();
    let mut fv = vec![0.0; dim];

    // Starting vector with distinct entries, normalized.
    for i in 0..dim {
        v[i] = 1.0 + 1.0 / (i + 1) as f64;
    }
    let nrm = twonorm(v);
    for x in v.iter_mut() {
        *x /= nrm;
    }
    let mut lambda = 0.0;
    let mut iter: Int = 0;
    while {
        let go = iter < maxiter;
        iter += 1;
        go
    } {
        func(v, &mut fv);
        let lambda_old = lambda;
        lambda = twonorm(&fv);
        for i in 0..dim {
            v[i] = fv[i] / lambda;
        }
        if (lambda - lambda_old).abs() <= tol * lambda {
            break;
        }
    }
    lambda
}
