//! Port of `highs/ipm/ipx/utils.cc`, `utils.h`.

use super::ipx_internal::*;
use crate::ext::pdqsort::pdqsort::pdqsort_by;

pub fn all_finite(x: &[f64]) -> bool {
    for &xi in x {
        if !xi.is_finite() {
            return false;
        }
    }
    true
}

pub fn onenorm(x: &[f64]) -> f64 {
    let mut norm = 0.0;
    for &xi in x {
        norm += xi.abs();
    }
    norm
}

pub fn twonorm(x: &[f64]) -> f64 {
    let mut norm = 0.0;
    for &xi in x {
        norm += xi * xi;
    }
    norm.sqrt()
}

pub fn infnorm(x: &[f64]) -> f64 {
    let mut norm: f64 = 0.0;
    for &xi in x {
        // std::max(norm, |xi|) keeps norm when they compare equal or xi is NaN
        let a = xi.abs();
        norm = if norm < a { a } else { norm };
    }
    norm
}

pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert!(x.len() == y.len());
    let mut d = 0.0;
    for i in 0..x.len() {
        d += x[i] * y[i];
    }
    d
}

pub fn find_max_abs(x: &[f64]) -> Int {
    let mut xmax = 0.0;
    let mut imax = 0usize;
    for i in 0..x.len() {
        if x[i].abs() > xmax {
            xmax = x[i].abs();
            imax = i;
        }
    }
    imax as Int
}

/// lhs[permuted_index[i]] = rhs[i]
pub fn permute(permuted_index: &[Int], rhs: &[f64], lhs: &mut [f64]) {
    for i in 0..permuted_index.len() {
        lhs[permuted_index[i] as usize] = rhs[i];
    }
}

/// lhs[i] = rhs[permuted_index[i]]
pub fn permute_back(permuted_index: &[Int], rhs: &[f64], lhs: &mut [f64]) {
    for i in 0..permuted_index.len() {
        lhs[i] = rhs[permuted_index[i] as usize];
    }
}

pub fn inverse_perm(perm: &[Int]) -> Vec<Int> {
    let mut invperm = vec![0 as Int; perm.len()];
    for i in 0..perm.len() {
        invperm[perm[i] as usize] = i as Int;
    }
    invperm
}

/// The permutation that sorts values (ascending, or descending if reverse),
/// ties broken by index. Identity if values is None.
pub fn sortperm(m: Int, values: Option<&[f64]>, reverse: bool) -> Vec<Int> {
    let mut perm: Vec<Int> = (0..m).collect();
    let Some(values) = values else { return perm };
    // std::make_pair(values[i], i) compared with < or >: lexicographic on
    // (value, index), with the value compared by operator< on doubles.
    let less = |i: Int, j: Int| {
        let (a, b) = (values[i as usize], values[j as usize]);
        a < b || (!(b < a) && i < j)
    };
    if reverse {
        pdqsort_by(&mut perm, |&i, &j| less(j, i));
    } else {
        pdqsort_by(&mut perm, |&i, &j| less(i, j));
    }
    perm
}
