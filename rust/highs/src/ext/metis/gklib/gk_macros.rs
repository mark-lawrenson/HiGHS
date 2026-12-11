//! Port of `extern/metis/GKlib/gk_macros.h`: the macros METIS uses.
use crate::ext::metis::metis::idx_t;

/// MAKECSR(i, n, a)
#[inline]
pub fn MAKECSR(n: idx_t, a: &mut [idx_t]) {
    let n = n as usize;
    for i in 1..n {
        a[i] += a[i - 1];
    }
    let mut i = n;
    while i > 0 {
        a[i] = a[i - 1];
        i -= 1;
    }
    a[0] = 0;
}

/// SHIFTCSR(i, n, a)
#[inline]
pub fn SHIFTCSR(n: idx_t, a: &mut [idx_t]) {
    let mut i = n as usize;
    while i > 0 {
        a[i] = a[i - 1];
        i -= 1;
    }
    a[0] = 0;
}

/// gk_max(a, b) for integers: ((a) >= (b) ? (a) : (b))
#[inline]
pub fn gk_max(a: idx_t, b: idx_t) -> idx_t {
    if a >= b { a } else { b }
}

/// gk_min(a, b) for integers: ((a) >= (b) ? (b) : (a))
#[inline]
pub fn gk_min(a: idx_t, b: idx_t) -> idx_t {
    if a >= b { b } else { a }
}
