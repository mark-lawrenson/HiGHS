//! Port of `extern/metis/libmetis/macros.h`.
use crate::ext::metis::metis::idx_t;

/// gets the appropriate option value
#[inline]
pub fn GETOPTION(options: Option<&[idx_t]>, idx: usize, defval: idx_t) -> idx_t {
    match options {
        Some(o) if o[idx] != -1 => o[idx],
        _ => defval,
    }
}

/// converts a user provided ufactor into a real ubfactor (in double)
#[inline]
pub fn I2RUBFACTOR(ufactor: idx_t) -> f64 {
    1.0 + 0.001 * ufactor as f64
}

/// ListInsert / BNDInsert: insert i into a direct access list
#[inline]
pub fn BNDInsert(n: &mut idx_t, lind: &mut [idx_t], lptr: &mut [idx_t], i: idx_t) {
    lind[*n as usize] = i;
    lptr[i as usize] = *n;
    *n += 1;
}

/// ListDelete / BNDDelete: remove i from a direct access list
#[inline]
pub fn BNDDelete(n: &mut idx_t, lind: &mut [idx_t], lptr: &mut [idx_t], i: idx_t) {
    *n -= 1;
    lind[lptr[i as usize] as usize] = lind[*n as usize];
    lptr[lind[*n as usize] as usize] = lptr[i as usize];
    lptr[i as usize] = -1;
}
