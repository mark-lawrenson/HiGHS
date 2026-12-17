//! Port of `extern/amd/amd_internal.h`.
use super::amd::amd_int;

pub const EMPTY: amd_int = -1;

#[inline]
pub fn FLIP(i: amd_int) -> amd_int {
    -i - 2
}

#[inline]
pub fn UNFLIP(i: amd_int) -> amd_int {
    if i < EMPTY { FLIP(i) } else { i }
}
