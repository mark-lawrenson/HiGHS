//! Port of `extern/amd/amd_valid.c`.
use super::amd::*;
use super::amd_internal::EMPTY;

/// Checks if a column-form matrix is valid or not.
pub fn Highs_amd_valid(n_row: amd_int, n_col: amd_int, Ap: &[amd_int], Ai: &[amd_int]) -> i32 {
    let mut result = AMD_OK;
    if n_row < 0 || n_col < 0 {
        return AMD_INVALID;
    }
    let nz = Ap[n_col as usize];
    if Ap[0] != 0 || nz < 0 {
        return AMD_INVALID;
    }
    for j in 0..n_col as usize {
        let p1 = Ap[j];
        let p2 = Ap[j + 1];
        if p1 > p2 {
            return AMD_INVALID;
        }
        let mut ilast = EMPTY;
        for p in p1..p2 {
            let i = Ai[p as usize];
            if i < 0 || i >= n_row {
                return AMD_INVALID;
            }
            if i <= ilast {
                result = AMD_OK_BUT_JUMBLED;
            }
            ilast = i;
        }
    }
    result
}
