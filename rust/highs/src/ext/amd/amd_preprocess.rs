//! Port of `extern/amd/amd_preprocess.c`.
use super::amd::amd_int;
use super::amd_internal::EMPTY;

/// Sorts, removes duplicate entries, and transposes from the nonzero pattern
/// of a column-form matrix A, to obtain the matrix R.
pub fn Highs_amd_preprocess(
    n: amd_int,
    Ap: &[amd_int],
    Ai: &[amd_int],
    Rp: &mut [amd_int],
    Ri: &mut [amd_int],
    W: &mut [amd_int],
    Flag: &mut [amd_int],
) {
    let n = n as usize;
    for i in 0..n {
        W[i] = 0;
        Flag[i] = EMPTY;
    }
    for j in 0..n {
        for p in Ap[j]..Ap[j + 1] {
            let i = Ai[p as usize] as usize;
            if Flag[i] != j as amd_int {
                W[i] += 1;
                Flag[i] = j as amd_int;
            }
        }
    }
    Rp[0] = 0;
    for i in 0..n {
        Rp[i + 1] = Rp[i] + W[i];
    }
    for i in 0..n {
        W[i] = Rp[i];
        Flag[i] = EMPTY;
    }
    for j in 0..n {
        for p in Ap[j]..Ap[j + 1] {
            let i = Ai[p as usize] as usize;
            if Flag[i] != j as amd_int {
                Ri[W[i] as usize] = j as amd_int;
                W[i] += 1;
                Flag[i] = j as amd_int;
            }
        }
    }
}
