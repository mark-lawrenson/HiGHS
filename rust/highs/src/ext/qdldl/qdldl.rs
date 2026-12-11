//! Port of `extern/qdldl/qdldl.cpp`, `extern/qdldl/qdldl.h` and
//! `extern/HighsQdldl.h`: elimination tree and up-looking LDL^T kernels
//! adapted from QDLDL (Apache-2.0; see qdldl.h for the notice and changes).
use crate::util::highs_int::HighsInt;

/// Elimination tree (parent) and column counts of L, including the diagonal,
/// of the n-by-n upper triangular matrix (ptr, rows). work has size n.
pub fn Highs_qdldl_etree(
    n: HighsInt,
    ptr: &[HighsInt],
    rows: &[HighsInt],
    parent: &mut [HighsInt],
    colcount: &mut [i64],
    work: &mut [HighsInt],
) {
    for i in 0..n as usize {
        parent[i] = -1;
        colcount[i] = 1;
        work[i] = 0;
    }

    for col in 0..n {
        work[col as usize] = col;
        for el in ptr[col as usize]..ptr[col as usize + 1] {
            let mut row = rows[el as usize];
            while work[row as usize] != col {
                if parent[row as usize] < 0 {
                    parent[row as usize] = col;
                }
                colcount[row as usize] += 1;
                work[row as usize] = col;
                row = parent[row as usize];
            }
        }
    }
}

/// Computes row `row` of L from column `row` of the upper triangular matrix
/// (ptr, rows, val), given rows 0..row-1 of L. Returns the pivot d of the row.
pub fn Highs_qdldl_factor_row(
    row: HighsInt,
    ptr: &[HighsInt],
    rows: &[HighsInt],
    val: &[f64],
    parent: &[HighsInt],
    ptrL: &[i64],
    rowsL: &mut [HighsInt],
    valL: &mut [f64],
    next: &mut [i64],
    mark: &mut [u8],
    stack: &mut [HighsInt],
    revpattern: &mut [HighsInt],
    x: &mut [f64],
    work: &mut i64,
) -> f64 {
    let r = row as usize;
    // Sparsity pattern of the row of L, by traversing the row subtree.
    let mut rowcount: usize = 0;
    for el in ptr[r]..ptr[r + 1] {
        let mut i = rows[el as usize];
        let mut top: usize = 0;

        debug_assert!(i <= row);

        while i >= 0 && i < row && mark[i as usize] == 0 {
            mark[i as usize] = 1;
            stack[top] = i;
            top += 1;
            i = parent[i as usize];
        }

        while top > 0 {
            top -= 1;
            revpattern[rowcount] = stack[top];
            rowcount += 1;
        }
    }

    // Values of the row of L: l = Dinv * L^-1 * b, computed in x.
    x[r] = 0.0;
    for el in ptr[r]..ptr[r + 1] {
        x[rows[el as usize] as usize] = val[el as usize];
    }
    let mut d = x[r];
    x[r] = 0.0;

    for i in 0..rowcount {
        let col = revpattern[rowcount - 1 - i] as usize;

        let value = x[col];
        x[col] = 0.0;
        debug_assert!(rowsL[ptrL[col] as usize] == col as HighsInt);
        for el in ptrL[col] + 1..next[col] {
            x[rowsL[el as usize] as usize] -= valL[el as usize] * value;
        }
        *work += next[col] - ptrL[col];

        let Dinv = valL[ptrL[col] as usize];
        let nc = next[col] as usize;
        rowsL[nc] = row;
        valL[nc] = value * Dinv;

        d -= value * valL[nc];
        next[col] += 1;

        mark[col] = 0;
    }

    d
}
