//! Port of `highs/ipm/hipo/factorhighs/Swaps.cpp`, `Swaps.h`.
use super::data_collector::DataCollector;
use crate::ipm::hipo::auxiliary::int_config::Int;

/// Apply swaps to vector x of length n
pub fn permute_with_swaps(x: &mut [f64], swaps: &[Int], n: Int, reverse: bool) {
    let mut step = |i: Int| {
        let s = swaps[i as usize];
        if s != i {
            x.swap(i as usize, s as usize);
        }
    };
    if !reverse {
        for i in 0..n {
            step(i);
        }
    } else {
        for i in (0..n).rev() {
            step(i);
        }
    }
}

/// Exchange rows/cols i and j of symmetric matrix A
pub fn swap_cols(
    uplo: u8,
    n: Int,
    A: &mut [f64],
    lda: Int,
    mut i: Int,
    mut j: Int,
    swaps: &mut [Int],
    sign: &mut [Int],
    data: &DataCollector,
) {
    if i == j {
        return;
    }
    if i > j {
        std::mem::swap(&mut i, &mut j);
    }
    // Row and column spans interleave in the same allocation.
    let index = |r: Int, c: Int| {
        if uplo == b'L' {
            (r.max(c) + r.min(c) * lda) as usize
        } else {
            (r.min(c) + r.max(c) * lda) as usize
        }
    };
    A.swap(index(i, i), index(j, j));
    for k in 0..n {
        if k != i && k != j {
            A.swap(index(k, i), index(k, j));
        }
    }
    sign.swap(i as usize, j as usize);
    swaps[i as usize] = j;
    data.count_swap();
}

/// apply the column swaps to block R
pub fn apply_swaps(swaps: &[Int], nrow: Int, ncol: Int, R: &mut [f64], _data: &DataCollector) {
    for i in 0..ncol {
        let s = swaps[i as usize];
        if s != i {
            // swap col i and col swaps[i]
            for row in R.chunks_exact_mut(ncol as usize).take(nrow as usize) {
                row.swap(i as usize, s as usize);
            }
        }
    }
}
