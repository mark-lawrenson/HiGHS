//! Port of `highs/ipm/hipo/factorhighs/Swaps.cpp`, `Swaps.h`.
#![allow(clippy::missing_safety_doc)]
use super::call_and_time_blas::callAndTime_dswap;
use super::data_collector::DataCollector;
use crate::ipm::hipo::auxiliary::int_config::Int;

/// Apply swaps to vector x of length n
pub unsafe fn permute_with_swaps(x: *mut f64, swaps: *const Int, n: Int, reverse: bool) {
    unsafe {
        let mut step = |i: Int| {
            let s = *swaps.offset(i as isize);
            if s != i {
                std::ptr::swap(x.offset(i as isize), x.offset(s as isize));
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
}

/// Exchange rows/cols i and j of symmetric matrix A
pub unsafe fn swap_cols(
    uplo: u8,
    n: Int,
    A: *mut f64,
    lda: Int,
    mut i: Int,
    mut j: Int,
    swaps: *mut Int,
    sign: *mut Int,
    data: &DataCollector,
) {
    if i == j {
        return;
    }
    if i > j {
        std::mem::swap(&mut i, &mut j);
    }
    let a = |k: Int| unsafe { A.offset(k as isize) };
    unsafe {
        // swap diagonal elements
        std::ptr::swap(a(i + i * lda), a(j + j * lda));

        // swap rest of rows/cols
        if uplo == b'L' {
            callAndTime_dswap(i, a(i), lda, a(j), lda, data);
            callAndTime_dswap(n - j - 1, a(j + 1 + i * lda), 1, a(j + 1 + j * lda), 1, data);
            callAndTime_dswap(j - i - 1, a(i + 1 + i * lda), 1, a(j + (i + 1) * lda), lda, data);
        } else {
            callAndTime_dswap(i, a(i * lda), 1, a(j * lda), 1, data);
            callAndTime_dswap(n - j - 1, a(i + (j + 1) * lda), lda, a(j + (j + 1) * lda), lda, data);
            callAndTime_dswap(j - i - 1, a(i + (i + 1) * lda), lda, a(i + 1 + j * lda), 1, data);
        }

        // swap pivot sign
        std::ptr::swap(sign.offset(i as isize), sign.offset(j as isize));

        // keep track of order of swaps
        *swaps.offset(i as isize) = j;
    }
    data.count_swap();
}

/// apply the column swaps to block R
pub unsafe fn apply_swaps(swaps: *const Int, nrow: Int, ncol: Int, R: *mut f64, data: &DataCollector) {
    unsafe {
        for i in 0..ncol {
            let s = *swaps.offset(i as isize);
            if s != i {
                // swap col i and col swaps[i]
                callAndTime_dswap(nrow, R.offset(i as isize), ncol, R.offset(s as isize), ncol, data);
            }
        }
    }
}
