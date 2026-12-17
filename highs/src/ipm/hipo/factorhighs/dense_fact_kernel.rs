//! Port of `highs/ipm/hipo/factorhighs/DenseFactKernel.cpp`.
#![allow(clippy::too_many_arguments)]
use super::call_and_time_blas::*;
use super::data_collector::DataCollector;
use super::factor_highs_options::FHoptions;
use super::factor_highs_settings::kAlphaBK;
use super::return_values::*;
use super::swaps::swap_cols;
use crate::ipm::hipo::auxiliary::int_config::Int;

macro_rules! at {
    ($a:expr, $k:expr) => {
        $a[($k) as usize]
    };
}

/// Given the symmetric matrix A, of size nxn, accessed with leading
/// dimension lda, in upper triangular format, ignoring rows 0:j-1, find the
/// maximum in row/col m.
fn max_in_col(j: Int, n: Int, m: Int, A: &[f64], lda: Int) -> (Int, f64) {
    let mut maxval = -1.0;
    let mut r: Int = -1;
    // scan column m, rows j:m-1
    for row in j..m {
        let val = at!(A, row + lda * m).abs();
        if val > maxval {
            maxval = val;
            r = row;
        }
    }
    // scan row m, columns m+1:n
    for col in m + 1..n {
        let val = at!(A, m + lda * col).abs();
        if val > maxval {
            maxval = val;
            r = col;
        }
    }
    (r, maxval)
}

/// apply static regularisation
fn static_reg(pivot: &mut f64, mut sign: Int, options: &FHoptions, totalreg: &mut f64) {
    let old_pivot = *pivot;
    if sign == 0 {
        sign = if *pivot > 0.0 { 1 } else { -1 };
    }
    if sign > 0 {
        *pivot += options.reg_p;
    } else {
        *pivot -= options.reg_d;
    }
    *totalreg = *pivot - old_pivot;
}

/// Bunch-Kaufman pivoting within a block of the supernode (Schenk, Gartner,
/// ETNA 2006), for upper triangular A. Returns true if a 2x2 pivot should be
/// used. Columns may be swapped and pivots regularised.
fn block_bunch_kaufman(
    j: Int,
    n: Int,
    A: &mut [f64],
    lda: Int,
    swaps: &mut [Int],
    sign: &mut [Int],
    thresh: f64,
    options: &FHoptions,
    totalreg: &mut [f64],
    data: &DataCollector,
) -> bool {
    let mut flag_2x2 = false;

    // Find largest diagonal entry in the residual part of the block
    let mut ind_max_diag: Int = -1;
    let mut max_diag = -1.0;
    for i in j..n {
        let val = at!(A, i + lda * i).abs();
        if val > max_diag {
            max_diag = val;
            ind_max_diag = i;
        }
    }
    // Every diagonal entry left is NaN: leave the pivot to the kernel, which
    // rejects it
    if ind_max_diag < 0 {
        return false;
    }
    debug_assert!(ind_max_diag >= j);

    // put column with max pivot as first column
    swap_cols(b'U', n, A, lda, j, ind_max_diag, swaps, sign, data);

    // Max in column j of diagonal block
    let res = max_in_col(j, n, j, A, lda);
    let gamma_j = res.1;
    let r = res.0;
    let sj = at!(sign, j);
    let sign_j: Int = if sj != 0 {
        sj
    } else if at!(A, j + lda * j) > 0.0 {
        1
    } else {
        -1
    };
    let Ajj = if sign_j > 0 {
        at!(A, j + lda * j) + options.reg_d
    } else {
        at!(A, j + lda * j) - options.reg_p
    };

    let sjf = sign_j as f64;
    // std::max of C++: a NaN first argument is kept, so a NaN pivot stays NaN
    // and the kernel rejects it
    let max_jj = if Ajj.abs() < gamma_j { gamma_j } else { Ajj.abs() };
    // r < 0 when no entry off the diagonal is a number, so there is no other
    // pivot to choose
    if r < 0 || max_jj <= thresh || sjf * Ajj < 0.0 || j == n - 1 {
        // Must accept current pivot
        let old_pivot = at!(A, j + lda * j);
        static_reg(&mut at!(A, j + lda * j), sign_j, options, &mut at!(totalreg, j));
        if sjf * at!(A, j + lda * j) < 0.0 {
            data.set_wrong_sign(at!(A, j + lda * j));
        }
        if max_jj < thresh {
            // perturbe pivot
            at!(A, j + lda * j) = sjf * thresh;
            data.count_reg_piv();
        }
        at!(totalreg, j) = at!(A, j + lda * j) - old_pivot;
        data.set_max_reg(at!(totalreg, j).abs());
    } else {
        // Max in column r of diagonal block
        debug_assert!(r >= 0);
        let res = max_in_col(j, n, r, A, lda);
        let gamma_r = res.1;
        let sr = at!(sign, r);
        let sign_r: Int = if sr != 0 {
            sr
        } else if at!(A, r + lda * r) > 0.0 {
            1
        } else {
            -1
        };
        let Arr = if sign_r > 0 {
            at!(A, r + lda * r) + options.reg_p
        } else {
            at!(A, r + lda * r) - options.reg_d
        };

        if Ajj.abs() >= kAlphaBK * gamma_j || Ajj.abs() * gamma_r >= kAlphaBK * gamma_j * gamma_j {
            // Accept current pivot
            static_reg(&mut at!(A, j + lda * j), sign_j, options, &mut at!(totalreg, j));
            if sjf * at!(A, j + lda * j) < 0.0 {
                data.set_wrong_sign(at!(A, j + lda * j));
            }
        } else if Arr.abs() >= kAlphaBK * gamma_r {
            // Use pivot r
            swap_cols(b'U', n, A, lda, j, r, swaps, sign, data);
            static_reg(&mut at!(A, j + lda * j), sign_j, options, &mut at!(totalreg, j));
            if sjf * at!(A, j + lda * j) < 0.0 {
                data.set_wrong_sign(at!(A, j + lda * j));
            }
        } else {
            // Use 2x2 pivot (j,r)
            let sj1 = at!(sign, j + 1);
            let sign_jp1: Int = if sj1 != 0 {
                sj1
            } else if at!(A, j + 1 + lda * (j + 1)) > 0.0 {
                1
            } else {
                -1
            };
            swap_cols(b'U', n, A, lda, j + 1, r, swaps, sign, data);
            flag_2x2 = true;
            static_reg(&mut at!(A, j + lda * j), sign_j, options, &mut at!(totalreg, j));
            static_reg(
                &mut at!(A, j + 1 + lda * (j + 1)),
                sign_jp1,
                options,
                &mut at!(totalreg, j + 1),
            );
            if sjf * at!(A, j + lda * j) < 0.0 {
                data.set_wrong_sign(at!(A, j + lda * j));
            }
            if sign_jp1 as f64 * at!(A, j + 1 + lda * (j + 1)) < 0.0 {
                data.set_wrong_sign(at!(A, j + 1 + lda * (j + 1)));
            }
        }
    }
    flag_2x2
}

/// Factorisation kernel. Matrix A is in format F.
/// BLAS calls: dscal, dcopy, dger
pub fn dense_fact_k(
    uplo: u8,
    n: Int,
    A: &mut [f64],
    lda: Int,
    pivot_sign: &mut [Int],
    thresh: f64,
    totalreg: &mut [f64],
    swaps: &mut [Int],
    pivot_2x2: &mut [f64],
    data: &DataCollector,
    options: &FHoptions,
) -> Int {
    // check input
    if n < 0 || lda < n {
        return kRetInvalidInput;
    }
    // quick return
    if n == 0 {
        return kRetOk;
    }

    if uplo == b'L' {
        panic!("denseFactK: uplo L is not supported, as in the C++");
    }

    // initialise order of pivots
    for i in 0..n {
        at!(swaps, i) = i;
    }

    // allocate space for copy of col(s)
    let mut temp = vec![0.0f64; (n - 1) as usize];
    let mut temp2 = vec![0.0f64; (n - 1) as usize];
    let tp = &mut temp[..];
    let mut scaled = vec![0.; (n - 1) as usize];
    let tp2 = &mut temp2[..];

    let mut step: Int;
    let mut j: Int = 0;
    while j < n {
        let mut flag_2x2 = false;
        if options.pivoting {
            flag_2x2 = block_bunch_kaufman(j, n, A, lda, swaps, pivot_sign, thresh, options, totalreg, data);
        }

        // cannot do 2x2 pivoting on last column
        debug_assert!(j < n - 1 || !flag_2x2);

        if !flag_2x2 {
            // 1x1 pivots
            step = 1;

            // diagonal element
            let mut Ajj = at!(A, j + lda * j);
            if Ajj.is_nan() {
                return kRetInvalidPivot;
            }

            // add regularisation
            static_reg(&mut Ajj, at!(pivot_sign, j), options, &mut at!(totalreg, j));
            if !options.pivoting {
                // add static regularisation
                static_reg(&mut Ajj, at!(pivot_sign, j), options, &mut at!(totalreg, j));
                data.set_max_reg(at!(totalreg, j).abs());
            }

            // save reciprocal of pivot
            at!(A, j + lda * j) = 1.0 / Ajj;

            let M = n - j - 1;
            if M > 0 {
                let row = &mut A[(j + (j + 1) * lda) as usize..];
                // make copy of row
                callAndTime_dcopy(M, row, lda, tp, 1, data);
                // scale row j
                callAndTime_dscal(M, 1.0 / Ajj, row, lda, data);
                // update rest of the matrix
                // The scaled row interleaves the trailing matrix. Gather it
                // before borrowing that matrix for the rank-one update.
                callAndTime_dcopy(M, row, lda, &mut scaled, 1, data);
                callAndTime_dger(
                    M,
                    M,
                    -1.0,
                    tp,
                    1,
                    &scaled,
                    1,
                    &mut A[(j + 1 + (j + 1) * lda) as usize..],
                    lda,
                    data,
                );
            }
        } else {
            // 2x2 pivots
            step = 2;

            // diagonal pivot elements
            let d1 = at!(A, j + lda * j);
            let d2 = at!(A, j + 1 + lda * (j + 1));
            if d1.is_nan() || d2.is_nan() {
                return kRetInvalidPivot;
            }

            // off-diagonal pivot element
            let offd = at!(A, j + lda * (j + 1));
            at!(A, j + lda * (j + 1)) = 0.0;

            // compute coefficients of 2x2 inverse
            let denom = d1 * d2 - offd * offd;
            let i_d1 = d2 / denom;
            let i_d2 = d1 / denom;
            let i_off = -offd / denom;

            // save them in place of pivots
            at!(A, j + lda * j) = i_d1;
            at!(A, j + 1 + lda * (j + 1)) = i_d2;
            at!(pivot_2x2, j) = i_off;

            let M = n - j - 2;
            if M > 0 {
                let r1 = (j + (j + 2) * lda) as usize;
                let r2 = r1 + 1;

                // make a copy of first row
                callAndTime_dcopy(M, &mut A[r1..], lda, tp, 1, data);
                // make a copy of second row
                callAndTime_dcopy(M, &mut A[r2..], lda, tp2, 1, data);

                // solve rows j,j+1
                callAndTime_dscal(M, i_d1, &mut A[r1..], lda, data);
                callAndTime_daxpy(M, i_off, tp2, 1, &mut A[r1..], lda, data);
                callAndTime_dscal(M, i_d2, &mut A[r2..], lda, data);
                callAndTime_daxpy(M, i_off, tp, 1, &mut A[r2..], lda, data);

                // update rest of the matrix
                for (row, original) in [(r1, &*tp), (r2, &*tp2)] {
                    callAndTime_dcopy(M, &A[row..], lda, &mut scaled, 1, data);
                    callAndTime_dger(
                        M,
                        M,
                        -1.0,
                        original,
                        1,
                        &scaled,
                        1,
                        &mut A[(j + 2 + (j + 2) * lda) as usize..],
                        lda,
                        data,
                    );
                }
            }
            data.count_2x2();
        }
        j += step;
    }
    kRetOk
}
