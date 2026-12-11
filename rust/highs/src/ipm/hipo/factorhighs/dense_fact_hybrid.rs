//! Port of `highs/ipm/hipo/factorhighs/DenseFactHybrid.cpp`.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use super::call_and_time_blas::*;
use super::data_collector::DataCollector;
use super::dense_fact_kernel::dense_fact_k;
use super::dgemm_parallel::dgemm_parallel;
use super::factor_highs_options::FHoptions;
use super::return_values::*;
use super::swaps::{apply_swaps, permute_with_swaps};
use crate::ipm::hipo::auxiliary::auxiliary::get_diag_start;
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};

/// Dense partial factorisation, in "hybrid formats": the first k columns of
/// the n-by-n frontal matrix A are factorised, and the Schur complement is
/// added to B (format 'H'), or through a buffer (format 'P').
pub unsafe fn dense_fact_fh(
    format: u8,
    n: Int,
    k: Int,
    A: *mut f64,
    B: *mut f64,
    pivot_sign: *const Int,
    thresh: f64,
    totalreg: *mut f64,
    swaps: *mut Int,
    pivot_2x2: *mut f64,
    data: &DataCollector,
    options: &FHoptions,
) -> Int {
    if n < 0 || k < 0 || A.is_null() || (k < n && B.is_null()) {
        return kRetInvalidInput;
    }
    if n == 0 {
        return kRetOk;
    }

    let nb = options.nb;
    let n_blocks = (k - 1) / nb + 1;
    let mut diag_start: Vec<Int64> = vec![0; n_blocks as usize];
    get_diag_start(n, k, nb, n_blocks, &mut diag_start, false);

    let mut T = vec![0.0f64; (n * nb) as usize];
    let ns = n - k;
    let s_blocks = (ns - 1) / nb + 1;
    let mut schur_buf: Vec<f64> = Vec::new();
    if format == b'P' {
        schur_buf.resize((ns * nb) as usize, 0.0);
    }

    unsafe {
        for j in 0..n_blocks {
            if j % 8 == 1 && options.stop_requested() {
                return kRetGeneric;
            }

            let jb = nb.min(k - nb * j);
            let this_diag_size = jb * jb;

            let D = A.offset(diag_start[j as usize] as isize);
            let M = n - nb * j - jb;
            let R_pos = diag_start[j as usize] + this_diag_size as Int64;
            let R = A.offset(R_pos as isize);

            let regul_current = totalreg.offset((j * nb) as isize);
            let mut pivot_sign_current: Vec<Int> =
                std::slice::from_raw_parts(pivot_sign.offset((j * nb) as isize), jb as usize).to_vec();
            let swaps_current = swaps.offset((j * nb) as isize);
            let pivot_2x2_current = pivot_2x2.offset((j * nb) as isize);

            let info = dense_fact_k(
                b'U',
                jb,
                D,
                jb,
                pivot_sign_current.as_mut_ptr(),
                thresh,
                regul_current,
                swaps_current,
                pivot_2x2_current,
                data,
                options,
            );
            if info != 0 {
                return info;
            }

            if options.pivoting {
                apply_swaps(swaps_current, M, jb, R, data);
                permute_with_swaps(regul_current, swaps_current, jb, true);
            }

            if M > 0 {
                callAndTime_dtrsm(b'L', b'U', b'T', b'U', jb, M, 1.0, D, jb, R, jb, data);
                callAndTime_dcopy(jb * M, R, 1, T.as_mut_ptr(), 1, data);

                let mut step: Int;
                let mut col: Int = 0;
                while col < jb {
                    if *pivot_2x2_current.offset(col as isize) == 0.0 {
                        step = 1;
                        callAndTime_dscal(M, *D.offset((col + jb * col) as isize), R.offset(col as isize), jb, data);
                    } else {
                        step = 2;
                        let c1 = R.offset(col as isize);
                        let c2 = R.offset((col + 1) as isize);
                        let i_d1 = *D.offset((col + jb * col) as isize);
                        let i_d2 = *D.offset((col + 1 + jb * (col + 1)) as isize);
                        let i_off = *pivot_2x2_current.offset(col as isize);
                        let mut c1_temp = vec![0.0f64; M as usize];
                        callAndTime_dcopy(M, c1, jb, c1_temp.as_mut_ptr(), 1, data);
                        callAndTime_dscal(M, i_d1, c1, jb, data);
                        callAndTime_daxpy(M, i_off, c2, jb, c1, jb, data);
                        callAndTime_dscal(M, i_d2, c2, jb, data);
                        callAndTime_daxpy(M, i_off, c1_temp.as_ptr(), 1, c2, jb, data);
                    }
                    col += step;
                }

                let mut offset: Int64 = 0;
                for jj in j + 1..n_blocks {
                    let col_jj = nb.min(k - nb * jj);
                    let row_jj = n - nb * jj;
                    let P = T.as_ptr().offset(offset as isize);
                    let Q = A.offset(diag_start[jj as usize] as isize);
                    let Rjj = R.offset(offset as isize);
                    if options.parallel_node {
                        dgemm_parallel(P, Rjj, Q, col_jj, jb, row_jj, nb, 1.0, data);
                    } else {
                        callAndTime_dgemm(b'T', b'N', col_jj, row_jj, jb, -1.0, P, jb, Rjj, jb, 1.0, Q, col_jj, data);
                    }
                    offset += (jb * col_jj) as Int64;
                }

                if k < n {
                    let mut B_offset: Int64 = 0;
                    for sb in 0..s_blocks {
                        let nrow = ns - nb * sb;
                        let ncol = nb.min(nrow);
                        let P = T.as_ptr().offset(offset as isize);
                        let Q = if format == b'P' { schur_buf.as_mut_ptr() } else { B.offset(B_offset as isize) };
                        let Rjj = R.offset(offset as isize);
                        let beta = if format == b'P' { 0.0 } else { 1.0 };
                        if options.parallel_node {
                            dgemm_parallel(P, Rjj, Q, ncol, jb, nrow, nb, beta, data);
                        } else {
                            callAndTime_dgemm(b'T', b'N', ncol, nrow, jb, -1.0, P, jb, Rjj, jb, beta, Q, ncol, data);
                        }
                        if format == b'P' {
                            for buf_row in 0..nrow {
                                callAndTime_daxpy(
                                    ncol,
                                    1.0,
                                    schur_buf.as_ptr().offset((buf_row * ncol) as isize),
                                    1,
                                    B.offset((B_offset + buf_row as Int64) as isize),
                                    nrow,
                                    data,
                                );
                            }
                        }
                        B_offset += (nrow * ncol) as Int64;
                        offset += (jb * ncol) as Int64;
                    }
                }
            }
        }
    }
    kRetOk
}

/// Convert A from lower packed, to lower-blocked-hybrid format
pub unsafe fn dense_fact_fp2fh(A: *mut f64, nrow: Int, ncol: Int, nb: Int, data: &DataCollector) -> Int {
    let mut buf = vec![0.0f64; (nrow * nb) as usize];
    let mut start_a_to_buf: Int64 = 0;
    let mut start_buf_to_a: Int64 = 0;
    unsafe {
        for k in 0..=(ncol - 1) / nb {
            let block_size = nb.min(ncol - k * nb);
            let row_size = nrow - k * nb;
            callAndTime_dcopy(row_size * block_size, A.offset(start_a_to_buf as isize), 1, buf.as_mut_ptr(), 1, data);
            start_a_to_buf += (row_size * block_size) as Int64;
            for i in 0..row_size {
                callAndTime_dcopy(
                    block_size,
                    buf.as_ptr().offset(i as isize),
                    row_size,
                    A.offset(start_buf_to_a as isize),
                    1,
                    data,
                );
                start_buf_to_a += block_size as Int64;
            }
        }
    }
    kRetOk
}
