//! Port of `highs/ipm/hipo/factorhighs/CallAndTimeBlas.cpp`, `CallAndTimeBlas.h`.
//! HIPO_TIMING_LEVEL is 0, so these only call the BLAS. They take raw
//! pointers, as the C++ does: callers pass overlapping parts of one buffer.
//!
//! # Safety
//! Every function requires the pointers to cover what the BLAS routine reads
//! and writes for the given sizes, strides and leading dimensions.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use super::data_collector::DataCollector;
use crate::ext::blas::mycblas::*;
use crate::ipm::hipo::auxiliary::int_config::Int;

fn trans(x: u8) -> CBLAS_TRANSPOSE {
    if x == b'N' { CblasNoTrans } else { CblasTrans }
}
fn uplo(x: u8) -> CBLAS_UPLO {
    if x == b'U' { CblasUpper } else { CblasLower }
}
fn diag(x: u8) -> CBLAS_DIAG {
    if x == b'N' { CblasNonUnit } else { CblasUnit }
}
fn side(x: u8) -> CBLAS_SIDE {
    if x == b'L' { CblasLeft } else { CblasRight }
}

// level 1

pub unsafe fn callAndTime_daxpy(n: Int, da: f64, dx: *const f64, incx: Int, dy: *mut f64, incy: Int, _data: &DataCollector) {
    unsafe { cblas_daxpy(n, da, dx, incx, dy, incy) }
}

pub unsafe fn callAndTime_dcopy(n: Int, dx: *const f64, incx: Int, dy: *mut f64, incy: Int, _data: &DataCollector) {
    unsafe { cblas_dcopy(n, dx, incx, dy, incy) }
}

pub unsafe fn callAndTime_dscal(n: Int, da: f64, dx: *mut f64, incx: Int, _data: &DataCollector) {
    unsafe { cblas_dscal(n, da, dx, incx) }
}

pub unsafe fn callAndTime_dswap(n: Int, dx: *mut f64, incx: Int, dy: *mut f64, incy: Int, _data: &DataCollector) {
    unsafe { cblas_dswap(n, dx, incx, dy, incy) }
}

// level 2

pub unsafe fn callAndTime_dgemv(
    tr: u8,
    m: Int,
    n: Int,
    alpha: f64,
    A: *const f64,
    lda: Int,
    x: *const f64,
    incx: Int,
    beta: f64,
    y: *mut f64,
    incy: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dgemv(CblasColMajor, trans(tr), m, n, alpha, A, lda, x, incx, beta, y, incy) }
}

pub unsafe fn callAndTime_dtpsv(
    ul: u8,
    tr: u8,
    dg: u8,
    n: Int,
    ap: *const f64,
    x: *mut f64,
    incx: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dtpsv(CblasColMajor, uplo(ul), trans(tr), diag(dg), n, ap, x, incx) }
}

pub unsafe fn callAndTime_dtrsv(
    ul: u8,
    tr: u8,
    dg: u8,
    n: Int,
    A: *const f64,
    lda: Int,
    x: *mut f64,
    incx: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dtrsv(CblasColMajor, uplo(ul), trans(tr), diag(dg), n, A, lda, x, incx) }
}

pub unsafe fn callAndTime_dger(
    m: Int,
    n: Int,
    alpha: f64,
    x: *const f64,
    incx: Int,
    y: *const f64,
    incy: Int,
    A: *mut f64,
    lda: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dger(CblasColMajor, m, n, alpha, x, incx, y, incy, A, lda) }
}

// level 3

pub unsafe fn callAndTime_dgemm(
    transa: u8,
    transb: u8,
    m: Int,
    n: Int,
    k: Int,
    alpha: f64,
    A: *const f64,
    lda: Int,
    B: *const f64,
    ldb: Int,
    beta: f64,
    C: *mut f64,
    ldc: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dgemm(CblasColMajor, trans(transa), trans(transb), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc) }
}

pub unsafe fn callAndTime_dsyrk(
    ul: u8,
    tr: u8,
    n: Int,
    k: Int,
    alpha: f64,
    A: *const f64,
    lda: Int,
    beta: f64,
    C: *mut f64,
    ldc: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dsyrk(CblasColMajor, uplo(ul), trans(tr), n, k, alpha, A, lda, beta, C, ldc) }
}

pub unsafe fn callAndTime_dtrsm(
    sd: u8,
    ul: u8,
    tr: u8,
    dg: u8,
    m: Int,
    n: Int,
    alpha: f64,
    A: *const f64,
    lda: Int,
    B: *mut f64,
    ldb: Int,
    _data: &DataCollector,
) {
    unsafe { cblas_dtrsm(CblasColMajor, side(sd), uplo(ul), trans(tr), diag(dg), m, n, alpha, A, lda, B, ldb) }
}
