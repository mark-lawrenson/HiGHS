//! Port of `highs/ipm/hipo/factorhighs/CallAndTimeBlas.cpp`, `CallAndTimeBlas.h`.
//! With timing disabled these wrappers call the slice BLAS directly.
#![allow(clippy::too_many_arguments)]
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

pub fn callAndTime_daxpy(n: Int, da: f64, dx: &[f64], incx: Int, dy: &mut [f64], incy: Int, _data: &DataCollector) {
    cblas_daxpy(n as blasint, da, dx, incx as blasint, dy, incy as blasint)
}

pub fn callAndTime_dcopy(n: Int, dx: &[f64], incx: Int, dy: &mut [f64], incy: Int, _data: &DataCollector) {
    cblas_dcopy(n as blasint, dx, incx as blasint, dy, incy as blasint)
}

pub fn callAndTime_dscal(n: Int, da: f64, dx: &mut [f64], incx: Int, _data: &DataCollector) {
    cblas_dscal(n as blasint, da, dx, incx as blasint)
}

pub fn callAndTime_dswap(n: Int, dx: &mut [f64], incx: Int, dy: &mut [f64], incy: Int, _data: &DataCollector) {
    cblas_dswap(n as blasint, dx, incx as blasint, dy, incy as blasint)
}

// level 2

pub fn callAndTime_dgemv(
    tr: u8,
    m: Int,
    n: Int,
    alpha: f64,
    A: &[f64],
    lda: Int,
    x: &[f64],
    incx: Int,
    beta: f64,
    y: &mut [f64],
    incy: Int,
    _data: &DataCollector,
) {
    cblas_dgemv(CblasColMajor, trans(tr), m as blasint, n as blasint, alpha, A, lda as blasint, x, incx as blasint, beta, y, incy as blasint)
}

pub fn callAndTime_dtpsv(ul: u8, tr: u8, dg: u8, n: Int, ap: &[f64], x: &mut [f64], incx: Int, _data: &DataCollector) {
    cblas_dtpsv(CblasColMajor, uplo(ul), trans(tr), diag(dg), n as blasint, ap, x, incx as blasint)
}

pub fn callAndTime_dtrsv(
    ul: u8,
    tr: u8,
    dg: u8,
    n: Int,
    A: &[f64],
    lda: Int,
    x: &mut [f64],
    incx: Int,
    _data: &DataCollector,
) {
    cblas_dtrsv(CblasColMajor, uplo(ul), trans(tr), diag(dg), n as blasint, A, lda as blasint, x, incx as blasint)
}

pub fn callAndTime_dger(
    m: Int,
    n: Int,
    alpha: f64,
    x: &[f64],
    incx: Int,
    y: &[f64],
    incy: Int,
    A: &mut [f64],
    lda: Int,
    _data: &DataCollector,
) {
    cblas_dger(CblasColMajor, m as blasint, n as blasint, alpha, x, incx as blasint, y, incy as blasint, A, lda as blasint)
}

// level 3

pub fn callAndTime_dgemm(
    transa: u8,
    transb: u8,
    m: Int,
    n: Int,
    k: Int,
    alpha: f64,
    A: &[f64],
    lda: Int,
    B: &[f64],
    ldb: Int,
    beta: f64,
    C: &mut [f64],
    ldc: Int,
    _data: &DataCollector,
) {
    cblas_dgemm(
        CblasColMajor,
        trans(transa),
        trans(transb),
        m as blasint,
        n as blasint,
        k as blasint,
        alpha,
        A,
        lda as blasint,
        B,
        ldb as blasint,
        beta,
        C,
        ldc as blasint,
    )
}

pub fn callAndTime_dsyrk(
    ul: u8,
    tr: u8,
    n: Int,
    k: Int,
    alpha: f64,
    A: &[f64],
    lda: Int,
    beta: f64,
    C: &mut [f64],
    ldc: Int,
    _data: &DataCollector,
) {
    cblas_dsyrk(CblasColMajor, uplo(ul), trans(tr), n as blasint, k as blasint, alpha, A, lda as blasint, beta, C, ldc as blasint)
}

pub fn callAndTime_dtrsm(
    sd: u8,
    ul: u8,
    tr: u8,
    dg: u8,
    m: Int,
    n: Int,
    alpha: f64,
    A: &[f64],
    lda: Int,
    B: &mut [f64],
    ldb: Int,
    _data: &DataCollector,
) {
    cblas_dtrsm(
        CblasColMajor,
        side(sd),
        uplo(ul),
        trans(tr),
        diag(dg),
        m as blasint,
        n as blasint,
        alpha,
        A,
        lda as blasint,
        B,
        ldb as blasint,
    )
}
