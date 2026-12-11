//! Port of `extern/blas/mycblas.h`, with the routines it declares ported from
//! the Netlib reference BLAS and CBLAS of LAPACK 3.12.1, which the C++ oracle
//! links. Only the column-major layout is used by HiGHS; the row-major layout
//! and the argument checks of xerbla are not ported.
//!
//! The routines take raw pointers, as the C does: HiPO passes overlapping parts
//! of one buffer to them. Each loop follows the Fortran statement by statement,
//! so that the results are the same to the bit. A(i,j) and X(i) are 1-based.
#![allow(clippy::too_many_arguments)]

pub type blasint = i32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CBLAS_ORDER {
    CblasRowMajor = 101,
    CblasColMajor = 102,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CBLAS_TRANSPOSE {
    CblasNoTrans = 111,
    CblasTrans = 112,
    CblasConjTrans = 113,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CBLAS_UPLO {
    CblasUpper = 121,
    CblasLower = 122,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CBLAS_DIAG {
    CblasNonUnit = 131,
    CblasUnit = 132,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CBLAS_SIDE {
    CblasLeft = 141,
    CblasRight = 142,
}
pub use CBLAS_DIAG::*;
pub use CBLAS_ORDER::*;
pub use CBLAS_SIDE::*;
pub use CBLAS_TRANSPOSE::*;
pub use CBLAS_UPLO::*;

const ZERO: f64 = 0.0;
const ONE: f64 = 1.0;

// X(i), 1-based
macro_rules! v {
    ($x:expr, $i:expr) => {
        *$x.offset(($i - 1) as isize)
    };
}
// A(i,j), 1-based, leading dimension lda
macro_rules! m {
    ($a:expr, $lda:expr, $i:expr, $j:expr) => {
        *$a.offset((($i - 1) as isize) + (($j - 1) as isize) * ($lda as isize))
    };
}

fn col_major(order: CBLAS_ORDER) {
    assert!(order == CblasColMajor, "only the column-major layout of CBLAS is ported");
}

// ===========================================================================
// level 1
// ===========================================================================

/// y = y + alpha * x
///
/// # Safety
/// x and y must point to n elements at strides incx and incy.
pub unsafe fn cblas_daxpy(n: blasint, da: f64, dx: *const f64, incx: blasint, dy: *mut f64, incy: blasint) {
    unsafe {
        if n <= 0 {
            return;
        }
        if da == 0.0 {
            return;
        }
        if incx == 1 && incy == 1 {
            let m = n % 4;
            if m != 0 {
                for i in 1..=m {
                    v!(dy, i) = v!(dy, i) + da * v!(dx, i);
                }
            }
            if n < 4 {
                return;
            }
            let mp1 = m + 1;
            let mut i = mp1;
            while i <= n {
                v!(dy, i) = v!(dy, i) + da * v!(dx, i);
                v!(dy, i + 1) = v!(dy, i + 1) + da * v!(dx, i + 1);
                v!(dy, i + 2) = v!(dy, i + 2) + da * v!(dx, i + 2);
                v!(dy, i + 3) = v!(dy, i + 3) + da * v!(dx, i + 3);
                i += 4;
            }
        } else {
            let mut ix = 1;
            let mut iy = 1;
            if incx < 0 {
                ix = (-n + 1) * incx + 1;
            }
            if incy < 0 {
                iy = (-n + 1) * incy + 1;
            }
            for _ in 1..=n {
                v!(dy, iy) = v!(dy, iy) + da * v!(dx, ix);
                ix += incx;
                iy += incy;
            }
        }
    }
}

/// y = x
///
/// # Safety
/// x and y must point to n elements at strides incx and incy.
pub unsafe fn cblas_dcopy(n: blasint, dx: *const f64, incx: blasint, dy: *mut f64, incy: blasint) {
    unsafe {
        if n <= 0 {
            return;
        }
        if incx == 1 && incy == 1 {
            let m = n % 7;
            if m != 0 {
                for i in 1..=m {
                    v!(dy, i) = v!(dx, i);
                }
                if n < 7 {
                    return;
                }
            }
            let mut i = m + 1;
            while i <= n {
                v!(dy, i) = v!(dx, i);
                v!(dy, i + 1) = v!(dx, i + 1);
                v!(dy, i + 2) = v!(dx, i + 2);
                v!(dy, i + 3) = v!(dx, i + 3);
                v!(dy, i + 4) = v!(dx, i + 4);
                v!(dy, i + 5) = v!(dx, i + 5);
                v!(dy, i + 6) = v!(dx, i + 6);
                i += 7;
            }
        } else {
            let mut ix = 1;
            let mut iy = 1;
            if incx < 0 {
                ix = (-n + 1) * incx + 1;
            }
            if incy < 0 {
                iy = (-n + 1) * incy + 1;
            }
            for _ in 1..=n {
                v!(dy, iy) = v!(dx, ix);
                ix += incx;
                iy += incy;
            }
        }
    }
}

/// x = alpha * x
///
/// # Safety
/// x must point to n elements at stride incx.
pub unsafe fn cblas_dscal(n: blasint, da: f64, dx: *mut f64, incx: blasint) {
    unsafe {
        if n <= 0 || incx <= 0 || da == ONE {
            return;
        }
        if incx == 1 {
            let m = n % 5;
            if m != 0 {
                for i in 1..=m {
                    v!(dx, i) = da * v!(dx, i);
                }
                if n < 5 {
                    return;
                }
            }
            let mut i = m + 1;
            while i <= n {
                v!(dx, i) = da * v!(dx, i);
                v!(dx, i + 1) = da * v!(dx, i + 1);
                v!(dx, i + 2) = da * v!(dx, i + 2);
                v!(dx, i + 3) = da * v!(dx, i + 3);
                v!(dx, i + 4) = da * v!(dx, i + 4);
                i += 5;
            }
        } else {
            let nincx = n * incx;
            let mut i = 1;
            while i <= nincx {
                v!(dx, i) = da * v!(dx, i);
                i += incx;
            }
        }
    }
}

/// swap x and y
///
/// # Safety
/// x and y must point to n elements at strides incx and incy.
pub unsafe fn cblas_dswap(n: blasint, dx: *mut f64, incx: blasint, dy: *mut f64, incy: blasint) {
    unsafe {
        if n <= 0 {
            return;
        }
        if incx == 1 && incy == 1 {
            let m = n % 3;
            if m != 0 {
                for i in 1..=m {
                    let dtemp = v!(dx, i);
                    v!(dx, i) = v!(dy, i);
                    v!(dy, i) = dtemp;
                }
                if n < 3 {
                    return;
                }
            }
            let mut i = m + 1;
            while i <= n {
                for o in 0..3 {
                    let dtemp = v!(dx, i + o);
                    v!(dx, i + o) = v!(dy, i + o);
                    v!(dy, i + o) = dtemp;
                }
                i += 3;
            }
        } else {
            let mut ix = 1;
            let mut iy = 1;
            if incx < 0 {
                ix = (-n + 1) * incx + 1;
            }
            if incy < 0 {
                iy = (-n + 1) * incy + 1;
            }
            for _ in 1..=n {
                let dtemp = v!(dx, ix);
                v!(dx, ix) = v!(dy, iy);
                v!(dy, iy) = dtemp;
                ix += incx;
                iy += incy;
            }
        }
    }
}

// ===========================================================================
// level 2
// ===========================================================================

/// y = alpha * op(A) * x + beta * y
///
/// # Safety
/// A must point to an m-by-n matrix with leading dimension lda, x and y to
/// vectors of the lengths op(A) needs, at strides incx and incy.
pub unsafe fn cblas_dgemv(
    order: CBLAS_ORDER,
    transa: CBLAS_TRANSPOSE,
    m: blasint,
    n: blasint,
    alpha: f64,
    a: *const f64,
    lda: blasint,
    x: *const f64,
    incx: blasint,
    beta: f64,
    y: *mut f64,
    incy: blasint,
) {
    col_major(order);
    let notrans = transa == CblasNoTrans;
    unsafe {
        if m == 0 || n == 0 || (alpha == ZERO && beta == ONE) {
            return;
        }
        let (lenx, leny) = if notrans { (n, m) } else { (m, n) };
        let kx = if incx > 0 { 1 } else { 1 - (lenx - 1) * incx };
        let ky = if incy > 0 { 1 } else { 1 - (leny - 1) * incy };

        // First form  y := beta*y.
        if beta != ONE {
            if incy == 1 {
                if beta == ZERO {
                    for i in 1..=leny {
                        v!(y, i) = ZERO;
                    }
                } else {
                    for i in 1..=leny {
                        v!(y, i) = beta * v!(y, i);
                    }
                }
            } else {
                let mut iy = ky;
                if beta == ZERO {
                    for _ in 1..=leny {
                        v!(y, iy) = ZERO;
                        iy += incy;
                    }
                } else {
                    for _ in 1..=leny {
                        v!(y, iy) = beta * v!(y, iy);
                        iy += incy;
                    }
                }
            }
        }
        if alpha == ZERO {
            return;
        }
        if notrans {
            // Form  y := alpha*A*x + y.
            let mut jx = kx;
            if incy == 1 {
                for j in 1..=n {
                    let temp = alpha * v!(x, jx);
                    for i in 1..=m {
                        v!(y, i) = v!(y, i) + temp * m!(a, lda, i, j);
                    }
                    jx += incx;
                }
            } else {
                for j in 1..=n {
                    let temp = alpha * v!(x, jx);
                    let mut iy = ky;
                    for i in 1..=m {
                        v!(y, iy) = v!(y, iy) + temp * m!(a, lda, i, j);
                        iy += incy;
                    }
                    jx += incx;
                }
            }
        } else {
            // Form  y := alpha*A**T*x + y.
            let mut jy = ky;
            if incx == 1 {
                for j in 1..=n {
                    let mut temp = ZERO;
                    for i in 1..=m {
                        temp = temp + m!(a, lda, i, j) * v!(x, i);
                    }
                    v!(y, jy) = v!(y, jy) + alpha * temp;
                    jy += incy;
                }
            } else {
                for j in 1..=n {
                    let mut temp = ZERO;
                    let mut ix = kx;
                    for i in 1..=m {
                        temp = temp + m!(a, lda, i, j) * v!(x, ix);
                        ix += incx;
                    }
                    v!(y, jy) = v!(y, jy) + alpha * temp;
                    jy += incy;
                }
            }
        }
    }
}

/// Solve op(A) * x = b, with A triangular in packed storage.
///
/// # Safety
/// ap must point to n*(n+1)/2 elements and x to n elements at stride incx.
pub unsafe fn cblas_dtpsv(
    order: CBLAS_ORDER,
    uplo: CBLAS_UPLO,
    transa: CBLAS_TRANSPOSE,
    diag: CBLAS_DIAG,
    n: blasint,
    ap: *const f64,
    x: *mut f64,
    incx: blasint,
) {
    col_major(order);
    unsafe {
        if n == 0 {
            return;
        }
        let nounit = diag == CblasNonUnit;
        let mut kx = 0;
        if incx <= 0 {
            kx = 1 - (n - 1) * incx;
        } else if incx != 1 {
            kx = 1;
        }
        if transa == CblasNoTrans {
            // Form  x := inv( A )*x.
            if uplo == CblasUpper {
                let mut kk = (n * (n + 1)) / 2;
                if incx == 1 {
                    for j in (1..=n).rev() {
                        if v!(x, j) != ZERO {
                            if nounit {
                                v!(x, j) = v!(x, j) / v!(ap, kk);
                            }
                            let temp = v!(x, j);
                            let mut k = kk - 1;
                            for i in (1..=j - 1).rev() {
                                v!(x, i) = v!(x, i) - temp * v!(ap, k);
                                k -= 1;
                            }
                        }
                        kk -= j;
                    }
                } else {
                    let mut jx = kx + (n - 1) * incx;
                    for j in (1..=n).rev() {
                        if v!(x, jx) != ZERO {
                            if nounit {
                                v!(x, jx) = v!(x, jx) / v!(ap, kk);
                            }
                            let temp = v!(x, jx);
                            let mut ix = jx;
                            for k in (kk - j + 1..=kk - 1).rev() {
                                ix -= incx;
                                v!(x, ix) = v!(x, ix) - temp * v!(ap, k);
                            }
                        }
                        jx -= incx;
                        kk -= j;
                    }
                }
            } else {
                let mut kk = 1;
                if incx == 1 {
                    for j in 1..=n {
                        if v!(x, j) != ZERO {
                            if nounit {
                                v!(x, j) = v!(x, j) / v!(ap, kk);
                            }
                            let temp = v!(x, j);
                            let mut k = kk + 1;
                            for i in j + 1..=n {
                                v!(x, i) = v!(x, i) - temp * v!(ap, k);
                                k += 1;
                            }
                        }
                        kk += n - j + 1;
                    }
                } else {
                    let mut jx = kx;
                    for j in 1..=n {
                        if v!(x, jx) != ZERO {
                            if nounit {
                                v!(x, jx) = v!(x, jx) / v!(ap, kk);
                            }
                            let temp = v!(x, jx);
                            let mut ix = jx;
                            for k in kk + 1..=kk + n - j {
                                ix += incx;
                                v!(x, ix) = v!(x, ix) - temp * v!(ap, k);
                            }
                        }
                        jx += incx;
                        kk += n - j + 1;
                    }
                }
            }
        } else {
            // Form  x := inv( A**T )*x.
            if uplo == CblasUpper {
                let mut kk = 1;
                if incx == 1 {
                    for j in 1..=n {
                        let mut temp = v!(x, j);
                        let mut k = kk;
                        for i in 1..=j - 1 {
                            temp = temp - v!(ap, k) * v!(x, i);
                            k += 1;
                        }
                        if nounit {
                            temp = temp / v!(ap, kk + j - 1);
                        }
                        v!(x, j) = temp;
                        kk += j;
                    }
                } else {
                    let mut jx = kx;
                    for j in 1..=n {
                        let mut temp = v!(x, jx);
                        let mut ix = kx;
                        for k in kk..=kk + j - 2 {
                            temp = temp - v!(ap, k) * v!(x, ix);
                            ix += incx;
                        }
                        if nounit {
                            temp = temp / v!(ap, kk + j - 1);
                        }
                        v!(x, jx) = temp;
                        jx += incx;
                        kk += j;
                    }
                }
            } else {
                let mut kk = (n * (n + 1)) / 2;
                if incx == 1 {
                    for j in (1..=n).rev() {
                        let mut temp = v!(x, j);
                        let mut k = kk;
                        for i in (j + 1..=n).rev() {
                            temp = temp - v!(ap, k) * v!(x, i);
                            k -= 1;
                        }
                        if nounit {
                            temp = temp / v!(ap, kk - n + j);
                        }
                        v!(x, j) = temp;
                        kk -= n - j + 1;
                    }
                } else {
                    kx += (n - 1) * incx;
                    let mut jx = kx;
                    for j in (1..=n).rev() {
                        let mut temp = v!(x, jx);
                        let mut ix = kx;
                        for k in (kk - (n - (j + 1))..=kk).rev() {
                            temp = temp - v!(ap, k) * v!(x, ix);
                            ix -= incx;
                        }
                        if nounit {
                            temp = temp / v!(ap, kk - n + j);
                        }
                        v!(x, jx) = temp;
                        jx -= incx;
                        kk -= n - j + 1;
                    }
                }
            }
        }
    }
}

/// Solve op(A) * x = b, with A triangular.
///
/// # Safety
/// a must point to an n-by-n matrix with leading dimension lda and x to n
/// elements at stride incx.
pub unsafe fn cblas_dtrsv(
    order: CBLAS_ORDER,
    uplo: CBLAS_UPLO,
    transa: CBLAS_TRANSPOSE,
    diag: CBLAS_DIAG,
    n: blasint,
    a: *const f64,
    lda: blasint,
    x: *mut f64,
    incx: blasint,
) {
    col_major(order);
    unsafe {
        if n == 0 {
            return;
        }
        let nounit = diag == CblasNonUnit;
        let mut kx = 0;
        if incx <= 0 {
            kx = 1 - (n - 1) * incx;
        } else if incx != 1 {
            kx = 1;
        }
        if transa == CblasNoTrans {
            // Form  x := inv( A )*x.
            if uplo == CblasUpper {
                if incx == 1 {
                    for j in (1..=n).rev() {
                        if v!(x, j) != ZERO {
                            if nounit {
                                v!(x, j) = v!(x, j) / m!(a, lda, j, j);
                            }
                            let temp = v!(x, j);
                            for i in (1..=j - 1).rev() {
                                v!(x, i) = v!(x, i) - temp * m!(a, lda, i, j);
                            }
                        }
                    }
                } else {
                    let mut jx = kx + (n - 1) * incx;
                    for j in (1..=n).rev() {
                        if v!(x, jx) != ZERO {
                            if nounit {
                                v!(x, jx) = v!(x, jx) / m!(a, lda, j, j);
                            }
                            let temp = v!(x, jx);
                            let mut ix = jx;
                            for i in (1..=j - 1).rev() {
                                ix -= incx;
                                v!(x, ix) = v!(x, ix) - temp * m!(a, lda, i, j);
                            }
                        }
                        jx -= incx;
                    }
                }
            } else if incx == 1 {
                for j in 1..=n {
                    if v!(x, j) != ZERO {
                        if nounit {
                            v!(x, j) = v!(x, j) / m!(a, lda, j, j);
                        }
                        let temp = v!(x, j);
                        for i in j + 1..=n {
                            v!(x, i) = v!(x, i) - temp * m!(a, lda, i, j);
                        }
                    }
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    if v!(x, jx) != ZERO {
                        if nounit {
                            v!(x, jx) = v!(x, jx) / m!(a, lda, j, j);
                        }
                        let temp = v!(x, jx);
                        let mut ix = jx;
                        for i in j + 1..=n {
                            ix += incx;
                            v!(x, ix) = v!(x, ix) - temp * m!(a, lda, i, j);
                        }
                    }
                    jx += incx;
                }
            }
        } else {
            // Form  x := inv( A**T )*x.
            if uplo == CblasUpper {
                if incx == 1 {
                    for j in 1..=n {
                        let mut temp = v!(x, j);
                        for i in 1..=j - 1 {
                            temp = temp - m!(a, lda, i, j) * v!(x, i);
                        }
                        if nounit {
                            temp = temp / m!(a, lda, j, j);
                        }
                        v!(x, j) = temp;
                    }
                } else {
                    let mut jx = kx;
                    for j in 1..=n {
                        let mut temp = v!(x, jx);
                        let mut ix = kx;
                        for i in 1..=j - 1 {
                            temp = temp - m!(a, lda, i, j) * v!(x, ix);
                            ix += incx;
                        }
                        if nounit {
                            temp = temp / m!(a, lda, j, j);
                        }
                        v!(x, jx) = temp;
                        jx += incx;
                    }
                }
            } else if incx == 1 {
                for j in (1..=n).rev() {
                    let mut temp = v!(x, j);
                    for i in (j + 1..=n).rev() {
                        temp = temp - m!(a, lda, i, j) * v!(x, i);
                    }
                    if nounit {
                        temp = temp / m!(a, lda, j, j);
                    }
                    v!(x, j) = temp;
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let mut temp = v!(x, jx);
                    let mut ix = kx;
                    for i in (j + 1..=n).rev() {
                        temp = temp - m!(a, lda, i, j) * v!(x, ix);
                        ix -= incx;
                    }
                    if nounit {
                        temp = temp / m!(a, lda, j, j);
                    }
                    v!(x, jx) = temp;
                    jx -= incx;
                }
            }
        }
    }
}

/// A = alpha * x * y^T + A
///
/// # Safety
/// a must point to an m-by-n matrix with leading dimension lda, x to m and y
/// to n elements at strides incx and incy.
pub unsafe fn cblas_dger(
    order: CBLAS_ORDER,
    m: blasint,
    n: blasint,
    alpha: f64,
    x: *const f64,
    incx: blasint,
    y: *const f64,
    incy: blasint,
    a: *mut f64,
    lda: blasint,
) {
    col_major(order);
    unsafe {
        if m == 0 || n == 0 || alpha == ZERO {
            return;
        }
        let mut jy = if incy > 0 { 1 } else { 1 - (n - 1) * incy };
        if incx == 1 {
            for j in 1..=n {
                if v!(y, jy) != ZERO {
                    let temp = alpha * v!(y, jy);
                    for i in 1..=m {
                        m!(a, lda, i, j) = m!(a, lda, i, j) + v!(x, i) * temp;
                    }
                }
                jy += incy;
            }
        } else {
            let kx = if incx > 0 { 1 } else { 1 - (m - 1) * incx };
            for j in 1..=n {
                if v!(y, jy) != ZERO {
                    let temp = alpha * v!(y, jy);
                    let mut ix = kx;
                    for i in 1..=m {
                        m!(a, lda, i, j) = m!(a, lda, i, j) + v!(x, ix) * temp;
                        ix += incx;
                    }
                }
                jy += incy;
            }
        }
    }
}

// ===========================================================================
// level 3
// ===========================================================================

/// C = alpha * op(A) * op(B) + beta * C
///
/// # Safety
/// a, b and c must point to matrices of the sizes op(A), op(B) and C need,
/// with leading dimensions lda, ldb and ldc.
pub unsafe fn cblas_dgemm(
    order: CBLAS_ORDER,
    transa: CBLAS_TRANSPOSE,
    transb: CBLAS_TRANSPOSE,
    m: blasint,
    n: blasint,
    k: blasint,
    alpha: f64,
    a: *const f64,
    lda: blasint,
    b: *const f64,
    ldb: blasint,
    beta: f64,
    c: *mut f64,
    ldc: blasint,
) {
    col_major(order);
    let nota = transa == CblasNoTrans;
    let notb = transb == CblasNoTrans;
    unsafe {
        if m == 0 || n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
            return;
        }
        // And if  alpha.eq.zero.
        if alpha == ZERO {
            if beta == ZERO {
                for j in 1..=n {
                    for i in 1..=m {
                        m!(c, ldc, i, j) = ZERO;
                    }
                }
            } else {
                for j in 1..=n {
                    for i in 1..=m {
                        m!(c, ldc, i, j) = beta * m!(c, ldc, i, j);
                    }
                }
            }
            return;
        }
        // Start the operations.
        if notb {
            if nota {
                // Form  C := alpha*A*B + beta*C.
                for j in 1..=n {
                    if beta == ZERO {
                        for i in 1..=m {
                            m!(c, ldc, i, j) = ZERO;
                        }
                    } else if beta != ONE {
                        for i in 1..=m {
                            m!(c, ldc, i, j) = beta * m!(c, ldc, i, j);
                        }
                    }
                    for l in 1..=k {
                        let temp = alpha * m!(b, ldb, l, j);
                        for i in 1..=m {
                            m!(c, ldc, i, j) = m!(c, ldc, i, j) + temp * m!(a, lda, i, l);
                        }
                    }
                }
            } else {
                // Form  C := alpha*A**T*B + beta*C
                for j in 1..=n {
                    for i in 1..=m {
                        let mut temp = ZERO;
                        for l in 1..=k {
                            temp = temp + m!(a, lda, l, i) * m!(b, ldb, l, j);
                        }
                        if beta == ZERO {
                            m!(c, ldc, i, j) = alpha * temp;
                        } else {
                            m!(c, ldc, i, j) = alpha * temp + beta * m!(c, ldc, i, j);
                        }
                    }
                }
            }
        } else if nota {
            // Form  C := alpha*A*B**T + beta*C
            for j in 1..=n {
                if beta == ZERO {
                    for i in 1..=m {
                        m!(c, ldc, i, j) = ZERO;
                    }
                } else if beta != ONE {
                    for i in 1..=m {
                        m!(c, ldc, i, j) = beta * m!(c, ldc, i, j);
                    }
                }
                for l in 1..=k {
                    let temp = alpha * m!(b, ldb, j, l);
                    for i in 1..=m {
                        m!(c, ldc, i, j) = m!(c, ldc, i, j) + temp * m!(a, lda, i, l);
                    }
                }
            }
        } else {
            // Form  C := alpha*A**T*B**T + beta*C
            for j in 1..=n {
                for i in 1..=m {
                    let mut temp = ZERO;
                    for l in 1..=k {
                        temp = temp + m!(a, lda, l, i) * m!(b, ldb, j, l);
                    }
                    if beta == ZERO {
                        m!(c, ldc, i, j) = alpha * temp;
                    } else {
                        m!(c, ldc, i, j) = alpha * temp + beta * m!(c, ldc, i, j);
                    }
                }
            }
        }
    }
}

/// C = alpha * op(A) * op(A)^T + beta * C, on the triangle uplo of C
///
/// # Safety
/// a must point to the matrix op(A) needs with leading dimension lda and c to
/// an n-by-n matrix with leading dimension ldc.
pub unsafe fn cblas_dsyrk(
    order: CBLAS_ORDER,
    uplo: CBLAS_UPLO,
    trans: CBLAS_TRANSPOSE,
    n: blasint,
    k: blasint,
    alpha: f64,
    a: *const f64,
    lda: blasint,
    beta: f64,
    c: *mut f64,
    ldc: blasint,
) {
    col_major(order);
    let upper = uplo == CblasUpper;
    unsafe {
        if n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
            return;
        }
        // And when  alpha.eq.zero.
        if alpha == ZERO {
            for j in 1..=n {
                let (i0, i1) = if upper { (1, j) } else { (j, n) };
                for i in i0..=i1 {
                    m!(c, ldc, i, j) = if beta == ZERO { ZERO } else { beta * m!(c, ldc, i, j) };
                }
            }
            return;
        }
        // Start the operations.
        if trans == CblasNoTrans {
            // Form  C := alpha*A*A**T + beta*C.
            for j in 1..=n {
                let (i0, i1) = if upper { (1, j) } else { (j, n) };
                if beta == ZERO {
                    for i in i0..=i1 {
                        m!(c, ldc, i, j) = ZERO;
                    }
                } else if beta != ONE {
                    for i in i0..=i1 {
                        m!(c, ldc, i, j) = beta * m!(c, ldc, i, j);
                    }
                }
                for l in 1..=k {
                    if m!(a, lda, j, l) != ZERO {
                        let temp = alpha * m!(a, lda, j, l);
                        for i in i0..=i1 {
                            m!(c, ldc, i, j) = m!(c, ldc, i, j) + temp * m!(a, lda, i, l);
                        }
                    }
                }
            }
        } else {
            // Form  C := alpha*A**T*A + beta*C.
            for j in 1..=n {
                let (i0, i1) = if upper { (1, j) } else { (j, n) };
                for i in i0..=i1 {
                    let mut temp = ZERO;
                    for l in 1..=k {
                        temp = temp + m!(a, lda, l, i) * m!(a, lda, l, j);
                    }
                    if beta == ZERO {
                        m!(c, ldc, i, j) = alpha * temp;
                    } else {
                        m!(c, ldc, i, j) = alpha * temp + beta * m!(c, ldc, i, j);
                    }
                }
            }
        }
    }
}

/// Solve op(A) * X = alpha * B (side left) or X * op(A) = alpha * B (side
/// right), with A triangular; X overwrites B.
///
/// # Safety
/// a must point to a triangular matrix of the order side needs with leading
/// dimension lda and b to an m-by-n matrix with leading dimension ldb.
pub unsafe fn cblas_dtrsm(
    order: CBLAS_ORDER,
    side: CBLAS_SIDE,
    uplo: CBLAS_UPLO,
    transa: CBLAS_TRANSPOSE,
    diag: CBLAS_DIAG,
    m: blasint,
    n: blasint,
    alpha: f64,
    a: *const f64,
    lda: blasint,
    b: *mut f64,
    ldb: blasint,
) {
    col_major(order);
    let lside = side == CblasLeft;
    let nounit = diag == CblasNonUnit;
    let upper = uplo == CblasUpper;
    let notrans = transa == CblasNoTrans;
    unsafe {
        if m == 0 || n == 0 {
            return;
        }
        // And when  alpha.eq.zero.
        if alpha == ZERO {
            for j in 1..=n {
                for i in 1..=m {
                    m!(b, ldb, i, j) = ZERO;
                }
            }
            return;
        }
        // Start the operations.
        if lside {
            if notrans {
                // Form  B := alpha*inv( A )*B.
                if upper {
                    for j in 1..=n {
                        if alpha != ONE {
                            for i in 1..=m {
                                m!(b, ldb, i, j) = alpha * m!(b, ldb, i, j);
                            }
                        }
                        for k in (1..=m).rev() {
                            if m!(b, ldb, k, j) != ZERO {
                                if nounit {
                                    m!(b, ldb, k, j) = m!(b, ldb, k, j) / m!(a, lda, k, k);
                                }
                                for i in 1..=k - 1 {
                                    m!(b, ldb, i, j) = m!(b, ldb, i, j) - m!(b, ldb, k, j) * m!(a, lda, i, k);
                                }
                            }
                        }
                    }
                } else {
                    for j in 1..=n {
                        if alpha != ONE {
                            for i in 1..=m {
                                m!(b, ldb, i, j) = alpha * m!(b, ldb, i, j);
                            }
                        }
                        for k in 1..=m {
                            if m!(b, ldb, k, j) != ZERO {
                                if nounit {
                                    m!(b, ldb, k, j) = m!(b, ldb, k, j) / m!(a, lda, k, k);
                                }
                                for i in k + 1..=m {
                                    m!(b, ldb, i, j) = m!(b, ldb, i, j) - m!(b, ldb, k, j) * m!(a, lda, i, k);
                                }
                            }
                        }
                    }
                }
            } else {
                // Form  B := alpha*inv( A**T )*B.
                if upper {
                    for j in 1..=n {
                        for i in 1..=m {
                            let mut temp = alpha * m!(b, ldb, i, j);
                            for k in 1..=i - 1 {
                                temp = temp - m!(a, lda, k, i) * m!(b, ldb, k, j);
                            }
                            if nounit {
                                temp = temp / m!(a, lda, i, i);
                            }
                            m!(b, ldb, i, j) = temp;
                        }
                    }
                } else {
                    for j in 1..=n {
                        for i in (1..=m).rev() {
                            let mut temp = alpha * m!(b, ldb, i, j);
                            for k in i + 1..=m {
                                temp = temp - m!(a, lda, k, i) * m!(b, ldb, k, j);
                            }
                            if nounit {
                                temp = temp / m!(a, lda, i, i);
                            }
                            m!(b, ldb, i, j) = temp;
                        }
                    }
                }
            }
        } else if notrans {
            // Form  B := alpha*B*inv( A ).
            if upper {
                for j in 1..=n {
                    if alpha != ONE {
                        for i in 1..=m {
                            m!(b, ldb, i, j) = alpha * m!(b, ldb, i, j);
                        }
                    }
                    for k in 1..=j - 1 {
                        if m!(a, lda, k, j) != ZERO {
                            for i in 1..=m {
                                m!(b, ldb, i, j) = m!(b, ldb, i, j) - m!(a, lda, k, j) * m!(b, ldb, i, k);
                            }
                        }
                    }
                    if nounit {
                        let temp = ONE / m!(a, lda, j, j);
                        for i in 1..=m {
                            m!(b, ldb, i, j) = temp * m!(b, ldb, i, j);
                        }
                    }
                }
            } else {
                for j in (1..=n).rev() {
                    if alpha != ONE {
                        for i in 1..=m {
                            m!(b, ldb, i, j) = alpha * m!(b, ldb, i, j);
                        }
                    }
                    for k in j + 1..=n {
                        if m!(a, lda, k, j) != ZERO {
                            for i in 1..=m {
                                m!(b, ldb, i, j) = m!(b, ldb, i, j) - m!(a, lda, k, j) * m!(b, ldb, i, k);
                            }
                        }
                    }
                    if nounit {
                        let temp = ONE / m!(a, lda, j, j);
                        for i in 1..=m {
                            m!(b, ldb, i, j) = temp * m!(b, ldb, i, j);
                        }
                    }
                }
            }
        } else {
            // Form  B := alpha*B*inv( A**T ).
            if upper {
                for k in (1..=n).rev() {
                    if nounit {
                        let temp = ONE / m!(a, lda, k, k);
                        for i in 1..=m {
                            m!(b, ldb, i, k) = temp * m!(b, ldb, i, k);
                        }
                    }
                    for j in 1..=k - 1 {
                        if m!(a, lda, j, k) != ZERO {
                            let temp = m!(a, lda, j, k);
                            for i in 1..=m {
                                m!(b, ldb, i, j) = m!(b, ldb, i, j) - temp * m!(b, ldb, i, k);
                            }
                        }
                    }
                    if alpha != ONE {
                        for i in 1..=m {
                            m!(b, ldb, i, k) = alpha * m!(b, ldb, i, k);
                        }
                    }
                }
            } else {
                for k in 1..=n {
                    if nounit {
                        let temp = ONE / m!(a, lda, k, k);
                        for i in 1..=m {
                            m!(b, ldb, i, k) = temp * m!(b, ldb, i, k);
                        }
                    }
                    for j in k + 1..=n {
                        if m!(a, lda, j, k) != ZERO {
                            let temp = m!(a, lda, j, k);
                            for i in 1..=m {
                                m!(b, ldb, i, j) = m!(b, ldb, i, j) - temp * m!(b, ldb, i, k);
                            }
                        }
                    }
                    if alpha != ONE {
                        for i in 1..=m {
                            m!(b, ldb, i, k) = alpha * m!(b, ldb, i, k);
                        }
                    }
                }
            }
        }
    }
}
