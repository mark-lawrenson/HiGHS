//! Port of `highs/pdlp/cupdlp/glbopts.h`.
//!
//! The C macros that allocate, copy and free become `Vec`s; the types and
//! constants keep their C names.

pub type cupdlp_int = i32;
pub type cupdlp_float = f64;
pub type cupdlp_bool = bool;
pub type cupdlp_retcode = cupdlp_int;

pub const RETCODE_OK: cupdlp_retcode = 0;
pub const RETCODE_FAILED: cupdlp_retcode = 1;

pub const cupdlp_VERSION: &str = "1.0.0";

pub const EPS_TOL: f64 = 1E-18;
pub const EPS: f64 = 1E-8;
pub const CONVERGED_INTERVAL: cupdlp_int = 1;
pub const INDETERMINATE_TOL: f64 = 1e-9;
pub const OUR_DBL_MAX: f64 = 1E+20;

/// `INFINITY` from `math.h`.
pub const INFINITY: cupdlp_float = f64::INFINITY;

#[inline]
pub fn SAFEDIV_POS(x: f64, y: f64) -> f64 {
    if y < EPS_TOL { x / EPS_TOL } else { x / y }
}

/// `MAX(a, b)`: `((a) > (b)) ? (a) : (b)`
#[inline]
pub fn MAX<T: PartialOrd>(a: T, b: T) -> T {
    if a > b { a } else { b }
}

/// `MIN(a, b)`: `((a) < (b)) ? (a) : (b)`
#[inline]
pub fn MIN<T: PartialOrd>(a: T, b: T) -> T {
    if a < b { a } else { b }
}

/// `ABS(x)`: `((x) < 0) ? -(x) : (x)`
#[inline]
pub fn ABS(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

/// `POWF` is `pow` in the double build.
#[inline]
pub fn POWF(x: f64, y: f64) -> f64 {
    x.powf(y)
}

/// `SQRTF` is `sqrt` in the double build.
#[inline]
pub fn SQRTF(x: f64) -> f64 {
    x.sqrt()
}

/// `cupdlp_printf` is `printf`.
#[macro_export]
macro_rules! cupdlp_printf {
    ($($arg:tt)*) => {{
        use std::io::Write;
        print!($($arg)*);
        let _ = std::io::stdout().flush();
    }};
}
