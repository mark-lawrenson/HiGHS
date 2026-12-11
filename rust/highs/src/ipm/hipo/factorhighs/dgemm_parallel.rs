//! Port of `highs/ipm/hipo/factorhighs/DgemmParallel.cpp`, `DgemmParallel.h`.
//!
//! Performs Q <- Q - R P^T in hybrid format. The C++ splits the work over the
//! rows of R and Q with highs::parallel::for_each; each part computes its own
//! columns of Q with the same arithmetic, so the result does not depend on the
//! split. This port does the whole product in one call.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use super::call_and_time_blas::callAndTime_dgemm;
use super::data_collector::DataCollector;
use crate::ipm::hipo::auxiliary::int_config::Int;

pub unsafe fn dgemm_parallel(
    P: *const f64,
    R: *const f64,
    Q: *mut f64,
    col: Int,
    jb: Int,
    row: Int,
    _nb: Int,
    beta: f64,
    data: &DataCollector,
) {
    unsafe { callAndTime_dgemm(b'T', b'N', col, row, jb, -1.0, P, jb, R, jb, beta, Q, col, data) }
}
