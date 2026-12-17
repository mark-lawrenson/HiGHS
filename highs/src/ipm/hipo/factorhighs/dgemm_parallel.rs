//! Port of `highs/ipm/hipo/factorhighs/DgemmParallel.cpp`, `DgemmParallel.h`.
//!
//! Performs Q <- Q - R P^T in hybrid format. The C++ splits the work over the
//! rows of R and Q with highs::parallel::for_each; each part computes its own
//! columns of Q with the same arithmetic, so the result does not depend on the
//! split.
#![allow(clippy::too_many_arguments)]
use super::call_and_time_blas::callAndTime_dgemm;
use super::data_collector::DataCollector;
use super::factor_highs_settings::{kBlockGrainSize, kBlockParallelThreshold};
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::parallel::highs_parallel::TaskGroup;

pub fn dgemm_parallel(
    P: &[f64],
    R: &[f64],
    Q: &mut [f64],
    col: Int,
    jb: Int,
    row: Int,
    nb: Int,
    beta: f64,
    data: &DataCollector,
) {
    let product = |r: &[f64], q: &mut [f64], rows| {
        callAndTime_dgemm(b'T', b'N', col, rows, jb, -1.0, P, jb, r, jb, beta, q, col, data)
    };
    if col < nb / 2 || jb < nb / 2 || row < kBlockParallelThreshold * nb {
        return product(R, Q, row);
    }
    let grain = kBlockGrainSize * jb;
    TaskGroup::scope(|group| {
        for (r, q) in R
            .chunks((grain * jb) as usize)
            .zip(Q[..(row * col) as usize].chunks_mut((grain * col) as usize))
        {
            group.spawn(move || product(r, q, q.len() as Int / col));
        }
    });
}
