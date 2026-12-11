//! Port of `highs/ipm/hipo/factorhighs/SolveHandler.cpp`, `SolveHandler.h`.
//! The base class has one implementation, HybridSolveHandler; what the base
//! holds by reference is passed to its methods in SolveCtx.
use super::factor_highs_options::FHoptions;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::int_config::Int;

pub struct SolveCtx<'a> {
    pub S: &'a Symbolic,
    pub sn_columns: &'a [Vec<f64>],
    pub swaps: &'a [Vec<Int>],
    pub any_swaps: &'a [Vec<u8>],
    pub pivot_2x2: &'a [Vec<f64>],
    pub options: &'a FHoptions,
}

pub use super::hybrid_solve_handler::HybridSolveHandler as SolveHandler;
