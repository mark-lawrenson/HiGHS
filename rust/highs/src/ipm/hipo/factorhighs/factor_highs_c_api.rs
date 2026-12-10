//! Port of `highs/ipm/hipo/factorhighs/FactorHighs_c_api.cpp`, `FactorHighs_c_api.h`.
//!
//! C API to HiPO linear solver. In Rust the `void*` handles are boxes: the
//! functions that take `void* FH` and `void* S` take `&mut FHsolver` and
//! `&mut Symbolic`, create returns a box and destroy consumes it.
use crate::ipm::hipo::factorhighs::factor_highs::FHsolver;
use crate::ipm::hipo::factorhighs::symbolic::Symbolic;
use crate::util::highs_int::HighsInt;

pub fn factor_highs_initialise(threads: HighsInt) -> HighsInt {
    todo!()
}
pub fn factor_highs_terminate() {
    todo!()
}
pub fn factor_highs_symbolic_create() -> Box<Symbolic> {
    todo!()
}
pub fn factor_highs_symbolic_destroy(S: Box<Symbolic>) {
    todo!()
}
pub fn factor_highs_create() -> Box<FHsolver> {
    todo!()
}
pub fn factor_highs_destroy(FH: Box<FHsolver>) {
    todo!()
}
pub fn factor_highs_analyse(
    FH: &mut FHsolver,
    S: &mut Symbolic,
    n: HighsInt,
    nz: HighsInt,
    rows: &[HighsInt],
    ptr: &[HighsInt],
    signs: &[HighsInt],
    perm: &[HighsInt],
) -> HighsInt {
    todo!()
}
pub fn factor_highs_factorise(
    FH: &mut FHsolver,
    S: &Symbolic,
    n: HighsInt,
    nz: HighsInt,
    rows: &[HighsInt],
    ptr: &[HighsInt],
    vals: &[f64],
) -> HighsInt {
    todo!()
}
pub fn factor_highs_solve(FH: &mut FHsolver, x: &mut [f64], k: HighsInt) -> HighsInt {
    todo!()
}
pub fn factor_highs_reorder_metis(
    FH: &mut FHsolver,
    n: HighsInt,
    nz: HighsInt,
    rows: &[HighsInt],
    ptr: &[HighsInt],
    perm: &mut [HighsInt],
) -> HighsInt {
    todo!()
}
pub fn factor_highs_set_regularisation(FH: &mut FHsolver, reg_p: f64, reg_d: f64) {
    todo!()
}
pub fn factor_highs_set_block_size(FH: &mut FHsolver, nb: HighsInt) {
    todo!()
}
pub fn factor_highs_set_pivoting(FH: &mut FHsolver, pivoting: HighsInt) {
    todo!()
}
pub fn factor_highs_set_logging(FH: &mut FHsolver, display: HighsInt) {
    todo!()
}
pub fn factor_highs_set_parallel(FH: &mut FHsolver, tree: HighsInt, node: HighsInt) {
    todo!()
}
pub fn factor_highs_set_parallel_solve(FH: &mut FHsolver, forward: HighsInt, backward: HighsInt, diag: HighsInt) {
    todo!()
}
pub fn factor_highs_inertia(FH: &mut FHsolver, pos: &mut HighsInt, neg: &mut HighsInt, zero: &mut HighsInt, tol: f64) {
    todo!()
}
pub fn factor_highs_symbolic_print(FH: &mut FHsolver, S: &mut Symbolic, verbose: HighsInt) {
    todo!()
}
