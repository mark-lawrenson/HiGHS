//! Port of `highs/ipm/hipo/factorhighs/FactorHighs_c_api.cpp`, `FactorHighs_c_api.h`.
//!
//! C API to HiPO linear solver. In Rust the `void*` handles are boxes: the
//! functions that take `void* FH` and `void* S` take `&mut FHsolver` and
//! `&mut Symbolic`, create returns a box and destroy consumes it.
use crate::highs_api::highs::highs_version;
use crate::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
use crate::ipm::hipo::factorhighs::factor_highs::FHsolver;
use crate::ipm::hipo::factorhighs::symbolic::Symbolic;
use crate::parallel::highs_parallel::initialize_scheduler;
use crate::parallel::highs_task_executor::HighsTaskExecutor;
use crate::util::highs_int::HighsInt;

pub fn factor_highs_version() -> String {
    highs_version()
}

pub fn factor_highs_initialise(threads: HighsInt) -> HighsInt {
    initialize_scheduler(threads as i32);
    let hipo_available = HighsExternalApi::is_available::<highs_extras::hipo>();
    if hipo_available {
        highs_extras::blas::openblas_set_num_threads(1);
    }
    (!hipo_available) as HighsInt
}
pub fn factor_highs_terminate() {
    HighsTaskExecutor::shutdown(true);
}
pub fn factor_highs_symbolic_create() -> Box<Symbolic> {
    Box::default()
}
pub fn factor_highs_symbolic_destroy(S: Box<Symbolic>) {
    drop(S);
}
pub fn factor_highs_create() -> Box<FHsolver> {
    Box::default()
}
pub fn factor_highs_destroy(FH: Box<FHsolver>) {
    drop(FH);
}
#[allow(clippy::too_many_arguments)]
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
    FH.analyse(S, n, nz, rows, ptr, signs, perm)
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
    FH.factorise(&std::sync::Arc::new(S.clone()), n, nz, rows, ptr, vals)
}
pub fn factor_highs_solve(FH: &mut FHsolver, x: &mut [f64], k: HighsInt) -> HighsInt {
    FH.solve(x, k)
}
pub fn factor_highs_forward_solve(FH: &mut FHsolver, x: &mut [f64], k: HighsInt) -> HighsInt {
    FH.forward_solve(x, k)
}
pub fn factor_highs_diag_solve(FH: &mut FHsolver, x: &mut [f64], k: HighsInt) -> HighsInt {
    FH.diag_solve(x, k)
}
pub fn factor_highs_backward_solve(FH: &mut FHsolver, x: &mut [f64], k: HighsInt) -> HighsInt {
    FH.backward_solve(x, k)
}
pub fn factor_highs_reorder_metis(
    FH: &mut FHsolver,
    n: HighsInt,
    nz: HighsInt,
    rows: &[HighsInt],
    ptr: &[HighsInt],
    perm: &mut [HighsInt],
) -> HighsInt {
    FH.reorder_metis(n, nz, rows, ptr, perm, false, 0)
}
pub fn factor_highs_reorder_amd(
    FH: &mut FHsolver,
    n: HighsInt,
    nz: HighsInt,
    rows: &[HighsInt],
    ptr: &[HighsInt],
    perm: &mut [HighsInt],
) -> HighsInt {
    FH.reorder_amd(n, nz, rows, ptr, perm, false)
}
pub fn factor_highs_reorder_rcm(
    FH: &mut FHsolver,
    n: HighsInt,
    nz: HighsInt,
    rows: &[HighsInt],
    ptr: &[HighsInt],
    perm: &mut [HighsInt],
) -> HighsInt {
    FH.reorder_rcm(n, nz, rows, ptr, perm, false)
}
pub fn factor_highs_set_regularisation(FH: &mut FHsolver, reg_p: f64, reg_d: f64) {
    FH.set_regularisation(reg_p, reg_d);
}
pub fn factor_highs_get_regularisation(FH: &mut FHsolver, reg: &mut [f64]) {
    FH.get_regularisation(reg);
}
pub fn factor_highs_new_iter(FH: &mut FHsolver) {
    FH.new_iter();
}
pub fn factor_highs_set_block_size(FH: &mut FHsolver, nb: HighsInt) {
    FH.set_block_size(nb);
}
pub fn factor_highs_set_pivoting(FH: &mut FHsolver, pivoting: HighsInt) {
    FH.set_pivoting(pivoting != 0);
}
pub fn factor_highs_set_logging(FH: &mut FHsolver, display: HighsInt) {
    FH.set_logger(None, display != 0);
}
pub fn factor_highs_set_parallel(FH: &mut FHsolver, tree: HighsInt, node: HighsInt) {
    FH.set_parallel(tree != 0, node != 0);
}
pub fn factor_highs_set_parallel_solve(FH: &mut FHsolver, forward: HighsInt, backward: HighsInt, diag: HighsInt) {
    FH.set_parallel_solve(forward != 0, backward != 0, diag != 0);
}
pub fn factor_highs_inertia(FH: &mut FHsolver, pos: &mut HighsInt, neg: &mut HighsInt, zero: &mut HighsInt, tol: f64) {
    FH.inertia(pos, neg, zero, tol);
}
pub fn factor_highs_get_factor_nz(S: &Symbolic) -> i64 {
    S.nz()
}
pub fn factor_highs_symbolic_print(FH: &mut FHsolver, S: &mut Symbolic, verbose: HighsInt) {
    if let Some(logger) = FH.get_logger() {
        S.print(logger, verbose != 0);
    }
}
pub fn factor_highs_iperm(FH: &mut FHsolver, S: &Symbolic, ip: &mut [HighsInt]) {
    FH.iperm(S, ip);
}
pub fn factor_highs_set_one_indexing(FH: &mut FHsolver, one_indexing: HighsInt) {
    FH.set_one_indexing(one_indexing != 0);
}
