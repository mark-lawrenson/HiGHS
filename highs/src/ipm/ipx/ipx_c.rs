//! Port of `highs/ipm/ipx/ipx_c.cc`, `highs/ipm/ipx/ipx_c.h`.
//! Rust entry points in the C interface's argument order, with slices instead of pointers.

use super::{ipx_internal::*, lp_solver::LpSolver};

pub fn ipx_load_model(
    s: &mut LpSolver,
    num_var: Int,
    obj: &[f64],
    lb: &[f64],
    ub: &[f64],
    num_constr: Int,
    ap: &[Int],
    ai: &[Int],
    ax: &[f64],
    rhs: &[f64],
    types: &[u8],
) -> Int {
    s.load_model(num_var, 0., obj, lb, ub, num_constr, ap, ai, ax, rhs, types)
}
pub fn ipx_load_ipm_starting_point(
    s: &mut LpSolver,
    x: &[f64],
    xl: &[f64],
    xu: &[f64],
    slack: &[f64],
    y: &[f64],
    zl: &[f64],
    zu: &[f64],
) -> Int {
    s.load_ipm_starting_point(x, xl, xu, slack, y, zl, zu)
}
pub fn ipx_solve(s: &mut LpSolver) -> Int {
    s.solve()
}
pub fn ipx_get_info(s: &LpSolver) -> Info {
    s.get_info()
}
pub fn ipx_get_interior_solution(
    s: &LpSolver,
    x: &mut [f64],
    xl: &mut [f64],
    xu: &mut [f64],
    slack: &mut [f64],
    y: &mut [f64],
    zl: &mut [f64],
    zu: &mut [f64],
) -> Int {
    s.get_interior_solution(x, xl, xu, slack, y, zl, zu)
}
pub fn ipx_get_basic_solution(
    s: &LpSolver,
    x: &mut [f64],
    slack: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    cbasis: &mut [Int],
    vbasis: &mut [Int],
) -> Int {
    s.get_basic_solution(x, slack, y, z, cbasis, vbasis)
}
pub fn ipx_get_parameters(s: &LpSolver) -> Parameters {
    s.get_parameters()
}
pub fn ipx_set_parameters(s: &mut LpSolver, p: Parameters) {
    s.set_parameters(p);
}
pub fn ipx_clear_model(s: &mut LpSolver) {
    s.clear_model();
}
pub fn ipx_get_basis(s: &LpSolver, cbasis: Option<&mut [Int]>, vbasis: Option<&mut [Int]>) -> Int {
    s.get_basis(cbasis, vbasis)
}
pub fn ipx_get_iterate(
    s: &LpSolver,
    x: Option<&mut [f64]>,
    y: Option<&mut [f64]>,
    zl: Option<&mut [f64]>,
    zu: Option<&mut [f64]>,
    xl: Option<&mut [f64]>,
    xu: Option<&mut [f64]>,
) -> Int {
    s.get_iterate(x, y, zl, zu, xl, xu)
}
pub fn ipx_get_kktmatrix(
    s: &LpSolver,
    ap: Option<&mut [Int]>,
    ai: Option<&mut [Int]>,
    ax: Option<&mut [f64]>,
    g: Option<&mut [f64]>,
) -> Int {
    s.get_kkt_matrix(ap, ai, ax, g)
}
pub fn ipx_symbolic_invert(
    s: &LpSolver,
    rows: Option<&mut [Int]>,
    cols: Option<&mut [Int]>,
) -> Int {
    s.symbolic_invert(rows, cols)
}
