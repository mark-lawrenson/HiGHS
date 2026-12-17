//! Port of `check/TestIpx.cpp`: IPX from its own interface, on afiro.

use highs::highs_api::highs::Highs;
use highs::ipm::ipx::ipx_internal::Info;
use highs::ipm::ipx::ipx_internal::Parameters;
use highs::ipm::ipx::ipx_status::*;
use highs::ipm::ipx::lp_solver::LpSolver;
use highs::lp_data::h_const::kHighsInf;
use highs::lp_data::highs_callback::HighsCallback;
use highs::parallel::highs_parallel as parallel;
use highs::util::highs_int::HighsInt;

const DEV_RUN: bool = false;

type Int = HighsInt;

const NUM_VAR: usize = 12;
const NUM_CONSTR: usize = 9;
const OFFSET: f64 = 0.0;
const OBJ: [f64; NUM_VAR] = [-0.2194, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.32, -0.5564, 0.6, -0.48];
const LB: [f64; NUM_VAR] = [0.0; NUM_VAR];
const UB: [f64; NUM_VAR] = [
    80.0, 283.303, 283.303, 312.813, 349.187, f64::INFINITY, f64::INFINITY, f64::INFINITY, 57.201, 500.0,
    500.501, 357.501,
];
// Constraint matrix in CSC format with 0-based indexing.
const AP: [Int; 13] = [0, 2, 6, 10, 14, 18, 20, 22, 24, 26, 28, 30, 32];
const AI: [Int; 32] = [0, 5, 1, 6, 7, 8, 2, 6, 7, 8, 3, 6, 7, 8, 4, 6, 7, 8, 1, 2, 2, 3, 2, 4, 0, 6, 0, 5, 2, 5, 5, 7];
const AX: [f64; 32] = [
    -1.0, 0.301, 1.0, -1.0, 0.301, 1.06, 1.0, -1.0, 0.313, 1.06, 1.0, -1.0, 0.313, 0.96, 1.0, -1.0, 0.326, 0.86,
    -1.0, 0.99078, 1.00922, -1.0, 1.01802, -1.0, 1.4, 1.0, 0.109, -1.0, -0.419111, 1.0, 1.4, -1.0,
];
const RHS: [f64; NUM_CONSTR] = [0.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 44.0, 300.0];
const CONSTR_TYPE: [u8; NUM_CONSTR] = [b'<', b'<', b'=', b'<', b'<', b'=', b'<', b'<', b'<'];

#[test]
fn test_ipx() {
    let mut lps = LpSolver::new();
    let mut parameters = Parameters::default();
    if !DEV_RUN {
        parameters.display = 0;
    }
    parameters.highs_logging = false;
    parameters.timeless_log = false;
    parameters.time_limit = kHighsInf;
    lps.set_parameters(parameters);

    // Solve the LP.
    let load_status: Int =
        lps.load_model(NUM_VAR as Int, OFFSET, &OBJ, &LB, &UB, NUM_CONSTR as Int, &AP, &AI, &AX, &RHS, &CONSTR_TYPE);
    assert!(load_status == 0);

    parallel::initialize_scheduler(0);

    // set empty callback to avoid issues
    let mut callback = HighsCallback::new(None);

    let status: Int = lps.with_callback(&mut callback, LpSolver::solve);
    let is_solved = status == IPX_STATUS_solved;
    assert!(is_solved);

    // Get solver and solution information.
    let info: Info = lps.get_info();

    // Get the interior solution (available if IPM was started).
    let (mut x, mut xl, mut xu, mut slack) = ([0.0; NUM_VAR], [0.0; NUM_VAR], [0.0; NUM_VAR], [0.0; NUM_CONSTR]);
    let (mut y, mut zl, mut zu) = ([0.0; NUM_CONSTR], [0.0; NUM_VAR], [0.0; NUM_VAR]);
    lps.get_interior_solution(&mut x, &mut xl, &mut xu, &mut slack, &mut y, &mut zl, &mut zu);

    assert!((x[11] - 339.9).abs() < 1.0);
    assert!((xl[11] - 339.94).abs() < 1.0);
    assert!((xu[11] - 17.55).abs() < 1.0);
    assert!((slack[8] - 234.76).abs() < 1.0);
    assert!(y[8].abs() < 1.0);
    assert!(zl[11].abs() < 1.0);
    assert!(zu[11].abs() < 1.0);

    // Get the basic solution (available if crossover terminated without error).
    let (mut ipx_col_value, mut ipx_row_value) = ([0.0; NUM_VAR], [0.0; NUM_CONSTR]);
    let (mut ipx_row_dual, mut ipx_col_dual) = ([0.0; NUM_CONSTR], [0.0; NUM_VAR]);
    let (mut ipx_row_status, mut ipx_col_status): ([Int; NUM_CONSTR], [Int; NUM_VAR]) = ([0; NUM_CONSTR], [0; NUM_VAR]);
    lps.get_basic_solution(
        &mut ipx_col_value, &mut ipx_row_value, &mut ipx_row_dual, &mut ipx_col_dual, &mut ipx_row_status,
        &mut ipx_col_status,
    );
    assert!((ipx_col_value[11] - 339.9).abs() < 1.0);

    let _ = info;

    // hack to reset scheduler
    Highs::reset_thread_scheduler(true);
}

#[test]
fn basiclu_sparse_update_and_transpose() {
    use highs::ipm::basiclu::basiclu::*;
    let mut lu = basiclu_object::default();
    assert_eq!(basiclu_obj_initialize(&mut lu, 3), BASICLU_OK);
    let ptr = [0, 2, 5, 7];
    let rows = [0, 1, 0, 1, 2, 1, 2];
    let values = [4., 2., 1., 5., 3., 1., 6.];
    assert_eq!(basiclu_obj_factorize(&mut lu, &ptr, &ptr[1..], &rows, &values), BASICLU_OK);

    // Replace column 1 by 7 e₁. The forward and transpose solves share
    // the same stores, and the update still needs the forward pivot.
    assert_eq!(basiclu_obj_solve_for_update(&mut lu, 1, &[1], Some(&[7.]), b'N', 1), BASICLU_OK);
    let pivot = lu.lhs[1];
    assert_eq!(basiclu_obj_solve_for_update(&mut lu, 0, &[1], None, b'T', 0), BASICLU_OK);
    assert_eq!(basiclu_obj_update(&mut lu, pivot), BASICLU_OK);
    assert_eq!(basiclu_obj_solve_sparse(&mut lu, 2, &[1, 2], &[-14., 16.], b'T'), BASICLU_OK);
    let mut x = [0.; 3];
    assert_eq!(basiclu_obj_solve_dense(&mut lu, &[4., -9., 18.], &mut x, b'N'), BASICLU_OK);
    for (i, expected) in [1., -2., 3.].into_iter().enumerate() {
        assert!((x[i] - expected).abs() < 1e-12);
        assert!((lu.lhs[i] - expected).abs() < 1e-12);
    }
}
