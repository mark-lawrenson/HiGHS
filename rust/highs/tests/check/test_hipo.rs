//! Port of `check/TestHipo.cpp`.
use highs::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
use highs::ipm::hipo::auxiliary::int_config::Int;
use highs::ipm::hipo::factorhighs::factor_highs::{FHsolver, StopCallback};
use highs::ipm::hipo::factorhighs::factor_highs_c_api::*;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

// A stop callback that returns nonzero stops the METIS and AMD orderings,
// which then fail. HiPO uses this for its time limit. The matrix is a grid
// Laplacian, large enough that both orderings check the callback
#[test]
fn test_hipo_ordering_stop() {
    if !HighsExternalApi::is_available::<highs_extras::metis>()
        || !HighsExternalApi::is_available::<highs_extras::amd>()
    {
        return;
    }
    // Lower triangle, with the diagonal, in CSC format
    let m: Int = 300;
    let n: Int = m * m;
    let mut ptr: Vec<Int> = vec![0];
    let mut rows: Vec<Int> = Vec::new();
    for k in 0..n {
        rows.push(k);
        if k % m < m - 1 {
            rows.push(k + 1);
        }
        if k + m < n {
            rows.push(k + m);
        }
        ptr.push(rows.len() as Int);
    }
    let nz = rows.len() as Int;
    let mut perm: Vec<Int> = vec![0; n as usize];

    let mut FH = FHsolver::default();
    assert!(FH.reorder_metis(n, nz, &rows, &ptr, &mut perm, false, 0) == 0);
    assert!(FH.reorder_amd(n, nz, &rows, &ptr, &mut perm, false) == 0);

    let stop: StopCallback = |_| 1;
    FH.set_stop_callback(Some(stop), std::ptr::null_mut());
    assert!(FH.reorder_metis(n, nz, &rows, &ptr, &mut perm, false, 0) != 0);
    assert!(FH.reorder_amd(n, nz, &rows, &ptr, &mut perm, false) != 0);
}

#[test]
fn test_hipo_linear_solver() {
    // problem size
    const n: HighsInt = 5;
    const nz: HighsInt = 10;

    // define the lower triangle in CSC format, with 0-based indexing
    let ptr: [HighsInt; (n + 1) as usize] = [0, 3, 5, 8, 9, 10];
    let rows: [HighsInt; nz as usize] = [0, 2, 3, 1, 2, 2, 3, 4, 3, 4];
    let vals: [f64; nz as usize] = [5., 3., 4., 3., 2., 9., -1., 1., 8., 1.];

    // matrix is spd, so expect all pivots to be positive
    let signs: [HighsInt; n as usize] = [1, 1, 1, 1, 1];

    // rhs and expected solution
    let mut rhs: [f64; n as usize] = [1., 2., 3., 4., 5.];
    let lhs: [f64; n as usize] = [
        0.457627118644068,
        1.118644067796610,
        -0.677966101694915,
        0.186440677966102,
        5.677966101694915,
    ];

    // initialise with default number of threads
    let num_threads = 0;
    let initialise_status = factor_highs_initialise(num_threads);
    if initialise_status != 0 {
        return;
    }

    let mut S = factor_highs_symbolic_create();
    let mut FH = factor_highs_create();

    // set options
    let logging_on = dev_run as HighsInt;
    factor_highs_set_logging(&mut FH, logging_on);

    let block_size = 64;
    factor_highs_set_block_size(&mut FH, block_size);

    let pivoting_off = 0;
    factor_highs_set_pivoting(&mut FH, pivoting_off);

    factor_highs_set_regularisation(&mut FH, 0.0, 0.0);

    let (parallel_tree, parallel_node) = (1, 1);
    factor_highs_set_parallel(&mut FH, parallel_tree, parallel_node);

    let (parallel_forward, parallel_backward, parallel_diag) = (1, 1, 1);
    factor_highs_set_parallel_solve(&mut FH, parallel_forward, parallel_backward, parallel_diag);

    // compute ordering with metis
    let mut perm: [HighsInt; n as usize] = [0; n as usize];
    let metis_status = factor_highs_reorder_metis(&mut FH, n, nz, &rows, &ptr, &mut perm);
    assert!(metis_status == 0);

    // perform analyse phase
    let analyse_status = factor_highs_analyse(&mut FH, &mut S, n, nz, &rows, &ptr, &signs, &perm);
    assert!(analyse_status == 0);

    // print extended statistics of symbolic factorisation
    let verbose = 1;
    factor_highs_symbolic_print(&mut FH, &mut S, verbose);

    // factorise the matrix
    let factorise_status = factor_highs_factorise(&mut FH, &S, n, nz, &rows, &ptr, &vals);
    assert!(factorise_status == 0);

    // compute the inertia of the factorisation
    let (mut pos, mut neg, mut zero): (HighsInt, HighsInt, HighsInt) = (0, 0, 0);
    let zero_tolerance = 1e-16;
    factor_highs_inertia(&mut FH, &mut pos, &mut neg, &mut zero, zero_tolerance);

    // triangular solve
    let solve_status = factor_highs_solve(&mut FH, &mut rhs, 1);
    assert!(solve_status == 0);

    // compute error
    let mut error = 0.0;
    for i in 0..n as usize {
        error += (rhs[i] - lhs[i]).abs();
    }
    assert!(error < 1e-12);

    // terminate
    factor_highs_symbolic_destroy(S);
    factor_highs_destroy(FH);
    factor_highs_terminate();
}
