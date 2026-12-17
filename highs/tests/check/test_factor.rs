//! Port of `check/TestFactor.cpp`.
//!
//! The C++ keeps the factor, the vectors and the LP in globals shared by the
//! helpers rowOut, iterate, testSolve and testSolveDense; here they are the
//! fields of `Globals`, fresh in each test, as each test is its own process.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::h_factor::{HFactor, InvertibleRepresentation};
use highs::util::h_factor_const::*;
use highs::util::h_vector::HVector;
use highs::util::highs_int::{HighsInt, HighsUInt};
use highs::util::highs_random::HighsRandom;
use highs::util::highs_sparse_matrix::HighsSparseMatrix;

const dev_run: bool = false;

#[derive(Default)]
struct Globals {
    rhs: HVector,
    col_aq: HVector,
    row_ep: HVector,
    basic_set: Vec<HighsInt>,
    solution: Vec<f64>,
    lp: HighsLp,
    num_col: HighsInt,
    num_row: HighsInt,
    basis_change: HighsInt,
    factor: HFactor,
}

fn factor_setup(g: &mut Globals) {
    g.factor.setup(
        &g.lp.a_matrix_,
        g.basic_set.len() as HighsInt,
        kDefaultPivotThreshold,
        kDefaultPivotTolerance,
        kHighsDebugLevelMin,
        None,
    );
}

#[test]
fn factor_borrows_current_inputs_and_shares_solves() {
    let mut factor = HFactor::default();
    {
        let mut matrix = HighsSparseMatrix::default();
        matrix.num_col_ = 3;
        matrix.num_row_ = 2;
        matrix.start_ = vec![0, 1, 2, 4];
        matrix.index_ = vec![0, 1, 0, 1];
        matrix.value_ = vec![1.0, 1.0, 1.0, 1.0];
        factor.setup(&matrix, 2, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
        let mut basis = [0, 1];
        assert_eq!(factor.build(&matrix, &mut basis, None), 0);

        matrix.value_ = vec![1.0, 4.0, 2.0, 1.0];
        let mut new_basis = [1, 2];
        assert_eq!(factor.build(&matrix, &mut new_basis, None), 0);
        assert_eq!(new_basis, [2, 1]);
        assert_eq!(basis, [0, 1]);
    }
    // B = [[2, 0], [1, 4]]. Both solves use the same factors after the inputs drop.
    std::thread::scope(|scope| {
        let forward = scope.spawn(|| {
            let mut rhs = HVector::default();
            rhs.setup(2);
            rhs.count = -1;
            rhs.array.copy_from_slice(&[6.0, 11.0]);
            factor.ftran_call(&mut rhs, 1.0, None);
            rhs.array
        });
        let mut rhs = HVector::default();
        rhs.setup(2);
        rhs.count = -1;
        rhs.array.copy_from_slice(&[8.0, 8.0]);
        factor.btran_call(&mut rhs, 1.0, None);
        assert_eq!(rhs.array, [3.0, 2.0]);
        assert_eq!(forward.join().unwrap(), [3.0, 2.0]);
    });
}

#[test]
fn factor_dense_tran() {
    let mut g = Globals::default();
    let avgas = false; // true;//
    let model = if avgas { "avgas" } else { "adlittle" };
    let filename = crate::instance(&format!("{model}.mps"));
    let mut highs = Highs::new();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    g.lp = highs.get_lp().clone();
    g.num_row = g.lp.num_row_;
    highs.run();
    g.basic_set.resize(g.num_row as usize, 0);
    // Get the optimal set of basic variables
    highs.get_basic_variables(&mut g.basic_set);
    for i_row in 0..g.num_row as usize {
        g.basic_set[i_row] = if g.basic_set[i_row] < 0 {
            g.num_col - g.basic_set[i_row] + 1
        } else {
            g.basic_set[i_row]
        };
    }
    factor_setup(&mut g);
    g.factor.build(&g.lp.a_matrix_, &mut g.basic_set, None);
    g.solution.resize(g.num_row as usize, 0.0);
    let mut random = HighsRandom::new(0);
    for i_row in 0..g.num_row as usize {
        g.solution[i_row] = random.fraction();
    }
    g.rhs.setup(g.num_row);
    assert!(test_solve_dense(&mut g));

    Highs::reset_thread_scheduler(true);
}

#[test]
fn factor_put_get_iterate() {
    let avgas = false; // true;//
    let model = if avgas { "avgas" } else { "adlittle" };
    let filename = crate::instance(&format!("{model}.mps"));
    let mut highs = Highs::new();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    // Switch off presolve so that recovery of DSE weights can be assessed
    highs.set_option_value("presolve", kHighsOffString);
    highs.run();
    let solution = highs.get_solution().clone();
    let basis = highs.get_basis().clone();
    // The C++ holds `const HighsLp& lp = highs.getLp()`: each read below
    // sees the LP as it is at that point
    let mut num_test: HighsInt = 0;
    let max_num_test: HighsInt = 10;
    let put_iterate = false;
    if dev_run {
        highs.set_option_value("highs_debug_level", 2);
        highs.set_option_value("log_dev_level", 2);
    }
    let mut i_col: HighsInt = 0;
    while i_col < highs.get_lp().num_col_ {
        let ic = i_col as usize;
        let value = solution.col_value[ic];
        let integer_value = value.round();
        if (value - integer_value).abs() < 1e-1 {
            i_col += 1;
            continue;
        }
        debug_assert!(basis.col_status[ic] == HighsBasisStatus::kBasic);
        let save_lower = highs.get_lp().col_lower_[ic];
        let save_upper = highs.get_lp().col_upper_[ic];
        let lower;
        let upper;
        if value < integer_value {
            lower = integer_value;
            upper = highs.get_lp().col_upper_[ic];
        } else {
            lower = integer_value + 1.0;
            upper = highs.get_lp().col_upper_[ic];
        }
        if lower > upper {
            i_col += 1;
            continue;
        }
        if dev_run {
            println!(
                "\nChanging bounds on column {i_col} (value {value}) from [{save_lower}, {save_upper}] to [{lower}, {upper}]"
            );
        }
        highs.change_col_bounds(i_col, lower, upper);
        if !put_iterate {
            assert!(highs.put_iterate() == HighsStatus::kOk);
        } else {
            assert!(highs.get_iterate() == HighsStatus::kOk);
        }
        num_test += 1;
        highs.run();
        if num_test == max_num_test {
            break;
        }
        highs.change_col_bounds(i_col, save_lower, save_upper);
        i_col += 1;
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn factor_get_set_invert() {
    let mut g = Globals::default();
    let avgas = false; // true;//
    let model = if avgas { "avgas" } else { "adlittle" };
    let filename = crate::instance(&format!("{model}.mps"));

    let mut highs = Highs::new();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    g.lp = highs.get_lp().clone();
    g.num_col = g.lp.num_col_;
    g.num_row = g.lp.num_row_;
    let variable_out: Vec<HighsInt>;
    let variable_in: Vec<HighsInt>;
    if avgas {
        variable_out = vec![16, 9, 15, 12, 8, 14];
        variable_in = vec![5, 2, 0, 4, 3, 6];
    } else {
        variable_out = vec![
            97, 151, 124, 101, 138, 130, 102, 143, 146, 140, 142, 116, 48, 1, 126, 134, 144, 117, 69, 3, 110, 101,
            31, 30, 56, 100, 139, 129, 128, 127, 53, 150, 114, 131, 113, 111, 108, 136, 63, 120, 106, 112, 123, 59,
            45, 71, 141, 132, 135, 121, 4, 144, 26, 145, 137, 98, 52, 6, 125, 134, 105, 27, 55, 147, 90, 103, 64, 3,
            99, 50, 58, 80, 117, 119,
        ];
        variable_in = vec![
            1, 69, 76, 95, 75, 71, 48, 56, 3, 77, 80, 6, 50, 55, 30, 31, 64, 53, 72, 101, 3, 134, 90, 51, 0, 2, 61,
            60, 59, 117, 52, 47, 63, 35, 38, 26, 41, 4, 144, 25, 44, 29, 45, 32, 24, 5, 68, 66, 56, 94, 67, 91, 27, 7,
            58, 18, 69, 92, 31, 63, 12, 14, 6, 74, 30, 11, 49, 79, 53, 81, 42, 82, 58, 1,
        ];
    }
    let mut random = HighsRandom::new(0);
    g.solution.resize(g.num_row as usize, 0.0);
    g.basic_set.clear();
    for i_row in 0..g.num_row {
        g.solution[i_row as usize] = random.fraction();
        g.basic_set.push(g.num_col + i_row);
    }
    g.rhs.setup(g.num_row);
    g.col_aq.setup(g.num_row);
    g.row_ep.setup(g.num_row);
    factor_setup(&mut g);
    g.factor.build(&g.lp.a_matrix_, &mut g.basic_set, None);
    let mut from_basis_change: HighsInt = 0;
    let mut to_basis_change: HighsInt = if avgas { 3 } else { 65 };
    g.basis_change = from_basis_change;
    while g.basis_change < to_basis_change {
        if g.basis_change == 50 {
            g.factor.build(&g.lp.a_matrix_, &mut g.basic_set, None);
        }
        let bc = g.basis_change as usize;
        assert!(iterate(&mut g, variable_out[bc], variable_in[bc]));
        g.basis_change += 1;
    }

    let get_basic_set = g.basic_set.clone();
    let invert: InvertibleRepresentation = g.factor.get_invert();
    let mut invert_set: Vec<InvertibleRepresentation> = Vec::new();
    from_basis_change = to_basis_change;
    to_basis_change = variable_out.len() as HighsInt;
    g.basis_change = from_basis_change;
    while g.basis_change < to_basis_change {
        let bc = g.basis_change as usize;
        assert!(iterate(&mut g, variable_out[bc], variable_in[bc]));
        invert_set.push(g.factor.get_invert());
        g.basis_change += 1;
    }
    g.basis_change = -1;
    g.basic_set.copy_from_slice(&get_basic_set);
    g.factor.set_invert(&invert);
    assert!(test_solve(&mut g));

    g.basis_change = from_basis_change;
    while g.basis_change < to_basis_change {
        let bc = g.basis_change as usize;
        assert!(iterate(&mut g, variable_out[bc], variable_in[bc]));
        g.basis_change += 1;
    }
}

#[test]
fn factor_zero_col_pivot_tolerance() {
    let mut highs = Highs::new();
    assert!(highs.set_option_value("output_flag", dev_run) == HighsStatus::kOk);
    assert!(highs.set_option_value("presolve", "off") == HighsStatus::kOk);

    // Near-dependent columns used to select a pivot below the absolute
    // tolerance, then discard a larger entry in that column.
    let mut model = HighsLp::default();
    model.num_col_ = 4;
    model.num_row_ = 5;
    model.col_cost_ = vec![0.0, 0.0, 0.0, 0.0];
    model.col_lower_ = vec![0.0, 0.0, 0.0, -kHighsInf];
    model.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    model.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    model.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, -1.0];
    model.a_matrix_.format_ = MatrixFormat::kColwise;
    model.a_matrix_.start_ = vec![0, 4, 8, 11, 14];
    model.a_matrix_.index_ = vec![0, 2, 3, 4, 0, 2, 3, 4, 0, 1, 4, 1, 2, 4];
    model.a_matrix_.value_ =
        vec![2.0, -1.0, 3e6, -1.0, -1e13, 1.0, -3000001.0, 1.0, 1.0, 1.0, -2.0, 1e7, -1e7, 1.0];
    assert!(highs.pass_model(model) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

fn row_out(g: &Globals, variable_out: HighsInt) -> HighsInt {
    for i_row in 0..g.num_row {
        if g.basic_set[i_row as usize] == variable_out {
            return i_row;
        }
    }
    -1
}

fn iterate(g: &mut Globals, variable_out: HighsInt, variable_in: HighsInt) -> bool {
    let row_out = row_out(g, variable_out);
    if row_out < 0 {
        return false;
    }
    g.row_ep.clear();
    g.row_ep.count = 1;
    g.row_ep.index[0] = row_out;
    g.row_ep.array[row_out as usize] = 1.0;
    g.row_ep.pack_flag = true;
    g.factor.btran_call(&mut g.row_ep, 1.0, None);

    g.col_aq.clear();
    g.col_aq.pack_flag = true;
    g.lp.a_matrix_.collect_aj(&mut g.col_aq, variable_in, 1.0);
    g.factor.ftran_call(&mut g.col_aq, 1.0, None);

    g.basic_set[row_out as usize] = variable_in;
    let mut rebuild_reason: HighsInt = 0;
    g.factor.update(&g.col_aq, &g.row_ep, row_out, &mut rebuild_reason, &g.lp.a_matrix_, &g.basic_set);
    if rebuild_reason != 0 {
        return false;
    }

    test_solve(g)
}

fn test_solve(g: &mut Globals) -> bool {
    let test_all = true;
    let test_sparse_ftran = test_all;
    let test_sparse_btran = test_all;
    let test_dense_ftran = test_all;
    let test_dense_btran = test_all;
    let check_basis_change: HighsInt = -66;
    let debug_report = g.basis_change == check_basis_change;
    if debug_report {
        println!("basis_change = {}", g.basis_change);
    }
    g.factor.set_debug_report(debug_report);
    let mut error_norm: f64;
    let num_row = g.num_row;
    // HighsRandom takes a HighsUInt seed, so basis_change = -1 wraps
    let mut random = HighsRandom::new(g.basis_change as HighsUInt);
    let mut i_col = random.integer_sup(num_row);
    if test_sparse_ftran {
        // Sparse FTRAN
        g.rhs.clear();
        g.lp.a_matrix_.collect_aj(&mut g.rhs, g.basic_set[i_col as usize], 1.0);
        g.factor.ftran_call(&mut g.rhs, 1.0, None);
        error_norm = 0.0;
        for i_row in 0..num_row {
            if i_row == i_col {
                error_norm = (1.0 - g.rhs.array[i_row as usize]).abs().max(error_norm);
            } else {
                error_norm = g.rhs.array[i_row as usize].abs().max(error_norm);
            }
        }
        if debug_report {
            println!("Sparse FTRAN {:2}: {}", g.basis_change, error_norm);
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    i_col = random.integer_sup(num_row);
    if test_sparse_btran {
        // Sparse BTRAN
        let mut unit = vec![0.0; num_row as usize];
        unit[i_col as usize] = 1.0;
        g.rhs.clear();
        for j_col in 0..num_row as usize {
            g.rhs.array[j_col] = g.lp.a_matrix_.compute_dot(&unit, g.basic_set[j_col]);
            if g.rhs.array[j_col] != 0.0 {
                let c = g.rhs.count as usize;
                g.rhs.index[c] = j_col as HighsInt;
                g.rhs.count += 1;
            }
        }
        g.factor.btran_call(&mut g.rhs, 1.0, None);
        error_norm = 0.0;
        for i_row in 0..num_row {
            if i_row == i_col {
                error_norm = (1.0 - g.rhs.array[i_row as usize]).abs().max(error_norm);
            } else {
                error_norm = g.rhs.array[i_row as usize].abs().max(error_norm);
            }
        }
        if debug_report {
            println!("Sparse BTRAN {:2}: {}", g.basis_change, error_norm);
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    if test_dense_ftran {
        // FTRAN
        g.rhs.clear();
        for j_col in 0..num_row as usize {
            g.lp.a_matrix_.collect_aj(&mut g.rhs, g.basic_set[j_col], g.solution[j_col]);
        }
        g.factor.ftran_call(&mut g.rhs, 1.0, None);
        error_norm = 0.0;
        for i_row in 0..num_row as usize {
            error_norm = (g.solution[i_row] - g.rhs.array[i_row]).abs().max(error_norm);
        }
        if debug_report {
            println!("Dense  FTRAN {:2}: {}", g.basis_change, error_norm);
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    if test_dense_btran {
        // BTRAN
        g.rhs.clear();
        for j_col in 0..num_row as usize {
            g.rhs.array[j_col] = g.lp.a_matrix_.compute_dot(&g.solution, g.basic_set[j_col]);
            if g.rhs.array[j_col] != 0.0 {
                let c = g.rhs.count as usize;
                g.rhs.index[c] = j_col as HighsInt;
                g.rhs.count += 1;
            }
        }
        g.factor.btran_call(&mut g.rhs, 1.0, None);
        error_norm = 0.0;
        for i_row in 0..num_row as usize {
            error_norm = (g.solution[i_row] - g.rhs.array[i_row]).abs().max(error_norm);
        }
        if debug_report {
            println!("Dense  BTRAN {:2}: {}", g.basis_change, error_norm);
        }
        if error_norm > 1e-4 {
            return false;
        }
    }
    g.factor.set_debug_report(false);
    true
}

fn test_solve_dense(g: &mut Globals) -> bool {
    let test_all = true;
    let test_sparse_ftran = test_all;
    let test_sparse_btran = test_all;
    let test_dense_ftran = test_all;
    let test_dense_btran = test_all;
    let mut rhs_dense: Vec<f64>;
    let mut error_norm: f64;
    let num_row = g.num_row;
    // Uninitialised in the C++ unless test_sparse_ftran, which it is
    let mut i_col: HighsInt = 0;
    if test_sparse_ftran {
        let mut random = HighsRandom::new(0);
        i_col = random.integer_sup(num_row);
        g.rhs.clear();
        g.lp.a_matrix_.collect_aj(&mut g.rhs, g.basic_set[i_col as usize], 1.0);
        rhs_dense = g.rhs.array.clone();
        g.factor.ftran_call_vec(&mut rhs_dense, None);
        error_norm = 0.0;
        for i_row in 0..num_row {
            if i_row == i_col {
                error_norm = (1.0 - rhs_dense[i_row as usize]).abs().max(error_norm);
            } else {
                error_norm = rhs_dense[i_row as usize].abs().max(error_norm);
            }
        }
        if dev_run {
            println!("Sparse  FTRAN: {error_norm}");
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    if test_dense_ftran {
        g.rhs.clear();
        for j_col in 0..num_row as usize {
            g.lp.a_matrix_.collect_aj(&mut g.rhs, g.basic_set[j_col], g.solution[j_col]);
        }
        rhs_dense = g.rhs.array.clone();
        g.factor.ftran_call_vec(&mut rhs_dense, None);
        error_norm = 0.0;
        for i_row in 0..num_row as usize {
            error_norm = (g.solution[i_row] - rhs_dense[i_row]).abs().max(error_norm);
        }
        if dev_run {
            println!("Dense   FTRAN: {error_norm}");
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    if test_sparse_btran {
        // Sparse BTRAN
        let mut unit = vec![0.0; num_row as usize];
        unit[i_col as usize] = 1.0;
        rhs_dense = Vec::new();
        for j_col in 0..num_row as usize {
            rhs_dense.push(g.lp.a_matrix_.compute_dot(&unit, g.basic_set[j_col]));
        }
        g.factor.btran_call_vec(&mut rhs_dense, None);
        error_norm = 0.0;
        for i_row in 0..num_row {
            if i_row == i_col {
                error_norm = (1.0 - rhs_dense[i_row as usize]).abs().max(error_norm);
            } else {
                error_norm = rhs_dense[i_row as usize].abs().max(error_norm);
            }
        }
        if dev_run {
            println!("Sparse  BTRAN: {error_norm}");
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    if test_dense_btran {
        // Dense BTRAN
        rhs_dense = Vec::new();
        for j_col in 0..num_row as usize {
            rhs_dense.push(g.lp.a_matrix_.compute_dot(&g.solution, g.basic_set[j_col]));
        }
        g.factor.btran_call_vec(&mut rhs_dense, None);
        error_norm = 0.0;
        for i_row in 0..num_row as usize {
            error_norm = (g.solution[i_row] - rhs_dense[i_row]).abs().max(error_norm);
        }
        if dev_run {
            println!("Sparse  BTRAN: {error_norm}");
        }
        if error_norm > 1e-4 {
            return false;
        }
    }

    true
}

#[test]
fn study_factor() {
    let dim: HighsInt = 3;
    let mut random = HighsRandom::new(0);
    let epsilon = 1e-9;
    let kPivotTolerance = 1e-8;
    let kNumericalTroubleTolerance_ = 1e-7;

    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 6;
    matrix.num_row_ = dim;
    matrix.start_ = vec![0, 2, 4, 6, 8, 10, 12];
    matrix.index_ = vec![0, 1, 1, 2, 0, 2, 0, 2, 0, 2, 0, 2];
    // The C++ evaluates the initialiser list in order
    let v8 = 1.0 + epsilon * random.fraction();
    let v9 = 1.0 + epsilon * random.fraction();
    matrix.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, v8, v9, 1.0, -1.0];
    let kParallelTo2: HighsInt = dim;
    let kAlmostParallelTo2: HighsInt = kParallelTo2 + 1;
    let kOrthogonalTo2: HighsInt = kAlmostParallelTo2 + 1;
    let mut hat_a_q = HVector::default();
    let mut pi_p = HVector::default();
    let mut rhs = HVector::default();
    hat_a_q.setup(dim);
    pi_p.setup(dim);
    rhs.setup(dim);
    let mut basis: Vec<HighsInt> = vec![0, 1, 2];
    let mut factor = HFactor::default();
    factor.setup(&matrix, dim, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);

    struct State {
        update_count: HighsInt,
        update_solve_synthetic_tick: f64,
        invert_synthetic_tick: f64,
        hint: HighsInt,
    }
    let illegal_hint: HighsInt = -kHighsIInf;
    let mut st = State { update_count: 0, update_solve_synthetic_tick: 0.0, invert_synthetic_tick: 0.0, hint: illegal_hint };

    let logging = dev_run; // true; //

    let test_invert = |factor: &mut HFactor, rhs: &mut HVector, random: &mut HighsRandom, basis: &[HighsInt]| -> f64 {
        let mut solution: Vec<f64> = Vec::new();
        rhs.clear();
        for i_col in 0..dim as usize {
            let value = random.fraction();
            solution.push(value);
            let i_var = basis[i_col];
            if i_var < matrix.num_col_ {
                for i_el in matrix.start_[i_var as usize]..matrix.start_[i_var as usize + 1] {
                    rhs.array[matrix.index_[i_el as usize] as usize] += matrix.value_[i_el as usize] * value;
                }
            } else {
                rhs.array[(i_var - matrix.num_col_) as usize] += value;
            }
        }
        rhs.count = dim;
        factor.ftran_call(rhs, 1.0, None);
        let mut error = 0.0;
        for i_col in 0..dim as usize {
            error += (rhs.array[i_col] - solution[i_col]).abs();
        }
        error
    };

    let print_basis = |when: &str, basis: &[HighsInt]| {
        if !logging {
            return;
        }
        let list: Vec<String> = basis.iter().map(|b| b.to_string()).collect();
        println!("{when}, basis is [{}]", list.join(", "));
    };

    macro_rules! analyse_factor {
        () => {{
            let error = test_invert(&mut factor, &mut rhs, &mut random, &basis);
            if logging {
                println!(
                    "After update {:3}: INVERT error = {:1.1e}; Ticks: INVERT = {:9}; UPDATE solve = {:9}",
                    st.update_count,
                    error,
                    st.invert_synthetic_tick as i32,
                    st.update_solve_synthetic_tick as i32
                );
            }
            error < 1e-10
        }};
    }

    macro_rules! invert {
        () => {{
            print_basis("\nBefore INVERT", &basis);
            let rank_deficiency = factor.build(&matrix, &mut basis, None);
            st.update_count = 0;
            st.update_solve_synthetic_tick = 0.0;
            st.invert_synthetic_tick = factor.build_synthetic_tick;
            // If the basis matrix is singular, then the simplex solver
            // back-tracks to the basis half way through the previous
            // sequence of updates, and refactors
            if rank_deficiency != 0 && logging {
                println!("Basis matrix has rank deficiency of {rank_deficiency}");
            }
            print_basis("After  INVERT", &basis);
            if logging {
                let e = test_invert(&mut factor, &mut rhs, &mut random, &basis);
                println!("INVERT error = {e}\n");
            }
        }};
    }

    macro_rules! update_ok {
        ($entering_column:expr, $leaving_row:expr) => {{
            let entering_column: HighsInt = $entering_column;
            let leaving_row: HighsInt = $leaving_row;
            hat_a_q.clear();
            matrix.collect_aj(&mut hat_a_q, entering_column, 1.0);
            hat_a_q.pack_flag = true;
            factor.ftran_call(&mut hat_a_q, 1.0, None);
            st.update_solve_synthetic_tick += hat_a_q.synthetic_tick;

            pi_p.clear();
            pi_p.count = 1;
            pi_p.index[0] = leaving_row;
            pi_p.array[leaving_row as usize] = 1.0;
            pi_p.pack_flag = true;
            factor.btran_call(&mut pi_p, 1.0, None);
            st.update_solve_synthetic_tick += pi_p.synthetic_tick;

            // The pivot is e_p^T.B^{-1}.a_q, computed both ways
            let pivot0 = hat_a_q.array[leaving_row as usize];
            let mut pivot1: f64;
            if entering_column < matrix.num_col_ {
                pivot1 = 0.0;
                for i_el in matrix.start_[entering_column as usize]..matrix.start_[entering_column as usize + 1] {
                    pivot1 += matrix.value_[i_el as usize] * pi_p.array[matrix.index_[i_el as usize] as usize];
                }
            } else {
                pivot1 = pi_p.array[(entering_column - matrix.num_col_) as usize];
            }

            let numerical_trouble = (pivot0 - pivot1).abs() / pivot0.abs().min(pivot1.abs());
            let bad_pivot = pivot0.abs() < kPivotTolerance;
            let bad_numerics = bad_pivot || numerical_trouble > kNumericalTroubleTolerance_;
            if (bad_pivot || bad_numerics) && logging {
                println!(
                    "{:4} pivot; {:4} numerics: pivot0 = {}; pivot1 = {} => numerical_trouble = {}",
                    if bad_pivot { "Bad " } else { "Good" },
                    if bad_numerics { "Bad " } else { "Good" },
                    pivot0,
                    pivot1,
                    numerical_trouble
                );
            }
            st.update_count += 1;
            let pass_leaving_row = leaving_row;
            factor.update(&hat_a_q, &pi_p, pass_leaving_row, &mut st.hint, &matrix, &basis);
            debug_assert!(st.hint == illegal_hint);
            basis[leaving_row as usize] = entering_column;
            analyse_factor!()
        }};
    }

    macro_rules! replace_structurals {
        () => {{
            // Have to introduce logicals in this order to avoid singularity
            for i_row in (0..dim).rev() {
                assert!(update_ok!(matrix.num_col_ + i_row, i_row));
            }
        }};
    }

    macro_rules! replace_logicals {
        () => {{
            for i_row in 0..dim {
                assert!(update_ok!(i_row, i_row));
            }
        }};
    }

    let heading = |text: &str| {
        if logging {
            let rule = "=".repeat(text.len() + 2);
            println!("\n{rule}\n {text}\n{rule}");
        }
    };
    invert!();

    replace_structurals!();
    replace_logicals!();
    replace_structurals!();
    replace_logicals!();

    if st.update_solve_synthetic_tick > st.invert_synthetic_tick {
        invert!();
    }

    let ok_basis = basis.clone();
    // Column kParallelTo2 is the same as column 2, so replacing basis entry
    // 2 by kParallelTo2 yields a singular matrix
    let mut text = "Introducing an exactly parallel column so the basis matrix is exactly singular";
    let mut pivot_row: HighsInt = 2;
    debug_assert!(basis[pivot_row as usize] != 2);
    heading(text);
    assert!(!update_ok!(kParallelTo2, pivot_row));

    // Factor the singular basis
    invert!();
    // Recover the non-singular basis [2, 1, 0]: assigned in place, since
    // the factor holds a pointer to basis
    basis.copy_from_slice(&ok_basis);
    invert!();

    // Column kAlmostParallelTo2 is almost the same as column 2, so the basis
    // matrix becomes ill-conditioned
    text = "Introducing a near-parallel column so the basis matrix is near singular";
    pivot_row = 0;
    debug_assert!(basis[pivot_row as usize] != 2);
    heading(text);
    assert!(!update_ok!(kAlmostParallelTo2, pivot_row));

    // Column kOrthogonalTo2 is orthogonal to column 2, so replacing
    // kAlmostParallelTo2 by it makes the basis matrix well-conditioned again
    text = "Introducing a orthogonal column so the basis matrix is well conditioned";
    heading(text);
    assert!(update_ok!(kOrthogonalTo2, pivot_row));
}
