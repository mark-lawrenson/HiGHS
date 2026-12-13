//! Port of `check/TestQpOracle.cpp`.
use highs::highs_api::highs::*;
use highs::io::highs_io::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::h_struct::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_status::*;
use highs::model::highs_hessian::*;
use highs::model::highs_model::*;
use highs::util::highs_int::*;
use highs::util::highs_random::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const dev_run: bool = false;
const inf: f64 = kHighsInf;
const double_equal_tolerance: f64 = 1e-5;

#[cfg(not(feature = "hipo"))]
fn solvers() -> Vec<&'static str> {
    vec![kQpAsmString]
}
#[cfg(feature = "hipo")]
fn solvers() -> Vec<&'static str> {
    vec![kQpAsmString, kHipoString]
}

/// What the customised oracle of hessian-oracle-check is told to get wrong.
#[derive(Default)]
struct OracleFaults {
    no_entry_call: AtomicBool,
    no_column_call: AtomicBool,
    no_product_call: AtomicBool,
    column_error: AtomicBool,
    product_error: AtomicBool,
}

fn square_hessian_oracle_body(hessian: &HighsHessian, faults: &OracleFaults, request: HessianRequest<'_>) -> bool {
    assert_eq!(hessian.format_, HessianFormat::kSquare);
    let column = |col: HighsInt| hessian.start_[col as usize]..hessian.start_[col as usize + 1];
    let dim = hessian.dim_ as usize;
    match request {
        HessianRequest::HasProduct => return !faults.no_product_call.load(Ordering::Relaxed),
        HessianRequest::Entry { col, row, value } => {
            assert!((0..hessian.dim_).contains(&col));
            assert!((0..hessian.dim_).contains(&row));
            *value = 0.0;
            if faults.no_entry_call.load(Ordering::Relaxed) {
                return false;
            }
            for k in column(col) {
                if hessian.index_[k as usize] == row {
                    *value = hessian.value_[k as usize];
                    break;
                }
            }
        }
        HessianRequest::Column { col, count, indices, values } => {
            assert!((0..hessian.dim_).contains(&col));
            assert!(indices.len() >= dim && values.len() >= dim);
            if faults.no_column_call.load(Ordering::Relaxed) {
                return false;
            }
            *count = 0;
            if faults.column_error.load(Ordering::Relaxed) && col == 1 {
                return true;
            }
            for k in column(col) {
                indices[*count as usize] = hessian.index_[k as usize];
                values[*count as usize] = hessian.value_[k as usize];
                *count += 1;
            }
        }
        HessianRequest::Product { indices, x, output } => {
            assert_eq!(x.len(), dim);
            assert_eq!(output.len(), dim);
            if faults.no_product_call.load(Ordering::Relaxed) {
                return false;
            }
            if faults.product_error.load(Ordering::Relaxed) && indices.is_some_and(|i| i.len() == 4) {
                return true;
            }
            let mut add_column = |col: HighsInt| {
                for k in column(col) {
                    let row = hessian.index_[k as usize];
                    output[row as usize] += hessian.value_[k as usize] * x[col as usize];
                }
            };
            if let Some(indices) = indices {
                for &col in indices {
                    add_column(col);
                }
            } else {
                for col in 0..hessian.dim_ {
                    add_column(col);
                }
            }
        }
    }
    true
}

fn oracle_call_square_hessian(hessian: HighsHessian) -> HighsHessianFunctionType {
    let faults = OracleFaults::default();
    Arc::new(move |request| square_hessian_oracle_body(&hessian, &faults, request))
}

#[test]
fn cloned_model_owns_oracle_until_cleared() {
    let square = Arc::new(get_hessian5().to_square());
    let weak = Arc::downgrade(&square);
    let mut model = HighsModel::default();
    model.hessian_ = get_hessian5();
    add_vars(&mut model);
    let mut h = Highs::default();
    assert_eq!(h.pass_model(model.lp_), HighsStatus::kOk);
    let faults = OracleFaults::default();
    let callback = move |request: HessianRequest<'_>| square_hessian_oracle_body(&square, &faults, request);
    assert_eq!(h.pass_hessian_oracle(5, Some(Arc::new(callback))), HighsStatus::kOk);
    let mut cloned = h.get_model().clone();
    drop(h);
    let oracle = &mut cloned.hessian_.oracle_;
    assert_eq!(oracle.diagonal(0), 5.0);
    let mut result = [0.; 5];
    oracle.product_sparse(1, Some(&[0, 3]), &[2., 0., 0., 9., 0.], &mut result);
    assert_eq!(result, [10., 2., 0., -2., 4.]);
    assert!(weak.upgrade().is_some());
    oracle.clear();
    assert!(weak.upgrade().is_none());
}

#[test]
fn hessian_oracle_check() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    let mut model = HighsModel::default();
    model.hessian_ = get_hessian5();
    // Add an LP so that the Hessian can be passed
    add_vars(&mut model);

    let zero_diagonal_col: HighsInt = 2;
    let zero_diagonal_el = 6usize;
    assert_eq!(model.hessian_.index_[zero_diagonal_el], zero_diagonal_col);
    let zero_diagonal_original_value = model.hessian_.value_[zero_diagonal_el];
    assert_ne!(zero_diagonal_original_value, 0.0);

    h.pass_model(model.clone());
    h.set_option_value("qp_regularization_value", 0.0);
    h.run();
    h.write_solution("", 1);

    let lp = model.lp_.clone();
    let hessian = &mut model.hessian_;
    hessian.value_[zero_diagonal_el] = 0.0;

    let square = Arc::new(Mutex::new(hessian.to_square()));
    if dev_run {
        square.lock().unwrap().print("");
    }

    // Now define the triangular instance without the explicit diagonal
    // zero or diagonal entry first in each packed column (cf col
    // 1). Can't do this from the outset, because HighsHessian::toSquare
    // assumes that the Hessian is triangular with the first entry in
    // each packed column being the diagonal entry
    hessian.start_ = vec![0, 4, 6, 7, 9, 10];
    hessian.index_ = vec![0, 1, 3, 4, 4, 1, 3, 3, 4, 4];
    hessian.value_ = vec![5.0, 1.0, -1.0, 2.0, 1.0, 4.0, -1.0, 3.0, -2.0, 2.0];
    if dev_run {
        hessian.print("");
    }

    let return_status = h.pass_model(lp.clone());
    assert_eq!(return_status, HighsStatus::kOk);

    // No oracle defined returns error
    assert_eq!(h.check_hessian_oracle(false), HighsStatus::kError);

    let oracle: HighsHessianFunctionType = {
        let square = square.clone();
        let faults = OracleFaults::default();
        Arc::new(move |request| square_hessian_oracle_body(&square.lock().unwrap(), &faults, request))
    };
    assert_eq!(h.pass_hessian_oracle(lp.num_col_, Some(oracle)), HighsStatus::kOk);

    // Check the method to extract Hessian entries from the oracle
    //
    // This is used to form the Hessian as a matrix in
    // Highs::checkHessianOracle(), so has to be tested externally
    {
        let oracle = &h.get_model().hessian_.oracle_;
        let mut column: Vec<f64> = Vec::new();
        for i_col in 0..lp.num_col_ {
            column.clear();
            column.resize(lp.num_col_ as usize, 0.0);
            for i_el in hessian.start_[i_col as usize]..hessian.start_[i_col as usize + 1] {
                column[hessian.index_[i_el as usize] as usize] = hessian.value_[i_el as usize];
            }
            assert_eq!(oracle.diagonal(i_col), column[i_col as usize]);
            for i_row in i_col + 1..lp.num_col_ {
                assert_eq!(oracle.entry(i_row, i_col), column[i_row as usize]);
                assert_eq!(oracle.entry(i_col, i_row), column[i_row as usize]);
            }
        }
    }
    // Test the asymmetry check:
    //
    // By replacing the zero (2, 4) entry with a nonzero
    let zero_el = square.lock().unwrap().num_nz();
    let zero_entry_row: HighsInt = 2;
    let zero_entry_col: HighsInt = 4;
    assert_eq!(h.get_model().hessian_.oracle_.entry(zero_entry_row, zero_entry_col), 0.0);

    // Replacing the zero (2, 4) entry with a nonzero
    let mut matrix = square.lock().unwrap();
    matrix.start_[zero_entry_col as usize + 1] += 1;
    matrix.index_.push(zero_entry_row);
    matrix.value_.push(1.0);
    if dev_run {
        matrix.print("Added nonzero");
    }
    drop(matrix);
    // Asymmetry yields error
    assert_eq!(h.check_hessian_oracle(true), HighsStatus::kError);

    // Remove the nonzero from the (2, 4) entry
    let mut matrix = square.lock().unwrap();
    matrix.start_[zero_entry_col as usize + 1] -= 1;
    matrix.index_.resize(zero_el as usize, 0);
    matrix.value_.resize(zero_el as usize, 0.0);
    if dev_run {
        matrix.print("Reversion 0");
    }

    // By perturbing the (0, 3) entry by less than the asymmetry
    // tolerance
    let nonzero_entry_row: HighsInt = 0;
    let nonzero_entry_col: HighsInt = 3;
    let mut nonzero_el: HighsInt = -1;
    for i_el in matrix.start_[nonzero_entry_col as usize]
        ..matrix.start_[nonzero_entry_col as usize + 1]
    {
        if matrix.index_[i_el as usize] == nonzero_entry_row {
            nonzero_el = i_el;
            break;
        }
    }
    assert!(nonzero_el >= 0);
    let nonzero_el = nonzero_el as usize;
    drop(matrix);
    let nonzero_value = h.get_model().hessian_.oracle_.entry(nonzero_entry_row, nonzero_entry_col);
    let mut matrix = square.lock().unwrap();
    assert_ne!(nonzero_value, 0.0);
    assert_eq!(matrix.index_[nonzero_el], nonzero_entry_row);
    assert_eq!(matrix.value_[nonzero_el], nonzero_value);

    matrix.value_[nonzero_el] += 0.5 * kSquareHessianAsymmetryTolerance;
    if dev_run {
        matrix.print("Perturbed nonzero");
    }
    drop(matrix);
    // Perturbed nonzero yields warning
    assert_eq!(h.check_hessian_oracle(false), HighsStatus::kWarning);
    // Restore the nonzero value
    let mut matrix = square.lock().unwrap();
    matrix.value_[nonzero_el] = nonzero_value;

    if dev_run {
        matrix.print("Reversion 1");
    }

    drop(matrix);
    // Oracle should be OK
    let mut status = h.check_hessian_oracle(false);
    if dev_run {
        println!("Check for square Hessian oracle has status {}\n", h.highs_status_to_string(status));
    }
    assert_eq!(status, HighsStatus::kOk);

    // Define a customisable oracle to test recovery from absence of
    // entry or column calls, error handling and code coveage
    let faults = Arc::new(OracleFaults::default());
    let customised: HighsHessianFunctionType = {
        let faults = faults.clone();
        Arc::new(move |request| square_hessian_oracle_body(&square.lock().unwrap(), &faults, request))
    };
    assert_eq!(h.pass_hessian_oracle(lp.num_col_, Some(customised.clone())), HighsStatus::kOk);

    let check_log = |h: &Highs, status: HighsStatus, insert: &str| {
        if dev_run {
            println!(
                "Check for customised square Hessian oracle {}has status {}\n",
                insert,
                h.highs_status_to_string(status)
            );
        }
    };
    // Default oracle should be OK
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "");
    assert_eq!(status, HighsStatus::kOk);

    // With a column error
    faults.column_error.store(true, Ordering::Relaxed);
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "with column error ");
    assert_eq!(status, HighsStatus::kError);
    faults.column_error.store(false, Ordering::Relaxed);

    // With a product error
    faults.product_error.store(true, Ordering::Relaxed);
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "with product error ");
    assert_eq!(status, HighsStatus::kError);
    faults.product_error.store(false, Ordering::Relaxed);

    // With no entry call or column call, the Hessian oracle is valid

    // With no entry call
    faults.no_entry_call.store(true, Ordering::Relaxed);
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "with no entry call ");
    assert_eq!(status, HighsStatus::kOk);
    faults.no_entry_call.store(false, Ordering::Relaxed);

    // With no column call
    faults.no_column_call.store(true, Ordering::Relaxed);
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "with no column call ");
    assert_eq!(status, HighsStatus::kOk);
    faults.no_column_call.store(false, Ordering::Relaxed);

    // With no entry call and column call
    faults.no_entry_call.store(true, Ordering::Relaxed);
    faults.no_column_call.store(true, Ordering::Relaxed);
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "with no entry or column call ");
    assert_eq!(status, HighsStatus::kOk);
    faults.no_entry_call.store(false, Ordering::Relaxed);
    faults.no_column_call.store(false, Ordering::Relaxed);

    // With no product call, the Hessian oracle is not valid
    faults.no_product_call.store(true, Ordering::Relaxed);
    status = h.check_hessian_oracle(false);
    check_log(&h, status, "with no product call ");
    assert_eq!(status, HighsStatus::kError);

    // Code coverage of code testing for passing an invalid Hessian oracle
    status = h.pass_hessian_oracle(0, Some(customised.clone()));
    assert_eq!(status, HighsStatus::kWarning);
    if dev_run {
        println!(
            "Check for passing Hessian oracle with zero dimension has status {}\n",
            h.highs_status_to_string(status)
        );
    }

    status = h.pass_hessian_oracle(lp.num_col_, Some(customised));
    assert_eq!(status, HighsStatus::kError);
    if dev_run {
        println!("Check for passing invalid Hessian oracle has status {}\n", h.highs_status_to_string(status));
    }
}

#[test]
fn hessian_oracle_solve() {
    let header = |k: HighsInt, message: &str| {
        if !dev_run {
            return;
        }
        println!("\n==============================");
        println!("Case {}: {}", k, message);
        println!("==============================\n");
    };
    let from_k: HighsInt = 0;
    for k in from_k..4 {
        if k == 0 {
            header(k, "Hessian - diagonal of dimension 4");
            let hessian = get_hessian_diagonal4();
            test_uncon_con_oracle_solve(&hessian);
        } else if k == 1 {
            header(k, "Hessian - diagonal of dimension 4 with zero entry");
            let hessian = get_hessian_diagonal_with_zero4();
            test_uncon_con_oracle_solve(&hessian);
        } else if k == 2 {
            header(k, "Hessian - of dimension 5");
            let hessian = get_hessian5();
            test_uncon_con_oracle_solve(&hessian);
        } else {
            header(k, "QpQjh");
            let model = get_qp_qjh();
            test_oracle_solve(&model);
        }
    }
}

#[test]
fn hessian_oracle_primal1() {
    let test_name = "hessian-oracle-primal1";
    let write_model_filename = format!("{test_name}.mps");
    let filename = crate::instance("primal1.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&filename), HighsStatus::kOk);
    let lp = h.get_model().lp_.clone();
    let square_hessian = h.get_model().hessian_.to_square();
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(
        h.pass_hessian_oracle(lp.num_col_, Some(oracle_call_square_hessian(square_hessian))),
        HighsStatus::kOk
    );
    let mut optimal_obective_value = kHighsInf;
    let mut solution: Vec<f64> = Vec::new();
    for solver in solvers() {
        h.set_option_value("solver", solver);
        h.run();
        if solver == kQpAsmString {
            assert_eq!(h.write_model(&write_model_filename), HighsStatus::kError);
            optimal_obective_value = h.get_objective_value();
            solution = h.get_solution().col_value.clone();
        } else {
            assert!(values_rel_equal(h.get_objective_value(), optimal_obective_value));
            assert!(vectors_rel_equal(lp.num_col_, &h.get_solution().col_value, &solution));
        }
    }
    let _ = std::fs::remove_file(&write_model_filename);

    Highs::reset_thread_scheduler(true);
}

fn get_hessian_diagonal4() -> HighsHessian {
    let mut hessian = HighsHessian::default();
    hessian.dim_ = 4;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.start_ = vec![0, 1, 2, 3, 4];
    hessian.index_ = vec![0, 1, 2, 3];
    hessian.value_ = vec![1.0, 2.0, 3.0, 4.0];
    hessian
}

fn get_hessian_diagonal_with_zero4() -> HighsHessian {
    let mut hessian = HighsHessian::default();
    hessian.dim_ = 4;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.start_ = vec![0, 1, 2, 3, 4];
    hessian.index_ = vec![0, 1, 2, 3];
    hessian.value_ = vec![1.0, 2.0, 0.0, 4.0];
    hessian
}

fn get_hessian5() -> HighsHessian {
    // Row|    0    1    2    3    4
    //------------------------------
    //   0|    5    1        -1    2
    //   1|    1    4              1
    //   2|             10   -1
    //   3|   -1        -1    3   -2
    //   4|    2    1        -2    2
    let mut hessian = HighsHessian::default();
    hessian.dim_ = 5;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.start_ = vec![0, 4, 6, 8, 10, 11];
    hessian.index_ = vec![0, 1, 3, 4, 1, 4, 2, 3, 3, 4, 4];
    hessian.value_ = vec![5.0, 1.0, -1.0, 2.0, 4.0, 1.0, 10.0, -1.0, 3.0, -2.0, 2.0];
    hessian
}

fn get_qp_qjh() -> HighsModel {
    let mut model = HighsModel::default();
    let lp = &mut model.lp_;

    lp.model_name_ = "qjh".to_string();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, -1.0, -3.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![inf, inf, inf];
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.row_lower_ = vec![-inf];
    lp.row_upper_ = vec![2.0];
    lp.a_matrix_.start_ = vec![0, 1, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    let num_col = lp.num_col_;
    let hessian = &mut model.hessian_;
    hessian.dim_ = num_col;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.start_ = vec![0, 2, 3, 4];
    hessian.index_ = vec![0, 2, 1, 2];
    hessian.value_ = vec![2.0, -1.0, 0.2, 2.0];

    model
}

fn add_vars(model: &mut HighsModel) {
    let lp = &mut model.lp_;
    lp.num_col_ = model.hessian_.dim_;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![0.0; lp.num_col_ as usize];
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
}

fn values_rel_equal(v0: f64, v1: f64) -> bool {
    (v0 - v1).abs() / (1.0 + v0.abs() + v1.abs()) < double_equal_tolerance
}

fn vectors_rel_equal(dim: HighsInt, v0: &[f64], v1: &[f64]) -> bool {
    for i_col in 0..dim as usize {
        if !values_rel_equal(v0[i_col], v1[i_col]) {
            return false;
        }
    }
    true
}

fn test_uncon_con_oracle_solve(hessian: &HighsHessian) {
    let mut model = HighsModel::default();
    model.hessian_ = hessian.clone();
    add_vars(&mut model);
    let lp = &mut model.lp_;
    // Set up the solution
    let mut solution = vec![0.0; lp.num_col_ as usize];
    // First use a solution with a zero component
    for i_col in 0..lp.num_col_ as usize {
        solution[i_col] = i_col as f64;
    }
    // Set up the costs
    lp.col_cost_.resize(lp.num_col_ as usize, 0.0);
    hessian.product(&solution, &mut lp.col_cost_);
    for i_col in 0..lp.num_col_ as usize {
        lp.col_cost_[i_col] *= -1.0;
    }

    test_oracle_solve(&model);

    // Now set up a solution without a zero component, and a constraint
    // that lies on it but cuts off the unconstrained minimizer
    let lp = &mut model.lp_;
    let a_vector = vec![1.0; lp.num_col_ as usize];
    let mut rhs = 0.0;
    for i_col in 0..lp.num_col_ as usize {
        solution[i_col] = (i_col + 1) as f64;
        rhs += solution[i_col] * a_vector[i_col];
    }
    lp.num_row_ = 1;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, lp.num_col_];
    lp.a_matrix_.index_.clear();
    for i_col in 0..lp.num_col_ {
        lp.a_matrix_.index_.push(i_col);
    }
    lp.a_matrix_.value_ = a_vector.clone();
    lp.row_lower_ = vec![rhs];
    lp.row_upper_ = vec![kHighsInf];
    let row_dual = 1.0;
    hessian.product(&solution, &mut lp.col_cost_);
    for i_col in 0..lp.num_col_ as usize {
        lp.col_cost_[i_col] = -lp.col_cost_[i_col] + row_dual * a_vector[i_col];
    }

    test_oracle_solve(&model);
}

fn test_oracle_solve(model: &HighsModel) {
    let lp = &model.lp_;
    let mut local_hessian = model.hessian_.clone();
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("solver", kQpAsmString);
    let mut required_objective_function_value = 0.0;
    let mut required_solution = vec![0.0; lp.num_col_ as usize];
    // Four passes:
    //
    // 0: with triangular Hessian
    //
    // 1: with triangular Hessian and internal test_oracle
    //
    // 2: with triangular Hessian oracle
    //
    // 3: with square Hessian oracle

    for k in 0..3 {
        if dev_run {
            println!("\n========================================================");
            if k == 0 {
                println!("Vanilla QPASM with triangular Hessian");
            } else if k == 1 {
                println!("QPASM with triangular Hessian and internal test_oracle");
            } else if k == 2 {
                println!("QPASM with square Hessian oracle");
            }
            println!("========================================================\n");
        }
        let internal_test_oracle = k == 1;
        if k == 0 {
            assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);
        } else {
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            if internal_test_oracle {
                assert_eq!(h.pass_hessian(local_hessian.clone()), HighsStatus::kOk);
                assert_eq!(h.set_option_value("test_qp_oracle", true), HighsStatus::kOk);
            } else {
                assert_eq!(local_hessian.format_, HessianFormat::kSquare);
                let oracle = oracle_call_square_hessian(local_hessian.clone());
                assert_eq!(h.pass_hessian_oracle(lp.num_col_, Some(oracle)), HighsStatus::kOk);
            }
        }
        assert_eq!(h.run(), HighsStatus::kOk);

        if dev_run {
            h.write_solution("", 1);
        }
        let objective_function_value = h.get_info().objective_function_value;
        if k == 0 {
            required_objective_function_value = objective_function_value;
            required_solution = h.get_solution().col_value.clone();
        } else {
            assert!(values_rel_equal(objective_function_value, required_objective_function_value));
            assert!(vectors_rel_equal(lp.num_col_, &h.get_solution().col_value, &required_solution));
        }
        if internal_test_oracle {
            assert_eq!(h.set_option_value("test_qp_oracle", false), HighsStatus::kOk);
        }
        if local_hessian.format_ == HessianFormat::kSquare {
            break;
        }
        if k == 1 {
            local_hessian = local_hessian.to_square();
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3678() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", false);
    let c = [0.0, 0.0];
    let lb = [0.0, 0.0];
    let ub = [10.0, 10.0];
    h.add_cols(2, &c, &lb, &ub, 0, &[], &[], &[]);
    assert_eq!(h.pass_hessian_oracle(5, Some(Arc::new(|_| true))), HighsStatus::kError);
}

#[test]
fn test_3790() {
    let triangular_hessian = get_hessian5();
    let square_hessian = triangular_hessian.to_square();
    let dim = square_hessian.dim_;
    let multiplier = 2.0;
    let shift = 1.0;
    let mut oracle = HessianOracle::default();
    oracle.dim_ = dim;
    oracle.multiplier_ = multiplier;
    oracle.shift_ = shift;
    oracle.call_ = Some(oracle_call_square_hessian(square_hessian.clone()));

    let mut random = HighsRandom::new(0);
    let mut value = vec![0.0; dim as usize];
    let mut index: Vec<HighsInt> = Vec::new();
    let mut i_row: HighsInt = 0;
    while i_row < dim {
        value[i_row as usize] = random.fraction();
        index.push(i_row);
        i_row += 1;
        i_row += 1;
    }
    let index_num_entries = index.len() as HighsInt;

    // Compute multiplier_*Qx + scale_*x
    let mut result: Vec<f64> = Vec::new();
    square_hessian.product(&value, &mut result);
    for i_row in 0..dim as usize {
        result[i_row] = multiplier * result[i_row] + shift * value[i_row];
    }

    let mut oracle_result = vec![0.0; dim as usize];
    let check_result = |oracle_result: &[f64]| {
        let mut norm_difference = 0.0;
        for i_row in 0..dim as usize {
            norm_difference += (oracle_result[i_row] - result[i_row]).abs();
        }
        assert!(norm_difference < 1e-10);
    };

    if dev_run {
        highs_print_string_as_heading("oracle.product(value, oracle_result);");
    }
    oracle.product(&value, &mut oracle_result);
    check_result(&oracle_result);

    if dev_run {
        highs_print_string_as_heading("oracle.product(value.data(), oracle_result.data());");
    }
    oracle_result = vec![0.0; dim as usize];
    oracle.product_full(&value, &mut oracle_result);
    check_result(&oracle_result);

    if dev_run {
        highs_print_string_as_heading(
            "oracle.product(index_num_entries, index.data(), value.data(), oracle_result.data());",
        );
    }
    oracle_result = vec![0.0; dim as usize];
    oracle.product_sparse(index_num_entries, Some(&index), &value, &mut oracle_result);
    check_result(&oracle_result);

    if dev_run {
        highs_print_string_as_heading(" oracle.product(dim, nullptr, value.data(), oracle_result.data());");
    }
    oracle_result = vec![0.0; dim as usize];
    oracle.product_sparse(dim, None, &value, &mut oracle_result);
    check_result(&oracle_result);
}
