//! Port of `check/TestQpOracle.cpp`.
// Every test here panics in a todo!() until the code it calls is ported.
//
// The overload of passHessian that takes an oracle has the C API's name,
// pass_hessian_oracle; the oracle takes the raw pointers of the C++.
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
use std::sync::Arc;
use std::ffi::c_void;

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

/// Gives a closure the signature of HighsHessianFunctionType.
fn hessian_oracle<F>(f: F) -> Option<HighsHessianFunctionType>
where
    F: Fn(HighsInt, *const HighsInt, *const HighsInt, *const f64, *mut HighsInt, *mut HighsInt, *mut f64, *mut c_void) -> HighsInt
        + Send
        + Sync
        + 'static,
{
    Some(Arc::new(f))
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

// User-supplied Hessian oracle is called with one of three value for call_type:
//
// kHessianOracleCallTypeEntry
//
// Set *hessian_x_value as Hessian entry (*x_index, *hessian_x_index)
//
// Return 0 if the Hessian entry is available, otherwise, return a nonzero value
//
// kHessianOracleCallTypeColumn
//
// Set *hessian_x_num_entries, *hessian_x_index and *hessian_x_value as Hessian
// column *x_index, where *hessian_x_index contains the *hessian_x_num_entries
// indices of the column nonzeros, and their values are assumed to be scattered
// in *hessian_x_value
//
// Return 0 if the Hessian column is available, otherwise, return a nonzero
// value
//
// kHessianOracleCallTypeProduct
//
// Set *hessian_x_value as the values of the product between the Hessian and
// vector which is either
//
// * a full vector *x_value (if x_index is nullptr)
//
// * a scattered vector *x_value with *x_num_entries of nonzeros in *x_index
//
// Return 0 if the Hessian product is available, otherwise, return a
// nonzero value - in which case the oracle is not valid
//
// With `faults` None this is oracleCallSquareHessian, otherwise
// oracleCallSquareHessianCustomised.
//
// SAFETY: the pointers are those HiGHS passes for call_type, and hessian_p is
// a HighsHessian that outlives the oracle.
fn square_hessian_oracle_body(
    faults: Option<&OracleFaults>,
    call_type: HighsInt,
    x_num_entries: *const HighsInt,
    x_index: *const HighsInt,
    x_value: *const f64,
    hessian_x_num_entries: *mut HighsInt,
    hessian_x_index: *mut HighsInt,
    hessian_x_value: *mut f64,
    hessian_p: *mut c_void,
) -> HighsInt {
    assert!(kHessianOracleCallTypeMin <= call_type && call_type <= kHessianOracleCallTypeMax);
    unsafe {
        let hessian: HighsHessian = (*(hessian_p as *const HighsHessian)).clone();
        assert_eq!(hessian.format_, HessianFormat::kSquare);
        let get = |f: fn(&OracleFaults) -> &AtomicBool| faults.map_or(false, |x| f(x).load(Ordering::Relaxed));

        // Lambda for adding multiple of Hessian column into hessian_x_value
        let add_scaled_qcol = |i_col: HighsInt, x_value: f64| {
            for i_el in hessian.start_[i_col as usize]..hessian.start_[i_col as usize + 1] {
                let i_row = hessian.index_[i_el as usize];
                *hessian_x_value.add(i_row as usize) += hessian.value_[i_el as usize] * x_value;
            }
        };

        if call_type == kHessianOracleCallTypeEntry {
            assert!(x_num_entries.is_null());
            assert!(x_value.is_null());
            assert!(!x_index.is_null());
            assert!(hessian_x_num_entries.is_null());
            assert!(!hessian_x_index.is_null());
            assert!(!hessian_x_value.is_null());
            if get(|x| &x.no_entry_call) {
                *hessian_x_value = 0.0;
                return -1;
            }
            let i_col = *x_index;
            let i_row = *hessian_x_index;
            // Zero Qx value in case the Hessian entry requested is zero
            *hessian_x_value = 0.0;
            for i_el in hessian.start_[i_col as usize]..hessian.start_[i_col as usize + 1] {
                if hessian.index_[i_el as usize] == i_row {
                    *hessian_x_value = hessian.value_[i_el as usize];
                    return 0;
                }
            }
        } else if call_type == kHessianOracleCallTypeColumn {
            // Get the entries in column iCol
            assert!(x_num_entries.is_null());
            assert!(x_value.is_null());
            assert!(!x_index.is_null());
            assert!(!hessian_x_num_entries.is_null());
            assert!(!hessian_x_index.is_null());
            assert!(!hessian_x_value.is_null());
            if get(|x| &x.no_column_call) {
                return -1;
            }
            *hessian_x_num_entries = 0;
            let i_col = *x_index;
            if get(|x| &x.column_error) && i_col == 1 {
                return 0;
            }
            for i_el in hessian.start_[i_col as usize]..hessian.start_[i_col as usize + 1] {
                *hessian_x_index.add(*hessian_x_num_entries as usize) = hessian.index_[i_el as usize];
                *hessian_x_value.add(*hessian_x_num_entries as usize) = hessian.value_[i_el as usize];
                *hessian_x_num_entries += 1;
            }
        } else {
            assert!(x_index.is_null() || *x_num_entries >= 0);
            assert!(hessian_x_index.is_null());
            assert!(!hessian_x_value.is_null());
            if get(|x| &x.no_product_call) {
                return -1;
            }
            if get(|x| &x.product_error) && !x_num_entries.is_null() && *x_num_entries == 4 {
                return 0;
            }
            if x_index.is_null() {
                // Simple product with full vector x, full vector q_x
                for i_col in 0..hessian.dim_ {
                    add_scaled_qcol(i_col, *x_value.add(i_col as usize));
                }
            } else {
                // x is scattered with x_num_entries entries in rows x_index
                for i_x in 0..*x_num_entries {
                    let i_col = *x_index.add(i_x as usize);
                    add_scaled_qcol(i_col, *x_value.add(i_col as usize));
                }
            }
        }
    }
    0
}

fn oracle_call_square_hessian() -> Option<HighsHessianFunctionType> {
    hessian_oracle(|t, a, b, c, d, e, f, p| square_hessian_oracle_body(None, t, a, b, c, d, e, f, p))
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

    // The oracle reads the square Hessian through a raw pointer while the
    // test changes it, so every access goes through that pointer.
    let square_hessian_p: *mut HighsHessian = Box::into_raw(Box::new(hessian.to_square()));
    macro_rules! square_hessian {
        () => {
            // SAFETY: square_hessian_p is freed at the end of the test,
            // after its last use by an oracle.
            unsafe { &mut *square_hessian_p }
        };
    }
    if dev_run {
        square_hessian!().print("");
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

    assert_eq!(
        h.pass_hessian_oracle(lp.num_col_, oracle_call_square_hessian(), square_hessian_p as *mut c_void, None),
        HighsStatus::kOk
    );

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
    let zero_el = square_hessian!().num_nz();
    let zero_entry_row: HighsInt = 2;
    let zero_entry_col: HighsInt = 4;
    assert_eq!(h.get_model().hessian_.oracle_.entry(zero_entry_row, zero_entry_col), 0.0);

    // Replacing the zero (2, 4) entry with a nonzero
    square_hessian!().start_[zero_entry_col as usize + 1] += 1;
    square_hessian!().index_.push(zero_entry_row);
    square_hessian!().value_.push(1.0);
    if dev_run {
        square_hessian!().print("Added nonzero");
    }
    // Asymmetry yields error
    assert_eq!(h.check_hessian_oracle(true), HighsStatus::kError);

    // Remove the nonzero from the (2, 4) entry
    square_hessian!().start_[zero_entry_col as usize + 1] -= 1;
    square_hessian!().index_.resize(zero_el as usize, 0);
    square_hessian!().value_.resize(zero_el as usize, 0.0);
    if dev_run {
        square_hessian!().print("Reversion 0");
    }

    // By perturbing the (0, 3) entry by less than the asymmetry
    // tolerance
    let nonzero_entry_row: HighsInt = 0;
    let nonzero_entry_col: HighsInt = 3;
    let mut nonzero_el: HighsInt = -1;
    for i_el in square_hessian!().start_[nonzero_entry_col as usize]
        ..square_hessian!().start_[nonzero_entry_col as usize + 1]
    {
        if square_hessian!().index_[i_el as usize] == nonzero_entry_row {
            nonzero_el = i_el;
            break;
        }
    }
    assert!(nonzero_el >= 0);
    let nonzero_el = nonzero_el as usize;
    let nonzero_value = h.get_model().hessian_.oracle_.entry(nonzero_entry_row, nonzero_entry_col);
    assert_ne!(nonzero_value, 0.0);
    assert_eq!(square_hessian!().index_[nonzero_el], nonzero_entry_row);
    assert_eq!(square_hessian!().value_[nonzero_el], nonzero_value);

    square_hessian!().value_[nonzero_el] += 0.5 * kSquareHessianAsymmetryTolerance;
    if dev_run {
        square_hessian!().print("Perturbed nonzero");
    }
    // Perturbed nonzero yields warning
    assert_eq!(h.check_hessian_oracle(false), HighsStatus::kWarning);
    // Restore the nonzero value
    square_hessian!().value_[nonzero_el] = nonzero_value;

    if dev_run {
        square_hessian!().print("Reversion 1");
    }

    // Oracle should be OK
    let mut status = h.check_hessian_oracle(false);
    if dev_run {
        println!("Check for square Hessian oracle has status {}\n", h.highs_status_to_string(status));
    }
    assert_eq!(status, HighsStatus::kOk);

    // Define a customisable oracle to test recovery from absence of
    // entry or column calls, error handling and code coveage
    let faults = Arc::new(OracleFaults::default());
    let oracle_call_square_hessian_customised = {
        let faults = faults.clone();
        move || {
            let faults = faults.clone();
            hessian_oracle(move |t, a, b, c, d, e, f, p| {
                square_hessian_oracle_body(Some(&faults), t, a, b, c, d, e, f, p)
            })
        }
    };

    assert_eq!(
        h.pass_hessian_oracle(
            lp.num_col_,
            oracle_call_square_hessian_customised(),
            square_hessian_p as *mut c_void,
            None
        ),
        HighsStatus::kOk
    );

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
    status =
        h.pass_hessian_oracle(0, oracle_call_square_hessian_customised(), square_hessian_p as *mut c_void, None);
    assert_eq!(status, HighsStatus::kWarning);
    if dev_run {
        println!(
            "Check for passing Hessian oracle with zero dimension has status {}\n",
            h.highs_status_to_string(status)
        );
    }

    status = h.pass_hessian_oracle(
        lp.num_col_,
        oracle_call_square_hessian_customised(),
        square_hessian_p as *mut c_void,
        None,
    );
    assert_eq!(status, HighsStatus::kError);
    if dev_run {
        println!("Check for passing invalid Hessian oracle has status {}\n", h.highs_status_to_string(status));
    }
    drop(h);
    // SAFETY: the Highs holding the oracle is gone.
    drop(unsafe { Box::from_raw(square_hessian_p) });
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
    let mut square_hessian = Box::new(h.get_model().hessian_.to_square());
    let square_hessian_p: *mut HighsHessian = &mut *square_hessian;
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(
        h.pass_hessian_oracle(lp.num_col_, oracle_call_square_hessian(), square_hessian_p as *mut c_void, None),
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
    // Boxed, as the oracle holds a pointer to it
    let mut local_hessian = Box::new(model.hessian_.clone());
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
                assert_eq!(h.pass_hessian((*local_hessian).clone()), HighsStatus::kOk);
                assert_eq!(h.set_option_value("test_qp_oracle", true), HighsStatus::kOk);
            } else {
                let oracle_data = &mut *local_hessian as *mut HighsHessian as *mut c_void;
                assert_eq!(local_hessian.format_, HessianFormat::kSquare);
                let return_status = h.pass_hessian_oracle(lp.num_col_, oracle_call_square_hessian(), oracle_data, None);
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
            *local_hessian = local_hessian.to_square();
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
    let oracle = hessian_oracle(|_, _, _, _, _, _, _, _| 0 as HighsInt);
    assert_eq!(h.pass_hessian_oracle(5, oracle, std::ptr::null_mut(), None), HighsStatus::kError);
}

#[test]
fn test_3790() {
    let triangular_hessian = get_hessian5();
    let mut square_hessian = Box::new(triangular_hessian.to_square());
    let dim = square_hessian.dim_;
    let multiplier = 2.0;
    let shift = 1.0;
    let hessian_p: *mut HighsHessian = &mut *square_hessian;
    let mut oracle = HessianOracle::default();
    oracle.dim_ = dim;
    oracle.multiplier_ = multiplier;
    oracle.shift_ = shift;
    oracle.call_ = oracle_call_square_hessian();
    oracle.data_ = hessian_p as *mut c_void;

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
