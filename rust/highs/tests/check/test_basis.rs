//! Port of `check/TestBasis.cpp`.
//!
//! The C++ keeps the basis of "Basis-data" in a global; here it is passed to the
//! helpers as `basis_data`. The C++ holds `const&` to the LP, basis, solution and
//! info across calls; here they are fetched again at each use.
// Off until api's Highs, HighsInfo and HighsModelStatus declarations are on
// `rust`. Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsBasis;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::{HighsModelStatus, HighsStatus};
use highs::util::highs_int::HighsInt;
use std::io::Write;

const dev_run: bool = false;

fn write_lines(file: &str, lines: &[String]) {
    let mut f = std::fs::File::create(file).unwrap();
    for line in lines {
        writeln!(f, "{line}").unwrap();
    }
}

// No commas in test case name.
#[test]
fn basis_file() {
    let test_name = "Basis-file";
    let basis_file = format!("{test_name}.bas");
    let invalid_basis_file = format!("{test_name}-Invalid.bas");

    let model0_file = crate::instance("adlittle.mps");
    let model1_file = crate::instance("avgas.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert!(model0_file != model1_file);

    let mut return_status = highs.read_model(&model0_file);
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.write_basis(&basis_file);
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.read_basis("Nobasis.bas");
    assert!(return_status == HighsStatus::kError);

    // Check error return for some invalid basis files
    // Write and read a file for unsupported HiGHS version
    write_lines(&invalid_basis_file, &["HiGHS v0".into()]);
    return_status = highs.read_basis(&invalid_basis_file);
    assert!(return_status == HighsStatus::kError);

    // Write and read a file for an invalid basis
    write_lines(&invalid_basis_file, &["HiGHS v1".into(), "None".into()]);
    // HiGHS v1 basis file is deprecated, but read, so warning is
    // returned
    assert!(highs.read_basis(&invalid_basis_file) == HighsStatus::kWarning);

    // Write and read a file for an invalid basis
    write_lines(&invalid_basis_file, &["HiGHS_basis_file v2".into(), "None".into()]);
    assert!(highs.read_basis(&invalid_basis_file) == HighsStatus::kOk);

    // Write and read a file for incompatible number of columns
    write_lines(
        &invalid_basis_file,
        &["HiGHS v1".into(), "Valid".into(), format!("# Columns {}", highs.get_num_col() - 1)],
    );
    return_status = highs.read_basis(&invalid_basis_file);
    assert!(return_status == HighsStatus::kError);

    test_basis_restart(&mut highs, &basis_file, true, &HighsBasis::default());
    test_basis_reload_model(&mut highs, &basis_file, true, &HighsBasis::default());

    let _ = std::fs::remove_file(&basis_file);
    let _ = std::fs::remove_file(&invalid_basis_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn basis_data() {
    let test_name = "Basis-data";
    let basis_file = format!("{test_name}adlittle.bas");
    let model0_file = crate::instance("adlittle.mps");
    let model1_file = crate::instance("avgas.mps");

    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    assert!(model0_file != model1_file);

    let mut return_status = highs.read_model(&model0_file);
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    let basis_data = highs.get_basis().clone();
    assert!(return_status == HighsStatus::kOk);

    test_basis_restart(&mut highs, &basis_file, false, &basis_data);
    test_basis_reload_model(&mut highs, &basis_file, false, &basis_data);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn set_pathological_basis() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut basis = HighsBasis::default();

    basis.clear();
    highs.clear_solver();
    highs.add_col(1.0, 0.0, 1.0, 0, &[], &[]);
    let index: HighsInt = 0;
    let value = 1.0;
    highs.add_row(0.0, 1.0, 1, &[index], &[value]);
    // Set up a basis with everything nonbasic. This will lead to
    // basic_index being empty when passed to HFactor::setupGeneral.
    basis.col_status.push(HighsBasisStatus::kLower);
    basis.row_status.push(HighsBasisStatus::kLower);
    highs.set_basis(&basis, "");
    highs.run();
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);

    basis.clear();
    highs.clear_model();
    highs.add_col(1.0, -kHighsInf, kHighsInf, 0, &[], &[]);
    basis.col_status.push(HighsBasisStatus::kBasic);
    highs.set_basis(&basis, "");
    highs.run();
    assert!(highs.get_model_status() == HighsModelStatus::kUnbounded);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn basis_no_basic() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.add_col(1.0, 0.0, 1.0, 0, &[], &[]);
    highs.add_col(-1.0, 0.0, 1.0, 0, &[], &[]);
    let index: Vec<HighsInt> = vec![0, 1];
    let mut value = vec![1.0, 2.0];
    highs.add_row(0.0, 1.0, 2, &index, &value);
    value[0] = -1.0;
    highs.add_row(0.0, 1.0, 2, &index, &value);
    // Make all variables basic. This is a 2-row version of
    // set-pathological-basis
    let mut basis = HighsBasis::default();
    basis.col_status.push(HighsBasisStatus::kLower);
    basis.col_status.push(HighsBasisStatus::kLower);
    basis.row_status.push(HighsBasisStatus::kLower);
    basis.row_status.push(HighsBasisStatus::kLower);
    assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
    highs.run();
    if dev_run {
        highs.write_solution("", 1);
    }
    assert!(highs.get_info().objective_function_value == -0.5);
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn basis_singular() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.row_lower_ = vec![1.0, 1.0];
    lp.row_upper_ = vec![2.0, 2.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 2.0, 4.0];
    highs.pass_model(lp);
    let mut basis = HighsBasis::default();
    assert!(highs.set_basis(&basis, "") == HighsStatus::kError);
    basis.col_status = vec![HighsBasisStatus::kBasic, HighsBasisStatus::kBasic];
    basis.row_status = vec![HighsBasisStatus::kLower, HighsBasisStatus::kLower];
    assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
}

// No commas in test case name.
fn test_basis_reload_model(
    highs: &mut Highs,
    basis_file: &str,
    from_file: bool,
    basis_data: &HighsBasis,
) {
    // Checks that no simplex iterations are required if a saved optimal
    // basis is used for the original LP after solving a different LP
    let model0_file = crate::instance("adlittle.mps");
    let model1_file = crate::instance("avgas.mps");
    // Clear the current model
    highs.clear_model();

    // Cannot load non-trivial basis for empty model
    let mut return_status = if from_file {
        highs.read_basis(basis_file)
    } else {
        highs.set_basis(basis_data, "")
    };
    assert!(return_status == HighsStatus::kError);

    // Read and solve a different model
    highs.read_model(&model1_file);
    highs.run();

    // Cannot load basis for model of different size
    return_status = if from_file {
        highs.read_basis(basis_file)
    } else {
        highs.set_basis(basis_data, "")
    };
    assert!(return_status == HighsStatus::kError);

    // Clear and load original model and basis
    highs.clear_model();
    highs.read_model(&model0_file);
    return_status = if from_file {
        highs.read_basis(basis_file)
    } else {
        highs.set_basis(basis_data, "")
    };
    assert!(return_status == HighsStatus::kOk);

    // Ensure that no simplex iterations are required when solved from
    // the optimal basis
    highs.run();
    assert!(highs.get_info().simplex_iteration_count == 0);
}

fn test_basis_restart(highs: &mut Highs, basis_file: &str, from_file: bool, basis_data: &HighsBasis) {
    // Checks that no simplex iterations are required if a saved optimal
    // basis is used for the original LP after changing a bound, solving
    // - so that the internal basis changes - and then restoring the
    // original LP

    // Find the first basic variable
    let num_col = highs.get_lp().num_col_;
    let mut iCol: HighsInt = 0;
    while iCol < num_col {
        if highs.get_basis().col_status[iCol as usize] == HighsBasisStatus::kBasic {
            break;
        }
        iCol += 1;
    }
    assert!(iCol < num_col);
    let changeCol = iCol;
    let old_lower_bound = highs.get_lp().col_lower_[changeCol as usize];
    let old_upper_bound = highs.get_lp().col_upper_[changeCol as usize];
    let new_lower_bound = highs.get_solution().col_value[changeCol as usize] + 0.1;
    highs.change_col_bounds(changeCol, new_lower_bound, old_upper_bound);

    let mut return_status = highs.run();

    if dev_run {
        println!(
            "After modifying lower bound of column {} from {} to {}, solving the LP requires {} iterations and objective is {}",
            changeCol,
            old_lower_bound,
            new_lower_bound,
            highs.get_info().simplex_iteration_count,
            highs.get_objective_value()
        );
    }
    // Make sure that the test requires iterations
    assert!(highs.get_info().simplex_iteration_count > 0);

    // Recover bound, load optimal basis and resolve
    highs.change_col_bounds(changeCol, old_lower_bound, old_upper_bound);

    return_status = if from_file {
        highs.read_basis(basis_file)
    } else {
        highs.set_basis(basis_data, "")
    };
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    if dev_run {
        println!(
            "After restoring lower bound of column {} from {} to {}, solving the LP requires {} iterations and objective is {}",
            changeCol,
            new_lower_bound,
            old_lower_bound,
            highs.get_info().simplex_iteration_count,
            highs.get_objective_value()
        );
    }

    assert!(highs.get_info().simplex_iteration_count == 0);
}

#[test]
fn basis_read() {
    // Duplicates test_read_basis in test_highspy.py
    let test_name = "Basis-read";

    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf; lp.num_col_ as usize];
    lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
    lp.row_lower_ = vec![2.0, 0.0];
    lp.row_upper_ = vec![kHighsInf; lp.num_row_ as usize];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, 1.0];

    let status_before = HighsBasisStatus::kNonbasic;
    let status_after = HighsBasisStatus::kBasic;
    let mut h1 = Highs::default();
    h1.set_option_value("output_flag", dev_run);
    h1.pass_model(lp.clone());
    assert!(h1.get_basis().col_status[0] == status_before);
    h1.run();
    assert!(h1.get_basis().col_status[0] == status_after);

    let mut h2 = Highs::default();
    h2.set_option_value("output_flag", dev_run);
    h2.pass_model(lp);
    assert!(h2.get_basis().col_status[0] == status_before);

    let basis_file = format!("{test_name}.bas");
    h1.write_basis(&basis_file);
    h2.read_basis(&basis_file);
    assert!(h2.get_basis().col_status[0] == status_after);

    let _ = std::fs::remove_file(&basis_file);
    Highs::reset_thread_scheduler(true);
}
