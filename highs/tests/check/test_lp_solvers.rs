//! Port of `check/TestLpSolvers.cpp`.
//!
//! The C++ holds `const HighsInfo&` and `const HighsSimplexStats&` across solves;
//! here they are fetched again after each solve. The dev_run headings and reports
//! are left out.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

/// `#ifdef HIPO`: the Rust build includes HiPO and its extras.
const use_hipo: bool = true;

fn file_exists(file_name: &str) -> bool {
    std::fs::File::open(file_name).is_ok()
}

fn test_dual_objective(model: &str) {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let model_file = crate::instance(&format!("{model}.mps"));
    highs.read_model(&model_file);
    let mut return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);
    let mut dual_objective = 0.0;
    return_status = highs.get_dual_objective_value(&mut dual_objective);
    assert!(return_status == HighsStatus::kOk);
    let primal_objective = highs.get_info().objective_function_value;
    let relative_primal_dual_gap =
        (primal_objective - dual_objective).abs() / f64::max(1.0, primal_objective.abs());
    assert!(relative_primal_dual_gap < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_with_lp_solver() {
    // When solving the relaxation of a MIP. Exposed #1406
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let filename = crate::instance("small_mip.mps");
    let mut status = highs.read_model(&filename);
    assert!(status == HighsStatus::kOk);
    highs.set_option_value("solver", kIpmString);
    status = highs.run();
    assert!(status == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_objective_upper_bound() {
    let min_objective_function_value = -11.6389290663705;
    let smaller_min_objective_bound = -110.0;
    let larger_min_objective_bound = -45.876;
    let use_max_objective_bound = 150.0;
    let mut save_objective_bound = 0.0;
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }

    let filename = crate::instance("e226.mps");
    let mut status = highs.read_model(&filename);
    assert!(status == HighsStatus::kOk);

    // Solve vanilla
    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

    let error = ((highs.get_info().objective_function_value - min_objective_function_value)
        / min_objective_function_value)
        .abs();
    assert!(error < 1e-14);

    // Set dual objective value upper bound after saving the default value
    status = highs.get_option_value("objective_bound", &mut save_objective_bound);
    assert!(status == HighsStatus::kOk);

    status = highs.set_option_value("objective_bound", larger_min_objective_bound);
    assert!(status == HighsStatus::kOk);

    // Solve again with presolve
    status = highs.set_logical_basis();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    // Switch off presolve
    status = highs.set_option_value("presolve", "off");
    assert!(status == HighsStatus::kOk);

    // This larger dual objective value upper bound is satisfied during phase 2
    status = highs.clear_solver();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveBound);

    // This smaller dual objective value upper bound is satisfied at the start of
    // phase 2
    status = highs.set_option_value("objective_bound", smaller_min_objective_bound);
    assert!(status == HighsStatus::kOk);

    status = highs.set_logical_basis();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveBound);

    // Solve as maximization and ensure that the dual objective value upper bound
    // is used
    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);

    status = highs.set_option_value("objective_bound", use_max_objective_bound);
    assert!(status == HighsStatus::kOk);

    status = highs.set_logical_basis();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveBound);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn blending_lp_ipm() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-8.0, -10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![80.0, 120.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 2.0, 4.0];
    highs.pass_model(lp);
    highs.set_option_value("solver", kIpmString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_objective_max() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 10.0;
    lp.col_cost_ = vec![8.0, 10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![80.0, 120.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 2.0, 4.0];
    highs.pass_model(lp);
    highs.run();
    let mut dual_objective = 0.0;
    let return_status = highs.get_dual_objective_value(&mut dual_objective);
    assert!(return_status == HighsStatus::kOk);
    let primal_objective = highs.get_info().objective_function_value;
    let relative_primal_dual_gap =
        (primal_objective - dual_objective).abs() / f64::max(1.0, primal_objective.abs());
    assert!(relative_primal_dual_gap < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_objective() {
    test_dual_objective("avgas");
    test_dual_objective("adlittle");
    test_dual_objective("etamacro");
    test_dual_objective("stair");
}

fn test_standard_form(lp: &HighsLp) {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let sense = lp.sense_ as HighsInt;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    let required_objective_function_value = highs.get_info().objective_function_value;

    let mut num_col: HighsInt = 0;
    let mut num_row: HighsInt = 0;
    let mut num_nz: HighsInt = 0;
    let mut offset = 0.0;
    assert!(
        highs.get_standard_form_lp(
            &mut num_col, &mut num_row, &mut num_nz, &mut offset, None, None, None, None, None
        ) == HighsStatus::kOk
    );

    let mut cost = vec![0.0; num_col as usize];
    let mut rhs = vec![0.0; num_row as usize];
    let mut start: Vec<HighsInt> = vec![0; (num_col + 1) as usize];
    let mut index: Vec<HighsInt> = vec![0; num_nz as usize];
    let mut value = vec![0.0; num_nz as usize];
    assert!(
        highs.get_standard_form_lp(
            &mut num_col,
            &mut num_row,
            &mut num_nz,
            &mut offset,
            Some(&mut cost),
            Some(&mut rhs),
            Some(&mut start),
            Some(&mut index),
            Some(&mut value)
        ) == HighsStatus::kOk
    );

    let mut standard_form_lp = HighsLp::default();
    standard_form_lp.num_col_ = num_col;
    standard_form_lp.num_row_ = num_row;
    standard_form_lp.offset_ = offset;
    standard_form_lp.col_cost_ = cost;
    standard_form_lp.col_lower_ = vec![0.0; num_col as usize];
    standard_form_lp.col_upper_ = vec![kHighsInf; num_col as usize];
    standard_form_lp.row_lower_ = rhs.clone();
    standard_form_lp.row_upper_ = rhs;
    standard_form_lp.a_matrix_.start_ = start;
    standard_form_lp.a_matrix_.index_ = index;
    standard_form_lp.a_matrix_.value_ = value;
    assert!(highs.pass_model(standard_form_lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    highs.write_solution("", kSolutionStylePretty);
    let objective_function_value = sense as f64 * highs.get_info().objective_function_value;
    let objective_difference = (objective_function_value - required_objective_function_value).abs()
        / f64::max(1.0, required_objective_function_value.abs());
    assert!(objective_difference < 1e-10);
    // look_at_presolved_lp is false in the C++

    Highs::reset_thread_scheduler(true);
}

fn test_standard_form_model(model: &str) {
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    let lp = highs.get_lp().clone();
    test_standard_form(&lp);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn standard_form_mps() {
    test_standard_form_model("avgas");
    test_standard_form_model("afiro");
}

#[test]
fn standard_form_lp() {
    let mut lp = HighsLp::default();
    lp.offset_ = -0.5;
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, -1.0];
    lp.col_lower_ = vec![1.0, -kHighsInf, -kHighsInf, -1.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 2.0, 3.0];
    lp.row_lower_ = vec![0.0, 1.0, -kHighsInf];
    lp.row_upper_ = vec![4.0, kHighsInf, 4.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    lp.a_matrix_.index_ = vec![0, 2, 0, 1, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1.0; 8];

    test_standard_form(&lp);
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    // Add a fixed column and a fixed row, and maximize
    highs.pass_model(lp);
    let mut index: Vec<HighsInt> = vec![0, 1, 2];
    let mut value = vec![-1.0, 1.0, -1.0];
    assert!(highs.add_col(-2.0, 1.0, 1.0, 3, &index, &value) == HighsStatus::kOk);
    index = vec![0, 1, 2, 3];
    value = vec![-2.0, -1.0, 1.0, 3.0];
    assert!(highs.add_row(1.0, 1.0, 4, &index, &value) == HighsStatus::kOk);
    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    let lp = highs.get_lp().clone();
    test_standard_form(&lp);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn short_standard_form_outputs_are_atomic() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.add_col(2., 1., kHighsInf, 0, &[], &[]), HighsStatus::kOk);
    assert_eq!(h.add_row(-kHighsInf, 4., 1, &[0], &[1.]), HighsStatus::kOk);
    assert_eq!(h.set_matrix_format(MatrixFormat::kRowwise), HighsStatus::kOk);
    let (mut cols, mut rows, mut nz, mut offset) = (-1, -2, -3, -4.);
    let mut cost = [5.; 2];
    let mut start = [6; 3];
    // The slack is a second column, so the terminal start needs a third slot.
    assert_eq!(h.get_standard_form_lp(&mut cols, &mut rows, &mut nz, &mut offset,
        Some(&mut cost), None, Some(&mut start[..2]), None, None), HighsStatus::kError);
    assert_eq!((cols, rows, nz, offset, cost, start), (-1, -2, -3, -4., [5.; 2], [6; 3]));
    assert_eq!(h.get_lp().a_matrix_.format_, MatrixFormat::kRowwise);
    assert!(!h.standard_form_valid_);
    assert_eq!(h.get_standard_form_lp(&mut cols, &mut rows, &mut nz, &mut offset,
        Some(&mut cost), None, Some(&mut start), None, None), HighsStatus::kOk);
    assert_eq!((cols, rows, nz, offset, cost, start), (2, 1, 2, 2., [2., 0.], [0, 1, 2]));
}

#[test]
fn standard_form_empty_lp() {
    // Exposed that standard_form_valid_ was not initialised if a model
    // had not been loaded - ie empty or built
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    let mut num_col: HighsInt = -1;
    let mut num_row: HighsInt = -1;
    let mut num_nz: HighsInt = -1;
    let mut offset = 0.0;
    assert!(
        h.get_standard_form_lp(&mut num_col, &mut num_row, &mut num_nz, &mut offset, None, None, None, None, None)
            == HighsStatus::kOk
    );
    assert!(num_col == 0);
    assert!(num_row == 0);
    assert!(num_nz == 0);
}

#[test]
fn simplex_stats() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("adlittle.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    assert!(h.run() == HighsStatus::kOk);
    {
        let simplex_stats = h.get_simplex_stats();
        assert!(simplex_stats.valid);
        assert!(simplex_stats.iteration_count == 0);
        assert!(simplex_stats.num_invert == 1);
        assert!(simplex_stats.last_invert_num_el > 0);
        assert!(simplex_stats.last_factored_basis_num_el > 0);
        assert!(simplex_stats.col_aq_density == 0.0);
        assert!(simplex_stats.row_ep_density == 0.0);
        assert!(simplex_stats.row_ap_density == 0.0);
        assert!(simplex_stats.row_DSE_density == 0.0);
    }

    h.clear_solver();
    h.set_option_value("presolve", kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);
    {
        let simplex_stats = h.get_simplex_stats();
        assert!(simplex_stats.valid);
        assert!(simplex_stats.iteration_count > 0);
        assert!(simplex_stats.num_invert > 0);
        assert!(simplex_stats.last_invert_num_el > 0);
        assert!(simplex_stats.last_factored_basis_num_el > 0);
        assert!(simplex_stats.col_aq_density > 0.0);
        assert!(simplex_stats.row_ep_density > 0.0);
        assert!(simplex_stats.row_ap_density > 0.0);
        assert!(simplex_stats.row_DSE_density > 0.0);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn use_warm_start() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("avgas.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    h.run();
    let required_iteration_count = h.get_info().simplex_iteration_count;
    h.set_option_value("use_warm_start", false);
    h.run();
    let iteration_count = h.get_info().simplex_iteration_count;
    assert!(iteration_count == required_iteration_count);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_files_lp() {
    let test_name = "highs-files-lp";
    let write_solution_file = format!("{test_name}.sol");
    let write_basis_file = format!("{test_name}.bas");
    let write_model_file = format!("{test_name}.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("avgas.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    h.set_option_value("solution_file", write_solution_file.as_str());
    h.set_option_value("write_basis_file", write_basis_file.as_str());
    h.set_option_value("write_model_file", write_model_file.as_str());

    h.run();

    assert!(file_exists(&write_model_file));
    assert!(file_exists(&write_solution_file));
    assert!(file_exists(&write_basis_file));

    h.set_option_value("solution_file", "");
    h.set_option_value("write_basis_file", "");
    h.set_option_value("write_model_file", "");

    h.set_option_value("read_basis_file", write_basis_file.as_str());

    assert!(h.read_model(&write_model_file) == HighsStatus::kOk);

    h.run();

    assert!(h.get_info().simplex_iteration_count == 0);

    let _ = std::fs::remove_file(&write_model_file);
    let _ = std::fs::remove_file(&write_solution_file);
    let _ = std::fs::remove_file(&write_basis_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_files_mip() {
    let test_name = "highs-files-mip";
    let write_solution_file = format!("{test_name}.sol");
    let write_model_file = format!("{test_name}.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("flugpl.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    h.set_option_value("solution_file", write_solution_file.as_str());
    h.set_option_value("write_model_file", write_model_file.as_str());

    h.run();

    assert!(file_exists(&write_model_file));
    assert!(file_exists(&write_solution_file));

    h.set_option_value("solution_file", "");
    h.set_option_value("write_model_file", "");

    assert!(h.read_model(&write_model_file) == HighsStatus::kOk);
    h.set_option_value("read_solution_file", write_solution_file.as_str());
    let run_status = h.run();

    assert!(run_status == HighsStatus::kOk);

    let _ = std::fs::remove_file(&write_model_file);
    let _ = std::fs::remove_file(&write_solution_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn solver_string() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert!(h.set_option_value(kSolverString, "fred") == HighsStatus::kError);
    assert!(h.set_option_value(kSolverString, kHighsChooseString) == HighsStatus::kOk);
    assert!(h.set_option_value(kSolverString, kSimplexString) == HighsStatus::kOk);
    assert!(h.set_option_value(kSolverString, kIpmString) == HighsStatus::kOk);

    let require_hipo = if use_hipo { HighsStatus::kOk } else { HighsStatus::kError };
    assert!(h.set_option_value(kSolverString, kHipoString) == require_hipo);
    assert!(h.set_option_value(kSolverString, kIpxString) == HighsStatus::kOk);
    assert!(h.set_option_value(kSolverString, kPdlpString) == HighsStatus::kOk);
}

#[test]
fn choose_lp_solver() {
    let model_file = crate::instance("avgas.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    assert!(h.set_option_value(kSolverString, kPdlpString) == HighsStatus::kOk);
    h.run();
    assert!(h.get_info().pdlp_iteration_count > 0);

    assert!(h.set_option_value(kSolverString, kIpmString) == HighsStatus::kOk);
    h.run();
    assert!(h.get_info().ipm_iteration_count > 0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn release_memory() {
    let model_file = crate::instance("avgas.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    // First solve
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let first_objective = h.get_info().objective_function_value;

    // Release memory and verify we can solve again
    assert!(h.release_memory() == HighsStatus::kOk);

    // Second solve on a different model
    let model_file2 = crate::instance("adlittle.mps");
    assert!(h.read_model(&model_file2) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let second_objective = h.get_info().objective_function_value;

    // Verify objectives are different (different problems)
    assert!(first_objective != second_objective);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2300() {
    // After presolve, the only dual infeasibility at the start is that of a free
    // nonbasic variable. Dual phase 2 is forced, hands over to dual phase 1
    // without iterating, and phase 1 must not then use the list of free
    // variables that phase 2 created
    let model_file = crate::instance("issue-2300.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    if dev_run {
        h.set_option_value("log_dev_level", 1);
    }
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let optimal_objective = 4.0735475989e-04;
    assert!((h.get_info().objective_function_value - optimal_objective).abs() < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3564() {
    let model_file = "issue-3564.lp";
    std::fs::write(
        model_file,
        "min\n obj: +230.9345703125 x12 \nst\n r0: +0.34375 x1 +0.03125 x3 \
>= -849.4453125\n r4: +0.015625 x0 +224 x6 = +76.37109375\n r9: \
+2.75 x1 +84 x3 -0.0283203125 x6 +72 x12 = -1445.8564453125\n \
r17lo: -0.0390625 x0 +452 x3 >= -6094.146484375\n r17up: -0.0390625 \
x0 +452 x3 <= -6058.146484375\nbounds\n -2 <= x0\n -inf <= x1 <= \
9\n x3 free\n x6 free\n -inf <= x12 <= 39\nend\n",
    )
    .unwrap();
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("log_dev_level", 1);
    assert!(h.read_model(model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnbounded);

    let _ = std::fs::remove_file(model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3726_lp() {
    let model_file = "issue-3726-lp.lp";
    std::fs::write(
        model_file,
        "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= \
5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= \
10\ny <= 10\nz <= 10\nEnd\n",
    )
    .unwrap();

    let mut h = Highs::default();
    let test_objective_bound =
        |h: &mut Highs, objective_bound: f64, require_model_status: HighsModelStatus| {
            h.clear_solver();
            h.set_option_value("objective_bound", objective_bound);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == require_model_status);
        };

    h.set_option_value("output_flag", dev_run);
    assert!(h.read_model(model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    let optimal_objective_value = h.get_objective_value();
    let attainable_objective_bound = 20.0;
    let unattainable_objective_bound = 10.0;
    assert!(attainable_objective_bound > optimal_objective_value);
    assert!(unattainable_objective_bound < optimal_objective_value);

    test_objective_bound(&mut h, attainable_objective_bound, HighsModelStatus::kObjectiveBound);
    test_objective_bound(&mut h, unattainable_objective_bound, HighsModelStatus::kOptimal);

    let _ = std::fs::remove_file(model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3715() {
    let model_file = "issue-3715.mps";
    std::fs::write(
        model_file,
        "NAME small2\nROWS\n N obj\n E s0\n E s1\n E s2\n E d0\n E d1\n E \
d2\n E d3\nCOLUMNS\n    f0_0 obj 9\n    f0_0 s0 1\n    f0_0 d0 1\n  \
\x20\x20f0_1 obj 4\n    f0_1 s0 1\n    f0_1 d1 1\n    f0_2 obj 7\n    \
f0_2 s0 1\n    f0_2 d2 1\n    f0_3 obj 1\n    f0_3 s0 1\n    f0_3 \
d3 1\n    f1_0 obj 8\n    f1_0 s1 1\n    f1_0 d0 1\n    f1_1 obj \
8\n    f1_1 s1 1\n    f1_1 d1 1\n    f1_2 obj 8\n    f1_2 s1 1\n    \
f1_2 d2 1\n    f1_3 obj 7\n    f1_3 s1 1\n    f1_3 d3 1\n    f2_0 \
obj 8\n    f2_0 s2 1\n    f2_0 d0 1\n    f2_1 obj 4\n    f2_1 s2 \
1\n    f2_1 d1 1\n    f2_2 obj 7\n    f2_2 s2 1\n    f2_2 d2 1\n    \
f2_3 obj 2\n    f2_3 s2 1\n    f2_3 d3 1\nRHS\n    rhs s0 7267\n    \
rhs s1 14623\n    rhs s2 6263\n    rhs d0 7615\n    rhs d1 5870\n   \
\x20rhs d2 6327\n    rhs d3 8341\n    rhs obj 147155\nENDATA\n",
    )
    .unwrap();

    let mut solvers = vec![kPdlpString, kHiPdlpString, kIpxString];
    if use_hipo {
        solvers.push(kHipoString);
    }

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("run_crossover", kHighsOffString);
    h.set_option_value("presolve", kHighsOffString);
    assert!(h.read_model(model_file) == HighsStatus::kOk);
    for solver in solvers {
        h.set_option_value("solver", solver);
        h.clear_solver();
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
    let _ = std::fs::remove_file(model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3756() {
    // An LP passed with mods records left from another model must not have them
    // undone when the solve makes mods of its own
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![kHighsInf, 1.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![3.0, 4.0];
    lp.row_lower_ = vec![2.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    // Stale infinite cost record for column 1
    lp.mods_.save_inf_cost_variable_index = vec![1];
    lp.mods_.save_inf_cost_variable_cost = vec![5.0];
    lp.mods_.save_inf_cost_variable_lower = vec![-1.0];
    lp.mods_.save_inf_cost_variable_upper = vec![-1.0];
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let incumbent_lp = h.get_lp();
    assert!(incumbent_lp.col_cost_[0] == kHighsInf);
    assert!(incumbent_lp.col_lower_[0] == 1.0);
    assert!(incumbent_lp.col_upper_[0] == 3.0);
    assert!(incumbent_lp.col_cost_[1] == 1.0);
    assert!(incumbent_lp.col_lower_[1] == 0.0);
    assert!(incumbent_lp.col_upper_[1] == 4.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn primal_cycling_across_phases() {
    // An unbounded LP: x5 >= x1 with x1 <= 0 lets x5 grow without limit. The
    // dual simplex visits a basis in phase 1, the primal simplex undoes a
    // pivot in its own phase 1, and its first pivot of phase 2 returns to the
    // basis of the dual. Two returns in a row looked like cycling, so the only
    // pivot was taboo and the solve ended with status unknown. Under other
    // costs a return to a basis is no cycling.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("solver", kSimplexString);
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -2.0, 0.0];
    lp.col_lower_ = vec![0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, kHighsInf, 1.0, 0.0];
    lp.row_lower_ = vec![-kHighsInf, 0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, kHighsInf, kHighsInf, 0.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 0, 1, 1, 1, 1, 2, 3, 3];
    lp.a_matrix_.index_ = vec![2, 2, 3];
    lp.a_matrix_.value_ = vec![-2.0, 2.0, 1.0];
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    h.run();
    assert!(*h.get_model_status() == HighsModelStatus::kUnbounded);
    Highs::reset_thread_scheduler(true);
}
