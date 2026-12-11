//! Port of `check/TestDualize.cpp`.
// Off until api's Highs, HighsInfo and HighsModelStatus declarations are on
// `rust`. Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::model::highs_model::HighsModel;

const inf: f64 = kHighsInf;
const dev_run: bool = false;
const double_equal_tolerance: f64 = 1e-5;

#[test]
fn dualize() {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    // simple_test(&mut highs);
    // distillation_test(&mut highs);
    // free_column_test(&mut highs);
    // fixed_column_test(&mut highs);
    //  col_upper_bound_test(&mut highs);
    //  row_upper_bound_test(&mut highs);
    //  instance_test(&mut highs, "avgas");
    //  instance_test(&mut highs, "afiro");
    //  instance_test(&mut highs, "adlittle");
    instance_test(&mut highs, "25fv47");
    Highs::reset_thread_scheduler(true);
}

fn dualize_test(highs: &mut Highs) {
    highs.set_option_value("presolve", "off");
    highs.set_option_value("simplex_dualize_strategy", kHighsOptionOff);
    highs.set_logical_basis();
    highs.run();
    let primal_objective = highs.get_info().objective_function_value;
    highs.set_option_value("simplex_dualize_strategy", kHighsOptionOn);
    highs.set_logical_basis();
    //  detailed_output(highs);
    highs.run();
    let dual_objective = highs.get_info().objective_function_value;
    let dl = (primal_objective - dual_objective).abs();
    assert!(dl < double_equal_tolerance);
}

fn distillation_lp() -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![8.0, 10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![7.0, 12.0, 6.0];
    lp.row_upper_ = vec![inf, inf, inf];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![2.0, 3.0, 2.0, 2.0, 4.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp
}

fn detailed_output(highs: &mut Highs) {
    if !dev_run {
        return;
    }
    highs.set_option_value("output_flag", true);
    highs.set_option_value("log_dev_level", 1);
    highs.set_option_value("highs_debug_level", 2);
}

fn simple_test(highs: &mut Highs) {
    let mut model = HighsModel::default();
    let lp = &mut model.lp_;
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![2.0, 1.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![2.0];
    lp.row_upper_ = vec![inf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    highs.pass_model(model);
    dualize_test(highs);
    highs.clear();
}

fn distillation_test(highs: &mut Highs) {
    let mut model = HighsModel::default();
    model.lp_ = distillation_lp();
    highs.pass_model(model);
    dualize_test(highs);

    let x0_lower = 3.0;
    if dev_run {
        println!("\nGive a lower bound on x0 of {}", x0_lower);
    }
    highs.change_col_bounds(0, x0_lower, inf);
    dualize_test(highs);

    let x1_upper = 0.5;
    if dev_run {
        println!("\nGive an upper bound on x1 of {}", x1_upper);
    }
    highs.change_col_bounds(1, -inf, x1_upper);
    dualize_test(highs);

    highs.clear();
}

fn free_column_test(highs: &mut Highs) {
    let mut model = HighsModel::default();
    model.lp_ = distillation_lp();
    if dev_run {
        println!("\nFree column 1 of distillation");
    }
    model.lp_.col_lower_[1] = -inf;
    highs.pass_model(model);
    dualize_test(highs);
    highs.clear();
}

fn fixed_column_test(highs: &mut Highs) {
    let mut model = HighsModel::default();
    model.lp_ = distillation_lp();
    let x0_fixed = 1.0;
    if dev_run {
        println!("\nFix column 0 of distillation to be {}", x0_fixed);
    }
    model.lp_.col_lower_[0] = x0_fixed;
    model.lp_.col_upper_[0] = x0_fixed;
    highs.pass_model(model);
    dualize_test(highs);
    highs.clear();
}

fn col_upper_bound_test(highs: &mut Highs) {
    let mut model = HighsModel::default();
    model.lp_ = distillation_lp();
    let col1_upper = 1.0;
    if dev_run {
        println!("\nGive an upper bound on col 1 of {}", col1_upper);
    }
    model.lp_.col_upper_[1] = col1_upper;
    highs.pass_model(model);
    dualize_test(highs);
}

fn row_upper_bound_test(highs: &mut Highs) {
    let mut model = HighsModel::default();
    model.lp_ = distillation_lp();
    let row0_upper = 7.1;
    if dev_run {
        println!("\nGive an upper bound on row 0 of {}", row0_upper);
    }
    model.lp_.row_upper_[0] = row0_upper;
    let row2_lower = 5.7;
    model.lp_.row_lower_[2] = row2_lower;
    highs.pass_model(model);
    dualize_test(highs);
}

fn instance_test(highs: &mut Highs, model_name: &str) {
    let model_file = crate::instance(&format!("{model_name}.mps"));
    if dev_run {
        println!("\nSolving model {}", model_name);
    }
    assert!(highs.read_model(&model_file) == highs::lp_data::highs_status::HighsStatus::kOk);
    dualize_test(highs);
}
