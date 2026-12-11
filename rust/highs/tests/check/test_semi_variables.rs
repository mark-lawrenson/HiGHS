//! Port of `check/TestSemiVariables.cpp`.
// Off until the types these tests call are pushed: Highs and the HighsLp
// methods (api). Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsSolution;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus;
use highs::model::highs_model::HighsModel;
use highs::util::highs_int::HighsInt;

const INF: f64 = kHighsInf;
const DEV_RUN: bool = false;
const DOUBLE_EQUAL_TOLERANCE: f64 = 1e-5;
const CONTINUOUS: HighsVarType = HighsVarType::kContinuous;
const SEMI_CONTINUOUS: HighsVarType = HighsVarType::kSemiContinuous;
const SEMI_INTEGER: HighsVarType = HighsVarType::kSemiInteger;

#[test]
fn semi_variable_model() {
    let mut highs = Highs::new();
    let mut return_status: HighsStatus;
    let mut optimal_objective_function_value: f64;
    highs.set_option_value("output_flag", DEV_RUN);
    let mut model = HighsModel::default();
    let lp = &mut model.lp_;
    semi_model0(lp);
    let semi_col: HighsInt = 2;
    let semi_col_cost: f64 = -4.0;
    let semi_col_lower: f64 = lp.col_lower_[semi_col as usize];
    let semi_col_upper: f64 = lp.col_upper_[semi_col as usize];
    lp.col_cost_[semi_col as usize] = semi_col_cost;
    lp.model_name_ = "semi-variable-model".to_string();
    optimal_objective_function_value = 6.83333;
    // Legal to have infinite upper bounds on semi-variables
    lp.col_upper_[semi_col as usize] = INF;
    return_status = highs.pass_model(model);
    assert!(return_status == HighsStatus::kOk);

    assert!(highs.run() == HighsStatus::kOk);
    assert!(!highs.get_lp().has_mods());
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Remove the semi-condition and resolve - not the same as relaxation
    highs.change_col_integrality(semi_col, CONTINUOUS);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(!highs.get_lp().has_mods());
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    optimal_objective_function_value = 3.93333;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Restore the semi-condition, change the cost and resolve
    highs.change_col_integrality(semi_col, SEMI_CONTINUOUS);
    highs.change_col_cost(semi_col, -0.1);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(!highs.get_lp().has_mods());
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    optimal_objective_function_value = 8.22333;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Fix the variable at zero and resolve
    highs.change_col_bounds(semi_col, 0.0, 0.0);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(!highs.get_lp().has_mods());
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    optimal_objective_function_value = 6.83333;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Change to semi-integer, restore the bounds and resolve
    highs.change_col_integrality(semi_col, SEMI_INTEGER);
    highs.change_col_bounds(semi_col, semi_col_lower, semi_col_upper);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(!highs.get_lp().has_mods());
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    optimal_objective_function_value = 8.13333;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Ensure that a user solution is handled properly
    let mut sol = HighsSolution::default();
    sol.col_value = vec![0.0, 0.0, 0.5, 0.0];
    highs.set_solution(&sol);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(!highs.get_lp().has_mods());
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn semi_variable_lower_bound() {
    let optimal_relaxation_objective_function_value: f64 = 7.83333;
    let optimal_semi_continuous_objective_function_value: f64 = 7.23333;
    let mut optimal_objective_function_value: f64;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let mut lp = HighsLp::default();
    semi_model0(&mut lp);
    let semi_col: HighsInt = 2;
    let semi_col_cost: f64 = -1.0;
    let semi_col_lower: f64 = lp.col_lower_[semi_col as usize];
    lp.col_cost_[semi_col as usize] = semi_col_cost;
    // Force relaxation directly
    lp.col_lower_[semi_col as usize] = 0.0;
    lp.integrality_[semi_col as usize] = CONTINUOUS;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);

    assert!(highs.run() == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }

    optimal_objective_function_value = optimal_relaxation_objective_function_value;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Restore the semi-continuous variable
    lp.col_lower_[semi_col as usize] = semi_col_lower;
    lp.integrality_[semi_col as usize] = SEMI_CONTINUOUS;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);

    assert!(highs.run() == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    optimal_objective_function_value = optimal_semi_continuous_objective_function_value;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Now solve the relaxation
    highs.set_option_value("solve_relaxation", true);
    assert!(highs.run() == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    optimal_objective_function_value = optimal_relaxation_objective_function_value;
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    // Check that the lower bound of the semi-variable has been restored
    assert!(highs.get_lp().col_lower_[semi_col as usize] == semi_col_lower);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn semi_variable_upper_bound() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![INF, 1.0];
    lp.sense_ = ObjSense::kMaximize;
    lp.integrality_ = vec![HighsVarType::kSemiContinuous, HighsVarType::kContinuous];

    assert!(highs.pass_model(lp) == HighsStatus::kOk);

    // Problem is unbounded due to infinite upper bound on x0, so
    // modified upper bound is active in solution, and run returns error
    assert!(highs.run() == HighsStatus::kError);
    assert!(highs.get_model_status() == HighsModelStatus::kSolveError);

    let mut lower: f64 = kMaxSemiVariableUpper;
    let mut upper: f64 = INF;
    if DEV_RUN {
        println!(
            "\nModifying the bounds on semi-continuous variable to [{}, {}]",
            lower, upper
        );
    }
    assert!(highs.change_col_bounds(0, lower, upper) == HighsStatus::kOk);
    // Problem is still unbounded due to infinite upper bound on x0, but
    // lower bound is too large to set modified upper bound, so run
    // returns error
    assert!(highs.run() == HighsStatus::kError);
    assert!(highs.get_model_status() == HighsModelStatus::kSolveError);

    lower = 1.0;
    upper = INF;
    if DEV_RUN {
        println!(
            "\nModifying the bounds on semi-continuous variable to [{}, {}]",
            lower, upper
        );
    }
    assert!(highs.change_col_bounds(0, lower, upper) == HighsStatus::kOk);
    let mut coeff: f64 = 1e6;
    let index: Vec<HighsInt> = vec![0, 1];
    let value: Vec<f64> = vec![-1.0, coeff];
    assert!(highs.add_row(0.0, 0.0, 2, &index, &value) == HighsStatus::kOk);
    // Problem is no longer unbounded due to equation linking the
    // semi-variable to the continuous variable. However, optimal value
    // of semi-variable should be 1e6, so it is active at the modified upper
    // bound.
    assert!(highs.run() == HighsStatus::kError);
    assert!(highs.get_model_status() == HighsModelStatus::kSolveError);

    let i_row: HighsInt = 0;
    let i_col: HighsInt = 1;
    coeff /= 20.0;
    if DEV_RUN {
        println!("\nModifying coefficient [{}, {}] to {}", i_row, i_col, coeff);
    }
    highs.change_coeff(i_row, i_col, coeff);
    // Problem is no longer unbounded due to equation linking the
    // semi-variable to the continuous variable. However, modified coefficient
    // means that the optimal value of semi-variable is 1e4, so
    // problem is solved OK
    assert!(highs.run() == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_solution("", 1);
    }
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn semi_variable_file() {
    let mut highs = Highs::new();
    let mut optimal_objective_function_value: f64;
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut model: String;
    let mut model_file: String;
    // Solve the same semi-continuous model from MPS and .lp files
    model = "semi-continuous".to_string();
    optimal_objective_function_value = 8.22333;
    if DEV_RUN {
        println!("\nSolving {} model from MPS file", model);
    }
    model_file = crate::instance(&format!("{model}.mps"));
    assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    if DEV_RUN {
        println!("\nSolving {} model from LP file", model);
    }
    model_file = crate::instance(&format!("{model}.lp"));
    assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    // Solve the same semi-integer model from MPS and .lp files
    model = "semi-integer".to_string();
    optimal_objective_function_value = 8.13333;
    if DEV_RUN {
        println!("\nSolving {} model from MPS file", model);
    }
    model_file = crate::instance(&format!("{model}.mps"));
    assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    if DEV_RUN {
        println!("\nSolving {} model from LP file", model);
    }
    model_file = crate::instance(&format!("{model}.lp"));
    assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective_function_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn semi_variable_inconsistent_bounds() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0];
    lp.col_lower_ = vec![1.0];
    lp.col_upper_ = vec![-1.0];
    lp.a_matrix_.start_ = vec![0, 0];
    lp.integrality_ = vec![SEMI_CONTINUOUS];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.pass_model(lp.clone());
    highs.run();
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_solution().col_value[0] == 0.0);
    // Ensure that inconsistent bounds with negative lower are still
    // accepted
    lp.col_lower_[0] = -1.0;
    lp.col_upper_[0] = -2.0;
    highs.pass_model(lp.clone());
    highs.run();
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_solution().col_value[0] == 0.0);
    // Ensure that continuous variables with inconsistent bounds yield
    // infeasibility
    highs.set_option_value("solve_relaxation", true);
    highs.pass_model(lp.clone());
    highs.run();
    assert!(highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn semi_variable_inf_upper() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "semi-variable-inf-upper";
    let test_mps = format!("{test_name}.mps");
    // Introduced due to a semi-variable possibly having an infinite
    // upper bound that needs to be written to MPS in order to define
    // variable type
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let mut model = HighsModel::default();
    let lp = &mut model.lp_;
    semi_model0(lp);
    highs.pass_model(lp.clone());
    highs.run();
    let obj0: f64 = highs.get_objective_value();
    if DEV_RUN {
        println!("Optimum at first run: {}", obj0);
    }

    // now write out to MPS and load again
    highs.write_model(&test_mps);
    highs.read_model(&test_mps);
    highs.run();
    let obj1: f64 = highs.get_objective_value();
    if DEV_RUN {
        println!(
            "Optimum at second run (after writing and loading again): {}",
            obj1
        );
    }
    assert!(obj0 == obj1);
    let _ = std::fs::remove_file(&test_mps);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn semi_variable_fixed_write() {
    // A semi-variable with equal lower and upper bounds was written to
    // MPS as FX, so the zero value was lost when the file was read back
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "semi-variable-fixed-write";
    let extensions: Vec<String> = vec![".mps".to_string(), ".lp".to_string()];
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![2.0, 3.0];
    lp.col_upper_ = vec![2.0, 3.0];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![10.0];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.integrality_ = vec![SEMI_CONTINUOUS, SEMI_INTEGER];
    lp.col_names_ = vec!["sc".to_string(), "si".to_string()];
    lp.row_names_ = vec!["r".to_string()];
    for extension in &extensions {
        let test_file = format!("{test_name}{extension}");
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(highs.get_objective_value() == 0.0);

        assert!(highs.write_model(&test_file) == HighsStatus::kOk);
        assert!(highs.read_model(&test_file) == HighsStatus::kOk);
        {
            let read_lp = highs.get_lp();
            assert!(read_lp.integrality_ == lp.integrality_);
            assert!(read_lp.col_lower_ == lp.col_lower_);
            assert!(read_lp.col_upper_ == lp.col_upper_);
        }
        assert!(highs.run() == HighsStatus::kOk);
        assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(highs.get_objective_value() == 0.0);
        let _ = std::fs::remove_file(&test_file);

        Highs::reset_thread_scheduler(true);
    }
}

fn semi_model0(lp: &mut HighsLp) {
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 2.0, -1.0, -3.0];
    lp.col_lower_ = vec![0.0, 0.0, 1.1, 0.0];
    lp.col_upper_ = vec![INF, INF, INF, INF];
    lp.row_lower_ = vec![-INF, 0.0, 0.0, 0.5];
    lp.row_upper_ = vec![5.0, INF, INF, INF];
    lp.a_matrix_.start_ = vec![0, 3, 6, 7, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 3, 3];
    lp.a_matrix_.value_ = vec![1.0, 2.0, -1.0, 1.0, -1.0, 3.0, 1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMaximize;
    lp.integrality_ = vec![CONTINUOUS, CONTINUOUS, SEMI_CONTINUOUS, CONTINUOUS];
}

#[test]
fn t_3015() {
    let filename = crate::instance("3015.mps");
    let optimal_objective_value: f64 = -1407973.679417;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // Disable Fourier-Motzkin presolve so that the semi-variable
    // infeasibility is still triggered with default mip_feasibility_tolerance
    highs.set_option_value("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin);
    highs.read_model(&filename);
    let mut status: HighsStatus = highs.run();
    assert!(status == HighsStatus::kError);
    assert!(highs.get_model_status() == HighsModelStatus::kSolveError);

    assert!(highs.set_option_value("mip_feasibility_tolerance", 7e-08) == HighsStatus::kOk);
    status = highs.run();
    let objective_value: f64 = highs.get_objective_value();
    let abs_gap: f64 = (objective_value - optimal_objective_value).abs();
    let rel_gap: f64 = abs_gap / optimal_objective_value.abs();
    assert!(rel_gap < 1e-4);
    assert!(status == HighsStatus::kOk);
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}
