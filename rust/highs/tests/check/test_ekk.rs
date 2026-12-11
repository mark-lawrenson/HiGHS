//! Port of `check/TestEkk.cpp`.
// Off until api's Highs, HighsInfo and HighsModelStatus declarations are on
// `rust`. Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use crate::special_lps::SpecialLps;
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_callback_struct::{HighsCallbackDataIn, HighsCallbackDataOut};
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::{HighsModelStatus, HighsStatus};
use highs::simplex::simplex_const::*;
use std::cell::RefCell;
use std::rc::Rc;

const dev_run: bool = false;

fn ekk_solve(
    highs: &mut Highs,
    presolve: &str,
    require_model_status: HighsModelStatus,
    require_optimal_objective: f64,
) {
    let special_lps = SpecialLps;
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }

    assert!(highs.set_option_value("simplex_strategy", kSimplexStrategyDual) == HighsStatus::kOk);

    assert!(highs.set_option_value("presolve", presolve) == HighsStatus::kOk);

    assert!(highs.set_logical_basis() == HighsStatus::kOk);

    assert!(highs.run() == HighsStatus::kOk);

    assert!(highs.get_model_status() == require_model_status);

    if require_model_status == HighsModelStatus::kOptimal {
        assert!(special_lps.objective_ok(
            highs.get_info().objective_function_value,
            require_optimal_objective,
            dev_run
        ));
    }

    assert!(highs.reset_options() == HighsStatus::kOk);
    highs.set_option_value("output_flag", dev_run);

    Highs::reset_thread_scheduler(true);
}

fn ekk_distillation(highs: &mut Highs) {
    let special_lps = SpecialLps;
    special_lps.report_lp_name("distillation", dev_run);
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    special_lps.distillation_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    ekk_solve(highs, "on", require_model_status, optimal_objective);
}

fn ekk_blending(highs: &mut Highs) {
    let special_lps = SpecialLps;
    special_lps.report_lp_name("blending", dev_run);
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    special_lps.blending_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    ekk_solve(highs, "on", require_model_status, optimal_objective);
}

fn ekk_scip_lpi3(highs: &mut Highs) {
    let special_lps = SpecialLps;
    special_lps.report_lp_name("scipLpi3", dev_run);
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    special_lps.scip_lpi3_lp(&mut lp, &mut require_model_status);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    ekk_solve(highs, "off", require_model_status, 0.0);
}

#[test]
fn ekk() {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    let from_file = true;
    if from_file {
        let model_file = crate::instance("25fv47.mps");
        assert!(highs.read_model(&model_file) == HighsStatus::kOk);

        assert!(
            highs.set_option_value("simplex_strategy", kSimplexStrategyDual) == HighsStatus::kOk
        );
        if dev_run {
            highs.set_option_value("log_dev_level", kHighsLogDevLevelDetailed);
        }
        assert!(highs.run() == HighsStatus::kOk);
    } else {
        ekk_blending(&mut highs);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn ekk_primal_all() {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    ekk_distillation(&mut highs);
    ekk_blending(&mut highs);
}

#[test]
fn ekk_excessive_primal_value() {
    let log = Rc::new(RefCell::new(String::new()));
    let mut highs = Highs::default();
    assert!(highs.set_option_value("log_to_console", dev_run) == HighsStatus::kOk);
    assert!(highs.set_option_value("log_dev_level", kHighsLogDevLevelInfo) == HighsStatus::kOk);
    assert!(highs.set_option_value("presolve", "off") == HighsStatus::kOk);
    let log_in = log.clone();
    assert!(
        highs.set_callback(Box::new(
            move |callback_type: i32,
                  message: &str,
                  _: Option<&HighsCallbackDataOut>,
                  _: Option<&mut HighsCallbackDataIn>| {
                if callback_type == kCallbackLogging {
                    log_in.borrow_mut().push_str(message);
                }
            }
        )) == HighsStatus::kOk
    );
    assert!(highs.start_callback(kCallbackLogging) == HighsStatus::kOk);

    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, -1e16];
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1e-6, -1e6, -2.0, -1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kError);
    assert!(log.borrow().contains("Excessive primal value"));

    Highs::reset_thread_scheduler(true);
}
