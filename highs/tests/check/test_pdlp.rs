//! Port of `check/TestPdlp.cpp`.
// Every test here panics in a todo!() until the code it calls is ported.
use crate::special_lps::SpecialLps;
use highs::highs_api::highs::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_status::*;
use highs::util::highs_int::*;

const dev_run: bool = false;
const double_equal_tolerance: f64 = 1e-3;
const kkt_tolerance: f64 = 1e-4;
const inf: f64 = kHighsInf;

// The CUPDLP_CPU variant: the Rust port has no GPU build.
#[test]
fn pdlp_distillation_lp() {
    let special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();

    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    special_lps.distillation_lp(&mut lp, &mut require_model_status, &mut optimal_objective);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    highs.set_option_value("solver", kPdlpString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("kkt_tolerance", kkt_tolerance);
    let optimal = true;

    let pdlp_iteration_count_optimal: HighsInt = 160;
    let run_status = highs.run();
    if dev_run {
        highs.write_solution("", 1);
    }
    assert!((highs.get_info().objective_function_value - optimal_objective).abs() < double_equal_tolerance);
    if optimal {
        assert_eq!(run_status, HighsStatus::kOk);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    } else {
        assert_eq!(run_status, HighsStatus::kWarning);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnknown);
    }

    let mut pdlp_iteration_count = highs.get_info().pdlp_iteration_count;
    assert!(pdlp_iteration_count > 0);
    assert_eq!(pdlp_iteration_count, pdlp_iteration_count_optimal);

    // Now run with half the iteration count as the limit to test
    // iteration limit termination
    //
    // Now that PDLP hot starts, have to clear the solution
    highs.clear_solver();

    highs.set_option_value("pdlp_iteration_limit", pdlp_iteration_count_optimal / 2);
    let run_status = highs.run();

    assert_eq!(run_status, HighsStatus::kWarning);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kIterationLimit);
    pdlp_iteration_count = highs.get_info().pdlp_iteration_count;
    assert!(pdlp_iteration_count > 0);
    assert_eq!(pdlp_iteration_count, (pdlp_iteration_count_optimal / 2) - 1);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn pdlp_3d_lp() {
    let special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();

    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    special_lps.three_d_lp(&mut lp, &mut require_model_status, &mut optimal_objective);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    highs.set_option_value("solver", kPdlpString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("kkt_tolerance", kkt_tolerance);
    let run_status = highs.run();
    if dev_run {
        highs.write_solution("", 1);
    }
    assert!((highs.get_info().objective_function_value - optimal_objective).abs() < double_equal_tolerance);
    let optimal = true;
    if optimal {
        assert_eq!(run_status, HighsStatus::kOk);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    } else {
        assert_eq!(run_status, HighsStatus::kWarning);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnknown);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn pdlp_boxed_row_lp() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, -2.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, 6.0];
    lp.row_lower_ = vec![3.0, -4.0];
    lp.row_upper_ = vec![10.0, 2.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
    let optimal_objective = -16.0;
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    highs.set_option_value("solver", kPdlpString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("kkt_tolerance", kkt_tolerance);
    let run_status = highs.run();
    if dev_run {
        highs.write_solution("", 1);
    }
    assert!((highs.get_info().objective_function_value - optimal_objective).abs() < double_equal_tolerance);
    let optimal = true;
    if optimal {
        assert_eq!(run_status, HighsStatus::kOk);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    } else {
        assert_eq!(run_status, HighsStatus::kWarning);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnknown);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn pdlp_infeasible_lp() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, -2.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![-inf];
    lp.row_upper_ = vec![-1.0];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    highs.set_option_value("solver", kPdlpString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("kkt_tolerance", kkt_tolerance);
    assert_eq!(highs.run(), HighsStatus::kOk);
    if dev_run {
        highs.write_solution("", 1);
    }
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnboundedOrInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn pdlp_unbounded_lp() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, -2.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![inf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    highs.set_option_value("solver", kPdlpString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("kkt_tolerance", kkt_tolerance);
    assert_eq!(highs.run(), HighsStatus::kOk);
    if dev_run {
        highs.write_solution("", 1);
    }
    let not_unbounded = false;
    if not_unbounded {
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnboundedOrInfeasible);
    } else {
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnbounded);
    }

    Highs::reset_thread_scheduler(true);
}

fn pdlp_restart_model(model: &str) {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance(&format!("{model}.mps"));
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    h.set_option_value("solver", kPdlpString);
    h.set_option_value("kkt_tolerance", kkt_tolerance);
    h.run();
    h.set_option_value("presolve", kHighsOffString);
    h.run();
}

#[test]
fn pdlp_restart() {
    pdlp_restart_model("adlittle");
    //  pdlp_restart_model("shell");
    //  pdlp_restart_model("25fv47");
}

#[test]
fn pdlp_restart_lp() {
    // LP with examples of, respectively, LB, EQ, BX and UB constraints
    // to test conversion of the incumbent solution into the cuPDLP-C
    // problem space
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 3.0, 5.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![1.0, 3.0, 2.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 3.0, 10.0, 5.0];
    lp.sense_ = ObjSense::kMaximize;
    lp.a_matrix_.start_ = vec![0, 4, 8, 12];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 4.0, 3.0, 2.0, 3.0];
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    h.set_option_value("solver", kPdlpString);
    h.set_option_value("kkt_tolerance", kkt_tolerance);
    h.run();
    h.set_option_value("presolve", kHighsOffString);
    h.run();
}

#[test]
fn pdlp_restart_add_row() {
    let special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();

    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    special_lps.three_d_lp(&mut lp, &mut require_model_status, &mut optimal_objective);

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    h.set_option_value("solver", kPdlpString);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("kkt_tolerance", kkt_tolerance);
    let run_status = h.run();
    if dev_run {
        h.write_solution("", 1);
    }
    assert!((h.get_info().objective_function_value - optimal_objective).abs() < double_equal_tolerance);
    let optimal = true;
    if optimal {
        assert_eq!(run_status, HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    } else {
        assert_eq!(run_status, HighsStatus::kWarning);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kUnknown);
    }

    if dev_run {
        h.write_solution("", 1);
    }
    let mut solution = h.get_solution().clone();

    let index: Vec<HighsInt> = vec![0, 1, 2];
    let value: Vec<f64> = vec![1.0, 1.0, 1.0];
    h.add_row(-kHighsInf, 2.0, 3, &index, &value);

    solution.row_dual.push(0.0);

    h.set_solution(&solution);
    let run_status = h.run();
    if dev_run {
        h.write_solution("", 1);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn pdlp_small_row_coefficient() {
    // #3679: max x s.t. 1e-8 x <= 1, 1e8 x >= 1, x >= 0 has optimal value 1e8.
    // PDLP used to report unbounded or infeasible after one iteration.
    // Solving to optimality takes ~8e7 iterations, so only check the status
    // after a limited number of iterations.
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kPdlpString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("pdlp_iteration_limit", 1000 as HighsInt);
    highs.change_objective_sense(ObjSense::kMaximize);
    let (cost, lower, upper) = (1.0, 0.0, inf);
    assert_eq!(highs.add_cols(1, &[cost], &[lower], &[upper], 0, &[], &[], &[]), HighsStatus::kOk);
    let row_lower = [-inf, 1.0];
    let row_upper = [1.0, inf];
    let start: [HighsInt; 2] = [0, 1];
    let index: [HighsInt; 2] = [0, 0];
    let value = [1e-8, 1e8];
    assert_eq!(highs.add_rows(2, &row_lower, &row_upper, 2, &start, &index, &value), HighsStatus::kOk);
    highs.run();
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kIterationLimit);

    Highs::reset_thread_scheduler(true);

    // Mirror image: min x s.t. 1e-8 x >= 1, x >= 0 has optimal value 1e8.
    // PDLP used to report that the LP is infeasible/unbounded after a few
    // iterations.
    let mut mirror = Highs::default();
    mirror.set_option_value("output_flag", dev_run);
    mirror.set_option_value("solver", kPdlpString);
    mirror.set_option_value("presolve", kHighsOffString);
    mirror.set_option_value("kkt_tolerance", kkt_tolerance);
    assert_eq!(mirror.add_cols(1, &[cost], &[lower], &[upper], 0, &[], &[], &[]), HighsStatus::kOk);
    let mirror_row_lower = 1.0;
    let mirror_row_upper = inf;
    let mirror_start: HighsInt = 0;
    let mirror_index: HighsInt = 0;
    let mirror_value = 1e-8;
    assert_eq!(
        mirror.add_rows(1, &[mirror_row_lower], &[mirror_row_upper], 1, &[mirror_start], &[mirror_index], &[mirror_value]),
        HighsStatus::kOk
    );
    assert_eq!(mirror.run(), HighsStatus::kOk);
    assert_eq!(*mirror.get_model_status(), HighsModelStatus::kOptimal);
    assert!((mirror.get_info().objective_function_value - 1e8).abs() <= 1e-6 * 1e8);
    Highs::reset_thread_scheduler(true);
}
