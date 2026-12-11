//! Port of `check/TestSpecialLps.cpp`.
//!
//! The long run of `changeColBounds`/`changeRowBounds`/`changeCoeff`/`changeColCost`
//! calls of issue669 is written as tables, applied in the C++'s order.
// Off until api's Highs, HighsInfo and HighsModelStatus declarations are on
// `rust`. Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use crate::special_lps::{SpecialLps, inf};
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsBasis;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::{HighsModelStatus, HighsStatus};
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

/// `#ifdef HIPO`: the default C++ build (the oracle) has HIPO off.
const use_hipo: bool = false;

fn solve(
    highs: &mut Highs,
    presolve: &str,
    solver: &str,
    require_model_status: HighsModelStatus,
    require_optimal_objective: f64,
    require_iteration_count: f64,
) {
    let special_lps = SpecialLps;
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    if dev_run {
        assert!(highs.set_option_value("log_dev_level", kHighsLogDevLevelDetailed) == HighsStatus::kOk);
    }

    assert!(highs.set_option_value("solver", solver) == HighsStatus::kOk);

    assert!(highs.set_option_value("presolve", presolve) == HighsStatus::kOk);

    assert!(highs.clear_solver() == HighsStatus::kOk);

    assert!(highs.run() == HighsStatus::kOk);

    assert!(highs.get_model_status() == require_model_status);

    if require_model_status == HighsModelStatus::kOptimal {
        assert!(special_lps.objective_ok(
            highs.get_info().objective_function_value,
            require_optimal_objective,
            dev_run
        ));
    }
    if require_iteration_count >= 0.0 {
        let iteration_count: HighsInt = if solver == "simplex" {
            highs.get_info().simplex_iteration_count
        } else {
            highs.get_info().ipm_iteration_count
        };
        assert!(iteration_count as f64 == require_iteration_count);
    }
    assert!(highs.reset_options() == HighsStatus::kOk);
    highs.set_option_value("output_flag", dev_run);

    Highs::reset_thread_scheduler(true);
}

/// `solve` with the C++ default arguments for the objective and iteration count.
fn solve_status(highs: &mut Highs, presolve: &str, solver: &str, status: HighsModelStatus) {
    solve(highs, presolve, solver, status, 0.0, -1.0);
}

fn solve_obj(highs: &mut Highs, presolve: &str, solver: &str, status: HighsModelStatus, obj: f64) {
    solve(highs, presolve, solver, status, obj, -1.0);
}

fn new_highs() -> Highs {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    highs
}

type LpWithObjective = fn(&SpecialLps, &mut HighsLp, &mut HighsModelStatus, &mut f64);
type LpWithoutObjective = fn(&SpecialLps, &mut HighsLp, &mut HighsModelStatus);

fn pass_lp_obj(highs: &mut Highs, make: LpWithObjective) -> (HighsModelStatus, f64) {
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    make(&SpecialLps, &mut lp, &mut require_model_status, &mut optimal_objective);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    (require_model_status, optimal_objective)
}

fn pass_lp(highs: &mut Highs, make: LpWithoutObjective) -> HighsModelStatus {
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    make(&SpecialLps, &mut lp, &mut require_model_status);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    require_model_status
}

fn distillation(highs: &mut Highs) {
    // This LP is not primal feasible at the origin
    let (status, obj) = pass_lp_obj(highs, SpecialLps::distillation_lp);
    // Presolve doesn't reduce the LP
    solve_obj(highs, "on", "simplex", status, obj);
    solve_obj(highs, "on", "ipm", status, obj);
}

fn issue272(highs: &mut Highs) {
    // This is the FuOR MIP that presolve failed to handle as a maximization
    let (status, obj) = pass_lp_obj(highs, SpecialLps::issue272_lp);
    solve_obj(highs, "on", "simplex", status, obj);
    solve_obj(highs, "off", "simplex", status, obj);
    solve_obj(highs, "on", "ipm", status, obj);
    solve_obj(highs, "off", "ipm", status, obj);
}

fn issue280(highs: &mut Highs) {
    let (status, obj) = pass_lp_obj(highs, SpecialLps::issue280_lp);
    solve_obj(highs, "on", "simplex", status, obj);
    solve_obj(highs, "off", "simplex", status, obj);
    SpecialLps.report_solution(highs, dev_run);
    solve_obj(highs, "off", "ipm", status, obj);
}

fn issue282(highs: &mut Highs) {
    let (status, obj) = pass_lp_obj(highs, SpecialLps::issue282_lp);
    solve_obj(highs, "on", "simplex", status, obj);
    solve_obj(highs, "off", "simplex", status, obj);
    solve_obj(highs, "on", "ipm", status, obj);
    solve_obj(highs, "off", "ipm", status, obj);
}

fn issue285(highs: &mut Highs) {
    // An infeasible LP for which HiGHS segfaulted after presolve found infeasibility
    let status = pass_lp(highs, SpecialLps::issue285_lp);
    solve_status(highs, "on", "simplex", status);
    solve_status(highs, "off", "simplex", status);
    solve_status(highs, "on", "ipm", status);
    solve_status(highs, "off", "ipm", status);
}

fn issue295(highs: &mut Highs) {
    let (status, obj) = pass_lp_obj(highs, SpecialLps::issue295_lp);
    solve_obj(highs, "on", "simplex", status, obj);
    solve_obj(highs, "off", "simplex", status, obj);
    solve_obj(highs, "on", "ipm", status, obj);
    solve_obj(highs, "off", "ipm", status, obj);
}

fn issue306(highs: &mut Highs) {
    let (status, obj) = pass_lp_obj(highs, SpecialLps::issue306_lp);
    solve_obj(highs, "on", "simplex", status, obj);
    solve_obj(highs, "off", "simplex", status, obj);
    solve_obj(highs, "on", "ipm", status, obj);
    solve_obj(highs, "off", "ipm", status, obj);
}

fn issue316(highs: &mut Highs) {
    // A test problem from matbesancon where maximization failed
    let require_model_status = HighsModelStatus::kOptimal;
    let min_optimal_objective = -6.0;
    let max_optimal_objective = 12.0;
    assert!(highs.clear_model() == HighsStatus::kOk);

    assert!(highs.add_col(2.0, -3.0, 6.0, 0, &[], &[]) == HighsStatus::kOk);

    // Presolve reduces to empty
    solve_obj(highs, "on", "simplex", require_model_status, min_optimal_objective);
    solve_obj(highs, "off", "simplex", require_model_status, min_optimal_objective);

    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);

    solve_obj(highs, "on", "simplex", require_model_status, max_optimal_objective);
    solve_obj(highs, "off", "simplex", require_model_status, max_optimal_objective);
}

fn issue425(highs: &mut Highs) {
    // Presolve failed to identify infeasibility
    let status = pass_lp(highs, SpecialLps::issue425_lp);
    solve(highs, "on", "simplex", status, 0.0, -1.0);
    solve(highs, "off", "simplex", status, 0.0, 3.0);
    if use_hipo {
        solve(highs, "off", "ipm", status, 0.0, -15.0);
    } else {
        solve(highs, "off", "ipx", status, 0.0, 4.0);
    }
}

fn issue669(highs: &mut Highs) {
    // Presolve gets into a mess with zero coefficients
    let status = pass_lp(highs, SpecialLps::issue669_lp);
    // Complete the LP as in issue 669 (issue669a is false)
    for iCol in 0..9 {
        highs.change_col_bounds(iCol, -0.266667, 0.266667);
    }
    for iCol in 9..27 {
        highs.change_col_bounds(iCol, 0.000000, inf);
    }
    let row_bounds = [0.0, -948.21, 0.0, 0.0, 44.792, 0.0, 0.0, -42.684, 0.0];
    for (iRow, &b) in row_bounds.iter().enumerate() {
        highs.change_row_bounds(iRow as HighsInt, b, b);
    }
    let coeffs: [(HighsInt, HighsInt, f64); 63] = [
        (0, 0, 0.000000),
        (1, 0, 0.000000),
        (2, 0, 0.000000),
        (3, 0, -0.006089),
        (6, 0, 0.000000),
        (0, 1, 0.000000),
        (1, 1, 0.000000),
        (2, 1, 0.000000),
        (4, 1, -0.006089),
        (7, 1, 0.000000),
        (0, 2, 0.000000),
        (1, 2, 0.000000),
        (2, 2, 0.000000),
        (5, 2, -0.006089),
        (8, 2, 0.000000),
        (0, 3, -1886.000000),
        (1, 3, 0.000000),
        (2, 3, 0.000000),
        (3, 3, 44.292000),
        (6, 3, -42.362000),
        (0, 4, 0.000000),
        (1, 4, -1886.000000),
        (2, 4, 0.000000),
        (4, 4, 44.292000),
        (7, 4, -42.362000),
        (0, 5, 0.000000),
        (1, 5, 0.000000),
        (2, 5, -1886.000000),
        (5, 5, 44.292000),
        (8, 5, -42.362000),
        (0, 6, 42.362000),
        (1, 6, 0.000000),
        (2, 6, 0.000000),
        (3, 6, -2.001100),
        (6, 6, 2.070500),
        (0, 7, 0.000000),
        (1, 7, 42.362000),
        (2, 7, 0.000000),
        (4, 7, -2.001100),
        (7, 7, 2.070500),
        (0, 8, 0.000000),
        (1, 8, 0.000000),
        (2, 8, 42.362000),
        (5, 8, -2.001100),
        (8, 8, 2.070500),
        (0, 9, 1.000000),
        (1, 10, 1.000000),
        (2, 11, 1.000000),
        (3, 12, 1.000000),
        (4, 13, 1.000000),
        (5, 14, 1.000000),
        (6, 15, 1.000000),
        (7, 16, 1.000000),
        (8, 17, 1.000000),
        (0, 18, -1.000000),
        (1, 19, -1.000000),
        (2, 20, -1.000000),
        (3, 21, -1.000000),
        (4, 22, -1.000000),
        (5, 23, -1.000000),
        (6, 24, -1.000000),
        (7, 25, -1.000000),
        (8, 26, -1.000000),
    ];
    for &(row, col, value) in coeffs.iter() {
        highs.change_coeff(row, col, value);
    }
    for iCol in 0..27 {
        highs.change_col_cost(iCol, if iCol < 9 { 0.000000 } else { 10.000000 });
    }
    let require_optimal_objective = 4.9726034324e+03;
    solve_obj(highs, "on", "simplex", status, require_optimal_objective);
}

fn read_instance(highs: &mut Highs, model: &str, require: HighsStatus) {
    let model_file = crate::instance(&format!("{model}.mps"));
    assert!(highs.read_model(&model_file) == require);
}

fn mps_galenet(highs: &mut Highs) {
    let status = HighsModelStatus::kInfeasible;
    read_instance(highs, "galenet", HighsStatus::kOk);
    solve_status(highs, "on", "simplex", status);
    solve_status(highs, "off", "simplex", status);
    solve_status(highs, "on", "ipm", status);
    solve_status(highs, "off", "ipm", status);
}

fn primal_dual_infeasible1(highs: &mut Highs) {
    // Both primal and dual infeasible - from Wikipedia
    let status = pass_lp(highs, SpecialLps::primal_dual_infeasible1_lp);
    // Presolve doesn't reduce the LP, but does identify primal infeasibility
    solve_status(highs, "on", "simplex", HighsModelStatus::kInfeasible);
    solve_status(highs, "off", "simplex", status);
}

fn primal_dual_infeasible2(highs: &mut Highs) {
    // Both primal and dual infeasible - scip-lpi4.mps from SCIP LPI unit test
    let _status = pass_lp(highs, SpecialLps::primal_dual_infeasible2_lp);
    solve_status(highs, "on", "simplex", HighsModelStatus::kInfeasible);
}

fn primal_dual_infeasible3(highs: &mut Highs) {
    // Both primal and dual infeasible, but looks primal unbounded
    let status = pass_lp(highs, SpecialLps::primal_dual_infeasible3_lp);
    solve_status(highs, "on", "simplex", status);
    solve_status(highs, "off", "simplex", status);
}

fn mps_unbounded(highs: &mut Highs) {
    // As a maximization, adlittle is unbounded
    let status = HighsModelStatus::kUnbounded;
    read_instance(highs, "adlittle", HighsStatus::kOk);
    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    solve_status(highs, "on", "simplex", status);
    solve_status(highs, "off", "simplex", status);
}

fn mps_gas11(highs: &mut Highs) {
    let status = HighsModelStatus::kUnbounded;
    read_instance(highs, "gas11", HighsStatus::kWarning);
    solve_status(highs, "on", "simplex", status);
    solve_status(highs, "off", "simplex", status);
    solve_status(highs, "on", "ipm", status);
    solve_status(highs, "off", "ipm", status);
}

fn almost_not_unbounded(highs: &mut Highs) {
    // How well HiGHS handles near-unboundedness. No LP is reduced by presolve
    let mut lp = HighsLp::default();
    let require_model_status0 = HighsModelStatus::kUnbounded;
    let require_model_status1 = HighsModelStatus::kOptimal;
    let require_model_status2 = HighsModelStatus::kOptimal;
    let optimal_objective1 = -1.0;
    let optimal_objective2 = -3.0;

    let epsilon = 1e-6;
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-1.0, 1.0 - epsilon];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![-1.0 + epsilon, -1.0, 3.0];
    lp.row_upper_ = vec![inf, inf, inf];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0 + epsilon, -1.0, 1.0, -1.0, 1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    // LP is feasible on [1+alpha, alpha] with objective -1-epsilon*alpha so unbounded

    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    solve_status(highs, "off", "simplex", require_model_status0);
    let use_hipo_if_in_build = false;
    if use_hipo_if_in_build {
        highs.set_option_value("ipm_iteration_limit", 200);
        solve_status(highs, "off", "ipm", require_model_status0);
    } else {
        solve_status(highs, "off", "ipx", require_model_status0);
    }

    // Feasible on [1+alpha, alpha] with objective -1 so optimal, but with an open
    // set of optimal solutions
    lp.col_cost_ = vec![-1.0, 1.0];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);

    solve_obj(highs, "off", "simplex", require_model_status1, optimal_objective1);
    SpecialLps.report_solution(highs, dev_run);
    solve_obj(highs, "off", "ipm", require_model_status1, optimal_objective1);

    // Bounded feasible region with optimal solution [1+2/epsilon, 2/epsilon] and
    // objective value -3
    lp.col_cost_[1] = 1.0 - epsilon;
    lp.row_lower_[0] = -1.0 - epsilon;
    lp.a_matrix_.value_[0] = 1.0 - epsilon;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);

    solve_obj(highs, "off", "simplex", require_model_status2, optimal_objective2);
    SpecialLps.report_solution(highs, dev_run);
    solve_obj(highs, "off", "ipm", require_model_status2, optimal_objective2);
}

fn singular_starting_basis(highs: &mut Highs) {
    // How well HiGHS handles a singular initial basis
    let mut lp = HighsLp::default();
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective = -3.0;

    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-3.0, -2.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![inf, inf, inf];
    lp.row_lower_ = vec![-inf, -inf];
    lp.row_upper_ = vec![3.0, 2.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 2.0, 4.0, 1.0, 3.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    let (num_col, num_row) = (lp.num_col_, lp.num_row_);

    assert!(highs.pass_model(lp) == HighsStatus::kOk);

    if dev_run {
        assert!(highs.set_option_value("log_dev_level", kHighsLogDevLevelDetailed) == HighsStatus::kOk);
    }

    assert!(highs.set_option_value("highs_debug_level", 3) == HighsStatus::kOk);

    let mut basis = HighsBasis::default();
    basis.col_status.resize(num_col as usize, HighsBasisStatus::kLower);
    basis.row_status.resize(num_row as usize, HighsBasisStatus::kLower);
    basis.col_status[0] = HighsBasisStatus::kBasic;
    basis.col_status[1] = HighsBasisStatus::kBasic;
    basis.col_status[2] = HighsBasisStatus::kLower;
    basis.row_status[0] = HighsBasisStatus::kUpper;
    basis.row_status[1] = HighsBasisStatus::kUpper;
    basis.valid = true;

    assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);

    assert!(highs.run() == HighsStatus::kOk);

    assert!(highs.get_model_status() == require_model_status);

    if require_model_status == HighsModelStatus::kOptimal {
        assert!(SpecialLps.objective_ok(
            highs.get_info().objective_function_value,
            optimal_objective,
            dev_run
        ));
    }

    assert!(highs.reset_options() == HighsStatus::kOk);
    highs.set_option_value("output_flag", dev_run);

    SpecialLps.report_solution(highs, dev_run);

    Highs::reset_thread_scheduler(true);
}

fn unconstrained(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![4.0, 2.0];
    lp.col_upper_ = vec![inf, 3.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Unconstrained LPs are automatically solved directly
    assert!(highs.run() == HighsStatus::kOk);
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_objective_value() == 1.0);
    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(highs.get_model_status() == HighsModelStatus::kUnbounded);
    assert!(highs.change_col_cost(0, -1.0) == HighsStatus::kOk);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_objective_value() == -6.0);
    assert!(highs.change_col_bounds(0, 4.0, 1.0) == HighsStatus::kOk);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

fn small_value(highs: &mut Highs) {
    assert!(highs.add_col(0.0, 0.0, kHighsInf, 0, &[], &[]) == HighsStatus::kOk);
    let index: HighsInt = 0;
    let value = 1e-9;
    assert!(highs.add_row(-kHighsInf, 1.0, 1, &[index], &[value]) == HighsStatus::kWarning);
    assert!(highs.run() == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_distillation() {
    distillation(&mut new_highs());
}

#[test]
fn lp_272() {
    issue272(&mut new_highs());
}

#[test]
fn lp_280() {
    issue280(&mut new_highs());
}

#[test]
fn lp_282() {
    issue282(&mut new_highs());
}

#[test]
fn lp_285() {
    issue285(&mut new_highs());
}

#[test]
fn lp_295() {
    issue295(&mut new_highs());
}

#[test]
fn lp_306() {
    issue306(&mut new_highs());
}

#[test]
fn lp_316() {
    issue316(&mut new_highs());
}

#[test]
fn lp_425() {
    issue425(&mut new_highs());
}

#[test]
fn lp_669() {
    issue669(&mut new_highs());
}

#[test]
fn lp_galenet() {
    mps_galenet(&mut new_highs());
}

#[test]
fn lp_primal_dual_infeasible1() {
    primal_dual_infeasible1(&mut new_highs());
}

#[test]
fn lp_primal_dual_infeasible2() {
    primal_dual_infeasible2(&mut new_highs());
}

#[test]
fn lp_primal_dual_infeasible3() {
    primal_dual_infeasible3(&mut new_highs());
}

#[test]
fn lp_unbounded() {
    mps_unbounded(&mut new_highs());
}

#[test]
fn lp_gas11() {
    mps_gas11(&mut new_highs());
}

#[test]
fn lp_almost_not_unbounded() {
    almost_not_unbounded(&mut new_highs());
}

#[test]
fn lp_singular_starting_basis() {
    singular_starting_basis(&mut new_highs());
}

#[test]
fn lp_unconstrained() {
    unconstrained(&mut new_highs());
}

#[test]
fn lp_small_value() {
    small_value(&mut new_highs());
}
