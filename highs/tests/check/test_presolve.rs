//! Port of `check/TestPresolve.cpp`.
use crate::special_lps::SpecialLps;
use highs::highs_api::highs::*;
use highs::io::highs_io::*;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_solution::*;
use highs::lp_data::highs_status::*;
use highs::presolve::h_presolve::*;
use highs::presolve::highs_postsolve_stack::*;
use highs::util::highs_int::*;

const dev_run: bool = false;

#[test]
fn dependent_equations_include_the_right_hand_side() {
    // The third left side is the sum of the first two. No pair is parallel.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1., 0., 0., 0.];
    lp.col_lower_ = vec![0.; 4];
    lp.col_upper_ = vec![6.; 4];
    lp.row_lower_ = vec![10., 25., 35.];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 12];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1., 1., 2., 1., 2., 3., 1., 3., 4., 1., 4., 5.];

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", false);
    assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);
    highs.set_option_value("presolve_rule_off", 1 << kPresolveRuleDependentEquations);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(highs.get_presolved_lp().num_row_, 3);
    highs.clear_solver();
    highs.set_option_value("presolve_rule_off", 0);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(highs.get_presolved_lp().num_row_, 2);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert!(highs.get_objective_value().abs() < 1e-8);
    assert_eq!(highs.get_solution().row_value, [10., 25., 35.]);
    assert!(highs.get_basis().valid);

    lp.row_lower_[2] = 36.;
    lp.row_upper_[2] = 36.;
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(highs.get_presolved_lp().num_row_, 3);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kInfeasible);
}

#[cfg(not(feature = "hipo"))]
fn solvers() -> Vec<&'static str> {
    vec![kHighsChooseString, kPdlpString, kHiPdlpString, kIpxString]
}
#[cfg(feature = "hipo")]
fn solvers() -> Vec<&'static str> {
    vec![kHighsChooseString, kPdlpString, kHiPdlpString, kIpxString, kHipoString]
}

fn test_all_lp_solvers_crossover_option(
    highs: &mut Highs,
    require_model_status: HighsModelStatus,
    run_crossover: &str,
    write_solution: bool,
) {
    for solver in solvers() {
        if dev_run {
            let text = format!("Running with solver = \"{solver}\" and run_crossover = \"{run_crossover}\"");
            highs_print_string_as_heading(&text);
        }
        highs.clear_solver();
        highs.set_option_value(kSolverString, solver);
        highs.set_option_value("run_crossover", run_crossover);
        let status = highs.run();
        assert_eq!(status, HighsStatus::kOk);
        assert_eq!(*highs.get_model_status(), require_model_status);
        if dev_run && write_solution {
            highs.write_solution("", 1);
        }
    }
}

fn test_all_lp_solvers_crossover_on(highs: &mut Highs, require_model_status: HighsModelStatus, write_solution: bool) {
    test_all_lp_solvers_crossover_option(highs, require_model_status, kHighsOnString, false);
}

fn test_all_lp_solvers_crossover_choose(highs: &mut Highs, require_model_status: HighsModelStatus, write_solution: bool) {
    test_all_lp_solvers_crossover_option(highs, require_model_status, kHighsChooseString, false);
}

fn has_basis_postsolve(solver: &str) -> bool {
    if solver == kPdlpString || solver == kHiPdlpString {
        return false;
    }
    true
}

fn double_equal(v0: f64, v1: f64) -> bool {
    (v0 - v1).abs() < 1e-8
}

#[test]
fn presolve_solve_postsolve_lp() {
    let model_file = crate::instance("25fv47.mps");
    presolve_solve_postsolve(&model_file, false);
}

#[test]
fn postsolve_no_basis() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("afiro.mps");
    highs.read_model(&model_file);
    highs.run();
    let objective_function_value = highs.get_info().objective_function_value;
    highs.clear_solver();
    highs.presolve();
    let mut presolved_lp = highs.get_presolved_lp().clone();
    let mut highs1 = Highs::default();
    highs1.set_option_value("output_flag", dev_run);
    if dev_run {
        println!("presolved_lp.integrality_.size() = {}", presolved_lp.integrality_.len());
    }
    presolved_lp.integrality_.clear();
    highs1.set_option_value("presolve", kHighsOffString);
    highs1.pass_model(presolved_lp.clone());
    highs1.run();
    let mut solution = highs1.get_solution().clone();
    for k in 0..2 {
        if dev_run {
            println!(
                "Calling highs.postsolve(solution) with solution.col_value.size() = {} solution.col_dual.size() = {}",
                solution.col_value.len(),
                solution.col_dual.len()
            );
        }
        let status = highs.postsolve(&solution);
        if k == 0 {
            // With dual values, optimality can be identified
            assert_eq!(status, HighsStatus::kOk);
            assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
        } else {
            // Without dual values, optimality can't be identified
            assert_eq!(status, HighsStatus::kWarning);
            assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnknown);
        }
        assert!(
            (highs.get_info().objective_function_value - objective_function_value).abs()
                <= 1e-8 * f64::max(1.0, objective_function_value.abs())
        );
        // Compare the primal solution for the reduced and original problem
        let postsolve_solution = highs.get_solution().clone();
        let original_col_indices = highs.get_presolve_orig_cols_index().to_vec();
        if dev_run {
            println!("Presolved model   Original model\nCol      Primal  Col      Primal");
        }
        for i_col in 0..presolved_lp.num_col_ as usize {
            let original_i_col = original_col_indices[i_col];
            // Skip columns added by presolve (e.g. FME objective reformulation)
            if original_i_col >= highs.get_num_col() {
                continue;
            }
            if dev_run {
                println!(
                    "{:3} {:11.5}  {:3} {:11.5}",
                    i_col, solution.col_value[i_col], original_i_col, postsolve_solution.col_value[original_i_col as usize]
                );
            }
            assert!(double_equal(solution.col_value[i_col], postsolve_solution.col_value[original_i_col as usize]));
        }
        solution.dual_valid = false;
        solution.col_dual.clear();
        solution.row_dual.clear();
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_solve_postsolve_mip() {
    let model_file = crate::instance("flugpl.mps");
    presolve_solve_postsolve(&model_file, false);
}

#[test]
fn presolve_solve_postsolve_relaxation() {
    let model_file = crate::instance("flugpl.mps");
    presolve_solve_postsolve(&model_file, true);
}

#[test]
fn presolve() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    // Make sure that an empty LP returns kNotReduced
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kNotReduced);

    let model_file = crate::instance("adlittle.mps");
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    assert!(!highs.get_presolved_model().is_empty());

    let model_file = crate::instance("gas11.mps");
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kUnboundedOrInfeasible);
    assert!(highs.get_presolved_model().is_empty());

    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    let special_lps = SpecialLps::default();

    special_lps.scip_lpi3_lp(&mut lp, &mut require_model_status);
    highs.pass_model(lp.clone());
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kInfeasible);
    assert_eq!(*highs.get_model_status(), require_model_status);
    assert!(highs.get_presolved_model().is_empty());

    special_lps.distillation_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
    // Have to set matrix dimensions to match presolved_model.lp_
    lp.set_matrix_dimensions();
    highs.pass_model(lp.clone());
    // Disable Fourier-Motzkin so this LP is not reduced
    highs.set_option_value("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert!(lp.equal_but_for_names(&highs.get_presolved_model().lp_));
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kNotReduced);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kNotset);
    assert!(!highs.get_presolved_model().is_empty());
    highs.set_option_value("presolve_rule_off", 0);

    special_lps.primal_dual_infeasible1_lp(&mut lp, &mut require_model_status);
    highs.pass_model(lp.clone());
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kInfeasible);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kInfeasible);
    assert!(highs.get_presolved_model().is_empty());
}

#[test]
fn empty_row() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-7.0, -6.0, -5.0];
    lp.col_lower_ = vec![-73.0, -83.0, -94.0];
    lp.col_upper_ = vec![62.0, 96.0, 62.0];
    lp.row_lower_ = vec![-19.0];
    lp.row_upper_ = vec![11.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 0];
    // LP has empty constraint matrix so doesn't need to be presolved,
    // and shouldn't be since this would cause vacuous null pointer
    // operation in util/HighsMatrixSlice.h (see #1531)
    highs.pass_model(lp.clone());
    highs.run();
    let solution = highs.get_solution();
    assert_eq!(solution.row_value.len() as HighsInt, lp.num_row_);
    let basis = highs.get_basis();
    assert_eq!(basis.row_status.len() as HighsInt, lp.num_row_);

    Highs::reset_thread_scheduler(true);
}

fn presolve_solve_postsolve(model_file: &str, solve_relaxation: bool) {
    let mut highs0 = Highs::default();
    let mut highs1 = Highs::default();
    highs0.set_option_value("output_flag", dev_run);
    highs1.set_option_value("output_flag", dev_run);
    highs0.read_model(model_file);
    highs0.set_option_value("solve_relaxation", solve_relaxation);
    let return_status = highs0.presolve();
    assert_eq!(return_status, HighsStatus::kOk);
    let model_presolve_status = *highs0.get_model_presolve_status();
    if model_presolve_status == HighsPresolveStatus::kTimeout {
        if dev_run {
            println!("Presolve timeout: return status = {}", return_status as i32);
        }
    }
    assert_ne!(model_presolve_status, HighsPresolveStatus::kUnboundedOrInfeasible);
    let lp = highs0.get_presolved_lp().clone();
    let use_mip_solver = lp.is_mip() && !solve_relaxation;
    for solver in solvers() {
        // This tests basis postsolve, so ensure that we skip solvers that
        // don't have crossover
        if !has_basis_postsolve(solver) {
            continue;
        }
        highs1.pass_model(lp.clone());
        highs1.set_option_value("solve_relaxation", solve_relaxation);
        highs1.set_option_value("presolve", kHighsOffString);
        if !use_mip_solver {
            highs1.set_option_value(kSolverString, solver);
        }
        highs1.run();
        assert_eq!(*highs1.get_model_status(), HighsModelStatus::kOptimal);
        let solution = highs1.get_solution().clone();
        let objective_value = highs1.get_info().objective_function_value;
        if use_mip_solver {
            let return_status = highs0.postsolve(&solution);
            assert_eq!(return_status, HighsStatus::kWarning);
            let model_status = *highs0.get_model_status();
            assert_eq!(model_status, HighsModelStatus::kUnknown);
            let dl_objective_value = (highs0.get_info().objective_function_value - objective_value).abs();
            assert!(dl_objective_value < 1e-9);
            assert_eq!(highs0.get_info().primal_solution_status, kSolutionStatusFeasible);
            let mut mip_feasibility_tolerance = 0.0;
            highs0.get_option_value("mip_feasibility_tolerance", &mut mip_feasibility_tolerance);
            assert!(highs0.get_info().max_integrality_violation <= mip_feasibility_tolerance);
            break;
        } else {
            let basis = highs1.get_basis().clone();
            assert!(basis.valid);
            let return_status = highs0.postsolve_with_basis(&solution, &basis);
            assert_eq!(return_status, HighsStatus::kOk);
            let model_status = *highs0.get_model_status();
            assert_eq!(model_status, HighsModelStatus::kOptimal);
            assert!(highs0.get_info().simplex_iteration_count <= 0);
        }
    }

    Highs::reset_thread_scheduler(true);
}

/// The LP of the small presolve tests: columns given by their starts after
/// the first (the C++ pushes them onto the initial start of 0).
fn small_lp(
    num_col: HighsInt,
    num_row: HighsInt,
    starts: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
    row_lower: &[f64],
    row_upper: &[f64],
    col_cost: &[f64],
) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = num_row;
    // NB Initial HighsLp::a_matrix has start_[0]=0;
    lp.a_matrix_.start_.extend_from_slice(starts);
    lp.a_matrix_.index_.extend_from_slice(index);
    lp.a_matrix_.value_.extend_from_slice(value);
    lp.col_lower_.extend_from_slice(col_lower);
    lp.col_upper_.extend_from_slice(col_upper);
    lp.row_lower_.extend_from_slice(row_lower);
    lp.row_upper_.extend_from_slice(row_upper);
    lp.col_cost_.extend_from_slice(col_cost);
    lp
}

fn run_small_lp(lp: HighsLp, run_twice: bool) -> HighsStatus {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let status = highs.pass_model(lp);
    assert_eq!(status, HighsStatus::kOk);

    if run_twice {
        highs.run();
    }
    let status = highs.run();

    Highs::reset_thread_scheduler(true);

    status
}

fn zero_cost_col_sing() -> HighsStatus {
    let lp = small_lp(2, 1, &[1, 2], &[0, 0], &[0.5, 0.5], &[0.0, 0.0], &[1.0, 1.0], &[0.1], &[0.9], &[0.0, 1.0]);
    run_small_lp(lp, false)
}

// handled by doubleton equality
fn col_sing_doubleton_equality() -> HighsStatus {
    let lp = small_lp(
        4,
        2,
        &[2, 3, 4, 5],
        &[0, 1, 0, 1, 1],
        &[0.5, 0.5, 1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0, 1.0],
        &[1.0, 0.0],
        &[1.0, 1.0],
        &[1.0, 2.0, 1.0, 1.0],
    );
    run_small_lp(lp, false)
}

fn col_sing_doubleton_inequality() -> HighsStatus {
    let lp = small_lp(
        4,
        2,
        &[2, 3, 4, 5],
        &[0, 1, 0, 1, 1],
        &[0.5, 0.5, 1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0, 1.0],
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[1.0, 2.0, 1.0, 1.0],
    );
    run_small_lp(lp, false)
}

// handled by doubleton equality
fn two_col_sing_doubleton_equality() -> HighsStatus {
    let lp = small_lp(2, 1, &[1, 2], &[0, 0], &[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[1.0], &[1.0], &[1.0, 2.0]);
    run_small_lp(lp, false)
}

// handled by special case.
fn two_col_sing_doubleton_inequality() -> HighsStatus {
    let lp = small_lp(2, 1, &[1, 2], &[0, 0], &[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[0.0], &[1.0], &[1.0, 2.0]);
    run_small_lp(lp, true)
}

#[test]
fn zero_cost() {
    let status = zero_cost_col_sing();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn col_sing_doubleton_eq() {
    let status = col_sing_doubleton_equality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn col_sing_doubleton_ineq() {
    let status = col_sing_doubleton_inequality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn two_col_sing_doubleton_eq() {
    let status = two_col_sing_doubleton_equality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn two_col_sing_doubleton_ineq() {
    let status = two_col_sing_doubleton_inequality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn presolve_issue_425() {
    // Infeasible LP
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.a_matrix_.start_.extend_from_slice(&[3, 5, 6, 7]);
    lp.a_matrix_.index_.extend_from_slice(&[0, 2, 3, 1, 3, 3, 3]);
    lp.a_matrix_.value_.extend_from_slice(&[1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0]);
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
    let b = vec![1.0, 2.0, 2.0, 4.0];
    lp.row_lower_ = b.clone();
    lp.row_upper_ = b;
    lp.col_cost_.extend_from_slice(&[1.0, 1.0, 1.0, 2.0]);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let status = highs.pass_model(lp);
    assert_eq!(status, HighsStatus::kOk);

    let status = highs.run();
    assert_eq!(status, HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn postsolve_reduced_to_empty() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    // Read MIP model "egout"
    let model_file = crate::instance("egout.mps");
    highs.read_model(&model_file);

    // Turn into LP
    let vars: Vec<HighsInt> = vec![1; highs.get_num_col() as usize];
    let integral = vec![HighsVarType::kContinuous; highs.get_num_col() as usize];
    highs.change_cols_integrality_by_mask(&vars, &integral);

    // Presolve
    let presolve_status = highs.presolve();
    assert_eq!(presolve_status, HighsStatus::kOk);

    // Presolve reduced the problem to empty
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReducedToEmpty);

    // Set up empty solution
    let mut hsol = HighsSolution::default();
    hsol.value_valid = true;
    hsol.dual_valid = true;

    // Postsolve solution
    let postsolve_status = highs.postsolve(&hsol);
    assert_eq!(postsolve_status, HighsStatus::kOk);

    // Postsolved solution should be feasible / optimal
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(highs.get_info().num_primal_infeasibilities, 0);
    assert_eq!(highs.get_info().num_dual_infeasibilities, 0);
}

#[test]
fn write_presolved_model() {
    let test_name = "write-presolved-model";
    let presolved_model_file = format!("{test_name}.mps");
    let model_file = crate::instance("afiro.mps");
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.read_model(&model_file), HighsStatus::kOk);
    highs.presolve();
    highs.write_presolved_model(&presolved_model_file);
    // Read and solve the presolved model using a new Highs instance
    let mut highs1 = Highs::default();
    highs1.set_option_value("output_flag", dev_run);
    highs1.read_model(&presolved_model_file);
    highs1.run();
    // Extract the optimal solution and basis
    let solution = highs1.get_solution().clone();
    let basis = highs1.get_basis().clone();
    // Perform postsolve using the optimal solution and basis for the
    // presolved model
    highs.postsolve_with_basis(&solution, &basis);
    // The solution should be optimal, so no solver is run, and
    // simplex_iteration_count is -1
    assert_eq!(highs.get_info().simplex_iteration_count, -1);
    let _ = std::fs::remove_file(&presolved_model_file);

    Highs::reset_thread_scheduler(true);
}

/// Read a model and presolve it, requiring the presolve status, as the issue
/// tests do.
fn presolve_model_file(name: &str, require: HighsPresolveStatus, reset: bool) {
    let model_file = crate::instance(name);
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), require);

    if reset {
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn presolve_issue_2095() {
    // Exposed a segfault in presolve
    presolve_model_file("issue-2095.mps", HighsPresolveStatus::kReduced, true);
}

#[test]
fn presolve_only_at_root() {
    let model_file = crate::instance("rgn.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    // Allow only presolve at root node
    highs.set_option_value("mip_root_presolve_only", true);
    highs.read_model(&model_file);
    assert_eq!(highs.run(), HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn lifting_for_probing() {
    let model_file = crate::instance("gesa2.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    // Enable lifting for probing
    highs.set_option_value("mip_lifting_for_probing", 1);
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
}

#[test]
fn presolve_issue_2388() {
    // Exposed incorrectly declaring infeasibility in MIP presolve
    presolve_model_file("issue-2388.lp", HighsPresolveStatus::kReducedToEmpty, false);
}

#[test]
fn presolve_issue_2402() {
    // Exposed incorrectly declaring optimal when infeasible due to bug
    // in MIP presolve
    presolve_model_file("issue-2402.mps", HighsPresolveStatus::kInfeasible, false);
}

#[test]
fn presolve_issue_2446() {
    // Exposed incorrectly declaring infeasibility in MIP presolve
    presolve_model_file("issue-2446.mps", HighsPresolveStatus::kReduced, false);
}

fn cancelling_duals(y: f64, d: f64) -> (Highs, HighsSolution) {
    use HighsStatus::kOk;
    // x is fixed by the row and upper bound. Their dual contributions cancel
    // exactly, but each overflows for d = 1e295. The minimum is at y = 0.
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.set_option_value("presolve", kHighsOffString), kOk);
    assert_eq!(h.add_var(0., 1e15), kOk);
    assert_eq!(h.add_var(0., kHighsInf), kOk);
    assert_eq!(h.change_col_cost(1, 1e-8), kOk);
    assert_eq!(h.add_row(1e15, kHighsInf, 1, &[0], &[1.]), kOk);
    let s = HighsSolution {
        value_valid: true,
        dual_valid: true,
        col_value: vec![1e15, y],
        row_value: vec![1e15],
        col_dual: vec![-d, 1e-8],
        row_dual: vec![d],
    };
    (h, s)
}

#[test]
fn postsolve_requires_a_finite_objective_gap() {
    use HighsModelStatus::{kOptimal, kUnknown};
    use HighsStatus::{kError, kOk, kWarning};
    for (y, d, expected) in [
        (1e10, 0., kUnknown),
        (1e10, 1e293, kUnknown),
        (1e10, 1e295, kUnknown),
        (0., 1e295, kUnknown),
        (0., 0., kOptimal),
    ] {
        let (mut h, s) = cancelling_duals(y, d);
        assert_eq!(h.presolve(), kOk);
        assert_eq!(h.postsolve(&s), if expected == kOptimal { kOk } else { kWarning });
        assert_eq!(*h.get_model_status(), expected);
        assert_eq!(h.get_solution(), &s);
        let mut dual = 1.;
        let mut gap = -1.;
        let gap_status = h.get_info_value("primal_dual_objective_error", &mut gap);
        if d == 1e295 {
            assert_eq!(gap_status, kWarning);
            assert_eq!(gap, kHighsInf);
            assert_eq!(h.get_dual_objective_value(&mut dual), kError);
            assert!(report_kkt_failures(h.get_lp(), h.get_options(), h.get_info(), ""));
        } else {
            assert_eq!(gap_status, kOk);
            assert_eq!(h.get_dual_objective_value(&mut dual), kOk);
            assert_eq!(dual, 0.);
            assert_eq!(gap, if y == 0. { 0. } else { 100. / 101. });
        }
    }

    let (mut h, mut s) = cancelling_duals(0., 0.);
    s.dual_valid = false;
    s.col_dual.clear();
    s.row_dual.clear();
    assert_eq!(h.presolve(), kOk);
    assert_eq!(h.postsolve(&s), kWarning);
    assert!(!h.get_solution().dual_valid);
    let mut gap = -1.;
    assert_eq!(h.get_info_value("primal_dual_objective_error", &mut gap), kOk);
    assert_eq!(gap, kHighsInf);
}

#[test]
fn nonfinite_gap_revokes_optimality() {
    use highs::lp_data::highs_solve::check_optimality;
    use HighsModelStatus::{kOptimal, kUnknown};
    use HighsStatus::{kOk, kWarning};
    let (mut h, mut s) = cancelling_duals(0., 1e295);
    assert_eq!(h.ensure_colwise(), kOk);
    // Postsolve with a basis re-solves the LP. Check the decision directly
    // so the solver cannot replace the supplied duals.
    let mut info = h.get_info().clone();
    for valid in [true, false] {
        let mut basis = h.get_basis().clone();
        basis.valid = valid;
        let mut status = kOptimal;
        lp_kkt_check(&mut status, &mut info, h.get_lp(), &s, &basis, h.get_options(), "");
        assert_eq!(status, kUnknown);
    }
    assert_eq!(h.pass_hessian_arrays(2, 1, HessianFormat::kTriangular as HighsInt,
        &[0, 0, 1], &[1], &[2.]), kOk);
    get_qp_kkt_failures(h.get_options(), h.get_model(), &s, &mut info);
    let mut status = kOptimal;
    assert_eq!(check_optimality("QP", h.get_options(), &info, &mut status), kWarning);
    assert_eq!(status, kUnknown);
    s.dual_valid = false;
    get_qp_kkt_failures(h.get_options(), h.get_model(), &s, &mut info);
    assert_eq!(info.primal_dual_objective_error, kHighsIllegalComplementarityViolation);
    assert_eq!(info.num_complementarity_violations, kHighsIllegalComplementarityCount);
    let mut status = kOptimal;
    assert_eq!(check_optimality("QP", h.get_options(), &info, &mut status), kOk);
    assert_eq!(status, kOptimal);
}

#[test]
fn presolve_solve_postsolve_no_col_dual() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("afiro.mps");
    highs.read_model(&model_file);
    highs.presolve();
    let presolved_lp = highs.get_presolved_lp().clone();
    let mut highs1 = Highs::default();
    highs1.set_option_value("output_flag", dev_run);
    highs1.set_option_value("presolve", kHighsOffString);
    highs1.pass_model(presolved_lp);
    highs1.run();
    let mut solution = highs1.get_solution().clone();

    // Perform postsolve using the optimal solution and basis for the
    // presolved model
    assert_eq!(highs.postsolve(&solution), HighsStatus::kOk);

    // If row duals are supplied, then column duals must also be suppplied
    solution.col_dual.clear();
    assert_eq!(highs.postsolve(&solution), HighsStatus::kError);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_egout_ac() {
    // Tests the case where, for this model when run_crossover is off,
    // sparsify is used to reduce the LP to empty. However, when
    // starting from an empty LP, basis postsolve is always used
    //
    // Since no longer reducing egout-ac.mps to empty, this test is of
    // no value
    let model_file = crate::instance("egout-ac.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    // Firstly check that pure presolve reduces the LP to empty
    assert_eq!(h.presolve(), HighsStatus::kOk);
    // Ensure that sparsify isn't called
    assert_eq!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call, 0);

    assert_eq!(h.get_presolved_lp().num_col_, 0);
    assert_eq!(h.get_presolved_lp().num_row_, 0);

    let mut solution = HighsSolution::default();
    let mut basis = HighsBasis::default();
    basis.useful = true;
    solution.value_valid = true;
    solution.dual_valid = true;
    // Check that postsolve with the empty solution and basis runs OK -
    // ie doesn't trigger assert due to sparsify having been used
    assert_eq!(h.postsolve_with_basis(&solution, &basis), HighsStatus::kOk);

    // Check that when using IPM with crossover presolve reduces the LP
    // to empty without using sparsify (since basis postsolve may have
    // been required) and postsolve is OK
    assert_eq!(h.set_option_value("solver", kIpmString), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call, 0);
    assert_eq!(h.get_run_data().presolved_model_num_col, 0);
    assert_eq!(h.get_run_data().presolved_model_num_row, 0);
    assert_eq!(h.get_run_data().presolved_model_num_nz, 0);

    // Check that pure presolve reduces the LP to empty without using
    // sparsify (since options settings are for IPM with crossover) and
    // basis postsolve may have been required
    assert_eq!(h.presolve(), HighsStatus::kOk);
    assert_eq!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call, 0);
    assert_eq!(h.get_run_data().presolved_model_num_col, 0);
    assert_eq!(h.get_run_data().presolved_model_num_row, 0);
    assert_eq!(h.get_run_data().presolved_model_num_nz, 0);

    assert_eq!(h.postsolve_with_basis(&solution, &basis), HighsStatus::kOk);
    assert_eq!(h.clear_solver(), HighsStatus::kOk);

    // Now, with crossover off, check that presolve uses sparsify and
    // postsolve is correct
    assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call > 0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_bound_tightening() {
    // MIP
    let model_file = crate::instance("gesa2.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);

    // complement variables to get code coverage
    let mut lp = highs.get_lp().clone();
    for v in lp.a_matrix_.value_.iter_mut() {
        *v = -*v;
    }
    for v in lp.col_cost_.iter_mut() {
        *v = -*v;
    }
    for v in lp.col_upper_.iter_mut() {
        *v = -*v;
    }
    for v in lp.col_lower_.iter_mut() {
        *v = -*v;
    }
    std::mem::swap(&mut lp.col_lower_, &mut lp.col_upper_);

    highs.pass_model(lp);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
}

#[test]
fn presolve_rule_off() {
    let model = "afiro";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.read_model(&model_file);
    h.set_option_value("log_dev_level", 1);
    h.set_option_value("presolve_rule_logging", true);
    let mut full_presolve_num_col: HighsInt = 0;
    let mut full_presolve_num_row: HighsInt = 0;
    // Run presolve with and without aggregator
    for k in 0..2 {
        h.presolve();
        if k == 0 {
            full_presolve_num_col = h.get_presolved_lp().num_col_;
            full_presolve_num_row = h.get_presolved_lp().num_row_;
            if dev_run {
                println!("Presolved {model} has num_col = {full_presolve_num_col}; num_row = {full_presolve_num_row}");
            }
            let presolve_log = h.get_presolve_log().clone();
            assert!(presolve_log.rule[kPresolveRuleAggregator as usize].col_removed > 0);
            let presolve_rule_off: HighsInt = 1 << kPresolveRuleAggregator;
            h.set_option_value("presolve_rule_off", presolve_rule_off);
        } else if k > 0 {
            let presolve_num_col = h.get_presolved_lp().num_col_;
            let presolve_num_row = h.get_presolved_lp().num_row_;
            assert!(presolve_num_col > full_presolve_num_col);
            assert!(presolve_num_row > full_presolve_num_row);
            if dev_run {
                println!("Presolved {model} has num_col = {presolve_num_col}; num_row = {presolve_num_row}");
            }
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_issue_2874() {
    // MIP triggered a crash
    presolve_model_file("issue-2874-3.mps", HighsPresolveStatus::kInfeasible, true);
}

#[test]
fn presolve_light() {
    let model_file = crate::instance("afiro.mps");
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    let mut presolved_num_col: HighsInt = 0;
    let mut presolved_num_row: HighsInt = 0;
    let mut presolved_num_nz: HighsInt = 0;
    for k in 0..2 {
        assert_eq!(highs.presolve(), HighsStatus::kOk);
        assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReduced);
        let presolved_lp = highs.get_presolved_lp();
        if k == 1 {
            assert!(presolved_lp.num_col_ > presolved_num_col);
            assert!(presolved_lp.num_row_ > presolved_num_row);
            assert!(presolved_lp.num_nz() > presolved_num_nz);
        }
        presolved_num_col = presolved_lp.num_col_;
        presolved_num_row = presolved_lp.num_row_;
        presolved_num_nz = presolved_lp.num_nz();

        if dev_run {
            println!(
                "{} presolved LP has {} columns; {} rows and {} nonzeros",
                if k == 0 { "Fully" } else { "Lightly" },
                presolved_num_col,
                presolved_num_row,
                presolved_num_nz
            );
        }
        highs.set_option_value("presolve_mode", kPresolveModeLight as HighsInt);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_initial_sweep_postsolve() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 1.0, 2.0];
    lp.col_lower_ = vec![1.0, 2.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![5.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = vec![3.0, 2.0, -1.0];
    highs.pass_model(lp);
    // Presolved to empty, so no simplex iterations if postsolve is correct
    highs.run();
    assert_eq!(highs.get_run_data().presolved_model_num_col, 0);
    assert_eq!(highs.get_run_data().presolved_model_num_row, 0);
    assert_eq!(highs.get_info().simplex_iteration_count, 0);
    if dev_run {
        highs.write_solution("", 1);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_initial_sweep() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 1.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![5.0];
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![3.0];
    let pass_model_status = HighsStatus::kOk;
    for k in 0..2 {
        if dev_run {
            println!("\nPass k = {k}\n==========");
        }
        assert_eq!(highs.pass_model(lp.clone()), pass_model_status);
        highs.run();
        assert_eq!(highs.get_run_data().presolved_model_num_col, 0);
        assert_eq!(highs.get_run_data().presolved_model_num_row, 0);
        if k == 0 {
            // Remove the empty column
            lp.num_col_ = 1;
            lp.col_cost_ = vec![-1.0];
            lp.col_lower_ = vec![1.0];
            lp.col_upper_ = vec![1.0];
            lp.a_matrix_.start_ = vec![0, 1];
        } else if k == 1 {
            assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
        }
        if dev_run {
            highs.write_solution("", 1);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_initial_sweep_all() {
    // Tests all cases in initial sweep
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("presolve_mode", kPresolveModeLight as HighsInt);
    if dev_run {
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 1.0, 1.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, 3.0, 1.0, 1.0, 1.0];
    lp.row_lower_ = vec![2.0, 8.0, 10.0, 13.0];
    lp.row_upper_ = vec![4.0, 9.0, 16.0, 26.0];
    lp.a_matrix_.start_ = vec![0, 1, 5, 6, 6, 10, 12, 13];
    lp.a_matrix_.index_ = vec![2, 0, 1, 2, 3, 0, 0, 1, 2, 3, 2, 3, 2];
    lp.a_matrix_.value_ = vec![6.0, 1.0, 4.0, 7.0, 11.0, 2.0, 3.0, 5.0, 8.0, 12.0, 9.0, 13.0, 10.0];
    // Cols 1 and 4 fixed at 1; col 3 empty (fixed at LB = 1) then
    //
    // Rows 0 and 3 singletons; row 1 empty
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);

    test_all_lp_solvers_crossover_choose(&mut highs, HighsModelStatus::kOptimal, false);
    if dev_run {
        highs.write_solution("", 1);
    }

    // Add a redundant row
    let index: Vec<HighsInt> = vec![0, 5, 6];
    let value = vec![1.0, 1.0, 1.0];
    highs.add_row(-kHighsInf, 4.0, 3, &index, &value);

    test_all_lp_solvers_crossover_choose(&mut highs, HighsModelStatus::kOptimal, false);
    if dev_run {
        highs.write_solution("", 1);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn bound_implied() {
    // MIP
    let model_file = crate::instance("bound_implied.mps");
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    highs.run();
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2962() {
    // Model that exposes the case where zeroCostSingleton in postsolve
    // requires the column to inherit the basic status of the row
    let model_file = crate::instance("p0548.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("solve_relaxation", true);
    h.set_option_value("presolve_rule_logging", true);

    h.read_model(&model_file);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn add_to_matrix() {
    // Build a simple LP: min x0 + x1 s.t. x0 + x1 >= 2, 0 <= x0,x1 <= 3
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.row_lower_ = vec![2.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    let mut options = HighsOptions::default();
    options.output_flag = dev_run;
    let mut postsolve_stack = HighsPostsolveStack::default();
    postsolve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);

    // HPresolve works on the model it is given, as the C++ does through a
    // reference: the test reads `lp` between the calls.
    let mut hpresolve = HPresolve::default();
    hpresolve.set_input(&mut lp, &options, 0, None);
    assert!(hpresolve.ok_setup_presolve_data_structures());

    // Add a single redundant row: x0 + x1 <= 10
    let indices: Vec<HighsInt> = vec![0, 1];
    let values = vec![1.0, 1.0];
    assert!(hpresolve.add_row_to_matrix(&mut postsolve_stack, -kHighsInf, 10.0, &indices, &values));
    assert_eq!(hpresolve.model().num_row_, 2);

    // Add multiple redundant rows: x0 <= 5, x1 <= 5
    let multi_indices: Vec<Vec<HighsInt>> = vec![vec![0], vec![1]];
    let multi_values: Vec<Vec<f64>> = vec![vec![1.0], vec![1.0]];
    let lower = vec![-kHighsInf, -kHighsInf];
    let upper = vec![5.0, 5.0];
    assert!(hpresolve.add_rows_to_matrix(&mut postsolve_stack, &lower, &upper, &multi_indices, &multi_values));
    assert_eq!(hpresolve.model().num_row_, 4);

    // Rebuild a_matrix_ from internal triplet structure
    hpresolve.shrink_problem(&mut postsolve_stack);
    drop(hpresolve);

    // Solve the augmented LP with presolve on and off to verify correctness
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve", "off");
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 2.0);

    h.set_option_value("presolve", "on");
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 2.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn max_lp_dual_postsolve() {
    let inf = kHighsInf;
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    // Start with blending problem
    let mut lp = HighsLp::default();
    lp.model_name_ = "blending".to_string();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![8.0, 10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![-inf, -inf];
    lp.row_upper_ = vec![120.0, 210.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![0.3, 0.7, 0.5, 0.5];
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 0.0;
    h.pass_model(lp.clone());

    assert_eq!(h.set_option_value("solver", kIpxString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);

    h.run();
    if dev_run {
        h.write_solution("", kSolutionStylePretty);
    }
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    let optimal_objective = h.get_objective_value();
    let solution = h.get_solution().clone();

    // Add a redundant constraint that's removed in presolve so that
    // postsolve must be performed
    let index: Vec<HighsInt> = vec![0, 1];
    let value = vec![1.0, 1.0];
    assert_eq!(h.add_row(-inf, 1000.0, 2, &index, &value), HighsStatus::kOk);
    h.clear_solver();

    h.run();
    if dev_run {
        h.write_solution("", kSolutionStylePretty);
    }
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    assert!(double_equal(optimal_objective, h.get_objective_value()));
    // Check that the dual values are unchanged for the original problem
    for i_col in 0..lp.num_col_ as usize {
        assert!(double_equal(solution.col_dual[i_col], h.get_solution().col_dual[i_col]));
    }
    for i_row in 0..lp.num_row_ as usize {
        assert!(double_equal(solution.row_dual[i_row], h.get_solution().row_dual[i_row]));
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3140() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![4.0, 0.0, 0.0, -3.0, -1.0, 4.0, -4.0, 1.0, -4.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![10.0, 9.0, 0.0, 8.0, 9.0, 6.0, 5.0, 7.0, 7.0];
    lp.row_lower_ = vec![8.0, -kHighsInf, -1.0, 1.0, -kHighsInf];
    lp.row_upper_ = vec![8.0, -3.0, -1.0, kHighsInf, 3.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 3, 3, 5, 7, 9, 11, 13, 15];
    lp.a_matrix_.index_ = vec![1, 2, 0, 0, 3, 3, 4, 0, 3, 2, 3, 2, 4, 0, 1];
    lp.a_matrix_.value_ = vec![-3.0, -2.0, 1.0, 2.0, 1.0, -3.0, 2.0, 1.0, -3.0, -1.0, 1.0, 1.0, 3.0, -3.0, -2.0];

    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    // No longer reduced to empty with dominated column rule off (#3342)
    //
    // HighsPresolveStatus::kReducedToEmpty);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_bound_relaxation_unbounded() {
    // LP: Primal infeasible or unbounded in presolve leads to solving
    // the original LP with primal simplex to determine infeasible or
    // unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, -5.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![0.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, -1.0, -1.0, 1.0, -1.0, 1.0];

    // The feasible ray x0 = x1 = t, x2 = 0 has objective -5*t.
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnbounded);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_light_no_crossover() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let filename = crate::instance("adlittle.mps");

    assert_eq!(h.read_model(&filename), HighsStatus::kOk);

    assert_eq!(h.set_option_value("presolve_mode", kPresolveModeLight as HighsInt), HighsStatus::kOk);
    assert_eq!(h.set_option_value("solve_relaxation", true), HighsStatus::kOk);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_non_stop_initial_sweep() {
    // Exposed error if initial sweep is interrupted
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -1.0, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, -1.0, kHighsInf];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    h.set_option_value("presolve_reduction_limit", 0);
    h.set_option_value(kSolverString, kIpxString);
    h.set_option_value("run_crossover", kHighsOffString);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_sparsify_primal_dual_postsolve() {
    // LP has an empty first row so, after its removal, the original
    // index of the other two rows is one less than their index in the
    // presolved problem when sparsify takes place. Before #3324, the
    // row indices used in equalityRowAdditions were in the presolved
    // space, rather than the original space, leading to an error in
    // dual postsolve because multiples of the wrong dual were added to
    // the dual of the equation used to sparsify
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, 1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![1, 2, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![8.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    lp.row_lower_ = vec![0.0, -kHighsInf, 0.0];
    lp.row_upper_ = vec![0.0, 0.0, 0.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    if dev_run {
        h.set_option_value("log_dev_level", 1);
        h.set_option_value("presolve_rule_logging", true);
    }
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    h.set_option_value(kSolverString, kIpxString);
    h.set_option_value("run_crossover", kHighsOffString);

    let status = h.run();
    if dev_run {
        h.write_solution("", 1);
    }
    assert_eq!(status, HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_duplicate_row_postsolve() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2.0, -1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 2.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve_rule_logging", true);
    h.set_option_value(kSolverString, kIpxString);

    lp.row_lower_ = vec![-kHighsInf, -4.0];
    lp.row_upper_ = vec![0.0, 0.0];
    for _bound_flip in 0..2 {
        lp.a_matrix_.value_ = vec![1.0, -4.0, -1.0, 4.0, 3.0, -12.0];
        for _lhs_flip in 0..2 {
            // Base model has parallel rows
            //
            // r0:         x -  y +  3z <= 0
            // r1: -4 <= -4x + 4y - 12z <= 0
            //
            // After x is fixed at 0 (dominated column) these parallel rows
            // are deduced to be the doubleton equation -y + 3z = 0, with r1
            // removed. See check/TestPresolve.cpp for the full account of
            // the DuplicateRow::undo cases this covers.
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            test_all_lp_solvers_crossover_on(&mut h, HighsModelStatus::kOptimal, false);
            test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);
            lp.a_matrix_.value_ = vec![-1.0, 4.0, 1.0, -4.0, -3.0, 12.0];
        }
        lp.row_lower_ = vec![0.0, 0.0];
        lp.row_upper_ = vec![kHighsInf, 4.0];
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_weakly_dominated_column_primal_dual_postsolve() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, -1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, 6.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = lp.col_cost_.clone();
    lp.row_lower_ = vec![6.0];
    lp.row_upper_ = vec![kHighsInf];
    // LP is min x-y-z; 6 <= x-y+z; x in [0, 1]; y >= 0; z in [0, 6]. See
    // check/TestPresolve.cpp for the reductions and their postsolve.

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    h.set_option_value("presolve_rule_logging", true);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_dual_fixing_primal_dual_postsolve() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, -8.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, 7.0, 9.0, 3.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 7, 8];
    lp.a_matrix_.index_ = vec![0, 2, 1, 2, 1, 0, 1, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0, -1.0, -2.0, -1.0, -1.0];
    lp.row_lower_ = vec![-kHighsInf, -5.0, 0.0];
    lp.row_upper_ = vec![8.0, -5.0, kHighsInf];
    // LP is min -8w +z; v-2z <=8; w-x-y-z = -5; 0 <= v-w; v free, w <= 7,
    // x in [0, 9], y <= 3, z in [0, 1]. See check/TestPresolve.cpp for the
    // reductions and their postsolve.

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    h.set_option_value("presolve_rule_logging", true);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_rules_off() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 1.0, 1.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, 3.0, 1.0, 1.0, 1.0];
    lp.row_lower_ = vec![2.0, 8.0, 10.0, 13.0, -kHighsInf];
    lp.row_upper_ = vec![4.0, 9.0, 16.0, 26.0, 4.0];
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0, 2, 6, 7, 7, 11, 14, 16];
    lp.a_matrix_.index_ = vec![2, 4, 0, 1, 2, 3, 0, 0, 1, 2, 3, 2, 3, 4, 2, 4];
    lp.a_matrix_.value_ = vec![6.0, 1.0, 1.0, 4.0, 7.0, 11.0, 2.0, 3.0, 5.0, 8.0, 12.0, 9.0, 13.0, 1.0, 10.0, 1.0];
    // Cols 1 and 4 fixed at 1; col 3 empty (fixed at LB = 1) then
    //
    // Rows 0 and 3 singletons; row 1 empty, row 4 redundant
    //
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    if dev_run {
        assert_eq!(h.set_option_value("log_dev_level", 1), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    }
    // Only allow initial sweep
    assert_eq!(h.set_option_value("presolve_reduction_limit", 0), HighsStatus::kOk);

    let mut presolve_rule_off: HighsInt = 0;
    // Loop six times, with all five reductions allowed, reducing to 0
    for k in 0..6 {
        assert_eq!(h.set_option_value("presolve_rule_off", presolve_rule_off), HighsStatus::kOk);

        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

        let run_data = h.get_run_data();
        if k == 0 {
            assert_eq!(run_data.presolved_model_num_row, 1);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 3);
            presolve_rule_off += 1 << kPresolveRuleRedundantRow;
        } else if k == 1 {
            assert_eq!(run_data.presolved_model_num_row, 2);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 6);
            presolve_rule_off += 1 << kPresolveRuleSingletonRow;
        } else if k == 2 {
            assert_eq!(run_data.presolved_model_num_row, 4);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 8);
            presolve_rule_off += 1 << kPresolveRuleEmptyRow;
        } else if k == 3 {
            assert_eq!(run_data.presolved_model_num_row, 5);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 8);
            presolve_rule_off += 1 << kPresolveRuleFixedCol;
        } else if k == 4 {
            assert_eq!(run_data.presolved_model_num_row, 5);
            assert_eq!(run_data.presolved_model_num_col, 6);
            assert_eq!(run_data.presolved_model_num_nz, 16);
            presolve_rule_off += 1 << kPresolveRuleEmptyCol;
        } else {
            assert_eq!(run_data.presolved_model_num_row, lp.num_row_);
            assert_eq!(run_data.presolved_model_num_col, lp.num_col_);
            assert_eq!(run_data.presolved_model_num_nz, lp.a_matrix_.num_nz());
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3342() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "issue-3342".to_string();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-6.0, 2.0, -1.0, 2.0];
    lp.col_lower_ = vec![-6.0, -4.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![2.0, kHighsInf, 2.0, 1.0];
    lp.row_lower_ = vec![3.0, -4.0];
    lp.row_upper_ = vec![kHighsInf, 0.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 5];
    lp.a_matrix_.index_ = vec![1, 0, 0, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 2.0, -2.0, -2.0];
    // LP is min -6w + 2x - y + 2z; 3 <= 2x + 2y - 2z; -4 <= w - 2z <= 0;
    // w in [-6, 2]; -4 <= x; y <= 2; z <= 1. See check/TestPresolve.cpp for
    // the reductions and the dual correction postsolve needs.
    let reduces_to_empty = true;

    let mut options = HighsOptions::default();
    options.solver = kIpmString.to_string();
    options.threads = 1;

    debug_primal_dual_presolve(&lp, reduces_to_empty, &mut options);
}

#[test]
fn issue_3359() {
    let model = "3359";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3391() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "issue-3391".to_string();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 1.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf; lp.num_col_ as usize];
    lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
    lp.row_lower_ = vec![-kHighsInf; lp.num_row_ as usize];
    lp.row_upper_ = vec![0.0; lp.num_row_ as usize];
    lp.a_matrix_.start_ = vec![0, 2, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, 1.0, -1.0, -2.0];
    // Second variable is free column singleton with cost 1 in the first
    // row, so dual for the column must be 1-mu = 0, where mu is the
    // dual for the first row. Hence mu = 1. However, the first row has
    // no lower bound, so cannot have a positive dual. Hence the problem
    // is dual infeasible. It is trivially unbounded since the second
    // variable can be arbitrarily negative
    //
    // IPM without crossover is used, since this switches off dual
    // fixing, which may well lead to correct presolve

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    h.set_option_value(kSolverString, kIpmString);
    h.set_option_value("run_crossover", kHighsOffString);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kUnbounded);

    Highs::reset_thread_scheduler(true);
}

fn debug_primal_dual_presolve(lp: &HighsLp, reduces_to_empty: bool, options: &mut HighsOptions) {
    let debugging = dev_run;
    let strict_test = true;
    let mut h = Highs::default();
    options.output_flag = debugging || dev_run;

    options.run_crossover = kHighsOffString.to_string();
    options.presolve = kHighsOnString.to_string();
    options.presolve_rule_logging = true;
    assert_eq!(h.pass_options(options), HighsStatus::kOk);

    if debugging {
        highs_print_string_as_heading("Without presolve");
    }

    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);

    assert_eq!(h.set_option_value(kSolverString, kSimplexString), HighsStatus::kOk);
    assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    if debugging {
        h.write_model("");
        h.write_solution("", 1);
    }

    if !reduces_to_empty {
        if debugging {
            highs_print_string_as_heading("Presolved LP");
        }

        assert_eq!(h.pass_options(options), HighsStatus::kOk);
        assert_eq!(h.set_option_value(kSolverString, kIpxString), HighsStatus::kOk);

        h.presolve();

        let presolved_lp = h.get_presolved_lp().clone();

        h.pass_model(presolved_lp);
        if debugging {
            h.write_model("");
        }

        assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);

        h.run();
        if debugging {
            h.write_solution("", 1);
        }
    }

    if debugging {
        highs_print_string_as_heading("Presolve no crossover");
    }

    h.pass_model(lp.clone());
    assert_eq!(h.pass_options(options), HighsStatus::kOk);

    if debugging {
        h.write_options("", true);
    }

    let status = h.run();
    let model_status = *h.get_model_status();

    if debugging {
        h.write_solution("", 1);
    }

    if strict_test {
        assert_eq!(model_status, HighsModelStatus::kOptimal);
        assert_eq!(status, HighsStatus::kOk);
    }

    if debugging {
        highs_print_string_as_heading("Presolve with crossover");
    }

    h.pass_model(lp.clone());
    assert_eq!(h.pass_options(options), HighsStatus::kOk);

    h.set_option_value("run_crossover", kHighsOnString);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    if debugging {
        h.write_solution("", 1);
    }

    if strict_test {
        assert_eq!(h.get_run_data().num_simplex_iterations_after_postsolve, 0);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn initial_sweep_empty_fixed_col() {
    // with the empty column rule switched off, the fixed column rule removes
    // the last column, which is fixed and empty, so that its matrix entries
    // start at the end of the matrix, which used to be accessed out of range
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 3.0];
    lp.col_lower_ = vec![0.0, 2.0];
    lp.col_upper_ = vec![10.0, 2.0];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("presolve_rule_off", 1 << kPresolveRuleEmptyCol), HighsStatus::kOk);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 7.0);
    assert_eq!(h.get_solution().col_value[1], 2.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dominated_cols_container_overflow() {
    // fixing a column while checking a row for dominated columns led to
    // storeRow being called on a modified row, shrinking the stored row
    // positions that were still being iterated over
    let model_file = crate::instance("dominated-cols-container-overflow.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 2.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn doubleton_equations_reinserted_row() {
    // model in issue 3557. with the rules for forcing rows and doubleton
    // equations switched off, removeDoubletonEquations calls rowPresolve on the
    // equation, which fixes a column and re-keys the equation in the set of
    // equations, so the iterator was incremented after its entry was erased
    //
    // min -8 x1 + 10 x2
    // s.t. 2 x0 - 5 x1 + 5 x2 = -16
    //      -1 <= x0 <= 2, 0 <= x1 <= 3, -1 <= x2 <= 0, x0, x1, x2 integer
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, -8.0, 10.0];
    lp.col_lower_ = vec![-1.0, 0.0, -1.0];
    lp.col_upper_ = vec![2.0, 3.0, 0.0];
    lp.row_lower_ = vec![-16.0];
    lp.row_upper_ = vec![-16.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = vec![2.0, -5.0, 5.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value(
        "presolve_rule_off",
        (1 << kPresolveRuleForcingRow) | (1 << kPresolveRuleDoubletonEquation),
    );
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, -34.0);

    Highs::reset_thread_scheduler(true);
}

/// `#ifdef HIPO` in the C++. With `logging` false, its comparisons of the
/// IPX and HiPO solutions only print, so what runs is the presolve, both
/// solves of the presolved LP, and the postsolve of each solution.
#[cfg(feature = "hipo")]
#[test]
fn hipo_ipx_pdlp_no_crossover() {
    let set_presolve_rule_off = || -> HighsInt { 0 };
    let model = "bandm";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    let logging = false;
    if !logging {
        h.set_option_value("output_flag", dev_run);
    }
    assert_eq!(h.set_option_value("log_dev_level", 1), HighsStatus::kOk);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    // Solver must be specified before calling pure presolve so that
    // rules are switched off appropriately
    assert_eq!(h.set_option_value(kSolverString, kIpmString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("run_crossover", kHighsChooseString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("presolve_rule_off", set_presolve_rule_off()), HighsStatus::kOk);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    h.presolve();
    let presolved_lp = h.get_presolved_lp().clone();

    let mut h1 = Highs::default();
    if !logging {
        h1.set_option_value("output_flag", dev_run);
    }
    h1.pass_model(presolved_lp);
    assert_eq!(h1.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);
    assert_eq!(h1.set_option_value("run_crossover", kHighsChooseString), HighsStatus::kOk);

    assert_eq!(h1.set_option_value(kSolverString, kIpxString), HighsStatus::kOk);
    assert_eq!(h1.run(), HighsStatus::kOk);
    let ipx_solution = h1.get_solution().clone();

    h1.clear_solver();
    assert_eq!(h1.set_option_value(kSolverString, kHipoString), HighsStatus::kOk);
    assert_eq!(h1.run(), HighsStatus::kOk);
    let hipo_solution = h1.get_solution().clone();

    h.postsolve(&ipx_solution);
    h.postsolve(&hipo_solution);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_mode() {
    let model_file = crate::instance("egout-ac.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    let presolve_modes = ["default", "initial sweep", "light", "full"];
    h.set_option_value("", dev_run);

    let mut initial_sweep_num_row: HighsInt = 0;
    let mut initial_sweep_num_col: HighsInt = 0;
    let mut initial_sweep_num_nz: HighsInt = 0;
    for i_mode in kPresolveModeMin..=kPresolveModeMax {
        if dev_run {
            let text = format!("Testing presolve mode {} ({})", i_mode, presolve_modes[i_mode as usize]);
            highs_print_string_as_heading(&text);
        }
        assert_eq!(h.set_option_value("presolve_mode", i_mode as HighsInt), HighsStatus::kOk);
        assert_eq!(h.presolve(), HighsStatus::kOk);
        let presolved_lp = h.get_presolved_lp();
        if dev_run {
            println!(
                "Presolved LP has {} rows, {} columns and {} nonzeros",
                presolved_lp.num_row_,
                presolved_lp.num_col_,
                presolved_lp.num_nz()
            );
        }
        if i_mode == kPresolveModeDefault || i_mode == kPresolveModeFull {
            assert_eq!(presolved_lp.num_row_, 0);
            assert_eq!(presolved_lp.num_col_, 0);
            assert_eq!(presolved_lp.num_nz(), 0);
        } else if i_mode == kPresolveModeInitialSweep {
            initial_sweep_num_row = presolved_lp.num_row_;
            initial_sweep_num_col = presolved_lp.num_col_;
            initial_sweep_num_nz = presolved_lp.num_nz();
        } else {
            assert!(initial_sweep_num_row > presolved_lp.num_row_);
            assert!(initial_sweep_num_col > presolved_lp.num_col_);
            assert!(initial_sweep_num_nz > presolved_lp.num_nz());
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3545() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 1.0, 3.0];
    lp.col_lower_ = vec![0.0, 0.0, 2.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 5.0];
    lp.row_lower_ = vec![1.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.5];
    lp.a_matrix_.start_ = vec![0, 2, 4, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
    let z = 2usize;
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);

    // Get the optimal objective value
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    let optimal_objective_value = h.get_objective_value();
    assert_eq!(h.clear_solver(), HighsStatus::kOk);

    assert_eq!(h.set_option_value("presolve_mode", kPresolveModeInitialSweep as HighsInt), HighsStatus::kOk);

    assert_eq!(h.presolve(), HighsStatus::kOk);
    // Presolve with just initial sweep fixes the empty column (z) at
    // its lower bound, so the presolved LP should have an offset of 6 =
    // cost(z)*lower(z)
    let presolved_lp = h.get_presolved_lp().clone();
    assert_eq!(presolved_lp.offset_, lp.col_cost_[z] * lp.col_lower_[z]);
    assert_eq!(h.pass_model(presolved_lp), HighsStatus::kOk);
    // The absence of the offset leads to an incorrect optimal objective
    // if the presolved LP is solved
    assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_objective_value(), optimal_objective_value);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3565() {
    let test_name = "issue-3565";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "min\n obj: -28 x - y - 2.8 z \nst\n r0: x + y + 0.1 z = 1\nbounds\n -inf <= x <= 1\n -1 <= y\n 1 <= z\nend\n",
    )
    .unwrap();
    // Problem is min -28x - y + 2.8 z; x + y + 0.1 z = 1; x <= 1, y >= -1,
    // z >= 1. See check/TestPresolve.cpp for the reductions and postsolve.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn stale_implied_col_bounds_after_relaxation() {
    // model from the discussion of #3618 in #3772, together with its variants
    // with the column s, the column x and the row r negated in all
    // combinations. presolve relaxes the bound of the column singleton s (lower
    // or upper bound, positive or negative coefficient), which makes the
    // implied lower or upper bound of x derived from r invalid
    //
    // min 2 s - x + 0.5 y + 0.1 w
    // r: 5 <= s + x + w <= 5 + 5e-8
    // q: x - y <= 1
    // 1 <= s <= 10, x <= 3, y >= 0, 1 <= w <= 1 + 5e-8
    let range = 5e-8;
    for sign_s in [1, -1] {
        for sign_x in [1, -1] {
            for sign_r in [1, -1] {
                let mut lp = HighsLp::default();
                lp.num_col_ = 4;
                lp.num_row_ = 2;
                lp.col_cost_ = vec![2.0 * sign_s as f64, -1.0 * sign_x as f64, 0.5, 0.1];
                lp.col_lower_ = vec![
                    if sign_s == 1 { 1.0 } else { -10.0 },
                    if sign_x == 1 { -kHighsInf } else { -3.0 },
                    0.0,
                    1.0,
                ];
                lp.col_upper_ = vec![
                    if sign_s == 1 { 10.0 } else { -1.0 },
                    if sign_x == 1 { 3.0 } else { kHighsInf },
                    kHighsInf,
                    1.0 + range,
                ];
                lp.row_lower_ = vec![if sign_r == 1 { 5.0 } else { -5.0 - range }, -kHighsInf];
                lp.row_upper_ = vec![if sign_r == 1 { 5.0 + range } else { -5.0 }, 1.0];
                lp.a_matrix_.format_ = MatrixFormat::kColwise;
                lp.a_matrix_.start_ = vec![0, 1, 3, 4, 5];
                lp.a_matrix_.index_ = vec![0, 0, 1, 1, 0];
                lp.a_matrix_.value_ =
                    vec![(sign_s * sign_r) as f64, (sign_x * sign_r) as f64, sign_x as f64, -1.0, sign_r as f64];

                // reference objective without presolve
                let mut h = Highs::default();
                h.set_option_value("output_flag", dev_run);
                assert_eq!(h.pass_model(lp), HighsStatus::kOk);
                h.set_option_value("presolve", kHighsOffString);
                assert_eq!(h.run(), HighsStatus::kOk);
                assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
                let objective = h.get_info().objective_function_value;

                h.clear_solver();
                h.set_option_value("presolve", kHighsOnString);
                assert_eq!(h.run(), HighsStatus::kOk);
                assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
                assert!((h.get_info().objective_function_value - objective).abs() <= 1e-6);

                Highs::reset_thread_scheduler(true);
            }
        }
    }
}

#[test]
fn fix_presolve_sense() {
    let test_name = "fix-presolve-sense";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "max\n 10 table + 25 chairs\nst\n assembly: table + 2 chairs <= 80\n finishing: table + 4 chairs <= 120\nend\n",
    )
    .unwrap();
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    assert_eq!(h.presolve(), HighsStatus::kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kNotReduced);
    assert_eq!(h.get_presolved_lp().sense_, h.get_lp().sense_);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn col_stuffing_walks_the_row_in_pre_order() {
    // A sub-MIP of noswot. Column stuffing fixes one of x52 and x56, which have
    // the same bounds, cost and entries. C++ walks the row in pre-order and
    // keeps x52; an in-order walk sorts the tie the other way and keeps x56.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("threads", 1);
    assert_eq!(h.read_model(&crate::instance("noswot-submip.mps")), HighsStatus::kOk);
    assert_eq!(h.presolve(), HighsStatus::kOk);
    let kept = "x5 x7 x12 x22 x27 x37 x42 x47 x52 x54 x59 x60 x64 x70 x73 x74 x84 x93 x94 \
                x102 x105 x107 x110 x112 x117 x122";
    assert_eq!(h.get_presolved_lp().col_names_.join(" "), kept);

    Highs::reset_thread_scheduler(true);
}
