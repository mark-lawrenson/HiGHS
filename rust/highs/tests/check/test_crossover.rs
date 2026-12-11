//! Port of `check/TestCrossover.cpp`.
// Off until the types these tests call are pushed: Highs and the HighsLp
// methods (api). Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]

use crate::instance;
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::{HighsBasis, HighsSolution};
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_model_utils::util_basis_status_to_string;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

const DEV_RUN: bool = false;
const INF: f64 = kHighsInf;

// No commas in test case name.
#[test]
fn test_crossover() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![INF, INF];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![4.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0];
    let df_lp = lp.clone();

    let mut highs = Highs::new();
    // From feasible non-vertex for feasible LP
    if DEV_RUN {
        println!("\nCrossover from feasible non-vertex for feasible LP");
    }
    run_crossover(&mut highs, &mut lp);

    if DEV_RUN {
        println!("\nCrossover from infeasible non-vertex for feasible LP");
    }
    lp = df_lp.clone();
    lp.col_lower_[0] = 4.0;
    run_crossover(&mut highs, &mut lp);

    if DEV_RUN {
        println!("\nCrossover from infeasible non-vertex for infeasible LP");
    }
    lp = df_lp.clone();
    lp.col_lower_ = vec![4.0, 2.0];
    run_crossover(&mut highs, &mut lp);

    if DEV_RUN {
        println!("\nCrossover from feasible non-vertex for unbounded LP");
    }
    lp = df_lp.clone();
    lp.row_lower_ = vec![4.0];
    lp.row_upper_ = vec![INF];
    run_crossover(&mut highs, &mut lp);
}

/// `test_crossover(Highs&, HighsLp&)` in the C++, renamed because Rust has no
/// overloading across a test and a helper of the same name.
fn run_crossover(highs: &mut Highs, lp: &mut HighsLp) {
    highs.clear();
    highs.set_option_value("output_flag", DEV_RUN);
    let return_status = highs.pass_model(lp.clone());
    assert!(return_status == HighsStatus::kOk);
    highs.run();
    let from_primal_value: Vec<f64> = vec![2.0, 1.0];
    let model_status = highs.get_model_status();
    let require_optimal_objective = highs.get_info().objective_function_value;

    highs.clear_solver();
    // Set solution to interior of optimal face
    let mut solution = HighsSolution::default();
    solution.col_value = from_primal_value;
    let basis = HighsBasis::default();
    report("Before crossover", lp, &solution, &basis);
    let return_status = highs.crossover(&solution);
    if model_status == HighsModelStatus::kOptimal {
        assert!(return_status == HighsStatus::kOk);
        assert!(highs.get_model_status() == model_status);
        assert!(require_optimal_objective == highs.get_info().objective_function_value);
    } else if model_status == HighsModelStatus::kInfeasible {
        // Crossover returns "imprecise" => HighsStatus::kWarning and
        // HighsModelStatus::kUnknown
        assert!(return_status == HighsStatus::kWarning);
        assert!(highs.get_model_status() == HighsModelStatus::kUnknown);
    } else if model_status == HighsModelStatus::kUnbounded {
        // Crossover returns "imprecise" => HighsStatus::kWarning and
        // HighsModelStatus::kUnknown
        assert!(return_status == HighsStatus::kWarning);
        assert!(highs.get_model_status() == HighsModelStatus::kUnknown);
    } else {
        unreachable!();
    }
    report("After crossover", lp, &solution, &basis);
    report("From Highs", lp, highs.get_solution(), highs.get_basis());

    Highs::reset_thread_scheduler(true);
}

fn report(message: &str, lp: &HighsLp, solution: &HighsSolution, basis: &HighsBasis) {
    if !DEV_RUN {
        return;
    }
    let mut objective = lp.offset_;
    println!("Solution: {}\n  Ix       Value   Status", message);
    for i_col in 0..lp.num_col_ as usize {
        let value = solution.col_value[i_col];
        let status =
            if basis.valid { util_basis_status_to_string(basis.col_status[i_col]).full_ } else { String::new() };
        objective += value * lp.col_cost_[i_col];
        println!("{:4} {:11.4}   {}", i_col, value, status);
    }
    println!(" Obj {:11.4}", objective);
}

/// The C++ adds kHipoString under `#ifdef HIPO`; the port asks hipo_available().
fn solvers() -> Vec<&'static str> {
    let mut solvers = vec![kPdlpString, kHiPdlpString, kIpxString];
    if hipo_available() {
        solvers.push(kHipoString);
    }
    solvers
}

#[test]
fn issue_3459() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    let mut objective_value: f64;
    let mut free_row0: HighsInt;
    let mut free_row1: HighsInt;

    for k in 0..2 {
        if k == 0 {
            let model_file = instance("3459.mps");
            h.read_model(&model_file);
            objective_value = 17.555148585;
            free_row0 = 10;
            free_row1 = 14;
        } else {
            // This LP has optimal solution
            //
            // Columns
            // Ix St  Lo  Up    Pr  Du  Name
            //  0 UB  20  30    30  -4  Tables
            //  1 LB   5   7     5   2  Seats
            //  2 BS  20  40    25   0  Sets_of_chairs
            //
            // Rows
            // Ix St  Lo  Up     Pr Du  Name
            //  0 BS  70  90  86.25  0  Assembly
            //  1 BS 100 120 116.25  0  Redundant
            //  2 UB 125 145 145    -6  Finishing
            //
            // So, in setting up for crossover there are boxed variables at
            // both lower and upper bounds, and boxed constraints testing the
            // addition of explicit slacks. Also, row 0 and row 1 can be made
            // free, so testing the handling of free rows - which are omitted
            // from IPX
            let mut lp = HighsLp::default();
            lp.sense_ = ObjSense::kMaximize;
            lp.num_col_ = 3;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![-10.0, -16.0, -24.0];
            lp.col_lower_ = vec![20.0, 5.0, 20.0];
            lp.col_upper_ = vec![30.0, 7.0, 40.0];
            lp.row_lower_ = vec![70.0, 100.0, 125.0];
            lp.row_upper_ = vec![90.0, 120.0, 145.0];
            lp.a_matrix_.start_ = vec![0, 3, 6, 9];
            lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
            lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.25, 2.25, 3.0, 2.0, 3.0, 4.0];
            lp.col_names_ = vec!["Tables".into(), "Seats".into(), "Sets_of_chairs".into()];
            lp.row_names_ = vec!["Assembly".into(), "Redundant".into(), "Finishing".into()];
            objective_value = -980.0;
            if lp.sense_ == ObjSense::kMaximize {
                for i_col in 0..lp.num_col_ as usize {
                    lp.col_cost_[i_col] *= -1.0;
                }
                objective_value *= -1.0;
            }
            h.pass_model(lp);
            free_row0 = 0;
            free_row1 = 1;
        }

        h.set_option_value(kPresolveString, kHighsOffString);
        h.set_option_value("run_crossover", kHighsOffString);

        let objective_error =
            |h: &Highs| (h.get_objective_value() - objective_value).abs() / (1.0 + objective_value.abs());

        let test_solvers = |h: &mut Highs, type_: &str| {
            for solver in solvers() {
                if DEV_RUN {
                    println!("====================\n{} ({})\n====================", solver, type_);
                }
                h.set_option_value(kSolverString, solver);
                let return_status = h.run();
                assert!(return_status == HighsStatus::kOk);
                assert!(h.get_model_status() == HighsModelStatus::kOptimal);
                assert!(objective_error(h) < 1e-6);
                let solution = h.get_solution().clone();
                let return_status = h.crossover(&solution);
                assert!(return_status == HighsStatus::kOk);
                assert!(h.get_model_status() == HighsModelStatus::kOptimal);
                assert!(objective_error(h) < 1e-6);
            }
        };

        test_solvers(&mut h, "original");

        // Now free two of the rows to test the ability to handle them in
        // Highs::crossover
        assert!(
            h.get_solution().row_dual[free_row0 as usize].abs() < h.get_options().dual_feasibility_tolerance
        );
        assert!(
            h.get_solution().row_dual[free_row1 as usize].abs() < h.get_options().dual_feasibility_tolerance
        );

        assert!(h.change_row_bounds(free_row0, -kHighsInf, kHighsInf) == HighsStatus::kOk);
        assert!(h.change_row_bounds(free_row1, -kHighsInf, kHighsInf) == HighsStatus::kOk);

        test_solvers(&mut h, "with free row");
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3710() {
    // Crossover from a user solution must not need the task scheduler
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![INF, INF];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![4.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0];

    let mut solution = HighsSolution::default();
    solution.col_value = vec![2.0, 1.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp) == HighsStatus::kOk);

    // Scheduler never initialised on this thread
    Highs::reset_thread_scheduler(true);
    assert!(h.crossover(&solution) == HighsStatus::kOk);
    assert!(h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value == 4.0);
}
