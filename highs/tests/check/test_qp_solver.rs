//! Port of `check/TestQpSolver.cpp`.
// Every test here panics in a todo!() until the code it calls is ported.
//
// The C++ holds references to highs.getInfo() and highs.getSolution() across
// runs; here they are read again after each run.
use highs::highs_api::highs::*;
use highs::io::highs_io::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::h_struct::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::*;
use highs::model::highs_hessian::*;
use highs::model::highs_model::*;
use highs::util::highs_int::*;
use highs::util::highs_random::*;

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

fn unbounded_status(solver: &str) -> HighsModelStatus {
    if solver == kQpAsmString { HighsModelStatus::kUnbounded } else { HighsModelStatus::kUnboundedOrInfeasible }
}

fn ok_value_difference(v_test: f64, v_true: f64) -> bool {
    let difference = (v_test - v_true).abs() / f64::max(1.0, v_true.abs());
    difference < double_equal_tolerance
}

fn test_primal_dual_objective(h: &mut Highs, required_objective_function_value: f64) {
    let info = h.get_info().clone();
    let objective_function_value = info.objective_function_value;
    let solution = h.get_solution().clone();
    let alt_objective_function_value = h.get_model().objective_value(&solution.col_value);
    let mut dual_objective_function_value = 0.0;
    assert_eq!(h.get_dual_objective_value(&mut dual_objective_function_value), HighsStatus::kOk);
    let alt_objective_function_value_error = (objective_function_value - alt_objective_function_value).abs();
    if dev_run {
        println!(
            "(Primal, Alt, Dual) objective = ({:17.10e}, {:17.10e}, {:17.10e}) alt error = {:17.10e}; P-D error = {:17.10e}",
            objective_function_value,
            alt_objective_function_value,
            dual_objective_function_value,
            alt_objective_function_value_error,
            info.primal_dual_objective_error
        );
    }
    assert!(ok_value_difference(objective_function_value, required_objective_function_value));
    assert!(ok_value_difference(dual_objective_function_value, required_objective_function_value));
    assert!(ok_value_difference(alt_objective_function_value, required_objective_function_value));
    let mut optimality_tolerance = 0.0;
    h.get_option_value("optimality_tolerance", &mut optimality_tolerance);
    assert!(info.primal_dual_objective_error.abs() < optimality_tolerance);
}

fn write_file(name: &str, text: &str) {
    std::fs::write(name, text).unwrap();
}

#[test]
fn qp_unbounded() {
    let test_name = "qp-unbounded";
    let model_file = format!("{test_name}.lp");
    write_file(&model_file, "Maximize\nobj: x2 + [ - x1^2 ]/2\nBounds\n 0 <= x1 <= 40\nEnd\n");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    for k in 0..2 {
        for solver in solvers() {
            h.set_option_value("solver", solver);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), unbounded_status(solver));
            // Test the oracle Hessian
            h.set_option_value("test_qp_oracle", true);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), unbounded_status(solver));
            h.set_option_value("test_qp_oracle", false);
        }
        // Now flip the cost and bounds of x2 (which has index 0 since it
        // appears first in LP file objective) for code coverage
        let cost = -h.get_lp().col_cost_[0];
        assert_eq!(h.change_col_cost(0, cost), HighsStatus::kOk);
        let (lower, upper) = (-h.get_lp().col_upper_[0], -h.get_lp().col_lower_[0]);
        assert_eq!(h.change_col_bounds(0, lower, upper), HighsStatus::kOk);
        h.clear_solver();
    }

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn qp_infeasible() {
    let test_name = "qp-infeasible";
    let model_file = format!("{test_name}.lp");
    write_file(
        &model_file,
        "Maximize\n obj: x2 + [ - x1^2 ]/2\ns.t.\n x1 + x2 >= 42\nBounds\n 0 <= x1 <= 10\n 0 <= x2 <= 10\nEnd\n",
    );

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    for solver in solvers() {
        h.set_option_value("solver", solver);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kInfeasible);
    }

    let _ = std::fs::remove_file(&model_file);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn qpsolver() {
    let test_name = "qpsolver";
    let mut required_objective_function_value;
    let mut required_x0;
    let mut required_x1;
    let mut required_x2;
    let mut filename;

    let required_col_dual0 = 0.0;
    let required_col_dual1 = 0.0;
    let required_row_dual0 = 0.8;
    let required_row_dual1 = 0.0;

    // At the optimal solution g-Qx = [0.8, -1.6] with only constraint 0
    // active. It has normal [1, -2], so dual of 0.8 is correct

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    for solver in solvers() {
        highs.set_option_value("solver", solver);

        filename = crate::instance("qptestnw.lp");
        required_objective_function_value = -6.45;
        required_x0 = 1.4;
        required_x1 = 1.7;

        let mut return_status = highs.read_model(&filename);
        assert_eq!(return_status, HighsStatus::kOk);

        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let solution = highs.get_solution();
        assert!((solution.col_value[0] - required_x0).abs() < double_equal_tolerance);
        assert!((solution.col_value[1] - required_x1).abs() < double_equal_tolerance);

        assert!((solution.col_dual[0] - required_col_dual0).abs() < double_equal_tolerance);
        assert!((solution.col_dual[1] - required_col_dual1).abs() < double_equal_tolerance);
        assert!((solution.row_dual[0] - required_row_dual0).abs() < double_equal_tolerance);
        assert!((solution.row_dual[1] - required_row_dual1).abs() < double_equal_tolerance);
        assert!((solution.row_dual[1] - required_row_dual1).abs() < double_equal_tolerance);

        if dev_run {
            highs.write_solution("", 1);
        }

        // Check with qjh.mps
        filename = crate::instance("qjh.mps");
        required_objective_function_value = -5.25;
        required_x0 = 0.5;
        required_x1 = 5.0;
        required_x2 = 1.5;

        return_status = highs.read_model(&filename);
        assert_eq!(return_status, HighsStatus::kOk);

        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        if dev_run {
            println!("Objective = {}", highs.get_info().objective_function_value);
        }

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let solution = highs.get_solution();
        assert!((solution.col_value[0] - required_x0).abs() < double_equal_tolerance);
        assert!((solution.col_value[1] - required_x1).abs() < double_equal_tolerance);
        assert!((solution.col_value[2] - required_x2).abs() < double_equal_tolerance);
        assert_eq!(return_status, HighsStatus::kOk);

        // Test writeModel by writing out qjh.mps...
        filename = format!("{test_name}.mps");
        highs.write_model(&filename);

        // ... and reading it in again
        return_status = highs.read_model(&filename);
        assert_eq!(return_status, HighsStatus::kOk);

        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        if dev_run {
            println!("Objective = {}", highs.get_info().objective_function_value);
        }

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let solution = highs.get_solution();
        assert!((solution.col_value[0] - required_x0).abs() < double_equal_tolerance);
        assert!((solution.col_value[1] - required_x1).abs() < double_equal_tolerance);
        assert!((solution.col_value[2] - required_x2).abs() < double_equal_tolerance);
        let _ = std::fs::remove_file(&filename);

        // Test that attempting to solve MIQP yields error
        highs.set_option_value("solve_relaxation", false);
        let num_col = highs.get_num_col();
        let integrality = vec![HighsVarType::kInteger; num_col as usize];
        assert_eq!(highs.change_cols_integrality_by_range(0, num_col - 1, &integrality), HighsStatus::kOk);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kError);

        // Test that attempting to solve MIQP relaxation is OK
        highs.set_option_value("solve_relaxation", true);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_qod() {
    let mut return_status;
    let mut model_status;
    let mut required_objective_function_value;
    let mut required_x0;
    let mut required_x1;

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    for solver in solvers() {
        let mut local_model = HighsModel::default();

        // Oscar's edge case
        //
        // min 1/4 + x^2 + x = 1/4 + x(x + 1)
        //
        // x* = -1/2; f* = 0

        {
            let lp = &mut local_model.lp_;
            lp.model_name_ = "qod".to_string();
            lp.num_col_ = 1;
            lp.num_row_ = 0;
            lp.col_cost_ = vec![1.0];
            lp.col_lower_ = vec![-inf];
            lp.col_upper_ = vec![inf];
            lp.sense_ = ObjSense::kMinimize;
            lp.offset_ = 0.25;
        }
        let num_col = local_model.lp_.num_col_;
        {
            let hessian = &mut local_model.hessian_;
            hessian.dim_ = num_col;
            hessian.start_ = vec![0, 1];
            hessian.index_ = vec![0];
            hessian.value_ = vec![2.0];
        }

        return_status = highs.pass_model(local_model.clone());
        assert_eq!(return_status, HighsStatus::kOk);
        if dev_run {
            highs.write_model("");
        }
        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

        highs.set_option_value("solver", solver);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        if dev_run {
            println!(
                "\nOne variable unconstrained QP: objective = {}; solution:",
                highs.get_info().objective_function_value
            );
            highs.write_solution("", kSolutionStylePretty);
        }

        required_objective_function_value = 0.0;
        required_x0 = -0.5;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        assert!((highs.get_solution().col_value[0] - required_x0).abs() < double_equal_tolerance);

        // Add a variable x1 with objective x1^2 - x1
        //
        // Add the variable
        highs.add_col(-1.0, -inf, inf, 0, &[], &[]);
        if dev_run {
            highs.write_model("");
        }

        // Can solve the model before the Hessian has been replaced
        if dev_run {
            println!("\nTwo variable unconstrained QP with semi-definite Hessian - is unbounded");
        }
        // Reinstate the QP regularization since the Hessian is only semi-definite
        assert_eq!(
            highs.set_option_value("qp_regularization_value", kHessianRegularizationValue),
            HighsStatus::kOk
        );
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        model_status = *highs.get_model_status();
        assert_eq!(model_status, unbounded_status(solver));

        // Pass the new Hessian
        let hessian = &mut local_model.hessian_;
        hessian.dim_ = 2;
        hessian.start_ = vec![0, 1, 2];
        hessian.index_ = vec![0, 1];
        hessian.value_ = vec![2.0, 2.0];
        return_status = highs.pass_hessian(hessian.clone());
        assert_eq!(return_status, HighsStatus::kOk);

        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        if dev_run {
            println!(
                "Two variable unconstrained QP: objective = {}; solution:",
                highs.get_info().objective_function_value
            );
            highs.write_solution("", kSolutionStylePretty);
        }

        required_objective_function_value = -0.25;
        required_x1 = 0.5;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        assert!((highs.get_solution().col_value[0] - required_x0).abs() < double_equal_tolerance);
        assert!((highs.get_solution().col_value[1] - required_x1).abs() < double_equal_tolerance);

        // Illustrate methods for getting and changing the offset by getting
        // the current offset, shifting it by the current objective and
        // checking that the objective value is changed accordingly

        let mut offset = 0.0;
        return_status = highs.get_objective_offset(&mut offset);
        assert_eq!(return_status, HighsStatus::kOk);
        let dl_offset = -highs.get_info().objective_function_value;
        offset += dl_offset;
        return_status = highs.change_objective_offset(offset);
        required_objective_function_value += dl_offset;
        assert!(
            (highs.get_info().objective_function_value - required_objective_function_value).abs()
                < double_equal_tolerance
        );

        // Add the constraint 0.5 <= x0 + x1
        let lp = &mut local_model.lp_;
        lp.a_matrix_.index_ = vec![0, 1];
        lp.a_matrix_.value_ = vec![1.0, 1.0];
        highs.add_row(0.5, inf, 2, &lp.a_matrix_.index_, &lp.a_matrix_.value_);
        if dev_run {
            highs.write_model("");
        }
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        if dev_run {
            println!(
                "Two variable constrained QP: objective = {}; solution:",
                highs.get_info().objective_function_value
            );
            highs.write_solution("", kSolutionStylePretty);
        }

        required_objective_function_value = 0.125;
        required_x0 = -0.25;
        required_x1 = 0.75;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        assert!((highs.get_solution().col_value[0] - required_x0).abs() < double_equal_tolerance);
        assert!((highs.get_solution().col_value[1] - required_x1).abs() < double_equal_tolerance);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_qjh() {
    // Test passing/reading and solving the problem qjh
    //
    // minimize -x_2 - 3x_3 + (1/2)(2x_1^2 - 2x_1x_3 + 0.2x_2^2 + 2x_3^2)
    //
    // subject to x_1 + x_3 <= 2; x>=0
    let mut return_status;
    let mut model_status;
    let mut required_objective_function_value;

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    for solver in solvers() {
        let mut local_model = HighsModel::default();
        // Start with an unconstrained QP
        {
            let lp = &mut local_model.lp_;
            lp.model_name_ = "qjh".to_string();
            lp.num_col_ = 3;
            lp.num_row_ = 0;
            lp.col_cost_ = vec![0.0, -1.0, -3.0];
            lp.col_lower_ = vec![-inf, -inf, -inf];
            lp.col_upper_ = vec![inf, inf, inf];
            lp.sense_ = ObjSense::kMinimize;
            lp.offset_ = 0.0;
        }
        let num_col = local_model.lp_.num_col_;
        {
            let hessian = &mut local_model.hessian_;
            hessian.dim_ = num_col;

            //  hessian.format_ = HessianFormat::kSquare;
            //  hessian.start_ = {0, 2, 3, 5};
            //  hessian.index_ = {0, 2, 1, 0, 2};
            //  hessian.value_ = {2.0, -1.0, 0.2, -1.0, 2.0};

            hessian.format_ = HessianFormat::kTriangular;
            hessian.start_ = vec![0, 2, 3, 4];
            hessian.index_ = vec![0, 2, 1, 2];
            hessian.value_ = vec![2.0, -1.0, 0.2, 2.0];
        }

        highs.set_option_value("solver", solver);
        return_status = highs.pass_model(local_model.clone());
        assert_eq!(return_status, HighsStatus::kOk);
        if dev_run {
            highs.write_model("");
        }
        // Test the logging and error return from highs.presolve()
        assert_eq!(highs.presolve(), HighsStatus::kError);
        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        required_objective_function_value = -5.50;
        test_primal_dual_objective(&mut highs, required_objective_function_value);

        if dev_run {
            println!("Objective = {}", highs.get_info().objective_function_value);
        }
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        // Now with a constraint
        {
            let lp = &mut local_model.lp_;
            lp.num_row_ = 1;
            lp.col_lower_ = vec![0.0, 0.0, 0.0];
            lp.row_lower_ = vec![-inf];
            lp.row_upper_ = vec![2.0];
            lp.a_matrix_.start_ = vec![0, 1, 1, 2];
            lp.a_matrix_.index_ = vec![0, 0];
            lp.a_matrix_.value_ = vec![1.0, 1.0];
            lp.a_matrix_.format_ = MatrixFormat::kColwise;
        }
        return_status = highs.pass_model(local_model.clone());
        assert_eq!(return_status, HighsStatus::kOk);
        if dev_run {
            highs.write_model("");
        }
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        required_objective_function_value = -5.25;
        test_primal_dual_objective(&mut highs, required_objective_function_value);

        if dev_run {
            println!("Objective = {}", highs.get_info().objective_function_value);
        }
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        // Make the problem infeasible
        return_status = highs.change_col_bounds(0, 3.0, inf);
        assert_eq!(return_status, HighsStatus::kOk);
        return_status = highs.change_col_bounds(2, 3.0, inf);
        assert_eq!(return_status, HighsStatus::kOk);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }
        model_status = *highs.get_model_status();
        if dev_run {
            println!("Infeasible QP status: {}", highs.model_status_to_string(model_status));
        }
        assert_eq!(model_status, HighsModelStatus::kInfeasible);

        return_status = highs.clear_model();

        let mut filename;
        for test_k in 0..4 {
            if test_k == 0 {
                filename = crate::instance("qjh.mps");
            } else if test_k == 1 {
                filename = crate::instance("qjh_quadobj.mps");
            } else if test_k == 2 {
                filename = crate::instance("qjh_qmatrix.mps");
            } else {
                // This instance has both quadobj and qmatrix sections, and
                // both correspond to identical Hessians. They are added so
                // objective changes
                filename = crate::instance("qjh_quadobj_qmatrix.mps");
                required_objective_function_value = -2.75;
            }

            return_status = highs.read_model(&filename);
            assert_eq!(return_status, HighsStatus::kOk);
            return_status = highs.run();
            assert_eq!(return_status, HighsStatus::kOk);

            test_primal_dual_objective(&mut highs, required_objective_function_value);

            return_status = highs.clear_model();
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_min_negative_definite() {
    let mut model = HighsModel::default();
    model.lp_.model_name_ = "min-negative-definite".to_string();
    model.lp_.num_col_ = 1;
    model.lp_.num_row_ = 0;
    model.lp_.col_cost_ = vec![0.0];
    model.lp_.col_lower_ = vec![0.0];
    model.lp_.col_upper_ = vec![inf];
    model.hessian_.dim_ = model.lp_.num_col_;
    model.hessian_.start_ = vec![0, 1];
    model.hessian_.index_ = vec![0];
    model.hessian_.value_ = vec![-0.5];
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    // Should load OK
    assert_eq!(highs.pass_model(model.clone()), HighsStatus::kOk);

    for solver in solvers() {
        if dev_run {
            println!("Testing solver {}", solver);
        }
        // Run should fail since objective is non-convex
        if dev_run {
            println!("test-min-negative-definite for solver {}", solver);
        }
        assert_eq!(highs.run(), HighsStatus::kError);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_max_negative_definite() {
    let mut lp = HighsLp::default();
    let mut hessian = HighsHessian::default();
    // Construct a QP with negative definite Hessian
    let col_lower = 0.0;
    let col_upper = inf; // 10.0;

    lp.model_name_ = "max-negative-definite".to_string();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.offset_ = -1.0;
    lp.col_cost_ = vec![1.0, 1.0, 2.0];
    lp.col_lower_ = vec![col_lower, col_lower, col_lower];
    lp.col_upper_ = vec![col_upper, col_upper, col_upper];
    lp.row_lower_ = vec![4.0];
    lp.row_upper_ = vec![inf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0];
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);
    hessian.dim_ = lp.num_col_;
    hessian.start_ = vec![0, 2, 3, 4];
    hessian.index_ = vec![0, 2, 1, 2];
    hessian.value_ = vec![-2.0, -1.0, -1.0, -1.0];
    if dev_run {
        println!("\nNegative definite Hessian");
        hessian.print("");
    }
    // Should load OK
    assert_eq!(highs.pass_hessian(hessian.clone()), HighsStatus::kOk);
    // Make the problem a maximization
    assert_eq!(highs.change_objective_sense(ObjSense::kMaximize), HighsStatus::kOk);
    // Zero the QP regularization so "true" solution is obtained
    assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

    for solver in solvers() {
        highs.set_option_value("solver", solver);
        assert_eq!(highs.run(), HighsStatus::kOk);
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        let required_objective_function_value = 1.25;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let solution = highs.get_solution();
        assert!((solution.col_value[0] - 0.0).abs() < double_equal_tolerance);
        assert!((solution.col_value[1] - 1.5).abs() < double_equal_tolerance);
        assert!((solution.col_value[2] - 2.5).abs() < double_equal_tolerance);
        assert!((solution.col_dual[0] + 1.0).abs() < double_equal_tolerance);
        assert!((solution.row_dual[0] + 0.5).abs() < double_equal_tolerance);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_semi_definite0() {
    let mut return_status;

    let mut local_model = HighsModel::default();
    // Construct a QP with positive semi-definite Hessian
    let col_lower = 0.0;
    let col_upper = inf; // 10.0;

    {
        let lp = &mut local_model.lp_;
        lp.model_name_ = "semi-definite".to_string();
        lp.num_col_ = 3;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![1.0, 1.0, 2.0];
        lp.col_lower_ = vec![col_lower, col_lower, col_lower];
        lp.col_upper_ = vec![col_upper, col_upper, col_upper];
        lp.row_lower_ = vec![2.0];
        lp.row_upper_ = vec![inf];
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = vec![0, 1, 2, 3];
        lp.a_matrix_.index_ = vec![0, 0, 0];
        lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0];
    }
    let hessian = &mut local_model.hessian_;
    hessian.dim_ = 3;
    hessian.start_ = vec![0, 2, 2, 3];
    hessian.index_ = vec![0, 2, 2];
    hessian.value_ = vec![2.0, -1.0, 1.0];

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    return_status = highs.pass_model(local_model.clone());
    assert_eq!(return_status, HighsStatus::kOk);

    //  highs.write_model("semi-definite.mps");

    // Zero the QP regularization so "true" solution is obtained
    assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

    for solver in solvers() {
        highs.set_option_value("solver", solver);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_semi_definite1() {
    let mut lp = HighsLp::default();
    let mut hessian = HighsHessian::default();

    lp.model_name_ = "semi-definite".to_string();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-2.0, 0.0];
    lp.col_lower_ = vec![-inf, -inf];
    lp.col_upper_ = vec![inf, inf];
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);

    hessian.dim_ = lp.num_col_;
    hessian.start_ = vec![0, 2, 3];
    hessian.index_ = vec![0, 1, 1];
    hessian.value_ = vec![1.0, -1.0, 1.0];
    assert_eq!(highs.pass_hessian(hessian.clone()), HighsStatus::kOk);

    // Zero the QP regularization so "true" solution is obtained
    assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

    for solver in solvers() {
        highs.set_option_value("solver", solver);
        assert_eq!(highs.run(), HighsStatus::kOk);
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        let required_objective_function_value = -1.5;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let solution = highs.get_solution();
        assert!((solution.col_value[0] - 1.0).abs() < double_equal_tolerance);
        assert!(solution.col_value[1].abs() < double_equal_tolerance);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_semi_definite2() {
    let mut lp = HighsLp::default();
    let mut hessian = HighsHessian::default();

    lp.model_name_ = "semi-definite".to_string();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, -1.0];
    lp.col_lower_ = vec![-inf, -inf];
    lp.col_upper_ = vec![inf, inf];
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.row_lower_ = vec![-inf];
    lp.row_upper_ = vec![1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);
    // Illustrates how final entries of 0 on the diagonal are handled
    hessian.dim_ = lp.num_col_;
    hessian.start_ = vec![0, 1, 1];
    hessian.index_ = vec![0];
    hessian.value_ = vec![1.0];
    assert_eq!(highs.pass_hessian(hessian.clone()), HighsStatus::kOk);

    // Zero the QP regularization so "true" solution is obtained
    assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

    for solver in solvers() {
        highs.set_option_value("solver", solver);
        assert_eq!(highs.run(), HighsStatus::kOk);
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        let required_objective_function_value = -1.5;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let solution = highs.get_solution();
        assert!((solution.col_value[0] + 1.0).abs() < double_equal_tolerance);
        assert!((solution.col_value[1] - 2.0).abs() < double_equal_tolerance);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_qp_modification() {
    for solver in solvers() {
        let mut model = HighsModel::default();

        {
            let lp = &mut model.lp_;
            lp.num_col_ = 2;
            lp.num_row_ = 1;
            lp.col_cost_ = vec![1.0, -1.0];
            lp.col_lower_ = vec![-inf, -inf];
            lp.col_upper_ = vec![inf, inf];
            lp.sense_ = ObjSense::kMinimize;
            lp.offset_ = 0.0;
            lp.row_lower_ = vec![-inf];
            lp.row_upper_ = vec![1.0];
            lp.a_matrix_.format_ = MatrixFormat::kRowwise;
            lp.a_matrix_.start_ = vec![0, 2];
            lp.a_matrix_.index_ = vec![0, 1];
            lp.a_matrix_.value_ = vec![1.0, 1.0];
        }
        model.hessian_.dim_ = 1;
        model.hessian_.start_ = vec![0, 1];
        model.hessian_.value_ = vec![1.0];

        let mut highs = Highs::default();
        highs.set_option_value("output_flag", dev_run);
        highs.set_option_value("solver", solver);
        // Cannot have Hessian with index exceeding hessian.dim_-1
        model.hessian_.index_ = vec![1];
        assert_eq!(highs.pass_model(model.clone()), HighsStatus::kError);

        // Correct the Hessian index
        model.hessian_.index_[0] = 0;
        assert_eq!(highs.pass_model(model.clone()), HighsStatus::kOk);
        if dev_run {
            println!("\nNow solve the QP\n");
            highs.get_model().hessian_.print("");
        }
        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

        highs.run();
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }
        // Add a new variables and ensure that the Hessian dimension is correct
        let index: Vec<HighsInt> = vec![0];
        let value: Vec<f64> = vec![1.0];
        assert_eq!(highs.add_col(-1.0, 0.0, 1.0, 1, &index, &value), HighsStatus::kOk);
        {
            let incumbent_model = highs.get_model();
            assert!(
                incumbent_model.hessian_.dim_ == 0 || incumbent_model.hessian_.dim_ == incumbent_model.lp_.num_col_
            );
        }
        if dev_run {
            println!("\nNow solve the QP after adding new variable\n");
            highs.get_model().hessian_.print("");
        }
        highs.run();
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        let mut dim = highs.get_model().lp_.num_col_;
        let mut arg0: Vec<f64>;
        let mut arg1: Vec<f64>;
        let mut result0: Vec<f64> = Vec::new();
        let mut result1: Vec<f64> = Vec::new();
        arg0 = vec![0.0; dim as usize];
        let mut random = HighsRandom::new(0);
        for i_col in 0..dim as usize {
            arg0[i_col] = random.fraction();
        }
        let hessian0 = highs.get_model().hessian_.clone();
        arg1 = arg0.clone();

        // Deleting column 1 removes no nonzeros from the Hessian
        let mut delete_col: HighsInt = 1;
        assert_eq!(highs.delete_cols_by_range(delete_col, delete_col), HighsStatus::kOk);
        {
            let incumbent_model = highs.get_model();
            assert!(
                incumbent_model.hessian_.dim_ == 0 || incumbent_model.hessian_.dim_ == incumbent_model.lp_.num_col_
            );
        }
        if dev_run {
            println!("\nNow solve the QP after deleting column 1\n");
            highs.get_model().hessian_.print("");
        }
        highs.run();
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        dim -= 1;
        for i_col in delete_col as usize..dim as usize {
            arg1[i_col] = arg1[i_col + 1];
        }
        arg0[delete_col as usize] = 0.0;
        hessian0.product(&arg0, &mut result0);
        for i_col in delete_col as usize..dim as usize {
            result0[i_col] = result0[i_col + 1];
        }

        arg1.resize(dim as usize, 0.0);
        highs.get_model().hessian_.product(&arg1, &mut result1);
        for i_col in 0..dim as usize {
            assert_eq!(result0[i_col], result1[i_col]);
        }

        // Deleting column 0 removes only nonzero from the Hessian, so problem is an
        // LP
        delete_col = 0;
        assert_eq!(highs.delete_cols_by_range(delete_col, delete_col), HighsStatus::kOk);
        {
            let incumbent_model = highs.get_model();
            assert!(
                incumbent_model.hessian_.dim_ == 0 || incumbent_model.hessian_.dim_ == incumbent_model.lp_.num_col_
            );
        }
        if dev_run {
            println!("\nNow solve the LP after deleting column 0\n");
            highs.get_model().hessian_.print("");
        }
        highs.run();
        if dev_run {
            highs.write_solution("", kSolutionStylePretty);
        }

        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn test_qp_delete_col() {
    let mut model = HighsModel::default();

    {
        let lp = &mut model.lp_;
        lp.num_col_ = 5;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
        lp.col_upper_ = vec![inf, inf, inf, inf, inf];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.row_lower_ = vec![-inf];
        lp.row_upper_ = vec![1.0];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 5];
        lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4];
        lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0];
    }
    {
        let hessian = &mut model.hessian_;
        hessian.dim_ = 5;
        hessian.start_ = vec![0, 4, 7, 10, 11, 12];
        hessian.index_ = vec![0, 1, 3, 4, 1, 2, 4, 2, 3, 4, 3, 4];
        hessian.value_ = vec![11.0, 21.0, 41.0, 51.0, 22.0, 32.0, 52.0, 33.0, 43.0, 53.0, 44.0, 55.0];
    }

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(model.clone()), HighsStatus::kOk);
    if dev_run {
        highs.get_model().hessian_.print("");
    }

    let mut dim = highs.get_model().lp_.num_col_;
    let mut arg0: Vec<f64>;
    let mut arg1: Vec<f64>;
    let mut result0: Vec<f64> = Vec::new();
    let mut result1: Vec<f64> = Vec::new();
    arg0 = vec![0.0; dim as usize];
    let mut random = HighsRandom::new(0);
    for i_col in 0..dim as usize {
        arg0[i_col] = random.fraction();
    }
    let mut hessian0 = highs.get_model().hessian_.clone();
    arg1 = arg0.clone();

    let set: Vec<HighsInt> = vec![1, 3];
    assert_eq!(highs.delete_cols_by_set(2, &set), HighsStatus::kOk);
    if dev_run {
        highs.get_model().hessian_.print("");
    }

    arg1[1] = arg1[2];
    arg1[2] = arg1[4];
    arg0[1] = 0.0;
    arg0[3] = 0.0;
    hessian0.product(&arg0, &mut result0);
    result0[1] = result0[2];
    result0[2] = result0[4];

    dim = 3;
    arg1.resize(dim as usize, 0.0);
    highs.get_model().hessian_.product(&arg1, &mut result1);
    for i_col in 0..dim as usize {
        assert_eq!(result0[i_col], result1[i_col]);
    }

    dim = 100;
    {
        let lp = &mut model.lp_;
        lp.clear();
        lp.num_col_ = dim;
        lp.num_row_ = 1;

        lp.col_cost_.resize(dim as usize, 0.0);
        lp.col_lower_.resize(dim as usize, 0.0);
        lp.col_upper_.resize(dim as usize, 0.0);
        lp.a_matrix_.index_.resize(dim as usize, 0);
        lp.a_matrix_.value_.resize(dim as usize, 0.0);

        for i_col in 0..dim as usize {
            lp.col_cost_[i_col] = i_col as f64;
            lp.col_lower_[i_col] = 0.0;
            lp.col_upper_[i_col] = inf;
            lp.a_matrix_.index_[i_col] = i_col as HighsInt;
            lp.a_matrix_.value_[i_col] = 1.0;
        }
        lp.a_matrix_.start_.push(dim);

        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.row_lower_ = vec![-inf];
        lp.row_upper_ = vec![1.0];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    }

    {
        let hessian = &mut model.hessian_;
        hessian.clear();
        hessian.dim_ = dim;
        let mut hessian_col = vec![0.0; dim as usize];
        for i_col in 0..dim {
            hessian_col.clear();
            hessian_col.resize(dim as usize, 0.0);
            let kmax = HighsInt::max(1, (dim - i_col) / 3);
            hessian_col[i_col as usize] = (dim * i_col + i_col) as f64;
            if i_col < dim - 1 {
                for _k in 0..kmax {
                    let i_row = i_col + 1 + random.integer_sup(dim - i_col - 1);
                    debug_assert!(i_row >= 0);
                    debug_assert!(i_row < dim);
                    hessian_col[i_row as usize] = (dim * i_col + i_row) as f64;
                }
            }
            for i_row in i_col..dim {
                if hessian_col[i_row as usize] != 0.0 {
                    hessian.index_.push(i_row);
                    hessian.value_.push(hessian_col[i_row as usize]);
                }
            }
            hessian.start_.push(hessian.index_.len() as HighsInt);
        }
    }

    assert_eq!(highs.pass_model(model.clone()), HighsStatus::kOk);
    if dev_run && dim < 20 {
        highs.get_model().hessian_.print("");
    }

    arg0.resize(dim as usize, 0.0);
    for i_col in 0..dim as usize {
        arg0[i_col] = random.fraction();
    }
    hessian0 = highs.get_model().hessian_.clone();
    arg1 = arg0.clone();

    let mut mask: Vec<HighsInt> = vec![0; dim as usize];

    let kmax = HighsInt::max(1, dim / 3);
    for _k in 0..kmax {
        let i_row = random.integer_sup(dim);
        debug_assert!(i_row >= 0);
        debug_assert!(i_row < dim);
        mask[i_row as usize] = 1;
    }
    highs.delete_cols_by_mask(&mut mask);
    if dev_run && dim < 20 {
        highs.get_model().hessian_.print("");
    }

    for i_col in 0..dim as usize {
        let i_row = mask[i_col];
        if i_row < 0 {
            arg0[i_col] = 0.0;
        } else {
            arg1[i_row as usize] = arg1[i_col];
        }
    }
    hessian0.product(&arg0, &mut result0);
    for i_col in 0..dim as usize {
        let i_row = mask[i_col];
        if i_row >= 0 {
            result0[i_row as usize] = result0[i_col];
        }
    }
    dim = highs.get_model().hessian_.dim_;
    arg1.resize(dim as usize, 0.0);
    highs.get_model().hessian_.product(&arg1, &mut result1);

    for i_col in 0..dim as usize {
        assert!((result0[i_col] - result1[i_col]).abs() < 1e-8);
    }
}

#[test]
fn test_qp_hot_start() {
    // Test hot start
    let mut return_status;
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("qp_allow_hot_start", true);

    let mut required_objective_function_value = 0.0;
    for k in 0..2 {
        if dev_run {
            println!("\n===================\nHot start test {}\n===================", k);
        }
        if k == 1 {
            let filename = crate::instance("primal1.mps");
            assert_eq!(highs.read_model(&filename), HighsStatus::kOk);
            required_objective_function_value = -0.035012965733477348;
        } else if k == 2 {
            // Not currently tested
            let filename = crate::instance("qptestnw.lp");
            assert_eq!(highs.read_model(&filename), HighsStatus::kOk);
        } else {
            let mut model = HighsModel::default();
            model.lp_.num_col_ = 2;
            model.lp_.num_row_ = 1;
            model.lp_.col_cost_ = vec![-2.0, -2.0];
            model.lp_.col_lower_ = vec![-inf, -inf];
            model.lp_.col_upper_ = vec![inf, inf];
            model.lp_.row_lower_ = vec![1.0];
            model.lp_.row_upper_ = vec![inf];
            model.lp_.a_matrix_.format_ = MatrixFormat::kRowwise;
            model.lp_.a_matrix_.start_ = vec![0, 2];
            model.lp_.a_matrix_.index_ = vec![0, 1];
            model.lp_.a_matrix_.value_ = vec![1.0, 1.0];
            model.hessian_.dim_ = 2;
            model.hessian_.start_ = vec![0, 1, 2];
            model.hessian_.index_ = vec![0, 1];
            model.hessian_.value_ = vec![2.0, 2.0];
            assert_eq!(highs.pass_model(model), HighsStatus::kOk);
            required_objective_function_value = -2.0;
        }
        // Zero the QP regularization so "true" solution is obtained
        assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        if dev_run {
            highs.write_solution("", 1);
        }

        let mut basis = highs.get_basis().clone();
        let solution = highs.get_solution().clone();
        if dev_run {
            println!("Saved basis has validity = {}", basis.valid as i32);
        }

        if dev_run {
            println!("================\nHot start re-run\n================");
        }
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);
        assert_eq!(highs.get_info().qp_iteration_count, 0);

        if dev_run {
            println!("===========================\nHot start using saved basis\n===========================");
        }
        highs.set_basis(&basis, "");
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);
        assert_eq!(highs.get_info().qp_iteration_count, 0);

        // QP Hot start needs a saved solution as well as a basis after
        // clearSolver()
        if dev_run {
            println!("Hot start using saved basis and solution after clearing solver");
        }
        highs.clear_solver();
        highs.set_solution(&solution);
        highs.set_basis(&basis, "");
        return_status = highs.run();
        assert_eq!(return_status, HighsStatus::kOk);
        assert_eq!(highs.get_info().qp_iteration_count, 0);
        // QP Hot start needs a saved solution as well as a basis after
        // clearSolver()
        if dev_run {
            println!("Hot start using alien basis and solution after clearing solver");
        }
        highs.clear_solver();
        highs.set_solution(&solution);
        basis.alien = true;
        highs.set_basis(&basis, "");
        assert_eq!(highs.run(), HighsStatus::kOk);
        assert_eq!(highs.get_info().qp_iteration_count, 0);
        if k == 0 {
            // Modify the constraint so that the solution and basis are not
            // feasible and one iteration is needed
            assert_eq!(highs.change_coeff(0, 1, 2.0), HighsStatus::kOk);
            assert_eq!(highs.change_row_bounds(0, 4.0, kHighsInf), HighsStatus::kOk);
            highs.clear_solver();
            basis.alien = false;
            highs.set_basis(&basis, "");
            highs.set_solution(&solution);
            return_status = highs.run();
            assert_eq!(highs.get_info().qp_iteration_count, 1);
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_qp_terminations() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut filename = crate::instance("qptestnw.lp");
    assert_eq!(highs.read_model(&filename), HighsStatus::kOk);

    highs.set_option_value("solver", kQpAsmString);

    highs.set_option_value("qp_iteration_limit", 1 as HighsInt);
    assert_eq!(highs.run(), HighsStatus::kWarning);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kIterationLimit);
    highs.clear_solver();
    highs.set_option_value("qp_iteration_limit", kHighsIInf);

    highs.set_option_value("time_limit", 0.0);
    assert_eq!(highs.run(), HighsStatus::kWarning);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kTimeLimit);
    highs.set_option_value("time_limit", kHighsInf);

    filename = crate::instance("primal1.mps");
    assert_eq!(highs.read_model(&filename), HighsStatus::kOk);

    highs.set_option_value("qp_nullspace_limit", 1 as HighsInt);
    assert_eq!(highs.run(), HighsStatus::kError);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kSolveError);
    highs.set_option_value("qp_nullspace_limit", 4000 as HighsInt);

    #[cfg(feature = "hipo")]
    {
        highs.set_option_value("solver", kHipoString);

        highs.set_option_value("ipm_iteration_limit", 1 as HighsInt);
        assert_eq!(highs.run(), HighsStatus::kWarning);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kIterationLimit);
        highs.clear_solver();
        highs.set_option_value("ipm_iteration_limit", kHighsIInf);

        highs.set_option_value("time_limit", 0.0);
        assert_eq!(highs.run(), HighsStatus::kWarning);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kTimeLimit);
        highs.set_option_value("time_limit", kHighsInf);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn rowless_qp() {
    let mut model = HighsModel::default();
    model.lp_.num_col_ = 2;
    model.lp_.num_row_ = 0;
    model.lp_.col_cost_ = vec![0.0, -3.0];
    model.lp_.col_lower_ = vec![0.0, 0.0];
    model.lp_.col_upper_ = vec![inf, inf];
    model.lp_.sense_ = ObjSense::kMinimize;
    model.lp_.offset_ = 0.0;
    model.hessian_.dim_ = 2;
    model.hessian_.start_ = vec![0, 2, 3];
    model.hessian_.index_ = vec![0, 1, 1];
    model.hessian_.value_ = vec![2.0, 1.0, 2.0];

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    assert_eq!(highs.pass_model(model), HighsStatus::kOk);
    // Zero the QP regularization so "true" solution is obtained
    assert_eq!(highs.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);

    let mut require_write_solution_status = HighsStatus::kWarning;
    for solver in solvers() {
        highs.set_option_value("solver", solver);
        assert_eq!(highs.run(), HighsStatus::kOk);
        assert_eq!(highs.write_solution("", kSolutionStylePretty), require_write_solution_status);

        let required_objective_function_value = -2.25;

        test_primal_dual_objective(&mut highs, required_objective_function_value);

        let col_value = &highs.get_solution().col_value;
        if dev_run {
            println!("Solution ({:24.18e}, {:24.18e})", col_value[0], col_value[1]);
        }
        let mut dl_solution = col_value[0].abs();
        assert!(dl_solution < 1e-6);
        dl_solution = (col_value[1] - 1.5).abs();
        assert!(dl_solution < 1e-6);
        // If there is more than one solver, writeSolution returns
        // HighsStatus::kOk, since column names exist for the model and
        // the absence of row names no longer yields a warning
        require_write_solution_status = HighsStatus::kOk;
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2489() {
    // This QP is
    //
    // Min, x^2/2 + x
    //
    // 0*x + 0*y <= 1
    //
    // -10 <= (x, y) <= 10
    //
    // Hence it has a constraint, but its coefficients are zero
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("log_dev_level", 3 as HighsInt), HighsStatus::kOk);
    assert_eq!(h.set_option_value("time_limit", 3.0), HighsStatus::kOk);
    assert_eq!(h.set_option_value("qp_iteration_limit", 10 as HighsInt), HighsStatus::kOk);
    assert_eq!(h.add_col(1.0, -10.0, 10.0, 0, &[], &[]), HighsStatus::kOk);
    assert_eq!(h.add_col(0.0, -10.0, 10.0, 0, &[], &[]), HighsStatus::kOk);
    assert_eq!(h.add_row(0.0, 0.0, 0, &[], &[]), HighsStatus::kOk);
    let mut hessian = HighsHessian::default();
    hessian.dim_ = 1;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.start_ = vec![0, 1];
    hessian.index_ = vec![0];
    hessian.value_ = vec![1.0];
    assert_eq!(h.pass_hessian(hessian), HighsStatus::kOk);

    for solver in solvers() {
        h.set_option_value("solver", solver);
        let run_status = h.run();
        if dev_run {
            println!(
                "Test 2489: run_status = {}",
                if run_status == HighsStatus::kError {
                    "Error"
                } else if run_status == HighsStatus::kWarning {
                    "Warning"
                } else {
                    "OK"
                }
            );
        }

        // test fails using asm, but succeeds using hipo
        let expected_status = if solver == kQpAsmString { HighsStatus::kWarning } else { HighsStatus::kOk };
        assert_eq!(run_status, expected_status);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2821() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let optimal_objective_value = -6.0;
    let mut read_status;
    // Warnings are not returned by readModel
    let read_warning_status = HighsStatus::kOk;
    for k in 0..6 {
        let model;
        if k == 0 {
            // QUADOBJ with two upper triangular entries
            model = "2821";
            read_status = read_warning_status;
        } else if k == 1 {
            // QUADOBJ with two upper triangular entries, and not in
            // conventional order
            model = "2821-quadobj";
            read_status = read_warning_status;
        } else if k == 2 {
            // QMATRIX with entries not in conventional order
            model = "2821-qmatrix";
            read_status = HighsStatus::kOk;
        } else if k == 3 {
            // QUADOBJ with duplicate entries summed, and two upper
            // triangular entries
            model = "2821-duplicate";
            read_status = read_warning_status;
        } else if k == 4 {
            // QUADOBJ with two upper triangular entries, one leading to
            // summation
            model = "2821-summation";
            read_status = read_warning_status;
        } else {
            // QMATRIX with pair of asymmetric entries
            model = "2821-asymmetric";
            read_status = HighsStatus::kError;
        }
        if dev_run {
            println!("\nTest with model {}\n===============", model);
        }
        let filename = crate::instance(&format!("{model}.mps"));
        assert_eq!(h.read_model(&filename), read_status);
        if read_status == HighsStatus::kOk || read_status == HighsStatus::kWarning {
            assert_eq!(h.run(), HighsStatus::kOk);
            assert!(ok_value_difference(h.get_info().objective_function_value, optimal_objective_value));
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn pass_square_hessian() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // Set up the same constraints as 2821, but use a Hessian with more
    // entries and varied values
    let mut model = HighsModel::default();
    model.lp_.num_col_ = 5;
    model.lp_.num_row_ = 3;
    model.lp_.col_cost_ = vec![0.0, -4.0, -4.0, -2.0, -2.0];
    model.lp_.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    model.lp_.col_upper_ = vec![inf, inf, inf, inf, inf];
    model.lp_.row_lower_ = vec![4.0, 0.0, 0.0];
    model.lp_.row_upper_ = vec![4.0, 0.0, 0.0];
    model.lp_.a_matrix_.start_ = vec![0, 1, 3, 4, 5, 7];
    model.lp_.a_matrix_.index_ = vec![0, 0, 2, 1, 1, 1, 2];
    model.lp_.a_matrix_.value_ = vec![1.0, 3.0, 1.0, 1.0, 1.0, -2.0, -1.0];
    model.hessian_.dim_ = model.lp_.num_col_;
    model.hessian_.start_ = vec![0, 3, 6, 9, 11, 12];
    model.hessian_.index_ = vec![0, 1, 3, 1, 2, 3, 2, 3, 4, 3, 4, 4];
    model.hessian_.value_ = vec![4.0, -1.0, 1.0, 8.0, -2.0, 3.0, 9.0, -3.0, 2.0, 6.0, -4.0, 5.0];
    let optimal_objective_value = -1.9875776398e-01;
    assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert!(ok_value_difference(h.get_info().objective_function_value, optimal_objective_value));
    let square_hessian = h.get_model().hessian_.to_square();
    assert_eq!(h.pass_hessian(square_hessian.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert!(ok_value_difference(h.get_info().objective_function_value, optimal_objective_value));
    model.hessian_ = square_hessian;
    assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert!(ok_value_difference(h.get_info().objective_function_value, optimal_objective_value));

    Highs::reset_thread_scheduler(true);
}

// issue-2894 is commented out in the C++.

#[test]
fn issue_3322() {
    // Convex QP: a maximization whose only quadratic term is a negative
    // multiple of the square of a free column. The active set solver
    // declared it non-convex, because the new diagonal entry of the
    // Cholesky factor of the reduced Hessian was computed as the
    // difference of two nearly equal numbers
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let filename = crate::instance("3322.mps");
    assert_eq!(h.read_model(&filename), HighsStatus::kOk);
    assert_eq!(h.set_option_value("solver", kQpAsmString), HighsStatus::kOk);
    let required_objective_function_value = -1.5339266953e-02;
    for regularization in [1e-7, 0.0] {
        assert_eq!(h.set_option_value("qp_regularization_value", regularization), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!(ok_value_difference(h.get_info().objective_function_value, required_objective_function_value));
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3045() {
    // Nonconvex QP
    //
    // min f = x^2 + 4xy + y^2; x + y = 1
    //
    // Elimination gives f = -2x^2 + 2x + 1
    //
    // Hence x = 1/2 (=> y= 1/2) is a maximizer, with objective
    // unbounded below for large |x|
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // Zero the QP regularization so "true" solution is obtained
    assert_eq!(h.set_option_value("qp_regularization_value", 0.0), HighsStatus::kOk);
    let test0 = true;
    let test1 = true;
    let test2 = true;
    let mut model = HighsModel::default();
    model.lp_.num_col_ = 2;
    model.lp_.num_row_ = 1;
    model.lp_.col_cost_ = vec![0.0, 0.0];
    model.lp_.col_lower_ = vec![-kHighsInf, -kHighsInf];
    model.lp_.col_upper_ = vec![kHighsInf, kHighsInf];
    model.lp_.row_lower_ = vec![4.0];
    model.lp_.row_upper_ = vec![4.0];
    model.lp_.a_matrix_.start_ = vec![0, 1, 2];
    model.lp_.a_matrix_.index_ = vec![0, 0];
    model.lp_.a_matrix_.value_ = vec![1.0, 1.0];
    model.hessian_.dim_ = 2;
    model.hessian_.start_ = vec![0, 2, 3];
    model.hessian_.index_ = vec![0, 1, 1];
    model.hessian_.value_ = vec![2.0, 4.0, 2.0];
    if test0 {
        assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);
        for solver in solvers() {
            h.set_option_value("solver", solver);
            h.run();
            assert_eq!(h.run(), if solver == kHipoString { HighsStatus::kOk } else { HighsStatus::kError });
        }
    }
    if test1 {
        // Change the constraint so that curvature is positive along
        // it. Hence, although the Hessian is indefinite, the problem is
        // convex. Substituting y=x-4 gives f=6x^2-24x+16 so x^*=2, y^2=-2
        // and f^*=-8
        model.lp_.a_matrix_.value_ = vec![1.0, -1.0];

        assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);

        for solver in solvers() {
            // Exposed horrible inefficiency in active set QP solver when
            // equation is relaxed when its dual is negative - because it's
            // "active at lower". Presumably the zero step in the subsequent
            // search direction leads to it being "active at upper". However,
            // for this QP, there is negative curvature when the equation is
            // relaxed, so non-convexity is claimed.
            h.set_option_value("solver", solver);
            h.run();
            h.write_solution("", 1);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        }
    }

    if test2 {
        // Change the constraints so that curvature is positive along the
        // first constraint - which is active at the initial feasible
        // point. The minimizer can't be reached due to the second
        // constraint, so it also becomes active. The first constraint is
        // then removed from the active set, allowing a search along the
        // second constraint, where the objective has negative curvature
        model.lp_.num_row_ = 2;
        model.lp_.row_lower_ = vec![-kHighsInf, 2.0];
        model.lp_.row_upper_ = vec![-4.0, kHighsInf];
        model.lp_.a_matrix_.start_ = vec![0, 2, 4];
        model.lp_.a_matrix_.index_ = vec![0, 1, 0, 1];
        model.lp_.a_matrix_.value_ = vec![1.0, 1.0, -1.0, 1.0];
        assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);

        // Asserts with HiPO
        let solver = kQpAsmString;
        h.set_option_value("solver", solver);
        h.run();
        h.write_solution("", 1);
        assert_eq!(h.run(), if solver == kHipoString { HighsStatus::kOk } else { HighsStatus::kError });
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_qp_atwood() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // This instance (cf #2521) exposes the error in QP hot start, so
    // don't allow hot start
    h.set_option_value("qp_allow_hot_start", false);
    let filename = crate::instance("atwood0.mps");
    assert_eq!(h.read_model(&filename), HighsStatus::kOk);

    let primal_feasibility_tolerance = h.get_options().primal_feasibility_tolerance;

    let required_objective0 = 4.16347077e-02;
    let required_objective1 = 2.91530651e-02;
    let mut status;

    assert_eq!(h.get_model().lp_.row_lower_[1], 0.26);

    // After solving QP0, the lower bound on the second constraint is
    // reduced to give QP1, so the optimal solution of QP0 is feasible
    // for QP1. It should be possible to hot start QP1 using the optimal
    // basis of QP0, but that basis has a null space dimension of 1, and
    // the QP solver currently only hot starts from a vertex
    // solution. This has a null space dimension of 0, although any free
    // variables are considered as a special case (see primal1.mps),
    // leading to a positive initial null space.
    //
    // Previously, this test case exposed a bug in hot start of the ASM
    // solver, so it's a useful test case as/when hot start is improved.

    let hot_start = true;
    for k in 0..2 {
        assert_eq!(h.run(), HighsStatus::kOk);
        let solution = h.get_solution().clone();
        let basis = h.get_basis().clone();

        if k == 0 {
            let objective0 = h.get_info().objective_function_value;
            assert!((objective0 - required_objective0).abs() < 1e-4);
        } else {
            let objective1 = h.get_info().objective_function_value;
            assert!((objective1 - required_objective1).abs() < 1e-4);
        }

        let lower = 0.25;
        let upper = kHighsInf;
        h.change_row_bounds(1, lower, upper);

        if hot_start {
            // The C++ checks these with assert(), which a Release build drops
            status = h.set_solution(&solution);
            debug_assert_eq!(status, HighsStatus::kOk);
            status = h.set_basis(&basis, "");
            debug_assert_eq!(status, HighsStatus::kOk);
            debug_assert!(h.get_basis().valid);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_assess_model() {
    let mut model = HighsModel::default();
    model.lp_.num_col_ = 1;
    model.lp_.num_row_ = 0;
    model.lp_.col_cost_ = vec![0.0];
    model.lp_.col_lower_ = vec![1.0];
    model.lp_.col_upper_ = vec![2.0];
    model.lp_.a_matrix_.num_col_ = 1;
    model.lp_.a_matrix_.num_row_ = 0;
    model.lp_.a_matrix_.start_ = vec![0, 0];
    model.hessian_.dim_ = 2;
    model.hessian_.start_ = vec![0, 1, 1];
    model.hessian_.index_ = vec![0];
    model.hessian_.value_ = vec![1.0];
    let mut options = HighsOptions::default();
    options.output_flag = dev_run;
    options.set_log_options();
    // LP and Hessian are valid individually, but Hessian dimension
    // cannot exceed the LP dimension
    assert_eq!(model.lp_.assess(&options), HighsStatus::kOk);
    assert_eq!(model.hessian_.assess(&options, None), HighsStatus::kOk);
    assert_eq!(model.assess(&options), HighsStatus::kError);

    let mut h = Highs::default();
    h.pass_options(&options);
    let empty_hessian = HighsHessian::default();
    let empty_model = HighsModel::default();
    assert_eq!(h.pass_model(model.clone()), HighsStatus::kError);
    assert!(*h.get_model() == empty_model);

    // Passing the Hessian without an LP yields an error
    assert_eq!(h.pass_hessian(model.hessian_.clone()), HighsStatus::kError);
    assert!(*h.get_model() == empty_model);

    // Passing the LP and then the Hessian yields an error
    assert_eq!(h.pass_model(model.lp_.clone()), HighsStatus::kOk);
    assert_eq!(h.pass_hessian(model.hessian_.clone()), HighsStatus::kError);
    // Hence the model Hessian is empty
    assert!(h.get_model().hessian_ == empty_hessian);
    h.clear_model();

    // Add a couple of columns so that the LP dimension exceeds the
    // Hessian dimension
    model.lp_.num_col_ = 3;
    model.lp_.col_cost_ = vec![0.0, 1.0, 1.0];
    model.lp_.col_lower_ = vec![1.0, -1.0, -2.0];
    model.lp_.col_upper_ = vec![2.0, 1.0, 1.0];
    model.lp_.a_matrix_.num_col_ = 3;
    model.lp_.a_matrix_.num_row_ = 0;
    model.lp_.a_matrix_.start_ = vec![0, 0, 0, 0];

    let check_solution_and_objective = |h: &Highs| {
        assert!((h.get_solution().col_value[0] - 1.0).abs() < 1e-8);
        assert!((h.get_solution().col_value[1] + 1.0).abs() < 1e-8);
        assert!((h.get_solution().col_value[2] + 2.0).abs() < 1e-8);
        assert!((h.get_objective_value() + 2.5).abs() < 1e-8);
    };

    // LP and Hessian are valid individually, and LP dimension
    // can exceed the Hessian dimension
    assert_eq!(model.lp_.assess(&options), HighsStatus::kOk);
    assert_eq!(model.hessian_.assess(&options, None), HighsStatus::kOk);
    assert_eq!(model.assess(&options), HighsStatus::kOk);

    // Passing the LP and then the Hessian is OK
    assert_eq!(h.pass_model(model.lp_.clone()), HighsStatus::kOk);
    assert_eq!(h.pass_hessian(model.hessian_.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    check_solution_and_objective(&h);

    assert_eq!(h.pass_model(model.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    check_solution_and_objective(&h);

    Highs::reset_global_scheduler(true);
}

#[test]
fn issue_3835() {
    let filename = crate::instance("3835.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&filename), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);

    Highs::reset_global_scheduler(true);
}
