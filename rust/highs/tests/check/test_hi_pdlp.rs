//! Port of `check/TestHiPdlp.cpp`.
// Every test here panics in a todo!() until the code it calls is ported.
use highs::highs_api::highs::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_status::*;
use highs::util::highs_int::*;

const dev_run: bool = false;
const kkt_tolerance: f64 = 1e-4;

#[test]
fn hi_pdlp() {
    let model = "afiro";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_ne!(h.read_model(&model_file), HighsStatus::kError);
    h.set_option_value("solver", kHiPdlpString);
    h.set_option_value("kkt_tolerance", kkt_tolerance);
    let run_status = h.run();
    assert_eq!(run_status, HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    let cupdlp_test = true;
    if cupdlp_test {
        h.clear_solver();
        h.set_option_value("solver", kPdlpString);
        let run_status = h.run();
        assert_eq!(run_status, HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn hi_pdlp_feasibility_tolerances() {
    // With a loose objective gap tolerance, tightening the primal and
    // dual feasibility tolerances must make PDLP iterate for longer: they
    // are used in its termination test, as well as in HiGHS's KKT check
    let model = "afiro";
    let model_file = crate::instance(&format!("{model}.mps"));
    let loose_tolerance = 1e-2;
    let tight_tolerance = 1e-6;
    for solver in [kHiPdlpString, kPdlpString] {
        let mut iteration_count: [HighsInt; 2] = [0; 2];
        for k in 0..2 {
            let feasibility_tolerance = if k == 0 { loose_tolerance } else { tight_tolerance };
            let mut h = Highs::default();
            h.set_option_value("output_flag", dev_run);
            assert_ne!(h.read_model(&model_file), HighsStatus::kError);
            h.set_option_value("solver", solver);
            h.set_option_value("presolve", kHighsOffString);
            h.set_option_value("pdlp_optimality_tolerance", loose_tolerance);
            h.set_option_value("primal_feasibility_tolerance", feasibility_tolerance);
            h.set_option_value("dual_feasibility_tolerance", feasibility_tolerance);
            assert_ne!(h.run(), HighsStatus::kError);
            iteration_count[k] = h.get_info().pdlp_iteration_count;
            if dev_run {
                println!(
                    "{}: feasibility tolerance {} needs {} iterations",
                    solver, feasibility_tolerance, iteration_count[k]
                );
            }
            Highs::reset_thread_scheduler(true);
        }
        assert!(iteration_count[1] > iteration_count[0]);
    }
}

#[test]
fn hi_pdlp_maximize() {
    let model_file = crate::instance("3459.mps");

    // Reference: minimize with simplex
    let mut r#ref = Highs::default();
    r#ref.set_option_value("output_flag", dev_run);
    assert_ne!(r#ref.read_model(&model_file), HighsStatus::kError);
    r#ref.set_option_value("solver", kSimplexString);
    r#ref.set_option_value("presolve", kHighsOffString);
    assert_eq!(r#ref.run(), HighsStatus::kOk);
    let min_objective = r#ref.get_info().objective_function_value;

    // Negate all costs and maximize: the optimal objective is -min_objective
    let mut lp = r#ref.get_lp().clone();
    for cost in lp.col_cost_.iter_mut() {
        *cost = -*cost;
    }
    lp.sense_ = ObjSense::kMaximize;

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.set_option_value("solver", kHiPdlpString);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("kkt_tolerance", kkt_tolerance);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value + min_objective).abs() < 1e-3 * (1.0 + min_objective.abs()));

    // The objective offset must also be reported on the original (maximize)
    // scale
    let offset = 5.0;
    lp.offset_ = offset;
    h.clear_solver();
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!(
        (h.get_info().objective_function_value - (-min_objective + offset)).abs() < 1e-3 * (1.0 + min_objective.abs())
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn hi_pdlp_free_rows() {
    // min x0 + 2 x1 + 3 x2
    // row 0:  x0 + x1       >= 1
    // row 1:  free (x0 - x2)
    // row 2:  x1 + x2       >= 2
    // row 3:  x0 + x1 + x2  =  4
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 2.0, 3.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![1.0, -kHighsInf, 2.0, 4.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 4.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 3, 0, 2, 3, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0];

    for sense in [ObjSense::kMinimize, ObjSense::kMaximize] {
        lp.sense_ = sense;

        let mut r#ref = Highs::default();
        r#ref.set_option_value("output_flag", dev_run);
        assert_eq!(r#ref.pass_model(lp.clone()), HighsStatus::kOk);
        r#ref.set_option_value("solver", kSimplexString);
        r#ref.set_option_value("presolve", kHighsOffString);
        assert_eq!(r#ref.run(), HighsStatus::kOk);
        let ref_objective = r#ref.get_info().objective_function_value;

        let mut h = Highs::default();
        h.set_option_value("output_flag", dev_run);
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        h.set_option_value("solver", kHiPdlpString);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("kkt_tolerance", kkt_tolerance);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - ref_objective).abs() < 1e-3 * (1.0 + ref_objective.abs()));

        let solution = h.get_solution();
        assert_eq!(solution.row_dual.len(), 4);
        assert_eq!(solution.row_value.len(), 4);
        assert_eq!(solution.row_dual[1], 0.0); // free row
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn hi_pdlp_all_free_rows() {
    // min x0 + 2 x1
    // 0 <= x0 <= 3, 1 <= x1 <= 2
    // two free rows, so there are no constraints left after they are removed:
    // the optimum is x = (0, 1), objective 2
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![0.0, 1.0];
    lp.col_upper_ = vec![3.0, 2.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    h.set_option_value("solver", kHiPdlpString);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("kkt_tolerance", kkt_tolerance);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 2.0).abs() < 1e-3);

    let solution = h.get_solution();
    assert_eq!(solution.row_dual.len(), 2);
    assert_eq!(solution.row_dual[0], 0.0);
    assert_eq!(solution.row_dual[1], 0.0);

    Highs::reset_thread_scheduler(true);
}
