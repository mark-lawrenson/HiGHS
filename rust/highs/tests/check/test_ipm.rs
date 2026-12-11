//! Port of `check/TestIpm.cpp`.
// Off until the types these tests call are pushed: Highs and the HighsLp
// methods (api). Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]

use crate::instance;
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

const DEV_RUN: bool = false;
const INF: f64 = kHighsInf;

#[test]
fn test_analytic_centre() {
    //  let model = "greenbea.mps";
    //  let model = "adlittle.mps";
    let filename = instance("afiro.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let mut lp: HighsLp = highs.get_lp().clone();
    lp.col_cost_ = vec![0.0; lp.num_col_ as usize];
    highs.pass_model(lp);
    highs.set_option_value("run_centring", true);
    highs.set_option_value("ipm_optimality_tolerance", 1e-2);
    let run_status = highs.run();
    assert!(run_status == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_analytic_centre_infeasible() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0; lp.num_col_ as usize];
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_upper_ = vec![INF; lp.num_col_ as usize];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![-1.0];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    highs.pass_model(lp);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("run_centring", true);
    highs.set_option_value("ipm_optimality_tolerance", 1e-2);
    let run_status = highs.run();
    assert!(run_status == HighsStatus::kOk);
    assert!(highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_analytic_centre_box() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let dim: HighsInt = 4;
    let mut lp = HighsLp::default();
    lp.num_col_ = dim;
    lp.col_cost_ = vec![0.0; dim as usize];
    lp.col_lower_ = vec![-1.0; dim as usize];
    lp.col_upper_ = vec![1.0; dim as usize];
    highs.pass_model(lp);

    let index: Vec<HighsInt> = vec![0, 1];
    let mut value: Vec<f64> = vec![1.0, 1.0];

    let root2 = 2.0f64.sqrt();
    highs.add_row(-root2, root2, 2, &index, &value);
    value[1] = -1.0;
    highs.add_row(-root2, root2, 2, &index, &value);
    highs.set_option_value("run_centring", true);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("ipm_optimality_tolerance", 1e-2);
    highs.run();
    let solution = highs.get_solution();
    let mut solution_norm = 0.0;
    for ix in 0..dim as usize {
        if DEV_RUN {
            println!("Analytic centre solution {} is {}", ix, solution.col_value[ix]);
        }
        solution_norm += solution.col_value[ix].abs();
    }
    assert!(solution_norm < 1e-6);
    if DEV_RUN {
        println!("Analytic centre solution norm is {}", solution_norm);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_1966() {
    // This is the primal-dual infeasible instance ("PrimalAndDualInfeasible")
    // from OR-Tools that exposed the need for primal_solution_status and
    // dual_solution_status not to be set to kSolutionStatusFeasible when there
    // are no primal/dual infeasiblities, but meaningful primal/dual residual
    // errors
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, 2.0];
    lp.row_upper_ = vec![1.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, -1.0, 1.0, -1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    highs.pass_model(lp);
    highs.set_option_value("presolve", kHighsOffString);
    let mut require_model_status;
    // to_k = 3 with HIPO in the C++ is commented out there too
    let to_k = 2;
    for k in 0..to_k {
        if k == 0 {
            highs.set_option_value("solver", kPdlpString);
            if DEV_RUN {
                println!("Solving with PDLP");
            }
            require_model_status = HighsModelStatus::kUnboundedOrInfeasible;
        } else if k == 1 {
            highs.set_option_value("solver", kIpxString);
            if DEV_RUN {
                println!("Solving with IPX");
            }
            require_model_status = HighsModelStatus::kInfeasible;
        } else {
            highs.set_option_value("solver", kHipoString);
            if DEV_RUN {
                println!("Solving with HiPO");
            }
            require_model_status = HighsModelStatus::kInfeasible;
        }
        highs.run();
        let info = highs.get_info();
        assert!(info.primal_solution_status != kSolutionStatusFeasible);
        assert!(info.dual_solution_status != kSolutionStatusFeasible);
        assert!(highs.get_model_status() == require_model_status);
        highs.clear_solver();
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_2087() {
    // Make sure that presolve is performed when re-solving using IPM, since
    // optimal basis cannot be used, and ensure that the offset is used in IPX
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Use shell since it yields an offset after presolve
    let filename = instance("shell.mps");
    h.read_model(&filename);

    h.set_option_value("solver", kIpmString);
    h.run();
    let first_ipm_iteration_count: HighsInt = h.get_info().ipm_iteration_count;

    h.run();
    assert!(first_ipm_iteration_count == h.get_info().ipm_iteration_count);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_2527() {
    let filename = instance("primal1.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&filename) == HighsStatus::kOk);
    let mut lp: HighsLp = h.get_lp().clone();
    lp.col_cost_ = vec![0.0; lp.num_col_ as usize];
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    h.set_option_value("solver", kIpmString);
    h.set_option_value("presolve", kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_3397() {
    // min x + y s.t. y - x >= 3; x, y free is unbounded
    {
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![1.0, 1.0];
        lp.col_lower_ = vec![-INF, -INF];
        lp.col_upper_ = vec![INF, INF];
        lp.row_lower_ = vec![3.0];
        lp.row_upper_ = vec![INF];
        lp.a_matrix_.start_ = vec![0, 1, 2];
        lp.a_matrix_.index_ = vec![0, 0];
        lp.a_matrix_.value_ = vec![-1.0, 1.0];
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("solver", kIpxString);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("time_limit", 10);
        assert!(h.pass_model(lp) == HighsStatus::kOk);
        h.run();
        assert!(h.get_model_status() == HighsModelStatus::kUnbounded);

        Highs::reset_thread_scheduler(true);
    }

    // LP with optimal objective -185.875
    {
        let mut lp = HighsLp::default();
        lp.num_col_ = 6;
        lp.num_row_ = 8;
        lp.col_cost_ = vec![-5.0, 0.0, 8.0, 0.0, -4.0, -7.0];
        lp.col_lower_ = vec![3.0, -INF, -5.0, -INF, -5.0, -5.0];
        lp.col_upper_ = vec![INF, INF, -1.0, INF, -4.0, INF];
        lp.row_lower_ = vec![4.0, 11.0, -16.875, -INF, -INF, -34.0, 1.5, -INF];
        lp.row_upper_ = vec![INF, 11.0, -16.875, 16.0, 0.0, -33.5, 1.5, -2.0];
        lp.a_matrix_.start_ = vec![0, 3, 6, 6, 10, 12, 14];
        lp.a_matrix_.index_ = vec![0, 3, 5, 1, 3, 6, 2, 4, 5, 7, 5, 6, 2, 4];
        lp.a_matrix_.value_ = vec![5.0, -1.0, 1.0, 2.0, 5.0, 1.0, -1.0, 5.0, 7.0, 1.0, 4.0, 1.0, 5.0, -1.0];
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("solver", kIpxString);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("time_limit", 10);
        assert!(h.pass_model(lp) == HighsStatus::kOk);
        h.clear_solver();
        h.run();
        assert!(h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 185.875).abs() < 1e-6);

        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn test_3512() {
    let models = ["3512-feasible", "3512-solve-error", "3512-dual-cancellation"];
    let objectives = [-24.0, -499999991.0, -33.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("solver", kIpxString);
    for i_model in 0..models.len() {
        let filename = instance(&format!("{}.lp", models[i_model]));
        assert!(h.read_model(&filename) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(h.get_model_status() == HighsModelStatus::kOptimal);
        let objective = h.get_objective_value();
        let objective_error = (objective - objectives[i_model]).abs() / (1.0 + objective.abs());
        assert!(objective_error < 1e-8);
    }

    Highs::reset_thread_scheduler(true);
}
