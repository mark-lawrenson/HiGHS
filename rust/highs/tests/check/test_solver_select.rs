//! Port of `check/TestSolverSelect.cpp`.

use std::ffi::c_void;

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{kCallbackLogging, kHighsChooseString, kHighsInf, kHighsOffString};
use highs::lp_data::h_struct::*;
use highs::lp_data::highs_callback::{HighsCallbackFunctionType, HighsCallbackInput, HighsCallbackOutput};
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::h_const::HighsModelStatus;
use highs::lp_data::highs_status::HighsStatus;
use highs::lp_data::h_const::HighsLogType;
use highs::util::highs_available_memory::set_available_memory_bytes_for_testing;
use highs::util::highs_int::HighsInt;
use highs::util::highs_solver_select::*;
use highs::lp_data::h_const::MatrixFormat;

use crate::instance;

const dev_run: bool = false;

// minimize    f  =  x0 +  x1
// subject to              x1 <= 7
//             5 <=  x0 + 2x1 <= 15
//             6 <= 3x0 + 2x1
//             0 <= x0 <= 4; 1 <= x1
//
// Optimum: x0 = 0.5, x1 = 2.25, f = 2.75 (vertex where the second and
// third constraints are both tight).
fn example_lp() -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 1.0];
    lp.col_upper_ = vec![4.0, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, 5.0, 6.0];
    lp.row_upper_ = vec![7.0, 15.0, kHighsInf];
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 3.0, 1.0, 2.0, 2.0];
    lp
}

// Every value below was worked out by hand from example_lp()
#[test]
fn solver_select_features() {
    let lp = example_lp();
    let f = compute_lp_features(&lp);

    assert!(f.num_row == 3.0);
    assert!(f.num_col == 2.0);
    assert!(f.num_nz == 5.0);
    assert!(f.num_integer_col == 0.0);

    // Rows: x1<=7 (inequality), 5<=x0+2x1<=15 (ranged), 3x0+2x1>=6 (inequality)
    assert!(f.relative_num_equalities == 0.0);
    assert!((f.relative_num_inequalities - 2.0 / 3.0).abs() < 1e-12);
    assert!((f.relative_num_ranged_rows - 1.0 / 3.0).abs() < 1e-12);
    assert!(f.relative_num_free_rows == 0.0);

    // Columns: x0 in [0,4] (boxed), x1 in [1,inf) (singly bounded)
    assert!(f.relative_num_cols_without_upper == 0.5);
    assert!(f.relative_num_cols_without_lower == 0.0);
    assert!(f.relative_num_free_cols == 0.0);
    assert!(f.relative_num_boxed_cols == 0.5);
    assert!(f.relative_num_singly_bounded_cols == 0.5);
    assert!(f.relative_num_fixed_cols == 0.0);

    // |a_ij| = {1,1,2,2,3}: the two 1s and two 2s cluster, the 3 doesn't
    assert!(f.relative_num_almost_identical_nonzeros == 0.8);
    // c = {1,1}: identical
    assert!(f.relative_num_identical_obj_values == 1.0);
    // representative rhs per row = {7,15,6}: all distinct
    assert!(f.relative_num_identical_rhs_values == 0.0);

    assert!(f.max_abs_matrix_coefficient == 3.0);
    assert!(f.min_abs_matrix_coefficient == 1.0);
    assert!(f.relative_max_matrix_coefficient == 3.0);
    assert!(f.max_abs_obj_coefficient == 1.0);
    assert!(f.min_abs_obj_coefficient == 1.0);
    assert!(f.relative_max_obj_coefficient == 1.0);
    assert!(f.max_abs_rhs_value == 15.0);
    assert!(f.min_abs_rhs_value == 5.0);
    assert!(f.relative_max_rhs_value == 3.0);

    assert!((f.matrix_nonzero_density - 5.0 / 6.0).abs() < 1e-12);
    assert!(f.avg_nonzeros_per_col == 2.5);
    assert!((f.avg_nonzeros_per_row - 5.0 / 3.0).abs() < 1e-12);
    assert!(f.relative_num_dense_rows == 0.0);
    assert!(f.max_nonzeros_in_row == 2.0);
    assert!(f.max_nonzeros_in_col == 3.0);
}

// Every strategy x require_basis combination, via the real end-to-end
// solver="choose" dispatch in HighsSolve, solves example_lp() optimally
#[test]
fn solver_select_each_strategy_solves_optimally() {
    for strategy in [0, 1, 2, 3, 4, 5, 6, 7, 8] as [HighsInt; 9] {
        for require_basis in [false, true] {
            let info = format!("strategy {strategy}, require_basis {require_basis}");
            let mut highs = Highs::new();
            highs.set_option_value("output_flag", dev_run);
            highs.pass_model(example_lp());
            highs.set_option_value("solver", "choose");
            highs.set_option_value("solver_select_strategy", strategy);
            highs.set_option_value("solver_select_require_basis", require_basis);

            assert!(highs.run() == HighsStatus::kOk, "{info}");
            assert!(*highs.get_model_status() == HighsModelStatus::kOptimal, "{info}");
            assert!((highs.get_info().objective_function_value - 2.75).abs() < 1e-6, "{info}");
        }
    }
}

// Strategies 4, 5 and 6 choose their solver whatever the LP, even one
// smaller than strategies 1 and 2 send to dual simplex
#[test]
fn solver_select_forced_strategies() {
    let forced: [(HighsInt, HighsSolverSelect); 3] = [
        (4, HighsSolverSelect::kDualSimplex),
        (5, HighsSolverSelect::kIpx),
        (6, HighsSolverSelect::kHipo),
    ];
    for (strategy, solver) in forced {
        let info = format!("strategy {strategy}");
        assert!(
            select_solver(&example_lp(), SolverSelectStrategy::from_highs_int(strategy)) == solver,
            "{info}"
        );
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", dev_run);
        highs.pass_model(example_lp());
        highs.set_option_value("solver", "choose");
        highs.set_option_value("solver_select_strategy", strategy);
        assert!(highs.run() == HighsStatus::kOk, "{info}");
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal, "{info}");
        let ipm_ran = highs.get_info().ipm_iteration_count > 0;
        assert!(ipm_ran == (solver != HighsSolverSelect::kDualSimplex), "{info}");
    }
}

// In the MIP solver, IPM's iteration limit is a budget, after which simplex
// must continue rather than the LP end at the limit
#[test]
fn solver_select_ipm_iteration_limit() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    assert!(highs.read_model(&instance("adlittle.mps")) == HighsStatus::kOk);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("solver_select_strategy", 5);
    highs.set_option_value("solver_select_require_basis", true);
    highs.set_option_value("ipm_iteration_limit", 1);

    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_basis().valid);
    assert!(highs.get_info().simplex_iteration_count > 0);
}

// Highs::run skips presolve when there is a basis because it assumes
// that solver="choose" will use it, so selection must not discard it
#[test]
fn solver_select_keeps_warm_start() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(example_lp());
    highs.set_option_value("solver", "choose");
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("solver_select_strategy", 5);

    assert!(highs.run() == HighsStatus::kOk);
    assert!(highs.get_info().ipm_iteration_count > 0);
    assert!(highs.get_basis().valid);

    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_info().ipm_iteration_count == 0);
    assert!(highs.get_info().simplex_iteration_count == 0);
}

// The solve after postsolve starts from the postsolved basis, so selection
// must keep simplex
#[test]
fn solver_select_postsolve_keeps_basis() {
    let model_file = instance("adlittle.mps");
    let mut highs0 = Highs::new();
    highs0.set_option_value("output_flag", dev_run);
    assert!(highs0.read_model(&model_file) == HighsStatus::kOk);
    highs0.set_option_value("solver_select_strategy", 5);
    assert!(highs0.presolve() == HighsStatus::kOk);

    let mut highs1 = Highs::new();
    highs1.set_option_value("output_flag", dev_run);
    highs1.pass_model(highs0.get_presolved_lp().clone());
    assert!(highs1.run() == HighsStatus::kOk);
    assert!(highs1.get_basis().valid);

    let solution = highs1.get_solution().clone();
    let basis = highs1.get_basis().clone();
    assert!(highs0.postsolve_with_basis(&solution, &basis) == HighsStatus::kOk);
    assert!(*highs0.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs0.get_info().ipm_iteration_count <= 0);

    Highs::reset_thread_scheduler(true);
}

// Selected HiPO stops if it is predicted not to fit in memory, and IPX
// solves the LP instead. The stop is planned, so it is logged as a warning.
// HiPO is ported into the crate, so it is always available here: the C++
// test returns early when the build lacks it.
#[test]
fn solver_select_hipo_memory_uses_ipx() {
    struct Log {
        num_error: HighsInt,
        used_ipx: bool,
    }
    let mut log = Log { num_error: 0, used_ipx: false };
    let log_callback: HighsCallbackFunctionType = Box::new(
        |callback_type: i32,
         message: &str,
         data_out: &HighsCallbackOutput,
         data_in: &mut HighsCallbackInput,
         user_callback_data: *mut c_void| {
            // SAFETY: user_callback_data is &mut log, which outlives the run
            let log = unsafe { &mut *(user_callback_data as *mut Log) };
            if data_out.log_type == HighsLogType::kError {
                log.num_error += 1;
            }
            if message.contains("Selected HiPO ran out of memory, so use IPX") {
                log.used_ipx = true;
            }
        },
    );
    let mut highs = Highs::new();
    highs.set_option_value("log_to_console", dev_run);
    highs.set_callback(log_callback, &mut log as *mut Log as *mut c_void);
    highs.start_callback(kCallbackLogging);
    assert!(highs.read_model(&instance("adlittle.mps")) == HighsStatus::kOk);
    highs.set_option_value("solver_select_strategy", 6);
    set_available_memory_bytes_for_testing(1.0);
    let run_status = highs.run();
    set_available_memory_bytes_for_testing(-1.0);
    assert!(run_status == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(log.used_ipx);
    assert!(log.num_error == 0);

    Highs::reset_thread_scheduler(true);
}

// IPM only yields a basis via crossover, so if one is required and
// crossover is off, selection uses simplex
#[test]
fn solver_select_basis_needs_crossover() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(example_lp());
    highs.set_option_value("solver", "choose");
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("solver_select_strategy", 5);
    highs.set_option_value("run_crossover", kHighsOffString);

    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(!highs.get_basis().valid);

    highs.clear_solver();
    highs.set_option_value("solver_select_require_basis", true);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_basis().valid);
    assert!(highs.get_info().ipm_iteration_count == 0);
}

// Strategies 1 and 2 choose dual simplex for an LP below the fitted
// models' size threshold
#[test]
fn solver_select_small_model_uses_dual_simplex() {
    for strategy in [
        SolverSelectStrategy::kColsRowsNnz,
        SolverSelectStrategy::kRankedFeatures,
        SolverSelectStrategy::kIpxIfLarge,
        SolverSelectStrategy::kHipoIfLarge,
    ] {
        assert!(select_solver(&example_lp(), strategy) == HighsSolverSelect::kDualSimplex);
    }
}

// Without presolve, greenbea is above the size threshold of strategies 7
// and 8, so gets their IPM solver
#[test]
fn solver_select_ipm_if_large() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    assert!(highs.read_model(&instance("greenbea.mps")) == HighsStatus::kOk);
    let large = [
        (SolverSelectStrategy::kIpxIfLarge, HighsSolverSelect::kIpx),
        (SolverSelectStrategy::kHipoIfLarge, HighsSolverSelect::kHipo),
    ];
    for (strategy, solver) in large {
        assert!(select_solver(highs.get_lp(), strategy) == solver);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("solver_select_strategy", strategy as HighsInt);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(highs.get_info().ipm_iteration_count > 0);
        highs.clear_solver();
    }
}

// Strategy 5 chooses IPX for the root LP of these MIPs, so this runs
// IPM + crossover and then the whole tree from that basis, including the
// sub-MIPs, which make their own selections
#[test]
fn solver_select_mip_tree() {
    let mips: [(&str, f64); 3] = [("flugpl", 1201500.0), ("egout", 568.1007), ("bell5", 8966406.49)];
    for (name, optimum) in mips {
        let model_file = instance(&format!("{name}.mps"));
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", dev_run);
        assert!(highs.read_model(&model_file) == HighsStatus::kOk, "{name}");
        highs.set_option_value("solver_select_strategy", 5);
        assert!(highs.run() == HighsStatus::kOk, "{name}");
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal, "{name}");
        let info = highs.get_info();
        assert!((info.objective_function_value - optimum).abs() < 1e-4 * optimum, "{name}");
        assert!(info.max_integrality_violation <= 1e-6, "{name}");
        assert!(info.max_primal_infeasibility <= 1e-6, "{name}");
    }
}

// The fitted models index the feature vector, so a change of order
// needs them to be refitted
#[test]
fn solver_select_feature_order() {
    let expected: Vec<String> = [
        "num_row",
        "num_col",
        "num_nz",
        "num_integer_col",
        "relative_num_equalities",
        "relative_num_inequalities",
        "relative_num_ranged_rows",
        "relative_num_free_rows",
        "relative_num_cols_without_upper",
        "relative_num_cols_without_lower",
        "relative_num_free_cols",
        "relative_num_boxed_cols",
        "relative_num_singly_bounded_cols",
        "relative_num_fixed_cols",
        "relative_num_almost_identical_nonzeros",
        "relative_num_identical_obj_values",
        "relative_num_identical_rhs_values",
        "relative_max_matrix_coefficient",
        "relative_max_obj_coefficient",
        "relative_max_rhs_value",
        "max_abs_matrix_coefficient",
        "min_abs_matrix_coefficient",
        "max_abs_obj_coefficient",
        "min_abs_obj_coefficient",
        "max_abs_rhs_value",
        "min_abs_rhs_value",
        "matrix_nonzero_density",
        "avg_nonzeros_per_col",
        "avg_nonzeros_per_row",
        "relative_num_dense_rows",
        "max_nonzeros_in_row",
        "max_nonzeros_in_col",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(highs_lp_feature_names() == expected);
}

// Without presolve, greenbea is above the size threshold, so this walks
// each of the fitted trees
#[test]
fn solver_select_fitted_models_solve() {
    let model_file = instance("greenbea.mps");
    for strategy in [1, 2] as [HighsInt; 2] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", dev_run);
        assert!(highs.read_model(&model_file) == HighsStatus::kOk, "strategy {strategy}");
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("solver_select_strategy", strategy);
        assert!(highs.run() == HighsStatus::kOk, "strategy {strategy}");
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal, "strategy {strategy}");
        assert!(
            (highs.get_info().objective_function_value + 7.2555248130e7).abs() < 1.0,
            "strategy {strategy}"
        );
    }
}

// Presolve runs before selection, so must allow for IPM without
// crossover needing dual postsolve
#[test]
fn solver_select_ipm_without_crossover_presolve() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    assert!(highs.read_model(&instance("etamacro.mps")) == HighsStatus::kOk);
    highs.set_option_value("solver_select_strategy", 5);
    highs.set_option_value("run_crossover", kHighsOffString);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
}

// IPM can end optimal without crossover having run, which leaves no
// basis. If one is required, simplex must then find it, otherwise the
// MIP solver would select IPM again for each LP
#[test]
fn solver_select_basis_without_crossover() {
    let model_file = instance("etamacro.mps");
    for require_basis in [false, true] {
        let info = format!("require_basis {require_basis}");
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", dev_run);
        assert!(highs.read_model(&model_file) == HighsStatus::kOk, "{info}");
        highs.set_option_value("solver_select_strategy", 5);
        highs.set_option_value("run_crossover", kHighsChooseString);
        highs.set_option_value("solver_select_require_basis", require_basis);
        assert!(highs.run() != HighsStatus::kError, "{info}");
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal, "{info}");
        assert!(highs.get_info().ipm_iteration_count > 0, "{info}");
        if require_basis {
            assert!(highs.get_basis().valid, "{info}");
        }
    }
}

// With crossover off, IPM can end with "unbounded or infeasible". As the
// user did not ask for IPM, selection must not return that, or an error
#[test]
fn solver_select_ipm_infeasible_or_unbounded() {
    let models = [("galenet", HighsModelStatus::kInfeasible), ("gas11", HighsModelStatus::kUnbounded)];
    for (name, status) in models {
        for strategy in [5, 6] as [HighsInt; 2] {
            let info = format!("{name}, strategy {strategy}");
            let mut highs = Highs::new();
            highs.set_option_value("output_flag", dev_run);
            assert!(highs.read_model(&instance(&format!("{name}.mps"))) != HighsStatus::kError, "{info}");
            highs.set_option_value("presolve", kHighsOffString);
            highs.set_option_value("run_crossover", kHighsOffString);
            highs.set_option_value("solver_select_strategy", strategy);
            assert!(highs.run() != HighsStatus::kError, "{info}");
            assert!(*highs.get_model_status() == status, "{info}");
            // IPM can't tell that gas11 is unbounded, which is then accepted
            if name != "gas11" {
                continue;
            }
            highs.set_option_value("allow_unbounded_or_infeasible", true);
            highs.clear_solver();
            assert!(highs.run() == HighsStatus::kOk, "{info}");
            assert!(*highs.get_model_status() == HighsModelStatus::kUnboundedOrInfeasible, "{info}");
            assert!(highs.get_info().simplex_iteration_count == 0, "{info}");
        }
    }
}
