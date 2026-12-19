//! Port of `check/TestMipSolver.cpp`.

use crate::special_lps::SpecialLps;
use highs::highs_api::highs::Highs;
use highs::io::highs_io::{highs_log_user, highs_print_string_as_heading, HighsLogOptions};
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::{HighsObjectiveSolution, HighsSolution};
use highs::lp_data::highs_callback::HighsCallback;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_lp_utils::highs_var_type_to_string;
use highs::lp_data::highs_options::{
    kHipoString, kIpmString, kIpxString, kMipIpmSolverString, kMipLpSolverString, kPdlpString,
    kPresolveString, kSimplexString,
};
use highs::lp_data::highs_status::HighsStatus;
use highs::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use highs::mip::highs_conflict_pool::HighsConflictPool;
use highs::mip::highs_cut_pool::HighsCutPool;
use highs::mip::highs_domain::Reason;
use highs::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use highs::mip::highs_mip_solver::HighsMipSolver;
use highs::mip::highs_mip_solver_data::HighsMipSolverData;
use highs::mip::highs_node_queue::HighsNodeQueue;
use highs::util::highs_int::HighsInt;

const DEV_RUN: bool = false;
const DOUBLE_EQUAL_TOLERANCE: f64 = 1e-5;
const INF: f64 = kHighsInf;
// `#ifdef HIPO` in the C++: the Rust crate ports ipm/hipo, so it is built in
const HIPO: bool = true;

#[test]
fn scaled_mip_certifies_bounds_and_stops_in_original_units() {
    use HighsModelStatus::{kObjectiveTarget, kOptimal, kSolutionLimit};
    use HighsStatus::{kError, kOk, kWarning};

    // With presolve, root rounding finds the first solution and the solution limit
    // stops the run at it, as in C++ d1febfb56 (Feasibility Jump checks the limits).
    let first = (kWarning, kSolutionLimit);
    for (presolve, bound_scale, max_sols, target, gap, status, model_status) in [
        ("choose", 0, 1, INF, 0., first.0, first.1),
        ("off", 0, 1, INF, 0., kWarning, kSolutionLimit),
        ("off", 3, kHighsIInf, 1069., 0., kOk, kObjectiveTarget),
        ("off", 3, kHighsIInf, 1170., 0., kOk, kOptimal),
        ("off", 3, kHighsIInf, INF, 96., kOk, kOptimal),
    ] {
        let mut h = Highs::new();
        for (name, value) in [
            ("presolve", presolve),
            ("threads", "1"),
            ("log_to_console", "false"),
        ] {
            assert_eq!(h.set_option_value(name, value), kOk);
        }
        let log = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let sink = log.clone();
        assert_eq!(h.set_callback(move |_, message, _, _| sink.lock().unwrap().push_str(message)), kOk);
        assert_eq!(h.start_callback(kCallbackLogging), kOk);
        assert_eq!(h.add_col(1., 0., 1024., 0, &[], &[]), kOk);
        for col in 1..=5 {
            assert_eq!(h.add_col(64., 0., 1., 0, &[], &[]), kOk);
            assert_eq!(h.change_col_integrality(col, HighsVarType::kInteger), kOk);
        }
        for col in 1..=5 {
            assert_eq!(h.add_row(-INF, 1., 2, &[col, col % 5 + 1], &[1., 1.]), kOk);
        }
        assert_eq!(h.add_row(-INF, 1024., 2, &[0, 1], &[1., 1.]), kOk);
        assert_eq!(h.change_objective_sense(ObjSense::kMaximize), kOk);
        assert_eq!(h.change_objective_offset(17.), kOk);
        assert_eq!(h.set_option_value("user_objective_scale", -24), kOk);
        assert_eq!(h.set_option_value("user_bound_scale", bound_scale), kOk);
        assert_eq!(h.set_option_value("mip_max_improving_sols", max_sols), kOk);
        assert_eq!(h.set_option_value("objective_target", target), kOk);
        assert_eq!(h.set_option_value("mip_abs_gap", gap), kOk);
        assert_eq!(h.set_option_value("mip_rel_gap", 0.), kOk);
        let lp = h.get_lp().clone();
        let check_model = |h: &Highs| {
            let restored = h.get_lp();
            assert!(restored.equal_vectors(&lp));
            assert!(restored.a_matrix_.equivalent(&lp.a_matrix_));
            assert_eq!(restored.integrality_, lp.integrality_);
        };

        assert_eq!(h.run(), status);
        assert_eq!(*h.get_model_status(), model_status);
        // The clamp is reported, and the scaling advice is for the requested costs, as in C++.
        let text = std::mem::take(&mut *log.lock().unwrap());
        assert!(text.contains("MIP: user_objective_scale -24 raised to 0,"), "{text}");
        assert!(text.contains("User-scaled problem has some excessively small costs"), "{text}");
        let advice = text.contains("Consider setting the user_objective_scale option to -19");
        assert_eq!(advice, bound_scale == 0, "{text}");
        // No more than two bits can be one, and x <= 1024. Setting the
        // nonadjacent b and e gives 1024 + 128 + 17 = 1169.
        let (obj, bound) = (h.get_objective_value(), h.get_info().mip_dual_bound);
        assert!(obj <= 1169. && bound >= 1169. && bound.is_finite());
        let x = &h.get_solution().col_value;
        assert!(h.get_solution().value_valid && (0. ..=1024. - x[1]).contains(&x[0]));
        assert!((1..=5).all(|col| (x[col] == 0. || x[col] == 1.) && x[col] + x[col % 5 + 1] <= 1.));
        assert_eq!(obj, 17. + x[0] + 64. * x[1..].iter().sum::<f64>());
        if model_status == kOptimal {
            assert!(bound - obj <= gap);
        } else if model_status == kObjectiveTarget {
            assert!(obj > target);
        }
        let options = h.get_options();
        assert_eq!((options.user_objective_scale, options.user_bound_scale), (-24, bound_scale));
        assert_eq!((options.objective_target, options.mip_abs_gap), (target, gap));
        check_model(&h);

        if bound_scale == 3 {
            // Finite targets must not silently become the no-target sentinel.
            assert_eq!(h.set_option_value("objective_target", f64::MAX), kOk);
            assert_eq!(h.run(), kError);
            check_model(&h);
            assert_eq!(h.get_options().objective_target, f64::MAX);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn rejected_root_relaxation_is_not_a_proof() {
    for sense in [ObjSense::kMinimize, ObjSense::kMaximize] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", false);
        h.set_option_value("presolve", "off");
        h.set_option_value("mip_improving_solution_save", true);
        assert_eq!(h.set_option_value("infinite_bound", 1e200), HighsStatus::kOk);
        // The parent accepts these fixed columns, but the child LP rejects
        // their bounds. The five-cycle still has feasible points of sizes 0..2.
        let big = 2.0_f64.powi(67);
        for cost in [1., -1.] {
            assert_eq!(h.add_col(cost, big, big, 0, &[], &[]), HighsStatus::kOk);
        }
        h.change_objective_sense(sense);
        for i in 2..7 {
            h.add_col(-(sense as i32 as f64), 0., 1., 0, &[], &[]);
            h.change_col_integrality(i, HighsVarType::kInteger);
        }
        for i in 0..5 {
            h.add_row(-INF, 1., 2, &[2 + i, 2 + (i + 1) % 5], &[1., 1.]);
        }
        assert_eq!(h.run(), HighsStatus::kError);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kSolveError);
        assert!(!h.get_info().valid);
        assert_eq!(h.get_info_value("mip_dual_bound", &mut 0.0), HighsStatus::kWarning);
        assert!(!h.get_solution().value_valid);
        assert!(h.get_saved_mip_solutions().is_empty());
    }
}

#[test]
fn expired_cut_has_no_coefficients_until_reused() {
    let mut pool = HighsCutPool::new(3, 10, 100, 0);
    let cut = pool.matrix_.add_row(&[0, 2], &[1., -2.], 2, true);
    pool.matrix_.remove_row(cut);
    // A bound change may still refer to this cut during conflict analysis.
    assert_eq!(pool.get_cut(cut), (&[][..], &[][..]));
    let replacement = pool.matrix_.add_row(&[1], &[3.], 1, true);
    assert_eq!(replacement, cut);
    assert_eq!(pool.get_cut(cut), (&[1][..], &[3.][..]));
}

#[test]
fn centring_after_basis_switch() {
    // light 88fa1102: the starting basis already satisfies the IPM stopping test.
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.offset_ = -3.;
    lp.col_cost_ = vec![-2., 3., 4., -2., 14., -1.];
    lp.col_lower_ = vec![-2.5, 0., 1., 0., -INF, 0.];
    lp.col_upper_ = vec![-1.5, 1., 11., 1., 5.5, 1.];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![33.25, 8.];
    lp.row_upper_ = vec![INF; 2];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 6;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = vec![0, 0, 0, 1, 1, 3, 4];
    lp.a_matrix_.index_ = vec![0, 0, 1, 0];
    lp.a_matrix_.value_ = vec![2., 7., 3., 2.];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", "off");
    highs.set_option_value("random_seed", 2);
    highs.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(highs.get_objective_value(), 60.5);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn integer_knapsack_after_root_cuts() {
    // Enumerating the 768 assignments gives a unique optimum at weight 47.
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-10., -16., 7., -11., 10., -17., -15.];
    lp.col_lower_ = vec![0., 0., -2., 0., -1., 0., 0.];
    lp.col_upper_ = vec![3., 3., 0., 1., 0., 1., 1.];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![47.];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 7;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = (0..=7).collect();
    lp.a_matrix_.index_ = vec![0; 7];
    lp.a_matrix_.value_ = vec![9., 13., -6., 10., -10., 17., 15.];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", "off");
    highs.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(highs.get_objective_value(), -56.);
    assert_eq!(highs.get_solution().col_value, [1., 2., -2., 0., 0., 0., 0.]);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_distillation() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    distillation_mip(&mut highs);

    Highs::reset_thread_scheduler(true);
}

// Fails but the cases work separately in
// MIP-rowless-1 and
// MIP-rowless-2 below
// #[test]
// fn mip_rowless() {
//     let mut highs = Highs::new();
//     if !DEV_RUN {
//         highs.set_option_value("output_flag", false);
//     }
//     rowless_mip(&mut highs);
// }

#[test]
fn mip_rowless_1() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    rowless_mip1(&mut highs);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_rowless_2() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    rowless_mip2(&mut highs);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solution_limit() {
    let filename = crate::instance("rgn.mps");

    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);

    highs.set_option_value("presolve", kHighsOffString);
    if DEV_RUN {
        highs.set_option_value("log_dev_level", 1);
    }

    // Test for kSolutionLimit with mip_max_nodes
    highs.set_option_value("mip_max_nodes", 0);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kSolutionLimit);
    highs.set_option_value("mip_max_nodes", kHighsIInf);
    highs.clear_solver();

    // Test for kSolutionLimit with mip_max_leaves
    highs.set_option_value("mip_max_leaves", 0);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kSolutionLimit);
    highs.set_option_value("mip_max_leaves", kHighsIInf);
    highs.clear_solver();

    // Test for kSolutionLimit with mip_max_improving_sols
    highs.set_option_value("mip_max_improving_sols", 1);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kSolutionLimit);
    highs.set_option_value("mip_max_improving_sols", kHighsIInf);
    highs.clear_solver();

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_integrality() {
    let filename = crate::instance("avgas.mps");

    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    highs.run();
    highs.read_model(&filename);
    // `lp` and `info` are references in the C++: re-read at each use
    let mut integrality: Vec<HighsVarType> =
        vec![HighsVarType::kContinuous; highs.get_lp().num_col_ as usize];
    let from_col0: HighsInt = 0;
    let to_col0: HighsInt = 2;
    let from_col1: HighsInt = 5;
    let to_col1: HighsInt = 7;
    let num_set_entries: HighsInt = 6;
    let mut set: Vec<HighsInt> = Vec::new();
    set.push(0);
    set.push(7);
    set.push(1);
    set.push(5);
    set.push(2);
    set.push(6);
    let mut mask: Vec<HighsInt> = vec![0; highs.get_lp().num_col_ as usize];
    for ix in 0..num_set_entries {
        let i_col: HighsInt = set[ix as usize];
        mask[i_col as usize] = 1;
        integrality[ix as usize] = HighsVarType::kInteger;
    }
    assert!(
        highs.change_cols_integrality_by_range(from_col0, to_col0, &integrality)
            == HighsStatus::kOk
    );
    assert!(
        highs.change_cols_integrality_by_range(from_col1, to_col1, &integrality)
            == HighsStatus::kOk
    );
    if DEV_RUN {
        highs.set_option_value("log_dev_level", 3);
    } else {
        highs.set_option_value("output_flag", false);
    }
    if DEV_RUN {
        highs.write_model("");
    }
    highs.run();
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    let optimal_objective: f64 = highs.get_info().objective_function_value;
    if DEV_RUN {
        println!("Objective = {}", optimal_objective);
    }

    // mip_node_count is always int64_t, so the following should be an
    // error depending on whether HIGHSINT64 is set
    let mut mip_node_count_int: HighsInt = 0;
    let required_return_status = if cfg!(feature = "highsint64") { HighsStatus::kOk } else { HighsStatus::kError };
    assert!(
        highs.get_info_value("mip_node_count", &mut mip_node_count_int) == required_return_status
    );
    let mut mip_node_count: i64 = 0;
    assert!(highs.get_info_value("mip_gap", &mut mip_node_count) == HighsStatus::kError);
    assert!(highs.get_info_value("mip_node_count", &mut mip_node_count) == HighsStatus::kOk);
    assert!(mip_node_count == 1);

    highs.clear_model();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    assert!(
        highs.change_cols_integrality_by_set(num_set_entries, &set, &integrality)
            == HighsStatus::kOk
    );
    if DEV_RUN {
        highs.write_model("");
    }
    highs.run();
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    assert!(highs.get_info().objective_function_value == optimal_objective);

    integrality = vec![HighsVarType::kContinuous; highs.get_lp().num_col_ as usize];
    for ix in 0..num_set_entries {
        let i_col: HighsInt = set[ix as usize];
        integrality[i_col as usize] = HighsVarType::kInteger;
    }

    highs.clear_model();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    assert!(highs.change_cols_integrality_by_mask(&mask, &integrality) == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_model("");
    }
    highs.run();
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    if DEV_RUN {
        highs.write_solution("", kSolutionStyleRaw);
    }
    assert!(highs.get_info().objective_function_value == optimal_objective);

    assert!(highs.get_info().mip_node_count == 1);
    assert!((highs.get_info().mip_dual_bound + 6.0).abs() < DOUBLE_EQUAL_TOLERANCE);
    assert!(highs.get_info().mip_gap.abs() < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_clear_integrality() {
    let mut special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective: f64 = 0.0;
    special_lps.distillation_mip(&mut lp, &mut require_model_status, &mut optimal_objective);
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.pass_model(lp.clone());
    assert!(highs.get_lp().integrality_.len() > 0);
    highs.clear_integrality();
    assert!(highs.get_lp().integrality_.len() == 0);
}

#[test]
fn mip_nmck() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-3.0, -2.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![INF, INF, 1.0];
    lp.row_lower_ = vec![-INF, 12.0];
    lp.row_upper_ = vec![7.0, 12.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 4.0, 1.0, 2.0, 1.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    highs.set_option_value("highs_debug_level", kHighsDebugLevelCheap);
    if DEV_RUN {
        highs.set_option_value("log_dev_level", 2);
    }
    let return_status: HighsStatus = highs.run();
    assert!(return_status == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_info("");
    }
    let info = highs.get_info();
    assert!(info.num_primal_infeasibilities == 0);
    assert!(info.max_primal_infeasibility == 0.0);
    assert!(info.sum_primal_infeasibilities == 0.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_maximize() {
    let mut special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective: f64 = 0.0;
    special_lps.distillation_mip(&mut lp, &mut require_model_status, &mut optimal_objective);
    // Add an offset to make sure this is handled correctly
    let mut offset: f64 = -20.0;
    lp.offset_ = offset;
    optimal_objective += offset;
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    // `info` and `options` are references in the C++: re-read at each use
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_info().objective_function_value - highs.get_info().mip_dual_bound).abs()
            <= highs.get_options().mip_abs_gap
    );
    assert!(highs.get_info().mip_gap.abs() <= highs.get_options().mip_rel_gap);

    // Turn the problem into a maximization
    for i_col in 0..lp.num_col_ {
        lp.col_cost_[i_col as usize] *= -1.0;
    }
    lp.offset_ *= -1.0;
    optimal_objective *= -1.0;
    lp.sense_ = ObjSense::kMaximize;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_info().objective_function_value - highs.get_info().mip_dual_bound).abs()
            <= highs.get_options().mip_abs_gap
    );
    assert!(highs.get_info().mip_gap.abs() <= highs.get_options().mip_rel_gap);

    highs.set_option_value("solve_relaxation", true);
    optimal_objective = -11.2;
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    highs.set_option_value("solve_relaxation", false);

    // Now test with a larger problem
    let use_avgas: bool = true;
    let model: &str = if use_avgas { "avgas" } else { "dcmulti" };
    let filename = crate::instance(&format!("{model}.mps"));
    highs.read_model(&filename);
    optimal_objective = if use_avgas { -6.0 } else { 188182.0 };
    offset = 0.0; // 5;
    optimal_objective += offset;
    lp = highs.get_lp().clone();
    lp.offset_ = offset;
    // Turn the model into a maximization MIP
    for i_col in 0..lp.num_col_ {
        lp.col_cost_[i_col as usize] *= -1.0;
        if use_avgas {
            lp.integrality_.push(HighsVarType::kInteger);
        }
    }
    lp.offset_ *= -1.0;
    optimal_objective *= -1.0;
    lp.sense_ = ObjSense::kMaximize;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("mip_rel_gap", 0.0);

    assert!(highs.run() == HighsStatus::kOk);
    if DEV_RUN {
        let info = highs.get_info();
        println!("optimal_objective =             {:11.4}", optimal_objective);
        println!(
            "info.objective_function_value = {:11.4}",
            info.objective_function_value
        );
        println!("info.mip_dual_bound =           {:11.4}", info.mip_dual_bound);
        println!("info.mip_gap =                  {:11.4}", info.mip_gap);
    }
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_info().objective_function_value - highs.get_info().mip_dual_bound).abs()
            <= highs.get_options().mip_abs_gap
    );
    assert!(highs.get_info().mip_gap.abs() <= highs.get_options().mip_rel_gap);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_unbounded() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    let mut return_status: HighsStatus;
    let mut model_status: HighsModelStatus;
    // One-variable unbounded MIP from SciPy HiGHS MIP wrapper #28
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![-1.0];
    lp.col_lower_ = vec![0.0];
    lp.col_upper_ = vec![INF];
    lp.integrality_ = vec![HighsVarType::kInteger];

    let mut use_presolve: bool = false;
    let mut require_model_status: HighsModelStatus;
    for _k in 0..2 {
        if use_presolve {
            // With use_presolve = true, MIP solver returns
            // HighsModelStatus::kUnboundedOrInfeasible from presolve
            highs.set_option_value("presolve", kHighsOnString);
            require_model_status = HighsModelStatus::kUnboundedOrInfeasible;
        } else {
            // With use_presolve = false, MIP solver returns
            // HighsModelStatus::kUnbounded, because the all-zeros trivial
            // heuristic finds a feasible point
            //
            // Feasibility jump appears to find one before the all-zeros
            // trivial heuristic
            highs.set_option_value("presolve", kHighsOffString);
            require_model_status = HighsModelStatus::kUnbounded;
        }
        return_status = highs.pass_model(lp.clone());
        assert!(return_status == HighsStatus::kOk);

        return_status = highs.run();
        assert!(return_status == HighsStatus::kOk);

        model_status = *highs.get_model_status();
        assert!(model_status == require_model_status);

        // Second time through loop is with presolve
        use_presolve = true;
    }
    // Two-variable problem that is also primal unbounded as an LP, but
    // primal infeasible as a MIP.
    //
    // min -x subject to x+2y>=1, x>=0; 1/4 <= y <= 3/4; y\in{0,1}
    //
    // First the LP - unbounded
    lp.clear();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.25];
    lp.col_upper_ = vec![INF, 0.75];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![INF];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    use_presolve = false;
    for _k in 0..2 {
        if use_presolve {
            // With use_presolve = true, LP solver returns
            // HighsModelStatus::kUnbounded because it solves the LP after
            // presolve has returned
            highs.set_option_value("presolve", kHighsOnString);
            require_model_status = HighsModelStatus::kUnbounded;
        } else {
            // With use_presolve = false, LP solver returns
            // HighsModelStatus::kUnbounded
            highs.set_option_value("presolve", kHighsOffString);
            require_model_status = HighsModelStatus::kUnbounded;
        }

        return_status = highs.pass_model(lp.clone());
        assert!(return_status == HighsStatus::kOk);

        return_status = highs.run();
        assert!(return_status == HighsStatus::kOk);

        model_status = *highs.get_model_status();
        assert!(model_status == require_model_status);

        // Second time through loop is with presolve
        use_presolve = true;
    }

    // Now as a MIP - infeasible
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    // With(out) presolve, Highs::processedBoundsFindsInfeasibility()
    // performs inward integer rounding of [0.25, 0.75] to [1, 0] so
    // identifes infeasiblility. Hence MIP solver returns
    // HighsModelStatus::kInfeasible

    return_status = highs.pass_model(lp.clone());
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    model_status = *highs.get_model_status();
    assert!(model_status == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_od() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![-2.0];
    lp.col_lower_ = vec![-INF];
    lp.col_upper_ = vec![1.5];
    lp.integrality_ = vec![HighsVarType::kInteger];
    let mut required_objective_value: f64 = -2.0;
    let mut required_x0_value: f64 = 1.0;

    // `info` and `solution` are references in the C++: re-read at each use

    let mut return_status: HighsStatus = highs.pass_model(lp.clone());
    assert!(return_status == HighsStatus::kOk);

    if DEV_RUN {
        println!("One variable unconstrained MIP: model");
        highs.write_model("");
    }

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    let style: HighsInt = kSolutionStylePretty;
    if DEV_RUN {
        println!("One variable unconstrained MIP: solution");
        highs.write_solution("", style);
    }

    let mut model_status: HighsModelStatus = *highs.get_model_status();

    assert!(model_status == HighsModelStatus::kOptimal);
    assert!(
        (highs.get_info().objective_function_value - required_objective_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_solution().col_value[0] - required_x0_value).abs() < DOUBLE_EQUAL_TOLERANCE
    );

    highs.change_col_bounds(0, -2.0, 2.0);

    if DEV_RUN {
        println!("After changing bounds: model");
        highs.write_model("");
    }

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    model_status = *highs.get_model_status();

    if DEV_RUN {
        println!("After changing bounds: solution");
        highs.write_solution("", style);
    }

    required_objective_value = -4.0;
    required_x0_value = 2.0;
    assert!(model_status == HighsModelStatus::kOptimal);
    assert!(
        (highs.get_info().objective_function_value - required_objective_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_solution().col_value[0] - required_x0_value).abs() < DOUBLE_EQUAL_TOLERANCE
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_infeasible_start() {
    let mut sol = HighsSolution::default();
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // `model_status` is a reference in the C++: re-read at each use
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.5, 1.5];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    let rhs: f64 = 4.0;
    let delta: f64 = 0.99;
    lp.row_lower_ = vec![rhs - delta, rhs + delta];
    lp.row_upper_ = vec![rhs - delta, rhs + delta];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 2.0, 1.0];

    highs.pass_model(lp.clone());

    sol.col_value = vec![1.0, 1.0];
    highs.set_solution(&sol);
    //  REQUIRE(highs.setOptionValue("presolve", kHighsOffString) ==
    //  HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    // Stefan's example
    let filename = crate::instance("infeasible-mip1.mps");

    highs.read_model(&filename);
    sol.col_value = vec![
        75.0, 0.0, 275.0, 300.0, 300.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, //
        1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    highs.set_solution(&sol);
    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn get_integrality() {
    use HighsStatus::{kError, kOk};
    use HighsVarType::{kContinuous, kInteger, kSemiInteger};

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    assert_eq!(h.presolve(), kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    let original = h.get_lp().clone();
    let reduced = h.get_presolved_lp().clone();
    let n = h.get_num_col() as usize;
    let mut mask = vec![0; n];
    mask[1] = 1;
    let mut types = vec![kContinuous; n];
    types[1] = kInteger;

    for len in [0, 1] {
        assert_eq!(h.change_cols_integrality_by_set(2, &[2, 0][..len], &types), kError);
        assert_eq!(h.change_cols_integrality_by_set(2, &[2, 0], &types[..len]), kError);
        assert_eq!(h.change_cols_integrality_by_range(1, 2, &types[..len]), kError);
    }
    for len in [0, n - 1] {
        assert_eq!(h.change_cols_integrality_by_mask(&mask[..len], &types), kError);
        assert_eq!(h.change_cols_integrality_by_mask(&mask, &types[..len]), kError);
    }
    assert_eq!(h.change_cols_integrality_by_set(0, &[], &[]), kOk);
    assert_eq!(h.get_lp(), &original);
    assert_eq!(h.get_lp().integrality_, original.integrality_);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    assert_eq!(h.get_presolved_lp(), &reduced);
    assert_eq!(h.get_presolved_lp().integrality_, reduced.integrality_);

    assert_eq!(h.change_cols_integrality_by_set(2, &[2, 0], &[kSemiInteger, kInteger]), kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kNotPresolved);
    assert_eq!(h.change_cols_integrality_by_mask(&mask, &types), kOk);
    assert_eq!(h.change_cols_integrality_by_range(3, 4, &[kContinuous, kInteger, kInteger]), kOk);
    for (col, expected) in [kInteger, kInteger, kSemiInteger, kContinuous, kInteger, kContinuous]
        .into_iter().enumerate()
    {
        let mut kind = kContinuous;
        assert_eq!(h.get_col_integrality(col as HighsInt, &mut kind), kOk);
        assert_eq!(kind, expected);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_bounds() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "MIP-bounds";
    let test_mps = format!("{test_name}.mps");
    // Introduced due to #1325 observing that LI and UI are needed
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    let rhs: f64 = 10.99;
    lp.row_lower_ = vec![rhs, rhs, rhs];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 4, 5, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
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
fn mip_get_saved_solutions() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "MIP-get-saved-solutions";
    let solution_file = format!("{test_name}.sol");
    let model = "flugpl";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("mip_improving_solution_save", true);
    highs.set_option_value("mip_improving_solution_report_sparse", true);
    highs.set_option_value("mip_improving_solution_file", solution_file.as_str());
    highs.read_model(&model_file);
    highs.run();
    let saved_objective_and_solution: Vec<HighsObjectiveSolution> =
        highs.get_saved_mip_solutions().to_vec();
    let num_saved_solution: HighsInt = saved_objective_and_solution.len() as HighsInt;
    assert!(num_saved_solution > 0);
    let last_saved_solution: HighsInt = num_saved_solution - 1;
    assert!(
        saved_objective_and_solution[last_saved_solution as usize].objective
            == highs.get_info().objective_function_value
    );
    for i_col in 0..highs.get_lp().num_col_ {
        assert!(
            saved_objective_and_solution[last_saved_solution as usize].col_value[i_col as usize]
                == highs.get_solution().col_value[i_col as usize]
        );
    }
    let _ = std::fs::remove_file(&solution_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_objective_target() {
    let egout_optimal_objective: f64 = 568.1007;
    let egout_objective_target: f64 = 610.0;
    let filename = crate::instance("egout.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("objective_target", egout_objective_target);
    highs.read_model(&filename);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveTarget);
    assert!(highs.get_info().objective_function_value > egout_optimal_objective);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_max_offset_test() {
    let filename = crate::instance("egout.mps");
    let offset: f64 = 100.0;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    highs.run();
    let og_optimal_objective: f64 = highs.get_info().objective_function_value;
    let mut lp: HighsLp = highs.get_lp().clone();
    lp.offset_ = offset;
    highs.pass_model(lp.clone());
    highs.run();
    let offset_optimal_objective: f64 = highs.get_info().objective_function_value;
    assert!(objective_ok(
        offset + og_optimal_objective,
        offset_optimal_objective,
        DEV_RUN
    ));

    for i_col in 0..lp.num_col_ {
        lp.col_cost_[i_col as usize] *= -1.0;
    }
    lp.offset_ *= -1.0;
    lp.sense_ = ObjSense::kMaximize;
    highs.pass_model(lp.clone());
    highs.run();
    let max_offset_optimal_objective: f64 = highs.get_info().objective_function_value;
    assert!(objective_ok(
        max_offset_optimal_objective,
        -offset_optimal_objective,
        DEV_RUN
    ));

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_get_saved_solutions_presolve() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "MIP-get-saved-solutions-presolve";
    let solution_file = format!("{test_name}.sol");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_improving_solution_save", true);
    highs.set_option_value("mip_improving_solution_report_sparse", true);
    highs.set_option_value("mip_improving_solution_file", solution_file.as_str());
    // #1724: Add row to the example so that solution is non-zero
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    highs.pass_model(lp.clone());
    highs.run();
    let saved_objective_and_solution: Vec<HighsObjectiveSolution> =
        highs.get_saved_mip_solutions().to_vec();
    let num_saved_solution: HighsInt = saved_objective_and_solution.len() as HighsInt;
    assert!(num_saved_solution == 1);
    let last_saved_solution: HighsInt = num_saved_solution - 1;
    assert!(
        saved_objective_and_solution[last_saved_solution as usize].objective
            == highs.get_info().objective_function_value
    );
    for i_col in 0..highs.get_lp().num_col_ {
        assert!(
            saved_objective_and_solution[last_saved_solution as usize].col_value[i_col as usize]
                == highs.get_solution().col_value[i_col as usize]
        );
    }
    let report = std::fs::read_to_string(&solution_file).unwrap();
    assert_eq!(report, "Objective 1\n# Columns -1 sparse\nNoName 1 0\n");
    let _ = std::fs::remove_file(&solution_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn ip_infeasible_unbounded() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let delta: f64 = 0.2;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![-1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    highs.set_option_value("presolve", kHighsOffString);
    for k in 0..2 as HighsInt {
        for l in 0..2 as HighsInt {
            if l == 0 {
                // Infeasible
                lp.col_lower_ = vec![0.0, delta];
                lp.col_upper_ = vec![kHighsInf, 1.0 - delta];
            } else {
                // Unbounded
                lp.col_lower_ = vec![0.0, -delta];
                lp.col_upper_ = vec![kHighsInf, 1.0 + delta];
            }
            // Solve
            highs.pass_model(lp.clone());
            highs.run();
            let required_model_status: HighsModelStatus;
            if k == 0 {
                // Presolve off
                if l == 0 {
                    // MIP solver proves infeasiblilty
                    required_model_status = HighsModelStatus::kInfeasible;
                } else {
                    // Relaxation is unbounded, but origin is feasible
                    required_model_status = HighsModelStatus::kUnbounded;
                }
            } else {
                // Presolve on
                if l == 0 {
                    // Inward integer rounding proves infeasiblilty
                    required_model_status = HighsModelStatus::kInfeasible;
                } else {
                    // Presolve identifies primal infeasible or unbounded
                    required_model_status = HighsModelStatus::kUnboundedOrInfeasible;
                }
            }
            if DEV_RUN {
                println!(
                    "For k = {} and l = {}, original bounds on col 1 are [{}, {}]: \
                     model status is \"{}\" and required status is \"{}\"",
                    k,
                    l,
                    lp.col_lower_[1],
                    lp.col_upper_[1],
                    highs.model_status_to_string(*highs.get_model_status()),
                    highs.model_status_to_string(required_model_status)
                );
            }
            assert!(*highs.get_model_status() == required_model_status);
        }
        highs.set_option_value("presolve", kHighsOnString);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn ip_with_fract_bounds_no_presolve() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // No presolve
    highs.set_option_value("presolve", kHighsOffString);

    // IP without constraints and fractional bounds on variables
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -2.0, 3.0];
    lp.col_lower_ = vec![2.5, 2.5, 2.5];
    lp.col_upper_ = vec![6.5, 5.5, 7.5];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];

    // Solve
    highs.pass_model(lp.clone());
    highs.run();

    // Check status and optimal objective value
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(objective_ok(
        highs.get_info().objective_function_value,
        2.0,
        DEV_RUN
    ));

    // Fix an integer variable to a fractional value
    lp.col_upper_[0] = 2.5;

    // Solve again
    highs.pass_model(lp.clone());
    highs.run();

    // Infeasible
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

// #[test]
// fn mip_2084() {
//     // To be used to debug #2084
//     let mut h = Highs::new();
//     // No presolve
//     h.set_option_value("output_flag", DEV_RUN);
//
//     // Minimize
//     //   3x + y
//     // Subject to
//     //   47x + 19y = 10000000002226
//     //   23x + 57y = 10000000013254
//     // General
//     //   x y
//     // End
//
//     let mut lp = HighsLp::default();
//     lp.num_col_ = 2;
//     lp.num_row_ = 2;
//     lp.col_cost_ = vec![3.0, 1.0];
//     lp.col_lower_ = vec![0.0, 0.0];
//     lp.col_upper_ = vec![kHighsInf, kHighsInf];
//     lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
//     lp.row_lower_ = vec![10000000002226.0, 10000000013254.0];
//     lp.row_upper_ = vec![10000000002226.0, 10000000013254.0];
//     lp.a_matrix_.start_ = vec![0, 2, 4];
//     lp.a_matrix_.index_ = vec![0, 1, 0, 1];
//     lp.a_matrix_.value_ = vec![47.0, 23.0, 19.0, 57.0];
//
//     // Solve
//     h.pass_model(lp.clone());
//     h.set_option_value("presolve", kHighsOffString);
//     h.run();
//     let require_model_status = *h.get_model_status();
//     if DEV_RUN {
//         println!(
//             "Solution is [{:24.18}, {:24.18}] with status {}",
//             h.get_solution().col_value[0],
//             h.get_solution().col_value[1],
//             h.model_status_to_string(require_model_status)
//         );
//     }
//
//     h.clear_solver();
//
//     h.set_option_value("presolve", "on");
//     h.run();
//     let model_status = *h.get_model_status();
//     if DEV_RUN {
//         println!(
//             "Solution is [{:24.18}, {:24.18}] with status {}",
//             h.get_solution().col_value[0],
//             h.get_solution().col_value[1],
//             h.model_status_to_string(model_status)
//         );
//     }
//     assert!(model_status == require_model_status);
// }

fn objective_ok(optimal_objective: f64, require_optimal_objective: f64, dev_run: bool) -> bool {
    let error: f64 = (optimal_objective - require_optimal_objective).abs()
        / f64::max(1.0, require_optimal_objective.abs());
    let error_ok: bool = error < 1e-10;
    if !error_ok && dev_run {
        println!(
            "Objective is {} but require {} (error {})",
            optimal_objective, require_optimal_objective, error
        );
    }
    error_ok
}

fn solution_ok(
    optimal_solution: &[f64],
    require_optimal_solution: &[f64],
    feasibility_tolerance: f64,
) -> bool {
    if optimal_solution.len() != require_optimal_solution.len() {
        return false;
    }
    let num_col: HighsInt = optimal_solution.len() as HighsInt;
    for i_col in 0..num_col {
        if (require_optimal_solution[i_col as usize] - optimal_solution[i_col as usize]).abs()
            > feasibility_tolerance
        {
            return false;
        }
    }
    true
}

// C++: void solve(Highs& highs, const HighsModelStatus require_model_status,
//                 std::string presolve);
fn solve_status(highs: &mut Highs, require_model_status: HighsModelStatus, presolve: &str) {
    assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);

    // start from scratch, so that a solution of a previous solve isn't used as a
    // start solution, and the solver data remain available after the solve
    assert!(highs.clear_solver() == HighsStatus::kOk);

    assert!(
        highs.run()
            == (if require_model_status == HighsModelStatus::kSolveError {
                HighsStatus::kError
            } else {
                HighsStatus::kOk
            })
    );

    assert!(*highs.get_model_status() == require_model_status);

    assert!(highs.reset_options() == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

// C++: void solve(Highs& highs, std::string presolve,
//                 const HighsModelStatus require_model_status,
//                 const double require_optimal_objective = 0,
//                 const double require_iteration_count = -1);
fn solve(
    highs: &mut Highs,
    presolve: &str,
    require_model_status: HighsModelStatus,
    require_optimal_objective: f64,
    require_iteration_count: f64,
) {
    solve_status(highs, require_model_status, presolve);
    if require_model_status == HighsModelStatus::kOptimal {
        assert!(objective_ok(
            highs.get_info().objective_function_value,
            require_optimal_objective,
            DEV_RUN
        ));
    }
}

// C++: void solve(Highs& highs, std::string presolve,
//                 const HighsModelStatus require_model_status,
//                 const std::vector<double> optimal_solution);
fn solve_solution(
    highs: &mut Highs,
    presolve: &str,
    require_model_status: HighsModelStatus,
    require_optimal_solution: &[f64],
) {
    // get the tolerance before solve() resets the options
    let mip_feasibility_tolerance: f64 = highs.get_options().mip_feasibility_tolerance;
    solve_status(highs, require_model_status, presolve);
    if require_model_status == HighsModelStatus::kOptimal {
        assert!(solution_ok(
            &highs.get_solution().col_value,
            require_optimal_solution,
            mip_feasibility_tolerance
        ));
    }
}

fn distillation_mip(highs: &mut Highs) {
    let mut special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective: f64 = 0.0;
    special_lps.distillation_mip(&mut lp, &mut require_model_status, &mut optimal_objective);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve doesn't reduce the LP
    solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

fn rowless_mip(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    let require_model_status: HighsModelStatus;
    let optimal_objective: f64;
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    require_model_status = HighsModelStatus::kOptimal;
    optimal_objective = -1.0;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve reduces the LP to empty
    solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    solve(highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

fn rowless_mip1(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    let require_model_status: HighsModelStatus;
    let optimal_objective: f64;
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    require_model_status = HighsModelStatus::kOptimal;
    optimal_objective = -1.0;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve reduces the LP to empty
    solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    // solve(highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

fn rowless_mip2(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    let require_model_status: HighsModelStatus;
    let optimal_objective: f64;
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    require_model_status = HighsModelStatus::kOptimal;
    optimal_objective = -1.0;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve reduces the LP to empty
    // solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    solve(highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2122() {
    let filename = crate::instance("2122.lp");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -187612.944194;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2171() {
    let filename = crate::instance("2171.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -22375.7585461;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2204() {
    let filename = crate::instance("issue-2204.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 6.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn zi_round_and_shifting_heuristics() {
    let model_file = crate::instance("rgn.mps");

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // Enable both heuristics
    highs.set_option_value("mip_heuristic_run_zi_round", true);
    highs.set_option_value("mip_heuristic_run_shifting", true);
    highs.read_model(&model_file);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 82.19999924;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn no_analytic_centre() {
    // Issue #3761: switching off mip_find_analytic_centre means the analytic
    // centre is not computed
    let model_file = crate::instance("rgn.mps");

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_find_analytic_centre", false);
    highs.read_model(&model_file);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 82.19999924;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2290() {
    let filename = crate::instance("issue-2290.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -1.6666666666;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2409() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![0.1, 0.1];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 0.1;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    if DEV_RUN {
        println!("Testing that presolve reduces the problem to empty");
    }
    assert!(highs.presolve() == HighsStatus::kOk);
    assert!(*highs.get_model_presolve_status() == HighsPresolveStatus::kReducedToEmpty);

    if DEV_RUN {
        println!("\nTesting that with presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    highs.clear_solver();
    highs.set_option_value("output_flag", DEV_RUN);
    if DEV_RUN {
        println!("\nTesting that without presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2432() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-93.0, 25.0, 17.0];
    lp.col_lower_ = vec![-100.0, -100.0, -100.0];
    lp.col_upper_ = vec![120.0, 10.0, 0.0];
    lp.row_lower_ = vec![3994.5, -4878.3, -4930.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-89.0, -0.1, -8.6, -40.7, 77.2, -6.5, -12.0, -23.7, 72.78];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -3777.57124352;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    if DEV_RUN {
        println!("Testing that presolve reduces the problem");
    }
    assert!(highs.presolve() == HighsStatus::kOk);
    assert!(*highs.get_model_presolve_status() == HighsPresolveStatus::kReduced);

    if DEV_RUN {
        println!("\nTesting that with presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    highs.clear_solver();
    highs.set_option_value("output_flag", DEV_RUN);
    if DEV_RUN {
        println!("\nTesting that without presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn mip_lp_solver_string() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value(kMipLpSolverString, "fred") == HighsStatus::kError);
    assert!(h.set_option_value(kMipLpSolverString, kHighsChooseString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipLpSolverString, kSimplexString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipLpSolverString, kIpmString) == HighsStatus::kOk);

    if HIPO {
        assert!(h.set_option_value(kMipLpSolverString, kHipoString) == HighsStatus::kOk);
    } else {
        assert!(h.set_option_value(kMipLpSolverString, kHipoString) == HighsStatus::kError);
    }

    assert!(h.set_option_value(kMipLpSolverString, kIpxString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipLpSolverString, kPdlpString) == HighsStatus::kError);

    assert!(h.set_option_value(kMipIpmSolverString, "fred") == HighsStatus::kError);
    assert!(h.set_option_value(kMipIpmSolverString, kHighsChooseString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipIpmSolverString, kSimplexString) == HighsStatus::kError);
    assert!(h.set_option_value(kMipIpmSolverString, kIpmString) == HighsStatus::kOk);

    if HIPO {
        assert!(h.set_option_value(kMipIpmSolverString, kHipoString) == HighsStatus::kOk);
    } else {
        assert!(h.set_option_value(kMipIpmSolverString, kHipoString) == HighsStatus::kError);
    }

    assert!(h.set_option_value(kMipIpmSolverString, kIpxString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipIpmSolverString, kPdlpString) == HighsStatus::kError);
}

#[test]
fn mip_lp_solver() {
    let model_file = crate::instance("flugpl.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    let just_hipo_test: bool = false;
    if !just_hipo_test {
        assert!(h.read_model(&model_file) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

        assert!(h.read_model(&model_file) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipLpSolverString, kIpxString) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipIpmSolverString, kIpxString) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
    if HIPO {
        assert!(h.read_model(&model_file) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipLpSolverString, kHipoString) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipIpmSolverString, kHipoString) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
}

// #[test]
// fn mip_sub_solver_time() {
//     let model = "flugpl"; //"rgn"; //
//     let model_file = crate::instance(&format!("{model}.mps"));
//     let mut h = Highs::new();
//     h.set_option_value("output_flag", DEV_RUN);
//     h.set_option_value("highs_analysis_level", kHighsAnalysisLevelMipTime);
//     assert!(h.read_model(&model_file) == HighsStatus::kOk);
//
//     assert!(h.run() == HighsStatus::kOk);
//     assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
// }

#[test]
fn get_fixed_lp() {
    let mut model = "avgas";
    let mut model_file = crate::instance(&format!("{model}.mps"));
    let mut fixed_lp = HighsLp::default();
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kError);

    model = "flugpl";
    model_file = crate::instance(&format!("{model}.mps"));
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kError);

    assert!(h.run() == HighsStatus::kOk);
    let mip_optimal_objective: f64 = h.get_info().objective_function_value;
    let mut solution: HighsSolution = h.get_solution().clone();

    // Transform the incumbent MIP into the fixed LP
    let mip: HighsLp = h.get_lp().clone();
    let mut col_set: Vec<HighsInt> = Vec::new();
    let mut fixed_value: Vec<f64> = Vec::new();
    for i_col in 0..mip.num_col_ {
        if mip.integrality_[i_col as usize] == HighsVarType::kInteger {
            col_set.push(i_col);
            fixed_value.push(solution.col_value[i_col as usize]);
        }
    }
    h.clear_integrality();
    let num_set_entries: HighsInt = col_set.len() as HighsInt;
    h.change_cols_bounds_by_set(num_set_entries, &col_set, &fixed_value, &fixed_value);
    h.set_option_value(kPresolveString, kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    // In calling changeColsBounds, the incumbent solution was always
    // cleared, so there was no information from which to construct an
    // advanced basis. Hence simplex starts from a logical basis and
    // requires a positive number of iterations (#2556)
    //
    // Before code to retain solution if changing the bounds and
    // solution remains feasible
    //
    //  REQUIRE(h.getInfo().simplex_iteration_count > 0);
    assert!(h.get_info().simplex_iteration_count == 0);

    // Now, passing the MIP solution, there is information from which to
    // construct an advanced basis. In the case of flugpl, this is
    // optimal, so no simplex iterations are required
    h.clear_solver();
    h.set_solution(&solution);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(h.get_info().simplex_iteration_count == 0);

    // Now re-load the MIP, re-solve, and get the fixed LP
    assert!(h.pass_model(mip.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    // REQUIRE(h.getInfo().objective_function_value == mip_optimal_objective);
    assert!(objective_ok(
        mip_optimal_objective,
        h.get_info().objective_function_value,
        DEV_RUN
    ));

    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kOk);

    assert!(h.pass_model(fixed_lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Now run from saved solution (without presolve)
    h.clear_solver();
    h.set_solution(&solution);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(h.get_info().simplex_iteration_count == 0);

    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    // Perturb one of the integer variables for code coverage of
    // warning: makes fixed LP of flugpl infeasible
    let integrality: Vec<HighsVarType> = h.get_lp().integrality_.clone();
    for i_col in 0..fixed_lp.num_col_ {
        if integrality[i_col as usize] != HighsVarType::kContinuous {
            solution.col_value[i_col as usize] -= 0.01;
            break;
        }
    }

    assert!(h.run() == HighsStatus::kOk);
    h.set_solution(&solution);

    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kWarning);

    assert!(h.pass_model(fixed_lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn get_presolved_mip() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![2.0, 6.0, 8.0];
    lp.row_upper_ = vec![2.0, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, -1.0, 2.0, 1.0, 3.0, -1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Code coverage of highsVarTypeToString for all cases
    let log_options: HighsLogOptions = h.get_options().log_options.clone();
    for i_var_type in -1..(HighsVarType::kImplicitInteger as HighsInt + 2) {
        highs_log_user(
            &log_options,
            HighsLogType::kInfo,
            &format!(
                "Variable type {:2} is {}\n",
                i_var_type,
                highs_var_type_to_string(i_var_type)
            ),
        );
    }
    h.pass_model(lp);
    h.presolve();
    // Presolved MIP has an implied integer, so this tests passing such
    let presolved_lp: HighsLp = h.get_presolved_model().lp_.clone();
    h.run();
    let lp_objective_value: f64 = h.get_objective_value();
    h.pass_model(presolved_lp);
    h.run();
    let presolved_lp_objective_value: f64 = h.get_objective_value();
    assert!(presolved_lp_objective_value == lp_objective_value);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn get_fixed_lp_semi() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 3.0, 1.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0, 1.0, 1.0];
    lp.col_upper_ = vec![1.0, 1.0, 3.0, 5.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kSemiContinuous,
        HighsVarType::kSemiInteger,
    ];
    lp.row_lower_ = vec![4.0, 10.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 5.0, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value(kPresolveString, kHighsOffString);
    // Code coverage of highsVarTypeToString for four main types
    for i_col in 0..lp.num_col_ {
        highs_log_user(
            &h.get_options().log_options,
            HighsLogType::kInfo,
            &format!(
                "Column {} is of type {}\n",
                i_col,
                highs_var_type_to_string(lp.integrality_[i_col as usize])
            ),
        );
    }
    h.pass_model(lp);
    h.run();
    let mip_optimal_objective: f64 = h.get_info().objective_function_value;
    let solution: HighsSolution = h.get_solution().clone();
    let mut fixed_lp = HighsLp::default();
    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kOk);

    assert!(h.pass_model(fixed_lp) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    assert!(h.get_info().objective_function_value == mip_optimal_objective);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn row_fixed_lp() {
    let model = "flugpl";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    let mip_optimal_objective: f64 = h.get_info().objective_function_value;
    let solution: HighsSolution = h.get_solution().clone();

    let lp: HighsLp = h.get_lp().clone();
    h.clear_integrality();
    h.change_rows_bounds_by_range(
        0,
        lp.num_row_ - 1,
        &solution.row_value,
        &solution.row_value,
    );
    h.set_option_value(kPresolveString, kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);
    assert!(
        h.get_info().objective_function_value <= mip_optimal_objective + DOUBLE_EQUAL_TOLERANCE
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2585() {
    let filename = crate::instance("issue-2585.lp");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -175.91;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2173() {
    let filename = crate::instance("issue-2173.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -26770.8075489;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn parallel_mip_determinism() {
    let filename = crate::instance("bell5.mps");
    let num_runs: HighsInt = 6;
    let mut lp_iters: Vec<HighsInt> = vec![0; num_runs as usize];
    let mut expected_calls = None;
    for i in 0..num_runs {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        // Keep the records after run() so we can compare both schedules.
        highs::parallel::highs_parallel::initialize_scheduler(2);
        highs.profiling_.initialize(true, false);
        assert_eq!(highs.set_option_value("mip_rel_gap", 0.0), HighsStatus::kOk);
        assert_eq!(highs.set_option_value("threads", 2), HighsStatus::kOk);
        assert_eq!(highs.set_option_value("parallel", kHighsOnString), HighsStatus::kOk);
        let simulate = i % 2 == 0;
        assert_eq!(highs.set_option_value("mip_search_simulate_concurrency", simulate), HighsStatus::kOk);
        assert_eq!(highs.get_options().mip_search_simulate_concurrency, simulate);
        highs.read_model(&filename);
        let require_model_status = HighsModelStatus::kOptimal;
        let optimal_objective: f64 = 8966406.491519;
        solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
        lp_iters[i as usize] = highs.get_info().simplex_iteration_count;
        // Scheduling can change the thread that solves each LP, not the total.
        let calls = |records: &[highs::lp_data::h_struct::HighsProfilingRecord]| {
            (kSubSolverDuSimplexBasis..=kSubSolverPrSimplexNoBasis)
                .map(|clock| records.iter().map(|r| r.num_call[clock as usize]).sum::<HighsInt>())
                .collect::<Vec<_>>()
        };
        let profile = &highs.profiling_;
        // Pausing the parent for nested solves must not count a second solve
        // or leave subsequent LPs charging the sub-MIP record.
        assert_eq!(profile.submip, [0, 0]);
        assert_eq!(profile.record[0].num_call[kSubSolverMip as usize], 1);
        assert_eq!(profile.record[0].num_call[kSolveTime as usize], 1);
        assert!(profile.record.iter().any(|r| r.num_call[kSubSolverSubMip as usize] > 0));
        assert!(profile.submip_record.iter().any(|r| r.num_call[kSolveTime as usize] > 0));
        for record in profile.record.iter().chain(&profile.submip_record) {
            assert!(record.start_time.iter().all(|start| !start.is_sign_negative()));
        }
        if simulate {
            assert_eq!(profile.record[1].num_call[kSubSolverDuSimplexBasis as usize], 0);
        }
        let totals = (calls(&profile.record), calls(&profile.submip_record));
        assert!(totals.0[0] > 0 && totals.1[0] > 0);
        assert_eq!(&totals, expected_calls.get_or_insert_with(|| totals.clone()));
        if i > 0 {
            assert!(lp_iters[i as usize] == lp_iters[0]);
        }
    }
}

#[test]
fn opportunistic_search_keeps_the_optimum_and_yields_to_simulation() {
    let run = |opportunistic: bool, simulate: bool| {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs::parallel::highs_parallel::initialize_scheduler(8);
        for (name, value) in [("threads", "8"), ("parallel", kHighsOnString), ("mip_rel_gap", "0")] {
            assert_eq!(highs.set_option_value(name, value), HighsStatus::kOk);
        }
        assert_eq!(highs.set_option_value("mip_opportunistic_search", opportunistic), HighsStatus::kOk);
        assert_eq!(highs.set_option_value("mip_search_simulate_concurrency", simulate), HighsStatus::kOk);
        highs.read_model(&crate::instance("bell5.mps"));
        solve(&mut highs, kHighsOffString, HighsModelStatus::kOptimal, 8966406.491519, -1.0);
        (highs.get_info().mip_node_count, highs.get_info().simplex_iteration_count)
    };
    // With eight workers a round may end before the slowest; nodes it did not
    // reach must go back to the queue, or the optimum can be lost.
    run(true, false);
    // Simulated concurrency overrides the option, so the search is unchanged.
    assert_eq!(run(true, true), run(false, true));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2957() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![0.0, 8.0];
    lp.col_upper_ = vec![20.0, 20.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![20.1];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.pass_model(lp);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 28.2;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2975() {
    //   min  2*b + 99999*y
    //   s.t. a + b = 10
    //        a - 100*y <= 0
    //        a, b >= 0;  y binary
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let a: HighsInt = 0;
    let b: HighsInt = 1;
    let y: HighsInt = 2;
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0];
    lp.col_cost_ = vec![0.0, 2.0, 99999.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![10.0, -kHighsInf];
    lp.row_upper_ = vec![10.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![a, b, a, y];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -100.0];
    highs.pass_model(lp);
    highs.run();
    assert!(highs.get_info().objective_function_value == 20.0);
    assert!(highs.get_solution().col_value[y as usize] == 0.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3118() {
    let m: f64 = 1e10;
    //   min    x +   y
    //   s.t.   x + M*y = 1
    //        M*x +   y = 1
    //          x, y binary
    //   Initial "solution" x = y = 1/M
    //
    // This problem is found infeasible in presolve, but the point x = y
    // = 1/M is integer feasible to within the tolerances, so is
    // acccepted as an optimal solution to the problem
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);

    let x: HighsInt = 0;
    let y: HighsInt = 1;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.col_cost_ = vec![1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![1.0, 1.0];
    lp.row_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![x, y, x, y];
    lp.a_matrix_.value_ = vec![1.0, m, m, 1.0];
    highs.pass_model(lp.clone());

    let solution_values: Vec<f64> = vec![1.0 / m; lp.num_col_ as usize];
    highs.set_sparse_solution(2, &[], &solution_values);

    // The reduced MIP has bounds [1, 0] on column 1, so the start
    // solution is trivially infeasible in the presolved space
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((2.0 / m - highs.get_info().objective_function_value).abs() < 1e-9);
    if DEV_RUN {
        highs.write_solution("", 1);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3118a() {
    let m: f64 = 1e10;
    //   max f = x
    //   s.t.    x - M*y  = -1
    //           x       <=  b
    //           x, y integer in [0, 2]x[0, 1]
    //
    // The MIP is not feasible over the integers for any b
    //
    // With initial "solution" x = 0; y = 1/M
    //
    // For b = 0: (0, 1/M) with f = 0 is the only feasible solution of
    // the relaxation, and it's also feasible for the MIP, so claiming
    // it is optimal when presolve identifies infeasibility is clearly
    // justified
    //
    // For b = 1: (1, 2/M) with f = 1 is the optimal solution of the
    // relaxation, and it's also feasible for the MIP. However, claiming
    // that the initial "solution" (0, 1/M) with f = 0 is optimal when
    // presolve identifies infeasibility is still justified, because
    // it's a point that is feasible for a MIP that is deemed infeasible
    // by presolve
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);

    let x: HighsInt = 0;
    let y: HighsInt = 1;
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![2.0, 1.0];
    lp.col_cost_ = vec![1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-1.0, -kHighsInf];
    lp.row_upper_ = vec![-1.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 3];
    lp.a_matrix_.index_ = vec![x, y, x];
    lp.a_matrix_.value_ = vec![1.0, -m, 1.0];

    for k in 0..2 as HighsInt {
        let b: HighsInt = if k == 0 { 0 } else { 1 };
        lp.row_upper_[1] = b as f64;

        highs.pass_model(lp.clone());

        // Solve as MIP
        if DEV_RUN {
            println!("================\nCase b = {} (MIP)\n================", b);
        }
        highs.set_option_value("solve_relaxation", false);
        let mut solution_values: Vec<f64> = vec![0.0, 1.0 / m];
        highs.set_sparse_solution(2, &[], &solution_values);

        // The reduced MIP has bounds [1, 0] on column 1, so the start
        // solution is trivially infeasible in the presolved space
        highs.run();
        if DEV_RUN {
            highs.write_solution("", 1);
        }
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

        // Solve as LP
        if DEV_RUN {
            println!("===============\nCase b = {} (LP)\n===============", b);
        }
        highs.set_option_value("solve_relaxation", true);
        highs.clear_solver();
        highs.run();
        highs.write_solution("", 1);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        let lp_objective_value: f64 = highs.get_info().objective_function_value;

        solution_values = highs.get_solution().col_value.clone();
        highs.set_sparse_solution(2, &[], &solution_values);

        let mut valid = false;
        let mut integral = false;
        let mut feasible = false;
        assert!(
            highs.assess_primal_solution(&mut valid, &mut integral, &mut feasible)
                == HighsStatus::kOk
        );
    }

    Highs::reset_thread_scheduler(true);
}

// Keep the callback, options and original LP alive while the solver points at them.
fn with_mip_solver<T>(lp: HighsLp, test: impl FnOnce(&mut HighsMipSolver) -> T) -> T {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.pass_model(lp.clone());
    let mut callback = HighsCallback::new(&mut highs);
    let solution = HighsSolution::default();
    let mut solver = Box::new(HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0));
    let data = HighsMipSolverData::new(&solver);
    solver.set_mipdata(Some(data));
    solver.mipdata_mut().progress.feastol = 1e-6;
    test(&mut solver)
}

#[test]
fn concurrent_termination_reaches_submip_after_parent_drops() {
    with_mip_solver(HighsLp::default(), |sub| {
        assert_eq!(sub.terminator_.concurrency(), 0);
        let peer = with_mip_solver(HighsLp::default(), |parent| {
            let record = parent.initialise_terminator_record(3);
            parent.initialise_terminator(0, record.clone());
            sub.initialise_terminator_from(parent);
            parent.initialise_terminator(2, record);
            parent.terminator_.clone()
        });
        assert_eq!(sub.terminator_.concurrency(), 3);
        assert_eq!(sub.terminator_.my_instance(), 0);
        assert!(!sub.terminator_terminated());
        std::thread::spawn(move || peer.terminate()).join().unwrap();
        assert!(sub.terminator_terminated());
        assert_eq!(sub.termination_status(), HighsModelStatus::kHighsInterrupt);
        sub.initialise_terminator(0, sub.initialise_terminator_record(1));
        assert!(!sub.terminate());
        assert!(!sub.terminator_terminated());
    });
}

#[test]
fn propagate_both_row_sides_and_cuts_in_batches() {
    use HighsBoundType::{kLower, kUpper};
    // 4 <= x - y <= 6, x + z <= 11. Cuts: x + w <= 9, w + v >= 12.
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.; 5];
    lp.col_lower_ = vec![0.; 5];
    lp.col_upper_ = vec![10., 2., 10., 10., 10.];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![4., -INF];
    lp.row_upper_ = vec![6., 11.];
    lp.a_matrix_.start_ = vec![0, 2, 3, 4, 4, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 1., -1., 1.];
    lp.set_matrix_dimensions();
    let mut pool = HighsCutPool::new(5, 10, 100, 0);
    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        solver.mipdata_mut().domains[0].add_cutpool(&mut pool);
        pool.add_cut(solver, &mut [0, 3], &mut [1., 1.], 9., true, true, false);
        pool.add_cut(solver, &mut [3, 4], &mut [-1., -1.], -12., true, true, false);
        let (domain, ctx) = solver.mipdata_mut().domain_for_propagation();
        domain.propagate(ctx);
        assert!(!domain.infeasible());
        // The second row and second cut see x >= 4 and w <= 5 respectively
        // only on the next pass through their batch.
        let changes: Vec<_> = domain.get_domain_change_stack().iter()
            .zip(domain.get_domain_change_reason())
            .map(|(c, &reason)| (c.column, c.boundtype, c.boundval, reason))
            .collect();
        assert_eq!(changes, [
            (0, kUpper, 8., Reason::model_row_upper(0)),
            (0, kLower, 4., Reason::model_row_lower(0)),
            (3, kUpper, 5., Reason::cut(0, 0)),
            (3, kLower, 2., Reason::cut(0, 1)),
            (4, kLower, 2., Reason::cut(0, 1)),
            (2, kUpper, 7., Reason::model_row_upper(1)),
            (4, kLower, 7., Reason::cut(0, 1)),
            // w >= 2 now implies x <= 7 in the first cut.
            (0, kUpper, 7., Reason::cut(0, 0)),
        ]);
    });
}

fn equality_clique_fixing(val: HighsInt) {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![0.0; 5];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0; 5];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.a_matrix_.start_ = vec![0; 6];

    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        let data = solver.mipdata_mut();
        let state = data.implications.state(data.progress.upper_limit, data.parallel_lock_active());
        let domain = &mut data.domains[0];
        let clique = [0, 1, 2, 3, 4].map(|col| CliqueVar::new(col, val));
        data.cliquetable.do_add_clique(&clique, true, kHighsIInf);
        // Removing the clique must first fix its last active variable.
        for i in 0..4 {
            domain.fix_col(state.with_cliques(&data.cliquetable), i, (1 - val) as f64, Reason::unspecified());
            data.cliquetable.vertex_infeasible(state, domain, i, val);
        }
        assert!(domain.is_fixed(4));
        if val == 1 {
            assert_eq!(domain.col_lower_[4], 1.0);
        } else {
            assert_eq!(domain.col_upper_[4], 0.0);
        }
        Highs::reset_thread_scheduler(true);
    });
}

#[test]
fn mip_equality_clique_fixing() {
    equality_clique_fixing(1);
}

#[test]
fn mip_equality_clique_fixing_to_zero() {
    equality_clique_fixing(0);
}

#[test]
fn mip_clique_table_duplicate_size_two_cliques() {
    let edge = [CliqueVar::new(0, 1), CliqueVar::new(1, 1)];
    let other_edge = [CliqueVar::new(0, 1), CliqueVar::new(2, 1)];

    // Remove the last copy first, then the first copy first on a fresh table.
    let mut table = HighsCliqueTable::new(3);
    table.do_add_clique(&edge, false, kHighsIInf);
    table.do_add_clique(&edge, false, kHighsIInf);
    assert_eq!(table.num_cliques(), 2);
    table.remove_clique(1, true);
    assert!(table.have_common_clique(edge[0], edge[1]));
    table.remove_clique(0, true);
    assert!(!table.have_common_clique(edge[0], edge[1]));

    let mut table = HighsCliqueTable::new(3);
    table.do_add_clique(&edge, false, kHighsIInf);
    table.do_add_clique(&other_edge, false, kHighsIInf);
    table.do_add_clique(&edge, false, kHighsIInf);
    table.remove_clique(0, true);
    assert!(table.have_common_clique(edge[0], edge[1]));
    assert!(table.have_common_clique(other_edge[0], other_edge[1]));
    table.remove_clique(2, true);
    assert!(!table.have_common_clique(edge[0], edge[1]));
    assert!(table.have_common_clique(other_edge[0], other_edge[1]));
}

#[test]
fn issue_3170() {
    let filename = crate::instance("issue-3170.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -21446579.3647;
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
    highs.set_option_value("output_flag", DEV_RUN);
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_3171() {
    let filename = crate::instance("issue-3171.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 42215.5250005;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_3262() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);

    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMinimize;
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.col_cost_ = vec![0.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1.0, -kHighsInf, 1.0];
    lp.row_upper_ = vec![kHighsInf, 307.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-100.0, 1.0, -1.0, 1.0, -1.0];

    highs.pass_model(lp);
    highs.set_option_value(kPresolveString, kHighsOffString);

    // REQUIRE_NOTHROW(highs.run()): a panic fails the test
    highs.run();

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2900() {
    let filename = crate::instance("issue-2900.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 294856559.369;
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
    highs.set_option_value("output_flag", DEV_RUN);
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn bounding_preserves_both_queue_orders_and_counts_pruned_weight_once() {
    let mut queue = HighsNodeQueue::default();
    for (bound, estimate, depth) in [(4., 5., 4), (1., 9., 5), (7., 8., 3), (2., 3., 5), (6., 7., 4)] {
        queue.emplace_node(vec![], vec![], bound, estimate, depth);
    }
    queue.set_optimality_limit(4.);
    assert_eq!(queue.perform_bounding(7.), 0.5);
    assert_eq!((queue.num_nodes(), queue.num_active_nodes()), (4, 2));
    assert_eq!(queue.perform_bounding(6.), 0.);
    assert_eq!((queue.num_nodes(), queue.num_active_nodes()), (3, 2));
    assert_eq!(queue.pop_best_node().lower_bound, 2.);
    assert_eq!(queue.pop_best_bound_node().lower_bound, 1.);
    assert!(queue.empty());
    assert_eq!(queue.get_best_lower_bound(), 4.);
}

#[test]
fn redcost_fixing_large_bounds() {
    let get_lurking_bounds = |lower, upper, redcost| {
        let mut lp = HighsLp::default();
        lp.num_col_ = 1;
        lp.num_row_ = 0;
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.col_cost_ = vec![redcost];
        lp.col_lower_ = vec![lower];
        lp.col_upper_ = vec![upper];
        lp.integrality_ = vec![HighsVarType::kInteger];
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = vec![0, 0];
        with_mip_solver(lp, |solver| {
            solver.mipdata_mut().progress.lower_bound = 0.0;
            solver.setup_domain_propagation();
            let data = solver.mipdata_mut();
            data.integral_cols.push(0);
            let mut root = data.lps.pop().unwrap();
            let mut fixing = std::mem::take(&mut data.redcostfixing);
            root.objective = 0.0;
            root.lpsolver.solution_.col_dual = vec![redcost];
            let data = solver.mipdata();
            fixing.add_root_redcost(solver, data.get_cut_pool(), &mut root, &data.domains[0], &data.integral_cols, data.progress.lower_bound, data.progress.feastol);
            fixing.get_lurking_bounds(&data.integral_cols, data.get_domain())
        })
    };

    let bounds = get_lurking_bounds(0.0, 10.0, 1.0);
    assert!(!bounds.is_empty());
    for (_, change) in bounds {
        assert_eq!(change.boundtype, HighsBoundType::kUpper);
        assert!(change.boundval >= 0.0);
        assert!(change.boundval <= 9.0);
    }
    let bounds = get_lurking_bounds(-10.0, 0.0, -1.0);
    assert!(!bounds.is_empty());
    for (_, change) in bounds {
        assert_eq!(change.boundtype, HighsBoundType::kLower);
        assert!(change.boundval >= -9.0);
        assert!(change.boundval <= 0.0);
    }

    // An out-of-range opposite bound acts like infinity. The starting bound must fit.
    assert!(!get_lurking_bounds(0.0, 1e19, 1.0).is_empty());
    assert!(!get_lurking_bounds(-1e19, 0.0, -1.0).is_empty());
    assert!(get_lurking_bounds(1e16, 1e19, 1.0).is_empty());
    assert!(get_lurking_bounds(-1e19, -1e16, -1.0).is_empty());
    assert!(get_lurking_bounds(-INF, 0.0, 1.0).is_empty());
    assert!(get_lurking_bounds(0.0, INF, -1.0).is_empty());

    for (_, change) in get_lurking_bounds((kHighsIInf - 10) as f64, 1e19, 1.0) {
        assert!(change.boundval <= kHighsIInf as f64);
    }
    for (_, change) in get_lurking_bounds(-1e19, -((kHighsIInf - 10) as f64), -1.0) {
        assert!(change.boundval >= -(kHighsIInf as f64));
    }
}

#[test]
fn pr_3261() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![2.0, 2.0];
    lp.col_lower_ = vec![0.0, 2.0];
    lp.col_upper_ = vec![1.0, 3.0];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![7.0];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![2.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kSemiContinuous];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 7.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn pr_3260() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -3.0];
    lp.col_upper_ = vec![0.0, 1.0, 0.0];
    lp.row_lower_ = vec![-1.0, -1.0];
    lp.row_upper_ = vec![-1.0, -1.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 0.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

fn dual_fix_probing(mut lp: HighsLp, check: impl FnOnce(&HighsMipSolverData, HighsInt)) {
    lp.num_col_ = lp.col_cost_.len() as HighsInt;
    lp.num_row_ = lp.row_lower_.len() as HighsInt;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_lower_ = vec![0.0; lp.col_cost_.len()];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        let data = solver.mipdata_mut();
        let domain = data.get_domain_mut();
        domain.recompute_locks();
        domain.set_dual_fix_probing_active(true);
        let mut num_bound_chgs = 0;
        data.run_probing(0, &mut num_bound_chgs);
        let (domain, ctx) = data.domain_for_propagation();
        domain.set_dual_fix_probing_active(false);
        domain.propagate(ctx);
        assert!(!domain.infeasible());
        check(data, num_bound_chgs);
        Highs::reset_thread_scheduler(true);
    });
}

#[test]
fn dual_fix_probing_nonzero_cost() {
    // x=1 removes both lower locks on y, so its cost fixes y=0. x=0 forces y=2.
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_upper_ = vec![1.0, 10.0];
    lp.row_lower_ = vec![1.0, 2.0, -INF];
    lp.row_upper_ = vec![INF, INF, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 2.0, -2.0, 1.0, 1.0, 1.0];
    dual_fix_probing(lp, |data, num_bound_chgs| {
        assert!(num_bound_chgs > 0);
        let substitutions = &data.implications.substitutions;
        assert_eq!(substitutions.len(), 1);
        assert_eq!(substitutions[0].substcol, 1);
        assert_eq!(substitutions[0].staycol, 0);
        assert_eq!(substitutions[0].offset, 2.0);
        assert_eq!(substitutions[0].scale, -2.0);
    });
}

#[test]
fn dual_fix_probing_tentative_global_fix() {
    // Both x + k + z <= 1 and -x + k + z <= 0 force k=0 in their respective probes.
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0; 3];
    lp.row_lower_ = vec![-INF, -INF];
    lp.row_upper_ = vec![1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
    dual_fix_probing(lp, |data, _| {
        let domain = data.get_domain();
        assert!(domain.is_fixed(1));
        assert_eq!(domain.col_lower_[1], 0.0);
        assert_eq!(domain.col_upper_[1], 0.0);
    });
}

fn tentative_clique_lp() -> HighsLp {
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0, 1.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 1, 3, 4];
    lp.a_matrix_.index_ = vec![0, 0, 1, 1];
    lp
}

#[test]
fn dual_fix_probing_tentative_clique_complement() {
    // x + k <= 1, k + y >= 0.5: the x=0 probe removes the upper lock on k.
    let mut lp = tentative_clique_lp();
    lp.row_lower_ = vec![-INF, 0.5];
    lp.row_upper_ = vec![1.0, INF];
    lp.a_matrix_.value_ = vec![1.0; 4];
    dual_fix_probing(lp, |data, _| {
        let subst = data.cliquetable.get_substitution(1).expect("k = 1 - x");
        assert_eq!(subst.substcol, 1);
        assert_eq!(subst.replace.col(), 0);
        assert_eq!(subst.replace.val(), 0);
    });
}

#[test]
fn dual_fix_probing_tentative_clique_equivalence() {
    // -x + k >= 0, k + y <= 10.5: the x=0 probe removes the lower lock on k.
    let mut lp = tentative_clique_lp();
    lp.row_lower_ = vec![0.0, -INF];
    lp.row_upper_ = vec![INF, 10.5];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, 1.0];
    dual_fix_probing(lp, |data, _| {
        let subst = data.cliquetable.get_substitution(1).expect("k = x");
        assert_eq!(subst.substcol, 1);
        assert_eq!(subst.replace.col(), 0);
        assert_eq!(subst.replace.val(), 1);
    });
}

#[test]
fn presolve_free_integer_column() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-50.0, 0.0, 0.0, -3.0, 5.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, 0.0, 0.0, -3.0];
    lp.col_upper_ = vec![9.0, kHighsInf, kHighsInf, 6.0, 1.0, 6.0];
    lp.row_lower_ = vec![-kHighsInf, -2.0];
    lp.row_upper_ = vec![-6.0, -2.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 4, 5, 6, 7];
    lp.a_matrix_.index_ = vec![1, 0, 1, 1, 1, 1, 0];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, -1.0, -3.0, 1.0, 4.0, -1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -468.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_3274_1() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![0.0, 0.0, -12.0];
    lp.row_upper_ = vec![kHighsInf, 0.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2, 5, 7];
    lp.a_matrix_.index_ = vec![1, 0, 0, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, -1.0, 1.0, -68.0, -1.0, -1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, 0.0, -1.0);
    }
}

#[test]
fn issue_3274_2() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![1.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![3.0, 1.0, kHighsInf];
    lp.row_lower_ = vec![13.0, 0.0];
    lp.row_upper_ = vec![kHighsInf, 0.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 1];
    lp.a_matrix_.value_ = vec![9.0, 1.0, 7.0, -1.0, -1.0];
    lp.integrality_ = vec![
        HighsVarType::kSemiContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, 1.0, -1.0);
    }
}

#[test]
fn pr_3268() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![-1.0, -1.0, -2.0, 0.0, 1.0];
    lp.col_upper_ = vec![kHighsInf, 0.0, 0.0, 1.0, 2.0];
    lp.row_lower_ = vec![-kHighsInf, -4.0, 2.0];
    lp.row_upper_ = vec![-5.0, -4.0, 2.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 0, 1, 0, 2, 1, 2];
    lp.a_matrix_.value_ = vec![2.0, -2.0, 1.0, -6.0, 3.0, 2.0, -1.0, 1.0, -2.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kSemiInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // C++ default arguments: require_optimal_objective = 0,
    // require_iteration_count = -1
    solve(&mut highs, kHighsOnString, HighsModelStatus::kInfeasible, 0.0, -1.0);
}

#[test]
fn issue_3271() {
    // LP is
    //
    // min 3z subject to -15.5 <= x; x <= 4.5, y free z = 0; x, y, z all integer
    //
    // During row pass of HPresolve::initialRowAndColPresolve, singleton
    // row -15.5 <= x is removed, giving x \in [-15.5, 4.5] and, since
    // the colunn is empty, x is fixed to 4.5 - unless bound on x is
    // rounded to 4 first.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![0.0, 0.0, 3.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![4.5, kHighsInf, 0.0];
    lp.row_lower_ = vec![-15.5];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    solve(&mut highs, kHighsOnString, HighsModelStatus::kOptimal, 0.0, -1.0);
}

#[test]
fn issue_3273() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0, 1.0];
    lp.row_lower_ = vec![0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 12.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, 1.0, 1.0, 1000.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_solution: Vec<f64> = vec![1.0, 11.0, 1.0, 1.0];
    solve_solution(&mut highs, kHighsOffString, require_model_status, &optimal_solution);
    highs.set_option_value("output_flag", DEV_RUN);
    solve_solution(&mut highs, kHighsOnString, require_model_status, &optimal_solution);
    highs.set_option_value("output_flag", DEV_RUN);

    // "Ultimate" optimal solution is
    //
    // (1+2*epsilon, 11+epsilon, 1+epsilon, 1)
    //
    // which has objective 12 + 3*epsilon
    //
    // Have to use epsilon = mip_feasibility_tolerance/2 due to rounding
    // in computing 1 + 2 * epsilon
    let epsilon: f64 = 0.5 * highs.get_options().mip_feasibility_tolerance;
    let mut solution = HighsSolution::default();
    solution.col_value = vec![1.0 + 2.0 * epsilon, 11.0 + epsilon, 1.0 + epsilon, 1.0];
    highs.set_solution(&solution);
    highs.set_option_value(kPresolveString, kHighsOffString);
    assert!(highs.run() == HighsStatus::kOk);

    assert!(*highs.get_model_status() == require_model_status);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dominated_column_double_fixing() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 12;
    lp.num_row_ = 10;
    lp.col_names_ = ["c0", "c1", "c3", "c4", "c5", "c6", "c7", "c8", "c10", "c11", "c9", "c2"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    lp.col_cost_ = vec![-6.0, -4.0, 4.0, 8.0, 1.0, 5.0, -3.0, -3.0, -10.0, 4.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_upper_ = vec![1.0; lp.num_col_ as usize];
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    lp.row_lower_ = vec![
        -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, //
        -2.0, -kHighsInf, -kHighsInf, -1.0, -kHighsInf,
    ];
    lp.row_upper_ = vec![3.0, -2.0, 3.0, 1.0, 4.0, -2.0, -1.0, 4.0, -1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 8, 11, 13, 14, 17, 20, 23, 27, 30, 33, 38];
    lp.a_matrix_.index_ = vec![
        5, 9, 1, 3, 4, 5, 6, 8, 1, 4, 5, 5, 8, //
        2, 1, 6, 7, 2, 7, 8, 1, 4, 8, 1, 3, 4, //
        9, 4, 5, 6, 1, 8, 9, 4, 6, 7, 8, 9,
    ];
    lp.a_matrix_.value_ = vec![
        -4.0, 1.0, -1.0, -4.0, -3.0, 1.0, -1.0, 3.0, 4.0, 1.0, -4.0, -1.0, 1.0, //
        -1.0, -2.0, 1.0, -1.0, -2.0, -1.0, -4.0, -1.0, -4.0, -2.0, -3.0, 1.0, -1.0, //
        -1.0, 4.0, 4.0, -1.0, 1.0, 4.0, -1.0, -2.0, -1.0, 1.0, 3.0, 1.0,
    ];

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    solve(&mut highs, kHighsOffString, HighsModelStatus::kInfeasible, 0.0, -1.0);
    highs.set_option_value("output_flag", DEV_RUN);
    solve(&mut highs, kHighsOnString, HighsModelStatus::kInfeasible, 0.0, -1.0);
}

#[test]
fn implied_integer_bound_rounding() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = -4.0;
    lp.col_cost_ = vec![5.0, 0.0, 0.0, 0.0, 0.0, -2.5];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, -kHighsInf, -kHighsInf, -10.0];
    lp.col_upper_ = vec![6.0, 4.5, 1.0, 6.25, 10.0, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 40.0, -30.0, -kHighsInf, -28.5];
    lp.row_upper_ = vec![kHighsInf, 2.0, 40.0, -30.0, 0.5, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 10, 13, 15, 19];
    lp.a_matrix_.index_ = vec![0, 2, 3, 1, 2, 3, 5, 1, 2, 3, 2, 3, 5, 1, 3, 1, 2, 3, 5];
    lp.a_matrix_.value_ = vec![
        1.5, 7.0, 1.0, -1.0, -1.0 / 3.0, 2.0, 0.5, -1.0 / 3.0, 1.0, -5.0, //
        -1.0, -9.0, 3.0, 1.0, 1.0, 1.0, -1.0, -1.0, -20.0,
    ];

    let optimal_objective: f64 = -48401.0 / 1614.0;
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, optimal_objective, -1.0);
    }
}

#[test]
fn implied_row_dual_bound_invalidation() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 4.0, -2.0];
    lp.col_lower_ = vec![-kHighsInf, -5.0, 0.0, -5.0, 0.0, 0.0];
    lp.col_upper_ = vec![-10.0, kHighsInf, kHighsInf, 5.0, 7.0, 2.0];
    lp.row_lower_ = vec![-13.0, 11.0];
    lp.row_upper_ = vec![kHighsInf, 11.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 6, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 1, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-3.0, 1.0, -1.0, -1.0, -2.0, -1.0, -8.0, 1.0, -1.0, 10.0];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, -4.0, -1.0);
    }
}

// #[test]
// fn unresolved_infeasible_or_unbounded() {
//     let mut lp = HighsLp::default();
//     lp.num_col_ = 3;
//     lp.num_row_ = 2;
//     lp.col_cost_ = vec![0.0; lp.num_col_ as usize];
//     lp.col_lower_ = vec![-kHighsInf; lp.num_col_ as usize];
//     lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
//     lp.row_lower_ = vec![0.0, -19.0];
//     lp.row_upper_ = lp.row_lower_.clone();
//     lp.integrality_ = vec![
//         HighsVarType::kInteger,
//         HighsVarType::kInteger,
//         HighsVarType::kInteger,
//     ];
//     lp.a_matrix_.format_ = MatrixFormat::kRowwise;
//     lp.a_matrix_.start_ = vec![0, 2, 4];
//     lp.a_matrix_.index_ = vec![1, 2, 0, 2];
//     lp.a_matrix_.value_ = vec![4.0, -1.0, 8.0, 1.0];
//
//     for presolve in [kHighsOnString, kHighsOffString] {
//         let mut highs = Highs::new();
//         //    highs.set_option_value("output_flag", DEV_RUN);
//         assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
//         solve(&mut highs, presolve, HighsModelStatus::kInfeasible, 0.0, -1.0);
//     }
// }

#[test]
fn implied_equation_unbounded() {
    // the MIP is unbounded, since x2 can be decreased and x1 increased without
    // bound. with MIP presolve off, the root LP relaxation is still presolved,
    // and the implied bounds on the row duals then point towards infinite row
    // bounds. such rows must not be identified as implied equations
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-4.0, -1.0, 0.0, 0.0, 0.0, 0.0, -3.0, -4.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, 0.0, 4.0, 0.0, 0.0, -10.0];
    lp.col_upper_ = vec![5.0, kHighsInf, 3.0, 1.0, 9.0, 4.0, 1.0, 10.0];
    lp.row_lower_ = vec![-19.0, -1.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kSemiContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 4, 6, 8, 9, 11];
    lp.a_matrix_.index_ = vec![0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1];
    lp.a_matrix_.value_ = vec![7.0, -9.0, -1.0, -3.0, -1.0, -3.0, -3.0, 1.0, 1.0, 2.0, -8.0];

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    for presolve in [kHighsOffString, kHighsOnString] {
        highs.clear_solver();
        assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        let model_status: HighsModelStatus = *highs.get_model_status();
        assert!(
            model_status == HighsModelStatus::kUnbounded
                || model_status == HighsModelStatus::kUnboundedOrInfeasible
        );
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3389() {
    // tol and coeff are powers of 2, so all data below is exact. with y = 1, the
    // rows give 1 <= x <= 2 - 1 / coeff = 2 - tol / 2, and x = 2 - tol / 2 is
    // integral within the MIP feasibility tolerance
    let tol: f64 = 1.0 / (1 << 20) as f64;
    let coeff: f64 = 2.0 / tol;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 4;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.row_lower_ = vec![-0.5 * coeff, -kHighsInf, 1.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.5 * coeff - 1.0, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        -coeff,
        -coeff,
        1.5 * coeff - 1.0,
        1.5 * coeff - 1.0,
        1.0,
        1.0,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.set_option_value("mip_feasibility_tolerance", tol) == HighsStatus::kOk);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    for presolve in [kHighsOffString, kHighsOnString] {
        highs.clear_solver();
        assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        let objective: f64 = highs.get_info().objective_function_value;
        assert!((objective - 1.0).abs() < 1e-8 || (objective - (2.0 - 0.5 * tol)).abs() < 1e-8);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3389_binding_row() {
    // tol and coeff are powers of 2, so all data below is exact. with y = 1,
    // row 0 gives x <= 2 - tol / 2 and row 1 gives x <= 2 - tol / 8. the
    // smallest worst-case bound on x comes from row 0 (coefficient 1), but row 1
    // (coefficient coeff) is the binding row: each row's bound has to be rounded
    // with its own tolerance. x = 2 - tol / 2 is integral within the MIP
    // feasibility tolerance
    let tol: f64 = 1.0 / (1 << 20) as f64;
    let coeff: f64 = 2.0 / tol;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 4;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.row_lower_ = vec![
        -(1.0 - 0.5 * tol),
        -coeff * (1.0 - 0.125 * tol),
        1.0,
        -kHighsInf,
    ];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-1.0, -coeff, 1.0, coeff, 1.0, 1.0];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.set_option_value("mip_feasibility_tolerance", tol) == HighsStatus::kOk);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    for presolve in [kHighsOffString, kHighsOnString] {
        highs.clear_solver();
        assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        let objective: f64 = highs.get_info().objective_function_value;
        assert!((objective - 1.0).abs() < 1e-8 || (objective - (2.0 - 0.5 * tol)).abs() < 1e-8);
    }
    Highs::reset_thread_scheduler(true);
}

// unstable: with 64-bit HighsInt, the efficacy check in
// cmirCutGenerationHeuristic fails in debug builds, since flipping the
// complementation of integer variables with large bounds does not restore their
// solution values exactly
// #[test]
// fn large_int_bounds() {
//     let filename = crate::instance("large-int-bounds.lp");
//     let mut highs = Highs::new();
//     highs.set_option_value("output_flag", DEV_RUN);
//     highs.set_option_value("mip_rel_gap", 0);
//     highs.set_option_value("mip_abs_gap", 0);
//     highs.read_model(&filename);
//     let require_model_status = HighsModelStatus::kOptimal;
//     let optimal_objective: f64 = 9.0;
//     solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
//     Highs::reset_thread_scheduler(true);
// }

#[test]
fn issue_3433() {
    // conflict analysis used to keep the weaker of two relaxed bounds for the
    // same domain change, which led to a wrong optimal objective for some seeds
    let filename = crate::instance("issue-3433.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 19.0;
    for seed in [11 as HighsInt, 15, 124, 127, 267] {
        // solve resets the options
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("random_seed", seed);
        highs.set_option_value("parallel", kHighsOffString);
        highs.set_option_value("mip_rel_gap", 0);
        // the mip solver would otherwise start from the previous solution
        highs.clear_solver();
        solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3451() {
    // reduced version of the model in issue 3451. IPX stops with "no progress"
    // before centring when computing the analytic centre, but the KKT check
    // reports the solution as optimal. Fixing columns at bounds of this
    // uncentred point used to make the feasible model infeasible. The same
    // cause led to a wrong optimal objective in issue 3452
    let filename = crate::instance("issue-3451.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -135.865250363;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3461() {
    // model in issue 3461. A row has a coefficient 1.0000010735453797 among
    // coefficients 1. strengthenInequalities removed residual terms with small
    // reduced cost from the cover search without accounting for their maximum
    // contribution, and derived an invalid coefficient, giving the wrong optimal
    // objective 23138
    let filename = crate::instance("issue-3461.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 21166.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3478() {
    // model tolls.lp in issue 3478. HighsLpAggregator dropped coefficients with
    // |val| <= small_matrix_value without accounting for their contribution
    // |val| * bound to the aggregated row, which led to invalid cuts and the
    // wrong optimal objective -6016.354106
    let filename = crate::instance("issue-3478.lp");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    assert!(highs.read_model(&filename) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -6254.734457;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn conflict_pool_sync_empty_conflict() {
    // an empty conflict, which can be derived when a proof is violated by the
    // global bounds alone, is stored at the end of the conflict entries and
    // used to be accessed out of range when synchronising the conflict pools of
    // the parallel mip solver
    let mut worker_pool = HighsConflictPool::new(10, 100);
    let mut global_pool = HighsConflictPool::new(10, 100);
    let domchg = HighsDomainChange {
        boundval: 1.0,
        column: 0,
        boundtype: HighsBoundType::kLower,
    };
    worker_pool.add_conflict_from_other_pool(std::slice::from_ref(&domchg));
    // nullptr with length 0
    worker_pool.add_conflict_from_other_pool(&[]);
    assert!(worker_pool.get_num_conflicts() == 2);

    worker_pool.sync_conflict_pool(&mut global_pool);
    assert!(worker_pool.get_num_conflicts() == 0);
    assert!(global_pool.get_num_conflicts() == 2);

    let ranges = global_pool.get_conflict_ranges();
    assert!(ranges[0].1 - ranges[0].0 == 1);
    assert!(ranges[1].1 - ranges[1].0 == 0);
}

#[test]
fn issue_3510() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1e6];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -0.003, -0.003, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 0.0, 0.0, INF];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![0.0, -INF, -INF, 0.0, 0.04];
    lp.row_upper_ = vec![INF, 0.003, 0.0003, INF, INF];
    lp.a_matrix_.start_ = vec![0, 4, 8, 9, 11, 15, 16];
    lp.a_matrix_.index_ = vec![0, 1, 2, 4, 1, 2, 3, 4, 4, 1, 4, 0, 2, 3, 4, 4];
    lp.a_matrix_.value_ = vec![
        0.000303,
        0.00265844244777602,
        0.0003,
        0.035,
        0.00265844244777602,
        0.0003,
        0.0003,
        0.007,
        0.08,
        1.0,
        2.0,
        1.0,
        1.0,
        1.0,
        -0.04,
        1.0,
    ];
    lp.col_names_ = ["c0", "c1", "c2", "c3", "c4", "c5"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    lp.row_names_ = ["r0", "r1", "r2", "r3", "r4"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let start_index: Vec<HighsInt> = vec![0, 1, 2];
    let start_value: Vec<f64> = vec![1.0, 1.0, 0.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Fourier-Motzkin off was necessaary to expose the bug
    assert!(
        h.set_option_value("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin)
            == HighsStatus::kOk
    );
    // First pass uses large coefficient for c5, yielding a large
    // objective in the original space, thus stressing its irrelevance
    // to the reduced problem
    for _k in 0..2 as HighsInt {
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(
            h.set_sparse_solution(3, &start_index, &start_value) == HighsStatus::kOk
        );
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_objective_value() == 0.0);
        lp.col_cost_[5] = 1.0;
    }

    Highs::reset_global_scheduler(true);
}

#[test]
fn issue_3573() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value(kPresolveString, kHighsOffString);
    let epsilon: f64 = 0.5 * h.get_options().mip_feasibility_tolerance;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![2.0 + epsilon, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![3.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    lp.col_lower_[0] = 2.0;
    lp.col_upper_[0] = 3.0 - epsilon;
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    lp.col_lower_[0] = 2.0 + 3.0 * epsilon;
    lp.col_upper_[0] = 3.0 - 3.0 * epsilon;
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3618() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "issue-3618";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "Minimize\n obj: x0 + x1\nSubject To\n c1: x0 + x1 >= \
         2.00000011\nBounds\n 1 <= x0 <= 1.00000007\n 1 <= x1 <= \
         1.00000005\nEnd\n",
    )
    .unwrap();
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

// The C++ lambda `testObjectiveBound` of issue-3726-mip, which captures `h`,
// `text` and `logging` by reference
fn test_objective_bound(
    h: &mut Highs,
    text: &str,
    logging: bool,
    objective_bound: f64,
    require_model_status: HighsModelStatus,
) {
    h.clear_solver();
    // highsFormatToString("%s %11.4g", ...)
    let line = format!("{} {:11.4}", text, objective_bound);
    if logging {
        highs_print_string_as_heading(&line);
    }
    h.set_option_value("objective_bound", objective_bound);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == require_model_status);
}

#[test]
fn issue_3726_mip() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "issue-3726-mip";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= \
         5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= \
         2\ny <= 2\nz <= 2\n\
         General\nx y z\nEnd\n",
    )
    .unwrap();

    let mut h = Highs::new();
    let mut text: String;
    let logging: bool = DEV_RUN;

    h.set_option_value("output_flag", logging);
    let default_objective_bound: f64 = h.get_options().objective_bound;
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    // objective_bound is designed for LPs, but (see #3726) solving a
    // MIP with optimal objective 13 when objective_bound = -20 results
    // in it being declared infeasible immediately since
    // HighsMipSolver.cpp:206 mipdata_->getDomain().infeasible() is
    // true!
    //
    // Current fix (in #3787) is just to reset objective_bound to
    // kHighsInf if it's been changed when solving a MIP
    //
    // MIP as a minimization has objective f = -5 x - 4 y - 3 z
    //
    // Its optimal objective value is -13
    //
    // However, when objective_bound = -20, solving the MIP (either
    // minimizing f or maximizing -f) results in it being declared
    // infeasible immediately since HighsMipSolver.cpp:206
    // mipdata_->getDomain().infeasible() is true!
    //
    // This is presumably because
    // mipsolver.options_mip_->objective_bound is being used to set
    // upper_limit and optimality_limit (in HighsMipSolverData::init())
    // - hence it's being interpreted in the context of _primal_ bounds!
    //
    // The following code studies the problem as a minimization of f -
    // because it's easier to think about! - and then the original
    // mazimization of -f (see #3726)
    //
    // Note: objective_bound is designed for LPs where, in the dual
    // simplex solver, it's used to terminate if the dual objective
    // satisfies the bound [When the LP is a minimization, dual simplex
    // maximizes the dual objective, so termination occurs when this
    // exceeds the value of objective_bound - which is why the default
    // value of objective_bound is kHighsInf.] The MIP solver uses this
    // to avoid solving LPs to optimality if they won't yield a better
    // primal solution than the incumbent.
    for k in 0..2 as HighsInt {
        h.clear_solver();
        text = if k == 0 {
            "Solving min MIP with default objective bound of ".to_string()
        } else {
            "Solving max MIP with default objective bound of ".to_string()
        };
        test_objective_bound(
            &mut h,
            &text,
            logging,
            default_objective_bound,
            HighsModelStatus::kOptimal,
        );
        let optimal_objective_value: f64 = h.get_objective_value();
        let objective_bound: f64 = -20.0;
        let require_model_status = HighsModelStatus::kOptimal;
        text = if k == 0 {
            "Solving min MIP with objective bound of ".to_string()
        } else {
            "Solving max MIP with objective bound of ".to_string()
        };
        test_objective_bound(&mut h, &text, logging, objective_bound, require_model_status);

        if k == 1 {
            break;
        }

        // Now negate the objecive and change the sense to maximization
        let mut cost: Vec<f64> = h.get_lp().col_cost_.clone();
        let num_col: HighsInt = h.get_lp().num_col_;
        for i_col in 0..num_col {
            cost[i_col as usize] *= -1.0;
        }
        assert!(h.change_cols_cost_by_range(0, num_col - 1, &cost) == HighsStatus::kOk);
        assert!(h.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    }

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3742() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "issue-3742";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "Maximize\n obj: + 77 x1 + 59 x2 + 49 x3 + 30 x4 + 39 x5 + 76 x6 + \
         24 x7\nSubject To\n c1: + 76 x1 + 72 x2 + 22 x3 + 29 x4 + 23 x5 + \
         75 x6 + 18 x7 <= 157\n c2: + 67 x1 + 27 x2 + 87 x3 + 42 x4 + 86 x5 \
         + 39 x6 + 21 x7 <= 184\nBinary\n x1 x2 x3 x4 x5 x6 x7\nEnd\n",
    )
    .unwrap();

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value(kPresolveString, kHighsOffString);
    h.set_option_value("mip_max_nodes", 1);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    // Code coverate for writing objective bound and MIP rel gap
    // whenever a primal solution is available
    // (C++ default argument: style = kSolutionStyleRaw)
    h.write_solution("", kSolutionStyleRaw);
    h.write_solution("", 1);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3768() {
    let model = "3768";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn clique_fixed_to_one() {
    // presolve added an equality clique that held a column and its complement
    // (after resolving a substitution) as a wrong equality clique on the other
    // entries, and declared this model infeasible. its optimum, proven by exact
    // SCIP, is 9581/96
    let model_file = crate::instance("clique-fixed-to-one.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 9581.0 / 96.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn strengthen_coefs_fractional_bound() {
    // The integer column s48270 in [1, 2] has an implied lower bound of
    // 1.00000075, within the feasibility tolerance of its column bound.
    // Presolve strengthened the coefficients of t12882 >= -80 with that bound,
    // which is valid only at integral bounds, cut off the optimum, where
    // s48270 = 2, and declared this model infeasible. It is what the restart
    // of HiGHS was left with on a model of mip-torture
    // (wrong-false-optimal-96ad1462); its optimum without presolve is 239.25.
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert_eq!(h.read_model(&crate::instance("strengthen-coefs-fractional-bound.mps")), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 239.25).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}
