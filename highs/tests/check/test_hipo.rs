//! Port of `check/TestHipo.cpp`.
use highs::highs_api::highs::Highs;
use highs::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsSolution;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::HighsStatus;
use highs::model::highs_model::HighsModel;
use highs::util::stringutil::is_substring_case;
use highs::ipm::hipo::auxiliary::int_config::Int;
use highs::ipm::hipo::factorhighs::factor_highs::{FHsolver, StopCallback};
use highs::ipm::hipo::factorhighs::factor_highs_c_api::*;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

fn run_hipo_test(
    highs: &mut Highs,
    model: &str,
    expected_obj: f64,
    expected_model_status: HighsModelStatus,
    presolve: &str,
) {
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("timeless_log", kHighsOnString);
    highs.set_option_value("presolve", presolve);

    let filename = crate::instance(model);
    highs.read_model(&filename);

    let status = highs.run();
    assert!(status == HighsStatus::kOk);
    assert!(*highs.get_model_status() == expected_model_status);

    if expected_model_status == HighsModelStatus::kOptimal {
        let actual_obj = highs.get_objective_value();
        assert!((actual_obj - expected_obj).abs() / expected_obj.abs() < 1e-4);
    }
}

fn run_hipo_test_optimal(highs: &mut Highs, model: &str, expected_obj: f64) {
    run_hipo_test(highs, model, expected_obj, HighsModelStatus::kOptimal, kHighsOnString);
}

#[test]
fn test_hipo_afiro() {
    let mut highs = Highs::default();
    run_hipo_test_optimal(&mut highs, "afiro.mps", -464.753);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_deterministic() {
    // Test that hipo finds the exact same solution if run twice

    let model = "80bau3b.mps";
    let expected_obj = 9.8722e5;

    let mut highs = Highs::default();
    highs.set_option_value(kRunCrossoverString, kHighsOffString);

    run_hipo_test_optimal(&mut highs, model, expected_obj);
    let solution_1: HighsSolution = highs.get_solution().clone();
    let iter_1 = highs.get_info().ipm_iteration_count;

    run_hipo_test_optimal(&mut highs, model, expected_obj);
    let solution_2: HighsSolution = highs.get_solution().clone();
    let iter_2 = highs.get_info().ipm_iteration_count;

    assert!(iter_1 == iter_2);
    assert!(solution_1.value_valid == solution_2.value_valid);
    assert!(solution_1.dual_valid == solution_2.dual_valid);
    assert!(solution_1.col_value == solution_2.col_value);
    assert!(solution_1.row_value == solution_2.row_value);
    assert!(solution_1.col_dual == solution_2.col_dual);
    assert!(solution_1.row_dual == solution_2.row_dual);
}

#[test]
fn test_hipo_options() {
    // test all combinations of options for hipo

    let model = "adlittle.mps";
    let expected_obj = 2.2549e5;
    let mut highs = Highs::default();

    let orders = [kHighsChooseString, kHipoMetisString, kHipoAmdString, kHipoRcmString];
    let systems = [kHighsChooseString, kHipoNormalEqString, kHipoAugmentedString];
    let parallels = [kHighsOnString, kHighsOffString, kHighsChooseString];
    let partypes = [kHipoTreeString, kHipoNodeString, kHipoBothString];

    for order in orders {
        highs.set_option_value(kHipoOrderingString, order);
        for system in systems {
            highs.set_option_value(kHipoSystemString, system);
            for parallel in parallels {
                highs.set_option_value(kParallelString, parallel);
                for partype in partypes {
                    highs.set_option_value(kHipoParallelString, partype);
                    run_hipo_test_optimal(&mut highs, model, expected_obj);
                }
            }
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_qp() {
    let mut highs = Highs::default();
    run_hipo_test_optimal(&mut highs, "qptestnw.lp", -6.4500);
    run_hipo_test_optimal(&mut highs, "qjh.lp", -5.2500);
    run_hipo_test_optimal(&mut highs, "primal1.mps", -3.501296e-2);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_infeas() {
    let expected_status = HighsModelStatus::kInfeasible;
    let mut highs = Highs::default();
    run_hipo_test(&mut highs, "bgetam.mps", 0.0, expected_status, "off");
    run_hipo_test(&mut highs, "forest6.mps", 0.0, expected_status, "off");
    run_hipo_test(&mut highs, "klein1.mps", 0.0, expected_status, "off");
    Highs::reset_thread_scheduler(true);
}

fn colwise_lp(
    cost: &[f64],
    col: (&[f64], &[f64]),
    row: (&[f64], &[f64]),
    start: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = cost.len() as HighsInt;
    lp.num_row_ = row.0.len() as HighsInt;
    lp.col_cost_ = cost.to_vec();
    lp.col_lower_ = col.0.to_vec();
    lp.col_upper_ = col.1.to_vec();
    lp.row_lower_ = row.0.to_vec();
    lp.row_upper_ = row.1.to_vec();
    lp.a_matrix_.start_ = start.to_vec();
    lp.a_matrix_.index_ = index.to_vec();
    lp.a_matrix_.value_ = value.to_vec();
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp
}

#[test]
fn test_hipo_empty_row_infeas() {
    // HiPO removes rows without entries, including those left empty once fixed
    // columns are removed. A removed row must still hold as 0 vs its bounds.
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("presolve", kHighsOffString);

    // 0 >= 2^-12, next to a row that is fine
    let lp = colwise_lp(&[-1.0], (&[0.0], &[3.0]), (&[0.000244140625, -kHighsInf], &[kHighsInf, 23.5]), &[0, 1], &[1], &[9.0]);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    // 9 * y <= -10 with y fixed at -1, so the row is empty once y is removed
    let lp = colwise_lp(&[2.0, 5.0], (&[-3.0, -1.0], &[5.0, -1.0]), (&[-kHighsInf], &[-10.0]), &[0, 0, 1], &[0], &[9.0]);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_no_rows_left() {
    // Once y is removed as fixed, the row 9 * y <= -8 is empty and holds, so
    // HiPO solves a model without rows. The multifrontal factorisation used to
    // crash on its empty normal equations.
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("hipo_factor", kHipoFactorMultifrontal);

    let lp = colwise_lp(&[2.0, 5.0], (&[-3.0, -1.0], &[5.0, -1.0]), (&[-kHighsInf], &[-8.0]), &[0, 0, 1], &[0], &[9.0]);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_objective_value() + 11.0).abs() < 1e-6);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_unknown_point_feasibility() {
    // When HiPO stops without a conclusion, the KKT check labels its point.
    // Here x0 + x1 >= 1 is violated by 1e-5, which a relative measure scaled
    // by the bound 1e4 of x1 hides. Only a claim of optimality may keep such
    // a point; an unknown one is not primal feasible.
    use highs::lp_data::highs_info::HighsInfo;
    use highs::lp_data::highs_solution::lp_no_basis_kkt_check;
    let mut options = HighsOptions::default();
    options.output_flag = dev_run;
    let lp = colwise_lp(&[1.0, 0.0], (&[0.0, 0.0], &[1e4, 1e4]), (&[1.0], &[kHighsInf]), &[0, 1, 2], &[0, 0], &[1.0, 1.0]);
    let mut solution = HighsSolution::default();
    solution.col_value = vec![0.99999, 0.0];
    solution.row_value = vec![0.99999];
    solution.col_dual = vec![0.0, 0.0];
    solution.row_dual = vec![1.0];
    solution.value_valid = true;
    solution.dual_valid = true;

    let mut info = HighsInfo::default();
    let mut model_status = HighsModelStatus::kUnknown;
    lp_no_basis_kkt_check(&mut model_status, &mut info, &lp, &solution, &options, "");
    assert!(model_status == HighsModelStatus::kUnknown);
    assert!(info.primal_solution_status == kSolutionStatusInfeasible);

    // The same point within the tolerance is feasible
    solution.col_value = vec![1.0 - 1e-8, 0.0];
    solution.row_value = vec![1.0 - 1e-8];
    lp_no_basis_kkt_check(&mut model_status, &mut info, &lp, &solution, &options, "");
    assert!(info.primal_solution_status == kSolutionStatusFeasible);
}

#[test]
fn test_ipx_imprecise_gap_optimal() {
    // IPX ends imprecise on this LP with a point that is primal feasible and a
    // primal-dual objective gap of 15 times the tolerance. As for a claim of
    // optimality, the gap may be up to 100 times the tolerance: only the primal
    // tolerances are held exactly when the KKT check promotes an unknown point
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kIpxString);
    highs.set_option_value("run_crossover", kHighsOffString);
    highs.set_option_value("presolve", kHighsOffString);
    let model = crate::instance("ipx-imprecise-gap.mps");
    assert!(highs.read_model(&model) == HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_info().objective_function_value - 0.125).abs() < 1e-6);
    assert!(highs.get_info().primal_solution_status == kSolutionStatusFeasible);
}

#[test]
fn test_hipo_near_feasible_infeasible() {
    // An LP that misses feasibility by about 1e-5. HiPO stalls with growing
    // multipliers and residuals that eventually blow up; the multipliers
    // still certify infeasibility, which IPX alone does not find.
    let mut highs = Highs::default();
    highs.set_option_value("hipo_system", kHipoNormalEqString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    run_hipo_test(&mut highs, "hipo-near-feasible-infeasible.mps", 0.0, HighsModelStatus::kInfeasible, kHighsOffString);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_diverged_dual_feasible() {
    // A feasible LP with optimum 374.5. After a bad direction, one step blows
    // the dual iterate up to about 1e266, where the dual objective diverges and
    // the dual residuals look small next to the iterate. That is no proof of
    // infeasibility.
    let mut highs = Highs::default();
    highs.set_option_value("threads", 1);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    run_hipo_test(&mut highs, "hipo-diverged-dual-feasible.mps", 374.5, HighsModelStatus::kOptimal, kHighsOffString);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_small_row_feasible() {
    // An LP with optimum 302.5 and the row -512 z = 0. Without crossover HiPO
    // used to stop with z about 4e-8, which violates that row by 2.3e-5: the
    // KKT check divides the residual by the largest active bound, 1952. Every
    // row of the point returned as optimal must hold to the tolerance. With
    // reference BLAS HiPO hands over to IPX, whose point missed the same row by
    // 3.5e-6, since IPX also scales its tolerance by the norm of the bounds.
    let mut highs = Highs::default();
    highs.set_option_value("threads", 1);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    run_hipo_test(&mut highs, "hipo-small-row-violated.mps", 302.5, HighsModelStatus::kOptimal, kHighsOffString);
    let lp = highs.get_lp();
    let x = &highs.get_solution().col_value;
    let a = &lp.a_matrix_;
    for i in 0..lp.num_row_ {
        let (mut activity, mut size) = (0.0f64, 1.0f64);
        for j in 0..lp.num_col_ as usize {
            for el in a.start_[j] as usize..a.start_[j + 1] as usize {
                if a.index_[el] == i {
                    activity += a.value_[el] * x[j];
                    size = size.max((a.value_[el] * x[j]).abs());
                }
            }
        }
        assert!(activity >= lp.row_lower_[i as usize] - 1e-7 * size);
        assert!(activity <= lp.row_upper_[i as usize] + 1e-7 * size);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_empty_ranged_row_infeas() {
    // A ranged row becomes -s = 0 with s in its range, so a ranged row without
    // entries is no empty row to HiPO. Here 2^-14 <= 0 <= 0.3126 cannot hold,
    // but next to the bound 3264 of another row the residual of the point
    // looked small, and without crossover HiPO called the LP optimal.
    let mut highs = Highs::default();
    highs.set_option_value("threads", 1);
    highs.set_option_value("hipo_system", kHipoAugmentedString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    run_hipo_test(&mut highs, "hipo-empty-ranged-row.mps", 0.0, HighsModelStatus::kInfeasible, kHighsOffString);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_ray_stalls() {
    // An unbounded LP, maximised, on which HiPO and IPX both stall with the
    // primal residual stuck: their iterates move along no ray. A ray of the LP
    // is found by minimising c^T d over the directions that keep every bound.
    let mut highs = Highs::default();
    highs.set_option_value("threads", 1);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    highs.set_option_value("allow_unbounded_or_infeasible", true);
    run_hipo_test(&mut highs, "hipo-ray-stalls.mps", 0.0, HighsModelStatus::kUnboundedOrInfeasible, kHighsOffString);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_elastic_infeasible() {
    // An LP that misses feasibility by 3.8e-6 in one row. HiPO stalls at a
    // point that is feasible to its own measure, and the multipliers of its
    // iterate certify nothing. The row multipliers of the elastic LP, which
    // minimises the violation of the rows, are a Farkas certificate.
    let mut highs = Highs::default();
    highs.set_option_value("threads", 1);
    highs.set_option_value("hipo_system", kHipoAugmentedString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    run_hipo_test(&mut highs, "hipo-elastic-infeasible.mps", 0.0, HighsModelStatus::kInfeasible, kHighsOffString);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_elastic_infeasible_equality() {
    // The LP above, with its violated ranged row written as an equality row
    // and a slack column. The violation lowers the equality row's activity,
    // so the certificate needs the elastic column that lowers it.
    let mut highs = Highs::default();
    highs.set_option_value("threads", 1);
    highs.set_option_value("hipo_system", kHipoAugmentedString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    run_hipo_test(&mut highs, "hipo-elastic-infeasible-equality.mps", 0.0, HighsModelStatus::kInfeasible, kHighsOffString);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_presolve_offset_gap() {
    // Presolve removes a column of this LP and moves about 1445 into the
    // objective offset, where the optimum is 0. Relative to the objective less
    // that offset, a gap of 1e-5 looked like 7e-9.
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("hipo_system", kHipoAugmentedString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    highs.read_model(&crate::instance("hipo-presolve-offset-gap.mps"));
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(highs.get_objective_value().abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_ipx_diverged_feasible() {
    // HiPO reaches the optimum of this feasible LP, of 312.875, and gives its
    // point to IPX for crossover. On reference BLAS, IPX's dual iterate then
    // diverges and IPX called the LP primal infeasible with nothing to prove it
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOnString);
    for system in [kHighsChooseString, kHipoAugmentedString, kHipoNormalEqString] {
        highs.set_option_value("hipo_system", system);
        highs.read_model(&crate::instance("hipo-ipx-diverged-feasible.mps"));
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!((highs.get_objective_value() - 312.875).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_normaleq_stalls() {
    // Near the optimum of this LP, of 243.5, the normal equations give no
    // usable direction with any factorisation, and HiPO stopped at a point that
    // misses the primal tolerance, with nothing to promote it. The augmented
    // system finishes the solve
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    for system in [kHighsChooseString, kHipoNormalEqString] {
        highs.set_option_value("hipo_system", system);
        highs.read_model(&crate::instance("hipo-normaleq-stalls.mps"));
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!((highs.get_objective_value() - 243.5).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_blown_direction_step() {
    // Near the optimum of this LP, of 32.125, one direction blew up and HiPO
    // took almost no step along it. The next, good step looked tiny next to
    // that direction, so HiPO called it stagnation and stopped short of the
    // primal tolerance, with no answer. Seen with 64-bit HighsInt on reference
    // BLAS
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    highs.set_option_value("hipo_system", kHipoAugmentedString);
    highs.read_model(&crate::instance("hipo-blown-direction-step.mps"));
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_objective_value() - 32.125).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_blown_direction_no_switch() {
    // Near the optimum of this LP, of 2279/8, already on the augmented system
    // and FactorHighs, a direction blows up to dx/x of 1.7e119 and HiPO takes
    // almost no step along it. The next step is good, but its direction looks
    // tiny next to the blown one. With nothing left to switch to, HiPO stopped
    // as stagnated, fell back to an earlier iterate that fails the KKT check,
    // and ended with no answer. Seen on reference BLAS at 32 and 64 bits
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    highs.set_option_value("hipo_system", kHipoAugmentedString);
    highs.read_model(&crate::instance("hipo-blown-direction-no-switch.mps"));
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_objective_value() - 284.875).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_blown_direction_restarts() {
    // In each of these LPs a direction blows up, to dx/x of 1e73 or more, and
    // HiPO's step along it damages the iterate. The next direction looks tiny
    // next to it, which HiPO takes as stagnation: it switches the linear solver
    // and goes back to its best iterate, and then solves the LP. Judged by the
    // step taken instead, HiPO went on from the damaged iterate and stopped
    // with no answer, called the LP unbounded, or returned a point that misses
    // a row by 1.6e-4. All three were seen in static builds on reference BLAS,
    // the last also on OpenBLAS; the path depends on the build
    let cases = [
        ("hipo-blown-direction-stall", kHipoNormalEqString, kHighsOffString, -57.),
        ("hipo-blown-direction-unbounded", kHighsChooseString, kHighsOffString, -155.),
        ("hipo-blown-direction-infeasible-point", kHighsChooseString, kHighsChooseString, -89.125),
    ];
    let feas_tol = 1e-6;
    for (model, system, presolve, optimum) in cases {
        let mut highs = Highs::default();
        highs.set_option_value("output_flag", dev_run);
        highs.set_option_value("solver", kHipoString);
        highs.set_option_value("threads", 1);
        highs.set_option_value("presolve", presolve);
        highs.set_option_value(kRunCrossoverString, kHighsOffString);
        highs.set_option_value("hipo_system", system);
        highs.read_model(&crate::instance(&format!("{model}.mps")));
        assert!(highs.run() == HighsStatus::kOk, "{model}");
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal, "{model}");
        assert!((highs.get_objective_value() - optimum).abs() < 1e-6, "{model}");

        // The point must satisfy every row and bound of the model as read
        let lp = highs.get_lp();
        let x = &highs.get_solution().col_value;
        let mut a = lp.a_matrix_.clone();
        a.ensure_colwise();
        let mut activity = vec![0.0; lp.num_row_ as usize];
        for j in 0..lp.num_col_ as usize {
            assert!(x[j] >= lp.col_lower_[j] - feas_tol, "{model}");
            assert!(x[j] <= lp.col_upper_[j] + feas_tol, "{model}");
            for k in a.start_[j] as usize..a.start_[j + 1] as usize {
                activity[a.index_[k] as usize] += a.value_[k] * x[j];
            }
        }
        for i in 0..lp.num_row_ as usize {
            assert!(activity[i] >= lp.row_lower_[i] - feas_tol, "{model}");
            assert!(activity[i] <= lp.row_upper_[i] + feas_tol, "{model}");
        }
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn test_hipo_step_past_boundary() {
    // Maximise x subject to -x <= -5 and x >= 5: unbounded. The column and the
    // slack of the row reach their dual bound at almost the same step, and
    // Mehrotra's heuristic asked for a dual step a little past the damped step
    // to the boundary. The slack's dual turned negative and HiPO stopped with
    // an error
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0];
    lp.col_lower_ = vec![5.0];
    lp.col_upper_ = vec![kHighsInf];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![-5.0];
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![-1.0];
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    highs.set_option_value("allow_unbounded_or_infeasible", true);
    for system in [kHipoNormalEqString, kHipoAugmentedString] {
        highs.set_option_value("hipo_system", system);
        highs.pass_model(lp.clone());
        assert!(highs.run() == HighsStatus::kOk);
        let status = *highs.get_model_status();
        assert!(
            status == HighsModelStatus::kUnbounded
                || status == HighsModelStatus::kUnboundedOrInfeasible
        );
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_augmented_restart() {
    // One free column in 28 rows, with redundant equality rows, so the optimal
    // duals are unbounded. The optimum is x = 3/4 at -12.5, which the stored
    // duals prove. On reference BLAS the normal equations lost the direction
    // near the optimum, and a bad step pushed the duals far along their optimal
    // set. The augmented system stalled at that iterate, and HiPO stopped
    // without an answer
    let inf = kHighsInf;
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 28;
    lp.offset_ = 4.0;
    lp.col_cost_ = vec![-22.0];
    lp.col_lower_ = vec![-inf];
    lp.col_upper_ = vec![inf];
    lp.row_lower_ = vec![
        -inf, 0.5, 0.0, -1.0, -inf, 0.0, -inf, -3.0, 0.0, -1.5, -0.5, -6.25, -1.0, 4.5, 0.75,
        -inf, -inf, -0.25, 3.0, 1.25, -1.75, 5.25, -inf, -3.0, -inf, 0.0, 0.25, -inf,
    ];
    lp.row_upper_ = vec![
        0.25, 3.5, inf, inf, 3.0, 0.0, -3.0, 2.5, inf, 3.5, inf, -2.25, inf, 4.5, 0.75, -1.75,
        0.5, 0.75, 3.0, inf, 0.25, 5.25, 0.0, 1.5, -3.75, 2.0, 4.25, 2.5,
    ];
    lp.a_matrix_.start_ = vec![0, 16];
    lp.a_matrix_.index_ = vec![0, 1, 6, 8, 9, 11, 13, 14, 15, 17, 18, 19, 20, 21, 24, 26];
    lp.a_matrix_.value_ = vec![
        -1.0, 4.0, -6.0, 4.0, 2.0, -5.0, 6.0, 1.0, -3.0, 1.0, 4.0, 5.0, -1.0, 7.0, -5.0, 3.0,
    ];
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    for system in [kHighsChooseString, kHipoNormalEqString, kHipoAugmentedString] {
        highs.set_option_value("hipo_system", system);
        highs.pass_model(lp.clone());
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!((highs.get_info().objective_function_value + 12.5).abs() < 1e-6);
        assert!((highs.get_solution().col_value[0] - 0.75).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_augmented_restart_progress() {
    // A feasibility LP: no costs, and one column in [5, 10] that consistent
    // equality rows fix at 11/2. On reference BLAS the normal equations break
    // down and the augmented system stalls where they left it, with the dual
    // gap at 2.6e-7. Its best iterate beat the one it was given only by
    // rounding, which kept HiPO from starting the augmented system afresh, and
    // it stopped without an answer. Upstream called the LP infeasible
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    for system in [kHighsChooseString, kHipoNormalEqString] {
        highs.set_option_value("hipo_system", system);
        highs.read_model(&crate::instance("hipo-augmented-restart-progress.mps"));
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(highs.get_info().objective_function_value.abs() < 1e-6);
        assert!((highs.get_solution().col_value[0] - 5.5).abs() < 1e-6);
    }
    // Three columns and 34 rows with an optimum of -37 at (35/4, 5/4, -19/8).
    // On reference BLAS the augmented system stalled where the normal
    // equations left it, and HiPO stopped without an answer for the same
    // reason. Upstream called the LP infeasible or unbounded
    highs.set_option_value("hipo_system", kHighsChooseString);
    highs.read_model(&crate::instance("hipo-augmented-restart-stall.mps"));
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_info().objective_function_value + 37.).abs() < 1e-6);
    assert!((highs.get_solution().col_value[0] - 8.75).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_presolve_row_scale() {
    // Ten columns and 35 rows, a maximisation with an optimum of -3563/8.
    // Presolve substitutes a column out of the ranged row c60199, whose side
    // grows from -1.80 to 64.4. HiPO met that row to 3e-8 of its new size,
    // and postsolve left the original row violated by 1.97e-6, 1.1e-6 of its
    // size, with status Optimal on every BLAS
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsChooseString);
    highs.set_option_value(kRunCrossoverString, kHighsOffString);
    highs.read_model(&crate::instance("hipo-presolve-row-scale.mps"));
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_info().objective_function_value + 445.375).abs() < 1e-6 * 445.375);
    let mut primal_feasibility_tolerance = 0.0;
    highs.get_option_value("primal_feasibility_tolerance", &mut primal_feasibility_tolerance);
    assert!(
        highs::lp_data::highs_solution::max_scaled_violation(highs.get_lp(), &highs.get_solution().col_value)
            <= primal_feasibility_tolerance
    );
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_ipx_gap_stall() {
    // Four columns and 20 rows, a maximisation with an optimum of 2789/8 at
    // (4, -9/4, 0, -41/8). On reference BLAS HiPO hands crossover a feasible
    // point whose gap IPX cannot close: complementarity is zero and the gap is
    // a dual residual within the tolerance that its steps leave as it is. No
    // stall was counted, and IPX repeated the iterate until the time limit
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("solver", kHipoString);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value(kRunCrossoverString, kHighsOnString);
    highs.set_option_value("time_limit", 10.0);
    highs.read_model(&crate::instance("hipo-ipx-gap-stall.mps"));
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_info().objective_function_value - 348.625).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_freevar() {
    let expected_status = HighsModelStatus::kOptimal;
    let mut highs = Highs::default();
    run_hipo_test(&mut highs, "perold.mps", -9.381e3, expected_status, "on");
    run_hipo_test(&mut highs, "perold.mps", -9.381e3, expected_status, "off");
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3369() {
    // min   x
    // s.t.  x >= 1
    //       . <= 5 (empty row)

    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0];
    lp.col_lower_ = vec![-kHighsInf];
    lp.col_upper_ = vec![kHighsInf];
    lp.row_lower_ = vec![1.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 5.0];
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    h.set_option_value("solver", "hipo");
    h.set_option_value("run_crossover", "off");
    h.set_option_value("presolve", "off");
    let status = h.run();
    assert!(status == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    // hipo used to fail after many iterations and restart with ipx because the
    // slack of the empty row was set incorrectly in the post-processing.
    assert!(h.get_info().ipm_iteration_count < 10);
}

#[test]
fn issue_3749() {
    // max x0 + x1 - x0^2 - x1^2 - x0 x1
    // s.t. x0 + x1 <= 10, 0 <= x <= 10
    // optimum 1/3 at (1/3, 1/3)
    let mut model1 = HighsModel::default();
    model1.lp_.num_col_ = 2;
    model1.lp_.num_row_ = 1;
    model1.lp_.col_cost_ = vec![1.0, 1.0];
    model1.lp_.col_lower_ = vec![0.0, 0.0];
    model1.lp_.col_upper_ = vec![10.0, 10.0];
    model1.lp_.row_lower_ = vec![-kHighsInf];
    model1.lp_.row_upper_ = vec![10.0];
    model1.lp_.a_matrix_.start_ = vec![0, 1, 2];
    model1.lp_.a_matrix_.index_ = vec![0, 0];
    model1.lp_.a_matrix_.value_ = vec![1.0, 1.0];
    model1.hessian_.dim_ = 2;
    model1.hessian_.format_ = HessianFormat::kTriangular;
    model1.hessian_.start_ = vec![0, 2, 3];
    model1.hessian_.index_ = vec![0, 1, 1];
    model1.hessian_.value_ = vec![-2.0, -1.0, -2.0];

    // max x0 + 2 x1 - 0.5 x2 + 0.5 x'Qx, Q = [-2 -1 0; -1 -3 1; 0 1 -2]
    // s.t. x0 + x1 + x2 <= 3, 0 <= x0, x1 <= 10, x2 = 2
    // optimum -2.5 at (0, 1, 2)
    let mut model2 = HighsModel::default();
    model2.lp_.num_col_ = 3;
    model2.lp_.num_row_ = 1;
    model2.lp_.col_cost_ = vec![1.0, 2.0, -0.5];
    model2.lp_.col_lower_ = vec![0.0, 0.0, 2.0];
    model2.lp_.col_upper_ = vec![10.0, 10.0, 2.0];
    model2.lp_.row_lower_ = vec![-kHighsInf];
    model2.lp_.row_upper_ = vec![3.0];
    model2.lp_.a_matrix_.start_ = vec![0, 1, 2, 3];
    model2.lp_.a_matrix_.index_ = vec![0, 0, 0];
    model2.lp_.a_matrix_.value_ = vec![1.0, 1.0, 1.0];
    model2.hessian_.dim_ = 3;
    model2.hessian_.format_ = HessianFormat::kTriangular;
    model2.hessian_.start_ = vec![0, 2, 4, 5];
    model2.hessian_.index_ = vec![0, 1, 1, 2, 2];
    model2.hessian_.value_ = vec![-2.0, -1.0, -3.0, 1.0, -2.0];

    let tests: Vec<(HighsModel, f64)> = vec![(model1, 1.0 / 3.0), (model2, -2.5)];
    let tol = 1e-6;

    let solve = |model: &HighsModel, solution: &mut HighsSolution, obj: &mut f64, iter: &mut HighsInt| {
        let mut h = Highs::default();
        h.set_option_value("output_flag", dev_run);
        h.set_option_value("solver", kHipoString);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("time_limit", 5);
        assert!(h.pass_model(model.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        *solution = h.get_solution().clone();
        *obj = h.get_objective_value();
        *iter = h.get_info().ipm_iteration_count;
        Highs::reset_thread_scheduler(true);
    };

    for test in &tests {
        let mut max_model = test.0.clone();
        max_model.lp_.sense_ = ObjSense::kMaximize;

        let mut min_model = test.0.clone();
        min_model.lp_.sense_ = ObjSense::kMinimize;
        for val in min_model.lp_.col_cost_.iter_mut() {
            *val = -*val;
        }
        for val in min_model.hessian_.value_.iter_mut() {
            *val = -*val;
        }

        let (mut max_sol, mut min_sol) = (HighsSolution::default(), HighsSolution::default());
        let (mut max_obj, mut min_obj) = (0.0, 0.0);
        let (mut max_iter, mut min_iter): (HighsInt, HighsInt) = (0, 0);
        solve(&max_model, &mut max_sol, &mut max_obj, &mut max_iter);
        solve(&min_model, &mut min_sol, &mut min_obj, &mut min_iter);

        assert!((max_obj - test.1).abs() < tol);
        assert!((max_obj + min_obj).abs() < tol);
        assert!(max_iter == min_iter);

        // primal values coincide, duals have opposite sign
        for i in 0..max_model.lp_.num_col_ as usize {
            assert!((max_sol.col_value[i] - min_sol.col_value[i]).abs() < tol);
            assert!((max_sol.col_dual[i] + min_sol.col_dual[i]).abs() < tol);
        }
        for i in 0..max_model.lp_.num_row_ as usize {
            assert!((max_sol.row_value[i] - min_sol.row_value[i]).abs() < tol);
            assert!((max_sol.row_dual[i] + min_sol.row_dual[i]).abs() < tol);
        }
    }
}

// A stop callback that returns nonzero stops the METIS and AMD orderings,
// which then fail. HiPO uses this for its time limit. The matrix is a grid
// Laplacian, large enough that both orderings check the callback
#[test]
fn test_hipo_ordering_stop() {
    if !HighsExternalApi::is_available::<highs_extras::metis>()
        || !HighsExternalApi::is_available::<highs_extras::amd>()
    {
        return;
    }
    // Lower triangle, with the diagonal, in CSC format
    let m: Int = 300;
    let n: Int = m * m;
    let mut ptr: Vec<Int> = vec![0];
    let mut rows: Vec<Int> = Vec::new();
    for k in 0..n {
        rows.push(k);
        if k % m < m - 1 {
            rows.push(k + 1);
        }
        if k + m < n {
            rows.push(k + m);
        }
        ptr.push(rows.len() as Int);
    }
    let nz = rows.len() as Int;
    let mut perm: Vec<Int> = vec![0; n as usize];

    let mut FH = FHsolver::default();
    assert!(FH.reorder_metis(n, nz, &rows, &ptr, &mut perm, false, 0) == 0);
    assert!(FH.reorder_amd(n, nz, &rows, &ptr, &mut perm, false) == 0);

    let stop: StopCallback = std::sync::Arc::new(|| 1);
    FH.set_stop_callback(Some(stop));
    assert!(FH.reorder_metis(n, nz, &rows, &ptr, &mut perm, false, 0) != 0);
    assert!(FH.reorder_amd(n, nz, &rows, &ptr, &mut perm, false) != 0);
}

#[test]
fn test_hipo_linear_solver() {
    // problem size
    const n: HighsInt = 5;
    const nz: HighsInt = 10;

    // define the lower triangle in CSC format, with 0-based indexing
    let ptr: [HighsInt; (n + 1) as usize] = [0, 3, 5, 8, 9, 10];
    let rows: [HighsInt; nz as usize] = [0, 2, 3, 1, 2, 2, 3, 4, 3, 4];
    let vals: [f64; nz as usize] = [5., 3., 4., 3., 2., 9., -1., 1., 8., 1.];

    // matrix is spd, so expect all pivots to be positive
    let signs: [HighsInt; n as usize] = [1, 1, 1, 1, 1];

    // rhs and expected solution
    let mut rhs: [f64; n as usize] = [1., 2., 3., 4., 5.];
    let lhs: [f64; n as usize] = [
        0.457627118644068,
        1.118644067796610,
        -0.677966101694915,
        0.186440677966102,
        5.677966101694915,
    ];

    // initialise with default number of threads
    let num_threads = 0;
    let initialise_status = factor_highs_initialise(num_threads);
    if initialise_status != 0 {
        return;
    }

    let mut S = factor_highs_symbolic_create();
    let mut FH = factor_highs_create();

    // set options
    let logging_on = dev_run as HighsInt;
    factor_highs_set_logging(&mut FH, logging_on);

    let block_size = 64;
    factor_highs_set_block_size(&mut FH, block_size);

    let pivoting_off = 0;
    factor_highs_set_pivoting(&mut FH, pivoting_off);

    factor_highs_set_regularisation(&mut FH, 0.0, 0.0);

    let (parallel_tree, parallel_node) = (1, 1);
    factor_highs_set_parallel(&mut FH, parallel_tree, parallel_node);

    let (parallel_forward, parallel_backward, parallel_diag) = (1, 1, 1);
    factor_highs_set_parallel_solve(&mut FH, parallel_forward, parallel_backward, parallel_diag);

    // compute ordering with metis
    let mut perm: [HighsInt; n as usize] = [0; n as usize];
    let metis_status = factor_highs_reorder_metis(&mut FH, n, nz, &rows, &ptr, &mut perm);
    assert!(metis_status == 0);

    // perform analyse phase
    let analyse_status = factor_highs_analyse(&mut FH, &mut S, n, nz, &rows, &ptr, &signs, &perm);
    assert!(analyse_status == 0);

    // print extended statistics of symbolic factorisation
    let verbose = 1;
    factor_highs_symbolic_print(&mut FH, &mut S, verbose);

    // factorise the matrix
    let factorise_status = factor_highs_factorise(&mut FH, &S, n, nz, &rows, &ptr, &vals);
    assert!(factorise_status == 0);
    // Solves must not borrow storage behind the caller's symbolic handle.
    factor_highs_symbolic_destroy(S);

    // compute the inertia of the factorisation
    let (mut pos, mut neg, mut zero): (HighsInt, HighsInt, HighsInt) = (0, 0, 0);
    let zero_tolerance = 1e-16;
    factor_highs_inertia(&mut FH, &mut pos, &mut neg, &mut zero, zero_tolerance);

    // triangular solve
    let solve_status = factor_highs_solve(&mut FH, &mut rhs, 1);
    assert!(solve_status == 0);

    // compute error
    let mut error = 0.0;
    for i in 0..n as usize {
        error += (rhs[i] - lhs[i]).abs();
    }
    assert!(error < 1e-12);

    let mut pair = [1., 2., 3., 4., 5., -2., -4., -6., -8., -10., 42.];
    assert_ne!(factor_highs_solve(&mut FH, &mut pair[..9], 2), 0);
    assert_eq!(factor_highs_solve(&mut FH, &mut pair, 2), 0);
    assert_eq!(&pair[..5], &rhs);
    assert_eq!(&pair[5..10], &rhs.map(|x| -2. * x));
    assert_eq!(pair[10], 42.);

    // terminate
    factor_highs_destroy(FH);
    factor_highs_terminate();
}

#[test]
fn parallel_branches_share_a_separator() {
    // Eight dense branches meet in the final column. Form b = A * 1
    // independently, including the contributions to the separator.
    let width = 57;
    let n = 8 * width + 1;
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    let mut ptr = vec![0];
    let mut rhs = vec![0.; n];
    for j in 0..n {
        let end = (j / width + 1) * width;
        for i in (j..end.min(n-1)).chain([n-1]) {
            let v = if i == j { 1024. } else { ((i + j) % 7 + 1) as f64 / 8. };
            rows.push(i as Int);
            vals.push(v);
            rhs[i] += v;
            if i != j { rhs[j] += v; }
        }
        ptr.push(rows.len() as Int);
    }
    factor_highs_initialise(4);
    let mut solver = FHsolver::default();
    solver.set_block_size(8);
    solver.set_parallel(true, true);
    solver.set_parallel_solve(true, true, true);
    let mut s = factor_highs_symbolic_create();
    let perm: Vec<_> = (0..n as Int).collect();
    let nz = rows.len() as Int;
    assert_eq!(solver.analyse(&mut s, n as Int, nz, &rows, &ptr, &vec![1; n], &perm), 0);
    assert!(s.schedule().valid && s.schedule().count() >= 8);
    assert_eq!(factor_highs_factorise(&mut solver, &s, n as Int, nz, &rows, &ptr, &vals), 0);
    assert_eq!(solver.solve(&mut rhs, 1), 0);
    assert!(rhs.iter().all(|x| (x - 1.).abs() < 1e-12));
    factor_highs_terminate();
}

#[test]
fn test_hipo_serial_blas() {
    // Test that HiPO forces OpenBLAS to run in serial, unless
    // hipo_serial_blas is false
    if !HighsExternalApi::is_available::<highs_extras::blas>()
        || !is_substring_case(Some(highs_extras::blas::get_info().unwrap().provider), Some("openblas"))
    {
        return;
    }

    let initial_threads = highs_extras::blas::openblas_set_num_threads(0);

    let mut highs = Highs::default();
    let mut hipo_serial_blas = false;
    highs.get_option_value("hipo_serial_blas", &mut hipo_serial_blas);
    assert!(hipo_serial_blas);

    // By default, HiPO sets the number of OpenBLAS threads to 1
    let multiple_threads = highs_extras::blas::openblas_set_num_threads(2);
    run_hipo_test_optimal(&mut highs, "afiro.mps", -464.753);
    assert!(highs_extras::blas::openblas_set_num_threads(0) == 1);

    // OpenBLAS may be limited to a single thread, in which case the opt-out
    // cannot be observed
    if multiple_threads > 1 {
        // With hipo_serial_blas false, HiPO leaves the number of threads
        // unchanged
        assert!(highs_extras::blas::openblas_set_num_threads(2) == multiple_threads);
        highs.set_option_value("hipo_serial_blas", false);
        highs.clear_solver();
        run_hipo_test_optimal(&mut highs, "afiro.mps", -464.753);
        assert!(highs_extras::blas::openblas_set_num_threads(0) == multiple_threads);
    }

    highs_extras::blas::openblas_set_num_threads(initial_threads);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_hipo_dense_kernel_nan() {
    // A frontal matrix whose diagonal is all NaN, as a diverged iterate can
    // give. The pivot search found no column to swap in and swapped with
    // column -1, which in C++ wrote outside the matrix, the pivot signs and
    // the swaps, and in Rust panics. The kernel must reject the pivot.
    use highs::ipm::hipo::factorhighs::data_collector::DataCollector;
    use highs::ipm::hipo::factorhighs::dense_fact_kernel::dense_fact_k;
    use highs::ipm::hipo::factorhighs::factor_highs_options::FHoptions;
    use highs::ipm::hipo::factorhighs::return_values::kRetInvalidPivot;
    let n: Int = 3;
    let mut a = vec![f64::NAN; (n * n) as usize];
    let mut sign = vec![1 as Int; n as usize];
    let mut swaps = vec![0 as Int; n as usize];
    let (mut totalreg, mut pivot_2x2) = (vec![0.0; n as usize], vec![0.0; n as usize]);
    let data = DataCollector::default();
    let options = FHoptions::default();
    assert_eq!(
        dense_fact_k(b'U', n, &mut a, n, &mut sign, 1e-8, &mut totalreg, &mut swaps, &mut pivot_2x2, &data, &options),
        kRetInvalidPivot
    );
}
