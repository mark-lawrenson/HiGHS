//! Port of `check/TestPresolveRules.cpp`.
use highs::highs_api::highs::*;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::*;
use highs::lp_data::highs_callback::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_solution::*;
use highs::lp_data::highs_status::*;
use highs::mip::highs_clique_table::*;
use highs::mip::highs_mip_solver::*;
use highs::mip::highs_mip_solver_data::*;
use highs::parallel::highs_parallel;
use highs::parallel::highs_task_executor::*;
use highs::presolve::h_presolve::*;
use highs::presolve::highs_postsolve_stack::*;
use highs::util::highs_int::*;
use highs::util::highs_timer::*;

const dev_run: bool = false;

/// Initialize the solver without running presolve. Each rule test chooses
/// whether to set up domain propagation.
fn new_mip_solver(
    callback: &mut HighsCallback,
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    submip: bool,
    submip_level: HighsInt,
    profiling: &mut HighsProfiling,
) -> Box<HighsMipSolver> {
    let mut mipsolver = Box::new(HighsMipSolver::new(callback, options, lp, solution, submip, submip_level));
    mipsolver.timer_.start(0);
    profiling.initialize(true, true);
    mipsolver.set_profiling(std::mem::take(profiling));
    let mut mipdata = HighsMipSolverData::new(&mipsolver);
    mipdata.init_with_tables(&mipsolver, None, None);
    mipsolver.set_mipdata(Some(mipdata));
    mipsolver
}

fn mipdata(mipsolver: &mut HighsMipSolver) -> &mut HighsMipSolverData {
    mipsolver.mipdata_mut()
}

/// A binary model with columnwise matrix of `num_row` rows: the shape every
/// MIP test here builds.
fn mip_lp(
    sense: ObjSense,
    col_cost: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
    integrality: &[HighsVarType],
    row_lower: &[f64],
    row_upper: &[f64],
    start: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = col_cost.len() as HighsInt;
    lp.num_row_ = row_lower.len() as HighsInt;
    lp.sense_ = sense;
    lp.col_cost_ = col_cost.to_vec();
    lp.col_lower_ = col_lower.to_vec();
    lp.col_upper_ = col_upper.to_vec();
    lp.integrality_ = integrality.to_vec();
    lp.row_lower_ = row_lower.to_vec();
    lp.row_upper_ = row_upper.to_vec();
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = start.to_vec();
    lp.a_matrix_.index_ = index.to_vec();
    lp.a_matrix_.value_ = value.to_vec();
    lp
}

const C: HighsVarType = HighsVarType::kContinuous;
const I: HighsVarType = HighsVarType::kInteger;

#[test]
fn test_col_stuffing() {
    let mut lp = HighsLp::default();

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve_rule_test", kPresolveRuleColStuffing as HighsInt);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    // Initial sweep doesn't yield reductions, but switch it off for clarity
    assert_eq!(h.set_option_value("presolve_rule_off", 1 << kPresolveRuleInitialSweep), HighsStatus::kOk);
    let lp0 = true;
    let lp1 = true;
    let lp1a = true;
    let lp1b = true;

    if lp0 {
        lp.num_col_ = 3;
        lp.num_row_ = 1;
        lp.sense_ = ObjSense::kMaximize;
        lp.col_cost_ = vec![1.8, 0.9, 1.0];
        lp.col_lower_ = vec![0.0; 3];
        lp.col_upper_ = vec![1.0; 3];
        lp.row_lower_ = vec![-kHighsInf];
        lp.row_upper_ = vec![4.0];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, lp.num_col_];
        lp.a_matrix_.index_ = (0..lp.num_col_).collect();
        lp.a_matrix_.value_ = vec![3.0, 2.0, 2.0];

        for k in 0..2 {
            if dev_run {
                println!("\n3-variable knapsack: {}", if k == 0 { "LP" } else { "IP" });
            }
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            h.set_option_value("presolve_rule_test", kPresolveRuleColStuffing as HighsInt);
            h.run();
            if dev_run {
                h.write_solution("", 1);
            }
            lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
        }
        lp.clear();
    }

    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_lower_ = vec![0.0; 2];
    lp.col_upper_ = vec![1.0; 2];
    lp.row_lower_ = vec![2.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, lp.num_col_];
    lp.a_matrix_.index_ = (0..lp.num_col_).collect();
    let solvers = [kSimplexString, kIpmString, kHiPdlpString];
    if lp1 {
        lp.col_cost_ = vec![1.0; 2];
        lp.a_matrix_.value_ = vec![1.0; 2];
        presolve_off_on("Capturing neos-787933 issue", &lp, &mut h, &solvers, -1, -1, -1);
    }
    if lp1a {
        lp.col_cost_ = vec![2.0, 1.0];
        lp.a_matrix_.value_ = vec![1.0; 2];
        presolve_off_on("Variant A neos-787933 issue", &lp, &mut h, &solvers, -1, -1, -1);
    }
    if lp1b {
        lp.col_cost_ = vec![-2.0, -1.0];
        lp.a_matrix_.value_ = vec![1.0; 2];
        presolve_off_on("Variant B neos-787933 issue", &lp, &mut h, &solvers, -1, -1, -1);
    }
    lp.clear();

    Highs::reset_thread_scheduler(true);
}

/// The implied bound aggregation tests: probing on `lp` with the variable
/// bounds `add_bounds` puts into the implications, then the one row besides
/// row 0 must be `row_lower <= z + coeffs[1..] x <= row_upper`.
fn implied_bound_aggregation(
    lp: HighsLp,
    add_bounds: impl FnOnce(&mut HighsMipSolverData),
    row_lower: f64,
    row_upper: f64,
    coeffs_expected: [f64; 4],
) {
    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("presolve_rule_test", kPresolveRuleProbing as HighsInt);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = new_mip_solver(&mut callback, &options, &lp, &solution, false, 0, &mut profiling);
    mipsolver.setup_domain_propagation();

    add_bounds(mipdata(&mut mipsolver));

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut stack);
    assert_eq!(status, HighsModelStatus::kNotset);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;

    let postsolve_stack = &mipsolver.mipdata().progress.post_solve_stack;
    let presolved = mipsolver.model();
    let mut agg_row: HighsInt = -1;
    for i in 0..mipsolver.num_row() {
        if postsolve_stack.get_orig_row_index(i) == 0 {
            continue;
        }
        assert_eq!(agg_row, -1);
        agg_row = i;
    }
    assert!(agg_row >= 0);
    assert_eq!(presolved.row_lower_[agg_row as usize], row_lower);
    assert_eq!(presolved.row_upper_[agg_row as usize], row_upper);

    let mut coeffs = vec![0.0; 4];
    for j in 0..presolved.num_col_ as usize {
        for p in presolved.a_matrix_.start_[j] as usize..presolved.a_matrix_.start_[j + 1] as usize {
            if presolved.a_matrix_.index_[p] != agg_row {
                continue;
            }
            coeffs[postsolve_stack.get_orig_col_index(j as HighsInt) as usize] = presolved.a_matrix_.value_[p];
        }
    }
    assert_eq!(coeffs[0], coeffs_expected[0]);
    assert_eq!(coeffs[1], coeffs_expected[1]);
    assert_eq!(coeffs[2], coeffs_expected[2]);
    assert_eq!(coeffs[3], coeffs_expected[3]);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_implied_bound_aggregation() {
    // Three VLB rows on a continuous variable z with binary variables
    // x0, x1, x2 in a clique (from assignment equation). Probing should
    // discover the clique and aggregation should merge the three VLBs
    // into one stronger row.
    //
    // min z
    // x0 + x1 + x2 = 1
    // z >= 10*x0  (stored as -z + 10*x0 <= 0)
    // z >= 20*x1  (stored as -z + 20*x1 <= 0)
    // z >= 30*x2  (stored as -z + 30*x2 <= 0)
    // z >= 0, x0,x1,x2 binary
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[kHighsInf, 1.0, 1.0, 1.0],
        &[C, I, I, I],
        &[1.0, -kHighsInf, -kHighsInf, -kHighsInf],
        &[1.0, 0.0, 0.0, 0.0],
        &[0, 3, 5, 7, 9],
        &[1, 2, 3, 0, 1, 0, 2, 0, 3],
        &[-1.0, -1.0, -1.0, 1.0, 10.0, 1.0, 20.0, 1.0, 30.0],
    );
    // Populate VLBs: z >= 10*x0 (row 1), z >= 20*x1 (row 2), z >= 30*x2 (row 3)
    // The three VLBs form a clique, so aggregation merges them into one
    // row: z - 10*x0 - 20*x1 - 30*x2 >= 0
    implied_bound_aggregation(
        lp,
        |mipdata| {
            let implications = &mut mipdata.implications;
            implications.add_vlb(&mipdata.domains[0], 0, 1, 10.0, 0.0, 1);
            implications.add_vlb(&mipdata.domains[0], 0, 2, 20.0, 0.0, 2);
            implications.add_vlb(&mipdata.domains[0], 0, 3, 30.0, 0.0, 3);
        },
        0.0,
        kHighsInf,
        [1.0, -10.0, -20.0, -30.0],
    );
}

#[test]
fn test_implied_bound_aggregation_vub() {
    // Three VUB rows on a continuous variable z with binary variables
    // x0, x1, x2 where x0+x1+x2 = 2 (so at most one xi can be 0).
    // The complement literals (1-x0), (1-x1), (1-x2) form a clique.
    // VUBs have positive coefficients so the activating literal is x=0
    // (val=0), exercising the complement offset path in mergeCliques.
    //
    // max z
    // x0 + x1 + x2 = 2
    // z <= 10*x0 + 20  (stored as z - 10*x0 <= 20)
    // z <= 20*x1 + 10  (stored as z - 20*x1 <= 10)
    // z <= 30*x2        (stored as z - 30*x2 <= 0)
    // 0 <= z <= 30, x0,x1,x2 binary
    let lp = mip_lp(
        ObjSense::kMaximize,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[30.0, 1.0, 1.0, 1.0],
        &[C, I, I, I],
        &[2.0, -kHighsInf, -kHighsInf, -kHighsInf],
        &[2.0, 20.0, 10.0, 0.0],
        &[0, 3, 5, 7, 9],
        &[1, 2, 3, 0, 1, 0, 2, 0, 3],
        &[1.0, 1.0, 1.0, 1.0, -10.0, 1.0, -20.0, 1.0, -30.0],
    );
    // Populate VUBs with positive coef (val=0 complement path):
    // z <= 10*x0 + 20 (row 1), z <= 20*x1 + 10 (row 2), z <= 30*x2 (row 3)
    // The three VUBs form a clique, so aggregation merges them into one
    // row: z - 10*x0 - 20*x1 - 30*x2 <= -30
    implied_bound_aggregation(
        lp,
        |mipdata| {
            let implications = &mut mipdata.implications;
            implications.add_vub_bound(0, 1, 10.0, 20.0, 30.0, false, 1);
            implications.add_vub_bound(0, 2, 20.0, 10.0, 30.0, false, 2);
            implications.add_vub_bound(0, 3, 30.0, 0.0, 30.0, false, 3);
        },
        -kHighsInf,
        -30.0,
        [1.0, -10.0, -20.0, -30.0],
    );
}

#[test]
fn test_implied_bound_aggregation_vlb_floor() {
    // issue 3544: the VLB z >= 15*x1 + 5 has minimum 5 above the lower bound 0
    // of z. aggregation standardized it relative to the lower bound and replaced
    // its row, which lost z >= 5 when all literals are zero (possible due to the
    // set packing row). the minimum of every VLB is a valid lower bound: see
    // check/TestPresolveRules.cpp.
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[1000.0, 1.0, 1.0, 1.0],
        &[C, I, I, I],
        &[-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf],
        &[1.0, 0.0, -5.0, 0.0],
        &[0, 3, 5, 7, 9],
        &[1, 2, 3, 0, 1, 0, 2, 0, 3],
        &[-1.0, -1.0, -1.0, 1.0, 10.0, 1.0, 15.0, 1.0, 30.0],
    );
    implied_bound_aggregation(
        lp,
        |mipdata| {
            let implications = &mut mipdata.implications;
            implications.add_vlb(&mipdata.domains[0], 0, 1, 10.0, 0.0, 1);
            implications.add_vlb(&mipdata.domains[0], 0, 2, 15.0, 5.0, 2);
            implications.add_vlb(&mipdata.domains[0], 0, 3, 30.0, 0.0, 3);
        },
        5.0,
        kHighsInf,
        [1.0, -5.0, -15.0, -25.0],
    );
}

#[test]
fn test_implied_bound_aggregation_vub_ceiling() {
    // The VUB counterpart of test-implied-bound-aggregation-vlb-floor: see
    // check/TestPresolveRules.cpp.
    let lp = mip_lp(
        ObjSense::kMaximize,
        &[1.0, 0.0, 0.0, 0.0],
        &[-1000.0, 0.0, 0.0, 0.0],
        &[0.0, 1.0, 1.0, 1.0],
        &[C, I, I, I],
        &[-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf],
        &[1.0, 0.0, -5.0, 0.0],
        &[0, 3, 5, 7, 9],
        &[1, 2, 3, 0, 1, 0, 2, 0, 3],
        &[1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 15.0, 1.0, 30.0],
    );
    implied_bound_aggregation(
        lp,
        |mipdata| {
            let implications = &mut mipdata.implications;
            implications.add_vub(&mipdata.domains[0], 0, 1, -10.0, 0.0, 1);
            implications.add_vub(&mipdata.domains[0], 0, 2, -15.0, -5.0, 2);
            implications.add_vub(&mipdata.domains[0], 0, 3, -30.0, 0.0, 3);
        },
        -kHighsInf,
        -5.0,
        [1.0, 5.0, 15.0, 25.0],
    );
}

// test-weakly-dominated-col-upper is commented out in the C++.

#[test]
fn test_parallel_rows_cut_ordering() {
    // Rows 0 and 1 are parallel (both [1, 1]). Row 0 is marked as a
    // cut. detectParallelRowsAndCols must remove the cut row (0) and
    // keep the non-cut row (1), not the other way around.
    // Row 2 involves only col 0, breaking column parallelism.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![10.0, 10.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![5.0, 5.0, 3.0];
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0];

    let mut options = HighsOptions::default();
    options.presolve_rule_test = kPresolveRuleParallelRowsAndCols as HighsInt;
    options.presolve_rule_off = 1 << kPresolveRuleInitialSweep;
    options.output_flag = dev_run;

    let mut timer = HighsTimer::default();
    timer.start(0);

    let mut postsolve_stack = HighsPostsolveStack::default();
    postsolve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    // Mark parallel row 0 as a cut
    postsolve_stack.set_row_type(0, OrigRowType::kCut);

    let mut presolve = HPresolve::default();
    presolve.set_input(&mut lp, &options, -1, Some(&mut timer));
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut postsolve_stack);
    drop(presolve);
    timer.stop(0);
    assert_eq!(status, HighsModelStatus::kNotset);
    // One row must have been removed
    assert_eq!(lp.num_row_, 1);
    // The surviving row must be original row 1 (non-cut), not row 0 (cut)
    assert_eq!(postsolve_stack.get_orig_row_index(0), 1);
    assert!(!postsolve_stack.is_cut_row(0));
}

#[test]
fn test_effective_costs() {
    // Debugging ZeroObjSingletonContinuousCol for germanrr highlighted
    // the deficiency in computing the active_cost_norm when the
    // objective is f = z, with z = c^Tx and z free. In
    // HighsSolution.cpp is the method getEffectiveCosts that
    // substitutes all free column singletons into the objective to get
    // the "effective costs".
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let test_all = true;
    let test_lp1 = test_all;
    let test_lp2 = test_all;

    if test_lp1 {
        // A simpler example that reflects the behaviour observed with
        // germanrr: the presolved model had a large active_cost_norm but,
        // after postsolve, the model had active_cost_norm = 1.
        let cost = 1e5;
        let eps = 1e-4;
        let mut lp = HighsLp::default();
        lp.model_name_ = "LP1".to_string();
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![0.0, 0.0, 1.0];
        lp.col_lower_ = vec![0.0, 0.0, -kHighsInf];
        lp.col_upper_ = vec![1.0, 1.0, kHighsInf];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 3, 5];
        lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
        // The C++ initialiser list has six values for five entries; the
        // vector keeps all six.
        lp.a_matrix_.value_ = vec![cost, cost - eps, 1.0, 1.0, 1.0, 1.0];
        lp.row_lower_ = vec![0.0, 1.0];
        lp.row_upper_ = vec![0.0, 1.0];
        h.pass_model(lp);

        h.run();
        assert_eq!(h.get_info().active_cost_norm, cost);
    }
    if test_lp2 {
        // Finally gas11 has 61 free column singletons: 55 in the first
        // pass, and 6 in the second.
        let model_file = crate::instance("gas11.mps");
        assert_eq!(h.read_model(&model_file), HighsStatus::kWarning);
        assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);
        let return_status = h.run();
        assert_eq!(return_status, HighsStatus::kOk);
        let active_cost_norm = 2.000000001e+7;
        assert!((h.get_info().active_cost_norm - active_cost_norm).abs() <= 1e-8);
    }
}

#[test]
fn test_fourier_motzkin() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve_rule_test", kPresolveRuleFourierMotzkin as HighsInt);
    h.set_option_value("presolve_rule_logging", true);
    h.set_option_value("log_dev_level", 1);

    let lp0 = true;
    let lp1 = true; // Makes eliminations marginal, and leaves x2=0
    let lp2 = true;

    // No PDLP due to numerical issues with FM postsolve
    let solvers = [kSimplexString, kIpmString];

    // From "A novel linear optimization presolve technique based on
    // Fourier-Motzkin elimination", Zhang, Ploskas and Sahinidis,
    // Mathematical Programming Computation (2026) 18:345-378
    let mut lp = HighsLp::default();

    lp.num_col_ = 4;
    lp.num_row_ = 3;

    lp.col_cost_ = vec![0.0; 4];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![kHighsInf; 4];
    lp.col_upper_[0] = 40.0;

    lp.row_lower_ = vec![-kHighsInf; 3];
    lp.row_upper_ = vec![-30.0, 50.0, 40.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 3, 1, 2, 3, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, -1.0, 2.0, 1.0, 2.0, 3.0, -1.0, 3.0];

    if lp0 {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        presolve_off_on("FM example from paper", &lp, &mut h, &solvers, -1, -1, -1);
    }

    lp.col_upper_[0] = 5.0;
    lp.row_upper_ = vec![-30.0, 75.0, 50.0];

    if lp1 {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        presolve_off_on("FM example from paper - tightened", &lp, &mut h, &solvers, -1, -1, -1);
    }

    lp.col_cost_ = vec![1.0, 2.0, 3.0, 4.0];

    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);

    if lp2 {
        // Objective reformulation is needed since all costs are nonzero
        h.set_option_value("presolve_fm_obj_reformulation", true);
        presolve_off_on("FM example from paper - tightened and with costs", &lp, &mut h, &solvers, 1, 6, 6);
    }

    Highs::reset_thread_scheduler(true);
}

/// The parallel column tests: presolve with only the parallel rows and
/// columns rule leaves `num_col` columns, and the model solves to
/// `objective`.
fn parallel_cols_merge(lp: HighsLp, num_col: HighsInt, objective: f64) {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    h.set_option_value("presolve_rule_test", kPresolveRuleParallelRowsAndCols as HighsInt);
    h.presolve();
    assert_eq!(h.get_presolved_lp().num_col_, num_col);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().num_primal_infeasibilities, 0);
    assert!((h.get_objective_value() - objective).abs() < 1e-8);

    Highs::reset_thread_scheduler(true);
}

fn rowwise_lp(
    col_cost: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
    row_lower: &[f64],
    row_upper: &[f64],
    start: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
    integrality: &[HighsVarType],
) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = col_cost.len() as HighsInt;
    lp.num_row_ = row_lower.len() as HighsInt;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = col_cost.to_vec();
    lp.col_lower_ = col_lower.to_vec();
    lp.col_upper_ = col_upper.to_vec();
    lp.row_lower_ = row_lower.to_vec();
    lp.row_upper_ = row_upper.to_vec();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = start.to_vec();
    lp.a_matrix_.index_ = index.to_vec();
    lp.a_matrix_.value_ = value.to_vec();
    lp.integrality_ = integrality.to_vec();
    lp
}

#[test]
fn test_parallel_cols_merge_lp() {
    // Example 8 (LP) from Gamrath et al. 2015: parallel column merge.
    //
    //   min  2x1 + 4x2 + x3
    //   s.t. -x1 - 2x2 - x3 <= -10
    //        0 <= x1 <= 3, 0 <= x2 <= 4, 0 <= x3 <= 5
    //
    // Columns 1 and 2 are parallel with lambda = 2, c2 = lambda*c1.
    // Merge y := x1 + 2x2 in [0, 11], cost 2y.
    // Presolved: min 2y + x3, -y - x3 <= -10, y in [0,11], x3 in [0,5].
    // Optimal x* = (0, 2.5, 5), obj = 15.
    let lp = rowwise_lp(
        &[2.0, 4.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[3.0, 4.0, 5.0],
        &[-kHighsInf],
        &[-10.0],
        &[0, 3],
        &[0, 1, 2],
        &[-1.0, -2.0, -1.0],
        &[],
    );
    parallel_cols_merge(lp, 2, 15.0);
}

#[test]
fn test_parallel_cols_merge_ip() {
    // Example 8 (IP) from Gamrath et al. 2015: parallel column merge, as
    // test-parallel-cols-merge-lp with x1, x2, x3 integer.
    // Optimal x* = (1, 2, 5), obj = 15.
    let lp = rowwise_lp(
        &[2.0, 4.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[3.0, 4.0, 5.0],
        &[-kHighsInf],
        &[-10.0],
        &[0, 3],
        &[0, 1, 2],
        &[-1.0, -2.0, -1.0],
        &[I, I, I],
    );
    parallel_cols_merge(lp, 2, 15.0);
}

#[test]
fn test_parallel_cols_merge_floor_rounding() {
    // Exercises the floor branch in DuplicateColumn::undo postsolve rounding.
    //
    //   min  x1 + 2x2 +  x3 + x4
    //   s.t. x1 + 2x2 + 3x3 + x4 >= 10
    //                    x3 + x4 <= 6
    //        x1 integer in (-inf, 5], x2 continuous in [3, 4],
    //        x3 integer in [0   , 5], x4 continuous in [0, 5]
    //
    // Postsolve: col = min(0, 5) = 0, duplicateCol = (-5-0)/2 = -2.5 < 3.
    // Clip duplicateCol to 3, recompute col = -5 - 2*3 = -11, floor(-11) = -11.
    let lp = rowwise_lp(
        &[1.0, 2.0, 1.0, 1.0],
        &[-kHighsInf, 3.0, 0.0, 0.0],
        &[5.0, 4.0, 5.0, 5.0],
        &[10.0, -kHighsInf],
        &[kHighsInf, 6.0],
        &[0, 4, 6],
        &[0, 1, 2, 3, 2, 3],
        &[1.0, 2.0, 3.0, 1.0, 1.0, 1.0],
        &[I, C, I, C],
    );
    parallel_cols_merge(lp, 3, 0.0);
}

#[test]
fn test_parallel_cols_merge_ceil_rounding() {
    // Exercises the ceil branch in DuplicateColumn::undo postsolve rounding.
    //
    //   min  -x1 - 2x2 +  x3 + x4
    //   s.t.  x1 + 2x2 + 3x3 + x4 >= 10
    //        2x1 + 4x2 +  x3 + x4 <= 21
    //                     x3 + x4 <= 6
    //        x1 integer in [0, 10], x2 continuous in [0, 2],
    //        x3 integer in [0,  5], x4 continuous in [0, 5]
    //
    // Postsolve: col = colLower = 0, duplicateCol = (10.5-0)/2 = 5.25 > 2.
    // Clip duplicateCol to 2, recompute col = 10.5 - 2*2 = 6.5, ceil(6.5) = 7.
    let lp = rowwise_lp(
        &[-1.0, -2.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[10.0, 2.0, 5.0, 5.0],
        &[10.0, -kHighsInf, -kHighsInf],
        &[kHighsInf, 21.0, 6.0],
        &[0, 4, 8, 10],
        &[0, 1, 2, 3, 0, 1, 2, 3, 2, 3],
        &[1.0, 2.0, 3.0, 1.0, 2.0, 4.0, 1.0, 1.0, 1.0, 1.0],
        &[I, C, I, C],
    );
    parallel_cols_merge(lp, 3, -10.5);
}

/// Runs the MIP presolve on `lp` with `rule_test` (none if `None`): the
/// set-up of the clique and normalisation tests.
fn run_mip_presolve(lp: &HighsLp, rule_test: Option<HighsInt>) -> (Highs, Box<HighsMipSolver>, HighsModelStatus) {
    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if let Some(rule) = rule_test {
        highs.set_option_value("presolve_rule_test", rule);
    }
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = new_mip_solver(&mut callback, &options, lp, &solution, false, 0, &mut profiling);
    mipsolver.setup_domain_propagation();

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut stack);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;
    (highs, mipsolver, status)
}

#[test]
fn scale_integer_equation_before_root_lp() {
    // Two enlight9 equations followed by a singleton to stop the first row pass.
    let mut lp = mip_lp(
        ObjSense::kMinimize,
        &[1., 1., 1., 1., 0., 0.],
        &[0.; 6],
        &[1., 1., 1., 1., 2., 2.],
        &[I; 6],
        &[-0.25, -8., 0.],
        &[-0.25, -8., 1.],
        &[0, 2, 4, 6, 7, 8, 9],
        &[0, 2, 0, 1, 0, 1, 1, 0, 1],
        &[-0.25, 1., -0.25, -8., -0.25, -8., -8., 0.5, 16.],
    );
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", false);
    highs.set_option_value("presolve_reduction_limit", 1);
    assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    let reduced = highs.get_presolved_lp();
    assert_eq!(reduced.a_matrix_.value_, [-1., -1., -1., -1., -1., -1., 2., 2.]);
    assert_eq!(reduced.row_lower_, [-1., -1.]);
    assert_eq!(reduced.row_upper_, reduced.row_lower_);
    HighsTaskExecutor::shutdown(true);

    // The same left side cannot attain a half-integer after scaling.
    lp.row_lower_[0] = -0.125;
    lp.row_upper_[0] = -0.125;
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kInfeasible);
    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_clique_extract_origin() {
    // normaliseCliqueRows flips >= rows to <= form so that extractCliques
    // recognises them as set packing constraints with a row origin.
    // Clique merging then extends the 3-clique from row 0 with (x3,0)
    // and subsumes the size-2 cliques, deleting their origin rows.
    //   row 0: x0 + x1 + x2 <= 1       (set packing, 3-clique)
    //   row 1: -x0 + x3 >= 0           (x3 >= x0, implication)
    //   row 2: -x1 + x3 >= 0           (x3 >= x1, implication)
    //   row 3: -x2 + x3 >= 0           (x3 >= x2, implication)
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0; 4],
        &[0.0; 4],
        &[1.0; 4],
        &[I; 4],
        &[-kHighsInf, 0.0, 0.0, 0.0],
        &[1.0, kHighsInf, kHighsInf, kHighsInf],
        &[0, 2, 4, 6, 9],
        &[0, 1, 0, 2, 0, 3, 1, 2, 3],
        &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
    );
    let (_highs, mipsolver, status) = run_mip_presolve(&lp, Some(kPresolveRuleProbing as HighsInt));
    assert_eq!(status, HighsModelStatus::kNotset);

    assert!(mipsolver.num_row() <= 1);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_normalise_unequal_coeff() {
    // As test-clique-extract-origin, with a row 0 of x0 + 2 x1 + 2 x2 <= 2
    // that normalisation must turn into a set packing row: see
    // check/TestPresolveRules.cpp.
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0; 4],
        &[0.0; 4],
        &[1.0; 4],
        &[I; 4],
        &[-kHighsInf, 0.0, 0.0, 0.0],
        &[2.0, kHighsInf, kHighsInf, kHighsInf],
        &[0, 2, 4, 6, 9],
        &[0, 1, 0, 2, 0, 3, 1, 2, 3],
        &[1.0, -1.0, 2.0, -1.0, 2.0, -1.0, 1.0, 1.0, 1.0],
    );
    let (_highs, mipsolver, status) = run_mip_presolve(&lp, Some(kPresolveRuleProbing as HighsInt));
    assert_eq!(status, HighsModelStatus::kNotset);

    assert!(mipsolver.num_row() <= 1);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_normalise_equation() {
    // 2 x0 + 2 x1 + 2 x2 = 2 is the clique equation x0 + x1 + x2 = 1.
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0; 3],
        &[0.0; 3],
        &[1.0; 3],
        &[I; 3],
        &[2.0],
        &[2.0],
        &[0, 1, 2, 3],
        &[0, 0, 0],
        &[2.0, 2.0, 2.0],
    );
    let (_highs, mut mipsolver, status) = run_mip_presolve(&lp, Some(kPresolveRuleProbing as HighsInt));
    assert_eq!(status, HighsModelStatus::kNotset);

    let cliquetable = &mut mipdata(&mut mipsolver).cliquetable;
    assert!(cliquetable.have_common_clique(CliqueVar::new(0, 1), CliqueVar::new(1, 1)));
    assert!(cliquetable.have_common_clique(CliqueVar::new(0, 1), CliqueVar::new(2, 1)));
    assert!(cliquetable.have_common_clique(CliqueVar::new(1, 1), CliqueVar::new(2, 1)));

    HighsTaskExecutor::shutdown(true);
}

/// The normalisation tests that call normaliseCliqueRows alone, on a model
/// of one row; returns the solver to check the row against.
fn normalise_clique_rows(lp: &HighsLp, num_reductions: Option<usize>) -> Box<HighsMipSolver> {
    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = new_mip_solver(&mut callback, &options, lp, &solution, false, 0, &mut profiling);
    mipsolver.setup_domain_propagation();

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    let result = presolve.normalise_clique_rows(&mut stack);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;
    mipsolver.timer_.stop(0);
    assert_eq!(result as i32, 0);
    if let Some(n) = num_reductions {
        assert_eq!(mipdata(&mut mipsolver).progress.post_solve_stack.num_reductions(), n);
    }
    mipsolver
}

fn one_row_binary_lp(row_lower: f64, row_upper: f64, value: &[f64]) -> HighsLp {
    let n = value.len();
    mip_lp(
        ObjSense::kMinimize,
        &vec![1.0; n],
        &vec![0.0; n],
        &vec![1.0; n],
        &vec![I; n],
        &[row_lower],
        &[row_upper],
        &(0..=n as HighsInt).collect::<Vec<_>>(),
        &vec![0; n],
        value,
    )
}

#[test]
fn test_normalise_trivial_fixing() {
    // 3 x0 + x1 + x2 <= 2: x0 is fixed at 0 (one reduction) and the row
    // becomes the clique x1 + x2 <= ... see check/TestPresolveRules.cpp.
    let lp = one_row_binary_lp(-kHighsInf, 2.0, &[3.0, 1.0, 1.0]);
    let _mipsolver = normalise_clique_rows(&lp, Some(1));

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_normalise_complemented() {
    // 3 x0 - x1 - x2 <= -1: x0 is fixed at 0, leaving the row -x1 - x2 <= -1
    let lp = one_row_binary_lp(-kHighsInf, -1.0, &[3.0, -1.0, -1.0]);
    let mipsolver = normalise_clique_rows(&lp, Some(1));
    assert_eq!(mipsolver.model().row_upper_[0], -1.0);
    assert_eq!(mipsolver.model().row_lower_[0], -kHighsInf);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_normalise_fix_to_upper() {
    // -3 x0 - x1 - x2 <= -4: x0 is fixed at 1, leaving -x1 - x2 <= -1
    let lp = one_row_binary_lp(-kHighsInf, -4.0, &[-3.0, -1.0, -1.0]);
    let mipsolver = normalise_clique_rows(&lp, Some(1));
    assert_eq!(mipsolver.model().row_upper_[0], -1.0);
    assert_eq!(mipsolver.model().row_lower_[0], -kHighsInf);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_normalise_non_integral_rhs() {
    // 2 x0 + 2 x1 <= 3.7 is the clique x0 + x1 <= 1
    let lp = one_row_binary_lp(-kHighsInf, 3.7, &[2.0, 2.0]);
    let mipsolver = normalise_clique_rows(&lp, None);
    assert_eq!(mipsolver.model().row_upper_[0], 1.0);
    assert_eq!(mipsolver.model().row_lower_[0], -kHighsInf);

    HighsTaskExecutor::shutdown(true);
}

/// The clique table tests that extract cliques without presolve: the solver
/// with `feastol` 1e-6, index maps and domain propagation set up.
fn clique_solver(highs: &mut Highs, lp: &HighsLp, solution: &HighsSolution) -> Box<HighsMipSolver> {
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp.clone());

    let mut mipsolver = Box::new(HighsMipSolver::new(&mut highs.callback_, &highs.options_, lp, solution, false, 0));
    let mut mipdata = HighsMipSolverData::new(&mipsolver);
    mipdata.progress.feastol = 1e-6;
    mipdata.progress.post_solve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    mipsolver.set_mipdata(Some(mipdata));
    mipsolver.setup_domain_propagation();
    mipsolver
}

#[test]
fn test_clique_no_delete_ranged_row() {
    // As test-clique-extract-origin, but rows 1 to 3 are ranged rows
    // 0 <= -xi + x3 <= 1: clique merging subsumes their cliques but must not
    // delete the rows, since they hold their upper bounds too.
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0; 4],
        &[0.0; 4],
        &[1.0; 4],
        &[I; 4],
        &[-kHighsInf, 0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0, 1.0],
        &[0, 2, 4, 6, 9],
        &[0, 1, 0, 2, 0, 3, 1, 2, 3],
        &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
    );
    let mut highs = Highs::default();
    let solution = HighsSolution::default();
    let mut mipsolver = clique_solver(&mut highs, &lp, &solution);

    let mipdata = mipdata(&mut mipsolver);
    mipdata.extract_cliques(mipdata.progress.post_solve_stack.get_non_cut_rows(), true);
    let state = mipdata.implications.state(mipdata.progress.upper_limit, mipdata.parallel_lock_active());
    let domain = &mut mipdata.domains[0];
    mipdata.cliquetable.run_clique_merging(state, domain);

    let deleted = mipdata.cliquetable.get_deleted_rows();
    assert!(deleted.is_empty());

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_clique_implied_equality() {
    // 0.5 <= x0 + x1 <= 1 with binaries is the clique equation x0 + x1 = 1:
    // fixing x0 = 0 must fix x1 = 1.
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0; 2],
        &[0.0; 2],
        &[1.0; 2],
        &[I; 2],
        &[0.5],
        &[1.0],
        &[0, 1, 2],
        &[0, 0],
        &[1.0, 1.0],
    );
    let mut highs = Highs::default();
    let solution = HighsSolution::default();
    let mut mipsolver = clique_solver(&mut highs, &lp, &solution);

    let mipdata = mipdata(&mut mipsolver);
    mipdata.extract_cliques(mipdata.progress.post_solve_stack.get_non_cut_rows(), true);

    let (domain, ctx) = mipdata.domain_for_propagation();
    domain.fix_col(ctx, 0, 0.0, highs::mip::highs_domain::Reason::unspecified());
    domain.propagate(ctx);
    assert!(!domain.infeasible());
    assert!(domain.is_fixed(1));
    assert_eq!(domain.col_lower_[1], 1.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3364() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![10.0; 7];
    lp.integrality_ = vec![C, C, C, I, I, C, C];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 6.0, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![13.0, 8.0, 6.0, 7.0, 7.0];
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0, 4, 8, 11, 12, 13, 14, 15];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 2, 0, 0, 3, 4];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 3.0, 3.0, 3.0, 2.0, 3.0, 1.0, 1.0];
    lp.col_names_ = ["x0", "x1", "x3", "s1", "s2", "x4", "x5"].iter().map(|s| s.to_string()).collect();
    lp.row_names_ = ["A", "B", "i", "D", "E"].iter().map(|s| s.to_string()).collect();
    let mut options = HighsOptions::default();
    options.presolve_rule_test = kPresolveRuleParallelRowsAndCols as HighsInt;
    options.solver = kIpmString.to_string();
    options.run_crossover = kHighsOffString.to_string();
    options.output_flag = dev_run;
    let mut timer = HighsTimer::default();
    timer.start(0);
    let mut postsolve_stack = HighsPostsolveStack::default();
    postsolve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    let mut presolve = HPresolve::default();
    presolve.set_input(&mut lp, &options, -1, Some(&mut timer));
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut postsolve_stack);
    drop(presolve);
    assert_eq!(status, HighsModelStatus::kNotset);
    assert!(lp.a_matrix_.is_colwise());
    for &row in lp.a_matrix_.index_.iter() {
        assert!(row >= 0);
        assert!(row < lp.num_row_);
    }
}

#[test]
fn test_parallel_rows_singleton_count() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![1.0; 7];
    lp.col_lower_ = vec![-10.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![10.0; 7];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 4.0, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-6.0, -6.0, 4.0, 7.0, 7.0];
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0, 4, 8, 9, 10, 11, 12, 13];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 4, 2, 0, 1, 3, 4];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut options = HighsOptions::default();
    options.presolve_rule_test = kPresolveRuleParallelRowsAndCols as HighsInt;
    options.solver = kIpmString.to_string();
    options.run_crossover = kHighsOffString.to_string();
    options.output_flag = dev_run;
    let mut timer = HighsTimer::default();
    timer.start(0);
    let mut postsolve_stack = HighsPostsolveStack::default();
    postsolve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    let mut presolve = HPresolve::default();
    presolve.set_input(&mut lp, &options, -1, Some(&mut timer));
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut postsolve_stack);
    drop(presolve);
    timer.stop(0);
    assert_eq!(status, HighsModelStatus::kNotset);
    assert_eq!(lp.num_row_, 3);
    assert_eq!(postsolve_stack.get_orig_row_index(0), 2);
    assert_eq!(postsolve_stack.get_orig_row_index(1), 3);
    assert_eq!(postsolve_stack.get_orig_row_index(2), 4);
}

#[test]
fn test_aggregator_ranged_row() {
    // min -x; 1 <= x + z <= 2; x free, z >= 0: the aggregator substitutes
    // x out of the ranged row, and postsolve must put x at 2 with row dual -1.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![2.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    h.set_option_value("presolve_rule_test", kPresolveRuleAggregator as HighsInt);
    h.presolve();
    // x and the row have been removed
    assert_eq!(h.get_presolved_lp().num_col_, 1);
    assert_eq!(h.get_presolved_lp().num_row_, 0);

    // the presolved problem is min -2 + z, z >= 0, with optimal solution z = 0
    // and reduced cost 1
    let mut solution = HighsSolution::default();
    solution.col_value = vec![0.0];
    solution.col_dual = vec![1.0];
    solution.value_valid = true;
    solution.dual_valid = true;
    assert_eq!(h.postsolve(&solution), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().num_primal_infeasibilities, 0);
    assert_eq!(h.get_info().num_dual_infeasibilities, 0);
    let postsolved = h.get_solution();
    assert!((postsolved.col_value[0] - 2.0).abs() < 1e-8);
    assert!(postsolved.col_value[1].abs() < 1e-8);
    assert!((postsolved.row_dual[0] + 1.0).abs() < 1e-8);
    Highs::reset_thread_scheduler(true);
}

/// The set-up of the remaining clique table tests: the solver, profiled,
/// with `init` called, and domain propagation when `domain_propagation`.
fn presolve_test_solver(
    callback: &mut HighsCallback,
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    submip: bool,
    profiling: &mut HighsProfiling,
    domain_propagation: bool,
) -> Box<HighsMipSolver> {
    let mut mipsolver =
        new_mip_solver(callback, options, lp, solution, submip, if submip { 1 } else { 0 }, profiling);
    if domain_propagation {
        mipsolver.setup_domain_propagation();
    }
    mipsolver
}

#[test]
fn simple_probing_single_equation() {
    highs_parallel::initialize_scheduler(1);
    // The near miss is still centred, but b=0 allows the four variables to sum to 0.05.
    for (coef, rhs) in [(3.9, 0.05), (4., 0.)] {
        let lp = mip_lp(
            ObjSense::kMinimize,
            &[1., 2., 3., 4., 5.],
            &[0.; 5],
            &[1.; 5],
            &[C, C, I, C, C],
            &[rhs],
            &[rhs],
            &[0, 1, 2, 3, 4, 5],
            &[0; 5],
            &[1., 1., -coef, 1., 1.],
        );
        let mut highs = Highs::default();
        highs.set_option_value("output_flag", false);
        let mut callback = HighsCallback::new(&mut highs);
        let options = highs.get_options().clone();
        let solution = HighsSolution::default();
        let mut profiling = HighsProfiling::default();
        let mut solver = presolve_test_solver(&mut callback, &options, &lp, &solution, false, &mut profiling, true);
        let mut presolve = HPresolve::default();
        // Stop after the first rule, before the empty binary column is optimized away.
        let mut stack = std::mem::take(&mut mipdata(&mut solver).progress.post_solve_stack);
        presolve.set_input_mip(&mut solver, 1);
        let status = presolve.run(&mut stack);
        if coef != 4. {
            assert!(matches!(status, HighsModelStatus::kOptimal | HighsModelStatus::kNotset));
            assert!(stack.reductions.iter().all(|&(kind, _)| kind != ReductionType::kDoubletonEquation));
            continue;
        }
        assert_eq!(stack.num_reductions(), 4);
        assert_eq!(status, HighsModelStatus::kNotset);
        assert!(stack.reductions.iter().all(|&(kind, _)| kind == ReductionType::kDoubletonEquation));
        assert_eq!(stack.get_orig_col_index(0), 2);
        assert_eq!(presolve.model().num_row_, 0);
        assert_eq!(presolve.model().col_cost_, [15.]);
        for b in [0., 1.] {
            let mut sol = HighsSolution::default();
            sol.value_valid = true;
            sol.col_value = vec![b];
            stack.undo_primal(&options, &mut sol, -1, false);
            assert_eq!(sol.col_value, [b; 5]);
        }
    }
    HighsTaskExecutor::shutdown(true);
}

#[test]
fn restart_returns_cuts_to_pool_with_presolve_off() {
    highs_parallel::initialize_scheduler(1);
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[-1., -1.],
        &[0., 0.],
        &[1., 1.],
        &[I, I],
        &[-kHighsInf],
        &[3.],
        &[0, 1, 2],
        &[0, 0],
        &[2., 2.],
    );
    let mut highs = Highs::default();
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("output_flag", false);
    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();
    let mut solver = presolve_test_solver(&mut callback, &options, &lp, &solution, false, &mut profiling, false);
    solver.presolve_initialized_model(-1);

    // The restart LP carries x + y <= 1 twice and a weaker fractional cut.
    let data = mipdata(&mut solver);
    data.num_restarts += 1;
    data.progress.post_solve_stack.append_cuts_to_model(3);
    *solver.model_mut() = mip_lp(
        lp.sense_,
        &lp.col_cost_,
        &lp.col_lower_,
        &lp.col_upper_,
        &lp.integrality_,
        &[-kHighsInf; 4],
        &[3., 1., 1., 1.25],
        &[0, 4, 8],
        &[0, 1, 2, 3, 0, 1, 2, 3],
        &[2., 1., 1., 0.5, 2., 1., 1., 1.],
    );
    assert_eq!(solver.model().num_row_, 4);
    assert_eq!(solver.orig_model().num_row_, 1);
    solver.presolve_initialized_model(-1);
    assert_eq!(solver.model().num_row_, 1);
    assert_eq!(solver.model().row_upper_, [3.]);
    assert_eq!(solver.orig_model().num_row_, 1);
    assert_eq!(solver.orig_model().row_upper_, [3.]);
    let data = mipdata(&mut solver);
    data.progress.post_solve_stack.remove_cuts_from_model(3);
    assert_eq!(data.progress.post_solve_stack.get_orig_row_indices(), &[0]);
    let pool = data.get_cut_pool();
    assert_eq!(pool.get_num_cuts(), 2);
    // get_cut_rows visits the appended rows in reverse order.
    assert_eq!(pool.get_cut(0), (&[0, 1][..], &[0.5, 1.][..]));
    assert_eq!(pool.get_cut(1), (&[0, 1][..], &[1., 1.][..]));
    assert_eq!(pool.get_rhs()[..2], [1.25, 1.]);
    assert!(!pool.cut_is_integral(0));
    assert!(pool.cut_is_integral(1));
    HighsTaskExecutor::shutdown(true);
}

fn add_clique(mipsolver: &mut HighsMipSolver, clique: &mut [CliqueVar]) {
    mipdata(mipsolver).add_clique(clique, false, kHighsIInf);
}

#[test]
fn test_col_stuffing_clique_fixing() {
    // issue #3628: stuffing fixes x0 = 1, which implies x1 = 1 through the
    // clique table (e.g. from the objective cutoff). x1 then uses capacity of
    // the row, so x2 must not be stuffed as well
    //   min -3 x0 - 2 x1 - x2
    //   31 x0 + 31 x1 + 31 x2 <= 62
    //   x0, x1, x2 binary, clique (x0 = 1, x1 = 0)
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[-3.0, -2.0, -1.0],
        &[0.0; 3],
        &[1.0; 3],
        &[I; 3],
        &[-kHighsInf],
        &[62.0],
        &[0, 1, 2, 3],
        &[0, 0, 0],
        &[31.0, 31.0, 31.0],
    );

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("presolve_rule_test", kPresolveRuleColStuffing as HighsInt);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = presolve_test_solver(&mut callback, &options, &lp, &solution, false, &mut profiling, true);

    add_clique(&mut mipsolver, &mut [CliqueVar::new(0, 1), CliqueVar::new(1, 0)]);
    mipdata(&mut mipsolver).cliques_extracted = true;

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut stack);
    assert_ne!(status, HighsModelStatus::kInfeasible);

    HighsTaskExecutor::shutdown(true);
}

/// The model of the transform column tests: min x1; x0 + x1 >= 1; binaries.
fn cover_lp() -> HighsLp {
    mip_lp(
        ObjSense::kMinimize,
        &[0.0, 1.0],
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[I, I],
        &[1.0],
        &[kHighsInf],
        &[0, 1, 2],
        &[0, 0],
        &[1.0, 1.0],
    )
}

#[test]
fn test_transform_column_clique_table() {
    // the binary x0 is replaced by x0 = 2 z + 1, so z = 0 and x0 = 1. the
    // clique table must not take z = 0 for x0 = 0, which would imply x1 = 1
    // through the clique (x0 = 0, x1 = 0)
    let lp = cover_lp();

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = presolve_test_solver(&mut callback, &options, &lp, &solution, false, &mut profiling, true);

    add_clique(&mut mipsolver, &mut [CliqueVar::new(0, 0), CliqueVar::new(1, 0)]);
    mipdata(&mut mipsolver).cliques_extracted = true;

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    presolve.presolve_test_transform_column(&mut stack, 0, 2.0, 1.0);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;
    assert_eq!(mipsolver.model().col_lower_[1], 0.0);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_transform_column_inherited_clique_table() {
    // a sub-MIP starts with the clique table of its parent, before its cliques
    // are extracted. the binary x0 is complemented, x0 = 1 - z, via the test
    // hook (presolve itself does not complement binaries, see transformColumn
    // for the callers). the inherited clique (x0 = 0,
    // x1 = 0) must be removed, since z is kept when the clique table is
    // rebuilt, and the clique would then read (z = 0, x1 = 0), i.e. z + x1 >= 1
    // instead of x1 >= z
    let lp = cover_lp();

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    // a sub-MIP
    let mut mipsolver = presolve_test_solver(&mut callback, &options, &lp, &solution, true, &mut profiling, true);

    // the inherited clique; the cliques of the sub-MIP are not extracted yet
    add_clique(&mut mipsolver, &mut [CliqueVar::new(0, 0), CliqueVar::new(1, 0)]);
    assert_eq!(mipdata(&mut mipsolver).cliquetable.num_cliques(), 1);
    assert!(!mipdata(&mut mipsolver).cliques_extracted);

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    presolve.presolve_test_transform_column(&mut stack, 0, -1.0, 1.0);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;
    assert_eq!(mipdata(&mut mipsolver).cliquetable.num_cliques(), 0);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_probing_inherited_clique_table() {
    // see issue #3707: a sub-MIP starts with the clique table of its parent.
    // normalising the clique rows fixes x0 = 0 (its coefficient in row 0
    // exceeds the right-hand side) and deletes it. if the inherited clique
    // table is neither updated nor rebuilt after the normalisation, clique
    // merging extends row 1 (x3 + x4 <= 1) by the deleted x0 through the
    // inherited cliques (x0, x3) and (x0, x4)
    //   2 x0 + x1 + x2 <= 1
    //          x3 + x4 <= 1
    //   x0, ..., x4 binary
    let mut lp = mip_lp(
        ObjSense::kMinimize,
        &[-1.0; 5],
        &[0.0; 5],
        &[1.0; 5],
        &[I; 5],
        &[-kHighsInf, -kHighsInf],
        &[1.0, 1.0],
        &[0, 1, 2, 3, 4, 5],
        &[0, 0, 0, 1, 1],
        &[2.0, 1.0, 1.0, 1.0, 1.0],
    );
    // The C++ leaves the sense at its default.
    lp.sense_ = HighsLp::default().sense_;

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("presolve_rule_test", kPresolveRuleProbing as HighsInt);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    // a sub-MIP (dual-fixing probing is not used in sub-MIPs)
    let mut mipsolver = presolve_test_solver(&mut callback, &options, &lp, &solution, true, &mut profiling, false);

    // the inherited cliques, added before the domain propagation would fix
    // x0 = 0; the cliques of the sub-MIP are not extracted yet
    for col in [3, 4] {
        add_clique(&mut mipsolver, &mut [CliqueVar::new(0, 1), CliqueVar::new(col, 1)]);
    }
    assert_eq!(mipdata(&mut mipsolver).cliquetable.num_cliques(), 2);
    assert!(!mipdata(&mut mipsolver).cliques_extracted);
    mipsolver.setup_domain_propagation();

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut stack);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;
    assert_eq!(status, HighsModelStatus::kNotset);

    // x0 has been deleted, and no row of the reduced model contains it
    let postsolve_stack = &mipsolver.mipdata().progress.post_solve_stack;
    let presolved = mipsolver.model();
    for j in 0..presolved.num_col_ {
        assert_ne!(postsolve_stack.get_orig_col_index(j), 0);
    }
    assert_eq!(presolved.a_matrix_.start_[presolved.num_col_ as usize], presolved.a_matrix_.index_.len() as HighsInt);
    for &i in presolved.a_matrix_.index_.iter() {
        assert!(i >= 0);
        assert!(i < presolved.num_row_);
    }

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_substitute_zero_scale() {
    // issue #3633: substituting x0 = 0 x1 + 2 fixes x0 = 2, so no zero
    // coefficients of x1 must be added to the rows of x0
    //   min x1
    //   x0 + x1 <= 4
    //   2 x0 + x2 >= 1
    //   0 <= x0 <= 3, x1 binary, x2 >= 0
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[0.0, 1.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[3.0, 1.0, kHighsInf],
        &[C, I, C],
        &[-kHighsInf, 1.0],
        &[4.0, kHighsInf],
        &[0, 2, 3, 4],
        &[0, 1, 0, 1],
        &[1.0, 2.0, 1.0, 1.0],
    );

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = presolve_test_solver(&mut callback, &options, &lp, &solution, false, &mut profiling, true);

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    presolve.presolve_test_substitute(&mut stack, 0, 1, 2.0, 0.0);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;

    // x0 is fixed and removed, x1 remains in row 0 only and x2 in row 1 only,
    // each with coefficient 1
    let postsolve_stack = &mipsolver.mipdata().progress.post_solve_stack;
    let presolved = mipsolver.model();
    assert_eq!(presolved.num_col_, 2);
    assert_eq!(presolved.num_row_, 2);
    for j in 0..presolved.num_col_ as usize {
        let orig_col = postsolve_stack.get_orig_col_index(j as HighsInt);
        assert_ne!(orig_col, 0);
        let start = presolved.a_matrix_.start_[j] as usize;
        assert_eq!(presolved.a_matrix_.start_[j + 1] as usize - start, 1);
        let orig_row = postsolve_stack.get_orig_row_index(presolved.a_matrix_.index_[start]);
        assert_eq!(orig_row, if orig_col == 1 { 0 } else { 1 });
        assert_eq!(presolved.a_matrix_.value_[start], 1.0);
    }

    // the rows account for x0 = 2
    for i in 0..presolved.num_row_ {
        if postsolve_stack.get_orig_row_index(i) == 0 {
            assert_eq!(presolved.row_upper_[i as usize], 2.0);
        } else {
            assert_eq!(presolved.row_lower_[i as usize], -3.0);
        }
    }

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_enumeration_substitution_fixing() {
    // issue #3740: enumeration presolve stores pairs of binaries that are
    // identical or complementary in all solutions as clique-table
    // substitutions, and deletes the rows that become redundant. if the
    // replacement column was fixed in the same call, the substitution was
    // skipped, so the substituted column was left free and the presolved model
    // was a relaxation of the original one. the model (model B of the issue)
    //   min 0, all rows <=, all columns binary
    // has the unique feasible point x = (1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1)
    let num_col: HighsInt = 11;
    let rows: Vec<Vec<(HighsInt, f64)>> = vec![
        vec![(0, -1.0), (1, -1.0), (2, -1.0), (3, -1.0), (4, -1.0), (5, -1.0), (6, -1.0), (7, -1.0), (8, -1.0)],
        vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)],
        vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],
        vec![(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)],
        vec![(2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)],
        vec![(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)],
        vec![(5, 1.0), (6, 1.0), (7, 1.0), (8, 1.0)],
        vec![(0, -1.0), (1, 1.0), (2, -1.0)],
        vec![(1, -1.0), (2, 1.0), (3, -1.0)],
        vec![(4, -1.0), (5, -1.0)],
        vec![(1, 1.0), (2, -1.0), (3, 1.0)],
        vec![(2, 1.0), (3, -1.0), (4, 1.0)],
        vec![(6, 1.0), (8, 1.0)],
        vec![(2, 1.0), (9, -1.0)],
        vec![(3, 1.0), (9, -1.0)],
        vec![(7, 1.0), (10, -1.0)],
        vec![(8, 1.0), (10, -1.0)],
        vec![(9, 1.0), (10, 1.0)],
    ];
    let rhs = vec![-6.0, 3.0, 4.0, 4.0, 3.0, 3.0, 3.0, 0.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let model_solution = vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];

    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = rows.len() as HighsInt;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![0.0; num_col as usize];
    lp.col_lower_ = vec![0.0; num_col as usize];
    lp.col_upper_ = vec![1.0; num_col as usize];
    lp.integrality_ = vec![I; num_col as usize];
    lp.row_lower_ = vec![-kHighsInf; lp.num_row_ as usize];
    lp.row_upper_ = rhs;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.num_col_ = num_col;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0];
    for row in rows.iter() {
        for &(index, value) in row.iter() {
            lp.a_matrix_.index_.push(index);
            lp.a_matrix_.value_.push(value);
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.a_matrix_.ensure_colwise();

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("presolve_rule_test", kPresolveRuleEnumeration as HighsInt);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();

    let mut mipsolver = presolve_test_solver(&mut callback, &options, &lp, &solution, false, &mut profiling, true);

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    // enumeration presolve determines the unique feasible point, so the model
    // is reduced to empty, and postsolve must recover the unique feasible point
    assert_eq!(presolve.run(&mut stack), HighsModelStatus::kOptimal);
    assert_eq!(presolve.get_presolve_status(), HighsPresolveStatus::kReducedToEmpty);
    drop(presolve);
    mipdata(&mut mipsolver).progress.post_solve_stack = stack;
    let mut sol = HighsSolution::default();
    sol.value_valid = true;
    mipdata(&mut mipsolver).progress.post_solve_stack.undo_primal(&options, &mut sol, -1, false);
    assert_eq!(sol.col_value, model_solution);

    HighsTaskExecutor::shutdown(true);
}

#[test]
fn test_inherited_substitution_fixing() {
    // a sub-MIP inherits the substitutions of the clique table of its parent,
    // and presolve applies them after the first fast presolve loop, before the
    // domain is set up for propagation. presolve must not use the domain there
    let num_col: HighsInt = 3;
    let lp = mip_lp(
        ObjSense::kMinimize,
        &[1.0; 3],
        &[0.0; 3],
        &[1.0; 3],
        &[I; 3],
        &[1.0],
        &[kHighsInf],
        &[0, 1, 2, 3],
        &[0, 0, 0],
        &[1.0; 3],
    );

    highs_parallel::initialize_scheduler(1);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp.clone());

    let mut callback = HighsCallback::new(&mut highs);
    let options = highs.get_options().clone();
    let mut profiling = HighsProfiling::default();

    // parent: the cliques x0 + x1 <= 1 and (1 - x0) + (1 - x1) <= 1 give the
    // substitution x1 := 1 - x0
    let parent_solution = HighsSolution::default();
    let mut parent = presolve_test_solver(&mut callback, &options, &lp, &parent_solution, false, &mut profiling, true);
    add_clique(&mut parent, &mut [CliqueVar::new(0, 1), CliqueVar::new(1, 1)]);
    add_clique(&mut parent, &mut [CliqueVar::new(0, 0), CliqueVar::new(1, 0)]);
    assert_eq!(mipdata(&mut parent).cliquetable.get_substitutions().len(), 1);

    // sub-MIP: x0 is fixed to 1, so x1 is 0
    let mut submip = lp.clone();
    submip.col_lower_[0] = 1.0;
    let solution = HighsSolution::default();
    let mut mipsolver = Box::new(HighsMipSolver::new(&mut callback, &options, &submip, &solution, true, 1));
    mipsolver.timer_.start(0);
    profiling.initialize(true, true);
    mipsolver.set_profiling(profiling);
    let mut mipdata_new = HighsMipSolverData::new(&mipsolver);
    mipdata_new.init_with_tables(&mipsolver, Some(&parent.mipdata().cliquetable), None);
    mipsolver.set_mipdata(Some(mipdata_new));

    let mut stack = std::mem::take(&mut mipdata(&mut mipsolver).progress.post_solve_stack);
    let mut presolve = HPresolve::default();
    presolve.set_input_mip(&mut mipsolver, -1);
    assert!(presolve.ok_setup_presolve_data_structures());
    let status = presolve.run(&mut stack);
    assert_ne!(status, HighsModelStatus::kInfeasible);

    HighsTaskExecutor::shutdown(true);
}

fn solve_and_check(
    message: &str,
    lp: &HighsLp,
    h: &mut Highs,
    solver: &str,
    use_presolve: bool,
    require_presolved_model_num_col: HighsInt,
    require_presolved_model_num_row: HighsInt,
    require_presolved_model_num_nz: HighsInt,
) {
    let mut run_crossover = kHighsOnString;
    let mut basis_postsolve = true;
    if solver == kIpmString {
        run_crossover = kHighsOffString;
        basis_postsolve = false;
    } else if solver == kHiPdlpString {
        basis_postsolve = false;
    }
    let presolve = if use_presolve { kHighsOnString } else { kHighsOffString };
    h.set_option_value(kPresolveString, presolve);
    h.set_option_value(kRunCrossoverString, run_crossover);
    h.set_option_value(kSolverString, solver);
    if dev_run {
        println!(
            "\n============\n{}: presolve = {}; solver = {}{}\n============\n",
            message,
            presolve,
            solver,
            if solver == kIpmString { format!("; run_crossover = {run_crossover}") } else { String::new() }
        );
    }
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.run();
    if dev_run {
        h.write_solution("", 1);
    }
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().num_primal_infeasibilities, 0);
    assert_eq!(h.get_info().num_dual_infeasibilities, 0);
    if use_presolve {
        let run_data = h.get_run_data();
        // Ensure that the model is reduced as expected
        if require_presolved_model_num_col >= 0 {
            assert_eq!(run_data.presolved_model_num_col, require_presolved_model_num_col);
        }
        if require_presolved_model_num_row >= 0 {
            assert_eq!(run_data.presolved_model_num_row, require_presolved_model_num_row);
        }
        if require_presolved_model_num_nz >= 0 {
            assert_eq!(run_data.presolved_model_num_nz, require_presolved_model_num_nz);
        }
        if require_presolved_model_num_col == 0 && require_presolved_model_num_row == 0 {
            assert_eq!(h.get_info().simplex_iteration_count, 0);
        }
        // Ensure that any basis postsolve is correct
        if basis_postsolve {
            assert_eq!(h.get_run_data().num_simplex_iterations_after_postsolve, 0);
        }
    }
}

fn presolve_off_on(
    message: &str,
    lp: &HighsLp,
    h: &mut Highs,
    solvers: &[&str],
    require_presolved_model_num_col: HighsInt,
    require_presolved_model_num_row: HighsInt,
    require_presolved_model_num_nz: HighsInt,
) {
    // Presolve off - to get the optimal solution to debug presolve
    solve_and_check(message, lp, h, kSimplexString, false, -1, -1, -1);
    // Presolve on with each solver
    for &solver in solvers {
        solve_and_check(
            message,
            lp,
            h,
            solver,
            true,
            require_presolved_model_num_col,
            require_presolved_model_num_row,
            require_presolved_model_num_nz,
        );
    }
}
