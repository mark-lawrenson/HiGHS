//! Port of `check/TestRays.cpp`.
//!
//! `getDualRay(has, value = nullptr)` is `get_dual_ray(&mut has, Option<&mut [f64]>)`,
//! and likewise for the primal ray and the dual unboundedness direction. The C++
//! holds `const HighsLp& lp` across solves; here the LP is fetched again at each use.
use crate::special_lps::{SpecialLps, inf};
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::HighsStatus;
use highs::model::highs_model::HighsModel;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;
const zero_ray_value_tolerance: f64 = 1e-14;

#[test]
fn short_ray_outputs_do_not_solve() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.add_vars(2, &[0., 0.], &[1., 2.]), HighsStatus::kOk);
    assert_eq!(h.add_row(0., 1., 2, &[0, 1], &[1., 2.]), HighsStatus::kOk);
    let mut flag = true;
    let mut out = [9.];
    assert_eq!(h.get_primal_ray(&mut flag, Some(&mut out)), HighsStatus::kError);
    assert!(flag);
    assert_eq!(h.get_dual_ray(&mut flag, Some(&mut [])), HighsStatus::kError);
    assert!(flag);
    assert_eq!(h.get_dual_unboundedness_direction(&mut flag, Some(&mut out)), HighsStatus::kError);
    assert!(flag);
    assert_eq!(out, [9.]);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kNotset);
    assert!(!h.get_info().valid);
}

#[test]
fn no_rays_without_columns() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.add_row(0., 0., 0, &[], &[]), HighsStatus::kOk);
    let mut flag = true;
    assert_eq!(h.get_primal_ray(&mut flag, Some(&mut [])), HighsStatus::kOk);
    assert!(!flag);
    let mut dual = [9.];
    assert_eq!(h.get_dual_ray(&mut flag, Some(&mut dual)), HighsStatus::kOk);
    assert!(!flag);
    assert_eq!(dual, [9.]);
    assert_eq!(h.get_dual_unboundedness_direction(&mut flag, Some(&mut [])), HighsStatus::kError);
    assert!(!flag);
}

fn check_ray_direction(dim: HighsInt, ray_value: &[f64], expected_ray_value: &[f64]) -> bool {
    let mut ray_ok = true;
    let mut from_ix: HighsInt = -1;
    for ix in 0..dim as usize {
        if expected_ray_value[ix].abs() > zero_ray_value_tolerance {
            // Found a nonzero in the expected ray values
            from_ix = ix as HighsInt;
            break;
        } else if ray_value[ix].abs() > zero_ray_value_tolerance {
            // Found a zero in the expected ray values, so the ray value must be zero
            ray_ok = false;
            break;
        }
    }
    if !ray_ok {
        return ray_ok;
    }
    if from_ix < 0 {
        return ray_ok;
    }
    let from = from_ix as usize;
    let scale = ray_value[from] / expected_ray_value[from];
    for ix in from + 1..dim as usize {
        let scaled_expected_ray_value = expected_ray_value[ix] * scale;
        if (ray_value[ix] - scaled_expected_ray_value).abs() > zero_ray_value_tolerance {
            ray_ok = false;
            break;
        }
    }
    ray_ok
}

fn check_dual_unboundedness_direction(
    highs: &Highs,
    dual_unboundedness_direction_value: &[f64],
) -> bool {
    let lp = highs.get_lp();
    let numCol = lp.num_col_;
    let mut error_norm = 0.0;
    let col_status = &highs.get_basis().col_status;
    for iCol in 0..numCol as usize {
        // Nothing to check if basic or fixed (so value can be anything)
        if col_status[iCol] == HighsBasisStatus::kBasic || lp.col_lower_[iCol] == lp.col_upper_[iCol] {
            continue;
        }
        let v = dual_unboundedness_direction_value[iCol];
        if col_status[iCol] == HighsBasisStatus::kLower {
            // At lower bound so value should be non-positive
            if v > 0.0 {
                error_norm += v.abs();
            }
        } else if col_status[iCol] == HighsBasisStatus::kUpper {
            // At upper bound so value should be non-negative
            if v < 0.0 {
                error_norm += v.abs();
            }
        } else {
            // Free so value should be zero
            assert!(col_status[iCol] == HighsBasisStatus::kZero);
            if v.abs() > 0.0 {
                error_norm += v.abs();
            }
        }
    }
    error_norm < 1e-6
}

fn check_dual_ray_value(highs: &Highs, dual_ray_value: &[f64]) -> bool {
    let lp = highs.get_lp();
    let numCol = lp.num_col_;
    let numRow = lp.num_row_;
    let mut ray_error_norm = 0.0;
    let col_status = &highs.get_basis().col_status;
    let row_status = &highs.get_basis().row_status;
    let mut dual_unboundedness_direction_value = vec![0.0; numCol as usize];
    for iCol in 0..numCol as usize {
        if col_status[iCol] == HighsBasisStatus::kBasic {
            continue;
        }
        // Get the tableau row entry for this nonbasic column
        for iEl in lp.a_matrix_.start_[iCol] as usize..lp.a_matrix_.start_[iCol + 1] as usize {
            dual_unboundedness_direction_value[iCol] +=
                dual_ray_value[lp.a_matrix_.index_[iEl] as usize] * lp.a_matrix_.value_[iEl];
        }
    }
    let check_ok = check_dual_unboundedness_direction(highs, &dual_unboundedness_direction_value);
    if !check_ok {
        return check_ok;
    }
    for iRow in 0..numRow as usize {
        if row_status[iRow] == HighsBasisStatus::kBasic || lp.row_lower_[iRow] == lp.row_upper_[iRow] {
            continue;
        }
        let v = dual_ray_value[iRow];
        if row_status[iRow] == HighsBasisStatus::kLower {
            // At lower bound so value should be non-negative
            if v < 0.0 {
                ray_error_norm += v.abs();
            }
        } else if row_status[iRow] == HighsBasisStatus::kUpper {
            // At upper bound so value should be non-positive
            if v > 0.0 {
                ray_error_norm += v.abs();
            }
        } else {
            // Free so value should be zero
            assert!(row_status[iRow] == HighsBasisStatus::kZero);
            if v.abs() > 0.0 {
                ray_error_norm += v.abs();
            }
        }
    }
    ray_error_norm < 1e-6
}

fn check_primal_ray_value(highs: &Highs, primal_ray_value: &[f64]) -> bool {
    let lp = highs.get_lp();
    let numCol = lp.num_col_;
    let numRow = lp.num_row_;
    let mut ray_error_norm = 0.0;
    let mut dual_feasibility_tolerance = 0.0;
    highs.get_option_value("dual_feasibility_tolerance", &mut dual_feasibility_tolerance);
    let mut row_ray_value = vec![0.0; numRow as usize];
    for iCol in 0..numCol as usize {
        for iEl in lp.a_matrix_.start_[iCol] as usize..lp.a_matrix_.start_[iCol + 1] as usize {
            row_ray_value[lp.a_matrix_.index_[iEl] as usize] +=
                primal_ray_value[iCol] * lp.a_matrix_.value_[iEl];
        }
    }
    for iCol in 0..numCol as usize {
        if primal_ray_value[iCol] > 0.0 {
            // Upper bound must be infinite
            if lp.col_upper_[iCol] < kHighsInf {
                ray_error_norm += primal_ray_value[iCol].abs();
            }
        } else if primal_ray_value[iCol] < 0.0 {
            // Lower bound must be infinite
            if lp.col_lower_[iCol] > -kHighsInf {
                ray_error_norm += primal_ray_value[iCol].abs();
            }
        }
    }
    for iRow in 0..numRow as usize {
        if row_ray_value[iRow] > 0.0 {
            // As in the C++: `rowUpper[iRow] > kHighsInf` is never true
            if lp.row_upper_[iRow] > kHighsInf {
                ray_error_norm += row_ray_value[iRow].abs();
            }
        } else if row_ray_value[iRow] < -0.0 {
            // Lower bound must be infinite
            if lp.row_lower_[iRow] > -kHighsInf {
                ray_error_norm += row_ray_value[iRow].abs();
            }
        }
    }
    ray_error_norm < 1e-6
}

fn new_highs() -> Highs {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    } else {
        highs.set_option_value("log_dev_level", 2);
    }
    highs
}

/// The dual ray and dual unboundedness direction checks the C++ repeats.
fn require_dual_ray_and_direction(highs: &mut Highs, num_row: HighsInt, num_col: HighsInt) {
    let mut has_dual_ray = false;
    let mut dual_ray_value = vec![0.0; num_row as usize];
    assert!(highs.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
    assert!(has_dual_ray);
    assert!(check_dual_ray_value(highs, &dual_ray_value));
    require_dual_unboundedness_direction(highs, num_col);
}

fn require_dual_unboundedness_direction(highs: &mut Highs, num_col: HighsInt) {
    let mut value = vec![0.0; num_col as usize];
    let mut has_direction = false;
    assert!(highs.get_dual_unboundedness_direction(&mut has_direction, Some(&mut value)) == HighsStatus::kOk);
    assert!(has_direction);
    assert!(check_dual_unboundedness_direction(highs, &value));
}

fn require_no_dual_ray(highs: &mut Highs, num_row: HighsInt) {
    let mut has_dual_ray = true;
    assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
    assert!(!has_dual_ray);
    // ... even if forcing
    let mut dual_ray_value = vec![0.0; num_row as usize];
    assert!(highs.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
    assert!(!has_dual_ray);
}

fn require_no_primal_ray(highs: &mut Highs, num_col: HighsInt) {
    let mut has_primal_ray = true;
    assert!(highs.get_primal_ray(&mut has_primal_ray, None) == HighsStatus::kOk);
    assert!(!has_primal_ray);
    // ... even if forcing
    let mut primal_ray_value = vec![0.0; num_col as usize];
    assert!(highs.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value)) == HighsStatus::kOk);
    assert!(!has_primal_ray);
}

fn test_infeasible_mps_lp(model: &str, has_dual_ray_: bool) {
    let mut highs = new_highs();
    assert!(highs.set_option_value("presolve", "off") == HighsStatus::kOk);

    // Test dual ray for infeasible LP
    let model_file = crate::instance(&format!("{model}.mps"));
    let require_model_status = HighsModelStatus::kInfeasible;
    assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    let lp = highs.get_lp().clone();
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == require_model_status);

    // Check that there is a dual ray
    let mut has_dual_ray = false;
    let mut dual_ray_value = vec![0.0; lp.num_row_ as usize];
    assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
    assert!(has_dual_ray == has_dual_ray_);
    assert!(highs.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
    assert!(has_dual_ray == has_dual_ray_);
    assert!(check_dual_ray_value(&highs, &dual_ray_value));
    require_dual_unboundedness_direction(&mut highs, lp.num_col_);

    // Check that there is no primal ray
    require_no_primal_ray(&mut highs, lp.num_col_);

    Highs::reset_thread_scheduler(true);
}

fn test_infeasible_mps_mip(model: &str) {
    let mut highs = new_highs();
    assert!(highs.set_option_value("presolve", "off") == HighsStatus::kOk);

    // No dual ray from solve, since the problem is a MIP
    let model_file = crate::instance(&format!("{model}.mps"));
    let require_model_status = HighsModelStatus::kInfeasible;
    assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    let mut lp = highs.get_lp().clone();
    lp.integrality_.clear();
    for _ in 0..lp.num_col_ {
        lp.integrality_.push(HighsVarType::kInteger);
    }
    let (num_row, num_col) = (lp.num_row_, lp.num_col_);
    highs.pass_model(lp);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == require_model_status);

    // Check that there is no dual ray
    let mut has_dual_ray = true;
    assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
    assert!(!has_dual_ray);
    // ... but there is if forcing
    require_dual_ray_and_direction(&mut highs, num_row, num_col);

    // Check that there is no primal ray
    require_no_primal_ray(&mut highs, num_col);

    Highs::reset_thread_scheduler(true);
}

fn test_unbounded_mps_lp(model: &str, sense: ObjSense) {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
    }
    assert!(highs.set_option_value("presolve", "off") == HighsStatus::kOk);

    // Test dual ray for unbounded LP
    let model_file = crate::instance(&format!("{model}.mps"));
    let require_model_status = HighsModelStatus::kUnbounded;
    // gas11 contains small nonzero matrix entries, so readModel yield
    // HighsStatus::kWarning
    let require_status = if model == "gas11" { HighsStatus::kWarning } else { HighsStatus::kOk };
    assert!(highs.read_model(&model_file) == require_status);
    assert!(highs.change_objective_sense(sense) == HighsStatus::kOk);
    let mut lp = highs.get_lp().clone();
    lp.model_name_ = model.to_string();
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == require_model_status);

    // Check that there is no dual ray
    require_no_dual_ray(&mut highs, lp.num_row_);

    // Check that there is a primal ray
    let mut has_primal_ray = false;
    let mut primal_ray_value = vec![0.0; lp.num_col_ as usize];
    assert!(highs.get_primal_ray(&mut has_primal_ray, None) == HighsStatus::kOk);
    assert!(has_primal_ray);
    assert!(highs.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value)) == HighsStatus::kOk);
    assert!(has_primal_ray);
    assert!(check_primal_ray_value(&highs, &primal_ray_value));

    Highs::reset_thread_scheduler(true);
}

#[test]
fn rays() {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    let special_lps = SpecialLps;
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    let mut has_dual_ray = false;
    let mut has_primal_ray = false;
    let num_pass = 2;

    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    let mut presolve_off = true;

    // test_scipLpi3Lp: test dual ray for infeasible LP
    special_lps.scip_lpi3_lp(&mut lp, &mut require_model_status);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    for _k in 0..num_pass {
        // Loop twice, without and with presolve
        assert!(highs.set_logical_basis() == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == require_model_status);

        // Get the dual ray twice, to check that, second time, it's
        // copied from ekk_instance_.dual_ray_
        for p in 0..num_pass {
            let mut dual_ray_value = vec![0.0; lp.num_row_ as usize];
            assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
            // There is a dual ray iff this is the second pass or presolve is off
            let require_dual_ray = p == 1 || presolve_off;
            assert!(has_dual_ray == require_dual_ray);

            // Get the dual ray
            assert!(highs.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
            assert!(has_dual_ray);
            let expected_dual_ray = vec![0.5, -1.0]; // From SCIP
            assert!(check_ray_direction(lp.num_row_, &dual_ray_value, &expected_dual_ray));
            assert!(check_dual_ray_value(&highs, &dual_ray_value));
            require_dual_unboundedness_direction(&mut highs, lp.num_col_);
        }

        // Check that there is no primal ray
        require_no_primal_ray(&mut highs, lp.num_col_);

        highs.clear_solver();

        // Now check dual unboundedness direction
        require_dual_unboundedness_direction(&mut highs, lp.num_col_);

        presolve_off = false;
        assert!(highs.set_option_value("presolve", kHighsOnString) == HighsStatus::kOk);
        highs.clear_solver();
    }

    // test_issue272Lp: check that there are no rays for this LP
    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    special_lps.issue272_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == require_model_status);
    require_no_dual_ray(&mut highs, lp.num_row_);
    require_no_primal_ray(&mut highs, lp.num_col_);

    // test_scipLpi2Lp: test primal ray for unbounded LP
    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    special_lps.scip_lpi2_lp(&mut lp, &mut require_model_status);
    let expected_dual_ray = vec![0.5, -1.0]; // From SCIP
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == require_model_status);

    // Check that there is no dual ray
    assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
    assert!(!has_dual_ray);
    // ... even if forcing
    let mut dual_ray_value = vec![0.0; lp.num_row_ as usize];
    assert!(highs.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
    assert!(!has_dual_ray);

    // Check that a primal ray can be obtained
    let mut primal_ray_value = vec![0.0; lp.num_col_ as usize];
    assert!(highs.get_primal_ray(&mut has_primal_ray, None) == HighsStatus::kOk);
    assert!(has_primal_ray);
    assert!(highs.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value)) == HighsStatus::kOk);
    assert!(has_primal_ray);
    // As in the C++, the direction check is of the (unset) dual ray values
    assert!(check_ray_direction(lp.num_row_, &dual_ray_value, &expected_dual_ray));
    assert!(check_primal_ray_value(&highs, &primal_ray_value));

    // test_primalDualInfeasible1Lp: no primal or (immediate) dual ray for this
    // LP that is both primal and dual infeasible
    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    special_lps.primal_dual_infeasible1_lp(&mut lp, &mut require_model_status);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == require_model_status);

    // Check that there is no immediate dual ray
    assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
    assert!(!has_dual_ray);
    // ... but there is if forcing
    require_dual_ray_and_direction(&mut highs, lp.num_row_, lp.num_col_);

    // Check that there is no primal ray
    require_no_primal_ray(&mut highs, lp.num_col_);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn rays_gas11() {
    test_unbounded_mps_lp("gas11", ObjSense::kMinimize);
}

#[test]
fn rays_adlittlemax() {
    test_unbounded_mps_lp("adlittle", ObjSense::kMaximize);
}

#[test]
fn rays_galenet() {
    test_infeasible_mps_lp("galenet", true);
}

#[test]
fn rays_woodinfe() {
    test_infeasible_mps_lp("woodinfe", true);
}

#[test]
fn rays_klein1() {
    test_infeasible_mps_lp("klein1", true);
}

#[test]
fn rays_gams10am() {
    test_infeasible_mps_lp("gams10am", true);
    test_infeasible_mps_mip("gams10am");
}

#[test]
fn rays_ex72a() {
    test_infeasible_mps_lp("ex72a", true);
}

#[test]
fn rays_forest6() {
    test_infeasible_mps_lp("forest6", true);
}

#[test]
fn rays_box1() {
    test_infeasible_mps_lp("box1", true);
}

#[test]
fn rays_bgetam() {
    test_infeasible_mps_lp("bgetam", true);
}

/// The shared body of Rays-464a and Rays-464b.
fn test_464(col_lower: f64, name: &str, allow_unbounded_or_infeasible: bool) {
    let mut has_dual_ray = false;
    let mut has_primal_ray = false;
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.add_col(-1.0, col_lower, kHighsInf, 0, &[], &[]);
    highs.add_col(-1.0, col_lower, kHighsInf, 0, &[], &[]);
    let aindex: [HighsInt; 2] = [0, 1];
    let avalue = [1.0, -1.0];
    highs.add_row(0.0, 0.0, 2, &aindex, &avalue);
    highs.pass_model_name(name);

    let num_pass = 2;
    assert!(
        highs.set_option_value("allow_unbounded_or_infeasible", allow_unbounded_or_infeasible)
            == HighsStatus::kOk
    );
    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);

    for k in 0..num_pass {
        // Loop twice, without and with presolve
        assert!(highs.set_logical_basis() == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);

        let require_model_status = if allow_unbounded_or_infeasible {
            // Rays-464a
            if k == 0 { HighsModelStatus::kUnbounded } else { HighsModelStatus::kUnboundedOrInfeasible }
        } else {
            HighsModelStatus::kUnbounded
        };
        assert!(*highs.get_model_status() == require_model_status);
        // Get the primal ray twice, to check that, second time, it's
        // copied from ekk_instance_.primal_ray_
        for p in 0..num_pass {
            let num_col = highs.get_lp().num_col_;
            let mut primal_ray_value = vec![0.0; num_col as usize];
            assert!(highs.get_primal_ray(&mut has_primal_ray, None) == HighsStatus::kOk);
            let require_primal_ray = p == 1 || !allow_unbounded_or_infeasible;
            assert!(has_primal_ray == require_primal_ray);

            // Get the primal ray
            assert!(highs.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value)) == HighsStatus::kOk);
            highs.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value));
            assert!(has_primal_ray);
            assert!(primal_ray_value[0] == primal_ray_value[1]);
            assert!(primal_ray_value[0] > 0.0);
            assert!(check_primal_ray_value(&highs, &primal_ray_value));
        }

        // Check that there is no dual ray
        let num_row = highs.get_lp().num_row_;
        require_no_dual_ray(&mut highs, num_row);

        highs.clear_solver();
        assert!(highs.set_option_value("presolve", kHighsOnString) == HighsStatus::kOk);
        highs.clear_solver();
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn rays_464a() {
    // min -x - y s.t. x - y == 0 has a primal ray [d, d], for all d > 0.
    test_464(-kHighsInf, "464a", true);
}

#[test]
fn rays_464b() {
    // min -x - y s.t. x - y == 0; x, y >= 0 has a primal ray [d, d], for all d > 0.
    test_464(0.0, "464b", false);
}

#[test]
fn rays_infeasible_qp() {
    let mut model = HighsModel::default();
    {
        let lp = &mut model.lp_;
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![0.0, 0.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-1.0];
        lp.row_upper_ = vec![-1.0];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 2];
        lp.a_matrix_.index_ = vec![0, 1];
        lp.a_matrix_.value_ = vec![1.0, 1.0];
    }
    {
        let hessian = &mut model.hessian_;
        hessian.dim_ = 2;
        hessian.start_ = vec![0, 1, 2];
        hessian.index_ = vec![0, 1];
        hessian.value_ = vec![1.0, 1.0];
    }
    let num_col = model.lp_.num_col_;
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert!(highs.pass_model(model) == HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);
    let mut has_dual_ray = false;
    assert!(highs.get_dual_ray(&mut has_dual_ray, None) == HighsStatus::kOk);
    assert!(!has_dual_ray);
    let mut dual_ray_value = vec![0.0; 2];
    assert!(highs.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
    assert!(has_dual_ray);
    assert!(check_dual_ray_value(&highs, &dual_ray_value));
    require_dual_unboundedness_direction(&mut highs, num_col);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn rays_2415() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0];
    lp.col_lower_ = vec![0.0];
    lp.col_upper_ = vec![1.0];
    lp.integrality_ = vec![HighsVarType::kInteger];
    lp.row_lower_ = vec![0.5];
    lp.row_upper_ = vec![0.5];
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    let num_col = lp.num_col_;
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(h.get_info().primal_solution_status != kSolutionStatusFeasible);
    assert!(h.get_info().primal_solution_status == kSolutionStatusNone);

    let mut has_dual_ray = false;
    let mut dual_ray_value = vec![0.0; num_col as usize];
    assert!(h.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value)) == HighsStatus::kOk);
    assert!(h.get_info().primal_solution_status != kSolutionStatusFeasible);
    assert!(h.get_info().primal_solution_status == kSolutionStatusNone);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn rays_2415_primal() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0];
    lp.col_lower_ = vec![0.0];
    lp.col_upper_ = vec![kHighsInf];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for k in 0..2 {
        let is_mip = k == 1;
        let mut require_dual_solution_status = kSolutionStatusInfeasible;
        if is_mip {
            require_dual_solution_status = kSolutionStatusNone;
        }
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(h.get_info().dual_solution_status != kSolutionStatusFeasible);
        assert!(h.get_info().dual_solution_status == require_dual_solution_status);

        let mut has_primal_ray = false;
        let mut primal_ray_value = vec![0.0; lp.num_col_ as usize];
        assert!(h.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value)) == HighsStatus::kOk);
        assert!(h.get_info().dual_solution_status != kSolutionStatusFeasible);
        assert!(h.get_info().dual_solution_status == require_dual_solution_status);
        if k == 1 {
            break;
        }
        lp.integrality_ = vec![HighsVarType::kInteger];
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3413() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // An infeasible LP
    let mut index: Vec<HighsInt> = vec![0];
    let mut value = vec![1.0];
    h.add_col(0.0, 0.0, kHighsInf, 0, &[], &[]);
    h.add_row(-kHighsInf, -1.0, 1, &index, &value);
    h.set_option_value(kSolverString, kIpmString);
    h.run();
    let mut has_dual_ray = false;
    let mut dual_ray_value = vec![f64::NAN];
    h.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value));
    assert!(dual_ray_value[0] == -1.0);
    h.clear();

    // An unbounded LP
    h.set_option_value("output_flag", dev_run);
    h.add_col(-1.0, 0.0, kHighsInf, 0, &[], &[]);
    h.add_row(1.0, kHighsInf, 1, &index, &value);
    h.set_option_value(kSolverString, kIpmString);
    h.run();
    let mut has_primal_ray = false;
    let mut primal_ray_value = vec![f64::NAN];
    h.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value));
    assert!(primal_ray_value[0] == 1.0);
    h.clear();

    // An infeasible problem with a semi-integer variable
    h.set_option_value("output_flag", dev_run);
    index = vec![0, 1];
    value = vec![1.0, -1.0];
    h.add_var(2.0, 3.0);
    h.add_var(4.0, 4.0);
    h.change_col_integrality(0, HighsVarType::kSemiInteger);
    h.add_row(0.0, kHighsInf, 2, &index, &value);
    h.run();

    has_dual_ray = false;
    dual_ray_value = vec![f64::NAN, f64::NAN];
    h.get_dual_ray(&mut has_dual_ray, Some(&mut dual_ray_value));
    assert!(dual_ray_value[0] == 1.0);
    h.clear();

    // An unbounded problem with a semi-integer variable
    h.set_option_value("output_flag", dev_run);
    index = vec![1];
    value = vec![1.0];
    h.add_col(-1.0, 2.0, 3.0, 0, &[], &[]);
    h.add_col(-1.0, 0.0, kHighsInf, 0, &[], &[]);
    h.change_col_integrality(0, HighsVarType::kSemiInteger);
    h.add_row(1.0, kHighsInf, 1, &index, &value);
    h.run();

    has_primal_ray = false;
    primal_ray_value = vec![f64::NAN, f64::NAN];
    h.write_model("");
    h.write_solution("", 1);
    h.get_primal_ray(&mut has_primal_ray, Some(&mut primal_ray_value));
    assert!(primal_ray_value[0] == 0.0);
    assert!(primal_ray_value[1] == 1.0);
    Highs::reset_thread_scheduler(true);
}
