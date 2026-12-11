//! Port of `check/TestRanging.cpp`.
//!
//! The three loops of `testRanging` (column costs, column bounds, row bounds) share
//! `solve_ranged`, which makes the same changes and solves in the same order as the
//! C++. The dev_run printing is left out.
// Off until api's Highs, HighsInfo and HighsModelStatus declarations are on
// `rust`. Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use crate::special_lps::SpecialLps;
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsBasis;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_ranging::HighsRanging;
use highs::lp_data::highs_status::{HighsModelStatus, HighsStatus};
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

#[test]
fn ranging_min() {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    let from_file = true;
    if from_file {
        let model_file = crate::instance("adlittle.mps");
        assert!(highs.read_model(&model_file) == HighsStatus::kOk);
    } else {
        let mut lp = HighsLp::default();
        let mut require_model_status = HighsModelStatus::kNotset;
        let mut optimal_objective = 0.0;
        SpecialLps.blending_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
        highs.pass_model(lp);
    }
    test_ranging(&mut highs);
}

#[test]
fn ranging_max() {
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    let from_file = true;
    if from_file {
        let model_file = crate::instance("afiro.mps");
        assert!(highs.read_model(&model_file) == HighsStatus::kOk);
        assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    } else {
        let mut lp = HighsLp::default();
        let mut require_model_status = HighsModelStatus::kNotset;
        let mut optimal_objective = 0.0;
        SpecialLps.blending_max_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
        highs.pass_model(lp);
    }
    test_ranging(&mut highs);
}

fn quiet_run(highs: &mut Highs) -> HighsStatus {
    highs.set_option_value("output_flag", false);
    let call_status = highs.run();
    if dev_run {
        highs.set_option_value("output_flag", true);
    }
    call_status
}

fn assess_new_bounds(lower: &mut f64, upper: &mut f64) {
    let difference = *lower - *upper;
    if difference > 0.0 {
        if difference > 1e-10 {
            assert!(*lower < *upper);
        }
        let average = (*lower + *upper) * 0.5;
        *lower = average;
        *upper = average;
    }
}

fn model_status_ok(highs: &Highs) -> bool {
    highs.get_model_status() == HighsModelStatus::kOptimal
}

#[derive(Clone, Copy, PartialEq)]
enum Ranged {
    ColCost,
    ColBound,
    RowBound,
}

/// The new bounds the C++ gives a ranged bound: `up` is the up ranging.
fn ranged_bounds(
    status: HighsBasisStatus,
    lower: f64,
    upper: f64,
    value: f64,
    up: bool,
) -> (f64, f64) {
    // Free cols and rows should not have a finite ranged value
    assert!(status != HighsBasisStatus::kZero);
    let mut new_lower = lower;
    let mut new_upper = upper;
    if status != HighsBasisStatus::kBasic {
        // Nonbasic
        if lower == upper {
            new_lower = value;
            new_upper = value;
        } else if status == HighsBasisStatus::kLower {
            new_lower = value;
        } else {
            new_upper = value;
        }
    } else if up {
        new_lower = value;
    } else {
        new_upper = value;
    }
    assess_new_bounds(&mut new_lower, &mut new_upper);
    (new_lower, new_upper)
}

/// Solves with the ranged value of item `i` and returns the absolute error
/// of the ranged objective, as one up or down half of a C++ loop body does.
fn solve_ranged(
    highs: &mut Highs,
    kind: Ranged,
    i: HighsInt,
    up: bool,
    value: f64,
    objective: f64,
    lp: &HighsLp,
    basis: &HighsBasis,
) -> f64 {
    let finite = if up { value < kHighsInf } else { value > -kHighsInf };
    if !finite {
        return 0.0;
    }
    let iu = i as usize;
    match kind {
        Ranged::ColCost => {
            highs.change_col_cost(i, value);
        }
        Ranged::ColBound => {
            let (l, u) =
                ranged_bounds(basis.col_status[iu], lp.col_lower_[iu], lp.col_upper_[iu], value, up);
            highs.change_col_bounds(i, l, u);
        }
        Ranged::RowBound => {
            let (l, u) =
                ranged_bounds(basis.row_status[iu], lp.row_lower_[iu], lp.row_upper_[iu], value, up);
            highs.change_row_bounds(i, l, u);
        }
    }
    highs.set_basis(basis, "");
    // test_all is true, so every solve is quiet
    quiet_run(highs);
    assert!(model_status_ok(highs));
    let solved = highs.get_objective_value();
    match kind {
        Ranged::ColCost => {
            highs.change_col_cost(i, lp.col_cost_[iu]);
        }
        Ranged::ColBound => {
            highs.change_col_bounds(i, lp.col_lower_[iu], lp.col_upper_[iu]);
        }
        Ranged::RowBound => {
            highs.change_row_bounds(i, lp.row_lower_[iu], lp.row_upper_[iu]);
        }
    }
    (solved - objective).abs()
}

fn test_ranging(highs: &mut Highs) {
    assert!(highs.set_logical_basis() == HighsStatus::kOk);
    highs.run();

    assert!(model_status_ok(highs));
    let optimal_objective = highs.get_objective_value();

    let mut ranging = HighsRanging::default();
    assert!(highs.get_ranging(&mut ranging) == HighsStatus::kOk);
    let basis = highs.get_basis().clone();
    assert!(basis.valid);

    let lp = highs.get_lp().clone();
    let numRow = lp.num_row_;
    let numCol = lp.num_col_;

    let relative_error_tolerance = 1e-10;
    let relative_error_denominator = f64::max(1.0, optimal_objective.abs());
    let mut num_relative_error: HighsInt = 0;
    let mut sum_relative_error = 0.0;
    let mut max_relative_error: f64 = 0.0;

    let mut assess = |error: f64| {
        let relative_error = error / relative_error_denominator;
        if relative_error >= relative_error_tolerance {
            num_relative_error += 1;
        }
        max_relative_error = max_relative_error.max(relative_error);
        sum_relative_error += relative_error;
    };

    for (kind, num, up_rec, dn_rec) in [
        (Ranged::ColCost, numCol, &ranging.col_cost_up, &ranging.col_cost_dn),
        (Ranged::ColBound, numCol, &ranging.col_bound_up, &ranging.col_bound_dn),
        (Ranged::RowBound, numRow, &ranging.row_bound_up, &ranging.row_bound_dn),
    ] {
        for i in 0..num {
            let iu = i as usize;
            let error =
                solve_ranged(highs, kind, i, true, up_rec.value_[iu], up_rec.objective_[iu], &lp, &basis);
            assess(error);
            let error =
                solve_ranged(highs, kind, i, false, dn_rec.value_[iu], dn_rec.objective_[iu], &lp, &basis);
            assess(error);
        }
    }
    assert!(num_relative_error < 10);
    assert!(max_relative_error < relative_error_tolerance);

    Highs::reset_thread_scheduler(true);
}
