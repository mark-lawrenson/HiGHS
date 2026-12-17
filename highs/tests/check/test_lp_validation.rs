//! Port of `check/TestLpValidation.cpp`.
use crate::avgas::Avgas;
use HighsVarType::{kContinuous, kInteger};
use highs::highs_api::highs::Highs;
use highs::io::highs_io::kHighsLogDevLevelVerbose;
use highs::lp_data::{
    h_const::*, highs_lp::HighsLp, highs_lp_utils::assess_lp, highs_options::HighsOptions,
    highs_status::HighsStatus::*,
};
use highs::model::{highs_hessian::HighsHessian, highs_model::HighsModel};
use highs::util::highs_int::HighsInt;
use kHighsInf as INF;

fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
}

#[test]
fn lp_dimension_validation() {
    let mut lp = HighsLp::default();
    let mut h = quiet();
    lp.num_col_ = -1;
    lp.num_row_ = -1;
    lp.col_cost_ = vec![0.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![0.];
    lp.integrality_ = vec![kInteger];
    lp.a_matrix_.format_ = MatrixFormat::kRowwisePartitioned;
    lp.a_matrix_.num_col_ = 1;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = vec![-1, 2];
    lp.a_matrix_.index_ = vec![-1, 0];
    lp.a_matrix_.value_ = vec![0.; 2];
    lp.row_lower_ = vec![0.];
    lp.row_upper_ = vec![0.];
    lp.col_names_ = vec!["C0".into()];
    lp.row_names_ = vec!["R0".into()];
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.num_col_ = 2;
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.num_row_ = 3;
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.col_cost_.resize(2, 0.);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.col_lower_.resize(2, 0.);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.col_upper_.resize(2, 0.);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.col_names_.resize(2, String::new());
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.integrality_.resize(2, kContinuous);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.a_matrix_.start_.resize(4, 0);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.row_lower_.resize(3, 0.);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.row_upper_.resize(3, 0.);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.row_names_.resize(3, String::new());
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.a_matrix_.start_[0] = 0;
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.a_matrix_.start_[2..].fill(2);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.a_matrix_.index_[0] = 0;
    assert_eq!(h.pass_model(lp.clone()), kOk);
    lp.a_matrix_.value_.fill(1.);
    assert_eq!(h.pass_model(lp.clone()), kError);
    lp.a_matrix_.index_[1] = 1;
    assert_eq!(h.pass_model(lp), kOk);
}

fn check_entry(h: &Highs, row: HighsInt, col: HighsInt, value: f64) {
    let mut entry = 0.;
    assert_eq!(h.get_coeff(row, col, &mut entry), kOk);
    assert_eq!(entry, value);
}

#[test]
fn lp_validation() {
    let mut lp = HighsLp::default();
    let mut options = HighsOptions::default();
    options.log_dev_level = kHighsLogDevLevelVerbose;
    options.output_flag = false;
    options.set_log_options();
    let (mut nr, mut rnz, mut rl, mut ru, mut rs, mut ri, mut rv) =
        (0, 0, vec![], vec![], vec![], vec![], vec![]);
    for row in 0..10 {
        Avgas.add_row(
            row, &mut nr, &mut rnz, &mut rl, &mut ru, &mut rs, &mut ri, &mut rv,
        );
    }
    let (mut nc, mut nz, mut cost, mut cl, mut cu, mut start, mut index, mut value) =
        (0, 0, vec![], vec![], vec![], vec![], vec![], vec![]);
    for col in 0..8 {
        Avgas.add_col(
            col, &mut nc, &mut nz, &mut cost, &mut cl, &mut cu, &mut start, &mut index, &mut value,
        );
    }
    assert_eq!(assess_lp(&mut lp, &options), kOk);
    let mut h = Highs::new();
    h.pass_options(&options);
    assert_eq!(h.pass_model(lp), kOk);
    assert_eq!(h.add_rows(nr, &rl, &ru, 0, &[], &[], &[]), kOk);
    assert_eq!(
        h.add_cols(nc, &cost, &cl, &cu, nz, &start, &index, &value),
        kOk
    );
    assert!(!h.get_lp().has_infinite_cost_);
    for (c, l, u, status, infinite) in [
        (1., 0., 1e25, kOk, Some(false)),
        (1e30, 0., 1e30, kOk, Some(true)),
        (-1e30, 0., 1e30, kOk, Some(true)),
        (1., 0., -1., kOk, None),
        (1., 1., 0., kOk, None),
        (1., 1e30, 0., kError, None),
        (1., 0., -1e30, kError, None),
        (1., 0., 0., kOk, None),
    ] {
        assert_eq!(h.add_cols(1, &[c], &[l], &[u], 0, &[0], &[], &[]), status);
        if let Some(expected) = infinite {
            assert_eq!(h.get_lp().has_infinite_cost_, expected);
        }
    }
    for (a, b, status) in [(-1e60, 1e100, kError), (-1., 1., kWarning)] {
        assert_eq!(
            h.add_cols(
                2,
                &[1., 2.],
                &[0., 0.],
                &[1., 1.],
                7,
                &[0, 4, 7],
                &[0, 2, 3, 9, 1, 3, 8],
                &[1., 1e-12, -1e-20, -1., a, b, -1.]
            ),
            status
        );
    }
    h.set_option_value("output_flag", false);
    let invalid = [
        (-1, 0),
        (0, -1),
        (h.get_lp().num_row_, 0),
        (0, h.get_lp().num_col_),
    ];
    let mut v = 0.;
    for (r, c) in invalid {
        assert_eq!(h.get_coeff(r, c, &mut v), kError);
    }
    check_entry(&h, 4, 7, 0.);
    check_entry(&h, 7, 4, -3.);
    assert_eq!(h.run(), kError);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kUnknown);
    for (r, c) in invalid {
        assert_eq!(h.change_coeff(r, c, -3.), kError);
    }
    assert_eq!(h.change_coeff(7, 4, 99.), kOk);
    check_entry(&h, 7, 4, 99.);
    assert_eq!(h.ensure_rowwise(), kOk);
    check_entry(&h, 7, 4, 99.);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_row_index_duplication() {
    let mut h = quiet();
    for _ in 0..10 {
        h.add_var(0., 1.);
    }
    assert_eq!(
        h.add_rows(
            3,
            &[0.; 3],
            &[INF; 3],
            15,
            &[0, 6, 8],
            &[0, 1, 4, 5, 6, 7, 0, 1, 0, 1, 4, 5, 6, 7, 4],
            &[1.; 15]
        ),
        kError
    );
}

#[test]
fn lp_extreme_coefficient() {
    let mut h = quiet();
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![1.];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 1;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1e300];
    lp.row_lower_ = vec![1.];
    lp.row_upper_ = vec![INF];
    assert_eq!(h.pass_model(lp.clone()), kError);
    assert!(h.get_model() == &HighsModel::default());
    lp.a_matrix_.value_[0] = 1e-300;
    assert_eq!(h.pass_model(lp), kWarning);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kInfeasible);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_duplicate_small_value() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![1.];
    lp.row_lower_ = vec![-INF; 3];
    lp.row_upper_ = vec![1.; 3];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![2, 2];
    let mut h = quiet();
    for (a, b, n) in [(3., 1e-12, 1), (1e-12, 3., 1), (1e-12, 1e-12, 0)] {
        lp.a_matrix_.value_ = vec![a, b];
        assert_eq!(h.pass_model(lp.clone()), kWarning);
        assert_eq!(h.get_lp().a_matrix_.num_nz(), n);
    }
    lp.a_matrix_.value_ = vec![3., 3.];
    assert_eq!(h.pass_model(lp), kError);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_inf_cost() {
    let mut h = quiet();
    h.set_option_value("infinite_cost", INF);
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-3., -2., -INF];
    lp.col_lower_ = vec![0.; 3];
    lp.col_upper_ = vec![1e30, 1e30, 1.];
    lp.row_lower_ = vec![-1e30, 12.];
    lp.row_upper_ = vec![7., 12.];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 4., 1., 2., 1., 1.];
    lp.integrality_ = vec![kInteger, kContinuous, kContinuous];
    assert_eq!(h.pass_model(lp), kOk);
    let optimal = |h: &mut Highs| {
        assert_eq!(h.run(), kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    };
    assert!(h.get_lp().has_infinite_cost_);
    optimal(&mut h);
    assert_eq!(h.change_col_cost(2, -1e20), kOk);
    assert!(!h.get_lp().has_infinite_cost_);
    optimal(&mut h);
    h.change_col_cost(2, -INF);
    assert_eq!(h.change_col_integrality(2, kContinuous), kOk);
    assert!(h.get_lp().has_infinite_cost_);
    optimal(&mut h);
    for integer in [false, true] {
        h.clear_model();
        let mut lp = HighsLp::default();
        lp.num_col_ = 1;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![-INF];
        lp.col_lower_ = vec![if integer { 0.5 } else { 1. }];
        lp.col_upper_ = vec![if integer { 3.5 } else { 3. }];
        lp.row_lower_ = vec![-1e30];
        lp.row_upper_ = vec![2.];
        lp.a_matrix_.start_ = vec![0, 1];
        lp.a_matrix_.index_ = vec![0];
        lp.a_matrix_.value_ = vec![1.];
        if integer {
            lp.integrality_ = vec![kInteger];
        }
        assert_eq!(h.pass_model(lp), kOk);
        assert!(h.get_lp().has_infinite_cost_);
        assert_eq!(h.run(), kWarning);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kUnknown);
        h.change_objective_sense(ObjSense::kMaximize);
        optimal(&mut h);
        assert_eq!(h.get_info().objective_function_value, -INF);
        if integer {
            assert_eq!(h.get_solution().col_value[0], 1.);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_change_coefficient0() {
    let mut h = quiet();
    h.read_model(&crate::instance("avgas.mps"));
    check_entry(&h, 4, 4, -1.);
    for (row, value, status, objective) in [
        (4, 1e-10, kWarning, -8.6666666667),
        (4, -1., kOk, -7.75),
        (5, -3., kOk, -7.5),
    ] {
        assert_eq!(h.change_coeff(row, 4, value), status);
        h.run();
        assert!((objective - h.get_info().objective_function_value).abs() < 1e-8);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_change_coefficient1() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1., 2., 3.];
    lp.col_lower_ = vec![0.; 3];
    lp.col_upper_ = vec![1.; 3];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1., 2., 3., 4., 5., 6., 7., 9.];
    lp.row_lower_ = vec![1.; 3];
    lp.row_upper_ = vec![INF; 3];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp), kOk);
    let original = h.get_lp().num_nz();
    let large = 10. * h.get_options().large_matrix_value;
    let small = 0.1 * h.get_options().small_matrix_value;
    check_entry(&h, 1, 2, 0.);
    check_entry(&h, 1, 1, 5.);
    for (col, value, status, expected, change) in [
        (2, 0., kWarning, 0., 0),
        (2, small, kWarning, 0., 0),
        (2, large, kError, 0., 0),
        (2, 8., kOk, 8., 1),
        (2, 0., kOk, 0., 0),
        (1, 0., kOk, 0., -1),
        (1, 5., kOk, 5., 0),
        (1, small, kWarning, 0., -1),
        (1, 5., kOk, 5., 0),
        (1, large, kError, 5., 0),
        (1, 8., kOk, 8., 0),
        (1, 5., kOk, 5., 0),
    ] {
        assert_eq!(h.change_coeff(1, col, value), status);
        check_entry(&h, 1, col, expected);
        let size = original + change;
        assert_eq!(h.get_lp().num_nz(), size);
        assert_eq!(h.get_lp().a_matrix_.index_.len(), size as usize);
        assert_eq!(h.get_lp().a_matrix_.value_.len(), size as usize);
    }
}

#[test]
fn lp_illegal_start() {
    let mut h = quiet();
    let mut lp = HighsLp::default();
    lp.num_row_ = 1;
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![1.];
    lp.a_matrix_.start_ = vec![1];
    assert_eq!(h.pass_model(lp.clone()), kOk);
    let a = &h.get_lp().a_matrix_;
    assert_eq!(a.start_, [0]);
    assert!(a.index_.is_empty());
    assert!(a.value_.is_empty());
    lp.num_col_ = 1;
    lp.col_cost_ = vec![0.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![INF];
    let mut q = HighsHessian::default();
    q.dim_ = 1;
    for hessian in [false, true] {
        for (start, index, value, status) in [
            (vec![1], vec![], vec![], kError),
            (vec![1, -1], vec![], vec![], kError),
            (vec![1, 1], vec![], vec![], kError),
            (vec![1, 1], vec![0, 1], vec![], kError),
            (vec![1, 1], vec![0, 1], vec![1., 2.], kError),
            (vec![0, 1], vec![0, 1], vec![1., 2.], kWarning),
            (vec![0, 1], vec![0], vec![1., 2.], kWarning),
            (vec![0, 1], vec![0], vec![1.], kOk),
        ] {
            if hessian {
                q.start_ = start;
                q.index_ = index;
                q.value_ = value;
                assert_eq!(h.pass_hessian(q.clone()), status);
            } else {
                lp.a_matrix_.start_ = start;
                lp.a_matrix_.index_ = index;
                lp.a_matrix_.value_ = value;
                assert_eq!(h.pass_model(lp.clone()), status);
            }
        }
    }
}

fn rowwise() -> HighsLp {
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![10., 25.];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![INF; 2];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 2., 1., 4.];
    lp.row_lower_ = vec![-INF; 2];
    lp.row_upper_ = vec![80., 120.];
    lp
}
#[test]
fn lp_row_wise() {
    let mut h = quiet();
    h.pass_model(rowwise());
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_infeasible_bounds() {
    let mut h = quiet();
    let e = 1e-10;
    let mut lp = rowwise();
    lp.col_lower_ = vec![1., 2.5 + e];
    lp.col_upper_ = vec![1. - e, 2.5 - 2. * e];
    lp.row_lower_ = vec![6., -INF];
    lp.row_upper_ = vec![6. - e, 11. - e];
    lp.col_names_ = vec!["C0".into(), "C1".into()];
    lp.row_names_ = vec!["R0".into(), "R1".into()];
    h.pass_model(lp);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    h.change_col_bounds(0, 0., -1.);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kInfeasible);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn issue_3366() {
    let mut lp = rowwise();
    lp.num_row_ = 3;
    lp.col_cost_.push(1.);
    lp.col_lower_.push(2.);
    lp.col_upper_ = vec![100., 100., 3.];
    lp.a_matrix_.start_.extend([4, 5]);
    lp.a_matrix_.index_.push(6);
    lp.a_matrix_.value_.push(7.);
    lp.row_lower_.extend([-1., 8.]);
    lp.row_upper_.extend([1., 9., 10.]);
    lp.col_names_ = vec!["C0".into(), "C1".into(), "CX".into()];
    lp.row_names_ = vec!["R0".into(), "R1".into(), "R2".into(), "RX".into()];
    lp.integrality_ = vec![kInteger, kContinuous, kContinuous];
    let mut options = HighsOptions::default();
    options.presolve_rule_off = 1 << kPresolveRuleInitialSweep;
    options.output_flag = false;
    options.set_log_options();
    let mut a = lp.a_matrix_.clone();
    a.name_ = "LP matrix A".into();
    assert_eq!(a.assess(&options, false), kError);
    a.num_col_ = 2;
    a.num_row_ = 3;
    assert_eq!(a.assess(&options, false), kWarning);
    let mut copy = lp.clone();
    copy.a_matrix_.name_ = "LP matrix B".into();
    assert_eq!(copy.assess(&options), kWarning);
    let mut h = Highs::new();
    h.pass_options(&options);
    lp.a_matrix_.name_ = "LP matrix C".into();
    assert_eq!(h.pass_model(lp), kWarning);
    h.presolve();
    let mut lp = h.get_lp().clone();
    lp.ensure_rowwise();
    assert_eq!(lp.col_cost_.len(), 2);
    assert_eq!(lp.col_lower_.len(), 2);
    assert_eq!(lp.col_upper_.len(), 2);
    assert_eq!(lp.row_lower_.len(), 3);
    assert_eq!(lp.row_upper_.len(), 3);
    assert_eq!(lp.a_matrix_.start_.len(), 4);
    assert_eq!(lp.a_matrix_.index_.len(), 4);
    assert_eq!(lp.a_matrix_.value_.len(), 4);
    assert_eq!(lp.col_names_.len(), 2);
    assert_eq!(lp.row_names_.len(), 3);
    assert_eq!(lp.integrality_.len(), 2);
    let mut q = HighsHessian::default();
    q.dim_ = 2;
    q.start_ = vec![0, 1, 2, 3];
    q.index_ = vec![0, 1, 4, 5];
    q.value_ = vec![1., 1., 6., 7.];
    assert_eq!(h.pass_hessian(q), kWarning);
    assert_eq!(h.get_model().hessian_.start_.len(), 3);
    Highs::reset_global_scheduler(true);
}
#[test]
fn clear_illegal_model() {
    let mut model = HighsModel::default();
    let lp = &mut model.lp_;
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![0.];
    lp.row_lower_ = vec![0.];
    lp.row_upper_ = vec![0.];
    lp.a_matrix_.start_ = vec![-1, 0];
    let mut h = quiet();
    assert_eq!(h.pass_model(model), kError);
    assert!(h.get_model() == &HighsModel::default());
    Highs::reset_global_scheduler(true);
}
