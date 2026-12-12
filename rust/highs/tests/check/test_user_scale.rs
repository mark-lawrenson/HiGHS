//! Port of `check/TestUserScale.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::{h_const::*, highs_lp::HighsLp, highs_status::HighsStatus::kOk};
use highs::model::highs_model::HighsModel;

fn double_equal0(a: f64, b: f64) -> bool {
    (a - b).abs() / 1.0f64.max(a.abs()) < 1e-12
}

#[test]
fn user_scale_after_run() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    for name in ["avgas.mps", "flugpl.mps"] {
        h.read_model(&crate::instance(name));
        h.run();
        let unscaled = h.get_info().objective_function_value;
        assert_eq!(h.set_option_value("user_bound_scale", 1), kOk);
        assert_eq!(h.set_option_value("user_objective_scale", 4), kOk);
        h.run();
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!(double_equal0(
            h.get_info().objective_function_value,
            unscaled
        ));
        assert_eq!(h.set_option_value("user_bound_scale", 0), kOk);
        assert_eq!(h.set_option_value("user_objective_scale", 0), kOk);
    }
    Highs::reset_thread_scheduler(true);
}

fn chip(upper: Vec<f64>) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![10., 25.];
    lp.sense_ = ObjSense::kMaximize;
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![kHighsInf; 2];
    lp.row_lower_ = vec![-kHighsInf; 2];
    lp.row_upper_ = upper;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 1., 2., 4.];
    lp
}

#[test]
fn chip_user_bound_scale() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.set_option_value("presolve", kHighsOffString);
    let mut lp = chip(vec![82., 125.]);
    for expected in [[39., 21.5], [40., 21.]] {
        h.pass_model(lp.clone());
        h.run();
        assert_eq!(h.get_solution().col_value[..2], expected);
        for scale in [3, -3] {
            assert_eq!(h.set_option_value("user_bound_scale", scale), kOk);
            h.clear_solver();
            h.run();
            assert_eq!(h.get_solution().col_value[..2], expected);
        }
        lp.integrality_ = vec![HighsVarType::kInteger; 2];
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn user_small_cost_scale() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.set_option_value("presolve", kHighsOffString);
    let (mut obj, mut bound) = (0, 0);
    h.get_objective_bound_scaling(&mut obj, &mut bound);
    h.pass_model(chip(vec![80., 120.]));
    h.get_objective_bound_scaling(&mut obj, &mut bound);
    h.run();
    assert_eq!(h.get_solution().col_value[..2], [40., 20.]);
    assert_eq!(h.set_option_value("user_objective_scale", -30), kOk);
    h.clear_solver();
    h.run();
    assert_eq!(h.get_solution().col_value[..2], [0., 0.]);
    assert_eq!(h.set_option_value("user_objective_scale", 0), kOk);
    h.run();
    assert_eq!(h.get_solution().col_value[..2], [40., 20.]);
    h.read_model(&crate::instance("flugpl.mps"));
    assert_eq!(h.set_option_value("user_objective_scale", -30), kOk);
    h.run();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn build_get_objective_bound_scaling() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    let large_cost = 1e10;
    let large_bound = 2e10;
    assert_eq!(
        h.add_col(large_cost, -kHighsInf, kHighsInf, 0, &[], &[]),
        kOk
    );
    assert_eq!(h.add_row(2., kHighsInf, 1, &[0], &[1.]), kOk);
    assert_eq!(h.add_col(0., -kHighsInf, kHighsInf, 0, &[], &[]), kOk);
    let check = |h: &mut Highs, expected| {
        let (mut obj, mut bound) = (0, 0);
        assert_eq!(h.get_objective_bound_scaling(&mut obj, &mut bound), kOk);
        assert_eq!((obj, bound), expected);
    };
    check(&mut h, (-14, 0));
    assert_eq!(h.change_col_bounds(1, large_bound, kHighsInf), kOk);
    check(&mut h, (-14, -15));
    assert_eq!(h.change_col_cost(0, 1. / large_cost), kOk);
    check(&mut h, (20, -15));
    assert_eq!(h.change_col_cost(0, large_cost), kOk);
    assert_eq!(h.change_row_bounds(0, 2., 2.), kOk);
    check(&mut h, (0, -15));
    assert_eq!(h.change_col_cost(0, 1. / large_cost), kOk);
    check(&mut h, (0, -15));
    assert_eq!(h.change_col_bounds(1, 1. / large_bound, kHighsInf), kOk);
    check(&mut h, (0, 0));
    Highs::reset_thread_scheduler(true);
}

fn test_user_scale(h: &mut Highs) {
    h.set_option_value("user_objective_scale", 0);
    h.set_option_value("user_bound_scale", 0);
    h.write_model("");
    h.run();
    h.write_solution("", 1);
    let unscaled = h.get_info().objective_function_value;
    let (mut obj, mut bound) = (0, 0);
    h.get_objective_bound_scaling(&mut obj, &mut bound);
    if obj == 0 && bound == 0 {
        obj = 2;
        bound = 1;
    }
    h.set_option_value("user_objective_scale", obj);
    h.set_option_value("user_bound_scale", bound);
    h.clear_solver();
    h.run();
    h.write_solution("", 1);
    assert!(double_equal0(
        unscaled,
        h.get_info().objective_function_value
    ));
}

fn lp1(cost: f64, lower: f64, bound: f64) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.offset_ = 1e-4;
    lp.col_cost_ = vec![-4. * cost, -7. * cost];
    lp.col_lower_ = vec![lower; 2];
    lp.col_upper_ = vec![10. * bound; 2];
    lp.row_lower_ = vec![-kHighsInf, -2. * bound];
    lp.row_upper_ = vec![6. * bound, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 1., 1., -1.];
    lp
}

#[test]
fn ill_scaled_model() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.set_option_value("qp_regularization_value", 0);
    h.set_option_value("presolve", kHighsOffString);
    for mip in [false, true] {
        for (cost, lower, bound) in [
            (1., 0., 1.),
            (0.5e-4, 1e-8, 1.),
            (1e8, 1e-8, 1.),
            (1., 1e-8, 1e8),
            (1e8, 1e-8, 1e8),
        ] {
            let mut lp = lp1(cost, lower, bound);
            if mip {
                lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
                lp.col_lower_[0] = 0.;
            }
            h.pass_model(lp.clone());
            test_user_scale(&mut h);
            lp.sense_ = ObjSense::kMaximize;
            h.pass_model(lp);
            test_user_scale(&mut h);
        }
    }
    for (cost, value, lower, bound) in [
        (1., 1., 0., 1.),
        (1e8, 1., 0., 1.),
        (1., 1., 1e-8, 1e8),
        (1e8, 1e4, 1e-8, 1e8),
    ] {
        let mut qp = HighsModel::default();
        qp.lp_ = lp1(cost, lower, bound);
        qp.hessian_.dim_ = 2;
        qp.hessian_.start_ = vec![0, 1, 2];
        qp.hessian_.index_ = vec![0, 1];
        qp.hessian_.value_ = vec![value, 2. * value];
        h.pass_model(qp.clone());
        test_user_scale(&mut h);
        qp.lp_.sense_ = ObjSense::kMaximize;
        for x in &mut qp.hessian_.value_ {
            *x *= -1.;
        }
        h.pass_model(qp);
        test_user_scale(&mut h);
    }
    Highs::reset_thread_scheduler(true);
}
