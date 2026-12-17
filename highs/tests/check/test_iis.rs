//! Port of `check/TestIis.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::{h_const::*, highs_iis::*, highs_lp::HighsLp, highs_status::HighsStatus::*};
use highs::util::highs_int::HighsInt;
use kHighsInf as INF;
use HighsModelStatus::{kInfeasible, kNotset, kOptimal};

fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
}
fn read(name: &str) -> Highs {
    let mut h = quiet();
    assert_eq!(h.read_model(&crate::instance(&format!("{name}.mps"))), kOk);
    h
}
fn irreducible(h: &mut Highs) -> HighsIis {
    let mut i = HighsIis::default();
    assert_eq!(h.get_iis(&mut i), kOk);
    assert_eq!(*h.get_model_status(), kInfeasible);
    assert!(i.valid_);
    assert_eq!(i.status_, kIisModelStatusIrreducible);
    i
}
fn check_rows(i: &HighsIis, n: usize) {
    for r in 0..n {
        assert_eq!(
            i.row_status_[r],
            if i.row_index_.contains(&(r as HighsInt)) {
                kIisStatusInConflict as HighsInt
            } else {
                kIisStatusNotInConflict as HighsInt
            }
        );
    }
}
#[test]
fn lp_incompatible_bounds() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.; 3];
    lp.col_lower_ = vec![0.; 3];
    lp.col_upper_ = vec![1., 1., -1.];
    lp.row_lower_ = vec![1., 0.];
    lp.row_upper_ = vec![0., 1.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1.; 4];
    let mut h = quiet();
    h.pass_model(lp.clone());
    irreducible(&mut h);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), kInfeasible);
    for col in [2, 0] {
        if col == 0 {
            lp.col_upper_[0] = -1.;
            lp.row_upper_[1] = -1.;
            assert!([0, 2].iter().all(|&j| lp.col_upper_[j] < lp.col_lower_[j]));
            assert!([0, 1].iter().all(|&r| lp.row_upper_[r] < lp.row_lower_[r]));
            h.pass_model(lp.clone());
        }
        h.set_option_value("iis_strategy", kIisStrategyFromLp as HighsInt);
        let i = irreducible(&mut h);
        assert!(i.col_index_.is_empty());
        assert_eq!(i.row_index_, [0]);
        assert_eq!(i.row_bound_[0], kIisBoundStatusBoxed as HighsInt);
        assert_eq!(i.col_status_, [kIisStatusNotInConflict as HighsInt; 3]);
        check_rows(&i, 2);
        h.set_option_value("iis_strategy", (kIisStrategyFromLp + kIisStrategyColPriority) as HighsInt);
        if col == 0 {
            assert_eq!(*h.get_model_status(), kInfeasible);
        }
        let i = irreducible(&mut h);
        assert!(i.row_index_.is_empty());
        assert_eq!(i.col_index_, [col]);
        assert_eq!(i.col_bound_[0], kIisBoundStatusBoxed as HighsInt);
        for j in 0..3 {
            assert_eq!(
                i.col_status_[j],
                if j as HighsInt == col {
                    kIisStatusInConflict as HighsInt
                } else {
                    kIisStatusNotInConflict as HighsInt
                }
            );
        }
        check_rows(&i, 2);
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_empty_infeasible_row() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.; 2];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![INF; 2];
    lp.row_lower_ = vec![-INF, 1., -INF];
    lp.row_upper_ = vec![8., 2., 9.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![2., 1., 1., 3.];
    let mut h = quiet();
    h.pass_model(lp);
    for bound in [kIisBoundStatusLower, kIisBoundStatusUpper] {
        if bound == kIisBoundStatusUpper {
            assert_eq!(h.change_row_bounds(1, -2., -1.), kOk);
        }
        let i = irreducible(&mut h);
        assert!(i.col_index_.is_empty());
        assert_eq!(i.row_index_, [1]);
        assert_eq!(i.row_bound_[0], bound as HighsInt);
        assert_eq!(i.col_status_, [kIisStatusNotInConflict as HighsInt; 2]);
        check_rows(&i, 3);
    }
    Highs::reset_thread_scheduler(true);
}
fn check_conflict(i: &HighsIis, lp: &HighsLp) {
    assert_eq!(i.row_index_.len(), 1);
    let r = i.row_index_[0] as usize;
    let a = &lp.a_matrix_;
    if a.is_colwise() {
        for j in 0..lp.num_col_ as usize {
            if a.index_[a.start_[j] as usize..a.start_[j + 1] as usize].contains(&(r as HighsInt)) {
                assert_eq!(i.col_status_[j], kIisStatusInConflict as HighsInt);
            }
        }
    } else {
        for &j in &a.index_[a.start_[r] as usize..a.start_[r + 1] as usize] {
            assert_eq!(i.col_status_[j as usize], kIisStatusInConflict as HighsInt);
        }
    }
    check_rows(i, lp.num_row_ as usize);
}
#[test]
fn lp_get_iis_light() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "lp-get-iis-light".into();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.; 4];
    lp.col_lower_ = vec![10.; 4];
    lp.col_upper_ = vec![20.; 4];
    lp.row_lower_ = vec![-INF, -10., -34.];
    lp.row_upper_ = vec![30., 15., INF];
    let a = &mut lp.a_matrix_;
    a.format_ = MatrixFormat::kRowwise;
    a.num_col_ = 4;
    a.num_row_ = 3;
    a.start_ = vec![0, 3, 7, 10];
    a.index_ = vec![0, 1, 2, 0, 1, 2, 3, 1, 2, 3];
    a.value_ = vec![1.5, 2., 1., 4., -2., 1., 2., -2., -1.5, -1.];
    let mut h = quiet();
    h.pass_model(lp.clone());
    for l in 0..3 {
        for k in 0..2 {
            check_conflict(&irreducible(&mut h), &lp);
            if k == 0 {
                lp.a_matrix_.ensure_colwise();
                h.pass_model(lp.clone());
            }
        }
        if l < 2 {
            lp.row_upper_[l] = INF;
        }
        h.pass_model(lp.clone());
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_get_iis() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "lp-get-iis".into();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.; 2];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![INF; 2];
    lp.row_lower_ = vec![-INF; 3];
    lp.row_upper_ = vec![8., 9., -2.];
    let a = &mut lp.a_matrix_;
    a.format_ = MatrixFormat::kRowwise;
    a.num_col_ = 2;
    a.num_row_ = 3;
    a.start_ = vec![0, 2, 4, 6];
    a.index_ = vec![0, 1, 0, 1, 0, 1];
    a.value_ = vec![2., 1., 1., 3., 1., 1.];
    let mut h = quiet();
    h.pass_model(lp.clone());
    h.ensure_colwise();
    assert!(h.get_lp().a_matrix_.is_colwise());
    for _ in 0..2 {
        let i = irreducible(&mut h);
        assert_eq!(i.col_index_, [0, 1]);
        assert_eq!(i.row_index_, [2]);
        check_conflict(&i, &lp);
        h.clear_solver();
        h.ensure_rowwise();
        assert!(h.get_lp().a_matrix_.is_rowwise());
    }
    Highs::reset_thread_scheduler(true);
}
fn mps(name: &str, strategy: HighsInt, status: HighsModelStatus) {
    let mut h = read(name);
    h.set_option_value("iis_strategy", strategy);
    let mut i = HighsIis::default();
    assert_eq!(h.get_iis(&mut i), kOk);
    assert_eq!(*h.get_model_status(), status);
    if status == kInfeasible {
        assert!(!i.col_index_.is_empty());
        assert!(!i.row_index_.is_empty());
        assert!(i.valid_);
        if strategy & kIisStrategyIrreducible as HighsInt != 0 {
            assert_eq!(i.status_, kIisModelStatusIrreducible);
        }
        let expected = if i.status_ == kIisModelStatusIrreducible {
            kIisStatusInConflict as HighsInt
        } else {
            kIisStatusMaybeInConflict as HighsInt
        };
        for j in i.col_index_ {
            assert_eq!(i.col_status_[j as usize], expected);
        }
        for r in i.row_index_ {
            assert_eq!(i.row_status_[r as usize], expected);
        }
    } else {
        assert!(i.col_index_.is_empty());
        assert!(i.row_index_.is_empty());
    }
}
#[test]
fn lp_get_iis_woodinfe() {
    mps("woodinfe", kIisStrategyLight as HighsInt, kInfeasible);
    mps("woodinfe", kIisStrategyFromLp as HighsInt, kInfeasible);
}
#[test]
fn lp_get_iis_galenet() {
    mps("galenet", kIisStrategyLight as HighsInt, kNotset);
    mps("galenet", kIisStrategyFromLp as HighsInt, kInfeasible);
    mps(
        "galenet",
        (kIisStrategyFromLp + kIisStrategyIrreducible) as HighsInt,
        kInfeasible,
    );
}
#[test]
fn lp_get_iis_avgas() {
    mps("avgas", kIisStrategyFromLp as HighsInt, kOptimal);
}
fn limit(name: &str, solved: Option<HighsModelStatus>) {
    let mut h = read(name);
    if solved.is_some() {
        assert_eq!(h.run(), kOk);
    }
    h.set_option_value("iis_time_limit", 0.);
    h.set_option_value("iis_strategy", kIisStrategyFromLp as HighsInt);
    let mut i = HighsIis::default();
    let feasible = solved == Some(kOptimal);
    assert_eq!(h.get_iis(&mut i), if feasible { kOk } else { kError });
    assert_eq!(i.valid_, feasible);
    assert_eq!(
        i.status_,
        if feasible {
            kIisModelStatusFeasible
        } else {
            kIisModelStatusTimeLimit
        }
    );
    assert!(i.col_index_.is_empty());
    assert!(i.row_index_.is_empty());
    if let Some(s) = solved {
        assert_eq!(*h.get_model_status(), s);
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_get_iis_time_limit_feasible() {
    limit("avgas", Some(kOptimal));
}
#[test]
fn lp_get_iis_time_limit_infeasible() {
    limit("forest6", Some(kInfeasible));
}
#[test]
fn lp_get_iis_time_limit() {
    limit("forest6", None);
}
#[test]
fn lp_get_iis_partial() {
    let mut h = read("vol1");
    h.set_option_value("iis_strategy", kIisStrategyIrreducible as HighsInt);
    let mut i = HighsIis::default();
    assert_eq!(h.get_iis(&mut i), kWarning);
    assert!(!i.col_index_.is_empty());
    assert!(!i.row_index_.is_empty());
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_get_iis_time_limit_deletion() {
    let mut h = read("cplex1");
    assert_eq!(h.run(), kOk);
    h.set_option_value("iis_strategy", kIisStrategyIrreducible as HighsInt);
    h.set_option_value("iis_time_limit", 1);
    let mut i = HighsIis::default();
    assert_eq!(h.get_iis(&mut i), kWarning);
    assert!(i.valid_);
    assert_eq!(i.status_, kIisModelStatusTimeLimit);
    assert!(!i.col_index_.is_empty());
    assert!(!i.row_index_.is_empty());
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_feasibility_relaxation() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "ampl_infeas".into();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1., -2.];
    lp.col_lower_ = vec![5., -INF];
    lp.col_upper_ = vec![INF; 2];
    lp.col_names_ = vec!["X".into(), "Y".into()];
    lp.row_lower_ = vec![2., -INF, -INF];
    lp.row_upper_ = vec![INF, 1., 20.];
    lp.row_names_ = vec!["R0".into(), "R1".into(), "R2".into()];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-1., -3., 20., 21., 2., 1.];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    let mut h = quiet();
    h.pass_model(lp);
    assert_eq!(h.feasibility_relaxation(1., 1., 1., None, None, None), kOk);
    h.write_solution("", 1);
    assert_eq!(h.get_solution().col_value, [1., 1.]);
    h.feasibility_relaxation(-1., 1., 1., None, None, None);
    h.write_solution("", 1);
    assert_eq!(h.get_solution().col_value, [5., 1.]);
    h.feasibility_relaxation(1., 1., 0., None, None, Some(&[1., -1., 10.]));
    let zero = h.get_solution().col_value[0] == 0.;
    h.write_solution("", 1);
    assert_eq!(
        h.get_solution().row_value,
        if zero { [0., 0., 0.] } else { [-1., -3., 20.] }
    );
    h.feasibility_relaxation(1., 1., 0., None, None, Some(&[10., 1., 1.]));
    h.write_solution("", 1);
    assert_eq!(h.get_solution().row_value, [20., -1., 21.]);
    for (name, obj) in [("galenet", 28.), ("woodinfe", 15.), ("avgas", 0.)] {
        let mut model = read(name);
        assert_eq!(
            model.feasibility_relaxation(1., 1., 1., None, None, None),
            kOk
        );
        assert_eq!(model.get_info().objective_function_value, obj);
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn feasible_lp_iis() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "chip".into();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![10., 25.];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![INF; 2];
    lp.col_names_ = vec!["Tables".into(), "SetsOfChairs".into()];
    lp.row_lower_ = vec![-INF; 2];
    lp.row_upper_ = vec![80., 120.];
    lp.row_names_ = vec!["Assembly".into(), "Finishng".into()];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 1., 2., 4.];
    let mut h = quiet();
    h.pass_model(lp.clone());
    let mut i = HighsIis::default();
    for k in 0..3 {
        if k == 1 {
            h.run();
        } else if k == 2 {
            h.pass_model(lp.clone());
            h.set_option_value("iis_strategy", kIisStrategyFromLp as HighsInt);
        }
        h.get_iis(&mut i);
        if k == 1 {
            assert_eq!(*h.get_model_status(), kOptimal);
        }
        assert!(i.col_index_.is_empty());
        assert!(i.row_index_.is_empty());
        let status = if k == 0 {
            kIisStatusMaybeInConflict
        } else {
            kIisStatusNotInConflict
        };
        assert_eq!(i.col_status_, [status as HighsInt; 2]);
        assert_eq!(i.row_status_, [status as HighsInt; 2]);
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn write_iis_model_file() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "2635".into();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-1., -1., 0., 0., 0.];
    lp.col_lower_ = vec![0., 0., 10., 0., 0.];
    lp.col_upper_ = vec![INF, INF, 10., INF, INF];
    lp.row_lower_ = vec![0., 0., 0., 20.];
    lp.row_upper_ = vec![0., 0., 0., INF];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 7, 10];
    lp.a_matrix_.index_ = vec![1, 3, 2, 3, 1, 0, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-1., 1., -1., 1., 1., 1., 1., -0.5, -1., 1.];
    lp.col_names_ = ["x0", "x1", "x2", "x3", "x4"].map(String::from).to_vec();
    lp.row_names_ = ["x3-.5x4=0", "x2-x4-x0=0", "x3+x4-x1=0", "x0+x1>=20"]
        .map(String::from)
        .to_vec();
    let mut h = quiet();
    let mps = "write-iis_model-file.mps";
    let sol = "write-iis_model-file.sol";
    h.set_option_value("log_file", "highs.log");
    h.set_option_value("write_iis_model_file", mps);
    h.set_option_value("solution_file", sol);
    for strategy in [
        kIisStrategyLight,
        kIisStrategyFromLp,
        kIisStrategyFromLp + kIisStrategyIrreducible,
    ] {
        h.set_option_value("iis_strategy", strategy as HighsInt);
        h.pass_model(lp.clone());
        h.run();
        h.read_model(mps);
        if strategy == kIisStrategyLight {
            assert_eq!(h.get_lp().num_col_, 0);
            assert_eq!(h.get_lp().num_row_, 0);
        } else {
            h.optimize_model();
            assert_eq!(*h.get_model_status(), kInfeasible);
        }
    }
    let _ = std::fs::remove_file(mps);
    let _ = std::fs::remove_file(sol);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn iis_callback() {
    let mut h = Highs::new();
    h.set_option_value("log_to_console", false);
    h.set_option_value("iis_strategy", (kIisStrategyFromLp + kIisStrategyIrreducible) as HighsInt);
    assert_eq!(
        h.set_callback(|_, _, _, _| {}),
        kOk
    );
    assert_eq!(h.start_callback(kCallbackLogging), kOk);
    assert_eq!(h.start_callback(kCallbackSimplexInterrupt), kOk);
    assert_eq!(h.read_model(&crate::instance("galenet.mps")), kOk);
    assert_eq!(h.get_iis(&mut HighsIis::default()), kOk);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn issue_3368() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0., 1.];
    lp.col_lower_ = vec![0., -INF];
    lp.col_upper_ = vec![1., INF];
    lp.row_lower_ = vec![0., 2.];
    lp.row_upper_ = vec![0., INF];
    lp.a_matrix_.start_ = vec![0, 2, 3];
    lp.a_matrix_.index_ = vec![0, 1, 1];
    lp.a_matrix_.value_ = vec![-1., 1., 1.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    let mut h = quiet();
    assert_eq!(h.pass_model(lp), kOk);
    for sense in [ObjSense::kMinimize, ObjSense::kMaximize] {
        h.change_objective_sense(sense);
        h.feasibility_relaxation(1., 1., 1., None, None, None);
        assert_eq!(h.get_objective_value(), 1.);
        assert_eq!(h.get_solution().col_value, [2., 2.]);
    }
    Highs::reset_thread_scheduler(true);
}
