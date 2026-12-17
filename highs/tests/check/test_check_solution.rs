//! Port of `check/TestCheckSolution.cpp`.
use crate::special_lps::SpecialLps;
use HighsVarType::{kContinuous, kInteger};
use highs::highs_api::highs::Highs;
use highs::lp_data::{
    h_const::*,
    h_struct::HighsSolution,
    highs_lp::HighsLp,
    highs_status::HighsStatus::{self, *},
};
use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;
use kHighsInf as INF;
use std::fs;

fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
}
fn assess(h: &mut Highs) -> HighsStatus {
    let (mut valid, mut integral, mut feasible) = (false, false, false);
    h.assess_primal_solution(&mut valid, &mut integral, &mut feasible)
}
fn run_write_read_check_solution(h: &mut Highs, name: &str, status: HighsModelStatus, style: HighsInt) {
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), status);
    let file = format!("{name}.sol");
    let expected = if h.get_lp().col_names_.is_empty() {
        kWarning
    } else {
        kOk
    };
    assert_eq!(h.write_solution(&file, style), expected);
    let result = h.read_solution(&file, kSolutionStyleRaw);
    assert_eq!(
        result,
        if h.get_solution().value_valid {
            kOk
        } else {
            kWarning
        }
    );
    let result = assess(h);
    assert_eq!(
        result,
        if h.get_solution().value_valid {
            kOk
        } else {
            kError
        }
    );
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), status);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn raw_tiny_primal() {
    let mut h = quiet();
    let coefficient = 3.2e8;
    assert_eq!(h.add_var(0.0, INF), kOk);
    assert_eq!(h.add_row(8e-6, 8e-6, 1, &[0], &[coefficient]), kOk);
    h.pass_col_name(0, "x");
    h.pass_row_name(0, "row");
    assert_eq!(h.run(), kOk);
    let x = h.get_solution().col_value[0];
    assert!((coefficient * x - 8e-6).abs() <= 100.0 * f32::EPSILON as f64 * 8e-6);

    let file = "raw-tiny-primal.sol";
    assert_eq!(h.write_solution(file, kSolutionStyleRaw), kOk);
    assert_eq!(h.clear_solver(), kOk);
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    fs::remove_file(file).unwrap();
    assert_eq!(h.get_solution().col_value[0], x);
}

#[test]
fn check_solution() {
    let mut h = quiet();
    let mut name = String::from("check-solution");
    for style in [kSolutionStyleRaw, kSolutionStyleSparse] {
        assert_eq!(h.read_model(&crate::instance("avgas.mps")), kOk);
        let mut status = HighsModelStatus::kOptimal;
        name.push('-');
        run_write_read_check_solution(&mut h, &format!("{name}avgas"), status, style);
        let mut lp = HighsLp::default();
        let mut objective = 0.;
        SpecialLps.distillation_mip(&mut lp, &mut status, &mut objective);
        h.pass_model(lp.clone());
        name.push('-');
        run_write_read_check_solution(&mut h, &format!("{name}distillation"), status, style);
        lp.clear();
        SpecialLps.primal_dual_infeasible1_lp(&mut lp, &mut status);
        h.pass_model(lp);
        name.push('-');
        run_write_read_check_solution(
            &mut h,
            &format!("{name}primalDualInfeasible1Lp"),
            status,
            style,
        );
    }
}

#[test]
fn check_set_mip_solution() {
    let mut h = quiet();
    h.read_model(&crate::instance("flugpl.mps"));
    let lp = h.get_lp().clone();
    h.run();
    let optimal = h.get_solution().clone();
    let nodes = h.get_info().mip_node_count;
    let iterations = h.get_info().simplex_iteration_count;
    let file = "check-set-mip-solutionflugpl.sol";
    assert_eq!(h.write_solution(file, kSolutionStyleRaw), kOk);
    h.clear();
    h.set_option_value("output_flag", false);
    let run_test_search_and_clear = |h: &mut Highs| {
        h.run();
        assert!(
            h.get_info().mip_node_count != nodes
                || h.get_info().simplex_iteration_count != iterations
        );
        h.clear_solver();
    };
    h.pass_model(lp.clone());
    assert_eq!(h.set_solution(&optimal), kOk);
    assert_eq!(assess(&mut h), kOk);
    run_test_search_and_clear(&mut h);
    h.pass_model(lp.clone());
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    assert_eq!(assess(&mut h), kOk);
    run_test_search_and_clear(&mut h);
    h.pass_model(lp.clone());
    let mut s = optimal.clone();
    let mut delta = 0.;
    for i in 0..lp.num_col_ as usize {
        if lp.integrality_[i] != kInteger {
            delta += s.col_value[i].abs();
            s.col_value[i] = 0.;
        }
    }
    assert_ne!(delta, 0.);
    assert_eq!(h.set_solution(&s), kOk);
    assert_eq!(assess(&mut h), kWarning);
    run_test_search_and_clear(&mut h);
    let col_file = "check-set-mip-solution.sol";
    let columns = concat!(
        "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 1201500\n# Columns 18\n",
        "STM1 0\nANM1 6\nUE1 0\nSTM2 60\n\nANM2 6\nUE2 0\nSTM3 60\nANM3 16\n",
        "UE3 0\nSTM4 70\nANM4 7\nUE4 0\nSTM5 70\nANM5 12\nUE5 0\nSTM6 75\nANM6 0\nUE6 0\n"
    );
    h.pass_model(lp.clone());
    fs::write(col_file, columns).unwrap();
    assert_eq!(h.read_solution(col_file, kSolutionStyleRaw), kOk);
    assert_eq!(assess(&mut h), kWarning);
    run_test_search_and_clear(&mut h);
    fs::remove_file(col_file).unwrap();
    h.pass_model(lp.clone());
    let mut start = optimal.clone();
    let mut k = 0;
    for i in 0..lp.num_col_ as usize {
        if lp.integrality_[i] != kInteger {
            continue;
        }
        if k < 2 {
            start.col_value[i] = kHighsUndefined;
            k += 1;
        } else {
            k = 0;
        }
    }
    for (i, x) in [(3, 50.), (6, 65.5)] {
        assert_eq!(lp.integrality_[i], kInteger);
        assert_eq!(lp.col_lower_[i], 57.);
        assert_eq!(lp.col_upper_[i], 75.);
        assert_eq!(start.col_value[i], kHighsUndefined);
        start.col_value[i] = x;
    }
    assert_eq!(h.set_solution(&start), kWarning);
    run_test_search_and_clear(&mut h);
    h.pass_model(lp.clone());
    let mut random = HighsRandom::default();
    let mut index = vec![];
    let mut value = vec![];
    let mut is_set = vec![false; lp.num_col_ as usize];
    while index.len() < 2 {
        let col = random.integer_sup(lp.num_col_) as usize;
        if lp.integrality_[col] != kInteger || is_set[col] {
            continue;
        }
        is_set[col] = true;
        index.push(col as HighsInt);
        value.push(optimal.col_value[col]);
    }
    assert_eq!(h.set_sparse_solution(2, &index, &value), kOk);
    run_test_search_and_clear(&mut h);
    h.pass_model(lp.clone());
    fs::write(col_file, columns.strip_suffix("UE6 0\n").unwrap()).unwrap();
    assert_eq!(h.read_solution(col_file, kSolutionStyleRaw), kError);
    fs::remove_file(col_file).unwrap();
    h.pass_model(lp.clone());
    assert_eq!(h.set_sparse_solution(0, &[], &[]), kError);
    assert_eq!(h.set_sparse_solution(-1, &[lp.num_col_], &[]), kError);
    assert_eq!(h.set_sparse_solution(0, &[lp.num_col_], &[]), kWarning);
    assert_eq!(h.set_sparse_solution(1, &[lp.num_col_], &[]), kError);
    assert_eq!(h.set_sparse_solution(1, &[-1], &[]), kError);
    assert_eq!(
        h.set_sparse_solution(3, &[0, 1, 0], &[0., 1., 2.]),
        kWarning
    );
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn set_pathological_solution() {
    let mut h = quiet();
    let mut s = HighsSolution::default();
    s.clear();
    h.clear_solver();
    h.add_col(1., 0., 1., 0, &[], &[]);
    h.add_row(0., 1., 1, &[0], &[1.]);
    s.col_value.push(0.);
    s.row_value.push(0.);
    h.set_solution(&s);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    s.clear();
    h.clear_model();
    h.add_col(1., -INF, INF, 0, &[], &[]);
    s.col_value.push(0.);
    h.set_solution(&s);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kUnbounded);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn check_set_lp_solution() {
    for model in ["adlittle", "shell", "stair"] {
        let mut h = quiet();
        let path = crate::instance(&format!("{model}.mps"));
        h.read_model(&path);
        h.run();
        let count = h.get_info().simplex_iteration_count;
        let solution = h.get_solution().clone();
        h.clear();
        h.set_option_value("output_flag", false);
        h.read_model(&path);
        assert_eq!(h.set_solution(&solution), kOk);
        h.run();
        assert!(h.get_info().simplex_iteration_count < count);
        let file = format!("{model}.sol");
        assert_eq!(h.write_solution(&file, kSolutionStyleSparse), kOk);
        h.clear();
        h.set_option_value("output_flag", false);
        h.read_model(&path);
        assert_eq!(h.read_solution(&file, kSolutionStyleRaw), kOk);
        assert_eq!(h.run(), kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        h.clear();
        let _ = fs::remove_file(file);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn check_set_rowwise_lp_solution() {
    let indices: Vec<_> = (0..100).collect();
    let values: Vec<_> = indices.iter().map(|&i| (i as f64 + 1.).sin()).collect();
    let build = |h: &mut Highs| {
        h.set_option_value("output_flag", false);
        for i in 0..100 {
            h.add_col(-1., 0., 1., 0, &[], &[]);
            h.change_col_integrality(i, kInteger);
        }
        h.add_row(0., 1., 100, &indices, &values);
    };
    let mut h = Highs::new();
    build(&mut h);
    h.run();
    let obj = h.get_info().objective_function_value;
    let mut s = h.get_solution().clone();
    s.row_value.clear();
    h.clear();
    build(&mut h);
    h.set_solution(&s);
    h.run();
    assert!((obj - h.get_info().objective_function_value).abs() / 1.0f64.max(obj) < 1e-5);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn check_set_mip_solution_extra_row() {
    let file = "check-set-mip-solution-extra-row.sol";
    let mut h = quiet();
    h.add_var(0., 2.);
    h.add_var(0., 2.);
    h.change_col_cost(0, 1.);
    h.change_col_cost(1, 10.);
    h.change_col_integrality(0, kInteger);
    h.add_row(1., INF, 2, &[0, 1], &[1., 1.]);
    h.run();
    h.write_solution(file, kSolutionStyleRaw);
    h.clear_solver();
    h.add_row(4., INF, 2, &[0, 1], &[1., 4.]);
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    h.run();
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn check_set_illegal_solution() {
    let mut h = quiet();
    h.read_model(&crate::instance("avgas.mps"));
    let mut s = HighsSolution::default();
    assert_eq!(h.set_solution(&s), kError);
    s.col_value = vec![0.; h.get_lp().num_col_ as usize];
    assert_eq!(h.set_solution(&s), kOk);
}

fn setter_model(cost: [f64; 2], sign: f64) -> Highs {
    let mut h = quiet();
    if sign < 0. {
        assert_eq!(h.change_objective_sense(ObjSense::kMaximize), kOk);
    }
    for (j, c) in cost.into_iter().enumerate() {
        assert_eq!(h.add_var(j as f64, INF), kOk);
        assert_eq!(h.change_col_cost(j as HighsInt, sign * c), kOk);
    }
    h
}

fn check_set_duals(h: &mut Highs, rows: Vec<f64>, expected: [f64; 2], objective: f64) {
    let mut s = HighsSolution::default();
    s.col_value = vec![3., 1.];
    s.row_dual = rows;
    assert_eq!(h.set_solution(&s), kOk);
    let installed = h.get_solution();
    assert!(installed.value_valid && installed.dual_valid);
    assert_eq!(installed.col_value, s.col_value);
    assert_eq!(installed.row_dual, s.row_dual);
    assert_eq!(installed.col_dual, expected);
    assert_eq!(h.get_model().objective_value(&s.col_value), objective);
    let mut dual = f64::NAN;
    assert_eq!(h.get_dual_objective_value(&mut dual), kOk);
    assert_eq!(dual, objective);
}

#[test]
fn setter_signed_objectives() {
    for (qp, cost, row, reduced, objective) in [
        (false, [2., 5.], 2., 3., 11.),
        (false, [0., 5.], 0., 5., 5.),
        (true, [2., 7.], 8., 3., 24.),
        (true, [-6., 5.], 0., 9., -2.),
    ] {
        for sign in [1., -1.] {
            let mut h = setter_model(cost, sign);
            h.add_row(4., INF, 2, &[0, 1], &[1., 1.]);
            if qp {
                assert_eq!(h.pass_hessian_arrays(2, 2, HessianFormat::kTriangular as HighsInt,
                    &[0, 1, 2], &[0, 1], &[2. * sign, 4. * sign]), kOk);
            }
            check_set_duals(&mut h, vec![sign * row], [0., sign * reduced], sign * objective);
        }
    }
}

#[test]
fn setter_asymmetric_rows_and_coupled_hessian() {
    // At (3, 1), A^T (2, -1) = (7, -6) and Qx = (7, 7).
    for sign in [1., -1.] {
        for qp in [false, true] {
            let mut h = setter_model(if qp { [0., -10.] } else { [7., -3.] }, sign);
            h.add_row(5., INF, 2, &[0, 1], &[2., -1.]);
            h.add_row(-INF, -5., 2, &[0, 1], &[-3., 4.]);
            if qp {
                assert_eq!(h.pass_hessian_arrays(2, 3, HessianFormat::kTriangular as HighsInt,
                    &[0, 2, 3], &[0, 1, 1], &[2. * sign, sign, 4. * sign]), kOk);
            }
            check_set_duals(&mut h, vec![2. * sign, -sign], [0., 3. * sign],
                sign * if qp { 4. } else { 18. });
        }
    }
}

#[test]
fn setter_partial_and_copied_starts() {
    let mut h = setter_model([2., 5.], 1.);
    h.add_row(4., INF, 2, &[0, 1], &[1., 1.]);
    let mut s = HighsSolution::default();
    s.row_dual = vec![2.];
    assert_eq!(h.set_solution(&s), kOk);
    assert!(!h.get_solution().value_valid && h.get_solution().dual_valid);
    assert_eq!(h.get_solution().col_dual, [0., 3.]);
    let dual_only = h.get_solution().clone();
    assert_eq!(h.set_solution(&dual_only), kOk);
    assert!(!h.get_solution().value_valid && h.get_solution().dual_valid);

    // Unlike C++ LP starts, a sized row_dual does not override primal-only intent.
    s.col_value = vec![3., 1.];
    s.value_valid = true;
    assert_eq!(h.set_solution(&s), kOk);
    assert!(h.get_solution().value_valid && !h.get_solution().dual_valid);
    s.dual_valid = true;
    assert_eq!(h.set_solution(&s), kOk);
    assert!(h.get_solution().dual_valid);
    assert_eq!(h.get_solution().col_dual, [0., 3.]);

    assert_eq!(h.pass_hessian_arrays(2, 2, HessianFormat::kTriangular as HighsInt,
        &[0, 1, 2], &[0, 1], &[2., 4.]), kOk);
    assert_eq!(h.set_sparse_solution(1, &[0], &[3.]), kOk);
    let mut partial = h.get_solution().clone();
    assert_eq!(partial.col_value, [3., kHighsUndefined]);
    partial.row_dual[0] = -7.;
    assert_eq!(h.set_solution(&partial), kOk);
    assert!(h.get_solution().value_valid && !h.get_solution().dual_valid);
    assert_eq!(h.set_solution(&dual_only), kError);
    assert_eq!(h.get_solution().col_value, partial.col_value);
    let mut dual = 0.;
    assert_eq!(h.get_dual_objective_value(&mut dual), kError);
    s.row_dual = vec![f64::NAN];
    assert_eq!(h.set_solution(&s), kWarning);
    assert!(h.get_solution().value_valid && !h.get_solution().dual_valid);
    let mut primal_only = h.get_solution().clone();
    primal_only.row_dual[0] = 8.;
    assert_eq!(h.set_solution(&primal_only), kOk);
    assert!(h.get_solution().value_valid && !h.get_solution().dual_valid);
}

#[test]
fn setter_rejects_incomplete_qp_duals_atomically() {
    use highs::lp_data::h_struct::HighsBasis;
    use HighsBasisStatus::{kBasic, kLower};
    let mut h = setter_model([-5., 0.], 1.);
    h.add_row(4., INF, 2, &[0, 1], &[1., 1.]);
    assert_eq!(h.pass_hessian_arrays(2, 3, HessianFormat::kTriangular as HighsInt,
        &[0, 2, 3], &[0, 1, 1], &[2., 1., 2.]), kOk);
    let mut start = HighsSolution::default();
    start.col_value = vec![3., 1.];
    start.row_dual = vec![2.];
    start.value_valid = true;
    start.dual_valid = true;
    assert_eq!(h.set_solution(&start), kOk);
    let mut basis = HighsBasis::default();
    basis.alien = false;
    basis.col_status = vec![kBasic, kLower];
    basis.row_status = vec![kLower];
    assert_eq!(h.set_basis(&basis, "supplied"), kOk);
    let basis = h.get_basis().clone();
    let saved = h.get_solution().clone();
    assert!(basis.valid && basis.useful && saved.value_valid && saved.dual_valid);
    assert_eq!(saved.col_dual, [0., 3.]);
    for explicit in [true, false] {
        start.value_valid = explicit;
        start.dual_valid = explicit;
        for point in [vec![], vec![3.], vec![3., kHighsUndefined], vec![-INF, 1.], vec![f64::NAN, 1.]] {
            start.col_value = point;
            assert_eq!(h.set_solution(&start), kError);
            assert_eq!(h.get_solution(), &saved);
            assert_eq!(h.get_basis(), &basis);
            let mut dual = 0.;
            assert_eq!(h.get_dual_objective_value(&mut dual), kOk);
            assert_eq!(dual, -2.);
        }
    }
}

#[test]
fn read_miplib_solution() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![8., 5., 3., 11., 7.];
    lp.col_lower_ = vec![0.; 5];
    lp.col_upper_ = vec![1.; 5];
    lp.integrality_ = vec![kInteger; 5];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![11.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![4., 3., 1., 5., 4.];
    let mut h = quiet();
    h.set_option_value("presolve", kHighsOffString);
    assert_eq!(h.pass_model(lp.clone()), kOk);
    assert_eq!(h.run(), kOk);
    let file = "read-miplib-solution.sol";
    let mut content = String::from("=obj= 22\n");
    for i in 0..5 {
        lp.col_names_.push(format!("c{i}"));
        if h.get_solution().col_value[i].abs() < 1e-2 {
            continue;
        }
        content.push_str(&format!("c{i} 1\n"));
    }
    fs::write(file, content).unwrap();
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kError);
    assert_eq!(h.pass_model(lp), kOk);
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    assert_eq!(h.run(), kOk);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}

fn file_lp() -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0., 1., 1.];
    lp.col_lower_ = vec![0., 10., 0.];
    lp.col_upper_ = vec![INF; 3];
    lp.row_lower_ = vec![1., -INF];
    lp.row_upper_ = vec![INF, 2.];
    lp.a_matrix_.start_ = vec![0, 2, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.; 4];
    lp
}
#[test]
fn read_lp_file_solution() {
    let model = "read-lp-file-solution.lp";
    let file = "read-lp-file-solution.sol";
    let mut lp = file_lp();
    lp.integrality_ = vec![kContinuous, kContinuous, kInteger];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp), kOk);
    h.run();
    h.write_model(model);
    h.write_solution(file, kSolutionStyleRaw);
    h.read_model(model);
    h.write_model("");
    h.read_solution(file, kSolutionStyleRaw);
    h.run();
    let _ = fs::remove_file(model);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn read_lp_file_basis() {
    let model = "read-lp-file-basis.lp";
    let file = "read-lp-file-basis.bas";
    let mut h = quiet();
    assert_eq!(h.pass_model(file_lp()), kOk);
    h.run();
    h.write_model(model);
    h.write_solution("", 1);
    h.write_basis("");
    h.write_basis(file);
    h.read_model(model);
    h.write_model("");
    h.read_basis(file);
    h.run();
    assert_eq!(h.get_info().simplex_iteration_count, 0);
    let _ = fs::remove_file(model);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn read_lp_file_rgn() {
    let model = "read-lp-file-rgn.lp";
    let file = "read-lp-file-rgn.sol";
    let mut h = quiet();
    assert_eq!(h.read_model(&crate::instance("rgn.mps")), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.write_solution(file, kSolutionStyleRaw), kOk);
    assert_eq!(h.write_model(model), kOk);
    assert_eq!(h.read_model(model), kOk);
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    let (mut valid, mut integral, mut feasible) = (false, false, false);
    assert_eq!(
        h.assess_primal_solution(&mut valid, &mut integral, &mut feasible),
        kOk
    );
    assert!(valid);
    assert!(integral);
    assert!(feasible);
    let _ = fs::remove_file(model);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn miplib_sol_file() {
    let file = "miplib-sol-file.sol";
    let model = "miplib-sol-file.lp";
    fs::write(
        model,
        "Minimize\n obj: 2 sel_2 + sel_3\nSubject To\nr0: sel_0 - sel_1 + sel_4 >= 2\nEnd\n",
    )
    .unwrap();
    let mut h = quiet();
    assert_eq!(h.read_model(model), kOk);
    fs::write(
        file,
        "=obj= 203672547.1\nsel_0 1\nsel_1 0\nsel_2 0\nsel_3 0\nsel_4 1\n",
    )
    .unwrap();
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    assert_eq!(h.get_solution().col_value[..5], [0., 0., 1., 0., 1.]);
    assert_eq!(h.run(), kOk);
    let _ = fs::remove_file(model);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn issue_3317() {
    let file = "issue-3317.sol";
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.; 2];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![INF; 2];
    lp.row_lower_ = vec![4.; 2];
    lp.row_upper_ = vec![INF; 2];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.; 2];
    lp.integrality_ = vec![kInteger; 2];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp), kOk);
    fs::write(file,"Model status\nFeasible\n\n# Primal solution values\nFeasible\nObjective 0\n# Columns -1 partial\nx 4\n").unwrap();
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kError);
    assert_eq!(h.pass_col_name(0, "x"), kOk);
    assert_eq!(h.pass_col_name(1, "y"), kOk);
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kOk);
    h.set_option_value("presolve", kHighsOffString);
    assert_eq!(h.run(), kOk);
    let _ = fs::remove_file(file);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn issue_3499() {
    let file = "issue-3499.sol";
    fs::write(
        file,
        "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 2\n",
    )
    .unwrap();
    let mut h = quiet();
    assert_eq!(h.read_solution(file, kSolutionStyleRaw), kError);
    let _ = fs::remove_file(file);
}
#[test]
fn lp_set_solution() {
    let mut h = quiet();
    h.set_option_value("log_dev_level", 1);
    assert_eq!(h.read_model(&crate::instance("shell.mps")), kOk);
    assert_eq!(h.run(), kOk);
    let n = h.get_lp().num_col_;
    let mut s = HighsSolution::default();
    for x in [0., 1.] {
        s.col_value = vec![x; n as usize];
        assert_ne!(h.set_solution(&s), kError);
        assert_eq!(h.run(), kOk);
    }
    let mut random = HighsRandom::default();
    for x in &mut s.col_value {
        *x = random.fraction();
    }
    assert_ne!(h.set_solution(&s), kError);
    assert_eq!(h.run(), kOk);
    let mut index = vec![];
    s.col_value.clear();
    for i in 0..n {
        if random.fraction() < 0.5 {
            continue;
        }
        index.push(i);
        s.col_value.push(1.);
    }
    assert_ne!(
        h.set_sparse_solution(index.len() as HighsInt, &index, &s.col_value),
        kError
    );
    assert_eq!(h.run(), kOk);
    Highs::reset_thread_scheduler(true);
}

fn test_start_solution(h: &mut Highs, required: f64) {
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    let optimal = h.get_objective_value();
    assert!((optimal - required).abs() <= 1e-6 * (1. + required.abs()));
    let computed = h.get_lp().objective_value(&h.get_solution().col_value);
    assert!((computed - optimal).abs() <= 1e-6 * (1. + optimal.abs()));
}
#[test]
fn issue_3634() {
    let mut start = vec![0.; 96];
    for i in [0, 1, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 18, 63, 93] {
        start[i] = 1.;
    }
    start[16] = 19.;
    start[17] = 23.;
    let mut h = quiet();
    h.set_option_value("mip_rel_gap", 0);
    assert_eq!(h.read_model(&crate::instance("issue-3634.mps")), kOk);
    h.run();
    let optimal = h.get_lp().objective_value(&h.get_solution().col_value);
    let mut s = HighsSolution::default();
    s.col_value = start;
    s.value_valid = true;
    assert_eq!(h.set_solution(&s), kOk);
    assert!(optimal < h.get_lp().objective_value(&s.col_value));
    test_start_solution(&mut h, optimal);
    Highs::reset_global_scheduler(true);
}
#[test]
fn issue_3642() {
    let mut lp = HighsLp::default();
    lp.offset_ = 100.;
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![3., 1., 0., -5., 4., 2.];
    lp.col_lower_ = vec![0.; 6];
    lp.col_upper_ = vec![1.; 6];
    lp.integrality_ = vec![kInteger; 6];
    lp.row_lower_ = vec![-INF, 1., -INF];
    lp.row_upper_ = vec![1.; 3];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 7, 9];
    lp.a_matrix_.index_ = vec![1, 2, 3, 5, 0, 2, 4, 0, 3];
    lp.a_matrix_.value_ = vec![-1., 1., 1., -1., 1., 1., 1., 1., 1.];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp), kOk);
    h.run();
    let optimal = h.get_lp().objective_value(&h.get_solution().col_value);
    let mut start = HighsSolution::default();
    start.col_value = vec![0., 0., 1., 1., 0., 1.];
    start.value_valid = true;
    let _ = h.get_lp().objective_value(&start.col_value);
    assert_eq!(h.set_solution(&start), kOk);
    test_start_solution(&mut h, optimal);
    Highs::reset_global_scheduler(true);
}
