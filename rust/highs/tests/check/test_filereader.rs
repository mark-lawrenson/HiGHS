//! Port of `check/TestFilereader.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{
    HighsModelStatus, HighsVarType::*, kHighsInf as INF, kSolutionStyleOldRaw, kSolutionStylePretty,
};
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus::*;
use highs::model::highs_model::HighsModel;
use std::fs;

fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
}

#[test]
fn filereader_edge_cases() {
    let mut h = quiet();
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kModelEmpty);
    for (name, expected) in [
        (".mps", kError),
        (".lp", kError),
        ("model.xyz", kError),
        ("no-newline-eof.lp", kOk),
        ("adlittle.mps", kOk),
    ] {
        assert_eq!(h.read_model(&crate::instance(name)), expected);
        assert_eq!(h.run(), kOk);
    }
    assert_eq!(h.get_info().simplex_iteration_count, 87);
    let garbage = "*^%(^%(T&*)(lkszdvhfalkmnthry6v54y76m87yq,x,dvhfalkmnthry6v54y76m87yq,x,^%(^%(T&*)(lksz(T&*)(lkszdvhfalkmnthry6v54y76m87yq,x,^%(^%\n";
    let mps = "filereader-edge-cases.mps";
    let lp = "filereader-edge-cases.lp";
    for (path, text) in [
        (mps, garbage),
        (lp, garbage),
        (lp, "blah blah not a good file\n"),
        (lp, "Minimize a subject to a >= 1 bounds a <= 0\n"),
        (lp, "Minimize a subject to a >= 1\n"),
    ] {
        fs::write(path, text).unwrap();
        assert_eq!(h.read_model(path), kError);
    }
    fs::write(lp, "Minimize\n  x\nSubject to\n\\ Name this constraint end to test for keywords as constraint names\n end: x - 1 >= -1\n cs0: x - 1 >= 0\n cs9: x - 1 >= 9\nInteger\n  x\nEnd\n").unwrap();
    assert_eq!(h.read_model(lp), kWarning);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 9.0);
    fs::remove_file(mps).unwrap();
    fs::remove_file(lp).unwrap();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn filereader_free_format_parser_qp() {
    for name in ["qjh.mps", "qjh_quadobj.mps"] {
        let mut h = quiet();
        let path = crate::instance(name);
        assert_eq!(h.read_model(&path), kOk);
        let free = h.get_model().clone();
        assert_eq!(h.set_option_value("mps_parser_type_free", false), kOk);
        assert_eq!(h.read_model(&path), kWarning);
        assert!(free == *h.get_model());
    }
}

#[test]
fn filereader_read_mps_lp() {
    let mut h = quiet();
    let file = "filereader-read-mps-lp.lp";
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    assert_eq!(h.write_model(file), kOk);
    assert_eq!(h.run(), kOk);
    let objective = h.get_info().objective_function_value;
    assert_eq!(h.read_model(file), kOk);
    assert_eq!(h.run(), kOk);
    assert!((objective - h.get_info().objective_function_value).abs() < 1e-8);
    fs::remove_file(file).unwrap();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn filereader_integrality_constraints() {
    let mut h = quiet();
    let file = crate::instance("small_mip.mps");
    let mut expected = vec![kContinuous; 8];
    expected[2..4].fill(kInteger);
    assert_eq!(h.read_model(&file), kOk);
    let free = h.get_lp().clone();
    assert_eq!(free.integrality_.len(), free.num_col_ as usize);
    assert_eq!(free.integrality_, expected);
    assert_eq!(h.set_option_value("mps_parser_type_free", false), kOk);
    assert_eq!(h.read_model(&file), kOk);
    let fixed = h.get_lp();
    assert_eq!(fixed.integrality_.len(), fixed.num_col_ as usize);
    assert_eq!(fixed.integrality_, expected);
    assert_eq!(&free, fixed);
}

#[test]
fn filereader_nan() {
    let file = "filereader-nan.mps";
    let mut h = quiet();
    let mut check = |body: &str, expected| {
        fs::write(file, format!("NAME\nROWS\n N OBJ\n G R1\n{body}\nENDATA\n")).unwrap();
        assert_eq!(h.read_model(file), expected, "{body}");
    };
    for (coefficients, expected) in [
        ("1\n C1 R1 1", kOk),
        ("nan\n C1 R1 1", kError),
        ("1\n C1 R1 nan", kError),
        ("1\n C1 R1 inf", kError),
        ("1 R1 nan", kError),
        ("1 R1 inf", kError),
    ] {
        check(
            &format!("COLUMNS\n C1 OBJ {coefficients}\nRHS\n RHS1 R1 1"),
            expected,
        );
    }
    for (rhs, expected) in [
        ("-inf R2 2", kOk),
        ("nan R2 2", kError),
        ("1 R2 inf", kOk),
        ("1 R2 nan", kError),
    ] {
        check(
            &format!(" L R2\nCOLUMNS\n C1 OBJ 1 R1 1\n C1 R2 1\nRHS\n RHS1 R1 {rhs}"),
            expected,
        );
    }
    for (bound, expected) in [
        ("UP BOUND1 C1 inf", kOk),
        ("LO BOUND1 C1 -inf", kOk),
        ("UP BOUND1 C1 nan", kError),
        ("LO BOUND1 C1 -nan", kError),
    ] {
        check(
            &format!("COLUMNS\n C1 OBJ 1\n C1 R1 1\nBOUNDS\n {bound}"),
            expected,
        );
    }
    for (range, expected) in [
        ("inf R2 2", kOk),
        ("nan R2 2", kError),
        ("1 R2 inf", kOk),
        ("1 R2 nan", kError),
    ] {
        check(
            &format!(" L R2\n\nCOLUMNS\n C1 OBJ 1\n C1 R1 1\nRANGES\n RANGE1 R1 {range}"),
            expected,
        );
    }
    for q in ["inf", "nan"] {
        check(
            &format!("COLUMNS\n C1 OBJ 1\n C1 R1 1\nQSECTION OBJ\n C1 C1 {q}"),
            kError,
        );
    }
    fs::remove_file(file).unwrap();
}

#[test]
fn filereader_fixed_integer() {
    let file = "filereader-fixed-integer.lp";
    fs::write(
        file,
        "min\n obj: -1 x1 \nst\nbounds\n x1 = 0\nbin\n x1\ngen\nsemi\nend\n",
    )
    .unwrap();
    let mut h = quiet();
    assert_eq!(h.read_model(file), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.get_info().objective_function_value, 0.0);
    fs::remove_file(file).unwrap();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn filereader_d_d2e() {
    let file = "filereader-dD2e.mps";
    fs::write(file, "NAME          D-Scientific\nROWS\n N  COST\nCOLUMNS\n    C1        COST         -1.0\n    C2        COST         -2.0\nBOUNDS\n UP BOUNDS    C1          1.0D3\n UP BOUNDS    C2          1.0d3\nENDATA\n").unwrap();
    let mut h = quiet();
    assert_eq!(h.read_model(file), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.get_info().objective_function_value, -3000.0);
    fs::remove_file(file).unwrap();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn filereader_free_format_parser_lp() {
    let mut h = quiet();
    let path = crate::instance("adlittle.mps");
    assert_eq!(h.read_model(&path), kOk);
    let free = h.get_lp().clone();
    assert_eq!(h.set_option_value("mps_parser_type_free", false), kOk);
    assert_eq!(h.read_model(&path), kOk);
    assert_eq!(&free, h.get_lp());
}

#[test]
fn write_mi_bound_model() {
    let file = "write-MI-bound-model.mps";
    let mut h = quiet();
    h.add_col(1., -INF, 1., 0, &[], &[]);
    h.change_col_integrality(0, kInteger);
    h.pass_col_name(0, "x");
    h.add_row(-10., INF, 1, &[0], &[1.]);
    h.pass_row_name(0, "r");
    h.run();
    let expected = h.get_info().objective_function_value;
    h.write_model(file);
    h.read_model(file);
    h.run();
    assert_eq!(expected, h.get_info().objective_function_value);
    fs::remove_file(file).unwrap();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn handle_blank_space_names() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![8., 10.];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![INF; 2];
    lp.row_lower_ = vec![7., 12.];
    lp.row_upper_ = vec![INF; 2];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 2., 2., 4.];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp.clone()), kOk);
    h.run();
    assert_eq!(h.write_solution("", 1), kWarning);
    assert_eq!(h.write_model(""), kOk);
    lp.col_names_ = vec!["Column".into(); 2];
    lp.row_names_ = vec!["Row0".into(), "Row1".into()];
    assert_eq!(h.pass_model(lp.clone()), kOk);
    assert_eq!(h.write_model(""), kWarning);
    lp.col_names_ = vec!["Column0".into(), "".into()];
    assert_eq!(h.pass_model(lp.clone()), kOk);
    h.run();
    assert_eq!(h.write_solution("", kSolutionStyleOldRaw), kWarning);
    assert_eq!(h.write_model(""), kOk);
    assert_eq!(h.add_row(5., INF, 2, &[0, 1], &[2., 3.]), kOk);
    h.run();
    assert_eq!(h.write_basis(""), kWarning);
    assert_eq!(h.write_solution("", kSolutionStylePretty), kOk);
    assert_eq!(h.write_model(""), kOk);
    lp.row_names_[1] = "Row 1".into();
    assert_eq!(h.pass_model(lp), kOk);
    h.run();
    assert_eq!(h.write_solution("", 1), kWarning);
    assert_eq!(h.write_model(""), kOk);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn read_highs_lp_file0() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![8.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![INF];
    lp.row_lower_ = vec![-21., 31., 43.];
    lp.row_upper_ = vec![INF; 3];
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![2., -3., 7.];
    lp.col_names_ = vec!["col".into()];
    lp.row_names_ = vec!["row".into(), "55".into(), "9.9".into()];
    let mut h = quiet();
    let a = "read-highs-lp-file0-0.lp";
    let b = "read-highs-lp-file0-1.lp";
    assert_eq!(h.pass_model(lp), kOk);
    assert_eq!(h.write_model(a), kOk);
    assert_eq!(h.read_model(a), kOk);
    assert_eq!(h.write_model(b), kOk);
    fs::remove_file(a).unwrap();
    fs::remove_file(b).unwrap();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn read_highs_lp_file1() {
    let mut h = quiet();
    let file = "read-highs-lp-file1.lp";
    assert_eq!(h.read_model(&crate::instance("rgn.mps")), kOk);
    assert_eq!(h.write_model(file), kOk);
    assert_eq!(h.read_model(file), kOk);
    fs::remove_file(file).unwrap();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_duplicate_variable() {
    let file = "lp-duplicate-variable.lp";
    fs::write(file,"Minimize\n obj: 2 x + y + z\nSubject To\nr0: 2 x + y - x + 0 z >= 2\nr1: y + x - y >= 1\nEnd\n").unwrap();
    assert_eq!(quiet().read_model(file), kWarning);
    fs::remove_file(file).unwrap();
}
#[test]
fn lp_file_format_corrupt_files() {
    let file = "lp-file-format-corrupt-files.lp";
    for input in [
        "min\n obj: x y\nst\n c: x + y >= 1\nend\n",
        "min\n obj: x + y\nst\n c: x + y >= 1 + 1\nend\n",
        "min\n obj: x + y\nst\n c: x y >= 1\nend\n",
        "min\n obj: 2 3 x\nst\n c: x >= 1\nend\n",
        "min\n obj: x 3\nst\n c: x >= 1\nend\n",
        "min\n obj: x [ x^2 ] / 2\nst\n c: x >= 1\nend\n",
        "min\n obj: x + [ x^2 y^2 ] / 2\nst\n c: x + y >= 1\nend\n",
        "min\n obj: x + [ x^2 2 x * y ] / 2\nst\n c: x + y >= 1\nend\n",
        "x + y\nmin\n obj: x + y\nst\n c: x + y >= 1\nend\n",
        "comment\nmin\nend",
    ] {
        fs::write(file, input).unwrap();
        assert_eq!(quiet().read_model(file), kError, "{input}");
    }
    for input in [
        "min\n obj: x + y\nst\n c: x + y >= 1\nend\n",
        "min\n obj: - x - 2 y + 3\nst\n c: x\n + y >= 1\nend\n",
        "min\n obj: 2 + 3 x\nst\n c: x >= 1\nend\n",
        "min\n obj: x + [ x^2 + 2 x * y + y^2 ] / 2\nst\n c: x + y >= 1\nend\n",
        "min\n obj: [ x^2 ] / 2 + x\nst\n c: x >= 1\n x + y >= 2\nend\n",
        "\\ comment\nmin\n obj: x + y\nst\n c: x >= 1\nend\n",
        "\\ comment",
    ] {
        fs::write(file, input).unwrap();
        assert_eq!(quiet().read_model(file), kOk, "{input}");
    }
    fs::remove_file(file).unwrap();
}

#[test]
fn efficient_add_row() {
    let mut h = quiet();
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    let mut lp = h.get_lp().clone();
    h.pass_model_arrays(
        lp.num_col_,
        0,
        0,
        0,
        0,
        0,
        0,
        0.,
        &lp.col_cost_,
        &lp.col_lower_,
        &lp.col_upper_,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        None,
    );
    let a = &mut lp.a_matrix_;
    a.ensure_rowwise();
    for i in 0..lp.num_row_ as usize {
        let start = a.start_[i];
        h.add_row(
            lp.row_lower_[i],
            lp.row_upper_[i],
            a.start_[i + 1] - start,
            &a.index_[start as usize..],
            &a.value_[start as usize..],
        );
    }
    assert_eq!(h.delete_rows_by_range(0, lp.num_row_ - 1), kOk);
    assert_eq!(h.get_lp().num_row_, 0);
    h.add_rows(
        lp.num_row_,
        &lp.row_lower_,
        &lp.row_upper_,
        a.start_[lp.num_row_ as usize],
        &a.start_,
        &a.index_,
        &a.value_,
    );
}

#[test]
fn matrix_hessian_image() {
    let mut h = quiet();
    h.set_option_value("write_matrix_image", true);
    h.set_option_value("write_hessian_image", true);
    assert_eq!(h.read_model(&crate::instance("primal1.mps")), kOk);
    assert_eq!(
        h.matrix_image(
            "matrix-hessian-image_matrix",
            "matrix-hessian-image_hessian"
        ),
        kOk
    );
    for name in [
        "matrix-hessian-image_matrix.pbm",
        "matrix-hessian-image_hessian.pbm",
        "LpMatrix.pbm",
        "Hessian.pbm",
    ] {
        let _ = fs::remove_file(name);
    }
}

fn write_semi(file: &str, kind: highs::lp_data::h_const::HighsVarType) {
    let mut model = HighsModel::default();
    let lp = &mut model.lp_;
    lp.num_col_ = 1;
    lp.col_cost_ = vec![1.];
    lp.col_lower_ = vec![3.];
    lp.col_upper_ = vec![5.];
    lp.integrality_ = vec![kind];
    lp.col_names_ = vec!["x".into()];
    let mut h = quiet();
    h.pass_model(model);
    h.write_model(file);
    let mut other = quiet();
    assert_eq!(other.read_model(file), kOk);
    assert_eq!(other.get_lp().col_lower_[0], 3.);
    assert_eq!(other.get_lp().col_upper_[0], 5.);
    assert_eq!(other.get_lp().integrality_[0], kind);
    fs::remove_file(file).unwrap();
}

#[test]
fn write_semicontinuous_variable() {
    write_semi("write-semicontinuous-variable.lp", kSemiContinuous);
}

#[test]
fn write_semiinteger_variable() {
    write_semi("write-semiinteger-variable.lp", kSemiInteger);
}

#[test]
fn issue_3457() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.col_cost_ = vec![1.];
    lp.col_lower_ = vec![2.];
    lp.col_upper_ = vec![2.];
    lp.col_names_ = vec!["x".into()];
    lp.integrality_ = vec![kInteger];
    let mut h = quiet();
    h.pass_model(lp);
    assert_eq!(h.write_model("issue-3457.lp"), kOk);
    fs::remove_file("issue-3457.lp").unwrap();
}

#[test]
fn issue_3649() {
    for (name, expected) in [
        ("gz", "gz"),
        (".gz", ""),
        ("..gz", ""),
        ("mps.gz", "mps"),
        ("a.mps.gz", "a"),
        ("a.mps", "a"),
    ] {
        assert_eq!(highs::io::filereader::extract_model_name(name), expected);
    }
}

#[test]
fn issue_3650() {
    let file = "issue-3650.mps";
    let mut h = quiet();
    h.set_option_value("log_dev_level", 1);
    for text in [
        "\n",
        "NAME\n",
        "OBJSENSE MX\n",
        "NAME\nOBJSENSE MX\n",
        "NAME\nOBJSENSE\n",
        "NAME\nOBJSENSE\n  MAX\n",
        "NAME\nROWS\n N  COST\n",
    ] {
        fs::write(file, text).unwrap();
        assert_eq!(h.read_model(file), kError);
    }
    for suffix in [
        "",
        "RHS\n",
        "BOUNDS\n",
        "RANGES\n",
        "QUADOBJ\n",
        "CSECTION CONE 1.0 QUAD\n",
        "SOS\n",
    ] {
        fs::write(file, format!("NAME\nROWS\n N  COST\nCOLUMNS\n{suffix}")).unwrap();
        assert_eq!(h.read_model(file), kError);
    }
    fs::write(file, "NAME\nROWS\n G  R1\nCOLUMNS\n C1 R1 -1.0\nENDATA\n").unwrap();
    assert_eq!(h.read_model(file), kOk);
    h.set_option_value("mps_parser_type_free", false);
    for (text, expected) in [
        (
            "NAME\nROWS\n G  R1\nCOLUMNS\n    C1        R1           -1.0\n",
            kError,
        ),
        (
            "NAME\nROWS\n G  R1\nCOLUMNS\n    C1        R1           -1.0\nENDATA\n",
            kOk,
        ),
        ("NAME\nROWS\n", kError),
        ("NAME\nROWS\nCOLUMNS\n", kError),
        ("NAME\nROWS\n \n\n G  R1\nCOLUMNS\n\n", kError),
    ] {
        fs::write(file, text).unwrap();
        assert_eq!(h.read_model(file), expected);
    }
    fs::remove_file(file).unwrap();
}

#[test]
fn issue_3657() {
    let file = "issue-3657.mps";
    fs::write(
        file,
        "NAME\nROWS\n N OBJ\n G R1\nCOLUMNS\n C1 R1 abc\nRHS\nENDATA\n",
    )
    .unwrap();
    assert_eq!(quiet().read_model(file), kError);
    fs::remove_file(file).unwrap();
}

#[test]
fn issue_3658() {
    let file = "issue-3658.mps";
    let mut h = quiet();
    for (body, expected) in [
        (" N OBJ L R0\n G R1\n G R2\nCOLUMNS\n C1 R1 1 R2 2", kError),
        (
            " N OBJECTIVE_ROW L R0\n G R1\n G R2\nCOLUMNS\n C1 R1 1 R2 2",
            kError,
        ),
        (" N OBJ\n G R1\n G R2\nCOLUMNS\n C1 R1 1 R2 2 R1 3", kError),
        (" N OBJ\n G R\n G S\nCOLUMNS\n C R 1 S 2", kOk),
        (" G R\n G S\nCOLUMNS\n C R 1 S 2", kOk),
    ] {
        fs::write(file, format!("NAME\nROWS\n{body}\nENDATA\n")).unwrap();
        assert_eq!(h.read_model(file), expected);
    }
    for (section, expected) in [
        ("RHS\n RHS1 OBJ 1 R 1 S 1", kError),
        ("RANGES\n RANGES1 R 1 S 1 R 2", kError),
        ("BOUNDS\n UP C 1 D 1", kError),
        ("QSECTION OBJ\n C C 1 D 1 D 2", kError),
        ("QSECTION OBJ\n C C 1 D 1 ", kOk),
    ] {
        fs::write(file,format!("NAME\nROWS\n N OBJ\n G R\n G S\nCOLUMNS\n C R 1 S 2\n D R 2 S 1\n{section}\nENDATA\n")).unwrap();
        assert_eq!(h.read_model(file), expected);
    }
    fs::remove_file(file).unwrap();
}

#[test]
fn issue_3659() {
    let file = "issue-3659.mps";
    fs::write(
        file,
        "NAME\nROWS\n N OBJ\n N FREE1\n G R1\nCOLUMNS\n C1 R1 1\nRHS\n RHS1 FREE1 5\nENDATA\n",
    )
    .unwrap();
    let mut h = quiet();
    assert_eq!(h.read_model(file), kOk);
    assert_eq!(h.get_lp().offset_, 0.);
    fs::remove_file(file).unwrap();
}

#[test]
fn issue_3627() {
    let file = "issue-3627.mps";
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1., 0., 1., 0.];
    lp.col_lower_ = vec![0., 0.25, 0., -INF];
    lp.col_upper_ = vec![10., 0.75, 10., INF];
    lp.row_lower_ = vec![1.];
    lp.row_upper_ = vec![INF];
    lp.a_matrix_.start_ = vec![0, 1, 1, 2, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1., 1.];
    lp.col_names_ = vec!["x".into(), "y".into(), "w".into(), "z".into()];
    lp.row_names_ = vec!["r0".into()];
    lp.integrality_ = vec![kInteger, kContinuous, kContinuous, kInteger];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp.clone()), kOk);
    assert_eq!(h.write_model(file), kOk);
    assert_eq!(h.read_model(file), kOk);
    assert_eq!(h.get_lp().integrality_, lp.integrality_);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 1.);
    fs::remove_file(file).unwrap();
}

#[test]
fn write_local_model() {
    let mut h = quiet();
    let mut model = HighsModel::default();
    let file = "writeLocalModel.mps";
    crate::special_lps::SpecialLps.distillation_lp(
        &mut model.lp_,
        &mut Default::default(),
        &mut 0.0,
    );
    model.lp_.model_name_.clear();
    model.lp_.col_lower_.clear();
    model.lp_.col_upper_.clear();
    assert_eq!(h.write_local_model(&mut model, file), kError);
    model.lp_.col_lower_ = vec![0.0; 2];
    assert_eq!(h.write_local_model(&mut model, file), kError);
    model.lp_.col_upper_ = vec![f64::INFINITY; 2];
    assert_eq!(h.write_local_model(&mut model, file), kOk);
    model.lp_.col_names_ = vec!["C0".into(), "C1".into()];
    model.lp_.row_names_ = vec!["R0".into(), "R1".into(), "R2".into()];
    assert_eq!(h.write_local_model(&mut model, file), kOk);
    for bad in [7, -1] {
        model.lp_.a_matrix_.start_[1] = bad;
        assert_eq!(h.write_local_model(&mut model, file), kError);
    }
    model.lp_.a_matrix_.start_[1] = 3;
    for index in [vec![0, -1, 2, 0, 1, 2], vec![0, 1, 3, 0, 1, 2]] {
        model.lp_.a_matrix_.index_ = index;
        assert_eq!(h.write_local_model(&mut model, file), kError);
    }
    std::fs::remove_file(file).unwrap();
}

#[test]
fn mps_warnings() {
    assert_eq!(
        quiet().read_model(&crate::instance("warnings.mps")),
        kWarning
    );
}

#[test]
fn mps_silly_names() {
    assert_eq!(quiet().read_model(&crate::instance("silly-names.mps")), kOk);
}

#[test]
fn filereader_lp_cannot_open_file() {
    assert_eq!(quiet().write_model("NONEXISTENT/FILEPATH/model.lp"), kError);
}

#[test]
fn filereader_mps_cannot_open_file() {
    assert_eq!(
        quiet().write_model("NONEXISTENT/FILEPATH/model.mps"),
        kError
    );
}

#[test]
fn word_is_finite_double() {
    use highs::util::highs_utils as u;
    for (status, words) in [
        (
            u::kDoubleStatusFinite,
            &[
                "3.142",
                "3.142e2",
                "3.142E2",
                " 3.142E2",
                "3.142E2 ",
                "-3.142E-2",
                "-3.142E-02",
                "-3.142E+02",
                "3.142d2",
                " 3.142d2",
                "3.142d2 ",
                "3.142D2",
            ][..],
        ),
        (
            u::kDoubleStatusIllegal,
            &[
                "3.142E2_1",
                "3.142d2_1",
                "3.142d2_a",
                "infty",
                "NaNaN",
                "abc",
            ],
        ),
        (u::kDoubleStatusInfinite, &["Inf", "Infinity"]),
        (u::kDoubleStatusNan, &["nan", "NaN"]),
    ] {
        for word in words {
            assert_eq!(u::word_is_finite_double(word, &mut 0.0), status, "{word}");
        }
    }
}
