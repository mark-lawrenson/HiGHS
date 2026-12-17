//! Port of `check/TestNames.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::{highs_lp::HighsLp, highs_status::HighsStatus::*};
use highs::util::highs_int::HighsInt;

#[test]
fn highs_names() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&crate::instance("avgas.mps"));
    let (nc, nr) = (h.get_lp().num_col_, h.get_lp().num_row_);
    let mut name = String::new();
    let mut index = -1;
    for col in 0..nc {
        assert_eq!(h.get_col_name(col, &mut name), kOk);
        h.get_col_by_name(&name, &mut index);
        assert_eq!(index, col);
    }
    for row in 0..nr {
        assert_eq!(h.get_row_name(row, &mut name), kOk);
        h.get_row_by_name(&name, &mut index);
        assert_eq!(index, row);
    }
    assert_eq!(h.pass_col_name(-1, "FRED"), kError);
    assert_eq!(h.pass_col_name(nc, "FRED"), kError);
    assert_eq!(h.pass_col_name(0, ""), kError);
    for col in 0..nc {
        assert_eq!(h.pass_col_name(col, &format!("avgas_col_{col}")), kOk);
    }
    assert_eq!(h.pass_row_name(-1, "FRED"), kError);
    assert_eq!(h.pass_row_name(nr, "FRED"), kError);
    assert_eq!(h.pass_row_name(0, ""), kError);
    for row in 0..nr {
        assert_eq!(h.pass_row_name(row, &format!("avgas_row_{row}")), kOk);
    }
    h.run();
    assert_eq!(h.write_model(""), kOk);
    let (col0, row0) = ("avgas_col_0", "avgas_row_0");
    assert_eq!(h.get_col_by_name(col0, &mut index), kOk);
    assert_eq!(index, 0);
    assert_eq!(h.get_row_by_name(row0, &mut index), kOk);
    assert_eq!(index, 0);
    assert_eq!(h.get_col_name(0, &mut name), kOk);
    assert_eq!(name, col0);
    index = nc / 2;
    assert_eq!(h.get_col_name(index, &mut name), kOk);
    assert_eq!(h.pass_col_name(index, col0), kWarning);
    assert_eq!(h.get_col_by_name(&name, &mut index), kError);
    assert_eq!(h.get_col_by_name(col0, &mut index), kError);
    assert_eq!(h.write_model(""), kWarning);
    assert_eq!(h.pass_col_name(index, &name), kOk);
    assert_eq!(h.write_model(""), kOk);
    assert_eq!(h.get_row_name(0, &mut name), kOk);
    assert_eq!(name, row0);
    assert_eq!(h.pass_row_name(nr / 2, row0), kWarning);
    assert_eq!(h.write_model(""), kWarning);
    let mut lp = h.get_lp().clone();
    lp.col_names_.clear();
    lp.row_names_.clear();
    h.pass_model(lp);
    assert_eq!(h.write_solution("highs-names.sol", 1), kWarning);
    let _ = std::fs::remove_file("highs-names.sol");
}

#[test]
fn highs_model_name() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.get_lp().model_name_, "");
    h.pass_model_name("new_name");
    assert_eq!(h.get_lp().model_name_, "new_name");
}

fn one_row(cost: Vec<f64>) -> HighsLp {
    let dim = cost.len();
    let mut lp = HighsLp::default();
    lp.num_col_ = dim as HighsInt;
    lp.num_row_ = 1;
    lp.col_cost_ = cost;
    lp.col_lower_ = vec![0.0; dim];
    lp.col_upper_ = vec![1.0; dim];
    lp.row_lower_ = vec![f64::NEG_INFINITY];
    lp.row_upper_ = vec![5.0];
    lp.a_matrix_.start_ = (0..=dim as HighsInt).collect();
    lp.a_matrix_.index_ = vec![0; dim];
    lp.a_matrix_.value_ = vec![1.0; dim];
    lp
}

#[test]
fn highs_illegal_col_row_name() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    let mut lp = one_row(vec![1.0, 2.0]);
    let files = [
        "highs-illegal-col-row-name.mps",
        "highs-illegal-col-row-name.lp",
    ];
    for (a, b, r) in [
        ("Col 0", "Col^1", "Row 0"),
        ("", "Col^1", "Row 0"),
        ("Col 0", "Col_0", "Row^0"),
    ] {
        lp.col_names_ = vec![a.into(), b.into()];
        lp.row_names_ = vec![r.into()];
        assert_ne!(h.pass_model(lp.clone()), kError);
        for file in files {
            assert_eq!(h.write_model(file), kWarning);
        }
    }
    for file in files {
        assert_eq!(h.read_model(file), kOk);
    }
    for file in files {
        std::fs::remove_file(file).unwrap();
    }
}

#[test]
fn test_3316() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(
        h.pass_model(one_row((0..10).map(|i| (-i) as f64).collect())),
        kOk
    );
    for (col, name, status) in [
        (0, "C3", kOk),
        (1, "C1", kOk),
        (2, "C3", kWarning),
        (2, "C2", kOk),
        (3, "C3", kWarning),
        (0, "C0", kOk),
    ] {
        assert_eq!(h.pass_col_name(col, name), status);
    }
    let mut col = -1;
    for i in 0..4 {
        assert_eq!(h.get_col_by_name(&format!("C{i}"), &mut col), kOk);
        assert_eq!(col, i);
    }
    assert_eq!(h.get_col_by_name("", &mut col), kError);
}
