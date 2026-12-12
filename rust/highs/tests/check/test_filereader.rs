//! Port of `check/TestFilereader.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::highs_status::HighsStatus::*;
use highs::model::highs_model::HighsModel;

fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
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
