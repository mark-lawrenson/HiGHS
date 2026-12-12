//! Port of `check/TestInfo.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::{h_const::HighsInfoType::*, highs_status::HighsStatus::*};

#[test]
fn info_md() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.write_info("HighsInfo.md"), kOk);
    std::fs::remove_file("HighsInfo.md").unwrap();
}

#[test]
fn highs_info() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    assert_eq!(h.write_info(""), kWarning);
    assert_eq!(h.set_option_value("solver", "ipm"), kOk);
    let mut kind = kInt;
    for (bad, good, expected) in [
        ("objective_value", "objective_function_value", kDouble),
        ("iteration_count", "simplex_iteration_count", kInt),
        ("mip_count", "mip_node_count", kInt64),
    ] {
        assert_eq!(h.get_info_type(bad, &mut kind), kError);
        assert_eq!(h.get_info_type(good, &mut kind), kOk);
        assert_eq!(kind, expected);
    }
    let mut obj = 0.0;
    assert_eq!(
        h.get_info_value("objective_function_value", &mut obj),
        kWarning
    );
    assert_eq!(h.run(), kOk);
    assert_eq!(h.write_info("highs-info.info"), kOk);
    assert_eq!(h.get_info_value("objective_value", &mut obj), kError);
    assert_eq!(h.get_info_value("objective_function_value", &mut obj), kOk);
    let mut iterations = 0;
    assert_eq!(h.get_info_value("iteration_count", &mut iterations), kError);
    assert_eq!(
        h.get_info_value("simplex_iteration_count", &mut iterations),
        kOk
    );
    std::fs::remove_file("highs-info.info").unwrap();
    Highs::reset_thread_scheduler(true);
}
