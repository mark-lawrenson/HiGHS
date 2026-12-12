//! Port of `check/TestLogging.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::highs_status::HighsStatus::kOk;

#[test]
fn logging() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.read_model(&crate::instance("avgas.mps")), kOk);
    h.set_option_value("log_file", "logging.log");
    assert_eq!(h.run(), kOk);
    h.set_option_value("log_file", "");
    h.set_option_value("log_to_console", false);
    h.run();
    h.set_option_value("log_to_console", true);
    h.run();
    let _ = std::fs::remove_file("logging.log");
    Highs::reset_thread_scheduler(true);
}

#[test]
fn no_logging() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    assert_eq!(h.run(), kOk);
    Highs::reset_thread_scheduler(true);
}
