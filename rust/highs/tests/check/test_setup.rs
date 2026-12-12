//! Port of `check/TestSetup.cpp`.
use highs::lp_data::highs_status::{HighsStatus::*, highs_status_to_string};

#[test]
fn correct_print_status() {
    assert_eq!(highs_status_to_string(kOk), "OK");
    assert_eq!(highs_status_to_string(kWarning), "Warning");
    assert_eq!(highs_status_to_string(kError), "Error");
}
