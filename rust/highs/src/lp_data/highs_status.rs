//! Port of `highs/lp_data/HighsStatus.h`, `highs/lp_data/HighsStatus.cpp`.

use crate::io::highs_io::{HighsLogOptions, highs_log_dev};
use crate::lp_data::h_const::HighsLogType;

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsStatus {
    kError = -1,
    #[default]
    kOk = 0,
    kWarning = 1,
}

/// Return a string representation of HighsStatus.
pub fn highs_status_to_string(status: HighsStatus) -> String {
    match status {
        HighsStatus::kOk => "OK".to_string(),
        HighsStatus::kWarning => "Warning".to_string(),
        HighsStatus::kError => "Error".to_string(),
    }
}

/// Return the maximum of two HighsStatus and possibly report on call_status not
/// being HighsStatus::kOk
pub fn interpret_call_status(
    log_options: &HighsLogOptions,
    call_status: HighsStatus,
    from_return_status: HighsStatus,
    message: &str,
) -> HighsStatus {
    let to_return_status = worse_status(call_status, from_return_status);
    if call_status != HighsStatus::kOk {
        highs_log_dev(
            log_options,
            HighsLogType::kWarning,
            &format!("{} return of HighsStatus::{}\n", message, highs_status_to_string(call_status)),
        );
    }
    to_return_status
}

/// Return the maximum of two HighsStatus
pub fn worse_status(status0: HighsStatus, status1: HighsStatus) -> HighsStatus {
    if status0 == HighsStatus::kError || status1 == HighsStatus::kError {
        HighsStatus::kError
    } else if status0 == HighsStatus::kWarning || status1 == HighsStatus::kWarning {
        HighsStatus::kWarning
    } else {
        HighsStatus::kOk
    }
}
