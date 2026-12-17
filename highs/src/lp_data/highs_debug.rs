//! Port of `highs/lp_data/HighsDebug.cpp`, `highs/lp_data/HighsDebug.h`.

use crate::lp_data::h_const::HighsDebugStatus;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

/// `debugDebugToHighsStatus`
pub fn debug_debug_to_highs_status(debug_status: HighsDebugStatus) -> HighsStatus {
    match debug_status {
        HighsDebugStatus::kNotChecked | HighsDebugStatus::kOk | HighsDebugStatus::kSmallError => HighsStatus::kOk,
        HighsDebugStatus::kWarning | HighsDebugStatus::kLargeError => HighsStatus::kWarning,
        HighsDebugStatus::kError | HighsDebugStatus::kExcessiveError | HighsDebugStatus::kLogicalError => {
            HighsStatus::kError
        }
    }
}

/// `debugWorseStatus`
pub fn debug_worse_status(status0: HighsDebugStatus, status1: HighsDebugStatus) -> HighsDebugStatus {
    if (status1 as HighsInt) > (status0 as HighsInt) {
        status1
    } else {
        status0
    }
}

/// `debugVectorRightSize` (both overloads)
pub fn debug_vector_right_size<T>(v: &[T], right_size: HighsInt) -> bool {
    let is_right_size = v.len() as HighsInt == right_size;
    debug_assert!(is_right_size);
    is_right_size
}
