//! Port of `highs/lp_data/HighsModelUtils.cpp`, `highs/lp_data/HighsModelUtils.h`.

use crate::lp_data::h_const::HighsBasisStatus;
use crate::lp_data::h_struct::StatusString;

pub fn util_basis_status_to_string(basis_status: HighsBasisStatus) -> StatusString {
    let (full, s2) = match basis_status {
        HighsBasisStatus::kLower => ("At lower/fixed bound", "LO"),
        HighsBasisStatus::kBasic => ("Basic", "BS"),
        HighsBasisStatus::kUpper => ("At upper bound", "UP"),
        HighsBasisStatus::kZero => ("Free at zero", "ZE"),
        HighsBasisStatus::kNonbasic => ("Nonbasic", "NB"),
    };
    StatusString { full_: full.to_string(), s2_: s2.to_string() }
}
