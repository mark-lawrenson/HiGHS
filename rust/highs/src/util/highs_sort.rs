//! Port of `highs/util/HighsSort.cpp`, `highs/util/HighsSort.h`.

use crate::lp_data::h_const::{kHighsIInf, kHighsInf, kHighsTiny};
use crate::util::highs_int::HighsInt;

/// `increasingSetOk(const vector<HighsInt>&, lower, upper, strict)`
pub fn increasing_set_ok(set: &[HighsInt], set_entry_lower: HighsInt, set_entry_upper: HighsInt, strict: bool) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: HighsInt = if check_bounds {
        if strict { set_entry_lower - 1 } else { set_entry_lower }
    } else {
        -kHighsIInf
    };
    for &entry in set {
        if strict {
            if entry <= previous_entry {
                return false;
            }
        } else if entry < previous_entry {
            return false;
        }
        if check_bounds && entry > set_entry_upper {
            return false;
        }
        previous_entry = entry;
    }
    true
}

/// `increasingSetOk(const vector<double>&, lower, upper, strict)`
pub fn increasing_set_ok_f64(set: &[f64], set_entry_lower: f64, set_entry_upper: f64, strict: bool) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: f64 = if check_bounds {
        if strict {
            if set_entry_lower < 0.0 {
                (1.0 + kHighsTiny) * set_entry_lower
            } else if set_entry_lower > 0.0 {
                (1.0 - kHighsTiny) * set_entry_lower
            } else {
                -kHighsTiny
            }
        } else {
            set_entry_lower
        }
    } else {
        -kHighsInf
    };
    for &entry in set {
        if strict {
            if entry <= previous_entry {
                return false;
            }
        } else if entry < previous_entry {
            return false;
        }
        if check_bounds && entry > set_entry_upper {
            return false;
        }
        previous_entry = entry;
    }
    true
}
