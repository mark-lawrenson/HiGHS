//! Port of `extern/amd/amd_defaults.c`.
use super::amd::*;

/// Sets the default control settings
pub fn Highs_amd_defaults(Control: &mut [f64]) {
    for i in 0..AMD_CONTROL {
        Control[i] = 0.0;
    }
    Control[AMD_DENSE] = AMD_DEFAULT_DENSE;
    Control[AMD_AGGRESSIVE] = AMD_DEFAULT_AGGRESSIVE;
}
