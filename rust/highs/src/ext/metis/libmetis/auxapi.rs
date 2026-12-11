//! Port of `extern/metis/libmetis/auxapi.c`.
use crate::ext::metis::metis::{METIS_NOPTIONS, METIS_OK, idx_t};

/// This function initializes the options array to the default -1 values
pub fn Highs_METIS_SetDefaultOptions(options: &mut [idx_t]) -> i32 {
    options[..METIS_NOPTIONS].fill(-1);
    METIS_OK
}
