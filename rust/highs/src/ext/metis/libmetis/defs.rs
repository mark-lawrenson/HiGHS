//! Port of `extern/metis/libmetis/defs.h`.
use crate::ext::metis::metis::idx_t;

pub const HTLENGTH: idx_t = (1 << 13) - 1;
pub const INIT_MAXNAD: idx_t = 200;
pub const UNMATCHED: idx_t = -1;
pub const LARGENIPARTS: idx_t = 7;
pub const SMALLNIPARTS: idx_t = 5;
pub const COARSEN_FRACTION: f64 = 0.85;
pub const COMPRESSION_FRACTION: f64 = 0.85;
pub const MMDSWITCH: idx_t = 120;
pub const OMETIS_DEFAULT_UFACTOR: idx_t = 200;
