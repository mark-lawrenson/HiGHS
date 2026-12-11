//! Port of `extern/metis/metis.h` and `extern/HighsMetis.h`: the interface to
//! the version of METIS bundled with HiGHS (nested dissection only).
use std::ffi::c_void;

/// Width of the integer type holding vertices and adjacency lists: HighsInt.
pub type idx_t = i32;
/// `REALTYPEWIDTH` is 32: METIS computes balance in single precision.
pub type real_t = f32;

pub const IDX_MAX: idx_t = i32::MAX;
pub const IDX_MIN: idx_t = i32::MIN;
pub const REAL_MAX: real_t = f32::MAX;

/// The maximum length of the options[] array
pub const METIS_NOPTIONS: usize = 13;

/// Callback used to stop the ordering early (e.g. for a time limit). It is
/// called with the user data pointer passed to Highs_METIS_NodeND and should
/// return nonzero to request termination.
pub type Highs_METIS_ShouldStop = fn(data: *mut c_void) -> i32;

// Return codes (rstatus_et)
pub const METIS_OK: i32 = 1;
pub const METIS_ERROR_INPUT: i32 = -2;
pub const METIS_ERROR_MEMORY: i32 = -3;
pub const METIS_ERROR: i32 = -4;
pub const METIS_ERROR_INTERRUPTED: i32 = -5;

// Options codes (moptions_et)
pub const METIS_OPTION_CTYPE: usize = 0;
pub const METIS_OPTION_IPTYPE: usize = 1;
pub const METIS_OPTION_RTYPE: usize = 2;
pub const METIS_OPTION_DBGLVL: usize = 3;
pub const METIS_OPTION_NITER: usize = 4;
pub const METIS_OPTION_SEED: usize = 5;
pub const METIS_OPTION_COMPRESS: usize = 6;
pub const METIS_OPTION_CCORDER: usize = 7;
pub const METIS_OPTION_PFACTOR: usize = 8;
pub const METIS_OPTION_NSEPS: usize = 9;
pub const METIS_OPTION_UFACTOR: usize = 10;
pub const METIS_OPTION_DROPEDGES: usize = 11;
pub const METIS_OPTION_NO2HOP: usize = 12;

// Operation type codes (moptype_et)
pub const METIS_OP_OMETIS: idx_t = 0;

// Coarsening schemes (mctype_et)
pub const METIS_CTYPE_RM: idx_t = 0;
pub const METIS_CTYPE_SHEM: idx_t = 1;

// Initial partitioning schemes (miptype_et)
pub const METIS_IPTYPE_EDGE: idx_t = 0;
pub const METIS_IPTYPE_NODE: idx_t = 1;

// Refinement schemes (mrtype_et)
pub const METIS_RTYPE_SEP2SIDED: idx_t = 0;
pub const METIS_RTYPE_SEP1SIDED: idx_t = 1;

// Debug levels (mdbglvl_et). Debug output is not ported: HiGHS sets dbglvl 0.
pub const METIS_DBG_INFO: idx_t = 1;
pub const METIS_DBG_COARSEN: idx_t = 2;
pub const METIS_DBG_REFINE: idx_t = 4;
pub const METIS_DBG_IPART: idx_t = 8;
pub const METIS_DBG_MOVEINFO: idx_t = 16;
pub const METIS_DBG_SEPINFO: idx_t = 32;

pub use super::libmetis::auxapi::Highs_METIS_SetDefaultOptions;
// Highs_METIS_NodeND is re-exported once ometis.rs is ported.
