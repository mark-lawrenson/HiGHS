//! Port of `extern/amd/amd.h`: the interface to AMD (SuiteSparse 3.3.4) as
//! bundled with HiGHS.

/// `amd_int` is HighsInt.
pub type amd_int = crate::util::highs_int::HighsInt;
pub type amd_uint = crate::util::highs_int::HighsUInt;
pub const amd_int_max: amd_int = amd_int::MAX;

/// Callback used to stop the ordering early; nonzero requests termination.
pub type Highs_amd_ShouldStop = std::sync::Arc<dyn Fn() -> i32 + Send + Sync>;

pub const AMD_CONTROL: usize = 5;
pub const AMD_INFO: usize = 20;

// contents of Control
pub const AMD_DENSE: usize = 0;
pub const AMD_AGGRESSIVE: usize = 1;

// default Control settings
pub const AMD_DEFAULT_DENSE: f64 = 10.0;
pub const AMD_DEFAULT_AGGRESSIVE: f64 = 1.0;

// contents of Info
pub const AMD_STATUS: usize = 0;
pub const AMD_N: usize = 1;
pub const AMD_NZ: usize = 2;
pub const AMD_SYMMETRY: usize = 3;
pub const AMD_NZDIAG: usize = 4;
pub const AMD_NZ_A_PLUS_AT: usize = 5;
pub const AMD_NDENSE: usize = 6;
pub const AMD_MEMORY: usize = 7;
pub const AMD_NCMPA: usize = 8;
pub const AMD_LNZ: usize = 9;
pub const AMD_NDIV: usize = 10;
pub const AMD_NMULTSUBS_LDL: usize = 11;
pub const AMD_NMULTSUBS_LU: usize = 12;
pub const AMD_DMAX: usize = 13;

// return values of AMD
pub const AMD_OK: i32 = 0;
pub const AMD_OUT_OF_MEMORY: i32 = -1;
pub const AMD_INVALID: i32 = -2;
pub const AMD_INTERRUPTED: i32 = -3;
pub const AMD_OK_BUT_JUMBLED: i32 = 1;

pub use super::amd_defaults::Highs_amd_defaults;
pub use super::amd_order::Highs_amd_order;
