//! Port of `highs/ipm/hipo/auxiliary/IntConfig.h`.
use crate::util::highs_int::HighsInt;

// Generic integer type from HiGHS
pub type Int = HighsInt;

// Integer type for factorisation
pub type Int64 = i64;

// The matrix (AS or NE) is formed using Int, so it must have fewer than
// kHighsIInf nonzero entries.
//
// The factorisation uses a combination of Int and Int64. Int64 is used only
// where needed, i.e. when dealing with nonzeros of the factor or when checking
// overflows.
// BLAS is 32-bit, so the vectors used by BLAS must be addressable with 32-bit
// integers.
