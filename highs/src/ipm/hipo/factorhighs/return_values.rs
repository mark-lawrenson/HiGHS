//! Port of `highs/ipm/hipo/factorhighs/ReturnValues.h`.
use crate::ipm::hipo::auxiliary::int_config::Int;

pub const kRetOk: Int = 0;
pub const kRetInvalidInput: Int = 1;
pub const kRetOutOfMemory: Int = 2;
pub const kRetInvalidPivot: Int = 3;
pub const kRetOrderingError: Int = 4;
pub const kRetIntOverflow: Int = 5;
pub const kRetInvalidPointer: Int = 6;
pub const kRetGeneric: Int = 7;
