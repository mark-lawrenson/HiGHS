//! Port of `highs/lp_data/HighsLpUtils.cpp`, `highs/lp_data/HighsLpUtils.h`.

// Signature added by mip-core for TestMipSolver; api-checks owns this file
// and writes the body. The two C++ overloads (HighsVarType and HighsInt)
// take one generic argument.
pub trait HighsVarTypeArg {
    fn var_type_as_highs_int(self) -> crate::util::highs_int::HighsInt;
}

impl HighsVarTypeArg for crate::lp_data::h_const::HighsVarType {
    fn var_type_as_highs_int(self) -> crate::util::highs_int::HighsInt {
        self as crate::util::highs_int::HighsInt
    }
}

impl HighsVarTypeArg for crate::util::highs_int::HighsInt {
    fn var_type_as_highs_int(self) -> crate::util::highs_int::HighsInt {
        self
    }
}

/// `highsVarTypeToString(HighsVarType)` and `highsVarTypeToString(HighsInt)`.
pub fn highs_var_type_to_string(type_: impl HighsVarTypeArg) -> String {
    todo!("highsVarTypeToString")
}
