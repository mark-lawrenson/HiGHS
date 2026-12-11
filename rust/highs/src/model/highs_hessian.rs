//! Port of `highs/model/HighsHessian.h`, `highs/model/HighsHessian.cpp`.
//!
//! HighsHessian.cpp also defines the methods of `HessianOracle` (HStruct.h).

use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::HessianOracle;
use crate::util::highs_int::HighsInt;

impl HessianOracle {
    pub fn has_product_call(&self) -> bool {
        debug_assert!(self.call_.is_some());
        let Some(call) = &self.call_ else { return false };
        // A Hessian oracle is valid if it has product call
        let mut num_nz: HighsInt = 0;
        let mut index: HighsInt = 0;
        let mut value: f64 = 0.0;
        let pv = &mut value as *mut f64;
        call(kHessianOracleCallTypeProduct, &mut num_nz, &mut index, pv, std::ptr::null_mut(), std::ptr::null_mut(), pv, self.data_) == 0
    }
}
