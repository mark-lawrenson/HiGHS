//! Port of `highs/util/HighsIntegers.h`.

use crate::util::highs_int::HighsInt;

/// `HighsIntegers`: static helpers on integral values. Signatures added by
/// mip-cuts (HighsCutGeneration, HighsTransformedLp); util ports the bodies.
pub struct HighsIntegers;

impl HighsIntegers {
    pub fn nearest_integer(x: f64) -> i64 {
        todo!()
    }

    pub fn is_integral(x: f64, eps: f64) -> bool {
        todo!()
    }

    /// Both C++ overloads: `integralScale(const double*, HighsInt, ...)` and
    /// `integralScale(const std::vector<double>&, ...)`.
    pub fn integral_scale(vals: &[f64], deltadown: f64, deltaup: f64) -> f64 {
        todo!()
    }
}
