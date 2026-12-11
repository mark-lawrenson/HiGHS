//! Port of `highs/ipm/ipx/linear_operator.cc`, `highs/ipm/ipx/linear_operator.h`.

/// `LinearOperator`: implementors define `_apply`; `apply` is the C++ base
/// class's non-virtual `Apply`.
pub trait LinearOperator {
    /// Compute lhs = C * rhs and, if given, rhs_dot_lhs = rhs' * lhs.
    fn apply(&mut self, rhs: &[f64], lhs: &mut [f64], rhs_dot_lhs: Option<&mut f64>) {
        self._apply(rhs, lhs, rhs_dot_lhs);
    }
    fn _apply(&mut self, rhs: &[f64], lhs: &mut [f64], rhs_dot_lhs: Option<&mut f64>);
}
