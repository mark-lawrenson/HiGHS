//! Port of `highs/qpsolver/instance.hpp`.
use crate::util::highs_int::HighsInt;
use super::{matrix::Matrix, qpvector::QpVector};
use crate::lp_data::{highs_lp::HighsLp, highs_options::HighsOptions};

pub struct Instance<'a> {
    pub lp: &'a HighsLp,
    pub options: &'a HighsOptions,
    pub a: Matrix,
    pub q: Matrix,
    pub c: QpVector,
}
impl Instance<'_> {
    pub fn objval(&self, x: &QpVector) -> f64 {
        self.c.dot(x) + 0.5 * self.q.vec_mat_new(x).dot(x) + self.lp.offset_
    }
    pub fn is_equality(&self, i: HighsInt) -> bool {
        let lp = self.lp;
        if i < lp.num_row_ {
            lp.row_lower_[i as usize] == lp.row_upper_[i as usize]
        } else {
            let j = (i - lp.num_row_) as usize;
            lp.col_lower_[j] == lp.col_upper_[j]
        }
    }
}
