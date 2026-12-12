//! Port of `highs/qpsolver/gradient.hpp`.
use super::{instance::Instance, qpvector::QpVector};
pub struct Gradient {
    pub value: QpVector,
    pub updates: i32,
}
impl Gradient {
    pub fn recompute(inst: &Instance, x: &QpVector) -> Self {
        let mut value = inst.q.vec_mat_new(x);
        value.add_assign(&inst.c);
        Self { value, updates: 0 }
    }
    pub fn update(&mut self, qp: &QpVector, alpha: f64) {
        self.value.saxpy(alpha, qp);
        self.updates += 1;
    }
}
