//! Port of `highs/qpsolver/a_asm.cpp`, `highs/qpsolver/a_asm.hpp`.
use super::{qpconst::BasisStatus, qpvector::QpVector};

pub struct QpHotstartInformation {
    pub primal: QpVector,
    pub rowact: QpVector,
    pub active: Vec<i32>,
    pub inactive: Vec<i32>,
    pub status: Vec<BasisStatus>,
}
impl QpHotstartInformation {
    pub fn new(n: i32, m: i32) -> Self {
        Self {
            primal: QpVector::new(n),
            rowact: QpVector::new(m),
            active: Vec::new(),
            inactive: Vec::new(),
            status: Vec::new(),
        }
    }
}
