//! Port of `highs/qpsolver/a_asm.cpp`, `highs/qpsolver/a_asm.hpp`.
use crate::util::highs_int::HighsInt;
use super::{qpconst::BasisStatus, qpvector::QpVector};

pub struct QpHotstartInformation {
    pub primal: QpVector,
    pub rowact: QpVector,
    pub active: Vec<HighsInt>,
    pub inactive: Vec<HighsInt>,
    pub status: Vec<BasisStatus>,
}
impl QpHotstartInformation {
    pub fn new(n: HighsInt, m: HighsInt) -> Self {
        Self {
            primal: QpVector::new(n),
            rowact: QpVector::new(m),
            active: Vec::new(),
            inactive: Vec::new(),
            status: Vec::new(),
        }
    }
}
