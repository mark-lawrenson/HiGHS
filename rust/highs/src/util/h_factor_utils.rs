//! Port of `highs/util/HFactorUtils.cpp`.
use crate::util::h_factor::HFactor;
use crate::util::h_factor_const::*;
use crate::util::highs_int::HighsInt;

impl HFactor {
    pub fn invalid_a_matrix_action(&mut self) {
        self.a_matrix_valid = false;
        self.refactor_info_.clear();
    }

    pub fn report_lu(&self, l_u_or_both: HighsInt, full: bool) {
        if !(kReportLuJustL..=kReportLuBoth).contains(&l_u_or_both) {
            return;
        }
        todo!("reportLu only prints")
    }

    pub fn report_int_vector(&self, name: &str, entry: &[HighsInt]) {
        todo!("reportIntVector only prints")
    }

    pub fn report_double_vector(&self, name: &str, entry: &[f64]) {
        todo!("reportDoubleVector only prints")
    }

    pub fn report_asm(&self) {
        todo!("reportAsm only prints")
    }
}
