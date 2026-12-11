//! Port of `highs/simplex/HSimplexNlaDebug.cpp`.
use crate::lp_data::h_const::HighsDebugStatus;
use crate::simplex::h_simplex_nla::HSimplexNla;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;

impl HSimplexNla {
    pub fn debug_check_data(&self, message: &str) -> HighsDebugStatus {
        todo!()
    }
    /// alt_debug_level: -1 for the options' level
    pub fn debug_check_invert(&self, message: &str, alt_debug_level: HighsInt) -> HighsDebugStatus {
        todo!()
    }
    pub fn debug_invert_residual_error(&self, transposed: bool, solution: &HVector, residual: &mut HVector) -> f64 {
        todo!()
    }
    pub fn debug_report_invert_solution_error(
        &self,
        transposed: bool,
        true_solution: &HVector,
        solution: &HVector,
        residual: &mut HVector,
        force: bool,
    ) -> HighsDebugStatus {
        todo!()
    }
    /// The C++ overload of debugReportInvertSolutionError from norms
    pub fn debug_report_invert_solution_error_norms(
        &self,
        source: &str,
        transposed: bool,
        solve_error_norm: f64,
        residual_error_norm: f64,
        force: bool,
    ) -> HighsDebugStatus {
        todo!()
    }
}
