//! Port of `highs/presolve/HPresolve.cpp`, `highs/presolve/HPresolve.h`.
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Result {
    kOk,
    kPrimalInfeasible,
    kDualInfeasible,
    kStopped,
    kOutOfMemory,
    kException,
}

#[derive(Default)]
pub struct HPresolve {
    pub presolve_status_: HighsPresolveStatus,
}

impl HPresolve {
    pub fn set_input(
        &mut self,
        model: &mut HighsLp,
        options: &HighsOptions,
        presolve_reduction_limit: HighsInt,
        timer: Option<&mut HighsTimer>,
    ) {
        todo!()
    }
    pub fn set_input_mip(
        &mut self,
        mipsolver: &mut HighsMipSolver,
        presolve_reduction_limit: HighsInt,
    ) {
        todo!()
    }
    pub fn model(&self) -> &HighsLp {
        todo!()
    }
    pub fn ok_setup_presolve_data_structures(&mut self) -> bool {
        todo!()
    }
    pub fn add_row_to_matrix(
        &mut self,
        stack: &mut HighsPostsolveStack,
        lower: f64,
        upper: f64,
        indices: &[HighsInt],
        values: &[f64],
    ) -> bool {
        todo!()
    }
    pub fn add_rows_to_matrix(
        &mut self,
        stack: &mut HighsPostsolveStack,
        lower: &[f64],
        upper: &[f64],
        indices: &[Vec<HighsInt>],
        values: &[Vec<f64>],
    ) -> bool {
        todo!()
    }
    pub fn shrink_problem(&mut self, stack: &mut HighsPostsolveStack) {
        todo!()
    }
    pub fn run(&mut self, postsolve_stack: &mut HighsPostsolveStack) -> HighsModelStatus {
        todo!()
    }
    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        self.presolve_status_
    }
    pub fn failed(&self) -> bool {
        matches!(
            self.presolve_status_,
            HighsPresolveStatus::kOutOfMemory
                | HighsPresolveStatus::kException
                | HighsPresolveStatus::kMatrixValueError
        )
    }
    pub fn normalise_clique_rows(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        todo!()
    }
    pub fn presolve_test_substitute(
        &mut self,
        stack: &mut HighsPostsolveStack,
        substcol: HighsInt,
        staycol: HighsInt,
        scale: f64,
        offset: f64,
    ) {
        todo!()
    }
    pub fn presolve_test_transform_column(
        &mut self,
        stack: &mut HighsPostsolveStack,
        col: HighsInt,
        scale: f64,
        constant: f64,
    ) {
        todo!()
    }
}
