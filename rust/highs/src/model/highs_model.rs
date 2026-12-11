//! Port of `highs/model/HighsModel.h`, `highs/model/HighsModel.cpp`.

use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_hessian::HighsHessian;

#[derive(Clone, Debug, Default)]
pub struct HighsModel {
    pub lp_: HighsLp,
    pub hessian_: HighsHessian,
}

/// `passModel(HighsLp)` is `passModel(HighsModel)` with an empty Hessian.
impl From<HighsLp> for HighsModel {
    fn from(lp: HighsLp) -> Self {
        HighsModel { lp_: lp, hessian_: HighsHessian::default() }
    }
}

impl PartialEq for HighsModel {
    fn eq(&self, model: &HighsModel) -> bool {
        self.lp_ == model.lp_ && self.hessian_ == model.hessian_
    }
}

impl HighsModel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn equal_but_for_names(&self, model: &HighsModel) -> bool {
        todo!()
    }
    pub fn is_qp(&self) -> bool {
        self.hessian_.dim_ != 0 || self.hessian_.is_oracle()
    }
    pub fn is_mip(&self) -> bool {
        self.lp_.is_mip()
    }
    pub fn is_empty(&self) -> bool {
        self.lp_.num_col_ == 0 && self.lp_.num_row_ == 0
    }
    pub fn needs_mods(&self, infinite_cost: f64) -> bool {
        self.lp_.needs_mods(infinite_cost)
    }
    pub fn has_mods(&self) -> bool {
        self.lp_.has_mods()
    }
    pub fn lp_hessian_dimensions_compatible(&self, log_options: &HighsLogOptions) -> HighsStatus {
        todo!()
    }
    pub fn assess(&mut self, options: &HighsOptions) -> HighsStatus {
        todo!()
    }
    pub fn clear(&mut self) {
        self.lp_.clear();
        self.hessian_.clear();
    }
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        todo!()
    }
    pub fn objective_gradient(&self, solution: &[f64], gradient: &mut Vec<f64>) {
        todo!()
    }
    pub fn flip_objective_and_sense(&mut self) {
        todo!()
    }
}
