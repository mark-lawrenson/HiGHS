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
        if !self.hessian_.is_empty() && self.lp_.num_col_ < self.hessian_.dim() {
            crate::io::highs_io::highs_log_user(
                log_options,
                crate::lp_data::h_const::HighsLogType::kError,
                &format!(
                    "HighsModel: LP column dimension = {} is less than Hessian dimension = {}\n",
                    self.lp_.num_col_,
                    self.hessian_.dim()
                ),
            );
            return HighsStatus::kError;
        }
        HighsStatus::kOk
    }
    pub fn assess(&mut self, options: &HighsOptions) -> HighsStatus {
        let lp_status = self.lp_.assess(options);
        let hessian_status = self.hessian_.assess(options, None);
        if lp_status == HighsStatus::kError
            || hessian_status == HighsStatus::kError
            || self.lp_hessian_dimensions_compatible(&options.log_options) == HighsStatus::kError
        {
            return HighsStatus::kError;
        }
        if lp_status == HighsStatus::kWarning || hessian_status == HighsStatus::kWarning {
            return HighsStatus::kWarning;
        }
        HighsStatus::kOk
    }
    pub fn clear(&mut self) {
        self.lp_.clear();
        self.hessian_.clear();
    }
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        self.hessian_.objective_value(solution) + self.lp_.objective_value(solution)
    }
    pub fn objective_gradient(&self, solution: &[f64], gradient: &mut Vec<f64>) {
        if self.is_qp() {
            self.hessian_.product(solution, gradient);
        } else {
            gradient.clear();
            gradient.resize(self.lp_.num_col_ as usize, 0.0);
        }
        for i_col in 0..self.lp_.num_col_ as usize {
            gradient[i_col] += self.lp_.col_cost_[i_col];
        }
    }
    pub fn flip_objective_and_sense(&mut self) {
        self.lp_.flip_objective_and_sense();
        self.hessian_.negate();
    }
}
