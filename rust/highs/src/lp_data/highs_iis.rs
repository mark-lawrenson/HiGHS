//! Port of `highs/lp_data/HighsIis.cpp`, `highs/lp_data/HighsIis.h`.

use super::{
    h_const::*, h_struct::HighsBasis, highs_callback::HighsCallback, highs_lp::HighsLp,
    highs_options::HighsOptions, highs_status::HighsStatus,
};
use crate::model::highs_model::HighsModel;
pub const kIisDevReport: bool = false;
pub type IisBoundStatus = i32;
pub const kIisBoundStatusDropped: i32 = -1;
pub const kIisBoundStatusNull: i32 = 0;
pub const kIisBoundStatusFree: i32 = 1;
pub const kIisBoundStatusLower: i32 = 2;
pub const kIisBoundStatusUpper: i32 = 3;
pub const kIisBoundStatusBoxed: i32 = 4;
pub type IisModelStatus = i32;
pub const kIisModelStatusFeasible: i32 = -1;
pub const kIisModelStatusUnknown: i32 = 0;
pub const kIisModelStatusTimeLimit: i32 = 1;
pub const kIisModelStatusReducible: i32 = 2;
pub const kIisModelStatusIrreducible: i32 = 3;

#[derive(Clone, Debug)]
pub struct HighsIisInfo {
    pub num_lp_solved: i32,
    pub sum_simplex_iteration_counts: i32,
    pub min_simplex_iteration_count: i32,
    pub max_simplex_iteration_count: i32,
    pub sum_simplex_times: f64,
    pub min_simplex_time: f64,
    pub max_simplex_time: f64,
    pub iis_last_disptime: f64,
    pub iis_num_disp_lines: i32,
}
impl Default for HighsIisInfo {
    fn default() -> Self {
        Self {
            num_lp_solved: 0,
            sum_simplex_iteration_counts: 0,
            min_simplex_iteration_count: 0,
            max_simplex_iteration_count: 0,
            sum_simplex_times: 0.,
            min_simplex_time: 0.,
            max_simplex_time: 0.,
            iis_last_disptime: -kHighsInf,
            iis_num_disp_lines: 0,
        }
    }
}
impl HighsIisInfo {
    pub fn clear(&mut self) {
        *self = Self::default();
    }
    pub fn update(&mut self, time: f64, iterations: i32) {
        if self.num_lp_solved == 0 {
            self.min_simplex_iteration_count = kHighsIInf;
            self.min_simplex_time = kHighsInf;
        }
        self.num_lp_solved += 1;
        self.sum_simplex_times += time;
        self.min_simplex_time = time.min(self.min_simplex_time);
        self.max_simplex_time = time.max(self.max_simplex_time);
        self.sum_simplex_iteration_counts += iterations;
        self.min_simplex_iteration_count = iterations.min(self.min_simplex_iteration_count);
        self.max_simplex_iteration_count = iterations.max(self.max_simplex_iteration_count);
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsIis {
    pub valid_: bool,
    pub status_: i32,
    pub strategy_: i32,
    pub col_index_: Vec<i32>,
    pub row_index_: Vec<i32>,
    pub col_bound_: Vec<i32>,
    pub row_bound_: Vec<i32>,
    pub col_status_: Vec<i32>,
    pub row_status_: Vec<i32>,
    pub info_: HighsIisInfo,
    pub model_: HighsModel,
}

impl HighsIis {
    pub fn clear(&mut self) {
        *self = HighsIis::default();
    }
    pub fn clear_data(&mut self) {
        *self = Self {
            info_: std::mem::take(&mut self.info_),
            ..Self::default()
        };
    }
    pub fn clear_log_info(&mut self) {
        self.info_.iis_last_disptime = -kHighsInf;
        self.info_.iis_num_disp_lines = 0;
    }
    pub fn invalid(&mut self, lp: &HighsLp) {
        self.clear();
        self.col_status_ = vec![kIisStatusMaybeInConflict; lp.num_col_ as usize];
        self.row_status_ = vec![kIisStatusMaybeInConflict; lp.num_row_ as usize];
    }
    pub fn iis_model_status_to_string(&self, status: i32) -> String {
        todo!()
    }
    pub fn report_iteration(
        &mut self,
        options: &HighsOptions,
        iter: i32,
        num_rows_remaining: i32,
        force: bool,
    ) {
        todo!()
    }
    pub fn report_final(&self, options: &HighsOptions) {
        todo!()
    }
    pub fn add_col(&mut self, col: i32, status: i32) {
        self.col_index_.push(col);
        self.col_bound_.push(status);
    }
    pub fn add_row(&mut self, row: i32, status: i32) {
        self.row_index_.push(row);
        self.row_bound_.push(status);
    }
    pub fn deduce(
        &mut self,
        lp: &HighsLp,
        options: &HighsOptions,
        callback: &HighsCallback,
        basis: &HighsBasis,
    ) -> HighsStatus {
        todo!()
    }
    pub fn set_lp(&mut self, lp: &HighsLp) {
        todo!()
    }
    pub fn non_is_status(&self) -> i32 {
        todo!()
    }
    pub fn set_status(&mut self, lp: &HighsLp) {
        todo!()
    }
    pub fn determine_bound_status(&self, lower: f64, upper: f64, is_row: bool) -> i32 {
        todo!()
    }
    pub fn compute(
        &mut self,
        lp: &HighsLp,
        options: &HighsOptions,
        callback: &HighsCallback,
        basis: Option<&HighsBasis>,
    ) -> HighsStatus {
        todo!()
    }
    pub fn trivial(&mut self, lp: &HighsLp, options: &HighsOptions) -> bool {
        todo!()
    }
    pub fn row_value_bounds(&mut self, lp: &HighsLp, options: &HighsOptions) -> bool {
        todo!()
    }
    pub fn index_status_ok(&self, lp: &HighsLp) -> bool {
        todo!()
    }
    pub fn lp_data_ok(&self, lp: &HighsLp, options: &HighsOptions) -> bool {
        todo!()
    }
    pub fn lp_ok(&self, options: &HighsOptions) -> bool {
        todo!()
    }
}
