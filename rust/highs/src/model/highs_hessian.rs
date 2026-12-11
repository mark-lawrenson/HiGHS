//! Port of `highs/model/HighsHessian.h`, `highs/model/HighsHessian.cpp`.
//!
//! HighsHessian.cpp also defines the methods of `HessianOracle` (HStruct.h).

use crate::lp_data::h_const::*;
use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_struct::HessianOracle;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::HighsIndexCollection;

#[derive(Clone, Debug)]
pub struct HighsHessian {
    pub name_: String,
    pub dim_: HighsInt,
    pub format_: HessianFormat,
    pub start_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
    pub oracle_: HessianOracle,
}

impl Default for HighsHessian {
    fn default() -> Self {
        let mut h = HighsHessian {
            name_: String::new(),
            dim_: 0,
            format_: HessianFormat::kTriangular,
            start_: Vec::new(),
            index_: Vec::new(),
            value_: Vec::new(),
            oracle_: HessianOracle::default(),
        };
        h.clear();
        h
    }
}

impl PartialEq for HighsHessian {
    /// `HighsHessian::operator==`
    fn eq(&self, hessian: &HighsHessian) -> bool {
        todo!()
    }
}

impl HighsHessian {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn is_oracle(&self) -> bool {
        self.oracle_.call_.is_some()
    }
    pub fn form_from_oracle(&mut self) {
        todo!()
    }
    pub fn product(&self, solution: &[f64], product: &mut Vec<f64>) {
        todo!()
    }
    pub fn alpha_product_plus_y(&self, alpha: f64, x: &[f64], y: &mut Vec<f64>) {
        todo!()
    }
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        todo!()
    }
    pub fn objective_c_double_value(&self, solution: &[f64]) -> HighsCDouble {
        todo!()
    }
    pub fn exact_resize(&mut self) {
        if self.dim_ != 0 {
            self.start_.resize(self.dim_ as usize + 1, 0);
            let num_nz = self.start_[self.dim_ as usize] as usize;
            self.index_.resize(num_nz, 0);
            self.value_.resize(num_nz, 0.0);
        } else if !self.is_oracle() {
            self.clear();
        }
    }
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        todo!()
    }
    pub fn clear(&mut self) {
        self.name_ = "Hessian".to_string();
        self.dim_ = 0;
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
        self.format_ = HessianFormat::kTriangular;
        self.start_ = vec![0];
        self.oracle_.clear();
    }
    pub fn format_ok(&self) -> bool {
        self.format_ == HessianFormat::kTriangular || self.format_ == HessianFormat::kSquare
    }
    pub fn scale_ok(&self, cost_scale: HighsInt, small_matrix_value: f64, large_matrix_value: f64) -> bool {
        todo!()
    }
    pub fn dim(&self) -> HighsInt {
        if self.is_oracle() { self.oracle_.dim_ } else { self.dim_ }
    }
    pub fn num_nz(&self) -> HighsInt {
        if self.is_oracle() {
            return 0;
        }
        debug_assert!(self.format_ok());
        debug_assert!(self.start_.len() as HighsInt >= self.dim_ + 1);
        self.start_[self.dim_ as usize]
    }
    pub fn empty(&self) -> bool {
        self.is_empty()
    }
    pub fn is_empty(&self) -> bool {
        self.dim() <= 0
    }
    pub fn is_diagonal(&self) -> bool {
        todo!()
    }
    pub fn diag(&self, i: HighsInt) -> f64 {
        todo!()
    }
    pub fn diagonal(&self, i: HighsInt) -> f64 {
        todo!()
    }
    pub fn to_square(&self) -> HighsHessian {
        todo!()
    }
    pub fn check_oracle(&self, log_options: &HighsLogOptions, exit_on_first_error: bool) -> HighsStatus {
        todo!()
    }
    pub fn print(&self, message: &str) {
        todo!()
    }
    pub fn legal_dimensions(&self, log_options: &HighsLogOptions) -> bool {
        debug_assert!(!self.is_oracle());
        let hessian_p_end: Vec<HighsInt> = Vec::new();
        crate::util::highs_matrix_utils::legal_matrix_dimensions(
            log_options,
            "HighsHessian",
            &self.name_,
            self.dim_,
            false,
            &self.start_,
            &hessian_p_end,
            &self.index_,
            &self.value_,
        )
    }
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        debug_assert!(!self.is_oracle());
        let mut hessian_p_end: Vec<HighsInt> = Vec::new();
        crate::util::highs_matrix_utils::trim_matrix_dimensions(
            log_options,
            "HighsHessian",
            &self.name_,
            self.dim_,
            false,
            &mut self.start_,
            &mut hessian_p_end,
            &mut self.index_,
            &mut self.value_,
        )
    }
    pub fn assess(&mut self, options: &HighsOptions, col_names: Option<&[String]>) -> HighsStatus {
        crate::model::highs_hessian_utils::assess_hessian(self, options, col_names)
    }
    pub fn negate(&mut self) {
        todo!()
    }
}

impl HessianOracle {
    pub fn clear(&mut self) {
        self.dim_ = 0;
        self.multiplier_ = 1.0;
        self.shift_ = 0.0;
        self.call_ = None;
        self.data_ = std::ptr::null_mut();
    }
    pub fn has_product_call(&self) -> bool {
        debug_assert!(self.call_.is_some());
        let Some(call) = &self.call_ else { return false };
        // A Hessian oracle is valid if it has product call
        let mut num_nz: HighsInt = 0;
        let mut index: HighsInt = 0;
        let mut value: f64 = 0.0;
        let pv = &mut value as *mut f64;
        call(kHessianOracleCallTypeProduct, &mut num_nz, &mut index, pv, std::ptr::null_mut(), std::ptr::null_mut(), pv, self.data_) == 0
    }
    pub fn form_from_oracle(&mut self) {
        todo!()
    }
    pub fn diagonal(&self, i: HighsInt) -> f64 {
        todo!()
    }
    pub fn entry(&self, i: HighsInt, j: HighsInt) -> f64 {
        todo!()
    }
    pub fn get_packed_column(&self, col: HighsInt, col_num_entries: &mut HighsInt, col_index: &mut [HighsInt], col_value: &mut [f64]) {
        todo!()
    }
    pub fn get_scattered_column(&self, col: HighsInt, col_num_entries: &mut HighsInt, col_index: &mut [HighsInt], col_value: &mut [f64]) {
        todo!()
    }
    /// `product(const std::vector<double>&, std::vector<double>&)`
    pub fn product(&self, x_value: &[f64], hessian_x_value: &mut Vec<f64>) {
        todo!()
    }
    /// `product(const double* x_value, double* hessian_x_value)`: x is full.
    pub fn product_full(&self, x_value: &[f64], hessian_x_value: &mut [f64]) {
        todo!()
    }
    /// `product(x_num_entries, x_index, x_value, hessian_x_value)`: x_index None
    /// is the C++ nullptr (x full).
    pub fn product_sparse(&self, x_num_entries: HighsInt, x_index: Option<&[HighsInt]>, x_value: &[f64], hessian_x_value: &mut [f64]) {
        todo!()
    }
    pub fn scale_and_shift(&self, x_num_entries: Option<&HighsInt>, x_index: Option<&[HighsInt]>, x_value: &[f64], hessian_x_value: &mut [f64]) {
        todo!()
    }
}
