//! Port of `highs/util/HighsSparseMatrix.cpp`, `highs/util/HighsSparseMatrix.h`.
//!
//! C pointers become slices; `const int8_t* in_partition = NULL` becomes
//! `Option<&[i8]>`; default arguments are explicit.

use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_const::MatrixFormat;
use crate::lp_data::h_struct::HighsScale;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::h_vector::HVector;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::HighsIndexCollection;

pub const kHyperPriceDensity: f64 = 0.1;
pub const kDebugReportOff: HighsInt = -2;
pub const kDebugReportAll: HighsInt = -1;

#[derive(Clone, Debug)]
pub struct HighsSparseMatrix {
    pub name_: String,
    pub format_: MatrixFormat,
    pub num_col_: HighsInt,
    pub num_row_: HighsInt,
    pub start_: Vec<HighsInt>,
    pub p_end_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
}

impl Default for HighsSparseMatrix {
    /// `HighsSparseMatrix() { clear(); }`
    fn default() -> Self {
        let mut m = HighsSparseMatrix {
            name_: String::new(),
            format_: MatrixFormat::kColwise,
            num_col_: 0,
            num_row_: 0,
            start_: Vec::new(),
            p_end_: Vec::new(),
            index_: Vec::new(),
            value_: Vec::new(),
        };
        m.clear();
        m
    }
}

/// `operator==`: compares format, dimensions, start, index and value (not
/// name or p_end), as the C++ does.
impl PartialEq for HighsSparseMatrix {
    fn eq(&self, matrix: &HighsSparseMatrix) -> bool {
        let mut equal = true;
        equal = self.format_ == matrix.format_ && equal;
        equal = self.num_col_ == matrix.num_col_ && equal;
        equal = self.num_row_ == matrix.num_row_ && equal;
        equal = self.start_ == matrix.start_ && equal;
        equal = self.index_ == matrix.index_ && equal;
        equal = self.value_ == matrix.value_ && equal;
        equal
    }
}

impl HighsSparseMatrix {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn equivalent(&self, matrix: &HighsSparseMatrix) -> bool {
        // Use this to test when the matrices may be in opposite format
        if self == matrix {
            return true;
        }
        let lc_matrix = if self.is_colwise() { matrix.get_colwise() } else { matrix.get_rowwise() };
        *self == lc_matrix
    }

    pub fn clear(&mut self) {
        self.name_ = String::new();
        self.num_col_ = 0;
        self.num_row_ = 0;
        self.start_.clear();
        self.p_end_.clear();
        self.index_.clear();
        self.value_.clear();
        self.format_ = MatrixFormat::kColwise;
        self.start_ = vec![0];
    }

    pub fn exact_resize(&mut self) {
        if self.is_colwise() {
            self.start_.resize((self.num_col_ + 1) as usize, 0);
        } else {
            self.start_.resize((self.num_row_ + 1) as usize, 0);
        }
        let num_nz = if self.is_colwise() {
            self.start_[self.num_col_ as usize]
        } else {
            self.start_[self.num_row_ as usize]
        };
        if self.format_ == MatrixFormat::kRowwisePartitioned {
            self.p_end_.resize(self.num_row_ as usize, 0);
        } else {
            debug_assert!(self.p_end_.is_empty());
            self.p_end_.clear();
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
    }

    #[inline]
    pub fn format_ok(&self) -> bool {
        self.is_colwise() || self.is_rowwise()
    }

    #[inline]
    pub fn is_rowwise(&self) -> bool {
        self.format_ == MatrixFormat::kRowwise || self.format_ == MatrixFormat::kRowwisePartitioned
    }

    #[inline]
    pub fn is_colwise(&self) -> bool {
        self.format_ == MatrixFormat::kColwise
    }

    pub fn num_nz(&self) -> HighsInt {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            self.start_[self.num_col_ as usize]
        } else {
            self.start_[self.num_row_ as usize]
        }
    }

    pub fn range(&self, min_value: &mut f64, max_value: &mut f64) {
        debug_assert!(self.format_ok());
        for i_el in 0..self.num_nz() as usize {
            let value = self.value_[i_el].abs();
            *min_value = min_value.min(value);
            *max_value = max_value.max(value);
        }
    }

    pub fn set_format(&mut self, desired_format: MatrixFormat) {
        debug_assert!(self.format_ok());
        if desired_format == MatrixFormat::kColwise {
            self.ensure_colwise();
        } else {
            self.ensure_rowwise();
        }
        debug_assert!(self.format_ == desired_format);
    }
    pub fn ensure_colwise(&mut self) {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            return;
        }
        let num_nz = self.num_nz();
        *self = self.opposite_format();
        debug_assert!(self.is_colwise());
        debug_assert!(self.num_nz() == num_nz);
        debug_assert!(self.start_.len() as HighsInt == self.num_col_ + 1);
        debug_assert!(self.index_.len() as HighsInt == self.num_nz());
        debug_assert!(self.value_.len() as HighsInt == self.num_nz());
    }
    pub fn ensure_rowwise(&mut self) {
        debug_assert!(self.format_ok());
        if self.is_rowwise() {
            return;
        }
        let num_nz = self.num_nz();
        *self = self.opposite_format();
        debug_assert!(self.is_rowwise());
        debug_assert!(self.num_nz() == num_nz);
        debug_assert!(self.start_.len() as HighsInt == self.num_row_ + 1);
        debug_assert!(self.index_.len() as HighsInt == self.num_nz());
        debug_assert!(self.value_.len() as HighsInt == self.num_nz());
    }
    pub fn set_empty_colwise(&mut self, num_col: HighsInt) {
        self.clear();
        debug_assert!(self.is_colwise());
        self.start_ = vec![0; num_col as usize + 1];
        self.num_col_ = num_col;
        self.num_row_ = 0;
    }
    pub fn get_rowwise(&self) -> HighsSparseMatrix {
        if self.is_rowwise() {
            return self.clone();
        }
        self.opposite_format()
    }
    pub fn get_colwise(&self) -> HighsSparseMatrix {
        if self.is_colwise() {
            return self.clone();
        }
        self.opposite_format()
    }
    pub fn opposite_format(&self) -> HighsSparseMatrix {
        let mut t = HighsSparseMatrix::default();
        let colwise = self.is_colwise();
        let num_major = if colwise { self.num_col_ } else { self.num_row_ };
        let num_minor = if colwise { self.num_row_ } else { self.num_col_ };
        t.format_ = if colwise { MatrixFormat::kRowwise } else { MatrixFormat::kColwise };
        t.num_row_ = self.num_row_;
        t.num_col_ = self.num_col_;
        t.p_end_ = self.p_end_.clone();
        crate::util::highs_utils::highs_sparse_transpose(
            num_minor,
            num_major,
            &self.start_,
            &self.index_,
            &self.value_,
            &mut t.start_,
            &mut t.index_,
            &mut t.value_,
        );
        t
    }

    pub fn add_vec(&mut self, num_nz: HighsInt, index: &[HighsInt], value: &[f64], multiple: f64) {
        todo!()
    }
    pub fn add_cols(&mut self, new_cols: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        todo!()
    }
    pub fn add_rows(&mut self, new_rows: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        todo!()
    }
    pub fn get_row(&self, i_row: HighsInt, num_nz: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        todo!()
    }
    pub fn get_col(&self, i_col: HighsInt, num_nz: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        todo!()
    }
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        todo!()
    }
    pub fn delete_rows(&mut self, index_collection: &HighsIndexCollection) {
        todo!()
    }

    pub fn assess_start(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        todo!()
    }
    pub fn assess_index_bounds(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        todo!()
    }

    #[inline]
    pub fn num_vec(&self) -> HighsInt {
        if self.is_colwise() { self.num_col_ } else { self.num_row_ }
    }
    #[inline]
    pub fn vec_dim(&self) -> HighsInt {
        if self.is_colwise() { self.num_row_ } else { self.num_col_ }
    }

    /// `assess(const HighsOptions&, bool structure_only = false)`
    pub fn assess(&mut self, options: &HighsOptions, structure_only: bool) -> HighsStatus {
        todo!()
    }
    /// `assess(const HighsLogOptions&, small, large, sum_duplicates, col_names, row_names)`
    pub fn assess_with_log_options(
        &mut self,
        log_options: &HighsLogOptions,
        small_matrix_value: f64,
        large_matrix_value: f64,
        sum_duplicates: bool,
        col_names: Option<&[String]>,
        row_names: Option<&[String]>,
    ) -> HighsStatus {
        todo!()
    }
    pub fn assess_structure(&mut self, options: &HighsOptions) -> HighsStatus {
        self.assess(options, true)
    }
    pub fn assess_extreme_values(&self, name: &str, options: &HighsOptions) -> HighsStatus {
        todo!()
    }
    pub fn has_extreme_values(
        &self,
        small_matrix_value: f64,
        large_matrix_value: f64,
        min_abs_value: &mut f64,
        max_abs_value: &mut f64,
    ) -> bool {
        todo!()
    }

    pub fn consider_col_scaling(&mut self, max_scale_factor_exponent: HighsInt, col_scale: &mut [f64]) {
        todo!()
    }
    pub fn consider_row_scaling(&mut self, max_scale_factor_exponent: HighsInt, row_scale: &mut [f64]) {
        todo!()
    }
    pub fn scale_col(&mut self, col: HighsInt, col_scale: f64) {
        todo!()
    }
    pub fn scale_row(&mut self, row: HighsInt, row_scale: f64) {
        todo!()
    }
    pub fn apply_scale(&mut self, scale: &HighsScale) {
        todo!()
    }
    pub fn apply_row_scale(&mut self, scale: &HighsScale) {
        todo!()
    }
    pub fn apply_col_scale(&mut self, scale: &HighsScale) {
        todo!()
    }
    pub fn unapply_scale(&mut self, scale: &HighsScale) {
        todo!()
    }

    pub fn create_slice(&mut self, matrix: &HighsSparseMatrix, from_col: HighsInt, to_col: HighsInt) {
        todo!()
    }
    pub fn create_colwise(&mut self, matrix: &HighsSparseMatrix) {
        todo!()
    }
    pub fn create_rowwise(&mut self, matrix: &HighsSparseMatrix) {
        todo!()
    }

    pub fn alpha_product_plus_y(&self, alpha: f64, x: &[f64], y: &mut Vec<f64>, transpose: bool) {
        todo!()
    }
    pub fn product(&self, result: &mut Vec<f64>, x: &[f64]) {
        todo!()
    }
    pub fn product_transpose(&self, result: &mut Vec<f64>, x: &[f64]) {
        todo!()
    }
    pub fn product_quad(&self, result: &mut Vec<f64>, x: &[f64], debug_report: HighsInt) {
        todo!()
    }
    /// `productTransposeQuad(result_value, x, debug_report)`
    pub fn product_transpose_quad(&self, result_value: &mut Vec<f64>, x: &[f64], debug_report: HighsInt) {
        todo!()
    }
    /// `productTransposeQuad(result_value, result_index, HVector x, debug_report)`
    pub fn product_transpose_quad_sparse(
        &self,
        result_value: &mut Vec<f64>,
        result_index: &mut Vec<HighsInt>,
        x: &HVector,
        debug_report: HighsInt,
    ) {
        todo!()
    }

    // Methods for PRICE, including the creation and updating of the
    // partitioned row-wise matrix
    pub fn create_rowwise_partitioned(&mut self, matrix: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        todo!()
    }
    pub fn debug_partition_ok(&self, in_partition: &[i8]) -> bool {
        todo!()
    }
    pub fn price_by_column(&self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        todo!()
    }
    pub fn price_by_row(&self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        todo!()
    }
    pub fn price_by_row_with_switch(
        &self,
        quad_precision: bool,
        result: &mut HVector,
        column: &HVector,
        expected_density: f64,
        from_index: HighsInt,
        switch_density: f64,
        debug_report: HighsInt,
    ) {
        todo!()
    }
    pub fn update(&mut self, var_in: HighsInt, var_out: HighsInt, matrix: &HighsSparseMatrix) {
        todo!()
    }
    /// `computeDot(const HVector&, use_col)`
    pub fn compute_dot_hvector(&self, column: &HVector, use_col: HighsInt) -> f64 {
        self.compute_dot(&column.array, use_col)
    }
    /// `computeDot(const std::vector<double>&, use_col)`
    // compute_dot and collect_aj ported by the factor thread, as agreed
    // with the coordinator
    pub fn compute_dot(&self, array: &[f64], use_col: HighsInt) -> f64 {
        debug_assert!(self.is_colwise());
        let mut result = 0.0;
        if use_col < self.num_col_ {
            let u = use_col as usize;
            for i_el in self.start_[u] as usize..self.start_[u + 1] as usize {
                result += array[self.index_[i_el] as usize] * self.value_[i_el];
            }
        } else {
            result = array[(use_col - self.num_col_) as usize];
        }
        result
    }
    pub fn collect_aj(&self, column: &mut HVector, use_col: HighsInt, multiplier: f64) {
        use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
        debug_assert!(self.is_colwise());
        if use_col < self.num_col_ {
            let u = use_col as usize;
            for i_el in self.start_[u] as usize..self.start_[u + 1] as usize {
                let i_row = self.index_[i_el];
                let value0 = column.array[i_row as usize];
                let value1 = value0 + multiplier * self.value_[i_el];
                if value0 == 0.0 {
                    column.index[column.count as usize] = i_row;
                    column.count += 1;
                }
                column.array[i_row as usize] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
            }
        } else {
            let i_row = use_col - self.num_col_;
            let value0 = column.array[i_row as usize];
            let value1 = value0 + multiplier;
            if value0 == 0.0 {
                column.index[column.count as usize] = i_row;
                column.count += 1;
            }
            column.array[i_row as usize] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
        }
    }
    pub fn legal_dimensions(&self, log_options: &HighsLogOptions) -> bool {
        todo!()
    }
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        todo!()
    }

    // private in C++
    fn price_by_row_dense_result(&self, result: &mut Vec<f64>, column: &HVector, from_index: HighsInt, debug_report: HighsInt) {
        todo!()
    }
    fn price_by_row_dense_result_quad(
        &self,
        result: &mut Vec<HighsCDouble>,
        column: &HVector,
        from_index: HighsInt,
        debug_report: HighsInt,
    ) {
        todo!()
    }
    fn debug_report_row_price(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, result: &[f64]) {
        todo!()
    }
    fn debug_report_row_price_quad(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, result: &[HighsCDouble]) {
        todo!()
    }
    fn debug_report_row_price_sum(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, sum: &mut HighsSparseVectorSum) {
        todo!()
    }
}
