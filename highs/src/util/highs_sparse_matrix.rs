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
        let num_vec = if self.is_colwise() { self.num_col_ } else { self.num_row_ };
        debug_assert!(self.start_.len() as HighsInt == num_vec + 1);
        for i_el in 0..num_nz as usize {
            self.index_.push(index[i_el]);
            self.value_.push(multiple * value[i_el]);
        }
        let s = self.start_[num_vec as usize] + num_nz;
        self.start_.push(s);
        if self.is_colwise() {
            self.num_col_ += 1;
        } else {
            self.num_row_ += 1;
        }
    }
    pub fn add_cols(&mut self, new_cols: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        debug_assert!(new_cols.is_colwise());
        let num_new_col = new_cols.num_col_;
        let num_new_nz = new_cols.num_nz();
        let new_matrix_start = &new_cols.start_;
        let new_matrix_index = &new_cols.index_;
        let new_matrix_value = &new_cols.value_;

        debug_assert!(self.format_ok());
        let partitioned = self.format_ == MatrixFormat::kRowwisePartitioned;
        debug_assert!(!partitioned);
        debug_assert!(num_new_col >= 0 && num_new_nz >= 0);
        if num_new_col == 0 {
            debug_assert!(num_new_nz == 0);
            return;
        }
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        let num_nz = self.num_nz();
        debug_assert!(num_new_nz <= 0 || num_row > 0);

        // If matrix is currently a standard row-wise matrix and there are
        // more new nonzeros than current nonzeros so flip column-wise
        if self.format_ == MatrixFormat::kRowwise && num_new_nz > num_nz {
            self.ensure_colwise();
        }

        let new_num_col = num_col + num_new_col;
        let new_num_nz = num_nz + num_new_nz;

        if self.is_colwise() {
            self.start_.resize((new_num_col + 1) as usize, 0);
            if num_new_nz != 0 {
                for i_new_col in 0..num_new_col {
                    self.start_[(num_col + i_new_col) as usize] = num_nz + new_matrix_start[i_new_col as usize];
                }
            } else {
                for i_new_col in 0..num_new_col {
                    self.start_[(num_col + i_new_col) as usize] = num_nz;
                }
            }
            self.start_[(num_col + num_new_col) as usize] = new_num_nz;
            self.num_col_ += num_new_col;
            if num_new_nz <= 0 {
                return;
            }
            self.index_.resize(new_num_nz as usize, 0);
            self.value_.resize(new_num_nz as usize, 0.0);
            for i_el in 0..num_new_nz as usize {
                self.index_[num_nz as usize + i_el] = new_matrix_index[i_el];
                self.value_[num_nz as usize + i_el] = new_matrix_value[i_el];
            }
        } else {
            // Matrix is row-wise
            if num_new_nz != 0 {
                self.index_.resize(new_num_nz as usize, 0);
                self.value_.resize(new_num_nz as usize, 0.0);
                // Determine the row lengths of the new columns being added
                let mut new_row_length = vec![0 as HighsInt; num_row as usize];
                for i_el in 0..num_new_nz as usize {
                    new_row_length[new_matrix_index[i_el] as usize] += 1;
                }
                // Now shift the indices and values to make space
                let mut entry_offset = num_new_nz;
                let mut to_original_el = self.start_[num_row as usize];
                self.start_[num_row as usize] = new_num_nz;
                let mut i_row = num_row - 1;
                while i_row >= 0 {
                    let r = i_row as usize;
                    entry_offset -= new_row_length[r];
                    let from_original_el = self.start_[r];
                    new_row_length[r] = to_original_el + entry_offset;
                    let mut i_el = to_original_el - 1;
                    while i_el >= from_original_el {
                        self.index_[(i_el + entry_offset) as usize] = self.index_[i_el as usize];
                        self.value_[(i_el + entry_offset) as usize] = self.value_[i_el as usize];
                        i_el -= 1;
                    }
                    to_original_el = from_original_el;
                    self.start_[r] = entry_offset + from_original_el;
                    i_row -= 1;
                }
                // Now insert the indices and values for the new columns
                for i_col in 0..num_new_col as usize {
                    for i_el in new_matrix_start[i_col] as usize..new_matrix_start[i_col + 1] as usize {
                        let i_row = new_matrix_index[i_el] as usize;
                        let p = new_row_length[i_row] as usize;
                        self.index_[p] = num_col + i_col as HighsInt;
                        self.value_[p] = new_matrix_value[i_el];
                        new_row_length[i_row] += 1;
                    }
                }
            }
            self.num_col_ += num_new_col;
        }
    }
    pub fn add_rows(&mut self, new_rows: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        debug_assert!(new_rows.is_rowwise());
        let num_new_row = new_rows.num_row_;
        let num_new_nz = new_rows.num_nz();
        let new_matrix_start = &new_rows.start_;
        let new_matrix_index = &new_rows.index_;
        let new_matrix_value = &new_rows.value_;

        debug_assert!(self.format_ok());
        let partitioned = self.format_ == MatrixFormat::kRowwisePartitioned;
        // The C++ asserts that the partitioned case is never reached
        debug_assert!(!partitioned);
        debug_assert!(num_new_row >= 0 && num_new_nz >= 0);
        if num_new_row == 0 {
            debug_assert!(num_new_nz == 0);
            return;
        }
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        let num_nz = self.num_nz();
        debug_assert!(num_new_nz <= 0 || num_col > 0);

        if self.is_colwise() && num_new_nz > num_nz {
            self.ensure_rowwise();
        }
        let new_num_nz = num_nz + num_new_nz;
        let new_num_row = num_row + num_new_row;

        if self.is_rowwise() {
            self.start_.resize((new_num_row + 1) as usize, 0);
            if num_new_nz != 0 {
                for i_new_row in 0..num_new_row {
                    self.start_[(num_row + i_new_row) as usize] = num_nz + new_matrix_start[i_new_row as usize];
                }
            } else {
                for i_new_row in 0..num_new_row {
                    self.start_[(num_row + i_new_row) as usize] = num_nz;
                }
            }
            self.start_[new_num_row as usize] = new_num_nz;
            if num_new_nz > 0 {
                self.index_.resize(new_num_nz as usize, 0);
                self.value_.resize(new_num_nz as usize, 0.0);
                if partitioned {
                    let in_partition = in_partition.expect("addRows: partitioned matrix needs in_partition");
                    // Insert the entries in the partition
                    for i_new_row in 0..num_new_row {
                        let i_row = (num_row + i_new_row) as usize;
                        for i_new_el in new_matrix_start[i_new_row as usize]..new_matrix_start[i_new_row as usize + 1] {
                            let i_col = new_matrix_index[i_new_el as usize];
                            if in_partition[i_col as usize] != 0 {
                                let i_el = self.start_[i_row] as usize;
                                self.index_[i_el] = new_matrix_index[i_new_el as usize];
                                self.value_[i_el] = new_matrix_value[i_new_el as usize];
                                self.start_[i_row] += 1;
                            }
                        }
                    }
                    let mut save_p_end = vec![0 as HighsInt; num_new_row as usize];
                    for i_new_row in 0..num_new_row as usize {
                        let i_row = num_row as usize + i_new_row;
                        self.start_[i_row] = num_nz + new_matrix_start[i_new_row];
                        self.p_end_[i_row] = self.start_[i_row];
                        save_p_end[i_new_row] = self.p_end_[i_row];
                    }
                    // Insert the entries not in the partition
                    for i_new_row in 0..num_new_row {
                        let i_row = (num_row + i_new_row) as usize;
                        for i_new_el in new_matrix_start[i_new_row as usize]..new_matrix_start[i_new_row as usize + 1] {
                            let i_col = new_matrix_index[i_new_el as usize];
                            if in_partition[i_col as usize] == 0 {
                                let i_el = self.p_end_[i_row] as usize;
                                self.index_[i_el] = new_matrix_index[i_new_el as usize];
                                self.value_[i_el] = new_matrix_value[i_new_el as usize];
                                self.p_end_[i_row] += 1;
                            }
                        }
                    }
                    for i_new_row in 0..num_new_row as usize {
                        self.p_end_[num_row as usize + i_new_row] = save_p_end[i_new_row];
                    }
                } else {
                    for i_new_el in 0..num_new_nz as usize {
                        self.index_[num_nz as usize + i_new_el] = new_matrix_index[i_new_el];
                        self.value_[num_nz as usize + i_new_el] = new_matrix_value[i_new_el];
                    }
                }
            }
        } else {
            // Storing the matrix column-wise, so have to insert the new rows
            debug_assert!(self.is_colwise());
            if num_new_nz != 0 {
                let mut length = vec![0 as HighsInt; num_col as usize];
                for i_el in 0..num_new_nz as usize {
                    length[new_matrix_index[i_el] as usize] += 1;
                }
                self.index_.resize(new_num_nz as usize, 0);
                self.value_.resize(new_num_nz as usize, 0.0);
                // Shift the existing columns to make space for the new entries
                let mut new_i_el = new_num_nz;
                let mut i_col = num_col - 1;
                while i_col >= 0 {
                    let c = i_col as usize;
                    let start_col_plus_1 = new_i_el;
                    new_i_el -= length[c];
                    let mut i_el = self.start_[c + 1] - 1;
                    while i_el >= self.start_[c] {
                        new_i_el -= 1;
                        self.index_[new_i_el as usize] = self.index_[i_el as usize];
                        self.value_[new_i_el as usize] = self.value_[i_el as usize];
                        i_el -= 1;
                    }
                    self.start_[c + 1] = start_col_plus_1;
                    i_col -= 1;
                }
                debug_assert!(new_i_el == 0);
                // Insert the new entries
                for i_new_row in 0..num_new_row {
                    let first_el = new_matrix_start[i_new_row as usize];
                    let last_el = if i_new_row < num_new_row - 1 { new_matrix_start[i_new_row as usize + 1] } else { num_new_nz };
                    for i_el in first_el as usize..last_el as usize {
                        let i_col = new_matrix_index[i_el] as usize;
                        new_i_el = self.start_[i_col + 1] - length[i_col];
                        length[i_col] -= 1;
                        self.index_[new_i_el as usize] = num_row + i_new_row;
                        self.value_[new_i_el as usize] = new_matrix_value[i_el];
                    }
                }
            }
        }
        self.num_row_ += num_new_row;
    }
    pub fn get_row(&self, i_row: HighsInt, num_nz: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        debug_assert!(i_row >= 0 && i_row < self.num_row_);
        *num_nz = 0;
        if self.is_rowwise() {
            for i_el in self.start_[i_row as usize] as usize..self.start_[i_row as usize + 1] as usize {
                index[*num_nz as usize] = self.index_[i_el];
                value[*num_nz as usize] = self.value_[i_el];
                *num_nz += 1;
            }
        } else {
            for i_col in 0..self.num_col_ {
                for i_el in self.start_[i_col as usize] as usize..self.start_[i_col as usize + 1] as usize {
                    if self.index_[i_el] == i_row {
                        index[*num_nz as usize] = i_col;
                        value[*num_nz as usize] = self.value_[i_el];
                        *num_nz += 1;
                        break;
                    }
                }
            }
        }
    }
    pub fn get_col(&self, i_col: HighsInt, num_nz: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        debug_assert!(i_col >= 0 && i_col < self.num_col_);
        *num_nz = 0;
        if self.is_colwise() {
            for i_el in self.start_[i_col as usize] as usize..self.start_[i_col as usize + 1] as usize {
                index[*num_nz as usize] = self.index_[i_el];
                value[*num_nz as usize] = self.value_[i_el];
                *num_nz += 1;
            }
        } else {
            for i_row in 0..self.num_row_ {
                for i_el in self.start_[i_row as usize] as usize..self.start_[i_row as usize + 1] as usize {
                    if self.index_[i_el] == i_col {
                        index[*num_nz as usize] = i_row;
                        value[*num_nz as usize] = self.value_[i_el];
                        *num_nz += 1;
                        break;
                    }
                }
            }
        }
    }
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        use crate::util::highs_utils::{limits, ok, update_out_in_index};
        debug_assert!(self.format_ok());
        debug_assert!(!self.is_rowwise());
        debug_assert!(ok(index_collection));
        let mut from_k: HighsInt = 0;
        let mut to_k: HighsInt = 0;
        limits(index_collection, &mut from_k, &mut to_k);
        if from_k > to_k {
            return;
        }

        let mut delete_from_col: HighsInt = 0;
        let mut delete_to_col: HighsInt = 0;
        let mut keep_from_col: HighsInt = 0;
        let mut keep_to_col: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;

        let col_dim = self.num_col_;
        let mut new_num_col: HighsInt = 0;
        let mut new_num_nz: HighsInt = 0;
        for k in from_k..=to_k {
            update_out_in_index(
                index_collection,
                &mut delete_from_col,
                &mut delete_to_col,
                &mut keep_from_col,
                &mut keep_to_col,
                &mut current_set_entry,
            );
            if k == from_k {
                // Account for the initial columns being kept
                new_num_col = delete_from_col;
                new_num_nz = self.start_[delete_from_col as usize];
            }
            for col in delete_from_col..=delete_to_col {
                self.start_[col as usize] = 0;
            }
            let keep_from_el = self.start_[keep_from_col as usize];
            for col in keep_from_col..=keep_to_col {
                self.start_[new_num_col as usize] = new_num_nz + self.start_[col as usize] - keep_from_el;
                new_num_col += 1;
            }
            for el in keep_from_el..self.start_[(keep_to_col + 1) as usize] {
                self.index_[new_num_nz as usize] = self.index_[el as usize];
                self.value_[new_num_nz as usize] = self.value_[el as usize];
                new_num_nz += 1;
            }
            if keep_to_col >= col_dim - 1 {
                break;
            }
        }
        let nc = self.num_col_ as usize;
        self.start_[nc] = 0;
        self.start_[new_num_col as usize] = new_num_nz;
        self.start_.resize((new_num_col + 1) as usize, 0);
        self.index_.resize(new_num_nz as usize, 0);
        self.value_.resize(new_num_nz as usize, 0.0);
        self.num_col_ = new_num_col;
    }
    pub fn delete_rows(&mut self, index_collection: &HighsIndexCollection) {
        use crate::util::highs_utils::{limits, ok, update_out_in_index};
        debug_assert!(self.format_ok());
        debug_assert!(ok(index_collection));
        let mut from_k: HighsInt = 0;
        let mut to_k: HighsInt = 0;
        limits(index_collection, &mut from_k, &mut to_k);
        if from_k > to_k {
            return;
        }

        let mut delete_from_row: HighsInt = 0;
        let mut delete_to_row: HighsInt = 0;
        let mut keep_from_row: HighsInt = 0;
        let row_dim = self.num_row_;
        let mut keep_to_row: HighsInt;
        let mut current_set_entry: HighsInt;

        let mut new_index = vec![0 as HighsInt; self.num_row_ as usize];
        let mut new_num_row: HighsInt = 0;
        let mask = index_collection.is_mask_;
        let row_mask = &index_collection.mask_;
        if !mask {
            keep_to_row = -1;
            current_set_entry = 0;
            for k in from_k..=to_k {
                update_out_in_index(
                    index_collection,
                    &mut delete_from_row,
                    &mut delete_to_row,
                    &mut keep_from_row,
                    &mut keep_to_row,
                    &mut current_set_entry,
                );
                if k == from_k {
                    for row in 0..delete_from_row {
                        new_index[row as usize] = new_num_row;
                        new_num_row += 1;
                    }
                }
                for row in delete_from_row..=delete_to_row {
                    new_index[row as usize] = -1;
                }
                for row in keep_from_row..=keep_to_row {
                    new_index[row as usize] = new_num_row;
                    new_num_row += 1;
                }
                if keep_to_row >= row_dim - 1 {
                    break;
                }
            }
        } else {
            for row in 0..self.num_row_ as usize {
                if row_mask[row] != 0 {
                    new_index[row] = -1;
                } else {
                    new_index[row] = new_num_row;
                    new_num_row += 1;
                }
            }
        }
        let mut new_num_nz: HighsInt = 0;
        for col in 0..self.num_col_ as usize {
            let from_el = self.start_[col];
            self.start_[col] = new_num_nz;
            for el in from_el..self.start_[col + 1] {
                let row = self.index_[el as usize];
                let new_row = new_index[row as usize];
                if new_row >= 0 {
                    self.index_[new_num_nz as usize] = new_row;
                    self.value_[new_num_nz as usize] = self.value_[el as usize];
                    new_num_nz += 1;
                }
            }
        }
        let nc = self.num_col_ as usize;
        self.start_[nc] = new_num_nz;
        self.start_.resize(nc + 1, 0);
        self.index_.resize(new_num_nz as usize, 0);
        self.value_.resize(new_num_nz as usize, 0.0);
        self.num_row_ = new_num_row;
    }

    pub fn assess_start(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        use crate::io::highs_io::highs_log_user;
        use crate::lp_data::h_const::HighsLogType;
        let num_vec = self.num_vec();
        if self.start_[0] != 0 {
            highs_log_user(log_options, HighsLogType::kError, &format!("Matrix start[0] = {}, not 0\n", self.start_[0]));
            return HighsStatus::kError;
        }
        let num_nz = self.num_nz();
        for i_vec in 1..num_vec as usize {
            if self.start_[i_vec] < self.start_[i_vec - 1] {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "Matrix start[{}] = {} > {} = start[{}]\\n",
                        i_vec,
                        self.start_[i_vec],
                        self.start_[i_vec - 1],
                        i_vec - 1
                    ),
                );
                return HighsStatus::kError;
            }
            if self.start_[i_vec] > num_nz {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!("Matrix start[{}] = {} > {} = number of nonzeros\\n", i_vec, self.start_[i_vec], num_nz),
                );
                return HighsStatus::kError;
            }
        }
        HighsStatus::kOk
    }
    pub fn assess_index_bounds(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        use crate::io::highs_io::highs_log_user;
        use crate::lp_data::h_const::HighsLogType;
        let vec_dim = self.vec_dim();
        for i_el in 0..self.num_nz() as usize {
            if self.index_[i_el] < 0 || self.index_[i_el] >= vec_dim {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!("Matrix index[{}] = {} is not in legal range of [0, {})\\n", i_el, self.index_[i_el], vec_dim),
                );
                return HighsStatus::kError;
            }
        }
        HighsStatus::kOk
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
        let sum_duplicates = false;
        let small_matrix_value = if structure_only { 0.0 } else { options.small_matrix_value };
        let large_matrix_value =
            if structure_only { crate::lp_data::h_const::kHighsInf } else { options.large_matrix_value };
        self.assess_with_log_options(
            &options.log_options,
            small_matrix_value,
            large_matrix_value,
            sum_duplicates,
            None,
            None,
        )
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
        debug_assert!(self.format_ok());
        let vec_dim = self.vec_dim();
        let num_vec = self.num_vec();
        let partitioned = self.format_ == MatrixFormat::kRowwisePartitioned;
        crate::util::highs_matrix_utils::assess_matrix_partitioned(
            log_options,
            "HighsSparseMatrix",
            &self.name_.clone(),
            vec_dim,
            num_vec,
            partitioned,
            &mut self.start_,
            &mut self.p_end_,
            &mut self.index_,
            &mut self.value_,
            small_matrix_value,
            large_matrix_value,
            sum_duplicates,
            col_names,
            row_names,
        )
    }
    pub fn assess_structure(&mut self, options: &HighsOptions) -> HighsStatus {
        self.assess(options, true)
    }
    pub fn assess_extreme_values(&self, name: &str, options: &HighsOptions) -> HighsStatus {
        use crate::io::highs_io::{c_format_g, highs_log_user};
        use crate::lp_data::h_const::HighsLogType;
        // Returns kError if the matrix contains zeros or large values, and
        // kWarning if it contains small nonzero values, otherwise kOk
        let mut min_abs_value = 0.0;
        let mut max_abs_value = 0.0;
        if !self.has_extreme_values(
            options.small_matrix_value,
            options.large_matrix_value,
            &mut min_abs_value,
            &mut max_abs_value,
        ) {
            return HighsStatus::kOk;
        }
        let mut error_found = false;
        let mut warning_found = false;
        if min_abs_value <= options.small_matrix_value {
            warning_found = true;
            error_found = min_abs_value == 0.0;
            highs_log_user(
                &options.log_options,
                if error_found { HighsLogType::kError } else { HighsLogType::kWarning },
                &format!(
                    "Matrix {}has smallest |value| of {} at/below tolerance of {}\n",
                    name,
                    c_format_g(min_abs_value, 2),
                    c_format_g(options.small_matrix_value, 6)
                ),
            );
        }
        if max_abs_value >= options.large_matrix_value {
            error_found = true;
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "Matrix {}has largest |value| of {} at/above tolerance of {}\n",
                    name,
                    c_format_g(max_abs_value, 2),
                    c_format_g(options.large_matrix_value, 6)
                ),
            );
        }
        let num_values = self.value_.len() as HighsInt;
        crate::util::highs_utils::analyse_vector_values(
            Some(&options.log_options),
            "Extreme values in matrix",
            num_values,
            &self.value_,
            false,
            "",
        );
        debug_assert!(warning_found || error_found);
        if error_found { HighsStatus::kError } else { HighsStatus::kWarning }
    }
    pub fn has_extreme_values(
        &self,
        small_matrix_value: f64,
        large_matrix_value: f64,
        min_abs_value: &mut f64,
        max_abs_value: &mut f64,
    ) -> bool {
        *min_abs_value = crate::lp_data::h_const::kHighsInf;
        *max_abs_value = 0.0;
        for &v in &self.value_ {
            *min_abs_value = cxx_min(v.abs(), *min_abs_value);
            *max_abs_value = cxx_max(v.abs(), *max_abs_value);
        }
        !(*min_abs_value > small_matrix_value && *max_abs_value < large_matrix_value)
    }

    pub fn consider_col_scaling(&mut self, max_scale_factor_exponent: HighsInt, col_scale: &mut [f64]) {
        let log2 = 2.0f64.ln();
        let max_allow_scale = 2.0f64.powf(max_scale_factor_exponent as f64);
        let min_allow_scale = 1.0 / max_allow_scale;
        let min_allow_col_scale = min_allow_scale;
        let max_allow_col_scale = max_allow_scale;

        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                let mut col_max_value = 0.0f64;
                for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                    col_max_value = cxx_max(self.value_[i_el].abs(), col_max_value);
                }
                if col_max_value != 0.0 {
                    let mut col_scale_value = 1.0 / col_max_value;
                    col_scale_value = 2.0f64.powf((col_scale_value.ln() / log2 + 0.5).floor());
                    col_scale_value = cxx_min(cxx_max(min_allow_col_scale, col_scale_value), max_allow_col_scale);
                    col_scale[i_col] = col_scale_value;
                    for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                        self.value_[i_el] *= col_scale[i_col];
                    }
                } else {
                    col_scale[i_col] = 1.0;
                }
            }
        } else {
            debug_assert!(false);
        }
    }
    pub fn consider_row_scaling(&mut self, max_scale_factor_exponent: HighsInt, row_scale: &mut [f64]) {
        let log2 = 2.0f64.ln();
        let max_allow_scale = 2.0f64.powf(max_scale_factor_exponent as f64);
        let min_allow_scale = 1.0 / max_allow_scale;
        let min_allow_row_scale = min_allow_scale;
        let max_allow_row_scale = max_allow_scale;

        if self.is_rowwise() {
            for i_row in 0..self.num_row_ as usize {
                let mut row_max_value = 0.0f64;
                for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                    row_max_value = cxx_max(self.value_[i_el].abs(), row_max_value);
                }
                if row_max_value != 0.0 {
                    let mut row_scale_value = 1.0 / row_max_value;
                    row_scale_value = 2.0f64.powf((row_scale_value.ln() / log2 + 0.5).floor());
                    row_scale_value = cxx_min(cxx_max(min_allow_row_scale, row_scale_value), max_allow_row_scale);
                    row_scale[i_row] = row_scale_value;
                    for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                        self.value_[i_el] *= row_scale[i_row];
                    }
                } else {
                    row_scale[i_row] = 1.0;
                }
            }
        } else {
            debug_assert!(false);
        }
    }
    pub fn scale_col(&mut self, col: HighsInt, col_scale: f64) {
        debug_assert!(self.format_ok() && col >= 0 && col < self.num_col_ && col_scale != 0.0);
        if self.is_colwise() {
            for i_el in self.start_[col as usize] as usize..self.start_[col as usize + 1] as usize {
                self.value_[i_el] *= col_scale;
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                    if self.index_[i_el] == col {
                        self.value_[i_el] *= col_scale;
                    }
                }
            }
        }
    }
    pub fn scale_row(&mut self, row: HighsInt, row_scale: f64) {
        debug_assert!(self.format_ok() && row >= 0 && row < self.num_row_ && row_scale != 0.0);
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                    if self.index_[i_el] == row {
                        self.value_[i_el] *= row_scale;
                    }
                }
            }
        } else {
            for i_el in self.start_[row as usize] as usize..self.start_[row as usize + 1] as usize {
                self.value_[i_el] *= row_scale;
            }
        }
    }
    pub fn apply_scale(&mut self, scale: &HighsScale) {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                    let i_row = self.index_[i_el] as usize;
                    self.value_[i_el] *= scale.col[i_col] * scale.row[i_row];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                    let i_col = self.index_[i_el] as usize;
                    self.value_[i_el] *= scale.col[i_col] * scale.row[i_row];
                }
            }
        }
    }
    pub fn apply_row_scale(&mut self, scale: &HighsScale) {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                    self.value_[i_el] *= scale.row[self.index_[i_el] as usize];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                    self.value_[i_el] *= scale.row[i_row];
                }
            }
        }
    }
    pub fn apply_col_scale(&mut self, scale: &HighsScale) {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                    self.value_[i_el] *= scale.col[i_col];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                    self.value_[i_el] *= scale.col[self.index_[i_el] as usize];
                }
            }
        }
    }
    pub fn unapply_scale(&mut self, scale: &HighsScale) {
        debug_assert!(self.format_ok());
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                    let i_row = self.index_[i_el] as usize;
                    self.value_[i_el] /= scale.col[i_col] * scale.row[i_row];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in self.start_[i_row] as usize..self.start_[i_row + 1] as usize {
                    let i_col = self.index_[i_el] as usize;
                    self.value_[i_el] /= scale.col[i_col] * scale.row[i_row];
                }
            }
        }
    }

    pub fn create_slice(&mut self, matrix: &HighsSparseMatrix, from_col: HighsInt, to_col: HighsInt) {
        debug_assert!(matrix.format_ok() && matrix.is_colwise() && self.format_ok());
        let num_row = matrix.num_row_;
        let a_start = &matrix.start_;
        let slice_num_col = to_col + 1 - from_col;
        let slice_num_nz = a_start[(to_col + 1) as usize] - a_start[from_col as usize];
        self.start_.resize((slice_num_col + 1) as usize, 0);
        self.index_.resize(slice_num_nz as usize, 0);
        self.value_.resize(slice_num_nz as usize, 0.0);
        let from_col_start = a_start[from_col as usize];
        for i_col in from_col..to_col + 1 {
            self.start_[(i_col - from_col) as usize] = a_start[i_col as usize] - from_col_start;
        }
        self.start_[slice_num_col as usize] = slice_num_nz;
        for i_el in a_start[from_col as usize]..a_start[(to_col + 1) as usize] {
            self.index_[(i_el - from_col_start) as usize] = matrix.index_[i_el as usize];
            self.value_[(i_el - from_col_start) as usize] = matrix.value_[i_el as usize];
        }
        self.num_col_ = slice_num_col;
        self.num_row_ = num_row;
        self.format_ = MatrixFormat::kColwise;
    }
    pub fn create_colwise(&mut self, matrix: &HighsSparseMatrix) {
        debug_assert!(matrix.format_ok() && matrix.is_rowwise() && self.format_ok());
        let num_col = matrix.num_col_;
        let num_row = matrix.num_row_;
        let num_nz = matrix.num_nz();
        let ar_start = &matrix.start_;
        let ar_index = &matrix.index_;
        let ar_value = &matrix.value_;
        let mut a_end = vec![0 as HighsInt; num_col as usize];
        self.start_.resize((num_col + 1) as usize, 0);
        for i_row in 0..num_row as usize {
            for i_el in ar_start[i_row] as usize..ar_start[i_row + 1] as usize {
                a_end[ar_index[i_el] as usize] += 1;
            }
        }
        self.start_[0] = 0;
        for i_col in 0..num_col as usize {
            self.start_[i_col + 1] = self.start_[i_col] + a_end[i_col];
            a_end[i_col] = self.start_[i_col];
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
        for i_row in 0..num_row as usize {
            for i_el in ar_start[i_row] as usize..ar_start[i_row + 1] as usize {
                let i_col = ar_index[i_el] as usize;
                let i_to_el = a_end[i_col] as usize;
                a_end[i_col] += 1;
                self.index_[i_to_el] = i_row as HighsInt;
                self.value_[i_to_el] = ar_value[i_el];
            }
        }
        self.format_ = MatrixFormat::kColwise;
        self.num_col_ = num_col;
        self.num_row_ = num_row;
    }
    pub fn create_rowwise(&mut self, matrix: &HighsSparseMatrix) {
        debug_assert!(matrix.format_ok() && matrix.is_colwise() && self.format_ok());
        let num_col = matrix.num_col_;
        let num_row = matrix.num_row_;
        let num_nz = matrix.num_nz();
        let a_start = &matrix.start_;
        let a_index = &matrix.index_;
        let a_value = &matrix.value_;
        let mut ar_end = vec![0 as HighsInt; num_row as usize];
        self.start_.resize((num_row + 1) as usize, 0);
        for i_col in 0..num_col as usize {
            for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                ar_end[a_index[i_el] as usize] += 1;
            }
        }
        self.start_[0] = 0;
        for i_row in 0..num_row as usize {
            self.start_[i_row + 1] = self.start_[i_row] + ar_end[i_row];
            ar_end[i_row] = self.start_[i_row];
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
        for i_col in 0..num_col as usize {
            for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[i_el] as usize;
                let i_to_el = ar_end[i_row] as usize;
                ar_end[i_row] += 1;
                self.index_[i_to_el] = i_col as HighsInt;
                self.value_[i_to_el] = a_value[i_el];
            }
        }
        self.format_ = MatrixFormat::kRowwise;
        self.num_col_ = num_col;
        self.num_row_ = num_row;
    }

    pub fn alpha_product_plus_y(&self, alpha: f64, x: &[f64], y: &mut Vec<f64>, transpose: bool) {
        let (s, ix, v) = (&self.start_, &self.index_, &self.value_);
        if self.is_colwise() {
            if transpose {
                for i_col in 0..self.num_col_ as usize {
                    for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                        y[i_col] += alpha * v[i_el] * x[ix[i_el] as usize];
                    }
                }
            } else {
                for i_col in 0..self.num_col_ as usize {
                    for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                        y[ix[i_el] as usize] += alpha * v[i_el] * x[i_col];
                    }
                }
            }
        } else if transpose {
            for i_row in 0..self.num_row_ as usize {
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    y[ix[i_el] as usize] += alpha * v[i_el] * x[i_row];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    y[i_row] += alpha * v[i_el] * x[ix[i_el] as usize];
                }
            }
        }
    }
    pub fn product(&self, result: &mut Vec<f64>, x: &[f64]) {
        debug_assert!(self.format_ok() && x.len() as HighsInt >= self.num_col_);
        result.clear();
        result.resize(self.num_row_ as usize, 0.0);
        let (s, ix, v) = (&self.start_, &self.index_, &self.value_);
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                    result[ix[i_el] as usize] += x[i_col] * v[i_el];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    result[i_row] += x[ix[i_el] as usize] * v[i_el];
                }
            }
        }
    }
    pub fn product_transpose(&self, result: &mut Vec<f64>, x: &[f64]) {
        debug_assert!(self.format_ok() && x.len() as HighsInt >= self.num_row_);
        result.clear();
        result.resize(self.num_col_ as usize, 0.0);
        let (s, ix, v) = (&self.start_, &self.index_, &self.value_);
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                    result[i_col] += x[ix[i_el] as usize] * v[i_el];
                }
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    result[ix[i_el] as usize] += x[i_row] * v[i_el];
                }
            }
        }
    }
    pub fn product_quad(&self, result: &mut Vec<f64>, x: &[f64], debug_report: HighsInt) {
        debug_assert!(self.format_ok() && x.len() as HighsInt >= self.num_col_);
        result.clear();
        result.resize(self.num_row_ as usize, 0.0);
        let (s, ix, v) = (&self.start_, &self.index_, &self.value_);
        if self.is_colwise() {
            let mut value = vec![HighsCDouble::new(0.0); self.num_row_ as usize];
            for i_col in 0..self.num_col_ as usize {
                for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                    value[ix[i_el] as usize] += HighsCDouble::new(x[i_col]) * v[i_el];
                }
            }
            for i_row in 0..self.num_row_ as usize {
                result[i_row] = value[i_row].to_f64();
            }
        } else {
            for i_row in 0..self.num_row_ as usize {
                let mut value = HighsCDouble::new(0.0);
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    value += HighsCDouble::new(x[ix[i_el] as usize]) * v[i_el];
                }
                result[i_row] = value.to_f64();
            }
        }
    }
    /// `productTransposeQuad(result_value, x, debug_report)`
    pub fn product_transpose_quad(&self, result_value: &mut Vec<f64>, x: &[f64], debug_report: HighsInt) {
        debug_assert!(self.format_ok() && x.len() as HighsInt >= self.num_row_);
        result_value.clear();
        result_value.resize(self.num_col_ as usize, 0.0);
        let (s, ix, v) = (&self.start_, &self.index_, &self.value_);
        if self.is_colwise() {
            for i_col in 0..self.num_col_ as usize {
                let mut value = HighsCDouble::new(0.0);
                for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                    // double * double, then added to the HighsCDouble
                    value += x[ix[i_el] as usize] * v[i_el];
                }
                result_value[i_col] = value.to_f64();
            }
        } else {
            let mut value = vec![HighsCDouble::new(0.0); self.num_col_ as usize];
            for i_row in 0..self.num_row_ as usize {
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    value[ix[i_el] as usize] += x[i_row] * v[i_el];
                }
            }
            for i_col in 0..self.num_col_ as usize {
                result_value[i_col] = value[i_col].to_f64();
            }
        }
    }
    /// `productTransposeQuad(result_value, result_index, HVector x, debug_report)`
    pub fn product_transpose_quad_sparse(
        &self,
        result_value: &mut Vec<f64>,
        result_index: &mut Vec<HighsInt>,
        x: &HVector,
        debug_report: HighsInt,
    ) {
        use crate::lp_data::h_const::kHighsTiny;
        if debug_report >= kDebugReportAll {
            println!("\\nHighsSparseMatrix::productTranspose:");
        }
        let (s, ix, v) = (&self.start_, &self.index_, &self.value_);
        if self.is_colwise() {
            result_value.reserve(self.num_col_ as usize);
            result_index.reserve(self.num_col_ as usize);
            for i_col in 0..self.num_col_ as usize {
                let mut value = HighsCDouble::new(0.0);
                for i_el in s[i_col] as usize..s[i_col + 1] as usize {
                    value += x.array[ix[i_el] as usize] * v[i_el];
                }
                if value.abs() - kHighsTiny > 0.0 {
                    result_value.push(value.to_f64());
                    result_index.push(i_col as HighsInt);
                }
            }
        } else {
            let mut sum = HighsSparseVectorSum::new(self.num_col_);
            for i_row in 0..self.num_row_ as usize {
                let multiplier = x.array[i_row];
                for i_el in s[i_row] as usize..s[i_row + 1] as usize {
                    sum.add(ix[i_el], multiplier * v[i_el]);
                }
            }
            if debug_report >= kDebugReportAll {
                let mut report_sum = HighsSparseVectorSum::new(self.num_col_);
                for i_row in 0..self.num_row_ {
                    let multiplier = x.array[i_row as usize];
                    if debug_report == kDebugReportAll || debug_report == i_row {
                        self.debug_report_row_price_sum(i_row, multiplier, s[i_row as usize + 1], &mut report_sum);
                    }
                }
            }
            sum.cleanup(|_, x| x.abs() <= kHighsTiny);
            *result_index = std::mem::take(&mut sum.nonzeroinds);
            let result_num_nz = result_index.len();
            result_value.reserve(result_num_nz);
            for i in 0..result_num_nz {
                result_value.push(sum.get_value(result_index[i]));
            }
        }
    }

    // Methods for PRICE, including the creation and updating of the
    // partitioned row-wise matrix
    pub fn create_rowwise_partitioned(&mut self, matrix: &HighsSparseMatrix, in_partition: Option<&[i8]>) {
        debug_assert!(matrix.format_ok() && matrix.is_colwise() && self.format_ok());
        let all_in_partition = in_partition.is_none();
        let in_p = |i_col: usize| all_in_partition || in_partition.unwrap()[i_col] != 0;

        let num_col = matrix.num_col_;
        let num_row = matrix.num_row_;
        let num_nz = matrix.num_nz();
        let a_start = &matrix.start_;
        let a_index = &matrix.index_;
        let a_value = &matrix.value_;

        let mut ar_end = vec![0 as HighsInt; num_row as usize];
        self.start_.resize((num_row + 1) as usize, 0);
        self.p_end_.clear();
        self.p_end_.resize(num_row as usize, 0);
        for i_col in 0..num_col as usize {
            if in_p(i_col) {
                for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                    self.p_end_[a_index[i_el] as usize] += 1;
                }
            } else {
                for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                    ar_end[a_index[i_el] as usize] += 1;
                }
            }
        }
        self.start_[0] = 0;
        for i_row in 0..num_row as usize {
            self.start_[i_row + 1] = self.start_[i_row] + self.p_end_[i_row] + ar_end[i_row];
        }
        for i_row in 0..num_row as usize {
            ar_end[i_row] = self.start_[i_row] + self.p_end_[i_row];
            self.p_end_[i_row] = self.start_[i_row];
        }
        self.index_.resize(num_nz as usize, 0);
        self.value_.resize(num_nz as usize, 0.0);
        for i_col in 0..num_col as usize {
            if in_p(i_col) {
                for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                    let i_row = a_index[i_el] as usize;
                    let i_to_el = self.p_end_[i_row] as usize;
                    self.p_end_[i_row] += 1;
                    self.index_[i_to_el] = i_col as HighsInt;
                    self.value_[i_to_el] = a_value[i_el];
                }
            } else {
                for i_el in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                    let i_row = a_index[i_el] as usize;
                    let i_to_el = ar_end[i_row] as usize;
                    ar_end[i_row] += 1;
                    self.index_[i_to_el] = i_col as HighsInt;
                    self.value_[i_to_el] = a_value[i_el];
                }
            }
        }
        self.format_ = MatrixFormat::kRowwisePartitioned;
        self.num_col_ = num_col;
        self.num_row_ = num_row;
    }
    pub fn debug_partition_ok(&self, in_partition: &[i8]) -> bool {
        debug_assert!(self.format_ == MatrixFormat::kRowwisePartitioned);
        for i_row in 0..self.num_row_ as usize {
            for i_el in self.start_[i_row] as usize..self.p_end_[i_row] as usize {
                if in_partition[self.index_[i_el] as usize] == 0 {
                    return false;
                }
            }
            for i_el in self.p_end_[i_row] as usize..self.start_[i_row + 1] as usize {
                if in_partition[self.index_[i_el] as usize] != 0 {
                    return false;
                }
            }
        }
        true
    }
    pub fn price_by_column(&self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        use crate::lp_data::h_const::kHighsTiny;
        debug_assert!(self.is_colwise());
        if debug_report >= kDebugReportAll {
            println!("\\nHighsSparseMatrix::priceByColumn:");
        }
        let num_col = self.num_col_;
        let start = &self.start_[..];
        let index = &self.index_[..];
        let value = &self.value_[..];
        let column_array = &column.array[..];
        let result_array = &mut result.array[..];
        let result_index = &mut result.index[..];
        let mut result_count: HighsInt = 0;
        let mut i_col: HighsInt = 0;
        if !quad_precision {
            // Two columns at a time: each dot product adds its terms in the
            // order of its column, exactly as one at a time
            while i_col + 1 < num_col {
                let c = i_col as usize;
                let start0 = start[c];
                let start1 = start[c + 1];
                let end1 = start[c + 2];
                let both = (start1 - start0).min(end1 - start1);
                let mut value0 = 0.0f64;
                let mut value1 = 0.0f64;
                for k in 0..both {
                    value0 += column_array[index[(start0 + k) as usize] as usize] * value[(start0 + k) as usize];
                    value1 += column_array[index[(start1 + k) as usize] as usize] * value[(start1 + k) as usize];
                }
                for i_el in (start0 + both) as usize..start1 as usize {
                    value0 += column_array[index[i_el] as usize] * value[i_el];
                }
                for i_el in (start1 + both) as usize..end1 as usize {
                    value1 += column_array[index[i_el] as usize] * value[i_el];
                }
                // Whether a column is nonzero is hard to predict, so the result is
                // stored without branches: a value that is too small leaves the
                // entry as it was, and an index is kept by counting it
                let keep0 = value0.abs() > kHighsTiny;
                let keep1 = value1.abs() > kHighsTiny;
                result_array[c] = if keep0 { value0 } else { result_array[c] };
                result_array[c + 1] = if keep1 { value1 } else { result_array[c + 1] };
                result_index[result_count as usize] = i_col;
                result_count += keep0 as HighsInt;
                result_index[result_count as usize] = i_col + 1;
                result_count += keep1 as HighsInt;
                i_col += 2;
            }
        }
        while i_col < num_col {
            let c = i_col as usize;
            let col_value;
            if quad_precision {
                let mut quad_value = HighsCDouble::new(0.0);
                for i_el in start[c] as usize..start[c + 1] as usize {
                    quad_value += column_array[index[i_el] as usize] * value[i_el];
                }
                col_value = quad_value.to_f64();
            } else {
                let mut v = 0.0f64;
                for i_el in start[c] as usize..start[c + 1] as usize {
                    v += column_array[index[i_el] as usize] * value[i_el];
                }
                col_value = v;
            }
            if col_value.abs() > kHighsTiny {
                result_array[c] = col_value;
                result_index[result_count as usize] = i_col;
                result_count += 1;
            }
            i_col += 1;
        }
        result.count = result_count;
    }
    pub fn price_by_row(&self, quad_precision: bool, result: &mut HVector, column: &HVector, debug_report: HighsInt) {
        use crate::lp_data::h_const::kHighsInf;
        debug_assert!(self.is_rowwise());
        if debug_report >= kDebugReportAll {
            println!("\\nHighsSparseMatrix::priceByRow:");
        }
        // Vanilla hyper-sparse row-wise PRICE (debug_report defaults to off
        // in the C++ call)
        let expected_density = -kHighsInf;
        let from_index: HighsInt = 0;
        let switch_density = kHighsInf;
        self.price_by_row_with_switch(quad_precision, result, column, expected_density, from_index, switch_density, kDebugReportOff);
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
        use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
        debug_assert!(self.is_rowwise());
        let mut sum = HighsSparseVectorSum::default();
        if quad_precision {
            sum.set_dimension(self.num_col_);
        }
        if debug_report >= kDebugReportAll {
            println!("\\nHighsSparseMatrix::priceByRowWithSwitch");
        }
        let mut next_index = from_index;
        debug_assert!(result.size == self.num_col_);
        debug_assert!(result.index.len() as HighsInt == self.num_col_);
        let partitioned = self.format_ == MatrixFormat::kRowwisePartitioned;
        if expected_density <= kHyperPriceDensity {
            let inv_num_col = 1.0 / self.num_col_ as f64;
            let mut result_count = result.count;
            for ix in next_index..column.count {
                let i_row = column.index[ix as usize] as usize;
                let to_i_el = if partitioned { self.p_end_[i_row] } else { self.start_[i_row + 1] };
                let row_num_nz = to_i_el - self.start_[i_row];
                let local_density = (1.0 * result_count as f64) * inv_num_col;
                let switch_to_dense = result_count + row_num_nz >= self.num_col_ || local_density > switch_density;
                if switch_to_dense {
                    break;
                }
                let multiplier = column.array[i_row];
                if debug_report == kDebugReportAll || debug_report == i_row as HighsInt {
                    self.debug_report_row_price(i_row as HighsInt, multiplier, to_i_el, &result.array);
                }
                if multiplier != 0.0 {
                    if quad_precision {
                        for i_el in self.start_[i_row] as usize..to_i_el as usize {
                            sum.add(self.index_[i_el], multiplier * self.value_[i_el]);
                        }
                    } else {
                        let index = &self.index_[..];
                        let value = &self.value_[..];
                        let result_array = &mut result.array[..];
                        let result_index = &mut result.index[..];
                        for i_el in self.start_[i_row] as usize..to_i_el as usize {
                            let i_col = index[i_el];
                            let value0 = result_array[i_col as usize];
                            let value1 = value0 + multiplier * value[i_el];
                            if value0 == 0.0 {
                                result_index[result_count as usize] = i_col;
                                result_count += 1;
                            }
                            result_array[i_col as usize] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
                        }
                    }
                }
                next_index = ix + 1;
            }
            result.count = result_count;
        }
        if quad_precision {
            sum.cleanup(|_, x| x.abs() <= kHighsTiny);
        }
        if next_index < column.count {
            // PRICE is not complete: finish without maintaining nonzeros of result
            if quad_precision {
                let mut result_array = std::mem::take(&mut sum.values);
                self.price_by_row_dense_result_quad(&mut result_array, column, next_index, kDebugReportOff);
                result.count = 0;
                for i_col in 0..self.num_col_ as usize {
                    let value1 = result_array[i_col].to_f64();
                    if value1.abs() < kHighsTiny {
                        result.array[i_col] = 0.0;
                    } else {
                        result.array[i_col] = value1;
                        result.index[result.count as usize] = i_col as HighsInt;
                        result.count += 1;
                    }
                }
            } else {
                self.price_by_row_dense_result(&mut result.array, column, next_index, kDebugReportOff);
                let num_col = self.num_col_ as usize;
                let mut result_count: HighsInt = 0;
                // Keep an index by counting it. Zero tiny entries separately so
                // the compiler can vectorize that pass and avoid a branch per column.
                let result_array = &mut result.array[..num_col];
                let result_index = &mut result.index[..];
                for i_col in 0..num_col {
                    result_index[result_count as usize] = i_col as HighsInt;
                    result_count += (!(result_array[i_col].abs() < kHighsTiny)) as HighsInt;
                }
                for value in result_array.iter_mut() {
                    let v = *value;
                    *value = if v.abs() < kHighsTiny { 0.0 } else { v };
                }
                result.count = result_count;
            }
        } else if quad_precision {
            result.index = std::mem::take(&mut sum.nonzeroinds);
            let result_num_nz = result.index.len() as HighsInt;
            result.index.resize(self.num_col_ as usize, 0);
            result.count = result_num_nz;
            for i in 0..result_num_nz as usize {
                let i_row = result.index[i];
                result.array[i_row as usize] = sum.get_value(i_row);
            }
        } else {
            // PRICE is complete maintaining nonzeros of result
            result.tight();
        }
    }
    pub fn update(&mut self, var_in: HighsInt, var_out: HighsInt, matrix: &HighsSparseMatrix) {
        debug_assert!(matrix.format_ == MatrixFormat::kColwise);
        debug_assert!(self.format_ == MatrixFormat::kRowwisePartitioned);
        if var_in < self.num_col_ {
            for i_el in matrix.start_[var_in as usize] as usize..matrix.start_[var_in as usize + 1] as usize {
                let i_row = matrix.index_[i_el] as usize;
                let mut i_find = self.start_[i_row] as usize;
                self.p_end_[i_row] -= 1;
                let i_swap = self.p_end_[i_row] as usize;
                while self.index_[i_find] != var_in {
                    i_find += 1;
                }
                self.index_.swap(i_find, i_swap);
                self.value_.swap(i_find, i_swap);
            }
        }
        if var_out < self.num_col_ {
            for i_el in matrix.start_[var_out as usize] as usize..matrix.start_[var_out as usize + 1] as usize {
                let i_row = matrix.index_[i_el] as usize;
                let mut i_find = self.p_end_[i_row] as usize;
                let i_swap = self.p_end_[i_row] as usize;
                self.p_end_[i_row] += 1;
                while self.index_[i_find] != var_out {
                    i_find += 1;
                }
                self.index_.swap(i_find, i_swap);
                self.value_.swap(i_find, i_swap);
            }
        }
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
        crate::util::highs_matrix_utils::legal_matrix_dimensions(
            log_options,
            "HighsSparseMatrix",
            &self.name_,
            self.num_vec(),
            self.format_ == MatrixFormat::kRowwisePartitioned,
            &self.start_,
            &self.p_end_,
            &self.index_,
            &self.value_,
        )
    }
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        let num_vec = self.num_vec();
        let partitioned = self.format_ == MatrixFormat::kRowwisePartitioned;
        crate::util::highs_matrix_utils::trim_matrix_dimensions(
            log_options,
            "HighsSparseMatrix",
            &self.name_,
            num_vec,
            partitioned,
            &mut self.start_,
            &mut self.p_end_,
            &mut self.index_,
            &mut self.value_,
        )
    }

    // private in C++
    fn price_by_row_dense_result(&self, result: &mut Vec<f64>, column: &HVector, from_index: HighsInt, debug_report: HighsInt) {
        use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
        debug_assert!(self.is_rowwise());
        let row_end: &[HighsInt] =
            if self.format_ == MatrixFormat::kRowwisePartitioned { &self.p_end_[..] } else { &self.start_[1..] };
        for ix in from_index..column.count {
            let i_row = column.index[ix as usize] as usize;
            let multiplier = column.array[i_row];
            let to_i_el = row_end[i_row];
            if debug_report == kDebugReportAll || debug_report == i_row as HighsInt {
                self.debug_report_row_price(i_row as HighsInt, multiplier, to_i_el, result);
            }
            let start = self.start_[i_row] as usize;
            let end = (to_i_el as usize).max(start);
            let (idx, val) = (&self.index_[start..end], &self.value_[start..end]);
            // The C++ pairs the updates within a row in the two lanes of SSE2
            // registers: a row has distinct columns, so each column still sees
            // the same row order and tiny-value test after every add. Each lane
            // computes exactly what the scalar update does, so safe scalar code
            // taking the entries in pairs gives the same result. Slicing the row
            // once leaves only the bounds checks on `result`.
            let (pair_idx, pair_val) = (idx.chunks_exact(2), val.chunks_exact(2));
            let (rest_idx, rest_val) = (pair_idx.remainder(), pair_val.remainder());
            for (i, v) in pair_idx.zip(pair_val) {
                let (a, b) = (i[0] as usize, i[1] as usize);
                debug_assert!(a != b);
                let sum_a = result[a] + multiplier * v[0];
                let sum_b = result[b] + multiplier * v[1];
                result[a] = if sum_a.abs() < kHighsTiny { kHighsZero } else { sum_a };
                result[b] = if sum_b.abs() < kHighsTiny { kHighsZero } else { sum_b };
            }
            for (&i_col, &x) in rest_idx.iter().zip(rest_val) {
                let i_col = i_col as usize;
                let value1 = result[i_col] + multiplier * x;
                result[i_col] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
            }
        }
    }
    fn price_by_row_dense_result_quad(
        &self,
        result: &mut Vec<HighsCDouble>,
        column: &HVector,
        from_index: HighsInt,
        debug_report: HighsInt,
    ) {
        use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
        debug_assert!(self.is_rowwise());
        let partitioned = self.format_ == MatrixFormat::kRowwisePartitioned;
        for ix in from_index..column.count {
            let i_row = column.index[ix as usize] as usize;
            let multiplier = column.array[i_row];
            let to_i_el = if partitioned { self.p_end_[i_row] } else { self.start_[i_row + 1] };
            for i_el in self.start_[i_row] as usize..to_i_el as usize {
                let i_col = self.index_[i_el] as usize;
                let value0 = result[i_col];
                let value1 = value0 + multiplier * self.value_[i_el];
                result[i_col] = if value1.to_f64().abs() < kHighsTiny { HighsCDouble::new(kHighsZero) } else { value1 };
            }
        }
    }
    fn debug_report_row_price(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, result: &[f64]) {
        use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
        if self.start_[i_row as usize] >= to_i_el {
            return;
        }
        print!("Row {}: value = {:11.4e}", i_row, multiplier);
        let mut num_print = 0;
        for i_el in self.start_[i_row as usize] as usize..to_i_el as usize {
            let i_col = self.index_[i_el];
            let value1 = result[i_col as usize] + multiplier * self.value_[i_el];
            let value2 = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
            if num_print % 5 == 0 {
                println!();
            }
            print!("[{:4} {:11.4e}] ", i_col, value2);
            num_print += 1;
        }
        println!();
    }
    fn debug_report_row_price_quad(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, result: &[HighsCDouble]) {
        use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
        if self.start_[i_row as usize] >= to_i_el {
            return;
        }
        print!("Row {}: value = {:11.4e}", i_row, multiplier);
        let mut num_print = 0;
        for i_el in self.start_[i_row as usize] as usize..to_i_el as usize {
            let i_col = self.index_[i_el];
            let value1 = result[i_col as usize].to_f64() + multiplier * self.value_[i_el];
            let value2 = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
            if num_print % 5 == 0 {
                println!();
            }
            print!("[{:4} {:11.4e}] ", i_col, value2);
            num_print += 1;
        }
        println!();
    }
    fn debug_report_row_price_sum(&self, i_row: HighsInt, multiplier: f64, to_i_el: HighsInt, sum: &mut HighsSparseVectorSum) {
        if self.start_[i_row as usize] >= to_i_el {
            return;
        }
        if multiplier == 0.0 {
            return;
        }
        print!("Row {}: value = {:11.4e}", i_row, multiplier);
        let mut num_print = 0;
        for i_el in self.start_[i_row as usize] as usize..to_i_el as usize {
            let i_col = self.index_[i_el];
            sum.add(i_col, multiplier * self.value_[i_el]);
            if num_print % 5 == 0 {
                println!();
            }
            print!("[{:4} {:11.4e}] ", i_col, sum.get_value(i_col));
            num_print += 1;
        }
        println!();
    }
}

/// `std::max(a, b)`: `a < b ? b : a`
#[inline(always)]
fn cxx_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min(a, b)`: `b < a ? b : a`
#[inline(always)]
fn cxx_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
