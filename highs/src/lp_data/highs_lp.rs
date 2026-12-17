//! Port of `highs/lp_data/HighsLp.h`, `highs/lp_data/HighsLp.cpp`.
//!
//! HighsLp.cpp also defines the methods of `HighsLpMods` and `HighsNameHash`
//! (declared in HStruct.h); they are here.

use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::*;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::HighsIndexCollection;

#[derive(Clone, Debug)]
pub struct HighsLp {
    // Model data
    pub num_col_: HighsInt,
    pub num_row_: HighsInt,

    pub col_cost_: Vec<f64>,
    pub col_lower_: Vec<f64>,
    pub col_upper_: Vec<f64>,
    pub row_lower_: Vec<f64>,
    pub row_upper_: Vec<f64>,

    pub a_matrix_: HighsSparseMatrix,

    pub sense_: ObjSense,
    pub offset_: f64,

    pub model_name_: String,
    pub origin_name_: String,
    pub objective_name_: String,

    pub col_name_prefix_: String,
    pub row_name_prefix_: String,
    pub col_name_suffix_: HighsInt,
    pub row_name_suffix_: HighsInt,

    pub col_names_: Vec<String>,
    pub row_names_: Vec<String>,

    pub integrality_: Vec<HighsVarType>,

    pub col_hash_: HighsNameHash,
    pub row_hash_: HighsNameHash,

    pub scale_: HighsScale,
    pub is_scaled_: bool,
    pub is_moved_: bool,
    pub cost_row_location_: HighsInt,
    pub has_infinite_cost_: bool,
    pub fme_obj_col_: HighsInt,
    pub mods_: HighsLpMods,
}

impl Default for HighsLp {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for HighsLp {
    /// `HighsLp::operator==`
    fn eq(&self, lp: &HighsLp) -> bool {
        self.equal_but_for_names(lp) && self.equal_names(lp)
    }
}

impl HighsLp {
    pub fn new() -> HighsLp {
        let mut lp = HighsLp {
            num_col_: 0,
            num_row_: 0,
            col_cost_: Vec::new(),
            col_lower_: Vec::new(),
            col_upper_: Vec::new(),
            row_lower_: Vec::new(),
            row_upper_: Vec::new(),
            a_matrix_: HighsSparseMatrix::default(),
            sense_: ObjSense::kMinimize,
            offset_: 0.0,
            model_name_: String::new(),
            origin_name_: String::new(),
            objective_name_: String::new(),
            col_name_prefix_: String::new(),
            row_name_prefix_: String::new(),
            col_name_suffix_: 0,
            row_name_suffix_: 0,
            col_names_: Vec::new(),
            row_names_: Vec::new(),
            integrality_: Vec::new(),
            col_hash_: HighsNameHash::default(),
            row_hash_: HighsNameHash::default(),
            scale_: HighsScale::default(),
            is_scaled_: false,
            is_moved_: false,
            cost_row_location_: -1,
            has_infinite_cost_: false,
            fme_obj_col_: -1,
            mods_: HighsLpMods::default(),
        };
        lp.clear();
        lp.a_matrix_.name_ = "HighsLp::a_matrix_".to_string();
        lp
    }

    pub fn equal_but_for_names(&self, lp: &HighsLp) -> bool {
        let mut equal = self.equal_but_for_scaling_and_names(lp);
        equal = self.equal_scaling(lp) && equal;
        equal
    }
    pub fn equal_but_for_scaling_and_names(&self, lp: &HighsLp) -> bool {
        let equal_vectors = self.equal_vectors(lp);
        let equal_matrix = self.a_matrix_ == lp.a_matrix_;
        #[cfg(debug_assertions)]
        if !equal_matrix {
            print!("HighsLp::equalButForNames: Unequal matrix\n");
        }
        equal_vectors && equal_matrix
    }
    pub fn equal_vectors(&self, lp: &HighsLp) -> bool {
        let mut equal_vectors = true;
        equal_vectors = self.num_col_ == lp.num_col_ && equal_vectors;
        equal_vectors = self.num_row_ == lp.num_row_ && equal_vectors;
        equal_vectors = self.sense_ == lp.sense_ && equal_vectors;
        equal_vectors = self.offset_ == lp.offset_ && equal_vectors;
        equal_vectors = self.model_name_ == lp.model_name_ && equal_vectors;
        equal_vectors = self.col_cost_ == lp.col_cost_ && equal_vectors;
        equal_vectors = self.col_upper_ == lp.col_upper_ && equal_vectors;
        equal_vectors = self.col_lower_ == lp.col_lower_ && equal_vectors;
        equal_vectors = self.row_upper_ == lp.row_upper_ && equal_vectors;
        equal_vectors = self.row_lower_ == lp.row_lower_ && equal_vectors;
        #[cfg(debug_assertions)]
        if !equal_vectors {
            print!("HighsLp::equalButForNames: Unequal vectors\n");
        }
        equal_vectors
    }
    pub fn equal_names(&self, lp: &HighsLp) -> bool {
        let mut equal = true;
        equal = self.objective_name_ == lp.objective_name_ && equal;
        equal = self.row_names_ == lp.row_names_ && equal;
        equal = self.col_names_ == lp.col_names_ && equal;
        equal
    }
    pub fn equal_scaling(&self, lp: &HighsLp) -> bool {
        let mut equal = true;
        equal = self.scale_.strategy == lp.scale_.strategy && equal;
        equal = self.scale_.has_scaling == lp.scale_.has_scaling && equal;
        equal = self.scale_.num_col == lp.scale_.num_col && equal;
        equal = self.scale_.num_row == lp.scale_.num_row && equal;
        equal = self.scale_.cost == lp.scale_.cost && equal;
        equal = self.scale_.col == lp.scale_.col && equal;
        equal = self.scale_.row == lp.scale_.row && equal;
        #[cfg(debug_assertions)]
        if !equal {
            print!("HighsLp::equalScaling: Unequal scaling\n");
        }
        equal
    }
    pub fn is_mip(&self) -> bool {
        if !self.integrality_.is_empty() {
            debug_assert!(self.integrality_.len() as HighsInt == self.num_col_);
            for i_col in 0..self.num_col_ as usize {
                if self.integrality_[i_col] != HighsVarType::kContinuous {
                    return true;
                }
            }
        }
        false
    }
    pub fn num_nz(&self) -> HighsInt {
        self.a_matrix_.num_nz()
    }
    pub fn is_empty(&self) -> bool {
        self.num_col_ <= 0 && self.num_row_ <= 0
    }
    pub fn has_semi_variables(&self) -> bool {
        if !self.integrality_.is_empty() {
            debug_assert!(self.integrality_.len() as HighsInt == self.num_col_);
            for i_col in 0..self.num_col_ as usize {
                if self.integrality_[i_col] == HighsVarType::kSemiContinuous
                    || self.integrality_[i_col] == HighsVarType::kSemiInteger
                {
                    return true;
                }
            }
        }
        false
    }
    pub fn has_infinite_cost(&self, infinite_cost: f64) -> bool {
        for i_col in 0..self.num_col_ as usize {
            if self.col_cost_[i_col] >= infinite_cost {
                return true;
            }
            if self.col_cost_[i_col] <= -infinite_cost {
                return true;
            }
        }
        false
    }
    pub fn has_mods(&self) -> bool {
        !self.mods_.save_non_semi_variable_index.is_empty()
            || !self.mods_.save_inconsistent_semi_variable_index.is_empty()
            || !self.mods_.save_relaxed_semi_variable_lower_bound_index.is_empty()
            || !self.mods_.save_tightened_semi_variable_upper_bound_index.is_empty()
            || !self.mods_.save_inf_cost_variable_index.is_empty()
    }
    pub fn needs_mods(&self, infinite_cost: f64) -> bool {
        debug_assert!(self.has_infinite_cost_ == self.has_infinite_cost(infinite_cost));
        self.has_infinite_cost_ || self.has_semi_variables()
    }
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        debug_assert!(solution.len() as HighsInt >= self.num_col_);
        self.objective_c_double_value(solution).into()
    }
    pub fn objective_c_double_value(&self, solution: &[f64]) -> HighsCDouble {
        debug_assert!(solution.len() as HighsInt >= self.num_col_);
        let mut objective_function_value = HighsCDouble::from(self.offset_);
        for i_col in 0..self.num_col_ as usize {
            objective_function_value += HighsCDouble::from(self.col_cost_[i_col]) * solution[i_col];
        }
        objective_function_value
    }
    pub fn set_matrix_dimensions(&mut self) {
        self.a_matrix_.num_col_ = self.num_col_;
        self.a_matrix_.num_row_ = self.num_row_;
    }
    pub fn set_format(&mut self, format: MatrixFormat) {
        self.a_matrix_.set_format(format);
    }
    pub fn set_empty_colwise(&mut self, num_col: HighsInt) {
        self.a_matrix_.set_empty_colwise(num_col);
    }
    pub fn flip_objective_and_sense(&mut self) {
        self.offset_ *= -1.0;
        for cost in &mut self.col_cost_[..self.num_col_ as usize] {
            *cost *= -1.0;
        }
        self.sense_ = if self.sense_ == ObjSense::kMinimize { ObjSense::kMaximize } else { ObjSense::kMinimize };
    }
    pub fn is_colwise(&self) -> bool {
        self.a_matrix_.is_colwise()
    }
    pub fn is_rowwise(&self) -> bool {
        self.a_matrix_.is_rowwise()
    }
    pub fn ensure_colwise(&mut self) {
        self.a_matrix_.ensure_colwise();
    }
    pub fn ensure_rowwise(&mut self) {
        self.a_matrix_.ensure_rowwise();
    }
    pub fn clear_scaling(&mut self) {
        self.unapply_scale();
        self.clear_scale();
    }
    pub fn reset_scale(&mut self) {
        // Should allow user-supplied scale to be retained
        self.clear_scale();
    }
    pub fn clear_scale(&mut self) {
        self.scale_.strategy = kSimplexScaleStrategyOff;
        self.scale_.has_scaling = false;
        self.scale_.num_col = 0;
        self.scale_.num_row = 0;
        self.scale_.cost = 0.0;
        self.scale_.col.clear();
        self.scale_.row.clear();
    }
    /// `std::move(lp)`: returns the whole value and leaves self as a C++
    /// moved-from HighsLp: vectors, strings and maps emptied, scalars kept
    /// (including those of scale_ and a_matrix_)
    pub fn take_moved(&mut self) -> HighsLp {
        let moved = std::mem::take(self);
        self.num_col_ = moved.num_col_;
        self.num_row_ = moved.num_row_;
        self.a_matrix_.format_ = moved.a_matrix_.format_;
        self.a_matrix_.num_col_ = moved.a_matrix_.num_col_;
        self.a_matrix_.num_row_ = moved.a_matrix_.num_row_;
        self.sense_ = moved.sense_;
        self.offset_ = moved.offset_;
        self.col_name_suffix_ = moved.col_name_suffix_;
        self.row_name_suffix_ = moved.row_name_suffix_;
        self.scale_.strategy = moved.scale_.strategy;
        self.scale_.has_scaling = moved.scale_.has_scaling;
        self.scale_.num_col = moved.scale_.num_col;
        self.scale_.num_row = moved.scale_.num_row;
        self.scale_.cost = moved.scale_.cost;
        self.is_scaled_ = moved.is_scaled_;
        self.is_moved_ = moved.is_moved_;
        self.cost_row_location_ = moved.cost_row_location_;
        self.has_infinite_cost_ = moved.has_infinite_cost_;
        self.fme_obj_col_ = moved.fme_obj_col_;
        moved
    }
    pub fn apply_scale(&mut self) {
        // Ensure that any scaling is applied
        if self.is_scaled_ {
            // Already scaled - so check that there is scaling and return
            debug_assert!(self.scale_.has_scaling);
            return;
        }
        // No scaling currently applied
        self.is_scaled_ = false;
        if self.scale_.has_scaling {
            for i_col in 0..self.num_col_ as usize {
                self.col_lower_[i_col] /= self.scale_.col[i_col];
                self.col_upper_[i_col] /= self.scale_.col[i_col];
                self.col_cost_[i_col] *= self.scale_.col[i_col];
            }
            for i_row in 0..self.num_row_ as usize {
                self.row_lower_[i_row] *= self.scale_.row[i_row];
                self.row_upper_[i_row] *= self.scale_.row[i_row];
            }
            self.a_matrix_.apply_scale(&self.scale_);
            self.is_scaled_ = true;
        }
    }
    pub fn unapply_scale(&mut self) {
        // Ensure that any scaling is not applied
        if !self.is_scaled_ {
            return;
        }
        debug_assert!(self.scale_.has_scaling);
        for i_col in 0..self.num_col_ as usize {
            self.col_lower_[i_col] *= self.scale_.col[i_col];
            self.col_upper_[i_col] *= self.scale_.col[i_col];
            self.col_cost_[i_col] /= self.scale_.col[i_col];
        }
        for i_row in 0..self.num_row_ as usize {
            self.row_lower_[i_row] /= self.scale_.row[i_row];
            self.row_upper_[i_row] /= self.scale_.row[i_row];
        }
        self.a_matrix_.unapply_scale(&self.scale_);
        self.is_scaled_ = false;
    }
    /// `*this = std::move(lp)`: lp is left as a default HighsLp, as the
    /// C++ move leaves it empty
    pub fn move_back_lp_and_unapply_scaling(&mut self, lp: &mut HighsLp) {
        debug_assert!(self.is_moved_);
        *self = lp.take_moved();
        self.unapply_scale();
        debug_assert!(!self.is_moved_);
    }
    pub fn exact_resize(&mut self) {
        let num_col = self.num_col_ as usize;
        let num_row = self.num_row_ as usize;
        self.col_cost_.resize(num_col, 0.0);
        self.col_lower_.resize(num_col, 0.0);
        self.col_upper_.resize(num_col, 0.0);
        self.row_lower_.resize(num_row, 0.0);
        self.row_upper_.resize(num_row, 0.0);
        self.a_matrix_.exact_resize();
        if !self.col_names_.is_empty() {
            self.col_names_.resize(num_col, String::new());
        }
        if !self.row_names_.is_empty() {
            self.row_names_.resize(num_row, String::new());
        }
        if !self.integrality_.is_empty() {
            self.integrality_.resize(num_col, HighsVarType::kContinuous);
        }
    }
    pub fn ok_names(&self) -> bool {
        self.col_names_.len() == self.num_col_ as usize
            && self.row_names_.len() == self.num_row_ as usize
            && self.col_names_.iter().chain(&self.row_names_).all(|name| !name.is_empty() && !name.contains(' '))
    }
    // addColNames, addRowNames, deleteColsFromVectors, deleteRowsFromVectors,
    // deleteCols and deleteRows: ported by mip-cuts in api's file by agreement.
    pub fn add_col_names(&mut self, name: &str, num_new_col: HighsInt) {
        // Don't add names if there are no columns being added
        if self.num_col_ == 0 {
            return;
        }
        let col_names_size = self.col_names_.len() as HighsInt;
        if col_names_size <= 0 {
            return;
        }
        debug_assert!(col_names_size == self.num_col_ + num_new_col);
        // Handle the addition of user-defined names later
        debug_assert!(name.is_empty());
        // Blank names for the new columns were added in appendColsToLpVectors
    }
    pub fn add_row_names(&mut self, name: &str, num_new_row: HighsInt) {
        // Don't add names if there are no rows being added
        if self.num_row_ == 0 {
            return;
        }
        let row_names_size = self.row_names_.len() as HighsInt;
        if row_names_size <= 0 {
            return;
        }
        debug_assert!(row_names_size == self.num_row_ + num_new_row);
        // Handle the addition of user-defined names later
        debug_assert!(name.is_empty());
        // Blank names for the new rows were added in appendRowsToLpVectors
    }
    pub fn delete_cols_from_vectors(&mut self, new_num_col: &mut HighsInt, index_collection: &HighsIndexCollection) {
        use crate::util::highs_utils::{limits, ok, update_out_in_index};
        debug_assert!(ok(index_collection));
        let mut from_k: HighsInt = 0;
        let mut to_k: HighsInt = 0;
        limits(index_collection, &mut from_k, &mut to_k);
        // Initialise new_num_col in case none is removed due to from_k > to_k
        *new_num_col = self.num_col_;
        if from_k > to_k {
            return;
        }

        let mut delete_from_col: HighsInt = 0;
        let mut delete_to_col: HighsInt = 0;
        let mut keep_from_col: HighsInt = 0;
        let mut keep_to_col: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;

        let col_dim = self.num_col_;
        *new_num_col = 0;
        let have_names = !self.col_names_.is_empty();
        let have_integrality = !self.integrality_.is_empty();
        for k in from_k..=to_k {
            update_out_in_index(
                index_collection,
                &mut delete_from_col,
                &mut delete_to_col,
                &mut keep_from_col,
                &mut keep_to_col,
                &mut current_set_entry,
            );
            // Account for the initial columns being kept
            if k == from_k {
                *new_num_col = delete_from_col;
            }
            if delete_to_col >= col_dim - 1 {
                break;
            }
            debug_assert!(delete_to_col < col_dim);
            for col in keep_from_col..=keep_to_col {
                let (n, c) = (*new_num_col as usize, col as usize);
                self.col_cost_[n] = self.col_cost_[c];
                self.col_lower_[n] = self.col_lower_[c];
                self.col_upper_[n] = self.col_upper_[c];
                if have_names {
                    self.col_names_[n] = self.col_names_[c].clone();
                }
                if have_integrality {
                    self.integrality_[n] = self.integrality_[c];
                }
                *new_num_col += 1;
            }
            if keep_to_col >= col_dim - 1 {
                break;
            }
        }
        let n = *new_num_col as usize;
        self.col_cost_.resize(n, 0.0);
        self.col_lower_.resize(n, 0.0);
        self.col_upper_.resize(n, 0.0);
        if have_integrality {
            self.integrality_.truncate(n);
        }
        if have_names {
            self.col_names_.truncate(n);
        }
    }
    pub fn delete_rows_from_vectors(&mut self, new_num_row: &mut HighsInt, index_collection: &HighsIndexCollection) {
        use crate::util::highs_utils::{limits, ok, update_out_in_index};
        debug_assert!(ok(index_collection));
        let mut from_k: HighsInt = 0;
        let mut to_k: HighsInt = 0;
        limits(index_collection, &mut from_k, &mut to_k);
        // Initialise new_num_row in case none is removed due to from_k > to_k
        *new_num_row = self.num_row_;
        if from_k > to_k {
            return;
        }

        let mut delete_from_row: HighsInt = 0;
        let mut delete_to_row: HighsInt = 0;
        let mut keep_from_row: HighsInt = 0;
        let mut keep_to_row: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;

        let row_dim = self.num_row_;
        *new_num_row = 0;
        let have_names = !self.row_names_.is_empty();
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
                // Account for the initial rows being kept
                *new_num_row = delete_from_row;
            }
            if delete_to_row >= row_dim - 1 {
                break;
            }
            debug_assert!(delete_to_row < row_dim);
            for row in keep_from_row..=keep_to_row {
                let (n, r) = (*new_num_row as usize, row as usize);
                self.row_lower_[n] = self.row_lower_[r];
                self.row_upper_[n] = self.row_upper_[r];
                if have_names {
                    self.row_names_[n] = self.row_names_[r].clone();
                }
                *new_num_row += 1;
            }
            if keep_to_row >= row_dim - 1 {
                break;
            }
        }
        let n = *new_num_row as usize;
        self.row_lower_.resize(n, 0.0);
        self.row_upper_.resize(n, 0.0);
        if have_names {
            self.row_names_.truncate(n);
        }
    }
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        let mut new_num_col: HighsInt = 0;
        self.delete_cols_from_vectors(&mut new_num_col, index_collection);
        self.a_matrix_.delete_cols(index_collection);
        self.num_col_ = new_num_col;
    }
    pub fn delete_rows(&mut self, index_collection: &HighsIndexCollection) {
        let mut new_num_row: HighsInt = 0;
        self.delete_rows_from_vectors(&mut new_num_row, index_collection);
        self.a_matrix_.delete_rows(index_collection);
        self.num_row_ = new_num_row;
    }
    pub fn unapply_mods(&mut self) {
        // Restore any non-semi types
        for k in 0..self.mods_.save_non_semi_variable_index.len() {
            let i_col = self.mods_.save_non_semi_variable_index[k] as usize;
            debug_assert!(
                self.integrality_[i_col] == HighsVarType::kContinuous || self.integrality_[i_col] == HighsVarType::kInteger
            );
            self.integrality_[i_col] = if self.integrality_[i_col] == HighsVarType::kContinuous {
                HighsVarType::kSemiContinuous
            } else {
                HighsVarType::kSemiInteger
            };
        }
        // Restore any inconsistent semi variables
        for k in 0..self.mods_.save_inconsistent_semi_variable_index.len() {
            let i_col = self.mods_.save_inconsistent_semi_variable_index[k] as usize;
            self.col_lower_[i_col] = self.mods_.save_inconsistent_semi_variable_lower_bound_value[k];
            self.col_upper_[i_col] = self.mods_.save_inconsistent_semi_variable_upper_bound_value[k];
            self.integrality_[i_col] = self.mods_.save_inconsistent_semi_variable_type[k];
        }
        // Restore any relaxed lower bounds
        for k in 0..self.mods_.save_relaxed_semi_variable_lower_bound_index.len() {
            let i_col = self.mods_.save_relaxed_semi_variable_lower_bound_index[k] as usize;
            self.col_lower_[i_col] = self.mods_.save_relaxed_semi_variable_lower_bound_value[k];
        }
        // Restore any tightened upper bounds
        for k in 0..self.mods_.save_tightened_semi_variable_upper_bound_index.len() {
            let i_col = self.mods_.save_tightened_semi_variable_upper_bound_index[k] as usize;
            self.col_upper_[i_col] = self.mods_.save_tightened_semi_variable_upper_bound_value[k];
        }
        self.mods_.clear();
    }
    pub fn clear_all_name_hash(&mut self) {
        self.col_hash_.clear();
        self.row_hash_.clear();
    }
    pub fn legal_dimensions(&self, message: &str, log_options: &HighsLogOptions) -> bool {
        use crate::io::highs_io::highs_log_user;
        let mut ok = true;
        let num_col = self.num_col_;
        let num_row = self.num_row_;
        let err = |m: String| highs_log_user(log_options, HighsLogType::kError, &m);
        if !(num_col >= 0) {
            err(format!("LP dimension validation ({}) fails on num_col = {} >= 0\n", message, num_col));
        }
        ok = num_col >= 0 && ok;
        if !(num_row >= 0) {
            err(format!("LP dimension validation ({}) fails on num_row = {} >= 0\n", message, num_row));
        }
        ok = num_row >= 0 && ok;
        if !ok {
            return ok;
        }

        let col_cost_size = self.col_cost_.len() as HighsInt;
        let col_lower_size = self.col_lower_.len() as HighsInt;
        let col_upper_size = self.col_upper_.len() as HighsInt;
        let col_names_size = self.col_names_.len() as HighsInt;
        let integrality_size = self.integrality_.len() as HighsInt;
        let legal_col_cost_size = col_cost_size >= num_col;
        let legal_col_lower_size = col_lower_size >= num_col;
        let legal_col_upper_size = col_upper_size >= num_col;
        let legal_col_names_size = col_names_size == 0 || col_names_size >= num_col;
        let legal_integrality_size = integrality_size == 0 || integrality_size >= num_col;
        if !legal_col_cost_size {
            err(format!(
                "LP dimension validation ({}) fails on col_cost_.size() = {} < {} = num_col\n",
                message, col_cost_size, num_col
            ));
        }
        ok = legal_col_cost_size && ok;
        if !legal_col_lower_size {
            err(format!(
                "LP dimension validation ({}) fails on col_lower_.size() = {} < {} = num_col\n",
                message, col_lower_size, num_col
            ));
        }
        ok = legal_col_lower_size && ok;
        if !legal_col_upper_size {
            err(format!(
                "LP dimension validation ({}) fails on col_upper_.size() = {} < {} = num_col\n",
                message, col_upper_size, num_col
            ));
        }
        ok = legal_col_upper_size && ok;
        if !legal_integrality_size {
            err(format!(
                "LP dimension validation ({}) fails on integrality_.size() = {} < {} = num_col\n",
                message, integrality_size, num_col
            ));
        }
        ok = legal_integrality_size && ok;
        if !legal_col_names_size {
            err(format!(
                "LP dimension validation ({}) fails on col_names_.size() = {} < {} = num_col\n",
                message, col_names_size, num_col
            ));
        }
        ok = legal_col_names_size && ok;

        let legal_format =
            self.a_matrix_.format_ == MatrixFormat::kColwise || self.a_matrix_.format_ == MatrixFormat::kRowwise;
        if !legal_format {
            err(format!("LP dimension validation ({}) fails on a_matrix_.format\n", message));
        }
        ok = legal_format && ok;
        let legal_matrix_dimensions = self.a_matrix_.legal_dimensions(log_options);
        if !legal_matrix_dimensions {
            err(format!("LP dimension validation ({}) fails on a_matrix dimensions\n", message));
        }
        ok = legal_matrix_dimensions && ok;

        let row_lower_size = self.row_lower_.len() as HighsInt;
        let row_upper_size = self.row_upper_.len() as HighsInt;
        let row_names_size = self.row_names_.len() as HighsInt;
        let legal_row_lower_size = row_lower_size >= num_row;
        let legal_row_upper_size = row_upper_size >= num_row;
        let legal_row_names_size = row_names_size == 0 || row_names_size >= num_row;
        if !legal_row_lower_size {
            err(format!(
                "LP dimension validation ({}) fails on row_lower_.size() = {} < {} = num_row\n",
                message, row_lower_size, num_row
            ));
        }
        ok = legal_row_lower_size && ok;
        if !legal_row_upper_size {
            err(format!(
                "LP dimension validation ({}) fails on row_upper_.size() = {} < {} = num_row\n",
                message, row_upper_size, num_row
            ));
        }
        ok = legal_row_upper_size && ok;
        if !legal_row_names_size {
            err(format!(
                "LP dimension validation ({}) fails on row_names_.size() = {} < {} = num_row\n",
                message, row_names_size, num_row
            ));
        }
        ok = legal_row_names_size && ok;

        let legal_a_matrix_num_col = self.a_matrix_.num_col_ == num_col;
        let legal_a_matrix_num_row = self.a_matrix_.num_row_ == num_row;
        if !legal_a_matrix_num_col {
            err(format!(
                "LP dimension validation ({}) fails on a_matrix.num_col_ = {} != {} = num_col\n",
                message, self.a_matrix_.num_col_, num_col
            ));
        }
        ok = legal_a_matrix_num_col && ok;
        if !legal_a_matrix_num_row {
            err(format!(
                "LP dimension validation ({}) fails on a_matrix.num_row_ = {} != {} = num_row\n",
                message, self.a_matrix_.num_row_, num_row
            ));
        }
        ok = legal_a_matrix_num_row && ok;
        ok
    }
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        use crate::io::highs_io::{highs_int_to_plural, highs_log_user};
        let num_col = self.num_col_ as usize;
        let num_row = self.num_row_ as usize;
        let mut status = HighsStatus::kOk;
        let mut lp_name = String::new();
        if !self.model_name_.is_empty() {
            lp_name = self.model_name_.clone();
            if !self.origin_name_.is_empty() {
                lp_name += "+";
                lp_name += &self.origin_name_;
            }
            lp_name += " ";
        } else if !self.origin_name_.is_empty() {
            lp_name = self.origin_name_.clone() + " ";
        }
        let mut log_trimming = |trimmed: usize, name: &str| {
            if trimmed == 0 {
                return;
            }
            let trimmed = trimmed as HighsInt;
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "Trimmed {} excess entr{} from {}HighsLp data member {}\n",
                    trimmed,
                    highs_int_to_plural(trimmed, true),
                    lp_name,
                    name
                ),
            );
            status = HighsStatus::kWarning;
        };
        fn trim_vec<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> usize {
            let t = v.len().wrapping_sub(n);
            if t != 0 {
                v.resize(n, T::default());
            }
            t
        }
        log_trimming(trim_vec(&mut self.col_cost_, num_col), "col_cost_");
        log_trimming(trim_vec(&mut self.col_lower_, num_col), "col_lower_");
        log_trimming(trim_vec(&mut self.col_upper_, num_col), "col_upper_");
        log_trimming(trim_vec(&mut self.row_lower_, num_row), "row_lower_");
        log_trimming(trim_vec(&mut self.row_upper_, num_row), "row_upper_");
        if !self.col_names_.is_empty() {
            log_trimming(trim_vec(&mut self.col_names_, num_col), "col_names_");
        }
        if !self.row_names_.is_empty() {
            log_trimming(trim_vec(&mut self.row_names_, num_row), "row_names_");
        }
        if !self.integrality_.is_empty() {
            log_trimming(trim_vec(&mut self.integrality_, num_col), "integrality_");
        }
        let matrix_trim_status = self.a_matrix_.trim_dimensions(log_options);
        if matrix_trim_status == HighsStatus::kWarning {
            return matrix_trim_status;
        }
        status
    }
    pub fn assess(&mut self, options: &HighsOptions) -> HighsStatus {
        // Just in case it's not yet been done
        self.set_matrix_dimensions();
        crate::lp_data::highs_lp_utils::assess_lp(self, options)
    }

    pub fn clear(&mut self) {
        self.num_col_ = 0;
        self.num_row_ = 0;

        self.col_cost_.clear();
        self.col_lower_.clear();
        self.col_upper_.clear();
        self.row_lower_.clear();
        self.row_upper_.clear();

        self.a_matrix_.clear();

        self.sense_ = ObjSense::kMinimize;
        self.offset_ = 0.0;

        self.model_name_ = String::new();
        self.origin_name_ = String::new();
        self.objective_name_ = String::new();

        self.col_name_prefix_ = String::new();
        self.row_name_prefix_ = String::new();
        self.col_name_suffix_ = 0;
        self.row_name_suffix_ = 0;
        self.col_names_.clear();
        self.row_names_.clear();

        self.integrality_.clear();

        self.col_hash_.clear();
        self.row_hash_.clear();

        self.clear_scale();
        self.is_scaled_ = false;
        self.is_moved_ = false;
        self.cost_row_location_ = -1;
        self.has_infinite_cost_ = false;
        self.fme_obj_col_ = -1;
        self.mods_.clear();
    }
}

impl HighsLpMods {
    pub fn clear(&mut self) {
        self.save_non_semi_variable_index.clear();
        self.save_inconsistent_semi_variable_index.clear();
        self.save_inconsistent_semi_variable_lower_bound_value.clear();
        self.save_inconsistent_semi_variable_upper_bound_value.clear();
        self.save_inconsistent_semi_variable_type.clear();
        self.save_relaxed_semi_variable_lower_bound_index.clear();
        self.save_relaxed_semi_variable_lower_bound_value.clear();
        self.save_tightened_semi_variable_upper_bound_index.clear();
        self.save_tightened_semi_variable_upper_bound_value.clear();
        self.save_inf_cost_variable_index.clear();
        self.save_inf_cost_variable_cost.clear();
        self.save_inf_cost_variable_lower.clear();
        self.save_inf_cost_variable_upper.clear();
    }

    pub fn is_clear(&self) -> bool {
        self.save_non_semi_variable_index.is_empty()
            && self.save_inconsistent_semi_variable_index.is_empty()
            && self.save_inconsistent_semi_variable_lower_bound_value.is_empty()
            && self.save_inconsistent_semi_variable_upper_bound_value.is_empty()
            && self.save_inconsistent_semi_variable_type.is_empty()
            && self.save_relaxed_semi_variable_lower_bound_index.is_empty()
            && self.save_relaxed_semi_variable_lower_bound_value.is_empty()
            && self.save_tightened_semi_variable_upper_bound_index.is_empty()
            && self.save_tightened_semi_variable_upper_bound_value.is_empty()
    }
}

impl HighsNameHash {
    /// A duplicated name maps to -(number of duplicates); a unique name to its index.
    fn mark_duplicate(value: &mut i32) {
        if *value >= 0 {
            *value = -1;
        } else {
            *value -= 1;
        }
    }

    pub fn form(&mut self, names: &[String]) {
        self.clear();
        for (index, name) in names.iter().enumerate() {
            match self.name2index.get_mut(name) {
                Some(v) => Self::mark_duplicate(v),
                None => {
                    self.name2index.insert(name.clone(), index as i32);
                }
            }
        }
        debug_assert!(self.ok(names));
    }

    pub fn has_duplicate(&mut self, names: &[String]) -> bool {
        self.clear();
        let mut has_duplicate = false;
        for (index, name) in names.iter().enumerate() {
            has_duplicate = self.name2index.contains_key(name);
            if has_duplicate {
                break;
            }
            self.name2index.insert(name.clone(), index as i32);
        }
        self.clear();
        has_duplicate
    }

    pub fn add_name(&mut self, index: HighsInt, name: &str) {
        if self.size() == 0 {
            return;
        }
        self.add_name_finds_duplicate(index, name);
    }

    pub fn add_name_finds_duplicate(&mut self, index: HighsInt, name: &str) -> bool {
        match self.name2index.get_mut(name) {
            Some(v) => {
                Self::mark_duplicate(v);
                true
            }
            None => {
                self.name2index.insert(name.to_string(), index as i32);
                false
            }
        }
    }

    pub fn update_finds_duplicate(&mut self, index: HighsInt, old_name: &str, new_name: &str) -> bool {
        // Update duplication data for old_name, erasing it if it disappears
        if let Some(v) = self.name2index.get_mut(old_name) {
            if *v < 0 {
                *v += 1;
            } else {
                self.name2index.remove(old_name);
            }
        }
        self.add_name_finds_duplicate(index, new_name)
    }

    pub fn ok(&self, names: &[String]) -> bool {
        let unique: std::collections::BTreeSet<&String> = names.iter().collect();
        for unique_name in unique {
            let Some(&v) = self.name2index.get(unique_name) else {
                return false;
            };
            let count = names.iter().filter(|n| *n == unique_name).count() as i32;
            if (count == 1 && v < 0) || (count > 1 && count != 1 - v) {
                return false;
            }
        }
        true
    }
}
