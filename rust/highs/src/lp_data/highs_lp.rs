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
        todo!()
    }
    pub fn equal_but_for_scaling_and_names(&self, lp: &HighsLp) -> bool {
        todo!()
    }
    pub fn equal_vectors(&self, lp: &HighsLp) -> bool {
        todo!()
    }
    pub fn equal_names(&self, lp: &HighsLp) -> bool {
        todo!()
    }
    pub fn equal_scaling(&self, lp: &HighsLp) -> bool {
        todo!()
    }
    pub fn is_mip(&self) -> bool {
        todo!()
    }
    pub fn num_nz(&self) -> HighsInt {
        self.a_matrix_.num_nz()
    }
    pub fn is_empty(&self) -> bool {
        self.num_col_ <= 0 && self.num_row_ <= 0
    }
    pub fn has_semi_variables(&self) -> bool {
        todo!()
    }
    pub fn has_infinite_cost(&self, infinite_cost: f64) -> bool {
        todo!()
    }
    pub fn has_mods(&self) -> bool {
        todo!()
    }
    pub fn needs_mods(&self, infinite_cost: f64) -> bool {
        todo!()
    }
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        todo!()
    }
    pub fn objective_c_double_value(&self, solution: &[f64]) -> HighsCDouble {
        todo!()
    }
    pub fn set_matrix_dimensions(&mut self) {
        todo!()
    }
    pub fn set_format(&mut self, format: MatrixFormat) {
        todo!()
    }
    pub fn set_empty_colwise(&mut self, num_col: HighsInt) {
        self.a_matrix_.set_empty_colwise(num_col);
    }
    pub fn flip_objective_and_sense(&mut self) {
        todo!()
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
        todo!()
    }
    pub fn reset_scale(&mut self) {
        todo!()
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
    pub fn apply_scale(&mut self) {
        todo!()
    }
    pub fn unapply_scale(&mut self) {
        todo!()
    }
    pub fn move_back_lp_and_unapply_scaling(&mut self, lp: &mut HighsLp) {
        todo!()
    }
    pub fn exact_resize(&mut self) {
        todo!()
    }
    pub fn ok_names(&self) -> bool {
        todo!()
    }
    pub fn add_col_names(&mut self, name: &str, num_new_col: HighsInt) {
        todo!()
    }
    pub fn add_row_names(&mut self, name: &str, num_new_row: HighsInt) {
        todo!()
    }
    pub fn delete_cols_from_vectors(&mut self, new_num_col: &mut HighsInt, index_collection: &HighsIndexCollection) {
        todo!()
    }
    pub fn delete_rows_from_vectors(&mut self, new_num_row: &mut HighsInt, index_collection: &HighsIndexCollection) {
        todo!()
    }
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        todo!()
    }
    pub fn delete_rows(&mut self, index_collection: &HighsIndexCollection) {
        todo!()
    }
    pub fn unapply_mods(&mut self) {
        todo!()
    }
    pub fn clear_all_name_hash(&mut self) {
        self.col_hash_.clear();
        self.row_hash_.clear();
    }
    pub fn legal_dimensions(&self, message: &str, log_options: &HighsLogOptions) -> bool {
        todo!()
    }
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        todo!()
    }
    pub fn assess(&mut self, options: &HighsOptions) -> HighsStatus {
        todo!()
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
                self.name2index.insert(name.to_string(), index);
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
