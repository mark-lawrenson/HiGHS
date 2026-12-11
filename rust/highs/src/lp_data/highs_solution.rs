//! Port of `highs/lp_data/HighsSolution.h`, `highs/lp_data/HighsSolution.cpp`.
//!
//! HighsSolution.cpp also defines the methods of `HighsSolution`,
//! `HighsObjectiveSolution` and `HighsBasis` (declared in HStruct.h); they are here.

use crate::io::highs_io::c_format_g;
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::*;
use crate::util::highs_int::HighsInt;

impl HighsSolution {
    pub fn has_undefined(&self) -> bool {
        self.col_value.iter().any(|&v| v == kHighsUndefined)
    }
    pub fn invalidate(&mut self) {
        self.value_valid = false;
        self.dual_valid = false;
    }
    pub fn clear(&mut self) {
        self.invalidate();
        self.col_value.clear();
        self.row_value.clear();
        self.col_dual.clear();
        self.row_dual.clear();
    }
    pub fn print(&self, prefix: &str, message: &str) {
        let g = |v: f64| format!("{:>11}", c_format_g(v, 4));
        println!("{prefix} HighsSolution(num_col = {}, num_row = {}): {message}", self.col_value.len(), self.row_value.len());
        for (i, v) in self.col_value.iter().enumerate() {
            println!("{prefix} col_value[{i:3}] = {}", g(*v));
        }
        for (i, v) in self.row_value.iter().enumerate() {
            println!("{prefix} row_value[{i:3}] = {}", g(*v));
        }
        println!("{prefix} HighsSolution(num_col = {}, num_row = {}): {message}", self.col_dual.len(), self.row_dual.len());
        for (i, v) in self.col_dual.iter().enumerate() {
            println!("{prefix} col_dual[{i:3}] = {}", g(*v));
        }
        for (i, v) in self.row_dual.iter().enumerate() {
            println!("{prefix} row_dual[{i:3}] = {}", g(*v));
        }
    }
}

impl HighsObjectiveSolution {
    pub fn clear(&mut self) {
        self.col_value.clear();
    }
}

impl HighsBasis {
    pub fn print(&self, prefix: &str, message: &str) {
        self.print_scalars(prefix, message);
        if !self.useful {
            return;
        }
        for (i, s) in self.col_status.iter().enumerate() {
            println!("{prefix} HighsBasis: col_status[{i:2}] = {}", *s as i32);
        }
        for (i, s) in self.row_status.iter().enumerate() {
            println!("{prefix} HighsBasis: row_status[{i:2}] = {}", *s as i32);
        }
    }
    pub fn print_scalars(&self, prefix: &str, message: &str) {
        println!("\n{prefix} HighsBasis(num_col = {}, num_row = {}): {message}", self.col_status.len(), self.row_status.len());
        println!("{prefix} valid = {}", self.valid as i32);
        println!("{prefix} alien = {}", self.alien as i32);
        println!("{prefix} useful = {}", self.useful as i32);
        println!("{prefix} was_alien = {}", self.was_alien as i32);
        println!("{prefix} debug_id = {}", self.debug_id);
        println!("{prefix} debug_update_count = {}", self.debug_update_count);
        println!("{prefix} debug_origin_name = {}", self.debug_origin_name);
    }
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.alien = true;
        self.useful = false;
        self.was_alien = true;
        self.debug_id = -1;
        self.debug_update_count = -1;
        self.debug_origin_name = "None".to_string();
    }
    pub fn clear(&mut self) {
        self.invalidate();
        self.row_status.clear();
        self.col_status.clear();
    }
}

// Signature added by api-checks for HighsCallbackInput::setSolution; the api
// thread owns this file and writes the body.
/// `assessUserColValues(lp, options, num_entries, index, value,
/// perform_feasibility_check = true)`: an empty `index` is the C++ nullptr
pub fn assess_user_col_values(
    lp: &crate::lp_data::highs_lp::HighsLp,
    options: &crate::lp_data::highs_options::HighsOptions,
    num_entries: HighsInt,
    index: &[HighsInt],
    value: &[f64],
    perform_feasibility_check: bool,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!("assessUserColValues")
}

/// `formSimplexLpBasisAndFactor` (simplex's, declared here by simplex; todo!()
/// until simplex ports it with considerScaling and accommodateAlienBasis)
pub fn form_simplex_lp_basis_and_factor(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
    only_from_known_basis: bool,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}

/// `isBasisConsistent` (ported by factor, for Highs::setBasis/readBasis)
pub fn is_basis_consistent(lp: &crate::lp_data::highs_lp::HighsLp, basis: &HighsBasis) -> bool {
    if !is_basis_right_size(lp, basis) {
        return false;
    }
    let mut num_basic_variables: HighsInt = 0;
    for i_col in 0..lp.num_col_ as usize {
        if basis.col_status[i_col] == HighsBasisStatus::kBasic {
            num_basic_variables += 1;
        }
    }
    for i_row in 0..lp.num_row_ as usize {
        if basis.row_status[i_row] == HighsBasisStatus::kBasic {
            num_basic_variables += 1;
        }
    }
    num_basic_variables == lp.num_row_
}

/// `isBasisRightSize` (ported by factor)
pub fn is_basis_right_size(lp: &crate::lp_data::highs_lp::HighsLp, basis: &HighsBasis) -> bool {
    basis.col_status.len() == lp.num_col_ as usize && basis.row_status.len() == lp.num_row_ as usize
}
