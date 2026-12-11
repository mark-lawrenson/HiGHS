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

fn form_simplex_lp_basis_and_factor_return(
    return_status: crate::lp_data::highs_status::HighsStatus,
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    let lp = solver_object.lp();
    let ekk_lp = &mut solver_object.ekk_instance().lp_;
    if lp.is_moved_ {
        lp.move_back_lp_and_unapply_scaling(ekk_lp);
    }
    return_status
}

/// `formSimplexLpBasisAndFactor`, ported by simplex. Ideally forms a
/// SimplexBasis from the HighsBasis in the solver object; with
/// only_from_known_basis false the basis is completed with logicals if it
/// is rank deficient.
pub fn form_simplex_lp_basis_and_factor(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
    only_from_known_basis: bool,
) -> crate::lp_data::highs_status::HighsStatus {
    use crate::lp_data::highs_status::{interpret_call_status, HighsStatus};
    let mut return_status = HighsStatus::kOk;
    let lp = solver_object.lp();
    let basis = solver_object.basis();
    let options = solver_object.options();
    let ekk_instance = solver_object.ekk_instance();
    lp.ensure_colwise();
    let passed_scaled = lp.is_scaled_;
    if !passed_scaled {
        crate::lp_data::highs_lp_utils::consider_scaling(options, lp);
    }
    let check_basis = basis.alien || (!basis.valid && basis.useful);
    if check_basis {
        basis.alien = true;
        debug_assert!(!only_from_known_basis);
        accommodate_alien_basis(solver_object);
        basis.alien = false;
        if !passed_scaled {
            lp.unapply_scale();
        }
        debug_assert!(lp.is_scaled_ == passed_scaled);
        return HighsStatus::kOk;
    }
    ekk_instance.move_lp(solver_object);
    if !ekk_instance.status_.has_basis {
        let call_status = ekk_instance.set_basis_from(basis);
        return_status = interpret_call_status(&options.log_options, call_status, return_status, "setBasis");
        if return_status == HighsStatus::kError {
            return form_simplex_lp_basis_and_factor_return(return_status, solver_object);
        }
    }
    debug_assert!(ekk_instance.status_.has_basis);
    let call_status = ekk_instance.initialise_simplex_lp_basis_and_factor(only_from_known_basis);
    if call_status != HighsStatus::kOk {
        return form_simplex_lp_basis_and_factor_return(HighsStatus::kError, solver_object);
    }
    form_simplex_lp_basis_and_factor_return(HighsStatus::kOk, solver_object)
}

/// `accommodateAlienBasis`, ported by simplex with formSimplexLpBasisAndFactor
pub fn accommodate_alien_basis(solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject) {
    use crate::util::h_factor::HFactor;
    use crate::util::h_factor_const::{kDefaultPivotThreshold, kDefaultPivotTolerance};
    let lp = solver_object.lp();
    let basis = solver_object.basis();
    let options = solver_object.options();
    debug_assert!(basis.alien);
    let num_row = lp.num_row_;
    let num_col = lp.num_col_;
    debug_assert!(basis.col_status.len() as HighsInt >= num_col);
    debug_assert!(basis.row_status.len() as HighsInt >= num_row);
    let mut basic_index: Vec<HighsInt> = Vec::new();
    for i_col in 0..num_col {
        if basis.col_status[i_col as usize] == HighsBasisStatus::kBasic {
            basic_index.push(i_col);
        }
    }
    for i_row in 0..num_row {
        if basis.row_status[i_row as usize] == HighsBasisStatus::kBasic {
            basic_index.push(num_col + i_row);
        }
    }
    let mut num_basic_variables = basic_index.len() as HighsInt;
    let mut factor = HFactor::default();
    factor.setup_general(
        &lp.a_matrix_,
        num_basic_variables,
        basic_index.as_mut_ptr(),
        kDefaultPivotThreshold,
        kDefaultPivotTolerance,
        kHighsDebugLevelMin,
        Some(&options.log_options),
    );
    let rank_deficiency = factor.build(None);
    debug_assert!(rank_deficiency >= 0);
    for s in basis.col_status[..num_col as usize].iter_mut() {
        if *s == HighsBasisStatus::kBasic {
            *s = HighsBasisStatus::kNonbasic;
        }
    }
    for s in basis.row_status[..num_row as usize].iter_mut() {
        if *s == HighsBasisStatus::kBasic {
            *s = HighsBasisStatus::kNonbasic;
        }
    }
    let use_basic_variables = std::cmp::min(num_row, num_basic_variables);
    num_basic_variables = 0;
    for i_row in 0..use_basic_variables as usize {
        let i_var = basic_index[i_row];
        if i_var < num_col {
            basis.col_status[i_var as usize] = HighsBasisStatus::kBasic;
        } else {
            basis.row_status[(i_var - num_col) as usize] = HighsBasisStatus::kBasic;
        }
        num_basic_variables += 1;
    }
    let num_missing = num_row - num_basic_variables;
    for k in 0..num_missing {
        let i_row = factor.row_with_no_pivot[(rank_deficiency + k) as usize];
        basis.row_status[i_row as usize] = HighsBasisStatus::kBasic;
        num_basic_variables += 1;
    }
    debug_assert!(num_basic_variables == num_row);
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

/// Signature added by simplex (solveLpSimplex); api ports the body.
pub fn reset_model_status_and_highs_info(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) {
    let highs_info = solver_object.highs_info();
    reset_model_status_and_highs_info_parts(&mut solver_object.model_status_, highs_info);
}

/// `resetModelStatusAndHighsInfo(HighsModelStatus&, HighsInfo&)`
pub fn reset_model_status_and_highs_info_parts(
    model_status: &mut HighsModelStatus,
    highs_info: &mut crate::lp_data::highs_info::HighsInfo,
) {
    *model_status = HighsModelStatus::kNotset;
    highs_info.objective_function_value = 0.0;
    highs_info.primal_solution_status = kSolutionStatusNone;
    highs_info.dual_solution_status = kSolutionStatusNone;
    highs_info.invalidate_kkt();
}

pub fn is_col_primal_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    solution.col_value.len() == lp.num_col_ as usize
}
pub fn is_row_primal_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    solution.row_value.len() == lp.num_row_ as usize
}
pub fn is_primal_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    is_col_primal_solution_right_size(lp, solution) && is_row_primal_solution_right_size(lp, solution)
}
pub fn is_col_dual_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    solution.col_dual.len() == lp.num_col_ as usize
}
pub fn is_row_dual_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    solution.row_dual.len() == lp.num_row_ as usize
}
pub fn is_dual_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    is_col_dual_solution_right_size(lp, solution) && is_row_dual_solution_right_size(lp, solution)
}
pub fn is_solution_right_size(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution) -> bool {
    is_primal_solution_right_size(lp, solution) && is_dual_solution_right_size(lp, solution)
}

/// Signature added by simplex (solveLpSimplex); api ports the body.
pub fn refine_basis(lp: &crate::lp_data::highs_lp::HighsLp, solution: &HighsSolution, basis: &mut HighsBasis) {
    todo!()
}
