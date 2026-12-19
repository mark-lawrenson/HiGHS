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
    use crate::io::highs_io::highs_log_user;
    use crate::lp_data::highs_lp_utils::{assess_col_primal_solution, highs_var_type_to_string};
    use crate::lp_data::highs_status::HighsStatus;
    let log = &options.log_options;
    let packed = !index.is_empty();
    if packed && num_entries < 0 {
        highs_log_user(log, HighsLogType::kError, &format!("assessUserColValues: packed solution has num_entries = {num_entries} < 0\n"));
        return HighsStatus::kError;
    }
    if packed && num_entries == 0 {
        highs_log_user(log, HighsLogType::kWarning, "assessUserColValues: packed solution has num_entries = 0, so no user solution is defined\n");
        return HighsStatus::kWarning;
    }
    if !packed && num_entries != lp.num_col_ {
        highs_log_user(log, HighsLogType::kError, &format!("assessUserColValues: full solution has num_entries ({num_entries}) not equal to num_col ({})\n", lp.num_col_));
        return HighsStatus::kError;
    }
    if value.len() < num_entries as usize || (packed && index.len() < num_entries as usize) {
        return HighsStatus::kError;
    }
    let mut is_set = vec![false; lp.num_col_ as usize];
    let mut duplicates = 0;
    let mut infeasible = 0;
    let assess_as_mip = lp.is_mip() && !options.solve_relaxation;
    let tolerance = if assess_as_mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
    for ix in 0..num_entries as usize {
        let col = if packed { index[ix] } else { ix as HighsInt };
        if col < 0 || col >= lp.num_col_ {
            highs_log_user(log, HighsLogType::kError,
                &format!("assessUserColValues: Entry {ix} of user solution has index {col} out of range [0, {})\n", lp.num_col_));
            return HighsStatus::kError;
        }
        let col = col as usize;
        if is_set[col] {
            duplicates += 1;
        }
        is_set[col] = true;
        if !perform_feasibility_check || value[ix] == kHighsUndefined {
            continue;
        }
        let kind = lp.integrality_.get(col).copied().unwrap_or(HighsVarType::kContinuous);
        let (lower, upper) = (lp.col_lower_[col], lp.col_upper_[col]);
        let (mut bound_error, mut integer_error) = (0.0, 0.0);
        assess_col_primal_solution(assess_as_mip, options, value[ix], lower, upper, kind, &mut bound_error, &mut integer_error);
        if bound_error > tolerance || integer_error > options.mip_feasibility_tolerance {
            infeasible += 1;
            if infeasible <= 10 {
                let suffix = if lp.integrality_.is_empty() { String::new() } else { format!(" and type {}", highs_var_type_to_string(kind)) };
                highs_log_user(log, HighsLogType::kWarning,
                    &format!("assessUserColValues: Entry {ix} of user solution has value {}: infeasible for bounds [{}, {}]{suffix}\n",
                        c_format_g(value[ix], 6), c_format_g(lower, 6), c_format_g(upper, 6)));
            }
        }
    }
    if duplicates > 0 {
        let s = if duplicates == 1 { "" } else { "s" };
        highs_log_user(log, HighsLogType::kWarning,
            &format!("assessUserColValues: Set of user solution indices has {duplicates} duplicate{s}: last value used\n"));
    }
    if infeasible > 10 {
        highs_log_user(log, HighsLogType::kWarning,
            &format!("assessUserColValues: {infeasible} entries of user solution are infeasible\n"));
    }
    if duplicates > 0 || infeasible > 0 { HighsStatus::kWarning } else { HighsStatus::kOk }
}

fn form_simplex_lp_basis_and_factor_return(
    return_status: crate::lp_data::highs_status::HighsStatus,
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    let lp = &mut *solver_object.lp_;
    let ekk_lp = &mut solver_object.ekk_instance_.lp_;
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
    let lp = &mut *solver_object.lp_;
    let basis = &mut *solver_object.basis_;
    let options = &mut *solver_object.options_;
    let ekk_instance = &mut *solver_object.ekk_instance_;
    lp.ensure_colwise();
    let passed_scaled = lp.is_scaled_;
    if !passed_scaled {
        crate::lp_data::highs_lp_utils::consider_scaling(options, lp);
    }
    let check_basis = basis.alien || (!basis.valid && basis.useful);
    if check_basis {
        basis.alien = true;
        debug_assert!(!only_from_known_basis);
        accommodate_alien_basis(lp, basis, options);
        basis.alien = false;
        if !passed_scaled {
            lp.unapply_scale();
        }
        debug_assert!(lp.is_scaled_ == passed_scaled);
        return HighsStatus::kOk;
    }
    ekk_instance.move_lp(lp, options, solver_object.timer_);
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
fn accommodate_alien_basis(
    lp: &crate::lp_data::highs_lp::HighsLp,
    basis: &mut HighsBasis,
    options: &crate::lp_data::highs_options::HighsOptions,
) {
    use crate::util::h_factor::HFactor;
    use crate::util::h_factor_const::{kDefaultPivotThreshold, kDefaultPivotTolerance};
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
        kDefaultPivotThreshold,
        kDefaultPivotTolerance,
        kHighsDebugLevelMin,
        Some(&options.log_options),
        true,
        crate::util::h_factor_const::kUpdateMethodFt,
    );
    let rank_deficiency = factor.build(&lp.a_matrix_, &mut basic_index, None);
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
    reset_model_status_and_highs_info_parts(&mut solver_object.model_status_, solver_object.highs_info_);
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
    use crate::util::highs_utils::highs_is_infinity;
    debug_assert!(basis.useful);
    debug_assert!(is_basis_right_size(lp, basis));
    let have_highs_solution = solution.value_valid;
    let refine = |lower: f64, upper: f64, value: f64| -> HighsBasisStatus {
        let status;
        if lower == upper {
            status = HighsBasisStatus::kLower;
        } else if !highs_is_infinity(-lower) {
            if !highs_is_infinity(upper) {
                if have_highs_solution {
                    status = if value < 0.5 * (lower + upper) { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
                } else {
                    status = if lower.abs() < upper.abs() { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
                }
            } else {
                status = HighsBasisStatus::kLower;
            }
        } else if !highs_is_infinity(upper) {
            status = HighsBasisStatus::kUpper;
        } else {
            status = HighsBasisStatus::kZero;
        }
        status
    };
    for i_col in 0..lp.num_col_ as usize {
        if basis.col_status[i_col] != HighsBasisStatus::kNonbasic {
            continue;
        }
        let value = if have_highs_solution { solution.col_value[i_col] } else { 0.0 };
        basis.col_status[i_col] = refine(lp.col_lower_[i_col], lp.col_upper_[i_col], value);
    }
    for i_row in 0..lp.num_row_ as usize {
        if basis.row_status[i_row] != HighsBasisStatus::kNonbasic {
            continue;
        }
        let value = if have_highs_solution { solution.row_value[i_row] } else { 0.0 };
        basis.row_status[i_row] = refine(lp.row_lower_[i_row], lp.row_upper_[i_row], value);
    }
}

// ---- KKT checking (HighsSolution.cpp 18-1550, 2174-2280) ----

use crate::io::highs_io::{highs_log_dev, highs_log_user, kHighsLogDevLevelInfo};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::model::highs_model::HighsModel;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_utils::infeasibility;

pub const kHighsSolutionLo: u8 = 255; // (uint8_t)-1
pub const kHighsSolutionNo: u8 = 0;
pub const kHighsSolutionUp: u8 = 1;

const printf_kkt: bool = false;

/// `printf("%{w}.{p}g", v)`
pub(crate) fn fg(v: f64, w: usize, p: usize) -> String {
    format!("{:>w$}", c_format_g(v, p), w = w)
}

/// `printf("%{w}.{p}e", v)`
pub(crate) fn fe(v: f64, w: usize, p: usize) -> String {
    let e = format!("{:.*e}", p, v);
    let s = match e.find('e') {
        Some(i) => {
            let exp: i32 = e[i + 1..].parse().unwrap();
            format!("{}e{}{:02}", &e[..i], if exp < 0 { '-' } else { '+' }, exp.abs())
        }
        None => e,
    };
    format!("{:>w$}", s, w = w)
}

/// `std::max` and `std::min` on doubles: `(a < b) ? b : a` and `(b < a) ? b : a`
pub(crate) trait CppMinMax {
    fn max_cpp(self, b: f64) -> f64;
    fn min_cpp(self, b: f64) -> f64;
}

impl CppMinMax for f64 {
    #[inline]
    fn max_cpp(self, b: f64) -> f64 {
        if self < b { b } else { self }
    }
    #[inline]
    fn min_cpp(self, b: f64) -> f64 {
        if b < self { b } else { self }
    }
}

/// Collecting absolute and relative errors, and the corresponding
/// indices is required for Glpsol output
#[derive(Clone, Debug, Default)]
pub struct HighsError {
    pub absolute_value: f64,
    pub absolute_index: HighsInt,
    pub relative_value: f64,
    pub relative_index: HighsInt,
}

impl HighsError {
    pub fn print(&self, message: &str) {
        print!(
            "\n{}\nAbsolute value = {}; index = {:>9}\nRelative value = {}; index = {:>9}\n",
            message,
            fg(self.absolute_value, 11, 4),
            self.absolute_index,
            fg(self.relative_value, 11, 4),
            self.relative_index
        );
    }
    pub fn reset(&mut self) {
        self.absolute_value = 0.0;
        self.absolute_index = 0;
        self.relative_value = 0.0;
        self.relative_index = 0;
    }
    pub fn invalidate(&mut self) {
        self.absolute_value = kHighsIllegalErrorValue;
        self.absolute_index = kHighsIllegalErrorIndex;
        self.relative_value = kHighsIllegalErrorValue;
        self.relative_index = kHighsIllegalErrorIndex;
    }
}

/// These are values used for HighsSolutionDebug, or for Glpsol output,
/// so not worthy of being in HighsInfo
#[derive(Clone, Debug, Default)]
pub struct HighsPrimalDualErrors {
    pub num_nonzero_basic_duals: HighsInt,
    pub max_nonzero_basic_dual: f64,
    pub sum_nonzero_basic_duals: f64,
    pub num_off_bound_nonbasic: HighsInt,
    pub max_off_bound_nonbasic: f64,
    pub sum_off_bound_nonbasic: f64,
    pub glpsol_num_primal_residual_errors: HighsInt,
    pub glpsol_num_dual_residual_errors: HighsInt,
    pub glpsol_max_primal_residual: HighsError,
    pub glpsol_max_primal_infeasibility: HighsError,
    pub glpsol_max_dual_residual: HighsError,
    pub glpsol_max_dual_infeasibility: HighsError,
}

/// Generic entry point: `primal_dual_errors` None is the C++ nullptr
pub fn get_kkt_failures(
    options: &HighsOptions,
    model: &HighsModel,
    solution: &HighsSolution,
    basis: &HighsBasis,
    highs_info: &mut HighsInfo,
    primal_dual_errors: Option<&mut HighsPrimalDualErrors>,
    get_residuals: bool,
) {
    if model.is_qp() {
        get_qp_kkt_failures(options, model, solution, highs_info);
    } else {
        get_lp_kkt_failures(options, &model.lp_, solution, basis, highs_info, primal_dual_errors, get_residuals);
    }
}

/// Entry point for QPs
pub fn get_qp_kkt_failures(options: &HighsOptions, model: &HighsModel, solution: &HighsSolution, highs_info: &mut HighsInfo) {
    debug_assert!(model.is_qp());
    let mut gradient = Vec::new();
    model.objective_gradient(&solution.col_value, &mut gradient);
    let lp = &model.lp_;
    get_kkt_failures_inner(options, model.is_qp(), lp, &gradient, solution, highs_info, false);
}

/// Entry point for LPs
pub fn get_lp_kkt_failures(
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    highs_info: &mut HighsInfo,
    primal_dual_errors: Option<&mut HighsPrimalDualErrors>,
    get_residuals: bool,
) {
    get_kkt_failures_inner(options, false, lp, &lp.col_cost_, solution, highs_info, get_residuals);
    if let Some(primal_dual_errors) = primal_dual_errors {
        get_primal_dual_basis_errors(options, lp, solution, basis, primal_dual_errors);
        get_primal_dual_glpsol_errors(options, lp, &lp.col_cost_, solution, primal_dual_errors);
    }
}

/// Inner getKktFailures
pub fn get_kkt_failures_inner(
    options: &HighsOptions,
    is_qp: bool,
    lp: &HighsLp,
    gradient: &[f64],
    solution: &HighsSolution,
    highs_info: &mut HighsInfo,
    get_residuals: bool,
) {
    let mut primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let mut dual_feasibility_tolerance = options.dual_feasibility_tolerance;
    let mip_feasibility_tolerance = options.mip_feasibility_tolerance;
    let mut primal_residual_tolerance = options.primal_residual_tolerance;
    let mut dual_residual_tolerance = options.dual_residual_tolerance;
    let mut optimality_tolerance = options.optimality_tolerance;
    if options.kkt_tolerance != kDefaultKktTolerance {
        primal_feasibility_tolerance = options.kkt_tolerance;
        dual_feasibility_tolerance = options.kkt_tolerance;
        primal_residual_tolerance = options.kkt_tolerance;
        dual_residual_tolerance = options.kkt_tolerance;
        optimality_tolerance = options.kkt_tolerance;
    }
    let have_primal_solution = solution.value_valid;
    let have_dual_solution = solution.dual_valid;
    let have_integrality = !lp.integrality_.is_empty();

    // Primal/dual solution status on entry can be feasible or
    // infeasible, because it refers to the previous problem solved
    highs_info.primal_solution_status = kSolutionStatusNone;
    highs_info.dual_solution_status = kSolutionStatusNone;

    debug_assert!(have_primal_solution || !have_dual_solution);

    // Invalidate all the KKT measures
    highs_info.invalidate_kkt();

    let effective_costs = get_effective_costs(lp, options);

    let info = highs_info;
    if have_primal_solution {
        debug_assert!(solution.col_value.len() as HighsInt >= lp.num_col_);
        debug_assert!(solution.row_value.len() as HighsInt >= lp.num_row_);
        info.num_primal_infeasibilities = 0;
        info.max_primal_infeasibility = 0.0;
        info.sum_primal_infeasibilities = 0.0;
        info.num_semi_infeasibilities = 0;
        info.max_semi_infeasibility = 0.0;
        info.sum_semi_infeasibilities = 0.0;
        info.num_relative_primal_infeasibilities = 0;
        info.max_relative_primal_infeasibility = 0.0;
        if get_residuals {
            info.num_primal_residual_errors = 0;
            info.max_primal_residual_error = 0.0;
            info.num_relative_primal_residual_errors = 0;
            info.max_relative_primal_residual_error = 0.0;
        }
    }
    if have_dual_solution {
        debug_assert!(solution.col_dual.len() as HighsInt >= lp.num_col_);
        debug_assert!(solution.row_dual.len() as HighsInt >= lp.num_row_);
        info.num_dual_infeasibilities = 0;
        info.max_dual_infeasibility = 0.0;
        info.sum_dual_infeasibilities = 0.0;
        info.num_relative_dual_infeasibilities = 0;
        info.max_relative_dual_infeasibility = 0.0;
        if get_residuals {
            info.num_dual_residual_errors = 0;
            info.max_dual_residual_error = 0.0;
            info.num_relative_dual_residual_errors = 0;
            info.max_relative_dual_residual_error = 0.0;
        }
    }
    // Without a primal solution, nothing can be done!
    if !have_primal_solution {
        return;
    }

    // Possibly compute Ax and A^Ty (to form A^Ty-c) as residual check
    let mut primal_activity: Vec<f64> = Vec::new();
    let mut dual_activity: Vec<f64> = Vec::new();
    if get_residuals {
        lp.a_matrix_.product_quad(&mut primal_activity, &solution.col_value, 0);
    }
    if get_residuals && have_dual_solution {
        lp.a_matrix_.product_transpose_quad(&mut dual_activity, &solution.row_dual, 0);
    }

    let mut max_col_primal_infeasibility = 0.0;
    let mut max_col_dual_infeasibility = 0.0;
    let mut max_relative_col_primal_infeasibility = 0.0;
    let mut max_relative_col_dual_infeasibility = 0.0;

    let mut primal_infeasibility = 0.0;
    let mut dual_infeasibility = 0.0;
    let mut semi_infeasibility = 0.0;
    let mut cost = 0.0;
    let mut effective_cost = 0.0;
    let mut lower;
    let mut upper;
    let mut value;
    let mut dual = 0.0;
    let mut at_status: u8 = 0;
    let mut mid_status: u8 = 0;
    let mut integrality = HighsVarType::kContinuous;
    info.active_bound_norm = 0.0;
    info.active_cost_norm = 0.0;

    let num_col = lp.num_col_;
    // Pass twice through this loop, once to determine the bound and
    // cost norms, and once to use them to assess relative
    // infeasibilities and residual errors
    for pass in 0..2 {
        for i_var in 0..(lp.num_col_ + lp.num_row_) {
            let is_col = i_var < num_col;
            if is_col {
                let i_col = i_var as usize;
                cost = gradient[i_col];
                effective_cost = effective_costs[i_col];
                lower = lp.col_lower_[i_col];
                upper = lp.col_upper_[i_col];
                value = solution.col_value[i_col];
                if have_dual_solution {
                    dual = solution.col_dual[i_col];
                }
                if have_integrality {
                    integrality = lp.integrality_[i_col];
                }
                if pass == 0 {
                    if dual * dual < dual_feasibility_tolerance {
                        // Dual close to zero
                        info.active_cost_norm = effective_cost.abs().max_cpp(info.active_cost_norm);
                    }
                    if get_residuals && have_dual_solution {
                        // Subtract off the gradient value
                        let mut q_dual_activity = HighsCDouble::from(dual_activity[i_col]);
                        q_dual_activity -= gradient[i_col];
                        dual_activity[i_col] = f64::from(q_dual_activity);
                    }
                }
            } else {
                let i_row = (i_var - num_col) as usize;
                lower = lp.row_lower_[i_row];
                upper = lp.row_upper_[i_row];
                value = solution.row_value[i_row];
                if have_dual_solution {
                    dual = solution.row_dual[i_row];
                }
                integrality = HighsVarType::kContinuous;
            }
            // Flip dual according to lp.sense_
            dual *= (lp.sense_ as HighsInt) as f64;
            get_variable_kkt_failures(
                primal_feasibility_tolerance,
                dual_feasibility_tolerance,
                mip_feasibility_tolerance,
                lower,
                upper,
                value,
                dual,
                integrality,
                &mut primal_infeasibility,
                &mut dual_infeasibility,
                &mut semi_infeasibility,
                &mut at_status,
                &mut mid_status,
                0,
            );
            if pass == 0 {
                // If the primal value is close to a bound then include the bound
                // in the active bound norm
                if at_status == kHighsSolutionLo {
                    info.active_bound_norm = lower.abs().max_cpp(info.active_bound_norm);
                } else if at_status == kHighsSolutionUp {
                    info.active_bound_norm = upper.abs().max_cpp(info.active_bound_norm);
                }
            } else {
                if primal_infeasibility > 0.0 {
                    // Accumulate primal infeasibilities
                    if primal_infeasibility > primal_feasibility_tolerance {
                        info.num_primal_infeasibilities += 1;
                    }
                    if info.max_primal_infeasibility < primal_infeasibility {
                        info.max_primal_infeasibility = primal_infeasibility;
                    }
                    info.sum_primal_infeasibilities += primal_infeasibility;
                    // Determine the denominator for the relative primal
                    // infeasibility
                    let mut relative_bound_measure = info.active_bound_norm;
                    if at_status == kHighsSolutionNo {
                        if mid_status == kHighsSolutionNo || mid_status == kHighsSolutionLo {
                            relative_bound_measure = lower.abs().max_cpp(relative_bound_measure);
                        } else {
                            debug_assert!(mid_status == kHighsSolutionUp);
                            relative_bound_measure = upper.abs().max_cpp(relative_bound_measure);
                        }
                    }
                    let relative_primal_infeasibility = primal_infeasibility / (1.0 + relative_bound_measure);

                    if relative_primal_infeasibility > primal_feasibility_tolerance {
                        info.num_relative_primal_infeasibilities += 1;
                    }
                    if info.max_relative_primal_infeasibility < relative_primal_infeasibility {
                        info.max_relative_primal_infeasibility = relative_primal_infeasibility;
                    }
                }
                if semi_infeasibility > 0.0 {
                    // Accumulate semi infeasibilities
                    info.num_semi_infeasibilities += 1;
                    if info.max_semi_infeasibility < semi_infeasibility {
                        info.max_semi_infeasibility = semi_infeasibility;
                    }
                    info.sum_semi_infeasibilities += semi_infeasibility;
                }
                if have_dual_solution && dual_infeasibility > 0.0 {
                    // Accumulate dual infeasibilities
                    if dual_infeasibility > dual_feasibility_tolerance {
                        info.num_dual_infeasibilities += 1;
                    }
                    if info.max_dual_infeasibility < dual_infeasibility {
                        info.max_dual_infeasibility = dual_infeasibility;
                    }
                    info.sum_dual_infeasibilities += dual_infeasibility;

                    // Determine the denominator for the relative dual
                    // infeasibility
                    let mut relative_cost_measure = info.active_cost_norm;
                    if is_col && cost != 0.0 && dual * dual >= dual_feasibility_tolerance {
                        relative_cost_measure = effective_cost.abs().max_cpp(relative_cost_measure);
                    }
                    let relative_dual_infeasibility = dual_infeasibility / (1.0 + relative_cost_measure);

                    if relative_dual_infeasibility > dual_feasibility_tolerance {
                        info.num_relative_dual_infeasibilities += 1;
                    }
                    if info.max_relative_dual_infeasibility < relative_dual_infeasibility {
                        info.max_relative_dual_infeasibility = relative_dual_infeasibility;
                    }
                }
                if !is_col && get_residuals {
                    let i_row = (i_var - num_col) as usize;
                    let primal_residual_error = (primal_activity[i_row] - solution.row_value[i_row]).abs();
                    let relative_primal_residual_error = primal_residual_error / (1.0 + info.active_bound_norm);

                    if primal_residual_error > primal_residual_tolerance {
                        info.num_primal_residual_errors += 1;
                    }
                    if info.max_primal_residual_error < primal_residual_error {
                        info.max_primal_residual_error = primal_residual_error;
                    }
                    if relative_primal_residual_error > primal_residual_tolerance {
                        info.num_relative_primal_residual_errors += 1;
                    }
                    if info.max_relative_primal_residual_error < relative_primal_residual_error {
                        info.max_relative_primal_residual_error = relative_primal_residual_error;
                    }
                }
                if is_col && get_residuals && have_dual_solution {
                    let i_col = i_var as usize;
                    let dual_residual_error = (dual_activity[i_col] + solution.col_dual[i_col]).abs();
                    let relative_dual_residual_error = dual_residual_error / (1.0 + info.active_cost_norm);

                    if dual_residual_error > dual_residual_tolerance {
                        info.num_dual_residual_errors += 1;
                    }
                    if info.max_dual_residual_error < dual_residual_error {
                        info.max_dual_residual_error = dual_residual_error;
                    }
                    if relative_dual_residual_error > dual_residual_tolerance {
                        info.num_relative_dual_residual_errors += 1;
                    }
                    if info.max_relative_dual_residual_error < relative_dual_residual_error {
                        info.max_relative_dual_residual_error = relative_dual_residual_error;
                    }
                }
            }
            if pass == 1 && i_var == num_col - 1 {
                max_col_primal_infeasibility = info.max_primal_infeasibility;
                max_col_dual_infeasibility = info.max_dual_infeasibility;

                max_relative_col_primal_infeasibility = info.max_relative_primal_infeasibility;
                max_relative_col_dual_infeasibility = info.max_relative_dual_infeasibility;

                info.max_primal_infeasibility = 0.0;
                info.max_dual_infeasibility = 0.0;

                info.max_relative_primal_infeasibility = 0.0;
                info.max_relative_dual_infeasibility = 0.0;
            }
        }
    }

    let max_row_primal_infeasibility = info.max_primal_infeasibility;
    let max_row_dual_infeasibility = info.max_dual_infeasibility;

    let max_relative_row_primal_infeasibility = info.max_relative_primal_infeasibility;
    let max_relative_row_dual_infeasibility = info.max_relative_dual_infeasibility;

    info.max_primal_infeasibility = max_col_primal_infeasibility.max_cpp(max_row_primal_infeasibility);
    info.max_dual_infeasibility = max_col_dual_infeasibility.max_cpp(max_row_dual_infeasibility);

    info.max_relative_primal_infeasibility =
        max_relative_col_primal_infeasibility.max_cpp(max_relative_row_primal_infeasibility);
    info.max_relative_dual_infeasibility = max_relative_col_dual_infeasibility.max_cpp(max_relative_row_dual_infeasibility);

    if have_dual_solution {
        // Determine the sum of complementarity violations
        let have_values = get_complementarity_violations(
            lp,
            solution,
            optimality_tolerance,
            &mut info.num_complementarity_violations,
            &mut info.max_complementarity_violation,
        );
        debug_assert!(have_values);
        let _ = have_values;
    }

    if have_dual_solution {
        // Determine the primal-dual objective error, using the PDLP
        // relative primal-dual objective error
        let gradient_p = if is_qp { Some(gradient) } else { None };
        let primal_objective_value = info.objective_function_value;
        let mut dual_objective_value = 0.0;
        if compute_dual_objective_value_gradient(gradient_p, lp, solution, &mut dual_objective_value) {
            let difference = (primal_objective_value - dual_objective_value).abs();
            let denominator = 1.0 + (primal_objective_value - lp.offset_).abs() + (dual_objective_value - lp.offset_).abs();
            // An overflowing denominator would turn a finite difference into a spurious zero gap.
            if difference.is_finite() && denominator.is_finite() {
                info.primal_dual_objective_error = difference / denominator;
            }
        }
        if info.objective_gap_failed() {
            highs_log_user(&options.log_options, HighsLogType::kWarning,
                "Primal-dual objective error unavailable: nonfinite objective arithmetic\n");
        }
    }

    if printf_kkt || options.log_dev_level > 0 {
        let lo = &options.log_options;
        crate::highs_log_dev!(
            lo,
            HighsLogType::kInfo,
            "getKktFailures:: cost norm = {}; bound norm = {}\n",
            fg(info.active_cost_norm, 8, 3),
            fg(info.active_bound_norm, 8, 3),
        );
        highs_log_dev(
            lo,
            HighsLogType::kInfo,
            "getKktFailures:                      LP  (abs / rel)         Col (abs / rel)         Row (abs / rel)\n",
        );
        crate::highs_log_dev!(
            lo,
            HighsLogType::kInfo,
            "getKktFailures: primal infeasibility {} / {}     {} / {}     {} / {}\n",
            fg(info.max_primal_infeasibility, 8, 3),
            fg(info.max_relative_primal_infeasibility, 8, 3),
            fg(max_col_primal_infeasibility, 8, 3),
            fg(max_relative_col_primal_infeasibility, 8, 3),
            fg(max_row_primal_infeasibility, 8, 3),
            fg(max_relative_row_primal_infeasibility, 8, 3),
        );
        if have_dual_solution {
            crate::highs_log_dev!(
                lo,
                HighsLogType::kInfo,
                "getKktFailures:   dual infeasibility {} / {}     {} / {}     {} / {}\n",
                fg(info.max_dual_infeasibility, 8, 3),
                fg(info.max_relative_dual_infeasibility, 8, 3),
                fg(max_col_dual_infeasibility, 8, 3),
                fg(max_relative_col_dual_infeasibility, 8, 3),
                fg(max_row_dual_infeasibility, 8, 3),
                fg(max_relative_row_dual_infeasibility, 8, 3),
            );
        }
        if get_residuals {
            crate::highs_log_dev!(
                lo,
                HighsLogType::kInfo,
                "getKktFailures: primal residual      {} / {}\n",
                fg(info.max_primal_residual_error, 8, 3),
                fg(info.max_relative_primal_residual_error, 8, 3),
            );
            if have_dual_solution {
                crate::highs_log_dev!(
                    lo,
                    HighsLogType::kInfo,
                    "getKktFailures:   dual residual      {} / {}\n",
                    fg(info.max_dual_residual_error, 8, 3),
                    fg(info.max_relative_dual_residual_error, 8, 3),
                );
            }
        }
        if !is_qp && have_dual_solution {
            crate::highs_log_dev!(
                lo,
                HighsLogType::kInfo,
                "getKktFailures: objective gap        {}\n", fg(info.primal_dual_objective_error, 8, 3),
            );
        }
    }
    // Assign primal (and possibly dual) solution status according to
    // existence of primal and dual feasibilities
    if info.num_primal_infeasibilities + info.num_semi_infeasibilities != 0 {
        info.primal_solution_status = kSolutionStatusInfeasible;
    } else {
        info.primal_solution_status = kSolutionStatusFeasible;
    }
    if have_dual_solution {
        if info.num_dual_infeasibilities != 0 {
            info.dual_solution_status = kSolutionStatusInfeasible;
        } else {
            info.dual_solution_status = kSolutionStatusFeasible;
        }
    }
}

/// Gets the KKT failures for a variable.
#[allow(clippy::too_many_arguments)]
pub fn get_variable_kkt_failures(
    primal_feasibility_tolerance: f64,
    _dual_feasibility_tolerance: f64,
    mip_feasibility_tolerance: f64,
    lower: f64,
    upper: f64,
    value: f64,
    dual: f64,
    integrality: HighsVarType,
    primal_infeasibility: &mut f64,
    dual_infeasibility: &mut f64,
    semi_infeasibility: &mut f64,
    at_status: &mut u8,
    mid_status: &mut u8,
    _index: HighsInt,
) {
    let infeasibility_residual = infeasibility(lower, value, upper, primal_feasibility_tolerance);
    *primal_infeasibility = infeasibility_residual.1;
    *semi_infeasibility = 0.0;
    // Determine whether this value is close to a bound
    *at_status = kHighsSolutionNo;
    let mut bound_residual = (lower - value).abs();
    if bound_residual * bound_residual <= primal_feasibility_tolerance {
        // Close to lower bound
        *at_status = kHighsSolutionLo;
    } else {
        // Not close to lower bound: maybe close to upper bound
        bound_residual = (value - upper).abs();
        if bound_residual * bound_residual <= primal_feasibility_tolerance {
            *at_status = kHighsSolutionUp;
        }
    }
    *mid_status = kHighsSolutionNo;
    if lower < upper {
        let length = upper - lower;
        if lower <= -kHighsInf && upper >= kHighsInf {
            // Free variable
            *dual_infeasibility = dual.abs();
        } else if length * length > primal_feasibility_tolerance {
            let middle = (lower + upper) * 0.5;
            if value < middle {
                *mid_status = kHighsSolutionLo;
                *dual_infeasibility = (-dual).max_cpp(0.0);
            } else {
                *mid_status = kHighsSolutionUp;
                *dual_infeasibility = dual.max_cpp(0.0);
            }
        } else {
            *dual_infeasibility = 0.0;
        }
    } else {
        // Fixed variable
        *dual_infeasibility = 0.0;
    }
    // Account for semi-variables
    let semi_variable = integrality == HighsVarType::kSemiContinuous || integrality == HighsVarType::kSemiInteger;
    let mid = primal_feasibility_tolerance.max_cpp(lower * 0.5);

    if semi_variable {
        *primal_infeasibility = 0.0;
        *semi_infeasibility = 0.0;
        if value < mid {
            *semi_infeasibility = value.abs();
            if *semi_infeasibility < mip_feasibility_tolerance {
                *semi_infeasibility = 0.0;
            }
        } else {
            if value < lower {
                *semi_infeasibility = lower - value;
            } else if value > upper {
                *semi_infeasibility = value - upper;
            }
            debug_assert!(*semi_infeasibility >= 0.0);
            if *semi_infeasibility < primal_feasibility_tolerance {
                *semi_infeasibility = 0.0;
            }
        }
    }
}

pub fn get_effective_costs(lp: &HighsLp, _options: &HighsOptions) -> Vec<f64> {
    const kUsed: HighsInt = -2;
    const kFree: HighsInt = -1;
    let mut effective_costs = lp.col_cost_.clone();
    let mut col_count: Vec<HighsInt> = Vec::with_capacity(lp.num_col_ as usize);
    let mut row_id: Vec<HighsInt> = vec![kFree; lp.num_row_ as usize];
    let mut row_of_id: Vec<HighsInt> = Vec::new();
    let mut col_of_id: Vec<HighsInt> = Vec::new();
    let mut row_mu_of_id: Vec<f64> = Vec::new();

    let a = &lp.a_matrix_;
    debug_assert!(a.is_colwise());
    for i_col in 0..lp.num_col_ as usize {
        col_count.push(a.start_[i_col + 1] - a.start_[i_col]);
    }
    loop {
        col_of_id.clear();
        row_of_id.clear();
        row_mu_of_id.clear();
        let mut num_id: HighsInt = 0;
        for i_col in 0..lp.num_col_ as usize {
            let free_column_singleton = col_count[i_col] == 1
                && lp.col_lower_[i_col] == -kHighsInf
                && lp.col_upper_[i_col] == kHighsInf
                && effective_costs[i_col] != 0.0;
            if !free_column_singleton {
                continue;
            }
            let mut i_el = a.start_[i_col];
            let mut i_row: HighsInt = -1;
            while i_el < a.start_[i_col + 1] {
                let this_row = a.index_[i_el as usize];
                if row_id[this_row as usize] == kFree {
                    i_row = this_row;
                    break;
                }
                i_el += 1;
            }
            if i_row < 0 {
                continue;
            }
            let i_row_u = i_row as usize;
            // Row must be an equation
            if lp.row_lower_[i_row_u] != lp.row_upper_[i_row_u] {
                continue;
            }
            col_count[i_col] = 0;
            col_of_id.push(i_col as HighsInt);
            row_of_id.push(i_row);
            row_mu_of_id.push(effective_costs[i_col] / a.value_[i_el as usize]);
            row_id[i_row_u] = num_id;
            num_id += 1;
        }
        if num_id == 0 {
            break;
        }
        // Now pass through the matrix, adding multiples of selected rows
        // into the objective
        for i_col in 0..lp.num_col_ as usize {
            if col_count[i_col] == 0 {
                continue;
            }
            for i_el in a.start_[i_col] as usize..a.start_[i_col + 1] as usize {
                let id = row_id[a.index_[i_el] as usize];
                if id < 0 {
                    continue;
                }
                let row_mu = row_mu_of_id[id as usize];
                col_count[i_col] -= 1;
                effective_costs[i_col] -= row_mu * a.value_[i_el];
            }
        }
        for id in 0..num_id as usize {
            let i_col = col_of_id[id] as usize;
            let i_row = row_of_id[id] as usize;
            row_id[i_row] = kUsed;
            effective_costs[i_col] = 0.0;
        }
    }
    effective_costs
}

pub fn get_primal_dual_glpsol_errors(
    options: &HighsOptions,
    lp: &HighsLp,
    gradient: &[f64],
    solution: &HighsSolution,
    primal_dual_errors: &mut HighsPrimalDualErrors,
) {
    let errors = primal_dual_errors;
    let primal = &mut errors.glpsol_max_primal_infeasibility;
    let dual = &mut errors.glpsol_max_dual_infeasibility;
    primal.invalidate();
    dual.invalidate();
    let nc = lp.num_col_ as usize;
    let nr = lp.num_row_ as usize;
    debug_assert!(solution.value_valid || !solution.dual_valid);
    if solution.value_valid {
        debug_assert!(solution.col_value.len() >= nc && solution.row_value.len() >= nr);
        primal.reset();
        errors.glpsol_num_primal_residual_errors = 0;
        errors.glpsol_max_primal_residual.reset();
    } else {
        errors.glpsol_num_primal_residual_errors = kHighsIllegalResidualCount;
        errors.glpsol_max_primal_residual.invalidate();
    }
    if solution.dual_valid {
        debug_assert!(solution.col_dual.len() >= nc && solution.row_dual.len() >= nr);
        dual.reset();
        errors.glpsol_num_dual_residual_errors = 0;
        errors.glpsol_max_dual_residual.reset();
    } else {
        errors.glpsol_num_dual_residual_errors = kHighsIllegalResidualCount;
        errors.glpsol_max_dual_residual.invalidate();
    }
    if !solution.value_valid {
        return;
    }
    // The C++ accumulates these sums but never reduces them to residuals.
    let mut primal_positive_sum = vec![0.0; nr];
    let mut primal_negative_sum = vec![0.0; nr];
    let mut dual_positive_sum = vec![0.0; if solution.dual_valid { nc } else { 0 }];
    let mut dual_negative_sum = vec![0.0; dual_positive_sum.len()];
    let mut dual_value = 0.0;
    for i in 0..nc + nr {
        let (lower, upper, value, integrality) = if i < nc {
            if solution.dual_valid {
                dual_value = solution.col_dual[i];
            }
            let kind = if lp.integrality_.is_empty() { HighsVarType::kContinuous } else { lp.integrality_[i] };
            (lp.col_lower_[i], lp.col_upper_[i], solution.col_value[i], kind)
        } else {
            let row = i - nc;
            if solution.dual_valid {
                dual_value = solution.row_dual[row];
            }
            (lp.row_lower_[row], lp.row_upper_[row], solution.row_value[row], HighsVarType::kContinuous)
        };
        dual_value *= lp.sense_ as HighsInt as f64;
        let (mut p, mut d, mut semi, mut at, mut mid) = (0.0, 0.0, 0.0, 0, 0);
        get_variable_kkt_failures(
            options.primal_feasibility_tolerance, options.dual_feasibility_tolerance, options.mip_feasibility_tolerance,
            lower, upper, value, dual_value, integrality, &mut p, &mut d, &mut semi, &mut at, &mut mid, -1,
        );
        if p < semi {
            p = semi;
        }
        let relative = if mid == kHighsSolutionLo {
            p / (1.0 + lower.abs())
        } else if mid == kHighsSolutionUp {
            p / (1.0 + upper.abs())
        } else if lower > -kHighsInf {
            p / (1.0 + lower.abs())
        } else {
            0.0
        };
        if primal.absolute_value < p {
            primal.absolute_value = p;
            primal.absolute_index = i as HighsInt;
        }
        if primal.relative_value < relative {
            primal.relative_value = relative;
            primal.relative_index = i as HighsInt;
        }
        if solution.dual_valid && dual.absolute_value < d {
            dual.absolute_value = d;
            dual.absolute_index = i as HighsInt;
        }
        if i >= nc {
            continue;
        }
        if solution.dual_valid {
            if gradient[i] > 0.0 {
                dual_positive_sum[i] = gradient[i];
            } else {
                dual_negative_sum[i] = -gradient[i];
            }
        }
        let a = &lp.a_matrix_;
        for el in a.start_[i] as usize..a.start_[i + 1] as usize {
            let row = a.index_[el] as usize;
            let term = value * a.value_[el];
            if term > 0.0 {
                primal_positive_sum[row] += term;
            } else {
                primal_negative_sum[row] -= term;
            }
            if solution.dual_valid {
                let term = -solution.row_dual[row] * a.value_[el];
                if term > 0.0 {
                    dual_positive_sum[i] += term;
                } else {
                    dual_negative_sum[i] -= term;
                }
            }
        }
    }
    dual.relative_value = dual.absolute_value;
    dual.relative_index = dual.absolute_index;
}

pub fn get_primal_dual_basis_errors(
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    primal_dual_errors: &mut HighsPrimalDualErrors,
) {
    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let have_primal_solution = solution.value_valid;
    let have_dual_solution = solution.dual_valid;
    let have_basis = basis.valid;
    debug_assert!(have_primal_solution || !have_dual_solution);
    debug_assert!(have_dual_solution || !have_basis);
    let e = primal_dual_errors;
    if have_basis {
        e.num_nonzero_basic_duals = 0;
        e.max_nonzero_basic_dual = 0.0;
        e.sum_nonzero_basic_duals = 0.0;
        e.num_off_bound_nonbasic = 0;
        e.max_off_bound_nonbasic = 0.0;
        e.sum_off_bound_nonbasic = 0.0;
    } else {
        e.num_nonzero_basic_duals = kHighsIllegalInfeasibilityCount;
        e.max_nonzero_basic_dual = kHighsIllegalInfeasibilityMeasure;
        e.sum_nonzero_basic_duals = kHighsIllegalInfeasibilityMeasure;
        e.num_off_bound_nonbasic = kHighsIllegalInfeasibilityCount;
        e.max_off_bound_nonbasic = kHighsIllegalInfeasibilityMeasure;
        e.sum_off_bound_nonbasic = kHighsIllegalInfeasibilityMeasure;
    }
    if !have_primal_solution || !have_basis {
        return;
    }
    let num_col = lp.num_col_;
    for i_var in 0..(lp.num_col_ + lp.num_row_) {
        let (lower, upper, value, mut dual, status);
        if i_var < num_col {
            let i_col = i_var as usize;
            lower = lp.col_lower_[i_col];
            upper = lp.col_upper_[i_col];
            value = solution.col_value[i_col];
            dual = solution.col_dual[i_col];
            status = basis.col_status[i_col];
        } else {
            let i_row = (i_var - num_col) as usize;
            lower = lp.row_lower_[i_row];
            upper = lp.row_upper_[i_row];
            value = solution.row_value[i_row];
            dual = solution.row_dual[i_row];
            status = basis.row_status[i_row];
        }
        let value_residual = (lower - value).abs().min_cpp((value - upper).abs());
        dual *= (lp.sense_ as HighsInt) as f64;
        let mut status_value_ok = true;
        if status == HighsBasisStatus::kLower {
            if lower.abs() / primal_feasibility_tolerance < 1e-16 {
                status_value_ok =
                    value >= lower - primal_feasibility_tolerance && value <= lower + primal_feasibility_tolerance;
            }
        } else if status == HighsBasisStatus::kUpper && upper.abs() / primal_feasibility_tolerance < 1e-16 {
            status_value_ok = value >= upper - primal_feasibility_tolerance && value <= upper + primal_feasibility_tolerance;
        }
        if !status_value_ok {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "getPrimalDualBasisErrors: {} {} status-value error: [{}; {}; {}] has residual {}\n",
                    if i_var < num_col { "Column" } else { "Row   " },
                    if i_var < num_col { i_var } else { i_var - num_col },
                    fg(lower, 23, 18),
                    fg(value, 23, 18),
                    fg(upper, 23, 18),
                    c_format_g(value_residual, 6)
                ),
            );
        }
        debug_assert!(status_value_ok);
        if status == HighsBasisStatus::kBasic {
            let abs_basic_dual = dual.abs();
            if abs_basic_dual > 0.0 {
                e.num_nonzero_basic_duals += 1;
                e.max_nonzero_basic_dual = abs_basic_dual.max_cpp(e.max_nonzero_basic_dual);
                e.sum_nonzero_basic_duals += abs_basic_dual;
            }
        } else {
            let off_bound_nonbasic = value_residual;
            if off_bound_nonbasic > 0.0 {
                e.num_off_bound_nonbasic += 1;
            }
            e.max_off_bound_nonbasic = off_bound_nonbasic.max_cpp(e.max_off_bound_nonbasic);
            e.sum_off_bound_nonbasic += off_bound_nonbasic;
        }
    }
}

pub fn get_complementarity_violations(
    lp: &HighsLp,
    solution: &HighsSolution,
    optimality_tolerance: f64,
    num_complementarity_violation: &mut HighsInt,
    max_complementarity_violation: &mut f64,
) -> bool {
    *num_complementarity_violation = kHighsIllegalComplementarityCount;
    *max_complementarity_violation = kHighsIllegalComplementarityViolation;
    if !solution.dual_valid {
        return false;
    }
    *num_complementarity_violation = 0;
    *max_complementarity_violation = 0.0;
    let num_col = lp.num_col_ as usize;
    for i_var in 0..(lp.num_col_ + lp.num_row_) as usize {
        let is_col = i_var < num_col;
        let i_row = i_var.wrapping_sub(num_col);
        let primal = if is_col { solution.col_value[i_var] } else { solution.row_value[i_row] };
        let dual = if is_col { solution.col_dual[i_var] } else { solution.row_dual[i_row] };
        let lower = if is_col { lp.col_lower_[i_var] } else { lp.row_lower_[i_row] };
        let upper = if is_col { lp.col_upper_[i_var] } else { lp.row_upper_[i_row] };
        let primal_residual = if lower <= -kHighsInf && upper >= kHighsInf {
            // Free
            1.0
        } else {
            let mid = (lower + upper) * 0.5;
            if primal < mid { (lower - primal).abs() } else { (upper - primal).abs() }
        };
        let dual_residual = dual.abs();
        let complementarity_violation = primal_residual * dual_residual;
        if complementarity_violation > optimality_tolerance {
            *num_complementarity_violation += 1;
        }
        *max_complementarity_violation = complementarity_violation.max_cpp(*max_complementarity_violation);
    }
    true
}

pub fn lp_no_basis_kkt_check(
    model_status: &mut HighsModelStatus,
    info: &mut HighsInfo,
    lp: &HighsLp,
    solution: &HighsSolution,
    options: &HighsOptions,
    message: &str,
) {
    let basis = HighsBasis::default();
    lp_kkt_check(model_status, info, lp, solution, &basis, options, message);
}

pub fn lp_kkt_check(
    model_status: &mut HighsModelStatus,
    info: &mut HighsInfo,
    lp: &HighsLp,
    solution: &HighsSolution,
    basis: &HighsBasis,
    options: &HighsOptions,
    message: &str,
) {
    if !solution.value_valid {
        return;
    }
    let log_options = &options.log_options;
    let mut primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let mut dual_feasibility_tolerance = options.dual_feasibility_tolerance;
    let mut primal_residual_tolerance = options.primal_residual_tolerance;
    let mut dual_residual_tolerance = options.dual_residual_tolerance;
    let mut optimality_tolerance = options.optimality_tolerance;
    if options.kkt_tolerance != kDefaultKktTolerance {
        primal_feasibility_tolerance = options.kkt_tolerance;
        dual_feasibility_tolerance = options.kkt_tolerance;
        primal_residual_tolerance = options.kkt_tolerance;
        dual_residual_tolerance = options.kkt_tolerance;
        optimality_tolerance = options.kkt_tolerance;
    }
    info.objective_function_value = lp.objective_value(&solution.col_value);
    let get_residuals = !basis.valid;
    get_lp_kkt_failures(options, lp, solution, basis, info, None, get_residuals);
    if info.objective_gap_failed() {
        if *model_status == HighsModelStatus::kOptimal {
            *model_status = HighsModelStatus::kUnknown;
        }
        return;
    }
    if *model_status == HighsModelStatus::kOptimal {
        report_kkt_failures(lp, options, info, message);
    }
    if *model_status == HighsModelStatus::kUnboundedOrInfeasible
        && info.num_primal_infeasibilities == 0
        && (!get_residuals || info.num_primal_residual_errors == 0)
    {
        *model_status = HighsModelStatus::kUnbounded;
    }
    let was_optimal = *model_status == HighsModelStatus::kOptimal;
    let mut written_optimality_error_header = false;

    let mut found_optimality_error = || {
        if !was_optimal || written_optimality_error_header {
            return;
        }
        highs_log_user(log_options, HighsLogType::kWarning, "LP solver claims optimality, but with\n");
        written_optimality_error_header = true;
    };

    let mut max_primal_tolerance_relative_violation: f64 = 0.0;
    let mut max_dual_tolerance_relative_violation: f64 = 0.0;
    let mut primal_dual_objective_tolerance_relative_violation = 0.0;
    // A solution may be optimal with violations up to 100 times the
    // tolerances. Without a claim of optimality it is primal feasible, and so
    // may be promoted to optimal, only within the primal tolerances themselves:
    // HiGHS reports its point as the solution, so the point is held to them.
    let max_allowed_tolerance_relative_violation = 1e2;
    let max_allowed_primal_tolerance_relative_violation =
        if was_optimal { max_allowed_tolerance_relative_violation } else { 1.0 };
    if basis.valid {
        if info.num_primal_infeasibilities > 0 {
            max_primal_tolerance_relative_violation = (info.max_primal_infeasibility / primal_feasibility_tolerance)
                .max_cpp(max_primal_tolerance_relative_violation);
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max/sum {:>6} / {} / {} primal infeasibilities       (tolerance = {})\n",
                        info.num_primal_infeasibilities,
                        fg(info.max_primal_infeasibility, 8, 3),
                        fg(info.sum_primal_infeasibilities, 8, 3),
                        fe(primal_feasibility_tolerance, 4, 0)
                    ),
                );
            }
        }
        if info.num_dual_infeasibilities > 0 {
            max_dual_tolerance_relative_violation =
                (info.max_dual_infeasibility / dual_feasibility_tolerance).max_cpp(max_dual_tolerance_relative_violation);
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max/sum {:>6} / {} / {}   dual infeasibilities       (tolerance = {})\n",
                        info.num_dual_infeasibilities,
                        fg(info.max_dual_infeasibility, 8, 3),
                        fg(info.sum_dual_infeasibilities, 8, 3),
                        fe(dual_feasibility_tolerance, 4, 0)
                    ),
                );
            }
        }
        let mut unexpected_error_if_optimal = info.num_complementarity_violations != 0;
        let mut local_dual_objective = 0.0;
        if info.primal_dual_objective_error > optimality_tolerance {
            let ok_dual_objective = compute_dual_objective_value_gradient(None, lp, solution, &mut local_dual_objective);
            debug_assert!(ok_dual_objective);
            let _ = ok_dual_objective;
            if info.objective_function_value * info.objective_function_value > optimality_tolerance
                && local_dual_objective * local_dual_objective > optimality_tolerance
            {
                unexpected_error_if_optimal = true;
            }
        }
        let have_residual_errors = info.num_primal_residual_errors != kHighsIllegalResidualCount;
        if have_residual_errors {
            unexpected_error_if_optimal = unexpected_error_if_optimal
                || info.num_relative_primal_residual_errors != 0
                || info.num_relative_dual_residual_errors != 0;
            max_primal_tolerance_relative_violation = (info.max_relative_primal_residual_error / primal_residual_tolerance)
                .max_cpp(max_primal_tolerance_relative_violation);
            max_dual_tolerance_relative_violation = (info.max_relative_dual_residual_error / dual_residual_tolerance)
                .max_cpp(max_dual_tolerance_relative_violation);
        }
        primal_dual_objective_tolerance_relative_violation = info.primal_dual_objective_error / optimality_tolerance;

        if was_optimal && unexpected_error_if_optimal {
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "Optimal basic solution has {} complementarity violations and {} primal dual objective error from primal (dual) objective = {} ({})\n",
                    info.num_complementarity_violations,
                    c_format_g(info.primal_dual_objective_error, 6),
                    c_format_g(info.objective_function_value, 6),
                    c_format_g(local_dual_objective, 6)
                ),
            );
            if have_residual_errors {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max {:>6} / {}  relative primal residual errors         (tolerance = {})\n",
                        info.num_relative_primal_residual_errors,
                        fg(info.max_relative_primal_residual_error, 8, 3),
                        fe(primal_residual_tolerance, 4, 0)
                    ),
                );
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max {:>6} / {}  relative   dual residual errors         (tolerance = {})\n",
                        info.num_relative_dual_residual_errors,
                        fg(info.max_relative_dual_residual_error, 8, 3),
                        fe(dual_residual_tolerance, 4, 0)
                    ),
                );
            }
            debug_assert!(info.num_complementarity_violations == 0);
            debug_assert!(info.primal_dual_objective_error <= optimality_tolerance);
            if have_residual_errors {
                debug_assert!(info.num_relative_primal_residual_errors == 0);
                debug_assert!(info.num_relative_dual_residual_errors == 0);
            }
        }
        if info.num_primal_infeasibilities != 0 {
            debug_assert!(info.primal_solution_status == kSolutionStatusInfeasible);
        } else {
            info.primal_solution_status = kSolutionStatusFeasible;
        }
        if info.num_dual_infeasibilities != 0 {
            debug_assert!(info.dual_solution_status == kSolutionStatusInfeasible);
        } else {
            info.dual_solution_status = kSolutionStatusFeasible;
        }
        if max_primal_tolerance_relative_violation > max_allowed_primal_tolerance_relative_violation {
            info.primal_solution_status = kSolutionStatusInfeasible;
        }
        if max_dual_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            info.dual_solution_status = kSolutionStatusInfeasible;
        }
    } else {
        let mut tolerance_relative_violation = info.max_relative_primal_infeasibility / primal_feasibility_tolerance;
        max_primal_tolerance_relative_violation =
            tolerance_relative_violation.max_cpp(max_primal_tolerance_relative_violation);
        if info.num_relative_primal_infeasibilities > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max {:>6} / {} relative primal infeasibilities (tolerance = {})\n",
                        info.num_relative_primal_infeasibilities,
                        fg(info.max_relative_primal_infeasibility, 8, 3),
                        fe(primal_feasibility_tolerance, 4, 0)
                    ),
                );
            }
        }
        tolerance_relative_violation = info.max_relative_dual_infeasibility / dual_feasibility_tolerance;
        max_dual_tolerance_relative_violation = tolerance_relative_violation.max_cpp(max_dual_tolerance_relative_violation);
        if info.num_relative_dual_infeasibilities > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max {:>6} / {} relative   dual infeasibilities (tolerance = {})\n",
                        info.num_relative_dual_infeasibilities,
                        fg(info.max_relative_dual_infeasibility, 8, 3),
                        fe(dual_feasibility_tolerance, 4, 0)
                    ),
                );
            }
        }
        tolerance_relative_violation = info.max_relative_primal_residual_error / primal_residual_tolerance;
        max_primal_tolerance_relative_violation =
            tolerance_relative_violation.max_cpp(max_primal_tolerance_relative_violation);
        if info.num_relative_primal_residual_errors > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max {:>6} / {} relative primal residual errors (tolerance = {})\n",
                        info.num_relative_primal_residual_errors,
                        fg(info.max_relative_primal_residual_error, 8, 3),
                        fe(primal_residual_tolerance, 4, 0)
                    ),
                );
            }
        }
        tolerance_relative_violation = info.max_relative_dual_residual_error / dual_residual_tolerance;
        max_dual_tolerance_relative_violation = tolerance_relative_violation.max_cpp(max_dual_tolerance_relative_violation);
        if info.num_relative_dual_residual_errors > 0 {
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   num/max {:>6} / {} relative   dual residual errors (tolerance = {})\n",
                        info.num_relative_dual_residual_errors,
                        fg(info.max_relative_dual_residual_error, 8, 3),
                        fe(dual_residual_tolerance, 4, 0)
                    ),
                );
            }
        }
        if info.primal_dual_objective_error > optimality_tolerance {
            primal_dual_objective_tolerance_relative_violation = info.primal_dual_objective_error / optimality_tolerance;
            found_optimality_error();
            if was_optimal {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "                    {} relative P-D objective error    (tolerance = {})\n",
                        fg(info.primal_dual_objective_error, 8, 3),
                        fe(optimality_tolerance, 4, 0)
                    ),
                );
            }
        }
        // Relative measures divide by norms of the whole LP, so a row can be
        // violated by far more than the tolerance. Without a claim of
        // optimality, hold the point to the tolerances as absolute ones too.
        if !was_optimal {
            max_primal_tolerance_relative_violation = max_primal_tolerance_relative_violation
                .max_cpp(info.max_primal_infeasibility / primal_feasibility_tolerance)
                .max_cpp(info.max_primal_residual_error / primal_residual_tolerance);
        }
        info.primal_solution_status = if max_primal_tolerance_relative_violation > max_allowed_primal_tolerance_relative_violation {
            kSolutionStatusInfeasible
        } else {
            kSolutionStatusFeasible
        };
        info.dual_solution_status = if max_dual_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            kSolutionStatusInfeasible
        } else {
            kSolutionStatusFeasible
        };
    }
    let mut max_tolerance_relative_violation = primal_dual_objective_tolerance_relative_violation;
    max_tolerance_relative_violation = max_primal_tolerance_relative_violation.max_cpp(max_tolerance_relative_violation);
    max_tolerance_relative_violation = max_dual_tolerance_relative_violation.max_cpp(max_tolerance_relative_violation);
    if *model_status == HighsModelStatus::kOptimal {
        if max_tolerance_relative_violation > max_allowed_tolerance_relative_violation {
            *model_status = HighsModelStatus::kUnknown;
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "Model status changed from \"Optimal\" to \"Unknown\" since relative violation of tolerances is {}\n",
                    fg(max_tolerance_relative_violation, 8, 3)
                ),
            );
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "         Using active cost norm = {}; active bound norm = {}\n",
                    fg(info.active_cost_norm, 8, 3),
                    fg(info.active_bound_norm, 8, 3)
                ),
            );
        } else if max_allowed_tolerance_relative_violation > 1.0 && max_tolerance_relative_violation > 1.0 {
            highs_log_user(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "Model status is \"Optimal\" since relative violation of tolerances is no more than {}\n",
                    fg(max_tolerance_relative_violation, 8, 3)
                ),
            );
        }
    } else if *model_status == HighsModelStatus::kUnknown
        && max_primal_tolerance_relative_violation <= max_allowed_primal_tolerance_relative_violation
        && max_tolerance_relative_violation <= max_allowed_tolerance_relative_violation
    {
        *model_status = HighsModelStatus::kOptimal;
        highs_log_user(log_options, HighsLogType::kWarning, "Model status changed from \"Unknown\" to \"Optimal\"\n");
    }
}

pub fn compute_dual_objective_value(model: &HighsModel, solution: &HighsSolution, dual_objective_value: &mut f64) -> bool {
    let lp = &model.lp_;
    if !solution.dual_valid || !model.is_qp() {
        return compute_dual_objective_value_gradient(None, lp, solution, dual_objective_value);
    }
    debug_assert!(solution.col_value.len() == lp.num_col_ as usize);
    let mut gradient = Vec::new();
    model.objective_gradient(&solution.col_value, &mut gradient);
    compute_dual_objective_value_gradient(Some(&gradient), lp, solution, dual_objective_value)
}

/// `computeDualObjectiveValue(const double* gradient, ...)`: None is nullptr
pub fn compute_dual_objective_value_gradient(
    gradient: Option<&[f64]>,
    lp: &HighsLp,
    solution: &HighsSolution,
    dual_objective_value: &mut f64,
) -> bool {
    *dual_objective_value = 0.0;
    if !solution.dual_valid {
        return false;
    }
    debug_assert!(solution.col_value.len() == lp.num_col_ as usize);
    debug_assert!(solution.col_dual.len() == lp.num_col_ as usize);
    debug_assert!(solution.row_value.len() == lp.num_row_ as usize);
    debug_assert!(solution.row_dual.len() == lp.num_row_ as usize);

    let mut extended_dual_objective_value = HighsCDouble::from(lp.offset_);
    if let Some(gradient) = gradient {
        let mut extended_quad_value = HighsCDouble::from(0.0);
        for i_col in 0..lp.num_col_ as usize {
            let extended_coefficient = HighsCDouble::from(lp.col_cost_[i_col]) - HighsCDouble::from(gradient[i_col]);
            extended_quad_value += extended_coefficient * solution.col_value[i_col];
        }
        extended_dual_objective_value += 0.5 * extended_quad_value;
    }
    let num_col = lp.num_col_ as usize;
    for i_var in 0..(lp.num_col_ + lp.num_row_) as usize {
        let is_col = i_var < num_col;
        let i_row = i_var.wrapping_sub(num_col);
        let primal = if is_col { solution.col_value[i_var] } else { solution.row_value[i_row] };
        let dual = if is_col { solution.col_dual[i_var] } else { solution.row_dual[i_row] };
        let lower = if is_col { lp.col_lower_[i_var] } else { lp.row_lower_[i_row] };
        let upper = if is_col { lp.col_upper_[i_var] } else { lp.row_upper_[i_row] };
        let bound = if lower <= -kHighsInf && upper >= kHighsInf {
            1.0
        } else {
            let mid = (lower + upper) * 0.5;
            if primal < mid { lower } else { upper }
        };
        extended_dual_objective_value += HighsCDouble::from(bound) * dual;
    }
    let value = f64::from(extended_dual_objective_value);
    if !value.is_finite() {
        return false;
    }
    *dual_objective_value = value;
    true
}

pub fn compute_objective_value(lp: &HighsLp, solution: &HighsSolution) -> f64 {
    let mut objective_value = 0.0;
    for i_col in 0..lp.num_col_ as usize {
        objective_value += lp.col_cost_[i_col] * solution.col_value[i_col];
    }
    objective_value += lp.offset_;
    objective_value
}

pub fn report_kkt_failures(lp: &HighsLp, options: &HighsOptions, info: &HighsInfo, message: &str) -> bool {
    let log_options = &options.log_options;
    let mut mip_feasibility_tolerance = options.mip_feasibility_tolerance;
    let mut primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let mut dual_feasibility_tolerance = options.dual_feasibility_tolerance;
    let mut primal_residual_tolerance = options.primal_residual_tolerance;
    let mut dual_residual_tolerance = options.dual_residual_tolerance;
    let mut optimality_tolerance = options.optimality_tolerance;
    let solved_as_mip = lp.is_mip() && !options.solve_relaxation;
    if solved_as_mip {
        primal_feasibility_tolerance = mip_feasibility_tolerance;
    } else if options.kkt_tolerance != kDefaultKktTolerance {
        mip_feasibility_tolerance = options.kkt_tolerance;
        primal_feasibility_tolerance = options.kkt_tolerance;
        dual_feasibility_tolerance = options.kkt_tolerance;
        primal_residual_tolerance = options.kkt_tolerance;
        dual_residual_tolerance = options.kkt_tolerance;
        optimality_tolerance = options.kkt_tolerance;
    }

    let force_report = options.log_dev_level >= kHighsLogDevLevelInfo;
    let complementarity_error = !solved_as_mip
        && (info.objective_gap_failed() || info.primal_dual_objective_error > optimality_tolerance);
    let integrality_error = solved_as_mip && info.max_integrality_violation >= mip_feasibility_tolerance;
    let has_kkt_failures = integrality_error
        || info.num_primal_infeasibilities > 0
        || info.num_dual_infeasibilities > 0
        || info.num_primal_residual_errors > 0
        || info.num_dual_residual_errors > 0
        || complementarity_error;
    if !has_kkt_failures && !force_report {
        return has_kkt_failures;
    }
    let log_type = if has_kkt_failures { HighsLogType::kWarning } else { HighsLogType::kInfo };
    highs_log_user(
        log_options,
        log_type,
        &format!("Solution optimality conditions{}{}\n", if message.is_empty() { "" } else { ": " }, message),
    );
    highs_log_user(
        log_options,
        HighsLogType::kInfo,
        &format!(
            "Using active cost norm = {}; active bound norm = {}\n",
            fg(info.active_cost_norm, 8, 3),
            fg(info.active_bound_norm, 8, 3)
        ),
    );
    if solved_as_mip && info.max_integrality_violation >= 0.0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "    max      {}                                  integrality violations     (tolerance = {})\n",
                fg(info.max_integrality_violation, 8, 3),
                fe(mip_feasibility_tolerance, 4, 0)
            ),
        );
    }
    if info.num_primal_infeasibilities >= 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "num/max {:>6} / {} (relative {:>6} / {}) primal infeasibilities     (tolerance = {})\n",
                info.num_primal_infeasibilities,
                fg(info.max_primal_infeasibility, 8, 3),
                info.num_relative_primal_infeasibilities,
                fg(info.max_relative_primal_infeasibility, 8, 3),
                fe(primal_feasibility_tolerance, 4, 0)
            ),
        );
    }
    if info.num_dual_infeasibilities >= 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "num/max {:>6} / {} (relative {:>6} / {})   dual infeasibilities     (tolerance = {})\n",
                info.num_dual_infeasibilities,
                fg(info.max_dual_infeasibility, 8, 3),
                info.num_relative_dual_infeasibilities,
                fg(info.max_relative_dual_infeasibility, 8, 3),
                fe(dual_feasibility_tolerance, 4, 0)
            ),
        );
    }
    if info.num_primal_residual_errors >= 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "num/max {:>6} / {} (relative {:>6} / {}) primal residual errors     (tolerance = {})\n",
                info.num_primal_residual_errors,
                fg(info.max_primal_residual_error, 8, 3),
                info.num_relative_primal_residual_errors,
                fg(info.max_relative_primal_residual_error, 8, 3),
                fe(primal_residual_tolerance, 4, 0)
            ),
        );
    }
    if info.num_dual_residual_errors >= 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "num/max {:>6} / {} (relative {:>6} / {})   dual residual errors     (tolerance = {})\n",
                info.num_dual_residual_errors,
                fg(info.max_dual_residual_error, 8, 3),
                info.num_relative_dual_residual_errors,
                fg(info.max_relative_dual_residual_error, 8, 3),
                fe(dual_residual_tolerance, 4, 0)
            ),
        );
    }
    if info.objective_gap_failed() {
        highs_log_user(log_options, log_type, "P-D objective error unavailable\n");
    } else if info.primal_dual_objective_error.is_finite() {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "                                         {} / {}  P-D objective error        (tolerance = {})\n",
                if info.primal_dual_objective_error > optimality_tolerance { 1 } else { 0 },
                fg(info.primal_dual_objective_error, 8, 3),
                fe(optimality_tolerance, 4, 0)
            ),
        );
    }
    has_kkt_failures
}

use crate::ipm::ipx_solution::IpxSolution;
use crate::lp_data::highs_status::HighsStatus;

// IPX omits free rows, so only those models need the row activities.
fn ipx_row_activities(lp: &HighsLp, num_row: HighsInt, x: &[f64]) -> Vec<f64> {
    if num_row == lp.num_row_ {
        return vec![];
    }
    let mut activity = vec![0.; lp.num_row_ as usize];
    let a = &lp.a_matrix_;
    for col in 0..lp.num_col_ as usize {
        for el in a.start_[col] as usize..a.start_[col + 1] as usize {
            activity[a.index_[el] as usize] += x[col] * a.value_[el];
        }
    }
    activity
}

fn finish_ipx_solution(lp: &HighsLp, solution: &mut HighsSolution) {
    if lp.sense_ == ObjSense::kMaximize {
        for dual in solution.col_dual.iter_mut().chain(&mut solution.row_dual) {
            *dual *= -1.;
        }
    }
    solution.value_valid = true;
    solution.dual_valid = true;
}

pub fn ipx_solution_to_highs_solution(
    _options: &HighsOptions, lp: &HighsLp, rhs: &[f64], constraint_type: &[u8],
    ipx_num_col: HighsInt, ipx_num_row: HighsInt, x: &[f64], slack_vars: &[f64],
    y: &[f64], zl: &[f64], zu: &[f64], solution: &mut HighsSolution,
) -> HighsStatus {
    let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
    let activity = ipx_row_activities(lp, ipx_num_row, x);
    solution.col_value = x[..n].to_vec();
    solution.col_dual = (0..n).map(|j| zl[j] - zu[j]).collect();
    solution.row_value.resize(m, 0.);
    solution.row_dual.resize(m, 0.);
    let (mut i, mut slack) = (0, n);
    for row in 0..m {
        let (l, u) = (lp.row_lower_[row], lp.row_upper_[row]);
        if l <= -kHighsInf && u >= kHighsInf {
            solution.row_value[row] = activity[row];
            solution.row_dual[row] = 0.;
            continue;
        }
        if l > -kHighsInf && u < kHighsInf && l < u {
            debug_assert_eq!(constraint_type[i], b'=');
            solution.row_value[row] = x[slack];
            solution.row_dual[row] = zl[slack] - zu[slack];
            slack += 1;
        } else {
            solution.row_value[row] = rhs[i] - slack_vars[i];
            solution.row_dual[row] = y[i];
        }
        i += 1;
    }
    debug_assert_eq!(i, ipx_num_row as usize);
    debug_assert_eq!(slack, ipx_num_col as usize);
    finish_ipx_solution(lp, solution);
    HighsStatus::kOk
}

pub fn ipx_basic_solution_to_highs_basic_solution(
    log_options: &crate::io::highs_io::HighsLogOptions, lp: &HighsLp, rhs: &[f64],
    constraint_type: &[u8], ipx: &IpxSolution, basis: &mut HighsBasis, solution: &mut HighsSolution,
) -> HighsStatus {
    use HighsBasisStatus::*;
    let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
    let activity = ipx_row_activities(lp, ipx.num_row, &ipx.ipx_col_value);
    solution.col_value = ipx.ipx_col_value[..n].to_vec();
    solution.col_dual.resize(n, 0.);
    solution.row_value.resize(m, 0.);
    solution.row_dual.resize(m, 0.);
    basis.col_status.resize(n, kBasic);
    basis.row_status.resize(m, kBasic);
    let unrecognised = |kind| {
        highs_log_user(log_options, HighsLogType::kError, &format!("Unrecognised ipx_{kind}_status value from IPX\n"));
        HighsStatus::kError
    };
    for col in 0..n {
        basis.col_status[col] = match ipx.ipx_col_status[col] {
            0 => kBasic,
            -1 => kLower,
            -2 => kUpper,
            -3 => kZero,
            _ => return unrecognised("col"),
        };
        solution.col_dual[col] = if basis.col_status[col] == kBasic { 0. } else { ipx.ipx_col_dual[col] };
    }
    let (mut i, mut slack) = (0, n);
    for row in 0..m {
        let (l, u) = (lp.row_lower_[row], lp.row_upper_[row]);
        if l <= -kHighsInf && u >= kHighsInf {
            basis.row_status[row] = kBasic;
            solution.row_value[row] = activity[row];
            solution.row_dual[row] = 0.;
            continue;
        }
        let basic = ipx.ipx_row_status[i] == 0;
        let dual;
        if l > -kHighsInf && u < kHighsInf && l < u {
            solution.row_value[row] = ipx.ipx_col_value[slack];
            dual = ipx.ipx_col_dual[slack];
            basis.row_status[row] = match ipx.ipx_col_status[slack] {
                _ if basic => kBasic,
                0 => kBasic,
                -1 => kLower,
                -2 => kUpper,
                _ => return unrecognised("row"),
            };
            slack += 1;
        } else {
            solution.row_value[row] = rhs[i] - ipx.ipx_row_value[i];
            dual = ipx.ipx_row_dual[i];
            basis.row_status[row] = match constraint_type[i] {
                _ if basic => kBasic,
                b'>' => kLower,
                b'<' => kUpper,
                b'=' if dual >= 0. => kLower,
                b'=' => kUpper,
                _ => return unrecognised("row"),
            };
        }
        solution.row_dual[row] = if basis.row_status[row] == kBasic { 0. } else { dual };
        i += 1;
    }
    debug_assert_eq!(basis.col_status.iter().chain(&basis.row_status).filter(|&&s| s == kBasic).count(), m);
    debug_assert_eq!(i, ipx.num_row as usize);
    debug_assert_eq!(slack, ipx.num_col as usize);
    finish_ipx_solution(lp, solution);
    basis.valid = true;
    basis.useful = true;
    HighsStatus::kOk
}

/// The largest violation of a bound of the LP by the point x, each relative to
/// the size of what it bounds: max(1, |bound|, largest |a_ij x_j|) for the
/// activity of a row, and max(1, |bound|) for a column.
pub fn max_scaled_violation(lp: &crate::lp_data::highs_lp::HighsLp, x: &[f64]) -> f64 {
    let violation = |value: f64, lower: f64, upper: f64, size: f64| {
        if value < lower {
            (lower - value) / size.max_cpp(lower.abs())
        } else if value > upper {
            (value - upper) / size.max_cpp(upper.abs())
        } else {
            0.0
        }
    };
    let mut a = lp.a_matrix_.clone();
    a.ensure_colwise();
    let (num_row, num_col) = (lp.num_row_ as usize, lp.num_col_ as usize);
    let mut activity = vec![0.0; num_row];
    let mut size: Vec<f64> = vec![1.0; num_row];
    let mut worst: f64 = 0.0;
    for j in 0..num_col {
        worst = worst.max_cpp(violation(x[j], lp.col_lower_[j], lp.col_upper_[j], 1.0));
        for el in a.start_[j] as usize..a.start_[j + 1] as usize {
            let term = a.value_[el] * x[j];
            let i = a.index_[el] as usize;
            activity[i] += term;
            size[i] = size[i].max_cpp(term.abs());
        }
    }
    for i in 0..num_row {
        worst = worst.max_cpp(violation(activity[i], lp.row_lower_[i], lp.row_upper_[i], size[i]));
    }
    worst
}
