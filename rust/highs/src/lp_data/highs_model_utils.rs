//! Port of `highs/lp_data/HighsModelUtils.cpp`, `highs/lp_data/HighsModelUtils.h`.

use crate::lp_data::h_const::HighsBasisStatus;
use crate::lp_data::h_struct::StatusString;

pub fn util_basis_status_to_string(basis_status: HighsBasisStatus) -> StatusString {
    let (full, s2) = match basis_status {
        HighsBasisStatus::kLower => ("At lower/fixed bound", "LO"),
        HighsBasisStatus::kBasic => ("Basic", "BS"),
        HighsBasisStatus::kUpper => ("At upper bound", "UP"),
        HighsBasisStatus::kZero => ("Free at zero", "ZE"),
        HighsBasisStatus::kNonbasic => ("Nonbasic", "NB"),
    };
    StatusString { full_: full.to_string(), s2_: s2.to_string() }
}

/// `findModelObjectiveName(lp, hessian)`
pub fn find_model_objective_name(
    lp: &crate::lp_data::highs_lp::HighsLp,
    hessian: Option<&crate::model::highs_hessian::HighsHessian>,
) -> String {
    // Return any non-trivial current objective name
    if !lp.objective_name_.is_empty() {
        return lp.objective_name_.clone();
    }
    let mut objective_name;
    // Determine whether there is a nonzero cost vector
    let mut has_objective = false;
    for i_col in 0..lp.num_col_ as usize {
        if lp.col_cost_[i_col] != 0.0 {
            has_objective = true;
            break;
        }
    }
    if !has_objective {
        if let Some(hessian) = hessian {
            // Zero cost vector, so only chance of an objective comes from any Hessian
            has_objective = hessian.dim_ != 0;
        }
    }
    let mut pass: crate::util::highs_int::HighsInt = 0;
    loop {
        objective_name = if has_objective { "Obj".to_string() } else { "NoObj".to_string() };
        // If there are no row names, then the objective name is certainly OK
        if lp.row_names_.is_empty() {
            break;
        }
        if pass != 0 {
            objective_name += &pass.to_string();
        }
        // Ensure that the objective name doesn't clash with any row names
        let mut ok_objective_name = true;
        for i_row in 0..lp.num_row_ as usize {
            let mut trimmed_name = lp.row_names_[i_row].clone();
            crate::util::stringutil::trim(&mut trimmed_name, crate::util::stringutil::kDefaultNonChars);
            if objective_name == trimmed_name {
                ok_objective_name = false;
                break;
            }
        }
        if ok_objective_name {
            break;
        }
        pass += 1;
    }
    debug_assert!(!objective_name.is_empty());
    objective_name
}

/// `hasNamesWithSpaces(log_options, lp)`
pub fn has_names_with_spaces(
    log_options: &crate::io::highs_io::HighsLogOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
) -> bool {
    if has_names_with_spaces_in(log_options, true, &lp.col_names_) {
        return true;
    }
    has_names_with_spaces_in(log_options, false, &lp.row_names_)
}

/// `hasNamesWithSpaces(log_options, col, names)`
pub fn has_names_with_spaces_in(
    log_options: &crate::io::highs_io::HighsLogOptions,
    col: bool,
    names: &[String],
) -> bool {
    let num_names_with_spaces = names.iter().filter(|n| n.contains(' ')).count();
    if num_names_with_spaces != 0 {
        crate::io::highs_io::highs_log_dev(
            log_options,
            crate::lp_data::h_const::HighsLogType::kInfo,
            &format!(
                "There are {} {} names with spaces\n",
                num_names_with_spaces,
                if col { "column" } else { "row" }
            ),
        );
    }
    num_names_with_spaces > 0
}

pub fn util_model_status_to_string(model_status: crate::lp_data::h_const::HighsModelStatus) -> String {
    todo!()
}
