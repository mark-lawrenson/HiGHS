//! Port of `highs/lp_data/HighsLpUtils.cpp`, `highs/lp_data/HighsLpUtils.h`.
//!
//! Class-independent utilities for HiGHS: assessing an LP's data, user and
//! simplex scaling, the LP transformations the solvers call, and reading
//! solution and basis files.

use crate::io::highs_io::{c_format_g, highs_int_to_be, highs_int_to_plural, highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::{highs_status_to_string, interpret_call_status, HighsStatus};
use crate::model::highs_model::HighsModel;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::*;

pub const kMaxLineLength: HighsInt = 80;

/// C's `%g`
#[inline]
pub(crate) fn g(v: f64) -> String {
    c_format_g(v, 6)
}

/// C's `%{width}g`
#[inline]
pub(crate) fn gw(v: f64, width: usize) -> String {
    format!("{:>width$}", c_format_g(v, 6))
}

/// C's `%{width}.{precision}g`
#[inline]
pub(crate) fn gwp(v: f64, width: usize, precision: usize) -> String {
    format!("{:>width$}", c_format_g(v, precision))
}

/// std::max(a, b) on doubles: a unless a < b
#[inline]
fn cpp_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// std::min(a, b) on doubles: a unless b < a
#[inline]
fn cpp_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// std::pow(2, n)
#[inline]
fn pow2(n: HighsInt) -> f64 {
    f64::powf(2.0, n as f64)
}

pub fn assess_lp(lp: &mut HighsLp, options: &HighsOptions) -> HighsStatus {
    let log_options = &options.log_options;
    if !lp.legal_dimensions("assessLp", log_options) {
        return HighsStatus::kError;
    }
    let mut return_status = lp.trim_dimensions(log_options);
    let col_names = (!lp.col_names_.is_empty()).then_some(lp.col_names_.as_slice());
    let row_names = (!lp.row_names_.is_empty()).then_some(lp.row_names_.as_slice());

    let mut call_status;
    if lp.num_col_ != 0 {
        // Assess the LP column costs
        let mut index_collection = HighsIndexCollection::default();
        index_collection.dimension_ = lp.num_col_;
        index_collection.is_interval_ = true;
        index_collection.from_ = 0;
        index_collection.to_ = lp.num_col_ - 1;
        call_status = assess_costs(
            options,
            0,
            &index_collection,
            &mut lp.col_cost_,
            &mut lp.has_infinite_cost_,
            options.infinite_cost,
        );
        return_status = interpret_call_status(log_options, call_status, return_status, "assessCosts");
        if return_status == HighsStatus::kError {
            return return_status;
        }
        // Assess the LP column bounds
        let is_mip = lp.is_mip();
        let integrality = if is_mip { Some(&lp.integrality_[..]) } else { None };
        call_status = assess_bounds(
            options,
            "Col",
            0,
            &index_collection,
            &mut lp.col_lower_,
            &mut lp.col_upper_,
            options.infinite_bound,
            integrality,
            col_names,
        );
        return_status = interpret_call_status(log_options, call_status, return_status, "assessBounds");
        if return_status == HighsStatus::kError {
            return return_status;
        }
    }
    if lp.num_row_ != 0 {
        // Assess the LP row bounds
        let mut index_collection = HighsIndexCollection::default();
        index_collection.dimension_ = lp.num_row_;
        index_collection.is_interval_ = true;
        index_collection.from_ = 0;
        index_collection.to_ = lp.num_row_ - 1;
        call_status = assess_bounds(
            options,
            "Row",
            0,
            &index_collection,
            &mut lp.row_lower_,
            &mut lp.row_upper_,
            options.infinite_bound,
            None,
            row_names,
        );
        return_status = interpret_call_status(log_options, call_status, return_status, "assessBounds");
        if return_status == HighsStatus::kError {
            return return_status;
        }
    }
    // If the LP has no columns the matrix must be empty and there is
    // nothing left to test
    if lp.num_col_ == 0 {
        debug_assert!(lp.num_nz() == 0);
        return return_status;
    }
    // From here, any LP has lp.num_col_ > 0 and lp.a_matrix_.start_[lp.num_col_]
    // exists (as the number of nonzeros)

    // Assess the LP matrix - even if there are no rows!
    let sum_duplicates = false;
    call_status = lp.a_matrix_.assess_with_log_options(
        log_options,
        options.small_matrix_value,
        options.large_matrix_value,
        sum_duplicates,
        col_names,
        row_names,
    );
    return_status = interpret_call_status(log_options, call_status, return_status, "assessMatrix");
    if return_status == HighsStatus::kError {
        return return_status;
    }

    // Matrix should have been trimmed in lp.a_matrix_.assess
    debug_assert!(lp.a_matrix_.trim_dimensions(log_options) == HighsStatus::kOk);
    if return_status != HighsStatus::kOk {
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!("assessLp returns HighsStatus = {}\n", highs_status_to_string(return_status)),
        );
    }
    return_status
}

/// Work through the data to be assessed.
///
/// Loop is k in [from_k...to_k) covering the entries in the interval, set or
/// mask to be considered. For an interval or mask, these values of k are the
/// columns to be considered in a local sense, as well as the entries in the
/// cost data to be assessed. For a set, these values of k are the indices in
/// the set, from which the columns to be considered in a local sense are
/// drawn. Adding ml_col_os to local_col yields the column in a global
/// (whole-model) sense.
pub fn assess_costs(
    options: &HighsOptions,
    ml_col_os: HighsInt,
    index_collection: &HighsIndexCollection,
    cost: &mut [f64],
    has_infinite_cost: &mut bool,
    infinite_cost: f64,
) -> HighsStatus {
    let return_status = HighsStatus::kOk;
    debug_assert!(ok(index_collection));
    let mut from_k: HighsInt = 0;
    let mut to_k: HighsInt = 0;
    limits(index_collection, &mut from_k, &mut to_k);
    if from_k > to_k {
        return return_status;
    }

    let mut local_col: HighsInt;
    let mut usr_col: HighsInt = -1;
    let mut num_infinite_cost: HighsInt = 0;
    for k in from_k..to_k + 1 {
        if index_collection.is_interval_ || index_collection.is_mask_ {
            local_col = k;
        } else {
            local_col = index_collection.set_[k as usize];
        }
        if index_collection.is_interval_ {
            usr_col += 1;
        } else {
            usr_col = k;
        }
        if index_collection.is_mask_ && index_collection.mask_[local_col as usize] == 0 {
            continue;
        }
        let c = &mut cost[usr_col as usize];
        if *c >= infinite_cost {
            num_infinite_cost += 1;
            *c = kHighsInf;
        } else if *c <= -infinite_cost {
            num_infinite_cost += 1;
            *c = -kHighsInf;
        }
    }
    if num_infinite_cost > 0 {
        *has_infinite_cost = true;
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "{} |cost| value{} greater than or equal to {} {} treated as Infinity\n",
                num_infinite_cost,
                highs_int_to_plural(num_infinite_cost, false),
                gw(infinite_cost, 12),
                highs_int_to_be(num_infinite_cost)
            ),
        );
    }
    let _ = ml_col_os;
    return_status
}

/// See assess_costs for how the index collection is worked through
pub fn assess_bounds(
    options: &HighsOptions,
    type_: &str,
    ml_ix_os: HighsInt,
    index_collection: &HighsIndexCollection,
    lower: &mut [f64],
    upper: &mut [f64],
    infinite_bound: f64,
    integrality: Option<&[HighsVarType]>,
    names: Option<&[String]>,
) -> HighsStatus {
    debug_assert!(ok(index_collection));
    let mut from_k: HighsInt = 0;
    let mut to_k: HighsInt = 0;
    limits(index_collection, &mut from_k, &mut to_k);
    if from_k > to_k {
        return HighsStatus::kOk;
    }

    let mut error_found = false;
    let warning_found = false;
    let possible_name = |ix: HighsInt| -> String {
        match names {
            Some(names) => format!(" ({} {})", type_, names[ix as usize]),
            None => String::new(),
        }
    };

    let mut num_infinite_lower_bound: HighsInt = 0;
    let mut num_infinite_upper_bound: HighsInt = 0;
    let mut local_ix: HighsInt;
    let mut ml_ix: HighsInt;
    let mut usr_ix: HighsInt = -1;
    for k in from_k..to_k + 1 {
        if index_collection.is_interval_ || index_collection.is_mask_ {
            local_ix = k;
        } else {
            local_ix = index_collection.set_[k as usize];
        }
        if index_collection.is_interval_ {
            usr_ix += 1;
        } else {
            usr_ix = k;
        }
        ml_ix = ml_ix_os + local_ix;
        if index_collection.is_mask_ && index_collection.mask_[local_ix as usize] == 0 {
            continue;
        }
        let u = usr_ix as usize;

        if !highs_is_infinity(-lower[u]) {
            // Check whether a finite lower bound will be treated as -Infinity
            let infinite_lower_bound = lower[u] <= -infinite_bound;
            if infinite_lower_bound {
                lower[u] = -kHighsInf;
                num_infinite_lower_bound += 1;
            }
        }
        if !highs_is_infinity(upper[u]) {
            // Check whether a finite upper bound will be treated as Infinity
            let infinite_upper_bound = upper[u] >= infinite_bound;
            if infinite_upper_bound {
                upper[u] = kHighsInf;
                num_infinite_upper_bound += 1;
            }
        }
        // Check that the lower bound does not exceed the upper bound
        let mut legal_lower_upper_bound = lower[u] <= upper[u];
        if let Some(integrality) = integrality {
            // Legal for semi-variables to have inconsistent bounds
            if integrality[u] == HighsVarType::kSemiContinuous || integrality[u] == HighsVarType::kSemiInteger {
                legal_lower_upper_bound = true;
            }
        }
        if !legal_lower_upper_bound {
            // Leave inconsistent bounds to be used to deduce infeasibility
            highs_log_user(
                &options.log_options,
                HighsLogType::kInfo,
                &format!(
                    "{:>3}  {:>12}{} has inconsistent bounds [{}, {}]\n",
                    type_,
                    ml_ix,
                    possible_name(ml_ix),
                    gw(lower[u], 12),
                    gw(upper[u], 12)
                ),
            );
        }
        // Check that the lower bound is not as much as +Infinity
        let legal_lower_bound = lower[u] < infinite_bound;
        if !legal_lower_bound {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "{:>3}  {:>12}{}  has lower bound of {} >= {}\n",
                    type_,
                    ml_ix,
                    possible_name(ml_ix),
                    gw(lower[u], 12),
                    gw(infinite_bound, 12)
                ),
            );
            error_found = true;
        }
        // Check that the upper bound is not as little as -Infinity
        let legal_upper_bound = upper[u] > -infinite_bound;
        if !legal_upper_bound {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "{:>3}  {:>12}{}  has upper bound of {} <= {}\n",
                    type_,
                    ml_ix,
                    possible_name(ml_ix),
                    gw(upper[u], 12),
                    gw(-infinite_bound, 12)
                ),
            );
            error_found = true;
        }
    }
    if num_infinite_lower_bound != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "{:>3}s:{:>12} lower bound{}    less than or equal to {} are treated as -Infinity\n",
                type_,
                num_infinite_lower_bound,
                highs_int_to_plural(num_infinite_lower_bound, false),
                gw(-infinite_bound, 12)
            ),
        );
    }
    if num_infinite_upper_bound != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "{:>3}s:{:>12} upper bound{} greater than or equal to {} are treated as +Infinity\n",
                type_,
                num_infinite_upper_bound,
                highs_int_to_plural(num_infinite_upper_bound, false),
                gw(infinite_bound, 12)
            ),
        );
    }

    if error_found {
        HighsStatus::kError
    } else if warning_found {
        HighsStatus::kWarning
    } else {
        HighsStatus::kOk
    }
}

pub fn assess_semi_variables(lp: &mut HighsLp, options: &HighsOptions, made_semi_variable_mods: &mut bool) -> HighsStatus {
    *made_semi_variable_mods = false;
    let mut return_status = HighsStatus::kOk;
    if lp.integrality_.is_empty() {
        return return_status;
    }
    debug_assert!(lp.integrality_.len() as HighsInt == lp.num_col_);
    let mut num_illegal_lower: HighsInt = 0;
    let mut num_illegal_upper: HighsInt = 0;
    let mut num_tightened_upper: HighsInt = 0;
    let mut num_inconsistent_semi: HighsInt = 0;
    let mut num_non_semi: HighsInt = 0;
    let mut num_non_continuous_variables: HighsInt = 0;
    let kLowerBoundMu: f64 = 10.0;

    let mods = &mut lp.mods_;
    debug_assert!(mods.save_inconsistent_semi_variable_index.is_empty());
    for i_col in 0..lp.num_col_ {
        let c = i_col as usize;
        if lp.integrality_[c] == HighsVarType::kSemiContinuous || lp.integrality_[c] == HighsVarType::kSemiInteger {
            if lp.col_lower_[c] > lp.col_upper_[c] {
                // Semi-variables with inconsistent bounds become continuous
                // and fixed at zero
                num_inconsistent_semi += 1;
                mods.save_inconsistent_semi_variable_index.push(i_col);
                mods.save_inconsistent_semi_variable_lower_bound_value.push(lp.col_lower_[c]);
                mods.save_inconsistent_semi_variable_upper_bound_value.push(lp.col_upper_[c]);
                mods.save_inconsistent_semi_variable_type.push(lp.integrality_[c]);
                continue;
            }
            // Semi-variables with zero lower bound are not semi
            if lp.col_lower_[c] == 0.0 {
                num_non_semi += 1;
                mods.save_non_semi_variable_index.push(i_col);
                // Semi-integer become integer so still have a non-continuous variable
                if lp.integrality_[c] == HighsVarType::kSemiInteger {
                    num_non_continuous_variables += 1;
                }
                continue;
            }
            if lp.col_lower_[c] < 0.0 {
                // Semi-variables must have a positive lower bound
                num_illegal_lower += 1;
            } else if lp.col_upper_[c] > kMaxSemiVariableUpper {
                // Semi-variables must have upper bound that's not too large,
                // so see whether the limiting value is sufficiently larger
                // than the lower bound
                if kLowerBoundMu * lp.col_lower_[c] > kMaxSemiVariableUpper {
                    num_illegal_upper += 1;
                } else {
                    // Record the upper bound change to be made later
                    mods.save_tightened_semi_variable_upper_bound_index.push(i_col);
                    mods.save_tightened_semi_variable_upper_bound_value.push(kMaxSemiVariableUpper);
                    num_tightened_upper += 1;
                }
            }
            num_non_continuous_variables += 1;
        } else if lp.integrality_[c] == HighsVarType::kInteger {
            num_non_continuous_variables += 1;
        }
    }
    let log_options = &options.log_options;
    if num_inconsistent_semi != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            &format!(
                "{} semi-continuous/integer variable(s) have inconsistent bounds so are fixed at zero\n",
                num_inconsistent_semi
            ),
        );
        return_status = HighsStatus::kWarning;
    }
    if num_non_semi != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            &format!(
                "{} semi-continuous/integer variable(s) have zero lower bound so are continuous/integer\n",
                num_non_semi
            ),
        );
        return_status = HighsStatus::kWarning;
    }
    if num_non_continuous_variables == 0 {
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            "No semi-integer/integer variables in model with non-empty integrality\n",
        );
        return_status = HighsStatus::kWarning;
    }
    let has_illegal_bounds = num_illegal_lower != 0 || num_illegal_upper != 0;
    if num_tightened_upper != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            &format!(
                "{} semi-continuous/integer variable(s) have upper bounds exceeding {} that can be tightened to {} > {}*lower)\n",
                num_tightened_upper,
                g(kMaxSemiVariableUpper),
                g(kMaxSemiVariableUpper),
                g(kLowerBoundMu)
            ),
        );
        return_status = HighsStatus::kWarning;
        if has_illegal_bounds {
            // Don't apply upper bound tightenings if there are illegal bounds
            mods.save_tightened_semi_variable_upper_bound_index.clear();
            mods.save_tightened_semi_variable_upper_bound_value.clear();
            num_tightened_upper = 0;
        } else {
            // Apply the upper bound tightenings, saving the over-written
            // values
            for k in 0..num_tightened_upper as usize {
                let use_upper_bound = mods.save_tightened_semi_variable_upper_bound_value[k];
                let i_col = mods.save_tightened_semi_variable_upper_bound_index[k] as usize;
                mods.save_tightened_semi_variable_upper_bound_value[k] = lp.col_upper_[i_col];
                lp.col_upper_[i_col] = use_upper_bound;
            }
        }
    }
    if num_inconsistent_semi != 0 {
        if has_illegal_bounds {
            // Don't apply bound changes if there are illegal bounds
            mods.save_inconsistent_semi_variable_index.clear();
            mods.save_inconsistent_semi_variable_lower_bound_value.clear();
            mods.save_inconsistent_semi_variable_upper_bound_value.clear();
            mods.save_inconsistent_semi_variable_type.clear();
            num_inconsistent_semi = 0;
        } else {
            for k in 0..num_inconsistent_semi as usize {
                let i_col = mods.save_inconsistent_semi_variable_index[k] as usize;
                lp.col_lower_[i_col] = 0.0;
                lp.col_upper_[i_col] = 0.0;
                lp.integrality_[i_col] = HighsVarType::kContinuous;
            }
        }
    }
    if num_non_semi != 0 {
        if has_illegal_bounds {
            // Don't apply type changes if there are illegal bounds
            mods.save_non_semi_variable_index.clear();
        } else {
            for k in 0..num_non_semi as usize {
                let i_col = mods.save_non_semi_variable_index[k] as usize;
                if lp.integrality_[i_col] == HighsVarType::kSemiContinuous {
                    // Semi-continuous become continuous
                    lp.integrality_[i_col] = HighsVarType::kContinuous;
                } else {
                    // Semi-integer become integer
                    lp.integrality_[i_col] = HighsVarType::kInteger;
                }
            }
        }
    }
    if num_illegal_lower != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("{} semi-continuous/integer variable(s) have negative lower bounds\n", num_illegal_lower),
        );
        return_status = HighsStatus::kError;
    }
    if num_illegal_upper != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "{} semi-continuous/integer variables have upper bounds exceeding {} that cannot be modified due to large lower bounds\n",
                num_illegal_upper,
                g(kMaxSemiVariableUpper)
            ),
        );
        return_status = HighsStatus::kError;
    }
    *made_semi_variable_mods = num_non_semi > 0 || num_inconsistent_semi > 0 || num_tightened_upper > 0;
    return_status
}

/// When solving relaxation, semi-variables are continuous between 0 and
/// their upper bound, so have to modify the lower bound to be zero
pub fn relax_semi_variables(lp: &mut HighsLp, made_semi_variable_mods: &mut bool) {
    *made_semi_variable_mods = false;
    if lp.integrality_.is_empty() {
        return;
    }
    debug_assert!(lp.integrality_.len() as HighsInt == lp.num_col_);
    debug_assert!(lp.mods_.save_relaxed_semi_variable_lower_bound_index.is_empty());
    for i_col in 0..lp.num_col_ {
        let c = i_col as usize;
        if lp.integrality_[c] == HighsVarType::kSemiContinuous || lp.integrality_[c] == HighsVarType::kSemiInteger {
            lp.mods_.save_relaxed_semi_variable_lower_bound_index.push(i_col);
            lp.mods_.save_relaxed_semi_variable_lower_bound_value.push(lp.col_lower_[c]);
            lp.col_lower_[c] = 0.0;
        }
    }
    *made_semi_variable_mods = !lp.mods_.save_relaxed_semi_variable_lower_bound_index.is_empty();
}

pub fn active_modified_upper_bounds(options: &HighsOptions, lp: &HighsLp, col_value: &[f64]) -> bool {
    let index = &lp.mods_.save_tightened_semi_variable_upper_bound_index;
    let num_tightened_upper = index.len() as HighsInt;
    let mut num_active_modified_upper: HighsInt = 0;
    let mut min_semi_variable_margin = kHighsInf;
    for k in 0..num_tightened_upper as usize {
        let value = col_value[index[k] as usize];
        let upper = lp.col_upper_[index[k] as usize];
        let semi_variable_margin = upper - value;
        if value > upper - options.primal_feasibility_tolerance {
            min_semi_variable_margin = 0.0;
            num_active_modified_upper += 1;
        } else {
            min_semi_variable_margin = cpp_min(semi_variable_margin, min_semi_variable_margin);
        }
    }
    if num_active_modified_upper != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            &format!("{} semi-variables are active at modified upper bounds\n", num_active_modified_upper),
        );
    } else if num_tightened_upper != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            &format!(
                "No semi-variables are active at modified upper bounds: a large minimum margin ({}) suggests optimality, but there is no guarantee\n",
                g(min_semi_variable_margin)
            ),
        );
    }
    num_active_modified_upper != 0
}

pub fn clean_bounds(options: &HighsOptions, lp: &mut HighsLp) -> HighsStatus {
    let mut max_residual = 0.0_f64;
    let mut num_change: HighsInt = 0;
    for i_col in 0..lp.num_col_ as usize {
        let residual = lp.col_lower_[i_col] - lp.col_upper_[i_col];
        if residual > options.primal_feasibility_tolerance {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "Column {} has inconsistent bounds [{}, {}] (residual = {}) after presolve\n",
                    i_col,
                    g(lp.col_lower_[i_col]),
                    g(lp.col_upper_[i_col]),
                    g(residual)
                ),
            );
            return HighsStatus::kError;
        } else if residual > 0.0 {
            num_change += 1;
            max_residual = cpp_max(residual, max_residual);
            let mid = 0.5 * (lp.col_lower_[i_col] + lp.col_upper_[i_col]);
            lp.col_lower_[i_col] = mid;
            lp.col_upper_[i_col] = mid;
        }
    }
    for i_row in 0..lp.num_row_ as usize {
        let residual = lp.row_lower_[i_row] - lp.row_upper_[i_row];
        if residual > options.primal_feasibility_tolerance {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "Row {} has inconsistent bounds [{}, {}] (residual = {}) after presolve\n",
                    i_row,
                    g(lp.row_lower_[i_row]),
                    g(lp.row_upper_[i_row]),
                    g(residual)
                ),
            );
            return HighsStatus::kError;
        } else if residual > 0.0 {
            num_change += 1;
            max_residual = cpp_max(residual, max_residual);
            let mid = 0.5 * (lp.row_lower_[i_row] + lp.row_upper_[i_row]);
            lp.row_lower_[i_row] = mid;
            lp.row_upper_[i_row] = mid;
        }
    }
    if num_change != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            &format!(
                "Resolved {} inconsistent bounds (maximum residual = {}) after presolve\n",
                num_change,
                gwp(max_residual, 9, 4)
            ),
        );
        return HighsStatus::kWarning;
    }
    HighsStatus::kOk
}

/// `userScaleLp(lp, data, log_options)`: assess the scaling, then apply it
/// unless that is an error
pub fn user_scale_lp_with_log_options(
    lp: &mut HighsLp,
    data: &mut HighsUserScaleData,
    log_options: &HighsLogOptions,
) -> HighsStatus {
    user_scale_lp(lp, data, false);
    let return_status = user_scale_status(log_options, data);
    if return_status == HighsStatus::kError {
        return HighsStatus::kError;
    }
    user_scale_lp(lp, data, true);
    return_status
}

pub fn user_scale_lp(lp: &mut HighsLp, data: &mut HighsUserScaleData, apply: bool) {
    user_scale_costs(&lp.integrality_, &mut lp.offset_, &mut lp.col_cost_, data, apply);
    user_scale_col_bounds(&lp.integrality_, &mut lp.col_lower_, &mut lp.col_upper_, data, apply);
    user_scale_matrix(&lp.integrality_, &mut lp.a_matrix_, data, apply);
    user_scale_row_bounds(&mut lp.row_lower_, &mut lp.row_upper_, data, apply);
}

pub fn user_scale_costs(
    integrality: &[HighsVarType],
    offset: &mut f64,
    cost: &mut [f64],
    data: &mut HighsUserScaleData,
    apply: bool,
) {
    data.num_infinite_costs = 0;
    let user_bound_scale = data.user_bound_scale;
    let user_objective_scale = data.user_objective_scale;
    if user_bound_scale == 0 && user_objective_scale == 0 {
        return;
    }
    let num_col = cost.len() as HighsInt;
    if num_col <= 0 {
        return;
    }
    let integrality_size = integrality.len() as HighsInt;
    let has_integrality = integrality_size > 0;
    let bound_scale_value = pow2(user_bound_scale);
    let objective_scale_value = pow2(user_objective_scale);
    let integer_cost_scale_value = bound_scale_value * objective_scale_value;
    debug_assert!(!has_integrality || integrality_size >= num_col);
    for i_col in 0..num_col as usize {
        // Combine the powers before scaling the coefficient: the bound scale
        // alone can underflow or overflow even when the combined scale is one.
        let value = cost[i_col] * if has_integrality && integrality[i_col] != HighsVarType::kContinuous {
            integer_cost_scale_value
        } else {
            objective_scale_value
        };
        if value.abs() > data.infinite_cost {
            data.num_infinite_costs += 1;
        }
        if apply {
            cost[i_col] = value;
        }
    }
    if apply {
        *offset *= integer_cost_scale_value;
    }
}

pub fn user_scale_col_bounds(
    integrality: &[HighsVarType],
    lower: &mut [f64],
    upper: &mut [f64],
    data: &mut HighsUserScaleData,
    apply: bool,
) {
    data.num_infinite_col_bounds = 0;
    let user_bound_scale = data.user_bound_scale;
    if user_bound_scale == 0 {
        return;
    }
    let num_col = lower.len() as HighsInt;
    if num_col <= 0 {
        return;
    }
    let integrality_size = integrality.len() as HighsInt;
    let has_integrality = integrality_size > 0;
    debug_assert!(!has_integrality || integrality_size >= num_col);
    let bound_scale_value = pow2(user_bound_scale);
    for i_col in 0..num_col as usize {
        if !has_integrality || integrality[i_col] == HighsVarType::kContinuous {
            if lower[i_col] > -kHighsInf {
                let value = lower[i_col] * bound_scale_value;
                if value.abs() > data.infinite_bound {
                    data.num_infinite_col_bounds += 1;
                }
                if apply {
                    lower[i_col] = value;
                }
            }
            if upper[i_col] < kHighsInf {
                let value = upper[i_col] * bound_scale_value;
                if value.abs() > data.infinite_bound {
                    data.num_infinite_col_bounds += 1;
                }
                if apply {
                    upper[i_col] = value;
                }
            }
        }
    }
}

pub fn user_scale_row_bounds(lower: &mut [f64], upper: &mut [f64], data: &mut HighsUserScaleData, apply: bool) {
    data.num_infinite_row_bounds = 0;
    let user_bound_scale = data.user_bound_scale;
    if user_bound_scale == 0 {
        return;
    }
    let num_row = lower.len() as HighsInt;
    if num_row <= 0 {
        return;
    }
    let bound_scale_value = pow2(user_bound_scale);
    for i_row in 0..num_row as usize {
        if lower[i_row] > -kHighsInf {
            let value = lower[i_row] * bound_scale_value;
            if value.abs() > data.infinite_bound {
                data.num_infinite_row_bounds += 1;
            }
            if apply {
                lower[i_row] = value;
            }
        }
        if upper[i_row] < kHighsInf {
            let value = upper[i_row] * bound_scale_value;
            if value.abs() > data.infinite_bound {
                data.num_infinite_row_bounds += 1;
            }
            if apply {
                upper[i_row] = value;
            }
        }
    }
}

pub fn user_scale_matrix(
    integrality: &[HighsVarType],
    matrix: &mut HighsSparseMatrix,
    data: &mut HighsUserScaleData,
    apply: bool,
) {
    data.num_small_matrix_values = 0;
    data.num_large_matrix_values = 0;
    let user_bound_scale = data.user_bound_scale;
    if user_bound_scale == 0 {
        return;
    }
    if integrality.is_empty() {
        return;
    }
    let num_col = matrix.num_col_;
    if num_col <= 0 {
        return;
    }
    let num_row = matrix.num_row_;
    if num_row <= 0 {
        return;
    }
    debug_assert!(integrality.len() as HighsInt >= num_col);
    let bound_scale_value = pow2(user_bound_scale);
    let mut scale_entry = |value_el: &mut f64, data: &mut HighsUserScaleData| {
        let value = *value_el * bound_scale_value;
        let abs_value = value.abs();
        if abs_value <= data.small_matrix_value {
            data.num_small_matrix_values += 1;
        } else if abs_value >= data.large_matrix_value {
            data.num_large_matrix_values += 1;
        }
        if apply {
            *value_el = value;
        }
    };
    if matrix.is_colwise() {
        for i_col in 0..num_col as usize {
            if integrality[i_col] == HighsVarType::kContinuous {
                continue;
            }
            for i_el in matrix.start_[i_col] as usize..matrix.start_[i_col + 1] as usize {
                scale_entry(&mut matrix.value_[i_el], data);
            }
        }
    } else {
        for i_row in 0..num_row as usize {
            for i_el in matrix.start_[i_row] as usize..matrix.start_[i_row + 1] as usize {
                let i_col = matrix.index_[i_el] as usize;
                if integrality[i_col] == HighsVarType::kContinuous {
                    continue;
                }
                scale_entry(&mut matrix.value_[i_el], data);
            }
        }
    }
}

pub fn user_scale_status(log_options: &HighsLogOptions, data: &HighsUserScaleData) -> HighsStatus {
    let mut return_status = HighsStatus::kOk;
    let mut message = String::new();
    if data.scale_warning(&mut message) {
        highs_log_user(log_options, HighsLogType::kWarning, &format!("{}\n", message));
        return_status = HighsStatus::kWarning;
    }
    if data.scale_error(&mut message) {
        highs_log_user(log_options, HighsLogType::kError, &format!("{}\n", message));
        return_status = HighsStatus::kError;
    }
    return_status
}

/// Consider scaling the LP - either by finding new factors or by applying
/// any existing factors. Returns whether new scaling has been determined.
pub fn consider_scaling(options: &HighsOptions, lp: &mut HighsLp) -> bool {
    let mut new_scaling = false;
    let allow_scaling = lp.num_col_ > 0 && options.simplex_scale_strategy != kSimplexScaleStrategyOff;
    if lp.scale_.has_scaling && !allow_scaling {
        // LP had scaling before, but now it is not permitted, clear any
        // scaling. Return true as scaling position has changed
        lp.clear_scale();
        return true;
    }
    let scaling_not_tried = lp.scale_.strategy == kSimplexScaleStrategyOff;
    let new_scaling_strategy = options.simplex_scale_strategy != lp.scale_.strategy
        && options.simplex_scale_strategy != kSimplexScaleStrategyChoose;
    let try_scaling = allow_scaling && (scaling_not_tried || new_scaling_strategy);
    if try_scaling {
        // Scaling will be tried, so ensure that any previous scaling is not
        // applied
        lp.unapply_scale();
        let analyse_lp_data = (kHighsAnalysisLevelModelData & options.highs_analysis_level) != 0;
        if analyse_lp_data {
            analyse_lp(&options.log_options, lp);
        }
        scale_lp(options, lp, false);
        // If the LP is now scaled, then the scaling is new
        new_scaling = lp.is_scaled_;
        if analyse_lp_data && lp.is_scaled_ {
            analyse_lp(&options.log_options, lp);
        }
    } else if lp.scale_.has_scaling {
        // Scaling factors are known, so ensure that they are applied
        lp.apply_scale();
    }
    // Ensure that either the LP has scale factors and is scaled, or it
    // doesn't have scale factors and isn't scaled
    debug_assert!(lp.scale_.has_scaling == lp.is_scaled_);
    new_scaling
}

pub fn scale_lp(options: &HighsOptions, lp: &mut HighsLp, force_scaling: bool) {
    lp.clear_scaling();
    let num_col = lp.num_col_;
    let num_row = lp.num_row_;
    // Scaling not well defined for models with no columns
    debug_assert!(num_col > 0);

    let simplex_scale_strategy = options.simplex_scale_strategy;
    // Determine the actual strategy to use
    let mut use_scale_strategy = simplex_scale_strategy;
    if use_scale_strategy == kSimplexScaleStrategyChoose {
        // HiGHS is left to choose: currently use forced equilibration
        use_scale_strategy = kSimplexScaleStrategyForcedEquilibration;
    }
    // Find out range of matrix values and skip matrix scaling if all
    // |values| are in [0.2, 5]
    let no_scaling_original_matrix_min_value = 0.2;
    let no_scaling_original_matrix_max_value = 5.0;
    let mut original_matrix_min_value = kHighsInf;
    let mut original_matrix_max_value = 0.0;
    lp.a_matrix_.range(&mut original_matrix_min_value, &mut original_matrix_max_value);
    // Possibly force scaling, otherwise base the decision on the range of
    // values in the matrix
    let no_scaling = if force_scaling {
        false
    } else {
        original_matrix_min_value >= no_scaling_original_matrix_min_value
            && original_matrix_max_value <= no_scaling_original_matrix_max_value
    };
    if no_scaling {
        // No matrix scaling, but possible cost scaling
        if options.highs_analysis_level != 0 {
            highs_log_dev(
                &options.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Scaling: Matrix has [min, max] values of [{}, {}] within [{}, {}] so no scaling performed\n",
                    g(original_matrix_min_value),
                    g(original_matrix_max_value),
                    g(no_scaling_original_matrix_min_value),
                    g(no_scaling_original_matrix_max_value)
                ),
            );
        }
    } else {
        // Try scaling, so assign unit factors - partly because initial
        // factors may be assumed by the scaling method, but also because
        // scaling factors may not be computed for empty rows/columns
        lp.scale_.col = vec![1.0; num_col as usize];
        lp.scale_.row = vec![1.0; num_row as usize];
        let equilibration_scaling = use_scale_strategy == kSimplexScaleStrategyEquilibration
            || use_scale_strategy == kSimplexScaleStrategyForcedEquilibration;
        // Try scaling. Value of scaled_matrix indicates whether scaling was
        // considered valuable (and performed). If it's not valuable then
        // the matrix remains unscaled
        let scaled_matrix = if equilibration_scaling {
            equilibration_scale_matrix(options, lp, use_scale_strategy)
        } else {
            max_value_scale_matrix(options, lp, use_scale_strategy)
        };
        if scaled_matrix {
            // Matrix is scaled, so scale the bounds and costs
            for i_col in 0..num_col as usize {
                lp.col_lower_[i_col] /= lp.scale_.col[i_col];
                lp.col_upper_[i_col] /= lp.scale_.col[i_col];
                lp.col_cost_[i_col] *= lp.scale_.col[i_col];
            }
            for i_row in 0..num_row as usize {
                lp.row_lower_[i_row] *= lp.scale_.row[i_row];
                lp.row_upper_[i_row] *= lp.scale_.row[i_row];
            }
            lp.scale_.has_scaling = true;
            lp.scale_.num_col = num_col;
            lp.scale_.num_row = num_row;
            lp.scale_.cost = 1.0;
            lp.is_scaled_ = true;
        } else {
            // Matrix is not scaled, so clear the scaling
            lp.clear_scaling();
        }
    }
    // Record the scaling strategy used
    lp.scale_.strategy = use_scale_strategy;
}

/// C's `%0.4g`
#[inline]
fn g4(v: f64) -> String {
    c_format_g(v, 4)
}

/// C's `%11.4g`
#[inline]
fn g11_4(v: f64) -> String {
    gwp(v, 11, 4)
}

pub fn equilibration_scale_matrix(options: &HighsOptions, lp: &mut HighsLp, use_scale_strategy: HighsInt) -> bool {
    let num_col = lp.num_col_;
    let num_row = lp.num_row_;
    let HighsLp { scale_, a_matrix_, col_cost_, .. } = lp;
    let col_scale = &mut scale_.col;
    let row_scale = &mut scale_.row;
    let a_start = &a_matrix_.start_;
    let a_index = &a_matrix_.index_;
    let a_value = &mut a_matrix_.value_;
    let col_cost = &col_cost_;

    let simplex_scale_strategy = use_scale_strategy;

    let mut original_matrix_min_value = kHighsInf;
    let mut original_matrix_max_value = 0.0_f64;
    for k in 0..a_start[num_col as usize] as usize {
        let value = a_value[k].abs();
        original_matrix_min_value = cpp_min(original_matrix_min_value, value);
        original_matrix_max_value = cpp_max(original_matrix_max_value, value);
    }

    // Include cost in scaling if minimum nonzero cost is less than 0.1
    let mut min_nonzero_cost = kHighsInf;
    for i in 0..num_col as usize {
        if col_cost[i] != 0.0 {
            min_nonzero_cost = cpp_min(col_cost[i].abs(), min_nonzero_cost);
        }
    }
    let include_cost_in_scaling = min_nonzero_cost < 0.1;

    // Limits on scaling factors. Now that kHighsInf is infinity, the
    // Qi-trick doesn't work, so use the old value of kHighsInf
    let finite_infinity = 1e200;
    let max_allow_scale = f64::powf(2.0, options.allowed_matrix_scale_factor as f64);
    let min_allow_scale = 1.0 / max_allow_scale;

    let min_allow_col_scale = min_allow_scale;
    let max_allow_col_scale = max_allow_scale;
    let min_allow_row_scale = min_allow_scale;
    let max_allow_row_scale = max_allow_scale;

    // Search up to 6 times
    let nr = num_row as usize;
    let mut row_min_value = vec![finite_infinity; nr];
    let mut row_max_value = vec![1.0 / finite_infinity; nr];
    for _search_count in 0..6 {
        // Find column scale, prepare row data
        for i_col in 0..num_col as usize {
            // For column scale (find)
            let mut col_min_value = finite_infinity;
            let mut col_max_value = 1.0 / finite_infinity;
            let abs_col_cost = col_cost[i_col].abs();
            if include_cost_in_scaling && abs_col_cost != 0.0 {
                col_min_value = cpp_min(col_min_value, abs_col_cost);
                col_max_value = cpp_max(col_max_value, abs_col_cost);
            }
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let value = a_value[k].abs() * row_scale[a_index[k] as usize];
                col_min_value = cpp_min(col_min_value, value);
                col_max_value = cpp_max(col_max_value, value);
            }
            let col_equilibration = 1.0 / (col_min_value * col_max_value).sqrt();
            // Ensure that column scale factor is not excessively large or small
            col_scale[i_col] = cpp_min(cpp_max(min_allow_col_scale, col_equilibration), max_allow_col_scale);
            // For row scale (only collect)
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[k] as usize;
                let value = a_value[k].abs() * col_scale[i_col];
                row_min_value[i_row] = cpp_min(row_min_value[i_row], value);
                row_max_value[i_row] = cpp_max(row_max_value[i_row], value);
            }
        }
        // For row scale (find)
        for i_row in 0..nr {
            let row_equilibration = 1.0 / (row_min_value[i_row] * row_max_value[i_row]).sqrt();
            // Ensure that row scale factor is not excessively large or small
            row_scale[i_row] = cpp_min(cpp_max(min_allow_row_scale, row_equilibration), max_allow_row_scale);
        }
        row_min_value.iter_mut().for_each(|v| *v = finite_infinity);
        row_max_value.iter_mut().for_each(|v| *v = 1.0 / finite_infinity);
    }
    // Make it numerically better. Also determine the max and min row and
    // column scaling factors
    let mut min_col_scale = finite_infinity;
    let mut max_col_scale = 1.0 / finite_infinity;
    let mut min_row_scale = finite_infinity;
    let mut max_row_scale = 1.0 / finite_infinity;
    let log2 = f64::ln(2.0);
    for i_col in 0..num_col as usize {
        col_scale[i_col] = f64::powf(2.0, (col_scale[i_col].ln() / log2 + 0.5).floor());
        min_col_scale = cpp_min(col_scale[i_col], min_col_scale);
        max_col_scale = cpp_max(col_scale[i_col], max_col_scale);
    }
    for i_row in 0..nr {
        row_scale[i_row] = f64::powf(2.0, (row_scale[i_row].ln() / log2 + 0.5).floor());
        min_row_scale = cpp_min(row_scale[i_row], min_row_scale);
        max_row_scale = cpp_max(row_scale[i_row], max_row_scale);
    }
    // Apply scaling to matrix and bounds
    let mut matrix_min_value = finite_infinity;
    let mut matrix_max_value = 0.0_f64;
    let mut min_original_col_equilibration = finite_infinity;
    let mut sum_original_log_col_equilibration = 0.0_f64;
    let mut max_original_col_equilibration = 0.0_f64;
    let mut min_original_row_equilibration = finite_infinity;
    let mut sum_original_log_row_equilibration = 0.0_f64;
    let mut max_original_row_equilibration = 0.0_f64;
    let mut min_col_equilibration = finite_infinity;
    let mut sum_log_col_equilibration = 0.0_f64;
    let mut max_col_equilibration = 0.0_f64;
    let mut min_row_equilibration = finite_infinity;
    let mut sum_log_row_equilibration = 0.0_f64;
    let mut max_row_equilibration = 0.0_f64;
    let mut original_row_min_value = vec![finite_infinity; nr];
    let mut original_row_max_value = vec![1.0 / finite_infinity; nr];
    row_min_value.iter_mut().for_each(|v| *v = finite_infinity);
    row_max_value.iter_mut().for_each(|v| *v = 1.0 / finite_infinity);
    for i_col in 0..num_col as usize {
        let mut original_col_min_value = finite_infinity;
        let mut original_col_max_value = 1.0 / finite_infinity;
        let mut col_min_value = finite_infinity;
        let mut col_max_value = 1.0 / finite_infinity;
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            let original_value = a_value[k].abs();
            original_col_min_value = cpp_min(original_value, original_col_min_value);
            original_col_max_value = cpp_max(original_value, original_col_max_value);
            original_row_min_value[i_row] = cpp_min(original_row_min_value[i_row], original_value);
            original_row_max_value[i_row] = cpp_max(original_row_max_value[i_row], original_value);
            a_value[k] *= col_scale[i_col] * row_scale[i_row];
            let value = a_value[k].abs();
            col_min_value = cpp_min(value, col_min_value);
            col_max_value = cpp_max(value, col_max_value);
            row_min_value[i_row] = cpp_min(row_min_value[i_row], value);
            row_max_value[i_row] = cpp_max(row_max_value[i_row], value);
        }
        matrix_min_value = cpp_min(matrix_min_value, col_min_value);
        matrix_max_value = cpp_max(matrix_max_value, col_max_value);

        let original_col_equilibration = 1.0 / (original_col_min_value * original_col_max_value).sqrt();
        min_original_col_equilibration = cpp_min(original_col_equilibration, min_original_col_equilibration);
        sum_original_log_col_equilibration += original_col_equilibration.ln();
        max_original_col_equilibration = cpp_max(original_col_equilibration, max_original_col_equilibration);
        let col_equilibration = 1.0 / (col_min_value * col_max_value).sqrt();
        min_col_equilibration = cpp_min(col_equilibration, min_col_equilibration);
        sum_log_col_equilibration += col_equilibration.ln();
        max_col_equilibration = cpp_max(col_equilibration, max_col_equilibration);
    }

    for i_row in 0..nr {
        let original_row_equilibration = 1.0 / (original_row_min_value[i_row] * original_row_max_value[i_row]).sqrt();
        min_original_row_equilibration = cpp_min(original_row_equilibration, min_original_row_equilibration);
        sum_original_log_row_equilibration += original_row_equilibration.ln();
        max_original_row_equilibration = cpp_max(original_row_equilibration, max_original_row_equilibration);
        let row_equilibration = 1.0 / (row_min_value[i_row] * row_max_value[i_row]).sqrt();
        min_row_equilibration = cpp_min(row_equilibration, min_row_equilibration);
        sum_log_row_equilibration += row_equilibration.ln();
        max_row_equilibration = cpp_max(row_equilibration, max_row_equilibration);
    }
    let geomean_original_col_equilibration = (sum_original_log_col_equilibration / num_col as f64).exp();
    let geomean_original_row_equilibration = (sum_original_log_row_equilibration / num_row as f64).exp();
    let geomean_col_equilibration = (sum_log_col_equilibration / num_col as f64).exp();
    let geomean_row_equilibration = (sum_log_row_equilibration / num_row as f64).exp();
    let log_options = &options.log_options;
    if options.log_dev_level != 0 {
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Original equilibration: min/mean/max {}/{}/{} (cols); min/mean/max {}/{}/{} (rows)\n",
                g11_4(min_original_col_equilibration),
                g11_4(geomean_original_col_equilibration),
                g11_4(max_original_col_equilibration),
                g11_4(min_original_row_equilibration),
                g11_4(geomean_original_row_equilibration),
                g11_4(max_original_row_equilibration)
            ),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Final    equilibration: min/mean/max {}/{}/{} (cols); min/mean/max {}/{}/{} (rows)\n",
                g11_4(min_col_equilibration),
                g11_4(geomean_col_equilibration),
                g11_4(max_col_equilibration),
                g11_4(min_row_equilibration),
                g11_4(geomean_row_equilibration),
                g11_4(max_row_equilibration)
            ),
        );
    }

    // Compute the mean equilibration improvement
    let geomean_original_col = cpp_max(geomean_original_col_equilibration, 1.0 / geomean_original_col_equilibration);
    let geomean_original_row = cpp_max(geomean_original_row_equilibration, 1.0 / geomean_original_row_equilibration);
    let geomean_col = cpp_max(geomean_col_equilibration, 1.0 / geomean_col_equilibration);
    let geomean_row = cpp_max(geomean_row_equilibration, 1.0 / geomean_row_equilibration);
    let mean_equilibration_improvement =
        ((geomean_original_col * geomean_original_row) / (geomean_col * geomean_row)).sqrt();
    // Compute the extreme equilibration improvement
    let original_col_ratio = max_original_col_equilibration / min_original_col_equilibration;
    let original_row_ratio = max_original_row_equilibration / min_original_row_equilibration;
    let col_ratio = max_col_equilibration / min_col_equilibration;
    let row_ratio = max_row_equilibration / min_row_equilibration;
    let extreme_equilibration_improvement = (original_col_ratio + original_row_ratio) / (col_ratio + row_ratio);
    // Compute the max/min matrix value improvement
    let matrix_value_ratio = matrix_max_value / matrix_min_value;
    let original_matrix_value_ratio = original_matrix_max_value / original_matrix_min_value;
    let matrix_value_ratio_improvement = original_matrix_value_ratio / matrix_value_ratio;
    if options.log_dev_level != 0 {
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Extreme equilibration improvement =      ( {} + {}) / ( {} + {})  =      {} / {}  = {}\n",
                g11_4(original_col_ratio),
                g11_4(original_row_ratio),
                g11_4(col_ratio),
                g11_4(row_ratio),
                g11_4(original_col_ratio + original_row_ratio),
                g11_4(col_ratio + row_ratio),
                g11_4(extreme_equilibration_improvement)
            ),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Mean    equilibration improvement = sqrt(( {} * {}) / ( {} * {})) = sqrt({} / {}) = {}\n",
                g11_4(geomean_original_col),
                g11_4(geomean_original_row),
                g11_4(geomean_col),
                g11_4(geomean_row),
                g11_4(geomean_original_col * geomean_original_row),
                g11_4(geomean_col * geomean_row),
                g11_4(mean_equilibration_improvement)
            ),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Yields [min, max, ratio] matrix values of [{}, {}, {}]; Originally [{}, {}, {}]: Improvement of {}\n",
                g4(matrix_min_value),
                g4(matrix_max_value),
                g4(matrix_value_ratio),
                g4(original_matrix_min_value),
                g4(original_matrix_max_value),
                g4(original_matrix_value_ratio),
                g4(matrix_value_ratio_improvement)
            ),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!("Scaling: Improves    mean equilibration by a factor {}\n", g4(mean_equilibration_improvement)),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!("Scaling: Improves extreme equilibration by a factor {}\n", g4(extreme_equilibration_improvement)),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!("Scaling: Improves max/min matrix values by a factor {}\n", g4(matrix_value_ratio_improvement)),
        );
    }
    let possibly_abandon_scaling = simplex_scale_strategy != kSimplexScaleStrategyForcedEquilibration;
    let improvement_factor =
        extreme_equilibration_improvement * mean_equilibration_improvement * matrix_value_ratio_improvement;

    let improvement_factor_required = 1.0;
    let poor_improvement = improvement_factor < improvement_factor_required;

    // Possibly abandon scaling if it's not improved equilibration significantly
    if possibly_abandon_scaling && poor_improvement {
        // Unscale the matrix
        for i_col in 0..num_col as usize {
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[k] as usize;
                a_value[k] /= col_scale[i_col] * row_scale[i_row];
            }
        }
        if options.log_dev_level != 0 {
            highs_log_dev(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "Scaling: Improvement factor {} < {} required, so no scaling applied\n",
                    g4(improvement_factor),
                    g4(improvement_factor_required)
                ),
            );
        }
        return false;
    } else if options.log_dev_level != 0 {
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Factors are in [{}, {}] for columns and in [{}, {}] for rows\n",
                g4(min_col_scale),
                g4(max_col_scale),
                g4(min_row_scale),
                g4(max_row_scale)
            ),
        );
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Scaling: Improvement factor is {} >= {} so scale LP\n",
                g4(improvement_factor),
                g4(improvement_factor_required)
            ),
        );
        if extreme_equilibration_improvement < 1.0 {
            highs_log_dev(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "Scaling: Applying scaling with extreme improvement of {}\n",
                    g4(extreme_equilibration_improvement)
                ),
            );
        }
        if mean_equilibration_improvement < 1.0 {
            highs_log_dev(
                log_options,
                HighsLogType::kWarning,
                &format!("Scaling: Applying scaling with mean improvement of {}\n", g4(mean_equilibration_improvement)),
            );
        }
        if matrix_value_ratio_improvement < 1.0 {
            highs_log_dev(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "Scaling: Applying scaling with matrix value ratio improvement of {}\n",
                    g4(matrix_value_ratio_improvement)
                ),
            );
        }
        if improvement_factor < 10.0 * improvement_factor_required {
            highs_log_dev(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "Scaling: Applying scaling with improvement factor {} < 10*({}) improvement\n",
                    g4(improvement_factor),
                    g4(improvement_factor_required)
                ),
            );
        }
    }
    true
}

/// The 015(7) values refer to bit settings in FICO's scaling options: 0 row
/// scaling, 1 column scaling, 5 scale by maximum element, 7 scale objective
/// (not implemented)
pub fn max_value_scale_matrix(options: &HighsOptions, lp: &mut HighsLp, use_scale_strategy: HighsInt) -> bool {
    let num_col = lp.num_col_;
    let num_row = lp.num_row_;
    let HighsLp { scale_, a_matrix_, .. } = lp;
    let col_scale = &mut scale_.col;
    let row_scale = &mut scale_.row;
    let a_start = &a_matrix_.start_;
    let a_index = &a_matrix_.index_;
    let a_value = &mut a_matrix_.value_;
    let _ = use_scale_strategy;
    debug_assert!(options.simplex_scale_strategy == kSimplexScaleStrategyMaxValue);

    let log2 = f64::ln(2.0);
    let max_allow_scale = f64::powf(2.0, options.allowed_matrix_scale_factor as f64);
    let min_allow_scale = 1.0 / max_allow_scale;

    let min_allow_col_scale = min_allow_scale;
    let max_allow_col_scale = max_allow_scale;
    let min_allow_row_scale = min_allow_scale;
    let max_allow_row_scale = max_allow_scale;

    let mut min_row_scale = kHighsInf;
    let mut max_row_scale = 0.0_f64;
    let mut original_matrix_min_value = kHighsInf;
    let mut original_matrix_max_value = 0.0_f64;
    // Determine the row scaling. Also determine the max/min row scaling
    // factors, and max/min original matrix values
    let mut row_max_value = vec![0.0_f64; num_row as usize];
    for i_col in 0..num_col as usize {
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            let value = a_value[k].abs();
            row_max_value[i_row] = cpp_max(row_max_value[i_row], value);
            original_matrix_min_value = cpp_min(original_matrix_min_value, value);
            original_matrix_max_value = cpp_max(original_matrix_max_value, value);
        }
    }
    for i_row in 0..num_row as usize {
        if row_max_value[i_row] != 0.0 {
            let mut row_scale_value = 1.0 / row_max_value[i_row];
            // Convert the row scale factor to the nearest power of two, and
            // ensure that it is not excessively large or small
            row_scale_value = f64::powf(2.0, (row_scale_value.ln() / log2 + 0.5).floor());
            row_scale_value = cpp_min(cpp_max(min_allow_row_scale, row_scale_value), max_allow_row_scale);
            min_row_scale = cpp_min(row_scale_value, min_row_scale);
            max_row_scale = cpp_max(row_scale_value, max_row_scale);
            row_scale[i_row] = row_scale_value;
        }
    }
    // Determine the column scaling, whilst applying the row scaling. Also
    // determine the max/min column scaling factors, and max/min matrix
    // values
    let mut min_col_scale = kHighsInf;
    let mut max_col_scale = 0.0_f64;
    let mut matrix_min_value = kHighsInf;
    let mut matrix_max_value = 0.0_f64;
    for i_col in 0..num_col as usize {
        let mut col_max_value = 0.0_f64;
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            a_value[k] *= row_scale[i_row];
            let value = a_value[k].abs();
            col_max_value = cpp_max(col_max_value, value);
        }
        if col_max_value != 0.0 {
            let mut col_scale_value = 1.0 / col_max_value;
            // Convert the col scale factor to the nearest power of two, and
            // ensure that it is not excessively large or small
            col_scale_value = f64::powf(2.0, (col_scale_value.ln() / log2 + 0.5).floor());
            col_scale_value = cpp_min(cpp_max(min_allow_col_scale, col_scale_value), max_allow_col_scale);
            min_col_scale = cpp_min(col_scale_value, min_col_scale);
            max_col_scale = cpp_max(col_scale_value, max_col_scale);
            col_scale[i_col] = col_scale_value;
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                a_value[k] *= col_scale[i_col];
                let value = a_value[k].abs();
                matrix_min_value = cpp_min(matrix_min_value, value);
                matrix_max_value = cpp_max(matrix_max_value, value);
            }
        }
    }
    let matrix_value_ratio = matrix_max_value / matrix_min_value;
    let original_matrix_value_ratio = original_matrix_max_value / original_matrix_min_value;
    let matrix_value_ratio_improvement = original_matrix_value_ratio / matrix_value_ratio;

    let improvement_factor = matrix_value_ratio_improvement;
    let improvement_factor_required = 1.0;
    let poor_improvement = improvement_factor <= improvement_factor_required;

    let log_options = &options.log_options;
    if poor_improvement {
        // Unscale the matrix
        for i_col in 0..num_col as usize {
            for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
                let i_row = a_index[k] as usize;
                a_value[k] /= col_scale[i_col] * row_scale[i_row];
            }
        }
        if options.log_dev_level != 0 {
            highs_log_dev(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "Scaling: Improvement factor {} < {} required, so no scaling applied\n",
                    g4(improvement_factor),
                    g4(improvement_factor_required)
                ),
            );
        }
        false
    } else {
        if options.log_dev_level != 0 {
            highs_log_dev(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "Scaling: Factors are in [{}, {}] for columns and in [{}, {}] for rows\n",
                    g4(min_col_scale),
                    g4(max_col_scale),
                    g4(min_row_scale),
                    g4(max_row_scale)
                ),
            );
            highs_log_dev(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "Scaling: Yields [min, max, ratio] matrix values of [{}, {}, {}]; Originally [{}, {}, {}]: Improvement of {}\n",
                    g4(matrix_min_value),
                    g4(matrix_max_value),
                    g4(matrix_value_ratio),
                    g4(original_matrix_min_value),
                    g4(original_matrix_max_value),
                    g4(original_matrix_value_ratio),
                    g4(matrix_value_ratio_improvement)
                ),
            );
        }
        true
    }
}

pub fn apply_scaling_to_lp_col(lp: &mut HighsLp, col: HighsInt, col_scale: f64) -> HighsStatus {
    if col < 0 {
        return HighsStatus::kError;
    }
    if col >= lp.num_col_ {
        return HighsStatus::kError;
    }
    if col_scale == 0.0 {
        return HighsStatus::kError;
    }
    let c = col as usize;
    lp.a_matrix_.scale_col(col, col_scale);
    lp.col_cost_[c] *= col_scale;
    if col_scale > 0.0 {
        lp.col_lower_[c] /= col_scale;
        lp.col_upper_[c] /= col_scale;
    } else {
        let new_upper = lp.col_lower_[c] / col_scale;
        lp.col_lower_[c] = lp.col_upper_[c] / col_scale;
        lp.col_upper_[c] = new_upper;
    }
    HighsStatus::kOk
}

pub fn apply_scaling_to_lp_row(lp: &mut HighsLp, row: HighsInt, row_scale: f64) -> HighsStatus {
    if row < 0 {
        return HighsStatus::kError;
    }
    if row >= lp.num_row_ {
        return HighsStatus::kError;
    }
    if row_scale == 0.0 {
        return HighsStatus::kError;
    }
    let r = row as usize;
    lp.a_matrix_.scale_row(row, row_scale);
    if row_scale > 0.0 {
        lp.row_lower_[r] *= row_scale;
        lp.row_upper_[r] *= row_scale;
    } else {
        let new_upper = lp.row_lower_[r] * row_scale;
        lp.row_lower_[r] = lp.row_upper_[r] * row_scale;
        lp.row_upper_[r] = new_upper;
    }
    HighsStatus::kOk
}

pub fn unscale_solution(solution: &mut HighsSolution, scale: &HighsScale) {
    debug_assert!(scale.has_scaling);
    debug_assert!(solution.col_value.len() == scale.num_col as usize);
    debug_assert!(solution.col_dual.len() == scale.num_col as usize);
    debug_assert!(solution.row_value.len() == scale.num_row as usize);
    debug_assert!(solution.row_dual.len() == scale.num_row as usize);
    for i_col in 0..scale.num_col as usize {
        solution.col_value[i_col] *= scale.col[i_col];
        solution.col_dual[i_col] /= scale.col[i_col] / scale.cost;
    }
    for i_row in 0..scale.num_row as usize {
        solution.row_value[i_row] /= scale.row[i_row];
        solution.row_dual[i_row] *= scale.row[i_row] * scale.cost;
    }
}

pub fn append_cols_to_lp_vectors(
    lp: &mut HighsLp,
    num_new_col: HighsInt,
    col_cost: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
) {
    debug_assert!(num_new_col >= 0);
    if num_new_col == 0 {
        return;
    }
    let new_num_col = (lp.num_col_ + num_new_col) as usize;
    lp.col_cost_.resize(new_num_col, 0.0);
    lp.col_lower_.resize(new_num_col, 0.0);
    lp.col_upper_.resize(new_num_col, 0.0);
    let have_integrality = !lp.integrality_.is_empty();
    if have_integrality {
        debug_assert!(lp.integrality_.len() as HighsInt == lp.num_col_);
        lp.integrality_.resize(new_num_col, HighsVarType::kContinuous);
    }
    let have_names = !lp.col_names_.is_empty();
    if have_names {
        lp.col_names_.resize(new_num_col, String::new());
    }
    for new_col in 0..num_new_col {
        let i_col = lp.num_col_ + new_col;
        let c = i_col as usize;
        let n = new_col as usize;
        lp.col_cost_[c] = col_cost[n];
        lp.col_lower_[c] = col_lower[n];
        lp.col_upper_[c] = col_upper[n];
        if have_names {
            // Cannot guarantee to create unique names, so name is blank
            lp.col_hash_.add_name(i_col, "");
            lp.col_names_[c] = String::new();
        }
        if have_integrality {
            lp.integrality_[c] = HighsVarType::kContinuous;
        }
    }
}

pub fn append_rows_to_lp_vectors(lp: &mut HighsLp, num_new_row: HighsInt, row_lower: &[f64], row_upper: &[f64]) {
    debug_assert!(num_new_row >= 0);
    if num_new_row == 0 {
        return;
    }
    let new_num_row = (lp.num_row_ + num_new_row) as usize;
    lp.row_lower_.resize(new_num_row, 0.0);
    lp.row_upper_.resize(new_num_row, 0.0);
    let have_names = !lp.row_names_.is_empty();
    if have_names {
        lp.row_names_.resize(new_num_row, String::new());
    }
    for new_row in 0..num_new_row {
        let i_row = lp.num_row_ + new_row;
        let r = i_row as usize;
        let n = new_row as usize;
        lp.row_lower_[r] = row_lower[n];
        lp.row_upper_[r] = row_upper[n];
        if have_names {
            // Cannot guarantee to create unique names, so name is blank
            lp.row_hash_.add_name(i_row, "");
            lp.row_names_[r] = String::new();
        }
    }
}

pub fn delete_scale(scale: &mut [f64], index_collection: &HighsIndexCollection) {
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

    let col_dim = index_collection.dimension_;
    let mut new_num_col: HighsInt = 0;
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
            new_num_col = delete_from_col;
        }
        if delete_to_col >= col_dim - 1 {
            break;
        }
        for col in keep_from_col..=keep_to_col {
            debug_assert!(scale.len() as HighsInt > new_num_col);
            scale[new_num_col as usize] = scale[col as usize];
            new_num_col += 1;
        }
        if keep_to_col >= col_dim - 1 {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Declared ahead of their bodies, so that other areas can call them
// ---------------------------------------------------------------------------

pub fn change_lp_matrix_coeff(
    log_options: &HighsLogOptions,
    lp: &mut HighsLp,
    row: HighsInt,
    col: HighsInt,
    new_value: f64,
    small_matrix_value: f64,
) -> HighsStatus {
    debug_assert!(0 <= row && row < lp.num_row_);
    debug_assert!(0 <= col && col < lp.num_col_);
    let c = col as usize;
    let abs_new_value = new_value.abs();
    let zero_new_value = abs_new_value <= small_matrix_value;
    // Determine whether the coefficient corresponds to an existing nonzero
    let mut change_el: HighsInt = -1;
    for el in lp.a_matrix_.start_[c]..lp.a_matrix_.start_[c + 1] {
        if lp.a_matrix_.index_[el as usize] == row {
            change_el = el;
            break;
        }
    }
    let mut new_num_nz = lp.num_nz();
    let m = &mut lp.a_matrix_;
    if change_el < 0 {
        // Coefficient doesn't correspond to an existing nonzero: if it is
        // small, then just ignore it
        if zero_new_value {
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "|Value| of {} supplied to Highs::changeCoeff is less than {} and does not correspond to an existing nonzero: ignored\n",
                    g(abs_new_value),
                    g(small_matrix_value)
                ),
            );
            return HighsStatus::kWarning;
        }
        // New nonzero goes at the end of column "col", so increment all
        // subsequent start values by 1, and shift all subsequent index and
        // value entries forward by 1 to accommodate it
        change_el = m.start_[c + 1];
        new_num_nz += 1;
        m.index_.resize(new_num_nz as usize, 0);
        m.value_.resize(new_num_nz as usize, 0.0);
        for i in col + 1..=lp.num_col_ {
            m.start_[i as usize] += 1;
        }
        let mut el = new_num_nz - 1;
        while el > change_el {
            m.index_[el as usize] = m.index_[(el - 1) as usize];
            m.value_[el as usize] = m.value_[(el - 1) as usize];
            el -= 1;
        }
    } else if zero_new_value {
        // Coefficient zeroes an existing nonzero
        let mut return_status = HighsStatus::kOk;
        if abs_new_value > 0.0 {
            // Warn if the new value was small but nonzero, so treated as zero
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "|Value| of {} supplied to Highs::changeCoeff is less than {} and zeroes ({}, {}) entry of {}\n",
                    g(abs_new_value),
                    g(small_matrix_value),
                    row,
                    col,
                    g(m.value_[change_el as usize])
                ),
            );
            return_status = HighsStatus::kWarning;
        }
        // Decrement all subsequent start values by 1, and shift all
        // subsequent index and value entries backward by 1 to eliminate it
        new_num_nz -= 1;
        for i in col + 1..=lp.num_col_ {
            m.start_[i as usize] -= 1;
        }
        for el in change_el..new_num_nz {
            m.index_[el as usize] = m.index_[(el + 1) as usize];
            m.value_[el as usize] = m.value_[(el + 1) as usize];
        }
        m.index_.resize(new_num_nz as usize, 0);
        m.value_.resize(new_num_nz as usize, 0.0);
        return return_status;
    }
    debug_assert!(change_el >= 0 && !zero_new_value);
    m.index_[change_el as usize] = row;
    m.value_[change_el as usize] = new_value;
    HighsStatus::kOk
}

/// The loop the change functions share: each (model index, user data
/// index) of the interval, set or mask, skipping masked-out entries
fn for_each_index(index_collection: &HighsIndexCollection, mut f: impl FnMut(usize, usize) -> bool) {
    let mut from_k: HighsInt = 0;
    let mut to_k: HighsInt = 0;
    limits(index_collection, &mut from_k, &mut to_k);
    let interval = index_collection.is_interval_;
    let mask = index_collection.is_mask_;
    let mut usr_ix: HighsInt = -1;
    for k in from_k..to_k + 1 {
        let ix = if interval || mask { k } else { index_collection.set_[k as usize] };
        if interval {
            usr_ix += 1;
        } else {
            usr_ix = k;
        }
        if mask && index_collection.mask_[ix as usize] == 0 {
            continue;
        }
        if !f(ix as usize, usr_ix as usize) {
            return;
        }
    }
}

pub fn change_lp_integrality(
    lp: &mut HighsLp,
    index_collection: &HighsIndexCollection,
    new_integrality: &[HighsVarType],
    options: &HighsOptions,
) -> HighsStatus {
    let return_status = HighsStatus::kOk;
    debug_assert!(ok(index_collection));
    let mut from_k: HighsInt = 0;
    let mut to_k: HighsInt = 0;
    limits(index_collection, &mut from_k, &mut to_k);
    if from_k > to_k {
        return return_status;
    }
    // If changing integrality for a problem without an integrality vector
    // (ie an LP), check whether it is needed before creating it for the
    // incumbent columns - which are naturally continuous - otherwise
    // (#3476) n repeated calls setting single columns to kContinuous costs
    // O(n^2)
    if lp.integrality_.is_empty() {
        let mut has_non_continuous = false;
        for_each_index(index_collection, |_, usr| {
            if new_integrality[usr] != HighsVarType::kContinuous {
                has_non_continuous = true;
                return false;
            }
            true
        });
        if !has_non_continuous {
            return return_status;
        }
        lp.integrality_ = vec![HighsVarType::kContinuous; lp.num_col_ as usize];
    }
    debug_assert!(lp.integrality_.len() as HighsInt == lp.num_col_);
    // Change the integrality to the user-supplied integrality
    let integrality = &mut lp.integrality_;
    for_each_index(index_collection, |col, usr| {
        integrality[col] = new_integrality[usr];
        true
    });
    // If integrality_ now contains only kContinuous then clear it
    if !lp.is_mip() {
        lp.integrality_.clear();
    }
    let _ = options;
    return_status
}

pub fn change_lp_costs(lp: &mut HighsLp, index_collection: &HighsIndexCollection, new_col_cost: &[f64], infinite_cost: f64) {
    debug_assert!(ok(index_collection));
    let cost = &mut lp.col_cost_;
    for_each_index(index_collection, |col, usr| {
        cost[col] = new_col_cost[usr];
        true
    });
    // Check whether the LP still has an infinite cost
    if lp.has_infinite_cost_ {
        lp.has_infinite_cost_ = lp.has_infinite_cost(infinite_cost);
    }
}

pub fn change_lp_col_bounds(
    lp: &mut HighsLp,
    index_collection: &HighsIndexCollection,
    new_col_lower: &[f64],
    new_col_upper: &[f64],
) {
    change_bounds(&mut lp.col_lower_, &mut lp.col_upper_, index_collection, new_col_lower, new_col_upper);
}

pub fn change_lp_row_bounds(
    lp: &mut HighsLp,
    index_collection: &HighsIndexCollection,
    new_row_lower: &[f64],
    new_row_upper: &[f64],
) {
    change_bounds(&mut lp.row_lower_, &mut lp.row_upper_, index_collection, new_row_lower, new_row_upper);
}

pub fn change_bounds(
    lower: &mut [f64],
    upper: &mut [f64],
    index_collection: &HighsIndexCollection,
    new_lower: &[f64],
    new_upper: &[f64],
) {
    debug_assert!(ok(index_collection));
    for_each_index(index_collection, |ix, usr| {
        lower[ix] = new_lower[usr];
        upper[ix] = new_upper[usr];
        true
    });
}

pub fn get_num_int(lp: &HighsLp) -> HighsInt {
    let mut num_int: HighsInt = 0;
    if !lp.integrality_.is_empty() {
        for i_col in 0..lp.num_col_ as usize {
            if lp.integrality_[i_col] == HighsVarType::kInteger {
                num_int += 1;
            }
        }
    }
    num_int
}

pub fn get_lp_costs(lp: &HighsLp, from_col: HighsInt, to_col: HighsInt, xcol_cost: &mut [f64]) {
    debug_assert!(0 <= from_col && from_col < lp.num_col_);
    debug_assert!(0 <= to_col && to_col < lp.num_col_);
    if from_col > to_col {
        return;
    }
    for col in from_col..to_col + 1 {
        xcol_cost[(col - from_col) as usize] = lp.col_cost_[col as usize];
    }
}

/// An empty output slice is the C++ nullptr: that bound is not got
pub fn get_lp_col_bounds(lp: &HighsLp, from_col: HighsInt, to_col: HighsInt, xcol_lower: &mut [f64], xcol_upper: &mut [f64]) {
    debug_assert!(0 <= from_col && from_col < lp.num_col_);
    debug_assert!(0 <= to_col && to_col < lp.num_col_);
    if from_col > to_col {
        return;
    }
    for col in from_col..to_col + 1 {
        let k = (col - from_col) as usize;
        if !xcol_lower.is_empty() {
            xcol_lower[k] = lp.col_lower_[col as usize];
        }
        if !xcol_upper.is_empty() {
            xcol_upper[k] = lp.col_upper_[col as usize];
        }
    }
}

/// An empty output slice is the C++ nullptr: that bound is not got
pub fn get_lp_row_bounds(lp: &HighsLp, from_row: HighsInt, to_row: HighsInt, xrow_lower: &mut [f64], xrow_upper: &mut [f64]) {
    debug_assert!(0 <= from_row && from_row < lp.num_row_);
    debug_assert!(0 <= to_row && to_row < lp.num_row_);
    if from_row > to_row {
        return;
    }
    for row in from_row..to_row + 1 {
        let k = (row - from_row) as usize;
        if !xrow_lower.is_empty() {
            xrow_lower[k] = lp.row_lower_[row as usize];
        }
        if !xrow_upper.is_empty() {
            xrow_upper[k] = lp.row_upper_[row as usize];
        }
    }
}

/// Get a single coefficient from the matrix
pub fn get_lp_matrix_coefficient(lp: &HighsLp, row: HighsInt, col: HighsInt, val: &mut f64) {
    debug_assert!(0 <= row && row < lp.num_row_);
    debug_assert!(0 <= col && col < lp.num_col_);
    let m = &lp.a_matrix_;
    let mut get_el: HighsInt = -1;
    for el in m.start_[col as usize]..m.start_[col as usize + 1] {
        if m.index_[el as usize] == row {
            get_el = el;
            break;
        }
    }
    *val = if get_el < 0 { 0.0 } else { m.value_[get_el as usize] };
}

/// Report the data of an LP: kInfo => scalars, kDetailed => vectors,
/// kVerbose => vectors and matrix
pub fn report_lp(log_options: &HighsLogOptions, lp: &HighsLp, report_level: HighsLogType) {
    report_lp_brief(log_options, lp);
    if report_level as HighsInt >= HighsLogType::kDetailed as HighsInt {
        report_lp_col_vectors(log_options, lp);
        report_lp_row_vectors(log_options, lp);
        if report_level as HighsInt >= HighsLogType::kVerbose as HighsInt {
            debug_assert!(lp.a_matrix_.is_colwise());
            report_lp_col_matrix(log_options, lp);
        }
    }
}

pub fn report_lp_brief(log_options: &HighsLogOptions, lp: &HighsLp) {
    report_lp_dimensions(log_options, lp);
    report_lp_obj_sense(log_options, lp);
}

pub fn report_lp_dimensions(log_options: &HighsLogOptions, lp: &HighsLp) {
    let lp_num_nz = if lp.num_col_ == 0 { 0 } else { lp.a_matrix_.start_[lp.num_col_ as usize] };
    let pl = |n: HighsInt| if n == 1 { "" } else { "s" };
    highs_log_user(
        log_options,
        HighsLogType::kInfo,
        &format!("LP has {} row{}, {} column{}", lp.num_row_, pl(lp.num_row_), lp.num_col_, pl(lp.num_col_)),
    );
    let num_int = get_num_int(lp);
    if num_int != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(", {} nonzero{} and {} integer column{}\n", lp_num_nz, pl(lp_num_nz), num_int, pl(num_int)),
        );
    } else {
        highs_log_user(log_options, HighsLogType::kInfo, &format!(" and {} nonzero{}\n", lp_num_nz, pl(lp_num_nz)));
    }
}

pub fn report_lp_obj_sense(log_options: &HighsLogOptions, lp: &HighsLp) {
    // ObjSense is a Rust enum, so the C++ "ill-defined" branch can't arise
    if lp.sense_ == ObjSense::kMinimize {
        highs_log_user(log_options, HighsLogType::kInfo, "Objective sense is minimize\n");
    } else {
        highs_log_user(log_options, HighsLogType::kInfo, "Objective sense is maximize\n");
    }
}

fn get_bound_type(lower: f64, upper: f64) -> &'static str {
    if highs_is_infinity(-lower) {
        if highs_is_infinity(upper) { "FR" } else { "UB" }
    } else if highs_is_infinity(upper) {
        "LB"
    } else if lower < upper {
        "BX"
    } else {
        "FX"
    }
}

pub fn report_lp_col_vectors(log_options: &HighsLogOptions, lp: &HighsLp) {
    if lp.num_col_ <= 0 {
        return;
    }
    let have_integer_columns = get_num_int(lp) != 0;
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    let info = |m: &str| highs_log_user(log_options, HighsLogType::kInfo, m);
    info("  Column        Lower        Upper         Cost       Type        Count");
    if have_integer_columns {
        info("  Discrete");
    }
    if have_col_names {
        info("  Name");
    }
    info("\n");
    for i_col in 0..lp.num_col_ as usize {
        let type_ = get_bound_type(lp.col_lower_[i_col], lp.col_upper_[i_col]);
        let count = lp.a_matrix_.start_[i_col + 1] - lp.a_matrix_.start_[i_col];
        info(&format!(
            "{:>8} {} {} {}         {:>2} {:>12}",
            i_col,
            gw(lp.col_lower_[i_col], 12),
            gw(lp.col_upper_[i_col], 12),
            gw(lp.col_cost_[i_col], 12),
            type_,
            count
        ));
        if have_integer_columns {
            let mut integer_column = "";
            if lp.integrality_[i_col] == HighsVarType::kInteger {
                integer_column =
                    if lp.col_lower_[i_col] == 0.0 && lp.col_upper_[i_col] == 1.0 { "Binary" } else { "Integer" };
            }
            info(&format!("  {:<8}", integer_column));
        }
        if have_col_names {
            info(&format!("  {}", lp.col_names_[i_col]));
        }
        info("\n");
    }
}

pub fn report_lp_row_vectors(log_options: &HighsLogOptions, lp: &HighsLp) {
    if lp.num_row_ <= 0 {
        return;
    }
    let have_row_names = !lp.row_names_.is_empty();
    let mut count: Vec<HighsInt> = vec![0; lp.num_row_ as usize];
    if lp.num_col_ > 0 {
        for el in 0..lp.a_matrix_.start_[lp.num_col_ as usize] as usize {
            count[lp.a_matrix_.index_[el] as usize] += 1;
        }
    }
    let info = |m: &str| highs_log_user(log_options, HighsLogType::kInfo, m);
    info("     Row        Lower        Upper       Type        Count");
    if have_row_names {
        info("  Name");
    }
    info("\n");
    for i_row in 0..lp.num_row_ as usize {
        let type_ = get_bound_type(lp.row_lower_[i_row], lp.row_upper_[i_row]);
        info(&format!(
            "{:>8} {} {}         {:>2} {:>12}",
            i_row,
            gw(lp.row_lower_[i_row], 12),
            gw(lp.row_upper_[i_row], 12),
            type_,
            count[i_row]
        ));
        if have_row_names {
            info(&format!("  {}", lp.row_names_[i_row]));
        }
        info("\n");
    }
}

pub fn report_lp_col_matrix(log_options: &HighsLogOptions, lp: &HighsLp) {
    if lp.num_col_ <= 0 {
        return;
    }
    let m = &lp.a_matrix_;
    let num_nz = m.start_[lp.num_col_ as usize];
    if lp.num_row_ != 0 {
        report_matrix(log_options, "Column", lp.num_col_, num_nz, &m.start_, &m.index_, &m.value_);
    } else {
        // With no rows, can't assume that there are index and value vectors
        report_matrix(log_options, "Column", lp.num_col_, num_nz, &m.start_, &[], &[]);
    }
}

pub fn report_matrix(
    log_options: &HighsLogOptions,
    message: &str,
    num_col: HighsInt,
    num_nz: HighsInt,
    start: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
) {
    if num_col <= 0 {
        return;
    }
    let info = |m: &str| highs_log_user(log_options, HighsLogType::kInfo, m);
    info(&format!("{:<7} Index              Value\n", message));
    for col in 0..num_col {
        info(&format!("    {:>8} Start   {:>10}\n", col, start[col as usize]));
        let to_el = if col < num_col - 1 { start[col as usize + 1] } else { num_nz };
        for el in start[col as usize]..to_el {
            info(&format!("          {:>8} {}\n", index[el as usize], gw(value[el as usize], 12)));
        }
    }
    info(&format!("             Start   {:>10}\n", num_nz));
}

/// Analyse the data in an LP problem
/// Analyse the data in an LP problem. This only reports. The C++ also calls
/// analyseMatrixSparsity (util) and analyseModelBounds (api), which only
/// print and are not ported yet; they are left out until they are.
pub fn analyse_lp(log_options: &HighsLogOptions, lp: &HighsLp) {
    let message = if lp.is_scaled_ { "Scaled" } else { "Unscaled" };
    highs_log_dev(log_options, HighsLogType::kInfo, &format!("\n{} model data: Analysis\n", message));
    let lo = Some(log_options);
    let name = &lp.model_name_;
    if lp.is_scaled_ {
        analyse_vector_values(lo, "Column scaling factors", lp.num_col_, &lp.scale_.col, true, name);
        analyse_vector_values(lo, "Row    scaling factors", lp.num_row_, &lp.scale_.row, true, name);
    }
    analyse_vector_values(lo, "Column costs", lp.num_col_, &lp.col_cost_, true, name);
    analyse_vector_values(lo, "Column lower bounds", lp.num_col_, &lp.col_lower_, true, name);
    analyse_vector_values(lo, "Column upper bounds", lp.num_col_, &lp.col_upper_, true, name);
    analyse_vector_values(lo, "Row lower bounds", lp.num_row_, &lp.row_lower_, true, name);
    analyse_vector_values(lo, "Row upper bounds", lp.num_row_, &lp.row_upper_, true, name);
    let num_nz = lp.a_matrix_.start_[lp.num_col_ as usize];
    analyse_vector_values(lo, "Matrix sparsity", num_nz, &lp.a_matrix_.value_[..num_nz as usize], true, name);
}

pub fn read_solution_file(
    filename: &str,
    options: &HighsOptions,
    lp: &mut HighsLp,
    basis: &mut HighsBasis,
    solution: &mut HighsSolution,
    style: HighsInt,
) -> HighsStatus {
    let log = &options.log_options;
    if !matches!(style, kSolutionStyleRaw | kSolutionStyleSparse | kSolutionStylePartial) {
        highs_log_user(log, HighsLogType::kError, &format!("readSolutionFile: Cannot read file of style {style}\n"));
        return HighsStatus::kError;
    }
    let Ok(text) = std::fs::read_to_string(filename) else {
        highs_log_user(log, HighsLogType::kError, &format!("readSolutionFile: Cannot open readable file \"{filename}\"\n"));
        return HighsStatus::kError;
    };
    // Commit both objects together, and only on kOk (readSolutionFileReturn).
    let mut read_solution = solution.clone();
    let mut read_basis = basis.clone();
    read_solution.clear();
    read_basis.clear();
    let nc = lp.num_col_ as usize;
    let nr = lp.num_row_ as usize;
    read_solution.col_value.resize(nc, 0.0);
    read_solution.row_value.resize(nr, 0.0);
    read_solution.col_dual.resize(nc, 0.0);
    read_solution.row_dual.resize(nr, 0.0);
    read_basis.col_status.resize(nc, HighsBasisStatus::kLower);
    read_basis.row_status.resize(nr, HighsBasisStatus::kLower);
    let status = read_solution_stream(&text, log, lp, &mut read_solution, &mut read_basis, style);
    if status == HighsStatus::kOk {
        *solution = read_solution;
        *basis = read_basis;
    }
    status
}

// Like operator>>, leave the delimiter for the following ignore/getline.
fn solution_token<'a>(input: &mut &'a str) -> Option<&'a str> {
    let rest = input.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let token = rest.split_ascii_whitespace().next()?;
    *input = &rest[token.len()..];
    Some(token)
}

fn ignore_solution_line(input: &mut &str) -> bool {
    if input.is_empty() {
        return false;
    }
    let end = input.find('\n').map_or(input.len(), |i| i + 1).min(kMaxLineLength as usize);
    *input = &input[input.ceil_char_boundary(end)..];
    true
}

fn solution_header(input: &mut &str, section: &str) -> Option<HighsInt> {
    if solution_token(input)? != "#" || solution_token(input)? != section {
        return None;
    }
    solution_token(input)?.parse().ok()
}

fn solution_pair<'a>(input: &mut &'a str) -> Option<(&'a str, f64)> {
    let name = solution_token(input)?;
    let value = solution_token(input)?.parse().ok()?;
    Some((name, value))
}

fn read_solution_stream(
    mut input: &str,
    log: &HighsLogOptions,
    lp: &mut HighsLp,
    solution: &mut HighsSolution,
    basis: &mut HighsBasis,
    style: HighsInt,
) -> HighsStatus {
    use HighsStatus::*;
    let error = |message: &str| {
        highs_log_user(log, HighsLogType::kError, &format!("readSolutionFile: {message}\n"));
        kError
    };
    let Some(section) = solution_token(&mut input) else { return kError };
    ignore_solution_line(&mut input);
    let miplib = section == "=obj=";
    let col_names = lp.col_names_.len() == lp.num_col_ as usize;
    let row_names = lp.row_names_.len() == lp.num_row_ as usize;
    if miplib && !col_names {
        return error("Cannot read a MIPLIB solution file without column names in the model");
    }
    if col_names && lp.col_hash_.size() == 0 {
        lp.col_hash_.form(&lp.col_names_);
    }
    if row_names && lp.row_hash_.size() == 0 {
        lp.row_hash_.form(&lp.row_names_);
    }
    let mut num_col = 0;
    let mut sparse = false;
    let mut partial = false;
    if !miplib {
        for _ in 0..3 {
            if !ignore_solution_line(&mut input) { return kError; }
        }
        match solution_token(&mut input) {
            None => return kError,
            Some("None") => return kWarning,
            _ => (),
        }
        if !ignore_solution_line(&mut input) || !ignore_solution_line(&mut input) { return kError; }
        loop {
            let (line, rest) = input.split_once('\n').unwrap_or((input, ""));
            input = rest;
            let mut header = line;
            if let Some(count) = solution_header(&mut header, "Columns") {
                partial = count <= 0 && solution_token(&mut header).is_some_and(|q| q.eq_ignore_ascii_case(kHighsPartialString));
                sparse = count <= 0 && !partial;
                debug_assert!(style != kSolutionStyleSparse || sparse);
                debug_assert!(style != kSolutionStylePartial || partial);
                let Some(n) = count.checked_abs() else { return kError };
                num_col = n;
                if n > lp.num_col_ || (count > 0 && count != lp.num_col_) {
                    return error(&format!("Solution file is for {n} columns, not {}", lp.num_col_));
                }
                break;
            }
            if !matches!(line.split_ascii_whitespace().next(), Some("Objective_bound" | "MIP_rel_gap")) {
                return error(&format!("Error reading line \"{line}\""));
            }
        }
    }
    if partial {
        solution.col_value.fill(kHighsUndefined);
    }
    let mut ix = 0;
    while miplib || ix < num_col {
        let mut col = ix;
        let (name, value) = if sparse || partial {
            let (line, rest) = input.split_once('\n').unwrap_or((input, ""));
            input = rest;
            let mut fields = line;
            let Some(pair) = solution_pair(&mut fields) else {
                return error(&format!("Error reading column section line \"{line}\""));
            };
            col = match solution_token(&mut fields) {
                Some(index) => match index.parse() { Ok(i) => i, Err(_) => return kError },
                None => -1,
            };
            if !col_names && col < 0 {
                return error(&format!("Error reading sparse/partial column value line \"{line}\": column index is undefined and model has no column names so name \"{}\" cannot be used to assign the value", pair.0));
            }
            pair
        } else if let Some(pair) = solution_pair(&mut input) {
            pair
        } else if miplib {
            break;
        } else {
            return error("Error reading column value line");
        };
        if col_names && (lp.num_col_ == 0 || get_index_from_name(log, "readSolutionFile", true, name, &mut lp.col_hash_, &mut col, &lp.col_names_) != kOk) {
            return kError;
        }
        let Some(slot) = solution.col_value.get_mut(col as usize) else { return kError };
        *slot = value;
        ix += 1;
    }
    solution.value_valid = true;
    if miplib || sparse || partial {
        return calculate_row_values_quad_solution(lp, solution, -1);
    }
    let Some(num_row) = solution_header(&mut input, "Rows") else {
        return calculate_row_values_quad_solution(lp, solution, -1);
    };
    for mut row in 0..num_row {
        let Some((name, value)) = solution_pair(&mut input) else { return error("Error reading row value line") };
        if num_row == lp.num_row_ {
            if row_names && get_index_from_name(log, "readSolutionFile", false, name, &mut lp.row_hash_, &mut row, &lp.row_names_) != kOk {
                return kError;
            }
            solution.row_value[row as usize] = value;
        }
    }
    if num_row != lp.num_row_ {
        highs_log_user(log, HighsLogType::kWarning, &format!("readSolutionFile: Solution file is for {num_row} rows, not {}: row values ignored\n", lp.num_row_));
        if calculate_row_values_quad_solution(lp, solution, -1) != kOk { return kError; }
    }
    for _ in 0..3 {
        if !ignore_solution_line(&mut input) { return kOk; }
    }
    let Some(keyword) = solution_token(&mut input) else { return kError };
    if keyword != "None" {
        if !ignore_solution_line(&mut input) { return kError; }
        for is_col in [true, false] {
            let section = if is_col { "Columns" } else { "Rows" };
            let Some(count) = solution_header(&mut input, section) else {
                error(&format!("Error reading {section} dual header"));
                return kOk;
            };
            // The C++ row loop uses the primal row count, not the dual header.
            let (n, named, hash, names, dual) = if is_col {
                (count, col_names, &mut lp.col_hash_, &lp.col_names_, &mut solution.col_dual)
            } else {
                (num_row, row_names, &mut lp.row_hash_, &lp.row_names_, &mut solution.row_dual)
            };
            for mut i in 0..n {
                let Some((name, value)) = solution_pair(&mut input) else { return error("Error reading dual line") };
                if named && (names.is_empty() || get_index_from_name(log, "readSolutionFile", is_col, name, hash, &mut i, names) != kOk) {
                    return kError;
                }
                let Some(slot) = dual.get_mut(i as usize) else { return kError };
                *slot = value;
            }
        }
    }
    for _ in 0..3 {
        if !ignore_solution_line(&mut input) { return kOk; }
    }
    read_basis_stream(log, lp, basis, input)
}

pub fn assess_col_primal_solution(
    assess_as_mip: bool,
    options: &HighsOptions,
    primal: f64,
    lower: f64,
    upper: f64,
    type_: HighsVarType,
    col_infeasibility: &mut f64,
    integer_infeasibility: &mut f64,
) {
    let kPrimalFeasibilityTolerance =
        if assess_as_mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
    // @primal_infeasibility calculation
    *col_infeasibility = 0.0;
    if primal < lower - kPrimalFeasibilityTolerance {
        *col_infeasibility = lower - primal;
    } else if primal > upper + kPrimalFeasibilityTolerance {
        *col_infeasibility = primal - upper;
    }
    *integer_infeasibility = 0.0;
    if assess_as_mip {
        if type_ == HighsVarType::kInteger || type_ == HighsVarType::kSemiInteger {
            *integer_infeasibility = fractionality(primal, None);
            debug_assert!(*integer_infeasibility >= 0.0);
            if *integer_infeasibility <= options.mip_feasibility_tolerance {
                *integer_infeasibility = 0.0;
            }
        }
        if *col_infeasibility > 0.0 && (type_ == HighsVarType::kSemiContinuous || type_ == HighsVarType::kSemiInteger) {
            // Semi-variables at zero will have positive col infeasibility,
            // so possibly zero this
            if primal.abs() <= options.mip_feasibility_tolerance {
                *col_infeasibility = 0.0;
            }
            // If there is (still) column infeasibility due to value being off
            // zero or below lower bound, then this counts as an integer
            // infeasibility
            if *col_infeasibility != 0.0 && primal < upper {
                *integer_infeasibility = cpp_max(*col_infeasibility, *integer_infeasibility);
            }
        }
    }
}

/// Determine validity, primal feasibility and (when relevant) integer
/// feasibility of a solution
pub fn assess_lp_primal_solution(
    message: &str,
    options: &HighsOptions,
    lp: &HighsLp,
    solution: &HighsSolution,
    valid: &mut bool,
    integral: &mut bool,
    feasible: &mut bool,
) -> HighsStatus {
    *valid = false;
    *integral = false;
    *feasible = false;
    let mut num_col_infeasibilities: HighsInt = 0;
    let mut max_col_infeasibility = 0.0_f64;
    let mut sum_col_infeasibilities = 0.0_f64;
    let mut num_integer_infeasibilities: HighsInt = 0;
    let mut max_integer_infeasibility = 0.0_f64;
    let mut sum_integer_infeasibilities = 0.0_f64;
    let mut num_row_infeasibilities: HighsInt = 0;
    let mut max_row_infeasibility = 0.0_f64;
    let mut sum_row_infeasibilities = 0.0_f64;
    let mut num_row_residuals: HighsInt = 0;
    let mut max_row_residual = 0.0_f64;
    let mut sum_row_residuals = 0.0_f64;
    let kRowResidualTolerance = options.primal_feasibility_tolerance;
    let assess_as_mip = lp.is_mip() && !options.solve_relaxation;
    let kPrimalFeasibilityTolerance =
        if assess_as_mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
    // Warning logging is done if an infeasibility or row residual exceeding
    // the tolerance is found. Ultimately, if no warnings have been issued,
    // warning is set to false, and a one-line OK logging message is issued.
    let mut warning = true;
    let mut logged_header = false;

    let log_header = |logged_header: &mut bool, warning: bool, feasible: bool| {
        if *logged_header {
            return;
        }
        highs_log_user(
            &options.log_options,
            if warning { HighsLogType::kWarning } else { HighsLogType::kInfo },
            &format!(
                "{}Assessing feasibility of {} of {}{}\n",
                message,
                if assess_as_mip {
                    "MIP solution using primal feasibility and integrality tolerances"
                } else {
                    "LP solution using primal feasibility tolerance"
                },
                c_format_g(kPrimalFeasibilityTolerance, 4),
                if feasible { ": feasible" } else { "" }
            ),
        );
        *logged_header = true;
    };

    let mut row_value: Vec<f64> = vec![0.0; lp.num_row_ as usize];
    let have_integrality = !lp.integrality_.is_empty();
    if !solution.value_valid {
        return HighsStatus::kError;
    }
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    for i_col in 0..lp.num_col_ as usize {
        let name_string = if have_col_names { format!(" ({})", lp.col_names_[i_col]) } else { String::new() };
        let primal = solution.col_value[i_col];
        let lower = lp.col_lower_[i_col];
        let upper = lp.col_upper_[i_col];
        let type_ = if have_integrality { lp.integrality_[i_col] } else { HighsVarType::kContinuous };

        let mut col_infeasibility = 0.0;
        let mut integer_infeasibility = 0.0;

        assess_col_primal_solution(
            assess_as_mip,
            options,
            primal,
            lower,
            upper,
            type_,
            &mut col_infeasibility,
            &mut integer_infeasibility,
        );
        if col_infeasibility > 0.0 {
            if col_infeasibility > kPrimalFeasibilityTolerance {
                if col_infeasibility > 2.0 * max_col_infeasibility {
                    log_header(&mut logged_header, warning, *feasible);
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        &format!(
                            "Col {:>6}{} has         infeasibility of {} from [lower, value, upper] = [{}; {}; {}]\n",
                            i_col,
                            name_string,
                            gwp(col_infeasibility, 11, 4),
                            gwp(lower, 15, 8),
                            gwp(primal, 15, 8),
                            gwp(upper, 15, 8)
                        ),
                    );
                }
                num_col_infeasibilities += 1;
            }
            max_col_infeasibility = cpp_max(col_infeasibility, max_col_infeasibility);
            sum_col_infeasibilities += col_infeasibility;
        }
        if integer_infeasibility > 0.0 {
            if integer_infeasibility > options.mip_feasibility_tolerance {
                if integer_infeasibility > 2.0 * max_integer_infeasibility {
                    log_header(&mut logged_header, warning, *feasible);
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        &format!(
                            "Col {:>6}{} has integer infeasibility of {}\n",
                            i_col,
                            name_string,
                            gwp(integer_infeasibility, 11, 4)
                        ),
                    );
                }
                num_integer_infeasibilities += 1;
            }
            max_integer_infeasibility = cpp_max(integer_infeasibility, max_integer_infeasibility);
            sum_integer_infeasibilities += integer_infeasibility;
        }
    }
    let return_status = calculate_row_values_quad(lp, &solution.col_value, &mut row_value, -1);
    if return_status != HighsStatus::kOk {
        return return_status;
    }
    let have_row_names = lp.row_names_.len() >= lp.num_row_ as usize;
    for i_row in 0..lp.num_row_ as usize {
        let primal = solution.row_value[i_row];
        let lower = lp.row_lower_[i_row];
        let upper = lp.row_upper_[i_row];
        let name_string = if have_row_names { format!(" ({})", lp.row_names_[i_row]) } else { String::new() };
        // @primal_infeasibility calculation
        let mut row_infeasibility = 0.0;
        if primal < lower - kPrimalFeasibilityTolerance {
            row_infeasibility = lower - primal;
        } else if primal > upper + kPrimalFeasibilityTolerance {
            row_infeasibility = primal - upper;
        }
        if row_infeasibility > 0.0 {
            if row_infeasibility > kPrimalFeasibilityTolerance {
                if row_infeasibility > 2.0 * max_row_infeasibility {
                    log_header(&mut logged_header, warning, *feasible);
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        &format!(
                            "Row {:>6}{} has         infeasibility of {} from [lower, value, upper] = [{}; {}; {}]\n",
                            i_row,
                            name_string,
                            gwp(row_infeasibility, 11, 4),
                            gwp(lower, 15, 8),
                            gwp(primal, 15, 8),
                            gwp(upper, 15, 8)
                        ),
                    );
                }
                num_row_infeasibilities += 1;
            }
            max_row_infeasibility = cpp_max(row_infeasibility, max_row_infeasibility);
            sum_row_infeasibilities += row_infeasibility;
        }
        let mut row_residual = (primal - row_value[i_row]).abs();
        if row_residual > kRowResidualTolerance {
            if row_residual > 2.0 * max_row_residual {
                log_header(&mut logged_header, warning, *feasible);
                highs_log_user(
                    &options.log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Row {:>6}{} has         residual      of {}\n",
                        i_row,
                        name_string,
                        gwp(row_residual, 11, 4)
                    ),
                );
            }
            num_row_residuals += 1;
        } else {
            row_residual = 0.0;
        }
        max_row_residual = cpp_max(row_residual, max_row_residual);
        sum_row_residuals += row_residual;
    }
    *valid = num_row_residuals == 0;
    *integral = *valid && num_integer_infeasibilities == 0;
    *feasible = *valid && num_col_infeasibilities == 0 && num_integer_infeasibilities == 0 && num_row_infeasibilities == 0;
    warning = !(*integral && *feasible);
    if !warning {
        // Issue the "OK" logging message
        log_header(&mut logged_header, warning, *feasible);
        return HighsStatus::kOk;
    }
    debug_assert!(logged_header);
    let lo = &options.log_options;
    highs_log_user(lo, HighsLogType::kWarning, "Solution has               num          max          sum\n");
    let line = |what: &str, num: HighsInt, max: f64, sum: f64| {
        highs_log_user(
            lo,
            HighsLogType::kWarning,
            &format!("{}{:>6}  {}  {}\n", what, num, gwp(max, 11, 4), gwp(sum, 11, 4)),
        );
    };
    if num_col_infeasibilities > 0 {
        line("Col     infeasibilities ", num_col_infeasibilities, max_col_infeasibility, sum_col_infeasibilities);
    }
    if lp.is_mip() && num_integer_infeasibilities > 0 {
        line("Integer infeasibilities ", num_integer_infeasibilities, max_integer_infeasibility, sum_integer_infeasibilities);
    }
    if num_row_infeasibilities > 0 {
        line("Row     infeasibilities ", num_row_infeasibilities, max_row_infeasibility, sum_row_infeasibilities);
    }
    if num_row_residuals > 0 {
        line("Row     residuals       ", num_row_residuals, max_row_residual, sum_row_residuals);
    }
    HighsStatus::kWarning
}

/// `calculateRowValuesQuad(lp, col_value, row_value, report_row)`
pub fn calculate_row_values_quad(
    lp: &HighsLp,
    col_value: &[f64],
    row_value: &mut Vec<f64>,
    report_row: HighsInt,
) -> HighsStatus {
    let correct_size = col_value.len() as HighsInt == lp.num_col_;
    let is_colwise = lp.a_matrix_.is_colwise();
    let data_error = !correct_size || !is_colwise;
    debug_assert!(!data_error);
    if data_error {
        return HighsStatus::kError;
    }

    let mut row_value_quad: Vec<HighsCDouble> = vec![HighsCDouble::from(0.0); lp.num_row_ as usize];
    let m = &lp.a_matrix_;
    for col in 0..lp.num_col_ as usize {
        for i in m.start_[col] as usize..m.start_[col + 1] as usize {
            let row = m.index_[i];
            debug_assert!(row >= 0 && row < lp.num_row_);
            row_value_quad[row as usize] += HighsCDouble::from(col_value[col]) * m.value_[i];
            if row == report_row {
                println!(
                    "calculateRowValuesQuad: Row {} becomes {} due to contribution of .col_value[{}] = {}",
                    row,
                    g(row_value_quad[row as usize].to_f64()),
                    col,
                    g(col_value[col])
                );
            }
        }
    }

    // assign quad values to double vector
    row_value.resize(lp.num_row_ as usize, 0.0);
    for (r, q) in row_value.iter_mut().zip(row_value_quad.iter()) {
        *r = q.to_f64();
    }
    HighsStatus::kOk
}

/// `calculateRowValuesQuad(lp, solution, report_row)`
pub fn calculate_row_values_quad_solution(lp: &HighsLp, solution: &mut HighsSolution, report_row: HighsInt) -> HighsStatus {
    let HighsSolution { col_value, row_value, .. } = solution;
    calculate_row_values_quad(lp, col_value, row_value, report_row)
}

pub fn calculate_col_duals_quad(model: &HighsModel, solution: &mut HighsSolution) -> HighsStatus {
    let lp = &model.lp_;
    let m = &lp.a_matrix_;
    if !m.is_colwise() || solution.row_dual.len() != lp.num_row_ as usize || !solution.row_dual.iter().all(|v| v.is_finite()) {
        return HighsStatus::kError;
    }
    if model.is_qp() && (solution.col_value.len() != lp.num_col_ as usize || !solution.col_value.iter().all(|v| v.is_finite())) {
        return HighsStatus::kError;
    }

    model.objective_gradient(&solution.col_value, &mut solution.col_dual);
    for (col, dual) in solution.col_dual.iter_mut().enumerate() {
        let mut reduced_cost = HighsCDouble::from(*dual);
        for i in m.start_[col] as usize..m.start_[col + 1] as usize {
            reduced_cost -= HighsCDouble::from(solution.row_dual[m.index_[i] as usize]) * m.value_[i];
        }
        *dual = reduced_cost.to_f64();
        if !dual.is_finite() {
            return HighsStatus::kError;
        }
    }
    HighsStatus::kOk
}

/// `writeBasisFile` (ported by factor). `file` is the C++ `FILE*`: stdout
/// (logged through highsLogUser) or a file
pub fn write_basis_file(
    file: &mut crate::io::highs_io::HighsOutput,
    options: &HighsOptions,
    lp: &HighsLp,
    basis: &HighsBasis,
) {
    use crate::io::highs_io::highs_fprintf_string;
    let log_options = &options.log_options;
    highs_fprintf_string(Some(&mut *file), log_options, &format!("HiGHS_basis_file {}\n", kHighsBasisFileV2));
    if !basis.valid {
        highs_fprintf_string(Some(&mut *file), log_options, "None\n");
        return;
    }
    debug_assert!(basis.col_status.len() == lp.num_col_ as usize);
    debug_assert!(basis.row_status.len() == lp.num_row_ as usize);
    debug_assert!(lp.col_names_.len() == lp.num_col_ as usize);
    debug_assert!(lp.row_names_.len() == lp.num_row_ as usize);
    highs_fprintf_string(Some(&mut *file), log_options, "Valid\n");
    highs_fprintf_string(Some(&mut *file), log_options, &format!("# Columns {}\n", lp.num_col_));
    for i_col in 0..lp.num_col_ as usize {
        let name = &lp.col_names_[i_col];
        debug_assert!(!name.is_empty());
        highs_fprintf_string(Some(&mut *file), log_options, &format!("{} {}\n", name, basis.col_status[i_col] as i32));
    }
    highs_fprintf_string(Some(&mut *file), log_options, &format!("# Rows {}\n", lp.num_row_));
    for i_row in 0..lp.num_row_ as usize {
        let name = &lp.row_names_[i_row];
        debug_assert!(!name.is_empty());
        highs_fprintf_string(Some(&mut *file), log_options, &format!("{} {}\n", name, basis.row_status[i_row] as i32));
    }
}

pub fn get_index_from_name(
    log_options: &HighsLogOptions,
    from_method: &str,
    is_column: bool,
    name: &str,
    name_hash: &mut HighsNameHash,
    index: &mut HighsInt,
    names: &[String],
) -> HighsStatus {
    // Ported by factor (for readBasisStream)
    debug_assert!(name_hash.name2index.len() != 0);
    let name_is_unique = |name_hash: &HighsNameHash, index: &mut HighsInt| -> bool {
        match name_hash.name2index.get(name) {
            None => {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "{}: {} name \"{}\" is not found\n",
                        from_method,
                        if is_column { "column" } else { "row" },
                        name
                    ),
                );
                false
            }
            Some(&v) if v < 0 => {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "{}: {} name \"{}\" is duplicated\n",
                        from_method,
                        if is_column { "column" } else { "row" },
                        name
                    ),
                );
                false
            }
            Some(&v) => {
                *index = v as HighsInt;
                true
            }
        }
    };
    if !name_is_unique(name_hash, index) {
        return HighsStatus::kError;
    }
    debug_assert!((*index as usize) < names.len());
    if names[*index as usize] != name {
        // name2index must be reformed
        name_hash.form(names);
        let unique = name_is_unique(name_hash, index);
        debug_assert!(unique);
        if !unique {
            return HighsStatus::kError;
        }
        let index_ok = names[*index as usize] == name;
        debug_assert!(index_ok);
        if !index_ok {
            return HighsStatus::kError;
        }
    }
    HighsStatus::kOk
}

/// `readBasisFile` (ported by factor)
pub fn read_basis_file(log_options: &HighsLogOptions, lp: &mut HighsLp, basis: &mut HighsBasis, filename: &str) -> HighsStatus {
    match std::fs::read_to_string(filename) {
        Ok(text) => read_basis_stream(log_options, lp, basis, &text),
        Err(_) => {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!("readBasisFile: Cannot open readable file \"{filename}\"\n"),
            );
            HighsStatus::kError
        }
    }
}

/// `readBasisStream` (ported by factor). The C++ reads an ifstream with
/// `>>`; here `in_file` is the whole text, read as whitespace-separated
/// tokens. A failed `>>` into an integer gives 0, as in C++11.
pub fn read_basis_stream(log_options: &HighsLogOptions, lp: &mut HighsLp, basis: &mut HighsBasis, in_file: &str) -> HighsStatus {
    let mut tokens = in_file.split_whitespace();
    let mut next_string = || tokens.next().unwrap_or("").to_string();
    let int_of = |t: &str| t.parse::<HighsInt>().unwrap_or(0);
    let mut return_status = HighsStatus::kOk;
    let mut call_status;
    let from_method = "readBasisStream";
    let _string_highs = next_string();
    let string_version = next_string();
    let v1 = string_version == kHighsBasisFileV1;
    let v2 = string_version == kHighsBasisFileV2;
    let have_col_names = lp.col_names_.len() == lp.num_col_ as usize;
    let have_row_names = lp.row_names_.len() == lp.num_row_ as usize;
    if have_col_names && lp.col_hash_.size() == 0 {
        lp.col_hash_.form(&lp.col_names_);
    }
    if have_row_names && lp.row_hash_.size() == 0 {
        lp.row_hash_.form(&lp.row_names_);
    }
    let to_status = |int_status: HighsInt| {
        let status = HighsBasisStatus::from_int(int_status);
        debug_assert!(status.is_some());
        status.unwrap_or_default()
    };
    if v1 || v2 {
        if v1 {
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!("readBasisFile: Basis file format {} is deprecated\n", kHighsBasisFileV1),
            );
            return_status = HighsStatus::kWarning;
        }
        let mut keyword = next_string();
        if keyword == "None" {
            basis.valid = false;
            return return_status;
        }
        let basis_num_col = basis.col_status.len() as HighsInt;
        let basis_num_row = basis.row_status.len() as HighsInt;
        debug_assert!(keyword == "Valid");
        // Read in the columns section
        next_string();
        keyword = next_string();
        debug_assert!(keyword == "Columns");
        let num_col = int_of(&next_string());
        if num_col != basis_num_col {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!("readBasisFile: Basis file is for {num_col} columns, not {basis_num_col}\n"),
            );
            return HighsStatus::kError;
        }
        if v1 {
            for i_col in 0..num_col as usize {
                basis.col_status[i_col] = to_status(int_of(&next_string()));
            }
        } else {
            let mut i_col: HighsInt = 0;
            for i_x in 0..num_col {
                let name = next_string();
                let int_status = int_of(&next_string());
                if have_col_names {
                    call_status = get_index_from_name(
                        log_options,
                        from_method,
                        true,
                        &name,
                        &mut lp.col_hash_,
                        &mut i_col,
                        &lp.col_names_,
                    );
                    if call_status != HighsStatus::kOk {
                        return call_status;
                    }
                } else {
                    i_col = i_x;
                }
                basis.col_status[i_col as usize] = to_status(int_status);
            }
        }
        // Read in the rows section
        next_string();
        keyword = next_string();
        debug_assert!(keyword == "Rows");
        let num_row = int_of(&next_string());
        if num_row != basis_num_row {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!("readBasisFile: Basis file is for {num_row} rows, not {basis_num_row}\n"),
            );
            return HighsStatus::kError;
        }
        if v1 {
            for i_row in 0..num_row as usize {
                basis.row_status[i_row] = to_status(int_of(&next_string()));
            }
        } else {
            let mut i_row: HighsInt = 0;
            for i_x in 0..num_row {
                let name = next_string();
                let int_status = int_of(&next_string());
                if have_row_names {
                    call_status = get_index_from_name(
                        log_options,
                        from_method,
                        false,
                        &name,
                        &mut lp.row_hash_,
                        &mut i_row,
                        &lp.row_names_,
                    );
                    if call_status != HighsStatus::kOk {
                        return call_status;
                    }
                } else {
                    i_row = i_x;
                }
                basis.row_status[i_row as usize] = to_status(int_status);
            }
        }
    } else {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("readBasisFile: Cannot read basis file for HiGHS {string_version}\n"),
        );
        return_status = HighsStatus::kError;
    }
    return_status
}

pub fn report_presolve_reductions(
    log_options: &HighsLogOptions,
    presolve_status: HighsPresolveStatus,
    lp: &HighsLp,
    presolved_lp: &HighsLp,
) {
    use HighsPresolveStatus::*;
    let num_nz_from = lp.num_nz();
    let (rows, cols, nz, message) = match presolve_status {
        kNotPresolved | kInfeasible | kUnboundedOrInfeasible => return,
        kNotReduced => (lp.num_row_, lp.num_col_, num_nz_from, "- Not reduced"),
        kReduced | kTimeout => (
            presolved_lp.num_row_,
            presolved_lp.num_col_,
            presolved_lp.num_nz(),
            if presolve_status == kTimeout { "- Timeout" } else { "" },
        ),
        kReducedToEmpty => (0, 0, 0, "- Reduced to empty"),
        _ => {
            debug_assert!(matches!(presolve_status, kOutOfMemory | kException | kMatrixValueError));
            return;
        }
    };
    let sign = if nz > num_nz_from { '+' } else { '-' };
    highs_log_user(
        log_options,
        HighsLogType::kInfo,
        &format!(
            "Presolve reductions: rows {rows}(-{}); columns {cols}(-{}); nonzeros {nz}({sign}{}) {message}\n",
            lp.num_row_ - rows, lp.num_col_ - cols, (num_nz_from - nz).abs()
        ),
    );
}

pub fn is_less_infeasible_dse_candidate(log_options: &HighsLogOptions, lp: &HighsLp) -> bool {
    let mut max_col_num_en: HighsInt = -1;
    let max_allowed_col_num_en: HighsInt = 24;
    let max_assess_col_num_en: HighsInt = (9 as HighsInt).max(max_allowed_col_num_en);
    let max_average_col_num_en: HighsInt = 6;
    let mut col_length_k: Vec<HighsInt> = vec![0; (1 + max_assess_col_num_en) as usize];
    let mut li_dse_candidate = true;
    let start = &lp.a_matrix_.start_;
    for col in 0..lp.num_col_ as usize {
        // Check limit on number of entries in the column has not been breached
        let col_num_en = start[col + 1] - start[col];
        max_col_num_en = max_col_num_en.max(col_num_en);
        if col_num_en > max_assess_col_num_en {
            return false;
        }
        col_length_k[col_num_en as usize] += 1;
        for en in start[col] as usize..start[col + 1] as usize {
            // All nonzeros must be +1 or -1
            if lp.a_matrix_.value_[en].abs() != 1.0 {
                return false;
            }
        }
    }
    let mut average_col_num_en = start[lp.num_col_ as usize] as f64;
    average_col_num_en = average_col_num_en / lp.num_col_ as f64;
    li_dse_candidate = li_dse_candidate && average_col_num_en <= max_average_col_num_en as f64;
    highs_log_dev(
        log_options,
        HighsLogType::kInfo,
        &format!(
            "LP {} has all |entries|=1; max column count = {} (limit {}); average column count = {} (limit {}): LP {} a candidate for LiDSE\n",
            lp.model_name_,
            max_col_num_en,
            max_allowed_col_num_en,
            c_format_g(average_col_num_en, 2),
            max_average_col_num_en,
            if li_dse_candidate { "is" } else { "is not" }
        ),
    );
    li_dse_candidate
}

pub fn without_semi_variables(lp: &HighsLp, solution: &mut HighsSolution, mip_feasibility_tolerance: f64) -> HighsLp {
    use HighsVarType::*;
    let mut lp = lp.clone();
    let num_col = lp.num_col_ as usize;
    let is_semi = |kind| matches!(kind, kSemiContinuous | kSemiInteger);
    let num_semi = lp.integrality_[..num_col].iter().filter(|&&kind| is_semi(kind)).count() as HighsInt;
    debug_assert!(num_semi > 0);
    let matrix = &mut lp.a_matrix_;
    let start = &mut matrix.start_;
    let index = &mut matrix.index_;
    let value = &mut matrix.value_;
    // Make room for two linking rows at the end of each semi-variable column.
    let mut new_el = start[num_col] + 2 * num_semi;
    index.resize(new_el as usize, 0);
    value.resize(new_el as usize, 0.0);
    for col in (0..num_col).rev() {
        let end = start[col + 1];
        start[col + 1] = new_el;
        if is_semi(lp.integrality_[col]) {
            new_el -= 2;
        }
        for el in (start[col] as usize..end as usize).rev() {
            new_el -= 1;
            index[new_el as usize] = index[el];
            value[new_el as usize] = value[el];
        }
    }
    debug_assert_eq!(new_el, 0);
    let mut row = lp.num_row_;
    for col in 0..num_col {
        if is_semi(lp.integrality_[col]) {
            let end = start[col + 1] as usize;
            index[end - 2] = row;
            index[end - 1] = row + 1;
            value[end - 2..end].fill(1.0);
            row += 2;
        }
    }
    let new_num_nz = start[num_col] + 2 * num_semi;
    let have_col_names = lp.col_names_.len() == num_col;
    let have_row_names = lp.row_names_.len() == lp.num_row_ as usize;
    if solution.value_valid {
        debug_assert_eq!(solution.row_value.len(), lp.num_row_ as usize);
        debug_assert_eq!(solution.col_value.len(), num_col);
        solution.row_value.resize(row as usize, 0.0);
    }
    row = lp.num_row_;
    for col in 0..num_col {
        if !is_semi(lp.integrality_[col]) {
            continue;
        }
        let lower = lp.col_lower_[col];
        let upper = lp.col_upper_[col];
        lp.col_cost_.push(0.0);
        lp.col_lower_.push(0.0);
        lp.col_upper_.push(1.0);
        lp.row_lower_.push(0.0);
        lp.row_upper_.push(kHighsInf);
        let semi = (row - lp.num_row_) / 2;
        if have_col_names {
            lp.col_names_.push(format!("semi_binary_{semi}"));
        }
        if have_row_names {
            lp.row_names_.push(format!("semi_lb_{semi}"));
        }
        index.push(row);
        value.push(-lower);
        if solution.value_valid {
            let prev = solution.col_value[col];
            if prev <= mip_feasibility_tolerance {
                solution.col_value[col] = 0.0;
                solution.col_value.push(0.0);
            } else {
                solution.col_value[col] = cpp_max(lower, prev);
                solution.col_value.push(1.0);
            }
            let delta = solution.col_value[col] - prev;
            if delta != 0.0 {
                for el in start[col] as usize..start[col + 1] as usize {
                    solution.row_value[index[el] as usize] += delta * value[el];
                }
            }
            let binary = solution.col_value[lp.col_cost_.len() - 1];
            solution.row_value[row as usize] = solution.col_value[col] - lower * binary;
            solution.row_value[row as usize + 1] = solution.col_value[col] - upper * binary;
        }
        lp.row_lower_.push(-kHighsInf);
        lp.row_upper_.push(0.0);
        if have_row_names {
            lp.row_names_.push(format!("semi_ub_{semi}"));
        }
        index.push(row + 1);
        value.push(-upper);
        row += 2;
        start.push(index.len() as HighsInt);
        lp.integrality_.push(kInteger);
        lp.integrality_[col] = if lp.integrality_[col] == kSemiContinuous { kContinuous } else { kInteger };
        lp.col_lower_[col] = 0.0;
    }
    lp.num_col_ += num_semi;
    lp.num_row_ += 2 * num_semi;
    debug_assert_eq!(index.len() as HighsInt, new_num_nz);
    lp.set_matrix_dimensions();
    lp.mods_.clear();
    lp
}

pub fn remove_rows_of_count_one(log_options: &HighsLogOptions, lp: &mut HighsLp) {
    let a = &mut lp.a_matrix_;
    let original_num_nz = a.start_[lp.num_col_ as usize];
    let original_num_row = lp.num_row_;
    let (mut start, mut index, mut value) = (vec![], vec![], vec![]);
    highs_sparse_transpose(lp.num_row_, lp.num_col_, &a.start_, &a.index_, &a.value_, &mut start, &mut index, &mut value);
    let mut new_row = 0;
    let mut new_el = 0;
    for row in 0..lp.num_row_ as usize {
        let from = start[row] as usize;
        let to = start[row + 1] as usize;
        let lower = lp.row_lower_[row];
        let upper = lp.row_upper_[row];
        if to - from == 1 {
            let col = index[from] as usize;
            let coeff = value[from];
            debug_assert_ne!(coeff, 0.0);
            if coeff > 0.0 {
                if lower > -kHighsInf {
                    lp.col_lower_[col] = cpp_max(lower / coeff, lp.col_lower_[col]);
                }
                if upper < kHighsInf {
                    lp.col_upper_[col] = cpp_min(upper / coeff, lp.col_upper_[col]);
                }
            } else {
                if lower > -kHighsInf {
                    lp.col_upper_[col] = cpp_min(lower / coeff, lp.col_upper_[col]);
                }
                if upper < kHighsInf {
                    lp.col_lower_[col] = cpp_max(upper / coeff, lp.col_lower_[col]);
                }
            }
            continue;
        }
        lp.row_lower_[new_row] = lower;
        lp.row_upper_[new_row] = upper;
        if !lp.row_names_.is_empty() {
            lp.row_names_[new_row] = lp.row_names_[row].clone();
        }
        start[new_row] = new_el as HighsInt;
        index.copy_within(from..to, new_el);
        value.copy_within(from..to, new_el);
        new_el += to - from;
        new_row += 1;
    }
    start[new_row] = new_el as HighsInt;
    lp.num_row_ = new_row as HighsInt;
    lp.row_lower_.truncate(new_row);
    lp.row_upper_.truncate(new_row);
    lp.row_names_.truncate(new_row);
    a.start_[0] = 0;
    highs_sparse_transpose(lp.num_col_, lp.num_row_, &start, &index, &value, &mut a.start_, &mut a.index_, &mut a.value_);
    let removed = original_num_row - lp.num_row_;
    debug_assert_eq!(original_num_nz - new_el as HighsInt, removed);
    highs_log_user(log_options, HighsLogType::kWarning, &format!("Removed {removed} rows of count 1\n"));
}

/// Get subvectors from data0, data1, data2 and matrix, whose storage is
/// compatible with the vectors to be extracted. An empty output slice is
/// the C++ nullptr: that data is not extracted
pub fn get_sub_vectors(
    index_collection: &HighsIndexCollection,
    data_dim: HighsInt,
    data0: &[f64],
    data1: &[f64],
    data2: &[f64],
    matrix: &HighsSparseMatrix,
    num_sub_vector: &mut HighsInt,
    sub_vector_data0: &mut [f64],
    sub_vector_data1: &mut [f64],
    sub_vector_data2: &mut [f64],
    sub_matrix_num_nz: &mut HighsInt,
    sub_matrix_start: &mut [HighsInt],
    sub_matrix_index: &mut [HighsInt],
    sub_matrix_value: &mut [f64],
) {
    debug_assert!(!data0.is_empty() || sub_vector_data0.is_empty());
    debug_assert!(ok(index_collection));
    let (mut from_k, mut to_k) = (0, 0);
    limits(index_collection, &mut from_k, &mut to_k);
    debug_assert!(0 <= from_k && to_k < data_dim);
    let (mut out_from, mut out_to, mut in_from, mut in_to, mut current) = (0, 0, 0, -1, 0);
    *num_sub_vector = 0;
    *sub_matrix_num_nz = 0;
    for _ in from_k..=to_k {
        update_out_in_index(index_collection, &mut out_from, &mut out_to, &mut in_from, &mut in_to, &mut current);
        debug_assert!(out_to < data_dim && in_to < data_dim);
        let first = matrix.start_[out_from as usize];
        for i in out_from..=out_to {
            let j = *num_sub_vector as usize;
            if !sub_vector_data0.is_empty() { sub_vector_data0[j] = data0[i as usize]; }
            if !sub_vector_data1.is_empty() { sub_vector_data1[j] = data1[i as usize]; }
            if !sub_vector_data2.is_empty() { sub_vector_data2[j] = data2[i as usize]; }
            if !sub_matrix_start.is_empty() {
                sub_matrix_start[j] = *sub_matrix_num_nz + matrix.start_[i as usize] - first;
            }
            *num_sub_vector += 1;
        }
        for el in first..matrix.start_[(out_to + 1) as usize] {
            let j = *sub_matrix_num_nz as usize;
            if !sub_matrix_index.is_empty() { sub_matrix_index[j] = matrix.index_[el as usize]; }
            if !sub_matrix_value.is_empty() { sub_matrix_value[j] = matrix.value_[el as usize]; }
            *sub_matrix_num_nz += 1;
        }
        if out_to == data_dim - 1 || in_to == data_dim - 1 { break; }
    }
}

pub fn get_sub_vectors_transpose(
    index_collection: &HighsIndexCollection,
    data_dim: HighsInt,
    data0: &[f64],
    data1: &[f64],
    data2: &[f64],
    matrix: &HighsSparseMatrix,
    num_sub_vector: &mut HighsInt,
    sub_vector_data0: &mut [f64],
    sub_vector_data1: &mut [f64],
    sub_vector_data2: &mut [f64],
    sub_matrix_num_nz: &mut HighsInt,
    sub_matrix_start: &mut [HighsInt],
    sub_matrix_index: &mut [HighsInt],
    sub_matrix_value: &mut [f64],
) {
    debug_assert!(!data0.is_empty() || sub_vector_data0.is_empty());
    debug_assert!(ok(index_collection));
    let (mut from_k, mut to_k) = (0, 0);
    limits(index_collection, &mut from_k, &mut to_k);
    debug_assert!(0 <= from_k && to_k < data_dim);
    // Map each selected vector to its position in the transposed result.
    let mut new_index = vec![-1; data_dim as usize];
    *num_sub_vector = 0;
    *sub_matrix_num_nz = 0;
    if !index_collection.is_mask_ {
        let (mut in_from, mut in_to, mut out_from, mut out_to, mut current) = (0, 0, 0, -1, 0);
        for _ in from_k..=to_k {
            update_out_in_index(index_collection, &mut in_from, &mut in_to, &mut out_from, &mut out_to, &mut current);
            for i in in_from..=in_to {
                new_index[i as usize] = *num_sub_vector;
                *num_sub_vector += 1;
            }
            if out_to >= data_dim - 1 { break; }
        }
    } else {
        for i in 0..data_dim as usize {
            if index_collection.mask_[i] != 0 {
                new_index[i] = *num_sub_vector;
                *num_sub_vector += 1;
            }
        }
    }
    if *num_sub_vector == 0 { return; }
    for (i, &j) in new_index.iter().enumerate() {
        if j < 0 { continue; }
        debug_assert!(j < *num_sub_vector);
        if !sub_vector_data0.is_empty() { sub_vector_data0[j as usize] = data0[i]; }
        if !sub_vector_data1.is_empty() { sub_vector_data1[j as usize] = data1[i]; }
        if !sub_vector_data2.is_empty() { sub_vector_data2[j as usize] = data2[i]; }
    }
    let mut length = vec![0; *num_sub_vector as usize];
    for pair in matrix.start_.windows(2) {
        for el in pair[0]..pair[1] {
            let j = new_index[matrix.index_[el as usize] as usize];
            if j >= 0 { length[j as usize] += 1; }
        }
    }
    if sub_matrix_start.is_empty() {
        *sub_matrix_num_nz = length.iter().sum();
        return;
    }
    // Reuse the lengths as insertion positions for the second pass.
    for (i, next) in length.iter_mut().enumerate() {
        sub_matrix_start[i] = *sub_matrix_num_nz;
        *sub_matrix_num_nz += *next;
        *next = sub_matrix_start[i];
    }
    if sub_matrix_index.is_empty() && sub_matrix_value.is_empty() { return; }
    for (vector, pair) in matrix.start_.windows(2).enumerate() {
        for el in pair[0]..pair[1] {
            let j = new_index[matrix.index_[el as usize] as usize];
            if j < 0 { continue; }
            let next = &mut length[j as usize];
            if !sub_matrix_index.is_empty() { sub_matrix_index[*next as usize] = vector as HighsInt; }
            if !sub_matrix_value.is_empty() { sub_matrix_value[*next as usize] = matrix.value_[el as usize]; }
            *next += 1;
        }
    }
}

/// The two C++ overloads of `highsVarTypeToString` (HighsVarType and
/// HighsInt) take one generic argument
pub trait HighsVarTypeArg {
    fn var_type_as_highs_int(self) -> HighsInt;
}

impl HighsVarTypeArg for HighsVarType {
    fn var_type_as_highs_int(self) -> HighsInt {
        self as HighsInt
    }
}

impl HighsVarTypeArg for HighsInt {
    fn var_type_as_highs_int(self) -> HighsInt {
        self
    }
}

/// `highsVarTypeToString`: the HighsInt overload returns "unknown" outside
/// kContinuous..=kImplicitInteger, as the enum overload does for an
/// unknown value
pub fn highs_var_type_to_string(type_: impl HighsVarTypeArg) -> String {
    match type_.var_type_as_highs_int() {
        0 => "continuous",
        1 => "integer",
        2 => "semi continuous",
        3 => "semi integer",
        4 => "implicit integer",
        _ => "unknown",
    }
    .to_string()
}

pub fn initialise_user_scale_data(options: &HighsOptions, user_scale_data: &mut HighsUserScaleData) {
    user_scale_data.initialise(
        options.user_objective_scale,
        options.user_bound_scale,
        options.infinite_cost,
        options.infinite_bound,
        options.small_matrix_value,
        options.large_matrix_value,
    );
}

impl HighsUserScaleData {
    pub fn initialise(
        &mut self,
        user_objective_scale_: HighsInt,
        user_bound_scale_: HighsInt,
        infinite_cost_: f64,
        infinite_bound_: f64,
        small_matrix_value_: f64,
        large_matrix_value_: f64,
    ) {
        self.user_objective_scale = user_objective_scale_;
        self.user_bound_scale = user_bound_scale_;
        self.infinite_cost = infinite_cost_;
        self.infinite_bound = infinite_bound_;
        self.small_matrix_value = small_matrix_value_;
        self.large_matrix_value = large_matrix_value_;
        self.num_infinite_costs = 0;
        self.num_infinite_hessian_values = 0;
        self.num_infinite_col_bounds = 0;
        self.num_infinite_row_bounds = 0;
        self.num_small_matrix_values = 0;
        self.num_large_matrix_values = 0;
        self.suggested_user_objective_scale = 0;
        self.suggested_user_bound_scale = 0;
        self.applied = false;
    }

    pub fn scale_error(&self, message: &mut String) -> bool {
        if self.num_infinite_costs
            + self.num_infinite_hessian_values
            + self.num_infinite_col_bounds
            + self.num_infinite_row_bounds
            + self.num_large_matrix_values
            == 0
        {
            return false;
        }
        debug_assert!(self.user_objective_scale != 0 || self.user_bound_scale != 0);
        let mut ss = String::from("User scaling of");
        if self.user_objective_scale != 0 {
            ss += &format!(" 2**({}) for costs", self.user_objective_scale);
        }
        if self.user_bound_scale != 0 {
            if self.user_objective_scale != 0 {
                ss += " and";
            }
            ss += &format!(" 2**({}) for bounds", self.user_bound_scale);
        }
        ss += " yields";
        if self.num_infinite_costs != 0 {
            ss += &format!(" {} infinite cost", self.num_infinite_costs);
            if self.num_infinite_costs > 1 {
                ss += "s";
            }
        }
        if self.num_infinite_hessian_values != 0 {
            if self.num_infinite_costs != 0 {
                if self.num_infinite_col_bounds != 0 || self.num_infinite_row_bounds != 0 {
                    ss += ",";
                } else {
                    ss += " and";
                }
            }
            ss += &format!(" {} infinite Hessian values", self.num_infinite_hessian_values);
            if self.num_infinite_hessian_values > 1 {
                ss += "s";
            }
        }
        if self.num_infinite_col_bounds != 0 {
            if self.num_infinite_costs != 0 || self.num_infinite_hessian_values != 0 {
                if self.num_infinite_row_bounds != 0 {
                    ss += ",";
                } else {
                    ss += " and";
                }
            }
            ss += &format!(" {} infinite column bound", self.num_infinite_col_bounds);
            if self.num_infinite_col_bounds > 1 {
                ss += "s";
            }
        }
        if self.num_infinite_row_bounds != 0 {
            if self.num_infinite_costs != 0 || self.num_infinite_hessian_values != 0 || self.num_infinite_col_bounds != 0 {
                ss += " and";
            }
            ss += &format!(" {} infinite row bound", self.num_infinite_row_bounds);
            if self.num_infinite_row_bounds > 1 {
                ss += "s";
            }
        }
        if self.num_large_matrix_values != 0 {
            if self.num_infinite_costs
                + self.num_infinite_hessian_values
                + self.num_infinite_col_bounds
                + self.num_infinite_row_bounds
                > 0
            {
                ss += ", and";
            }
            ss += &format!(" {} large matrix value", self.num_large_matrix_values);
            if self.num_large_matrix_values > 1 {
                ss += "s";
            }
        }
        ss += "\n";
        *message = ss;
        true
    }

    pub fn scale_warning(&self, message: &mut String) -> bool {
        if self.num_small_matrix_values == 0 {
            return false;
        }
        debug_assert!(self.user_bound_scale != 0);
        let mut ss = format!(
            "User scaling of 2**({}) for bounds yields {} small matrix value",
            self.user_bound_scale, self.num_small_matrix_values
        );
        if self.num_small_matrix_values > 1 {
            ss += "s";
        }
        ss += "\n";
        *message = ss;
        true
    }
}
