//! Port of `highs/simplex/HSimplex.cpp`, `highs/simplex/HSimplex.h`.
//!
//! `SimplexBasis::clear` and `setup` are in `simplex_struct.rs`.

use crate::io::highs_io::{c_format_g, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsScale};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::h_ekk::{f64_max, f64_min};
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_struct::{HighsSimplexInfo, SimplexBasis};
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::highs_is_infinity;

pub fn append_nonbasic_cols_to_highs_basis(lp: &HighsLp, highs_basis: &mut HighsBasis, x_num_new_col: HighsInt) {
    debug_assert!(highs_basis.valid);
    if !highs_basis.valid {
        print!("\n!!Appending columns to invalid basis!!\n\n");
    }
    if x_num_new_col == 0 {
        return;
    }
    let new_num_col = lp.num_col_ + x_num_new_col;
    highs_basis.col_status.resize(new_num_col as usize, HighsBasisStatus::kLower);
    for i_col in lp.num_col_ as usize..new_num_col as usize {
        highs_basis.col_status[i_col] = if !highs_is_infinity(-lp.col_lower_[i_col]) {
            HighsBasisStatus::kLower
        } else if !highs_is_infinity(lp.col_upper_[i_col]) {
            HighsBasisStatus::kUpper
        } else {
            HighsBasisStatus::kZero
        };
    }
}

pub fn append_nonbasic_cols_to_basis(lp: &HighsLp, basis: &mut SimplexBasis, x_num_new_col: HighsInt) {
    if x_num_new_col == 0 {
        return;
    }
    let num_col = lp.num_col_ as usize;
    let new_num_col = num_col + x_num_new_col as usize;
    let new_num_tot = new_num_col + lp.num_row_ as usize;
    basis.nonbasicFlag_.resize(new_num_tot, 0);
    basis.nonbasicMove_.resize(new_num_tot, 0);
    for i_row in (0..lp.num_row_ as usize).rev() {
        let i_col = basis.basicIndex_[i_row];
        if i_col >= lp.num_col_ {
            basis.basicIndex_[i_row] += x_num_new_col;
        }
        basis.nonbasicFlag_[new_num_col + i_row] = basis.nonbasicFlag_[num_col + i_row];
        basis.nonbasicMove_[new_num_col + i_row] = basis.nonbasicMove_[num_col + i_row];
    }
    for i_col in num_col..new_num_col {
        basis.nonbasicFlag_[i_col] = kNonbasicFlagTrue;
        let lower = lp.col_lower_[i_col];
        let upper = lp.col_upper_[i_col];
        let mv = if lower == upper {
            kNonbasicMoveZe
        } else if !highs_is_infinity(-lower) {
            if !highs_is_infinity(upper) {
                if lower.abs() < upper.abs() {
                    kNonbasicMoveUp
                } else {
                    kNonbasicMoveDn
                }
            } else {
                kNonbasicMoveUp
            }
        } else if !highs_is_infinity(upper) {
            kNonbasicMoveDn
        } else {
            kNonbasicMoveZe
        };
        debug_assert!(mv != kIllegalMoveValue);
        basis.nonbasicMove_[i_col] = mv;
    }
}

pub fn append_basic_rows_to_highs_basis(lp: &HighsLp, highs_basis: &mut HighsBasis, x_num_new_row: HighsInt) {
    debug_assert!(highs_basis.valid);
    if !highs_basis.valid {
        print!("\n!!Appending rows to invalid basis!!\n\n");
    }
    if x_num_new_row == 0 {
        return;
    }
    let new_num_row = (lp.num_row_ + x_num_new_row) as usize;
    highs_basis.row_status.resize(new_num_row, HighsBasisStatus::kBasic);
    for i_row in lp.num_row_ as usize..new_num_row {
        highs_basis.row_status[i_row] = HighsBasisStatus::kBasic;
    }
}

pub fn append_basic_rows_to_basis(lp: &HighsLp, basis: &mut SimplexBasis, x_num_new_row: HighsInt) {
    if x_num_new_row == 0 {
        return;
    }
    let num_col = lp.num_col_ as usize;
    let new_num_row = (lp.num_row_ + x_num_new_row) as usize;
    let new_num_tot = num_col + new_num_row;
    basis.nonbasicFlag_.resize(new_num_tot, 0);
    basis.nonbasicMove_.resize(new_num_tot, 0);
    basis.basicIndex_.resize(new_num_row, 0);
    for i_row in lp.num_row_ as usize..new_num_row {
        basis.nonbasicFlag_[num_col + i_row] = kNonbasicFlagFalse;
        basis.nonbasicMove_[num_col + i_row] = 0;
        basis.basicIndex_[i_row] = (num_col + i_row) as HighsInt;
    }
}

pub fn get_unscaled_infeasibilities(
    options: &HighsOptions,
    scale: &HighsScale,
    basis: &SimplexBasis,
    info: &HighsSimplexInfo,
    highs_info: &mut HighsInfo,
) {
    let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
    let dual_feasibility_tolerance = options.dual_feasibility_tolerance;
    let mut num_primal_infeasibilities: HighsInt = 0;
    let mut max_primal_infeasibility = 0.0;
    let mut sum_primal_infeasibilities = 0.0;
    let mut num_dual_infeasibilities: HighsInt = 0;
    let mut max_dual_infeasibility = 0.0;
    let mut sum_dual_infeasibilities = 0.0;
    let mut scale_mu;
    debug_assert!(scale.col.len() as HighsInt == scale.num_col);
    debug_assert!(scale.row.len() as HighsInt == scale.num_row);
    let num_col = scale.num_col as usize;
    for i_var in 0..(scale.num_col + scale.num_row) as usize {
        if basis.nonbasicFlag_[i_var] == kNonbasicFlagFalse {
            continue;
        }
        if info.workLower_[i_var] == info.workUpper_[i_var] {
            continue;
        }
        if i_var < num_col {
            scale_mu = 1.0 / (scale.col[i_var] / scale.cost);
        } else {
            scale_mu = scale.row[i_var - num_col] * scale.cost;
        }
        let dual = info.workDual_[i_var];
        let lower = info.workLower_[i_var];
        let upper = info.workUpper_[i_var];
        let unscaled_dual = dual * scale_mu;
        let dual_infeasibility = if highs_is_infinity(-lower) && highs_is_infinity(upper) {
            unscaled_dual.abs()
        } else {
            -(basis.nonbasicMove_[i_var] as f64) * unscaled_dual
        };
        if dual_infeasibility > 0.0 {
            if dual_infeasibility >= dual_feasibility_tolerance {
                num_dual_infeasibilities += 1;
            }
            max_dual_infeasibility = f64_max(dual_infeasibility, max_dual_infeasibility);
            sum_dual_infeasibilities += dual_infeasibility;
        }
    }
    for ix in 0..scale.num_row as usize {
        let i_var = basis.basicIndex_[ix] as usize;
        if i_var < num_col {
            scale_mu = scale.col[i_var];
        } else {
            scale_mu = 1.0 / scale.row[i_var - num_col];
        }
        let unscaled_lower = info.baseLower_[ix] * scale_mu;
        let unscaled_value = info.baseValue_[ix] * scale_mu;
        let unscaled_upper = info.baseUpper_[ix] * scale_mu;
        let mut primal_infeasibility = 0.0;
        if unscaled_value < unscaled_lower - primal_feasibility_tolerance {
            primal_infeasibility = unscaled_lower - unscaled_value;
        } else if unscaled_value > unscaled_upper + primal_feasibility_tolerance {
            primal_infeasibility = unscaled_value - unscaled_upper;
        }
        if primal_infeasibility > 0.0 {
            num_primal_infeasibilities += 1;
            max_primal_infeasibility = f64_max(primal_infeasibility, max_primal_infeasibility);
            sum_primal_infeasibilities += primal_infeasibility;
        }
    }
    highs_info.num_primal_infeasibilities = num_primal_infeasibilities;
    highs_info.max_primal_infeasibility = max_primal_infeasibility;
    highs_info.sum_primal_infeasibilities = sum_primal_infeasibilities;
    highs_info.num_dual_infeasibilities = num_dual_infeasibilities;
    highs_info.max_dual_infeasibility = max_dual_infeasibility;
    highs_info.sum_dual_infeasibilities = sum_dual_infeasibilities;
    set_solution_status(highs_info);
}

pub fn set_solution_status(highs_info: &mut HighsInfo) {
    highs_info.primal_solution_status = if highs_info.num_primal_infeasibilities < 0 {
        kSolutionStatusNone
    } else if highs_info.num_primal_infeasibilities == 0 {
        kSolutionStatusFeasible
    } else {
        kSolutionStatusInfeasible
    };
    highs_info.dual_solution_status = if highs_info.num_dual_infeasibilities < 0 {
        kSolutionStatusNone
    } else if highs_info.num_dual_infeasibilities == 0 {
        kSolutionStatusFeasible
    } else {
        kSolutionStatusInfeasible
    };
}

pub fn scale_simplex_cost(options: &HighsOptions, lp: &mut HighsLp, cost_scale: &mut f64) {
    let max_allowed_cost_scale = 2.0f64.powf(options.allowed_cost_scale_factor as f64);
    let mut max_nonzero_cost = 0.0;
    for i_col in 0..lp.num_col_ as usize {
        if lp.col_cost_[i_col] != 0.0 {
            max_nonzero_cost = f64_max(lp.col_cost_[i_col].abs(), max_nonzero_cost);
        }
    }
    *cost_scale = 1.0;
    let ln2 = 2.0f64.ln();
    if max_nonzero_cost > 0.0 && (max_nonzero_cost < (1.0 / 16.0) || max_nonzero_cost > 16.0) {
        *cost_scale = max_nonzero_cost;
        *cost_scale = 2.0f64.powf((cost_scale.ln() / ln2 + 0.5).floor());
        *cost_scale = f64_min(*cost_scale, max_allowed_cost_scale);
    }
    if *cost_scale == 1.0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!("LP cost vector not scaled down: max cost is {}\n", c_format_g(max_nonzero_cost, 6)),
        );
        return;
    }
    for i_col in 0..lp.num_col_ as usize {
        lp.col_cost_[i_col] /= *cost_scale;
    }
    max_nonzero_cost /= *cost_scale;
    highs_log_user(
        &options.log_options,
        HighsLogType::kInfo,
        &format!(
            "LP cost vector scaled down by {}: max cost is {}\n",
            c_format_g(*cost_scale, 6),
            c_format_g(max_nonzero_cost, 6)
        ),
    );
}

pub fn unscale_simplex_cost(lp: &mut HighsLp, cost_scale: f64) {
    for i_col in 0..lp.num_col_ as usize {
        lp.col_cost_[i_col] *= cost_scale;
    }
}

pub fn is_simplex_basis_right_size(lp: &HighsLp, basis: &SimplexBasis) -> bool {
    let num_tot = lp.num_col_ + lp.num_row_;
    let mut right_size = basis.nonbasicFlag_.len() as HighsInt == num_tot;
    right_size = basis.nonbasicMove_.len() as HighsInt == num_tot && right_size;
    right_size = basis.basicIndex_.len() as HighsInt == lp.num_row_ && right_size;
    right_size
}
