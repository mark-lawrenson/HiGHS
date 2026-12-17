//! Port of `highs/presolve/HPresolveUtils.cpp`, `highs/presolve/HPresolveUtils.h`.
use crate::lp_data::h_const::kHighsInf;

pub enum SingletonRowResult {
    kRedundant,
    kPrimalInfeasible,
    kBoundsTightened {
        lb: f64,
        ub: f64,
        lower_tightened: bool,
        upper_tightened: bool,
    },
}

pub fn compute_singleton_row_bounds(
    val: f64,
    row_lower: f64,
    row_upper: f64,
    col_lower: f64,
    col_upper: f64,
    primal_feastol: f64,
    is_integral: bool,
) -> SingletonRowResult {
    use SingletonRowResult::*;
    let (min_col, max_col) = if val > 0.0 {
        (col_lower, col_upper)
    } else {
        (col_upper, col_lower)
    };
    if max_col * val <= row_upper + primal_feastol && min_col * val >= row_lower - primal_feastol {
        return kRedundant;
    }
    let (mut lb, mut ub) = (-kHighsInf, kHighsInf);
    if val > 0.0 {
        if row_upper != kHighsInf {
            ub = row_upper / val;
        }
        if row_lower != -kHighsInf {
            lb = row_lower / val;
        }
    } else {
        if row_upper != kHighsInf {
            lb = row_upper / val;
        }
        if row_lower != -kHighsInf {
            ub = row_lower / val;
        }
    }
    let bound_tol = (primal_feastol / val.abs().max(1.0)).max(f64::EPSILON);
    let mut lower_tightened = lb > col_lower + bound_tol;
    let mut upper_tightened = ub < col_upper - bound_tol;
    if !lower_tightened {
        lb = col_lower;
    } else if is_integral {
        lb = (lb - bound_tol).ceil();
    }
    if !upper_tightened {
        ub = col_upper;
    } else if is_integral {
        ub = (ub + bound_tol).floor();
    }
    if ub < lb - primal_feastol {
        return kPrimalInfeasible;
    }
    // Only snap crossed bounds. Snapping a positive gap moves other rows (#3768).
    if ub < lb {
        if lower_tightened && upper_tightened {
            ub = 0.5 * (ub + lb);
            lb = ub;
            lower_tightened = lb > col_lower;
            upper_tightened = ub < col_upper;
        } else if lower_tightened {
            lb = ub;
            lower_tightened = lb > col_lower;
        } else {
            ub = lb;
            upper_tightened = ub < col_upper;
        }
    }
    kBoundsTightened {
        lb,
        ub,
        lower_tightened,
        upper_tightened,
    }
}
