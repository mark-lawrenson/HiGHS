//! Port of `highs/util/HighsSolverSelect.cpp`, `highs/util/HighsSolverSelect.h`.
//!
//! Choose an LP algorithm (simplex / IPX / HiPO) from cheap structural
//! features of the (presolved) model. See the C++ header for how the fitted
//! models in `highs_solver_select_models` are regenerated, and for the effect
//! of the options solver_select_strategy and solver_select_require_basis.

use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_solver_select_models::{HighsSolverSelectModel, kS1Model, kS2Model};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum HighsSolverSelect {
    kDualSimplex,
    kIpx,
    kHipo,
}

/// Only strategies 0, 1 and 2 are documented for users. The rest are for
/// development, but can still be set
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SolverSelectStrategy {
    kSimplexOnly = 0,
    kColsRowsNnz = 1,
    kRankedFeatures = 2,
    kHeuristic = 3,
    // Always choose one solver, to compare them
    kDualSimplex = 4,
    kIpx = 5,
    kHipo = 6,
    // Dual simplex below the fitted models' min_num_nz, otherwise always
    // one IPM solver
    kIpxIfLarge = 7,
    kHipoIfLarge = 8,
}

impl SolverSelectStrategy {
    /// `static_cast<SolverSelectStrategy>(strategy)`. The option's range is
    /// 0..=8, so another value is a bug.
    pub fn from_highs_int(strategy: HighsInt) -> SolverSelectStrategy {
        use SolverSelectStrategy::*;
        match strategy {
            0 => kSimplexOnly,
            1 => kColsRowsNnz,
            2 => kRankedFeatures,
            3 => kHeuristic,
            4 => kDualSimplex,
            5 => kIpx,
            6 => kHipo,
            7 => kIpxIfLarge,
            8 => kHipoIfLarge,
            _ => panic!("SolverSelectStrategy {strategy} out of range"),
        }
    }
}

/// Whether LPs go through solver selection with this strategy
#[inline]
pub fn use_solver_selection(strategy: HighsInt) -> bool {
    strategy > SolverSelectStrategy::kSimplexOnly as HighsInt
}

/// Whether solver selection with this strategy may choose IPM. Presolve
/// must then allow for dual postsolve
#[inline]
pub fn solver_selection_may_choose_ipm(strategy: HighsInt) -> bool {
    use_solver_selection(strategy) && strategy != SolverSelectStrategy::kDualSimplex as HighsInt
}

/// All features are doubles, since that's how the fitted models read them
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HighsLpFeatures {
    // --- Raw size ---
    pub num_row: f64,
    pub num_col: f64,
    pub num_nz: f64,
    /// Set only by offline feature extraction
    pub num_integer_col: f64,

    // --- How constrained is the problem? (barrier likes an interior) ---
    pub relative_num_equalities: f64,
    pub relative_num_inequalities: f64,
    pub relative_num_ranged_rows: f64,
    pub relative_num_free_rows: f64,
    pub relative_num_cols_without_upper: f64,
    pub relative_num_cols_without_lower: f64,
    pub relative_num_free_cols: f64,
    pub relative_num_boxed_cols: f64,
    pub relative_num_singly_bounded_cols: f64,
    pub relative_num_fixed_cols: f64,

    // --- How degenerate is the problem? (simplex can get stuck) ---
    pub relative_num_almost_identical_nonzeros: f64,
    pub relative_num_identical_obj_values: f64,
    pub relative_num_identical_rhs_values: f64,

    // --- How stable is the problem? (conditioning) ---
    pub relative_max_matrix_coefficient: f64,
    pub relative_max_obj_coefficient: f64,
    pub relative_max_rhs_value: f64,
    pub max_abs_matrix_coefficient: f64,
    pub min_abs_matrix_coefficient: f64,
    pub max_abs_obj_coefficient: f64,
    pub min_abs_obj_coefficient: f64,
    pub max_abs_rhs_value: f64,
    pub min_abs_rhs_value: f64,

    // --- How dense is the problem? (simplex thrives on sparsity) ---
    pub matrix_nonzero_density: f64,
    pub avg_nonzeros_per_col: f64,
    pub avg_nonzeros_per_row: f64,
    pub relative_num_dense_rows: f64,
    pub max_nonzeros_in_row: f64,
    pub max_nonzeros_in_col: f64,
}

// Tolerance for coefficients being "almost identical": see
// relative_number_of_almost_identical
const kAlmostIdenticalTol: f64 = 1e-9;
// A row is "dense" when its nonzero count exceeds this multiple of the
// mean row length, and is also at least kDenseRowMinCount long
const kDenseRowFactor: f64 = 10.0;
const kDenseRowMinCount: f64 = 10.0;

/// Fraction of `values` that lie in a cluster of size >= 2, where
/// neighbouring sorted values join a cluster when they differ by at most
/// tol * max(1, |value|). `values` is sorted in place.
fn relative_number_of_almost_identical(values: &mut [f64], tol: f64) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    // std::sort in the C++: the result depends only on the sorted values, not
    // on the order of equal ones, so any sort gives it
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut num_in_cluster: usize = 0;
    let mut run: usize = 1;
    for i in 1..=n {
        let close = i < n && (values[i] - values[i - 1]) <= tol * f64::max(1.0, values[i].abs());
        if close {
            run += 1;
        } else {
            if run >= 2 {
                num_in_cluster += run;
            }
            run = 1;
        }
    }
    num_in_cluster as f64 / n as f64
}

fn safe_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator <= 0.0 {
        return 0.0;
    }
    numerator / denominator
}

pub fn compute_lp_features(lp: &HighsLp) -> HighsLpFeatures {
    let mut f = HighsLpFeatures::default();
    let num_col = lp.num_col_;
    let num_row = lp.num_row_;
    let matrix = &lp.a_matrix_;
    let num_nz = matrix.num_nz();

    f.num_row = num_row as f64;
    f.num_col = num_col as f64;
    f.num_nz = num_nz as f64;

    let d_num_col = num_col as f64;
    let d_num_row = num_row as f64;
    let d_num_nz = num_nz as f64;

    // Column bounds and objective coefficients.
    let mut num_cols_without_upper: HighsInt = 0;
    let mut num_cols_without_lower: HighsInt = 0;
    let mut num_free_cols: HighsInt = 0;
    let mut num_boxed_cols: HighsInt = 0;
    let mut num_singly_bounded_cols: HighsInt = 0;
    let mut num_fixed_cols: HighsInt = 0;

    let mut max_abs_obj = 0.0_f64;
    let mut min_abs_obj = kHighsInf;
    let mut obj_values: Vec<f64> = Vec::with_capacity(num_col.max(0) as usize);

    for i_col in 0..num_col as usize {
        let has_lower = lp.col_lower_[i_col] > -kHighsInf;
        let has_upper = lp.col_upper_[i_col] < kHighsInf;
        if !has_upper {
            num_cols_without_upper += 1;
        }
        if !has_lower {
            num_cols_without_lower += 1;
        }
        if !has_lower && !has_upper {
            num_free_cols += 1;
        } else if has_lower && has_upper {
            if lp.col_lower_[i_col] == lp.col_upper_[i_col] {
                num_fixed_cols += 1;
            } else {
                num_boxed_cols += 1;
            }
        } else {
            num_singly_bounded_cols += 1;
        }

        let cost = lp.col_cost_[i_col];
        obj_values.push(cost);
        let abs_cost = cost.abs();
        if abs_cost > 0.0 {
            max_abs_obj = cpp_max(max_abs_obj, abs_cost);
            min_abs_obj = cpp_min(min_abs_obj, abs_cost);
        }
    }
    if min_abs_obj == kHighsInf {
        min_abs_obj = 0.0;
    }

    // Row activity bounds ("right-hand sides").
    let mut num_equalities: HighsInt = 0;
    let mut num_inequalities: HighsInt = 0;
    let mut num_ranged_rows: HighsInt = 0;
    let mut num_free_rows: HighsInt = 0;

    let mut max_abs_rhs = 0.0_f64;
    let mut min_abs_rhs = kHighsInf;
    // one representative per row
    let mut rhs_values: Vec<f64> = Vec::with_capacity(num_row.max(0) as usize);

    for i_row in 0..num_row as usize {
        let lower = lp.row_lower_[i_row];
        let upper = lp.row_upper_[i_row];
        let has_lower = lower > -kHighsInf;
        let has_upper = upper < kHighsInf;
        if !has_lower && !has_upper {
            num_free_rows += 1;
        } else if has_lower && has_upper {
            if lower == upper {
                num_equalities += 1;
            } else {
                num_ranged_rows += 1;
            }
        } else {
            num_inequalities += 1;
        }

        // Representative rhs: finite upper if present, else finite lower.
        if has_upper {
            rhs_values.push(upper);
        } else if has_lower {
            rhs_values.push(lower);
        }

        for k in 0..2 {
            let bound = if k == 0 { lower } else { upper };
            let abs_bound = bound.abs();
            if abs_bound > 0.0 && abs_bound < kHighsInf {
                max_abs_rhs = cpp_max(max_abs_rhs, abs_bound);
                min_abs_rhs = cpp_min(min_abs_rhs, abs_bound);
            }
        }
    }
    if min_abs_rhs == kHighsInf {
        min_abs_rhs = 0.0;
    }

    // Single pass over the constraint matrix: per-row / per-column nonzero
    // counts and coefficient magnitude statistics.
    let mut row_count: Vec<HighsInt> = vec![0; num_row.max(0) as usize];
    let mut col_count: Vec<HighsInt> = vec![0; num_col.max(0) as usize];
    let mut max_abs_matrix = 0.0_f64;
    let mut min_abs_matrix = kHighsInf;
    let mut abs_matrix_values: Vec<f64> = Vec::with_capacity(num_nz.max(0) as usize);

    let colwise = matrix.is_colwise();
    let num_major = if colwise { num_col } else { num_row };
    let have_matrix = num_nz > 0 && matrix.start_.len() as HighsInt >= num_major + 1;
    if have_matrix {
        for major in 0..num_major as usize {
            let from = matrix.start_[major];
            let to = matrix.start_[major + 1];
            if colwise {
                col_count[major] = to - from;
            } else {
                row_count[major] = to - from;
            }
            for el in from as usize..to as usize {
                let minor = matrix.index_[el] as usize;
                if colwise {
                    row_count[minor] += 1;
                } else {
                    col_count[minor] += 1;
                }
                let abs_value = matrix.value_[el].abs();
                abs_matrix_values.push(abs_value);
                if abs_value > 0.0 {
                    max_abs_matrix = cpp_max(max_abs_matrix, abs_value);
                    min_abs_matrix = cpp_min(min_abs_matrix, abs_value);
                }
            }
        }
    }
    if min_abs_matrix == kHighsInf {
        min_abs_matrix = 0.0;
    }

    let mut max_row_count: HighsInt = 0;
    for &count in &row_count {
        max_row_count = max_row_count.max(count);
    }
    let mut max_col_count: HighsInt = 0;
    for &count in &col_count {
        max_col_count = max_col_count.max(count);
    }

    let mean_row_count = safe_ratio(d_num_nz, d_num_row);
    let dense_row_threshold = cpp_max(kDenseRowFactor * mean_row_count, kDenseRowMinCount);
    let mut num_dense_rows: HighsInt = 0;
    for &count in &row_count {
        if count as f64 > dense_row_threshold {
            num_dense_rows += 1;
        }
    }

    // Assemble the feature record.
    // How constrained is the problem?
    f.relative_num_equalities = safe_ratio(num_equalities as f64, d_num_row);
    f.relative_num_inequalities = safe_ratio(num_inequalities as f64, d_num_row);
    f.relative_num_ranged_rows = safe_ratio(num_ranged_rows as f64, d_num_row);
    f.relative_num_free_rows = safe_ratio(num_free_rows as f64, d_num_row);
    f.relative_num_cols_without_upper = safe_ratio(num_cols_without_upper as f64, d_num_col);
    f.relative_num_cols_without_lower = safe_ratio(num_cols_without_lower as f64, d_num_col);
    f.relative_num_free_cols = safe_ratio(num_free_cols as f64, d_num_col);
    f.relative_num_boxed_cols = safe_ratio(num_boxed_cols as f64, d_num_col);
    f.relative_num_singly_bounded_cols = safe_ratio(num_singly_bounded_cols as f64, d_num_col);
    f.relative_num_fixed_cols = safe_ratio(num_fixed_cols as f64, d_num_col);

    // How degenerate is the problem?
    f.relative_num_almost_identical_nonzeros =
        relative_number_of_almost_identical(&mut abs_matrix_values, kAlmostIdenticalTol);
    f.relative_num_identical_obj_values = relative_number_of_almost_identical(&mut obj_values, 0.0);
    f.relative_num_identical_rhs_values = relative_number_of_almost_identical(&mut rhs_values, 0.0);

    // How stable is the problem?
    f.max_abs_matrix_coefficient = max_abs_matrix;
    f.min_abs_matrix_coefficient = min_abs_matrix;
    f.max_abs_obj_coefficient = max_abs_obj;
    f.min_abs_obj_coefficient = min_abs_obj;
    f.max_abs_rhs_value = max_abs_rhs;
    f.min_abs_rhs_value = min_abs_rhs;
    f.relative_max_matrix_coefficient = safe_ratio(max_abs_matrix, min_abs_matrix);
    f.relative_max_obj_coefficient = safe_ratio(max_abs_obj, min_abs_obj);
    f.relative_max_rhs_value = safe_ratio(max_abs_rhs, min_abs_rhs);

    // How dense is the problem?
    f.matrix_nonzero_density = safe_ratio(d_num_nz, d_num_row * d_num_col);
    f.avg_nonzeros_per_col = safe_ratio(d_num_nz, d_num_col);
    f.avg_nonzeros_per_row = safe_ratio(d_num_nz, d_num_row);
    f.relative_num_dense_rows = safe_ratio(num_dense_rows as f64, d_num_row);
    f.max_nonzeros_in_row = max_row_count as f64;
    f.max_nonzeros_in_col = max_col_count as f64;

    f
}

/// std::max(a, b): a unless a < b
#[inline]
fn cpp_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// std::min(a, b): a unless b < a
#[inline]
fn cpp_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Name and member of each feature, in the order that the fitted models
/// index
const kLpFeatures: [(&str, fn(&HighsLpFeatures) -> f64); 32] = [
    ("num_row", |f| f.num_row),
    ("num_col", |f| f.num_col),
    ("num_nz", |f| f.num_nz),
    ("num_integer_col", |f| f.num_integer_col),
    ("relative_num_equalities", |f| f.relative_num_equalities),
    ("relative_num_inequalities", |f| f.relative_num_inequalities),
    ("relative_num_ranged_rows", |f| f.relative_num_ranged_rows),
    ("relative_num_free_rows", |f| f.relative_num_free_rows),
    ("relative_num_cols_without_upper", |f| f.relative_num_cols_without_upper),
    ("relative_num_cols_without_lower", |f| f.relative_num_cols_without_lower),
    ("relative_num_free_cols", |f| f.relative_num_free_cols),
    ("relative_num_boxed_cols", |f| f.relative_num_boxed_cols),
    ("relative_num_singly_bounded_cols", |f| f.relative_num_singly_bounded_cols),
    ("relative_num_fixed_cols", |f| f.relative_num_fixed_cols),
    ("relative_num_almost_identical_nonzeros", |f| f.relative_num_almost_identical_nonzeros),
    ("relative_num_identical_obj_values", |f| f.relative_num_identical_obj_values),
    ("relative_num_identical_rhs_values", |f| f.relative_num_identical_rhs_values),
    ("relative_max_matrix_coefficient", |f| f.relative_max_matrix_coefficient),
    ("relative_max_obj_coefficient", |f| f.relative_max_obj_coefficient),
    ("relative_max_rhs_value", |f| f.relative_max_rhs_value),
    ("max_abs_matrix_coefficient", |f| f.max_abs_matrix_coefficient),
    ("min_abs_matrix_coefficient", |f| f.min_abs_matrix_coefficient),
    ("max_abs_obj_coefficient", |f| f.max_abs_obj_coefficient),
    ("min_abs_obj_coefficient", |f| f.min_abs_obj_coefficient),
    ("max_abs_rhs_value", |f| f.max_abs_rhs_value),
    ("min_abs_rhs_value", |f| f.min_abs_rhs_value),
    ("matrix_nonzero_density", |f| f.matrix_nonzero_density),
    ("avg_nonzeros_per_col", |f| f.avg_nonzeros_per_col),
    ("avg_nonzeros_per_row", |f| f.avg_nonzeros_per_row),
    ("relative_num_dense_rows", |f| f.relative_num_dense_rows),
    ("max_nonzeros_in_row", |f| f.max_nonzeros_in_row),
    ("max_nonzeros_in_col", |f| f.max_nonzeros_in_col),
];

/// Flatten `features` into (name, value) pairs, in the stable order that the
/// fitted models index.
pub fn highs_lp_feature_vector(f: &HighsLpFeatures) -> Vec<(String, f64)> {
    kLpFeatures.iter().map(|(name, member)| (name.to_string(), member(f))).collect()
}

/// The names of highs_lp_feature_vector(), in the same order
pub fn highs_lp_feature_names() -> Vec<String> {
    kLpFeatures.iter().map(|(name, _)| name.to_string()).collect()
}

fn select_solver_by_heuristic(f: &HighsLpFeatures) -> HighsSolverSelect {
    // NOTE: provisional heuristic
    if f.num_nz == 0.0 || f.num_row == 0.0 || f.num_col == 0.0 {
        return HighsSolverSelect::kDualSimplex;
    }

    let large = f.num_nz > 500000.0;
    let very_large = f.num_nz > 5000000.0;
    let dense = f.matrix_nonzero_density > 1e-2
        || f.avg_nonzeros_per_row > 25.0
        || f.relative_num_dense_rows > 1e-2;
    let ill_conditioned = f.relative_max_matrix_coefficient > 1e8 || f.relative_max_rhs_value > 1e8;

    // Simplex is the safe default for small, sparse, well-scaled models
    if !large && !dense {
        return HighsSolverSelect::kDualSimplex;
    }

    // Large and/or dense: an interior-point method amortises the
    // factorisation cost better.
    if very_large && !ill_conditioned {
        return HighsSolverSelect::kHipo;
    }
    HighsSolverSelect::kIpx
}

/// Each solver's trees predict its regret, and the smallest is selected
fn evaluate_model(model: &HighsSolverSelectModel, f: &HighsLpFeatures) -> HighsSolverSelect {
    if f.num_nz < model.min_num_nz {
        return HighsSolverSelect::kDualSimplex;
    }
    let mut best_solver = HighsSolverSelect::kDualSimplex;
    let mut best_regret = kHighsInf;
    for s in 0..model.num_solver {
        let mut sum = 0.0_f64;
        for t in 0..model.num_tree {
            let mut node = model.root[(s * model.num_tree + t) as usize] as usize;
            while model.left[node] >= 0 {
                // The trees were fitted by scikit-learn, which compares in
                // single precision
                let value = (kLpFeatures[model.feature[node] as usize].1)(f) as f32;
                node = if value as f64 <= model.threshold[node] {
                    model.left[node] as usize
                } else {
                    model.right[node] as usize
                };
            }
            sum += model.value[node];
        }
        let regret = model.initial[s as usize] + model.learning_rate * sum;
        if regret < best_regret {
            best_regret = regret;
            best_solver = model.solver[s as usize];
        }
    }
    best_solver
}

/// The solver that the strategy chooses for the LP
pub fn select_solver(lp: &HighsLp, strategy: SolverSelectStrategy) -> HighsSolverSelect {
    match strategy {
        SolverSelectStrategy::kSimplexOnly => HighsSolverSelect::kDualSimplex,
        SolverSelectStrategy::kColsRowsNnz => {
            // Only the size features are used, so don't compute the rest
            let f = HighsLpFeatures {
                num_row: lp.num_row_ as f64,
                num_col: lp.num_col_ as f64,
                num_nz: lp.a_matrix_.num_nz() as f64,
                ..Default::default()
            };
            evaluate_model(&kS1Model, &f)
        }
        SolverSelectStrategy::kRankedFeatures => {
            // The model chooses dual simplex below min_num_nz, so don't pay
            // for the features
            if (lp.a_matrix_.num_nz() as f64) < kS2Model.min_num_nz {
                return HighsSolverSelect::kDualSimplex;
            }
            evaluate_model(&kS2Model, &compute_lp_features(lp))
        }
        SolverSelectStrategy::kHeuristic => select_solver_by_heuristic(&compute_lp_features(lp)),
        SolverSelectStrategy::kDualSimplex => HighsSolverSelect::kDualSimplex,
        SolverSelectStrategy::kIpx => HighsSolverSelect::kIpx,
        SolverSelectStrategy::kHipo => HighsSolverSelect::kHipo,
        SolverSelectStrategy::kIpxIfLarge | SolverSelectStrategy::kHipoIfLarge => {
            if (lp.a_matrix_.num_nz() as f64) < kS2Model.min_num_nz {
                return HighsSolverSelect::kDualSimplex;
            }
            if strategy == SolverSelectStrategy::kIpxIfLarge {
                HighsSolverSelect::kIpx
            } else {
                HighsSolverSelect::kHipo
            }
        }
    }
}
