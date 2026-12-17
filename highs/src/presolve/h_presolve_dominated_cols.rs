//! Port of `highs/presolve/HPresolveDominatedCols.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::mip::highs_clique_table::CliqueVar;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;

/// `std::min(a, b)`: `b` only if it is smaller (keeps `a` on ties and NaN).
fn std_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `std::max(a, b)`: `b` only if it is larger (keeps `a` on ties and NaN).
fn std_max(a: f64, b: f64) -> f64 {
    if a < b {
        b
    } else {
        a
    }
}

/// `DominationRows` of `dominatedColumns`: the two shortest rows of a column
/// that the columns it dominates must also appear in.
#[derive(Clone, Copy)]
struct DominationRows {
    shortest_row: HighsInt,
    second_shortest_row: HighsInt,
    coef_shortest_row: f64,
    coef_second_shortest_row: f64,
    // whether the column has a positive normalised coefficient (multiplied by
    // the direction) in some row. only then the direction is searched.
    has_positive_coef: bool,
}

impl Default for DominationRows {
    fn default() -> Self {
        Self {
            shortest_row: -1,
            second_shortest_row: -1,
            coef_shortest_row: 0.0,
            coef_second_shortest_row: 0.0,
            has_positive_coef: false,
        }
    }
}

/// `ColToCheck` of `dominatedColumns`: a column and a direction to be
/// searched, together with the two shortest required rows.
#[derive(Clone, Copy)]
struct ColToCheck {
    shortest_row: HighsInt,
    second_shortest_row: HighsInt,
    col: HighsInt,
    direction: HighsInt,
}

/// The local state of `dominatedColumns` that its lambdas capture.
struct DominatedColumns {
    // non-zero signatures for comparing columns
    signatures: Vec<(u64, u64)>,
    // positions of the candidates and of the row they are collected from
    check_rowpositions: Vec<usize>,
    // the rows for which the current candidates were collected (see the C++)
    candidates_row: HighsInt,
    candidates_filter_row: HighsInt,
    // count number of fixed columns and modified bounds
    num_fixed_cols: HighsInt,
    num_modified_bnds: HighsInt,
    work_limit_base: i64,
    work: i64,
}

impl DominatedColumns {
    const WORK_BONUS_PER_REDUCTION: i64 = 10000;

    fn current_work_limit(&self) -> i64 {
        self.work_limit_base + Self::WORK_BONUS_PER_REDUCTION * (self.num_fixed_cols + self.num_modified_bnds) as i64
    }

    fn work_limit_reached(&self) -> bool {
        self.work > self.current_work_limit()
    }

    fn add_signature(&mut self, row: HighsInt, col: HighsInt, row_lower_finite: u64, row_upper_finite: u64) {
        let row_hashed_pos = (HighsHashHelpers::hash(&row) >> 58) as HighsInt;
        debug_assert!(row_hashed_pos < 64);
        self.signatures[col as usize].0 |= row_lower_finite << row_hashed_pos;
        self.signatures[col as usize].1 |= row_upper_finite << row_hashed_pos;
    }

    fn check_signatures(&self, scalj: HighsInt, j: HighsInt, scalk: HighsInt, k: HighsInt) -> bool {
        let (mut sj_minus, mut sj_plus) = self.signatures[j as usize];
        if scalj == -1 {
            std::mem::swap(&mut sj_plus, &mut sj_minus);
        }
        let (mut sk_minus, mut sk_plus) = self.signatures[k as usize];
        if scalk == -1 {
            std::mem::swap(&mut sk_plus, &mut sk_minus);
        }
        // the set of rows with a negative coefficient must be a superset of the
        // dominated columns set of rows with a negative coefficient
        if (!sj_minus & sk_minus) != 0 {
            return false;
        }
        // the set of rows with a positive coefficient must be a subset of the
        // dominated columns set of rows with a positive coefficient
        if (sj_plus & !sk_plus) != 0 {
            return false;
        }
        true
    }
}

impl HPresolve<'_> {
    /// `isRanged(row)`.
    pub(super) fn is_ranged(&self, row: HighsInt) -> bool {
        let lp = self.model();
        lp.row_lower_[row as usize] != -kHighsInf && lp.row_upper_[row as usize] != kHighsInf
    }

    /// `isLowerImplied(col)`.
    pub(super) fn is_lower_implied(&self, col: HighsInt) -> bool {
        let c = col as usize;
        let lower = self.model().col_lower_[c];
        lower == -kHighsInf || self.impl_col_lower[c] >= lower - self.primal_feastol
    }

    /// `isUpperImplied(col)`.
    pub(super) fn is_upper_implied(&self, col: HighsInt) -> bool {
        let c = col as usize;
        let upper = self.model().col_upper_[c];
        upper == kHighsInf || self.impl_col_upper[c] <= upper + self.primal_feastol
    }

    /// `isBinary(col)`.
    pub(super) fn is_binary(&self, col: HighsInt) -> bool {
        let c = col as usize;
        let lp = self.model();
        lp.integrality_[c] == HighsVarType::kInteger && lp.col_lower_[c] == 0.0 && lp.col_upper_[c] == 1.0
    }

    /// `yieldsImpliedLowerBound(row, val)`.
    fn yields_implied_lower_bound(&self, row: HighsInt, val: f64) -> bool {
        let lp = self.model();
        (val < 0.0 && lp.row_upper_[row as usize] != kHighsInf) || (val > 0.0 && lp.row_lower_[row as usize] != -kHighsInf)
    }

    /// `yieldsImpliedUpperBound(row, val)`.
    fn yields_implied_upper_bound(&self, row: HighsInt, val: f64) -> bool {
        self.yields_implied_lower_bound(row, -val)
    }

    /// `computeColBounds`. The C++ output pointers are the `requested` flags
    /// (lower, upper, worst-case lower, worst-case upper); the bounds are
    /// returned in that order, and a bound that was not requested is left at
    /// its initial value.
    fn compute_col_bounds(
        &mut self,
        col: HighsInt,
        bound_col: HighsInt,
        bound_col_value: f64,
        bound_col_coeff_pattern: HighsInt,
        requested: [bool; 4],
    ) -> [f64; 4] {
        debug_assert!(!self.col_deleted[col as usize]);
        debug_assert!(bound_col == -1 || !self.col_deleted[bound_col as usize]);
        debug_assert!(col != bound_col);
        let [want_lower, want_upper, want_wc_lower, want_wc_upper] = requested;
        let mut bounds = [-kHighsInf, kHighsInf, -kHighsInf, kHighsInf];

        // return if nothing to do
        if !want_lower && !want_upper && !want_wc_lower && !want_wc_upper {
            return bounds;
        }

        // lambda for skipping non-zeros
        let lower_requested = want_lower || want_wc_lower;
        let upper_requested = want_upper || want_wc_upper;
        let skip_non_zero = |h: &Self, row: HighsInt, val: f64| {
            let has_lower = h.yields_implied_lower_bound(row, val);
            let has_upper = h.yields_implied_upper_bound(row, val);
            (!upper_requested && lower_requested && !has_lower)
                || (!lower_requested && upper_requested && !has_upper)
                || (upper_requested && lower_requested && !has_lower && !has_upper)
        };

        // triplets (row, nonzero, nonzero)
        let mut nzs: Vec<(HighsInt, f64, f64)> = Vec::with_capacity(self.colsize[col as usize] as usize);
        let store_triplet = |nzs: &mut Vec<(HighsInt, f64, f64)>, row: HighsInt, jval: f64, kval: f64| {
            // are coefficients required to have the same or opposite signs?
            if bound_col_coeff_pattern != 0
                && jval.is_sign_negative() != (bound_col_coeff_pattern as f64 * kval).is_sign_negative()
            {
                return;
            }
            nzs.push((row, jval, kval));
        };

        if bound_col != -1 {
            if self.colsize[col as usize] < self.colsize[bound_col as usize] {
                let entries: Vec<(HighsInt, f64)> =
                    self.get_column_vector(col as usize).map(|nz| (nz.index(), nz.value())).collect();
                for (row, val) in entries {
                    // skip non-zero if it does not yield requested bounds
                    if skip_non_zero(self, row, val) {
                        continue;
                    }
                    let Some(nz_pos) = self.find_nonzero(row as usize, bound_col) else { continue };
                    store_triplet(&mut nzs, row, val, self.a_value[nz_pos]);
                }
            } else {
                let entries: Vec<(HighsInt, f64)> =
                    self.get_column_vector(bound_col as usize).map(|nz| (nz.index(), nz.value())).collect();
                for (row, val) in entries {
                    let Some(nz_pos) = self.find_nonzero(row as usize, col) else { continue };
                    // skip non-zero if it does not yield requested bounds
                    if skip_non_zero(self, row, self.a_value[nz_pos]) {
                        continue;
                    }
                    store_triplet(&mut nzs, row, self.a_value[nz_pos], val);
                }
            }
        } else {
            for nz in self.get_column_vector(col as usize) {
                // skip non-zero if it does not yield requested bounds
                if skip_non_zero(self, nz.index(), nz.value()) {
                    continue;
                }
                nzs.push((nz.index(), nz.value(), -kHighsInf));
            }
        }

        let col_bounds = self.var_bounds(col);
        let bound_col_bounds = (bound_col != -1).then(|| self.var_bounds(bound_col));
        let integral = self.model().integrality_[col as usize] != HighsVarType::kContinuous;

        // lambda for actual bound computation
        let compute_bound = |h: &Self,
                             (row, jval, kval): (HighsInt, f64, f64),
                             rhs: f64,
                             direction: HighsInt,
                             is_lower_bound: bool,
                             is_worst_case_bound: bool| {
            let residual = if (direction > 0 && !is_worst_case_bound) || (direction < 0 && is_worst_case_bound) {
                let r = if is_worst_case_bound {
                    h.implied_row_bounds
                        .get_residual_sum_lower(row, col_bounds, jval, bound_col_bounds, kval, bound_col_value)
                } else {
                    h.implied_row_bounds
                        .get_residual_sum_lower_orig(row, col_bounds, jval, bound_col_bounds, kval, bound_col_value)
                };
                if r == -kHighsInf {
                    return kHighsInf.copysign(jval);
                }
                r
            } else {
                let r = if is_worst_case_bound {
                    h.implied_row_bounds
                        .get_residual_sum_upper(row, col_bounds, jval, bound_col_bounds, kval, bound_col_value)
                } else {
                    h.implied_row_bounds
                        .get_residual_sum_upper_orig(row, col_bounds, jval, bound_col_bounds, kval, bound_col_value)
                };
                if r == kHighsInf {
                    return -kHighsInf.copysign(jval);
                }
                r
            };
            let mut bound = ((HighsCDouble::from(rhs) - HighsCDouble::from(residual)) / jval).to_f64();
            // round bounds on integer columns (see the C++ for the tolerance
            // of worst-case bounds)
            if integral {
                let tol = if is_worst_case_bound {
                    h.primal_feastol / 1.0f64.max(jval.abs())
                } else {
                    h.primal_feastol
                };
                bound = if is_lower_bound {
                    (bound - tol).ceil()
                } else {
                    (bound + tol).floor()
                };
            }
            bound
        };

        // lambda for updating tightest bounds
        let update_bounds = |h: &Self, bounds: &mut [f64; 4], triplet: (HighsInt, f64, f64), rhs: f64, direction: HighsInt| {
            if direction as f64 * rhs == kHighsInf {
                return;
            }
            if direction as f64 * triplet.1 < 0.0 {
                // lower bounds
                if want_lower {
                    bounds[0] = std_max(bounds[0], compute_bound(h, triplet, rhs, direction, true, false));
                }
                if want_wc_lower && bounds[2] != kHighsInf {
                    bounds[2] = std_max(bounds[2], compute_bound(h, triplet, rhs, direction, true, true));
                }
            } else {
                // upper bounds
                if want_upper {
                    bounds[1] = std_min(bounds[1], compute_bound(h, triplet, rhs, direction, false, false));
                }
                if want_wc_upper && bounds[3] != -kHighsInf {
                    bounds[3] = std_min(bounds[3], compute_bound(h, triplet, rhs, direction, false, true));
                }
            }
        };

        // compute bounds
        for triplet in nzs {
            // compute bounds using right-hand side (direction = 1) and
            // left-hand side (direction = -1)
            let (row_upper, row_lower) =
                (self.model().row_upper_[triplet.0 as usize], self.model().row_lower_[triplet.0 as usize]);
            update_bounds(self, &mut bounds, triplet, row_upper, 1);
            update_bounds(self, &mut bounds, triplet, row_lower, -1);
        }
        bounds
    }

    /// `computeImpliedLowerBound`.
    fn compute_implied_lower_bound(&mut self, col: HighsInt, bound_col: HighsInt, value: f64, pattern: HighsInt) -> f64 {
        self.compute_col_bounds(col, bound_col, value, pattern, [true, false, false, false])[0]
    }

    /// `computeImpliedUpperBound`.
    fn compute_implied_upper_bound(&mut self, col: HighsInt, bound_col: HighsInt, value: f64, pattern: HighsInt) -> f64 {
        self.compute_col_bounds(col, bound_col, value, pattern, [false, true, false, false])[1]
    }

    /// `computeWorstCaseLowerBound`.
    fn compute_worst_case_lower_bound(&mut self, col: HighsInt, bound_col: HighsInt, value: f64, pattern: HighsInt) -> f64 {
        self.compute_col_bounds(col, bound_col, value, pattern, [false, false, true, false])[2]
    }

    /// `computeWorstCaseUpperBound`.
    fn compute_worst_case_upper_bound(&mut self, col: HighsInt, bound_col: HighsInt, value: f64, pattern: HighsInt) -> f64 {
        self.compute_col_bounds(col, bound_col, value, pattern, [false, false, false, true])[3]
    }

    /// `dominatedColumns`: see section 6.4 "Dominated columns", Achterberg et
    /// al., Presolve Reductions in Mixed Integer Programming, and Gamrath et
    /// al., Progress in presolving for mixed integer programming (the C++ has
    /// the full commentary).
    pub(super) fn dominated_columns(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let num_col = self.model().num_col_;
        let mut cols_to_check: Vec<ColToCheck> = Vec::new();
        let num_nonzeros = (self.a_value.len() - self.freeslots.len()) as i64;
        let mut st = DominatedColumns {
            signatures: vec![(0, 0); num_col as usize],
            check_rowpositions: Vec::new(),
            candidates_row: -1,
            candidates_filter_row: -1,
            num_fixed_cols: 0,
            num_modified_bnds: 0,
            work_limit_base: std::cmp::max(10i64 * num_nonzeros, 10000000i64),
            work: 0,
        };
        // check for timeout according to this frequency (number of columns)
        const CHECK_TIME_FREQUENCY: usize = 100;

        for i in 0..self.a_value.len() {
            if self.a_value[i] == 0.0 {
                continue;
            }
            let row = self.a_row[i];
            let col = self.a_col[i];
            let row_lower_finite = (self.model().row_lower_[row as usize] != -kHighsInf) as u64;
            let row_upper_finite = (self.model().row_upper_[row as usize] != kHighsInf) as u64;
            if self.a_value[i] > 0.0 {
                st.add_signature(row, col, row_lower_finite, row_upper_finite);
            } else {
                st.add_signature(row, col, row_upper_finite, row_lower_finite);
            }
        }

        cols_to_check.reserve(2 * num_col as usize);
        for j in 0..num_col {
            if self.col_deleted[j as usize] {
                continue;
            }
            for direction in [-1 as HighsInt, 1] {
                let rows = self.get_domination_rows(j, direction);
                if rows.has_positive_coef {
                    cols_to_check.push(ColToCheck {
                        shortest_row: rows.shortest_row,
                        second_shortest_row: rows.second_shortest_row,
                        col: j,
                        direction,
                    });
                }
            }
        }
        // sort the columns by their two shortest required rows, so that columns
        // sharing these rows are processed consecutively
        pdqsort_by(&mut cols_to_check, |a, b| {
            if a.shortest_row != b.shortest_row {
                return a.shortest_row < b.shortest_row;
            }
            if a.second_shortest_row != b.second_shortest_row {
                return a.second_shortest_row < b.second_shortest_row;
            }
            if a.col != b.col {
                return a.col < b.col;
            }
            a.direction < b.direction
        });

        let have_same_rows = |c: &[ColToCheck], i1: usize, i2: usize| {
            c[i1].shortest_row == c[i2].shortest_row && c[i1].second_shortest_row == c[i2].second_shortest_row
        };

        let mut group_start = 0usize;
        while group_start < cols_to_check.len() && !st.work_limit_reached() {
            // find the columns sharing the two shortest required rows
            let mut group_end = group_start + 1;
            while group_end < cols_to_check.len() && have_same_rows(&cols_to_check, group_start, group_end) {
                group_end += 1;
            }
            let filter_candidates = group_end - group_start > 1;

            for i in group_start..group_end {
                // check for timeout according to frequency
                if i % CHECK_TIME_FREQUENCY == 0 {
                    checked!(self.check_time_limit());
                }

                // stop if the work limit is reached
                if st.work_limit_reached() {
                    break;
                }

                let j = cols_to_check[i].col;
                let direction = cols_to_check[i].direction;

                // skip deleted columns
                if self.col_deleted[j as usize] {
                    continue;
                }

                // determine the required rows again, since reductions may have
                // changed them
                let domination_rows = self.get_domination_rows(j, direction);

                // check if there are cliques
                let col_has_cliques = self.is_binary(j)
                    && self.input.solver().mipdata().cliquetable.num_cliques_col(j, direction > 0) > 0;

                if domination_rows.has_positive_coef {
                    let filter_row = if filter_candidates
                        && domination_rows.shortest_row == cols_to_check[group_start].shortest_row
                        && domination_rows.second_shortest_row == cols_to_check[group_start].second_shortest_row
                    {
                        domination_rows.second_shortest_row
                    } else {
                        -1
                    };
                    // the candidates only have to be collected if they were
                    // collected for different rows or have become invalid
                    if domination_rows.shortest_row != st.candidates_row || filter_row != st.candidates_filter_row {
                        self.collect_dom_candidates(&mut st, domination_rows.shortest_row, filter_row);
                        st.candidates_row = domination_rows.shortest_row;
                        st.candidates_filter_row = filter_row;
                    }
                    checked!(self.dom_check_row(stack, &mut st, &domination_rows, j, direction, col_has_cliques));
                }
            }
            group_start = group_end;
        }

        // the C++ logs "Dominated columns: fixed .. columns, strengthened ..
        // bounds, used .. of .. work units" with highsLogDev here
        Result::kOk
    }

    /// `checkDominationNonZero` lambda.
    fn check_domination_non_zero(&self, row: HighsInt, mut aj: f64, mut ak: f64) -> bool {
        if self.is_ranged(row) {
            // the row is an equality or ranged row, therefore the coefficients
            // must be parallel
            if (aj - ak).abs() > self.options.small_matrix_value {
                return false;
            }
            return true;
        }

        // normalize row to a <= constraint
        if self.model().row_upper_[row as usize] == kHighsInf {
            aj = -aj;
            ak = -ak;
        }

        // the coefficient of the dominating column needs to be smaller than or
        // equal to the coefficient of the dominated column
        if aj > ak + self.options.small_matrix_value {
            return false;
        }
        true
    }

    /// `checkDomination` lambda.
    fn check_domination(&mut self, st: &mut DominatedColumns, scalj: HighsInt, j: HighsInt, scalk: HighsInt, k: HighsInt) -> bool {
        // rule out domination from integers to continuous variables
        if self.model().integrality_[j as usize] == HighsVarType::kInteger
            && self.model().integrality_[k as usize] == HighsVarType::kContinuous
        {
            return false;
        }

        // the signatures are checked before calling this function
        debug_assert!(st.check_signatures(scalj, j, scalk, k));

        // the dominating columns cost must be smaller or equal to the dominated
        // columns cost
        if scalj as f64 * self.model().col_cost_[j as usize]
            > scalk as f64 * self.model().col_cost_[k as usize] + self.options.small_matrix_value
        {
            return false;
        }

        // finally check the column vectors
        let entries: Vec<(HighsInt, f64)> = self.get_column_vector(j as usize).map(|nz| (nz.index(), nz.value())).collect();
        for (row, val) in entries {
            st.work += 1;
            let ak_pos = self.find_nonzero(row as usize, k);
            let ak = match ak_pos {
                None => 0.0,
                Some(p) => self.a_value[p],
            };
            if !self.check_domination_non_zero(row, scalj as f64 * val, scalk as f64 * ak) {
                return false;
            }
        }

        // check row only occurring in the column vector of k
        let entries: Vec<(HighsInt, f64)> = self.get_column_vector(k as usize).map(|nz| (nz.index(), nz.value())).collect();
        for (row, val) in entries {
            st.work += 1;
            // only rows in which aj does not occur are left to check
            if self.find_nonzero(row as usize, j).is_some() {
                continue;
            }
            if !self.check_domination_non_zero(row, 0.0, scalk as f64 * val) {
                return false;
            }
        }

        true
    }

    /// `fixCol` lambda.
    fn dom_fix_col(&mut self, stack: &mut HighsPostsolveStack, st: &mut DominatedColumns, col: HighsInt, direction: HighsInt) -> Result {
        st.num_fixed_cols += 1;
        st.candidates_row = -1;
        // fixColToUpper (direction > 0) or fixColToLower
        checked!(self.fix_col_to_bound(stack, col as usize, direction <= 0));
        // remove row singletons and doubleton equations
        checked!(self.remove_row_singletons(stack));
        checked!(self.remove_doubleton_equations(stack));
        Result::kOk
    }

    /// `tightenBounds` lambda: predictive bound analysis (Theorem 3 from
    /// Gamrath et al. 2015).
    #[allow(clippy::too_many_arguments)]
    fn dom_tighten_bounds(
        &mut self,
        stack: &mut HighsPostsolveStack,
        st: &mut DominatedColumns,
        col: HighsInt,
        col_bound: f64,
        col_is_at_upper: bool,
        other_col: HighsInt,
        other_col_bound: f64,
        other_col_coeff_pattern: HighsInt,
    ) -> Result {
        // bound should be finite
        debug_assert!(other_col_bound.abs() != kHighsInf);
        let c = col as usize;
        // return if variable is already fixed
        if self.model().col_lower_[c] == self.model().col_upper_[c] {
            return Result::kOk;
        }
        // initialise bounds
        let mut lower_bound;
        let mut upper_bound;
        if col_is_at_upper {
            // (i) x_j <= MINL^k_j(otherColBound)
            upper_bound = self.compute_implied_upper_bound(col, other_col, other_col_bound, other_col_coeff_pattern);
            // (iii) x_j >= min{colBound, MAXL^k_j(otherColBound)}
            lower_bound = std_min(
                col_bound,
                self.compute_implied_lower_bound(col, other_col, other_col_bound, other_col_coeff_pattern),
            );
            if self.model().col_cost_[c] <= 0.0 {
                // (v) if c_j <= 0, then x_j >= min{colBound,
                //                                  MINU^k_j(otherColBound)}
                let worst_case_upper =
                    self.compute_worst_case_upper_bound(col, other_col, other_col_bound, other_col_coeff_pattern);
                lower_bound = std_max(lower_bound, std_min(col_bound, worst_case_upper));
            }
        } else {
            // (ii) x_k >= MAXL^j_k(otherColBound)
            lower_bound = self.compute_implied_lower_bound(col, other_col, other_col_bound, other_col_coeff_pattern);
            // (iv) x_k <= max{colBound, MINL^j_k(otherColBound)}
            upper_bound = std_max(
                col_bound,
                self.compute_implied_upper_bound(col, other_col, other_col_bound, other_col_coeff_pattern),
            );
            if self.model().col_cost_[c] >= 0.0 {
                // (vi) if c_k >= 0, then x_k <= max{colBound,
                //                                   MAXU^j_k(otherColBound)}
                let worst_case_lower =
                    self.compute_worst_case_lower_bound(col, other_col, other_col_bound, other_col_coeff_pattern);
                upper_bound = std_min(upper_bound, std_max(col_bound, worst_case_lower));
            }
        }
        // update bounds
        if lower_bound < kHighsInf && lower_bound > self.model().col_lower_[c] + self.primal_feastol {
            if lower_bound == self.model().col_upper_[c] {
                return self.dom_fix_col(stack, st, col, 1);
            } else if self.model().integrality_[c] != HighsVarType::kContinuous {
                st.num_modified_bnds += 1;
                checked!(self.change_col_bound(c, lower_bound, true));
            }
        }
        if upper_bound > -kHighsInf && upper_bound < self.model().col_upper_[c] - self.primal_feastol {
            if upper_bound == self.model().col_lower_[c] {
                return self.dom_fix_col(stack, st, col, -1);
            } else if self.model().integrality_[c] != HighsVarType::kContinuous {
                st.num_modified_bnds += 1;
                checked!(self.change_col_bound(c, upper_bound, false));
            }
        }
        Result::kOk
    }

    /// `varsHaveSameType` lambda.
    fn vars_have_same_type(&self, col1: HighsInt, col2: HighsInt) -> bool {
        let integrality = &self.model().integrality_;
        let (t1, t2) = (integrality[col1 as usize], integrality[col2 as usize]);
        (t1 != HighsVarType::kContinuous && t2 != HighsVarType::kContinuous)
            || (t1 != HighsVarType::kInteger && t2 != HighsVarType::kInteger)
    }

    /// `checkCols` lambda.
    #[allow(clippy::too_many_arguments)]
    fn dom_check_cols(
        &mut self,
        stack: &mut HighsPostsolveStack,
        st: &mut DominatedColumns,
        col: HighsInt,
        k: HighsInt,
        direction: HighsInt,
        multiplier: HighsInt,
        bound_implied: bool,
        has_cliques: bool,
        same_var_type: bool,
    ) -> Result {
        // compute direction for dominated variable
        // (1: lower bound; -1: upper bound)
        let direction_k = multiplier * direction;
        // get bounds
        let lp = self.model();
        let dominating_bound = if direction > 0 {
            lp.col_upper_[col as usize]
        } else {
            lp.col_lower_[col as usize]
        };
        let dominated_bound = if direction_k > 0 {
            lp.col_lower_[k as usize]
        } else {
            lp.col_upper_[k as usize]
        };
        // check if bounds are finite
        let is_dominating_bound_finite = direction as f64 * dominating_bound != kHighsInf;
        let is_dominated_bound_finite = direction_k as f64 * dominated_bound != -kHighsInf;
        // check whether variable 'k' can potentially be fixed
        let try_to_fix = is_dominated_bound_finite && (bound_implied || has_cliques);
        // check whether predictive bound analysis can be performed
        let try_to_strengthen_bounds = (is_dominating_bound_finite || is_dominated_bound_finite) && same_var_type;
        if try_to_fix || try_to_strengthen_bounds {
            // check for domination
            if self.check_domination(st, direction, col, direction_k, k) {
                if try_to_fix
                    && (bound_implied
                        || self.input.solver_mut().mipdata_mut().cliquetable.have_common_clique(
                            CliqueVar::new(col, if direction > 0 { 1 } else { 0 }),
                            CliqueVar::new(k, if direction_k > 0 { 1 } else { 0 }),
                        ))
                {
                    checked!(self.dom_fix_col(stack, st, k, -direction_k));
                } else if try_to_strengthen_bounds {
                    // tighten bounds via predictive bound analysis, see
                    // Theorem 3 from Gamrath et al.'s paper
                    if is_dominated_bound_finite {
                        checked!(self.dom_tighten_bounds(
                            stack,
                            st,
                            col,
                            dominating_bound,
                            direction > 0,
                            k,
                            dominated_bound,
                            direction * direction_k
                        ));
                    }
                    if !self.col_deleted[col as usize] && is_dominating_bound_finite {
                        checked!(self.dom_tighten_bounds(
                            stack,
                            st,
                            k,
                            dominated_bound,
                            direction_k < 0,
                            col,
                            dominating_bound,
                            direction * direction_k
                        ));
                    }
                }
            }
        }
        Result::kOk
    }

    /// `checkRow` lambda: find a domination relationship with the candidates
    /// (positions in the shortest required row).
    fn dom_check_row(
        &mut self,
        stack: &mut HighsPostsolveStack,
        st: &mut DominatedColumns,
        rows: &DominationRows,
        col: HighsInt,
        direction: HighsInt,
        has_cliques: bool,
    ) -> Result {
        let row = rows.shortest_row;
        if self.row_deleted[row as usize] {
            return Result::kOk;
        }
        // the candidates are not changed while they are checked
        let positions = std::mem::take(&mut st.check_rowpositions);
        let result = self.dom_check_row_positions(stack, st, &positions, rows, col, direction, has_cliques);
        st.check_rowpositions = positions;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn dom_check_row_positions(
        &mut self,
        stack: &mut HighsPostsolveStack,
        st: &mut DominatedColumns,
        positions: &[usize],
        rows: &DominationRows,
        col: HighsInt,
        direction: HighsInt,
        has_cliques: bool,
    ) -> Result {
        let row = rows.shortest_row;
        for &pos in positions {
            st.work += 1;
            if self.a_value[pos] == 0.0 || self.a_row[pos] != row {
                continue;
            }

            // get column index
            let k = self.a_col[pos];

            // skip column 'col' and deleted columns
            if k == col || self.col_deleted[k as usize] {
                continue;
            }

            // check whether 'col' dominates k (multiplier 1) or its negation
            // (multiplier -1)
            for multiplier in [1 as HighsInt, -1] {
                // the signatures rule out domination for most candidates
                if !st.check_signatures(direction, col, multiplier * direction, k) {
                    continue;
                }

                // the non-zero might have been modified by a reduction
                if self.a_value[pos] == 0.0 || self.a_row[pos] != row {
                    break;
                }

                // check the coefficients in this row in advance
                if !self.check_domination_non_zero(
                    row,
                    direction as f64 * rows.coef_shortest_row,
                    (multiplier * direction) as f64 * self.a_value[pos],
                ) {
                    continue;
                }

                // the signatures may pass due to hash collisions, so also check
                // the coefficients in the second shortest required row
                let second_row = rows.second_shortest_row;
                if second_row != -1 && !self.row_deleted[second_row as usize] {
                    st.work += 1;
                    let second_pos = self.find_nonzero(second_row as usize, k);
                    match second_pos {
                        None => continue,
                        Some(p) => {
                            if !self.check_domination_non_zero(
                                second_row,
                                direction as f64 * rows.coef_second_shortest_row,
                                (multiplier * direction) as f64 * self.a_value[p],
                            ) {
                                continue;
                            }
                        }
                    }
                }

                // check if bound is implied (computed fresh due to earlier
                // fixings)
                let bound_implied = if direction > 0 {
                    self.is_upper_implied(col)
                } else {
                    self.is_lower_implied(col)
                };

                // check if variables have the same type
                let same_var_type = self.vars_have_same_type(col, k);

                // skip checks if nothing to do
                if !bound_implied && !has_cliques && !same_var_type {
                    continue;
                }

                // try to fix variables or strengthen bounds
                checked!(self.dom_check_cols(
                    stack,
                    st,
                    col,
                    k,
                    direction,
                    multiplier,
                    bound_implied,
                    has_cliques,
                    same_var_type
                ));
                if self.col_deleted[col as usize] || self.row_deleted[row as usize] || self.col_deleted[k as usize] {
                    break;
                }
            }
            if self.col_deleted[col as usize] || self.row_deleted[row as usize] {
                break;
            }
        }
        Result::kOk
    }

    /// `rowIsShorter` lambda: compare rows by their length and use the row
    /// index as a tie breaker.
    fn dom_row_is_shorter(&self, row1: HighsInt, row2: HighsInt) -> bool {
        row2 == -1
            || self.rowsize[row1 as usize] < self.rowsize[row2 as usize]
            || (self.rowsize[row1 as usize] == self.rowsize[row2 as usize] && row1 < row2)
    }

    /// `updateDominationRows` lambda.
    fn update_domination_rows(&self, rows: &mut DominationRows, row: HighsInt, coef: f64, val: f64) {
        if val > 0.0 {
            // the row is required and the direction is searched
            rows.has_positive_coef = true;
        } else if !self.is_ranged(row) {
            // the row is not required
            return;
        }
        // equality and ranged rows are required in both directions
        if self.dom_row_is_shorter(row, rows.shortest_row) {
            rows.second_shortest_row = rows.shortest_row;
            rows.coef_second_shortest_row = rows.coef_shortest_row;
            rows.shortest_row = row;
            rows.coef_shortest_row = coef;
        } else if self.dom_row_is_shorter(row, rows.second_shortest_row) {
            rows.second_shortest_row = row;
            rows.coef_second_shortest_row = coef;
        }
    }

    /// `getDominationRows` lambda: the required rows of a column for the given
    /// direction.
    fn get_domination_rows(&self, col: HighsInt, direction: HighsInt) -> DominationRows {
        let mut rows = DominationRows::default();
        for nz in self.get_column_vector(col as usize) {
            let row = nz.index();
            let scale: HighsInt = if self.model().row_upper_[row as usize] != kHighsInf { 1 } else { -1 };
            self.update_domination_rows(&mut rows, row, nz.value(), (direction * scale) as f64 * nz.value());
        }
        rows
    }

    /// `collectCandidates` lambda: the positions in `row` whose column also
    /// appears in `filter_row` (all positions if `filter_row` is -1).
    fn collect_dom_candidates(&mut self, st: &mut DominatedColumns, row: HighsInt, filter_row: HighsInt) {
        let collect_rowpositions = self.get_row_positions(row as usize);
        st.work += collect_rowpositions.len() as i64;
        st.check_rowpositions.clear();
        for pos in collect_rowpositions {
            if filter_row != -1 {
                st.work += 1;
                if self.find_nonzero(filter_row as usize, self.a_col[pos]).is_none() {
                    continue;
                }
            }
            st.check_rowpositions.push(pos);
        }
    }
    pub(super) fn detect_dominated_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        c: usize,
        handle_singleton_rows: bool,
    ) -> Result {
        let col = c as HighsInt;
        let cost = self.model().col_cost_[c];
        // get bounds on column dual
        let col_dual_upper = -self.implied_dual_row_bounds.get_sum_lower(col, -cost);
        let col_dual_lower = -self.implied_dual_row_bounds.get_sum_upper(col, -cost);
        // compute dynamism
        let mut min_abs_coef = kHighsInf;
        let mut max_abs_coef = -kHighsInf;
        for nz in self.get_column_vector(c) {
            let abs_coef = nz.value().abs();
            min_abs_coef = std_min(min_abs_coef, abs_coef);
            max_abs_coef = std_max(max_abs_coef, abs_coef);
        }
        let dynamism = HighsCDouble::from(max_abs_coef) / HighsCDouble::from(min_abs_coef);
        let tol = self.options.dual_feasibility_tolerance;

        // dominatedCol(col, dualBound, bound, direction)
        for (dual_bound, lower, direction) in [(col_dual_lower, true, 1.), (col_dual_upper, false, -1.)] {
            if direction * dual_bound <= tol {
                continue;
            }
            let bound = if lower { self.model().col_lower_[c] } else { self.model().col_upper_[c] };
            if direction * bound == -kHighsInf {
                return Result::kDualInfeasible;
            }
            let on = self.start_rule(kPresolveRuleDominatedCol as HighsInt);
            checked!(self.fix_col_to_bound(stack, c, lower));
            self.stop_rule(kPresolveRuleDominatedCol as HighsInt, on);
            if handle_singleton_rows {
                checked!(self.remove_row_singletons(stack));
            }
            return self.check_limits(stack);
        }

        if self.allow_rule_[kPresolveRuleWeaklyDominatedCol as usize] {
            // weaklyDominatedCol(col, dualBound, bound, otherBound, dynamism, direction)
            for (dual_bound, lower, direction) in [(col_dual_lower, true, 1.), (col_dual_upper, false, -1.)] {
                if direction * dual_bound < -tol {
                    continue;
                }
                let lp = self.model();
                let (bound, other_bound) =
                    if lower { (lp.col_lower_[c], lp.col_upper_[c]) } else { (lp.col_upper_[c], lp.col_lower_[c]) };
                if direction * bound != -kHighsInf {
                    let on = self.start_rule(kPresolveRuleWeaklyDominatedCol as HighsInt);
                    checked!(self.fix_col_to_bound(stack, c, lower));
                    self.stop_rule(kPresolveRuleWeaklyDominatedCol as HighsInt, on);
                    if handle_singleton_rows {
                        checked!(self.remove_row_singletons(stack));
                    }
                    return self.check_limits(stack);
                } else if self.allow_rule_[kPresolveRuleForcingCol as usize] {
                    let bound_on_col_dual = if direction > 0. {
                        -self.implied_dual_row_bounds.get_sum_upper_orig(col, -cost)
                    } else {
                        -self.implied_dual_row_bounds.get_sum_lower_orig(col, -cost)
                    };
                    if bound_on_col_dual.abs() <= std_max((tol / dynamism).to_f64(), f64::EPSILON) {
                        let integral = self.model().integrality_[c] == HighsVarType::kInteger;
                        let on = self.start_rule(kPresolveRuleForcingCol as HighsInt);
                        stack.forcing_column(
                            col,
                            self.get_column_vector(c).map(|v| (v.index(), v.value())),
                            cost,
                            other_bound,
                            direction < 0.,
                            integral,
                        );
                        self.mark_col_deleted(c);
                        let mut coliter = self.colhead[c];
                        while coliter != -1 {
                            let p = coliter as usize;
                            let row = self.a_row[p];
                            let r = row as usize;
                            let rhs = if direction * self.a_value[p] > 0. {
                                self.model().row_upper_[r]
                            } else {
                                self.model().row_lower_[r]
                            };
                            coliter = self.a_next[p];
                            stack.forcing_column_removed_row(
                                col,
                                row,
                                rhs,
                                self.get_row_vector(r).map(|v| (v.index(), v.value())),
                            );
                            self.remove_row(r);
                        }
                        self.stop_rule(kPresolveRuleForcingCol as HighsInt, on);
                        return self.check_limits(stack);
                    }
                }
                if self.col_deleted[c] {
                    return Result::kOk;
                }
            }
        }
        Result::kOk
    }
}
