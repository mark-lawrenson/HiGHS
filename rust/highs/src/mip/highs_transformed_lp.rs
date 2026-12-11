//! Port of `highs/mip/HighsTransformedLp.cpp`, `highs/mip/HighsTransformedLp.h`.

use crate::lp_data::h_const::kHighsInf;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::{HighsImplications, VarBound};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::term_is_zero;

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum BoundType {
    #[default]
    kUnused,
    kSimpleUb,
    kSimpleLb,
    kVariableUb,
    kVariableLb,
}

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
pub struct HighsTransformedLp {
    // SAFETY: the C++ holds `const HighsLpRelaxation&` and `const HighsDomain&`.
    // HighsSeparation creates the transformed LP for one separation round, and
    // the relaxation and the global domain (in mipdata) outlive it. The global
    // domain can change while it lives (cleanupVarbounds tightens it), so it is
    // read through the pointer at each use, as the C++ reads its reference.
    lprelaxation: *const HighsLpRelaxation,
    globaldom_: *const HighsDomain,

    best_vub: Vec<(HighsInt, VarBound)>,
    best_vlb: Vec<(HighsInt, VarBound)>,
    simple_lb_dist: Vec<f64>,
    simple_ub_dist: Vec<f64>,
    lb_dist: Vec<f64>,
    ub_dist: Vec<f64>,
    bound_dist: Vec<f64>,
    bound_types: Vec<BoundType>,
    vectorsum: HighsSparseVectorSum,
}

impl HighsTransformedLp {
    fn lprelaxation(&self) -> &'static HighsLpRelaxation {
        // SAFETY: see the field.
        unsafe { &*self.lprelaxation }
    }

    fn globaldom(&self) -> &'static HighsDomain {
        // SAFETY: see the field.
        unsafe { &*self.globaldom_ }
    }

    pub fn new(
        lprelaxation: &HighsLpRelaxation,
        implications: &mut HighsImplications,
        globaldom: &HighsDomain,
    ) -> HighsTransformedLp {
        debug_assert!(HighsLpRelaxation::scaled_optimal(lprelaxation.get_status()));
        let mut t = HighsTransformedLp {
            lprelaxation,
            globaldom_: globaldom,
            best_vub: Vec::new(),
            best_vlb: Vec::new(),
            simple_lb_dist: Vec::new(),
            simple_ub_dist: Vec::new(),
            lb_dist: Vec::new(),
            ub_dist: Vec::new(),
            bound_dist: Vec::new(),
            bound_types: Vec::new(),
            vectorsum: HighsSparseVectorSum::default(),
        };
        let lprelaxation = t.lprelaxation();
        let mipsolver = lprelaxation.get_mip_solver();
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.feastol;
        let parallel_lock_active = mipdata.parallel_lock_active();
        let lp_solution = lprelaxation.get_lp_solver().get_solution();

        let num_transformed_col = (lprelaxation.num_cols() + lprelaxation.num_rows()) as usize;

        t.bound_dist.resize(num_transformed_col, 0.0);
        t.simple_lb_dist.resize(num_transformed_col, 0.0);
        t.simple_ub_dist.resize(num_transformed_col, 0.0);
        t.lb_dist.resize(num_transformed_col, 0.0);
        t.ub_dist.resize(num_transformed_col, 0.0);
        t.best_vlb.resize(num_transformed_col, (-1, VarBound::default()));
        t.best_vub.resize(num_transformed_col, (-1, VarBound::default()));
        t.bound_types.resize(num_transformed_col, BoundType::kUnused);
        t.vectorsum.set_dimension(num_transformed_col as HighsInt);

        // The C++ cleans up through mipsolver.mipdata_->implications, which is
        // the object passed as `implications`.
        for k in 0..mipdata.continuous_cols.len() {
            let col = mipdata.continuous_cols[k];
            let c = col as usize;
            if !parallel_lock_active {
                implications.cleanup_varbounds(col);
            }

            let globaldom = t.globaldom();
            if globaldom.infeasible() {
                return t;
            }

            if globaldom.is_fixed(col) {
                continue;
            }

            let mut bestub = globaldom.col_upper_[c];
            t.simple_ub_dist[c] = bestub - lp_solution.col_value[c];
            if t.simple_ub_dist[c] <= feastol {
                t.simple_ub_dist[c] = 0.0;
            }
            t.best_vub[c] = implications.get_best_vub(col, lp_solution, &mut bestub, globaldom);

            let mut bestlb = globaldom.col_lower_[c];
            t.simple_lb_dist[c] = lp_solution.col_value[c] - bestlb;
            if t.simple_lb_dist[c] <= feastol {
                t.simple_lb_dist[c] = 0.0;
            }
            t.best_vlb[c] = implications.get_best_vlb(col, lp_solution, &mut bestlb, globaldom);

            t.lb_dist[c] = lp_solution.col_value[c] - bestlb;
            if t.lb_dist[c] <= feastol {
                t.lb_dist[c] = 0.0;
            }
            t.ub_dist[c] = bestub - lp_solution.col_value[c];
            if t.ub_dist[c] <= feastol {
                t.ub_dist[c] = 0.0;
            }

            t.bound_dist[c] = min_f(t.lb_dist[c], t.ub_dist[c]);
        }

        for k in 0..mipdata.integral_cols.len() {
            let col = mipdata.integral_cols[k];
            let c = col as usize;
            let mut bestub = t.globaldom().col_upper_[c];
            let mut bestlb = t.globaldom().col_lower_[c];

            if !parallel_lock_active {
                implications.cleanup_varbounds(col);
            }

            let globaldom = t.globaldom();
            if globaldom.infeasible() {
                return t;
            }
            t.simple_ub_dist[c] = bestub - lp_solution.col_value[c];
            if t.simple_ub_dist[c] <= feastol {
                t.simple_ub_dist[c] = 0.0;
            }

            t.simple_lb_dist[c] = lp_solution.col_value[c] - bestlb;
            if t.simple_lb_dist[c] <= feastol {
                t.simple_lb_dist[c] = 0.0;
            }
            let simple_bnd_dist = min_f(t.simple_lb_dist[c], t.simple_ub_dist[c]);
            if simple_bnd_dist > 0.
                && (HighsIntegers::nearest_integer(lp_solution.col_value[c]) as f64 - lp_solution.col_value[c]).abs()
                    < feastol
            {
                t.best_vub[c] = implications.get_best_vub(col, lp_solution, &mut bestub, globaldom);
                t.best_vlb[c] = implications.get_best_vlb(col, lp_solution, &mut bestlb, globaldom);

                t.lb_dist[c] = lp_solution.col_value[c] - bestlb;
                if t.lb_dist[c] <= feastol {
                    t.lb_dist[c] = 0.0;
                }
                t.ub_dist[c] = bestub - lp_solution.col_value[c];
                if t.ub_dist[c] <= feastol {
                    t.ub_dist[c] = 0.0;
                }
                t.bound_dist[c] = min_f(t.lb_dist[c], t.ub_dist[c]);
                if t.bound_dist[c] > simple_bnd_dist + feastol {
                    t.lb_dist[c] = t.simple_lb_dist[c];
                    t.ub_dist[c] = t.simple_ub_dist[c];
                    t.bound_dist[c] = simple_bnd_dist;
                    t.best_vub[c].0 = -1;
                    t.best_vlb[c].0 = -1;
                }
            } else {
                t.lb_dist[c] = t.simple_lb_dist[c];
                t.ub_dist[c] = t.simple_ub_dist[c];
                t.bound_dist[c] = simple_bnd_dist;
            }
        }

        // setup information of slackVariables
        let num_lp_row = lprelaxation.num_rows();
        let index_offset = mipsolver.num_col();
        let globaldom = t.globaldom();
        for row in 0..num_lp_row {
            let slack_index = (index_offset + row) as usize;
            let r = row as usize;
            let bestub = lprelaxation.slack_upper(row, globaldom);
            let bestlb = lprelaxation.slack_lower(row, globaldom);

            if bestlb == bestub {
                continue;
            }

            t.lb_dist[slack_index] = lp_solution.row_value[r] - bestlb;
            if t.lb_dist[slack_index] <= feastol {
                t.lb_dist[slack_index] = 0.0;
            }
            t.simple_lb_dist[slack_index] = t.lb_dist[slack_index];

            t.ub_dist[slack_index] = bestub - lp_solution.row_value[r];
            if t.ub_dist[slack_index] <= feastol {
                t.ub_dist[slack_index] = 0.0;
            }
            t.simple_ub_dist[slack_index] = t.ub_dist[slack_index];

            t.bound_dist[slack_index] = min_f(t.lb_dist[slack_index], t.ub_dist[slack_index]);
        }

        t
    }

    pub fn bound_distance(&self, col: HighsInt) -> f64 {
        self.bound_dist[col as usize]
    }

    pub fn get_globaldom(&self) -> &HighsDomain {
        self.globaldom()
    }

    pub fn init_multi_row_transform(&mut self) {
        for b in self.bound_types.iter_mut() {
            *b = BoundType::kUnused;
        }
    }

    pub fn transform(
        &mut self,
        vals: &mut Vec<f64>,
        upper: &mut Vec<f64>,
        solval: &mut Vec<f64>,
        inds: &mut Vec<HighsInt>,
        rhs: &mut f64,
        integers_positive: &mut bool,
        prefer_vbds: bool,
        enforce_same_bds: bool,
    ) -> bool {
        // vector sum should be empty
        debug_assert!(self.vectorsum.get_nonzeros().is_empty());

        let mut tmp_rhs = HighsCDouble::from(*rhs);

        let lprelaxation = self.lprelaxation();
        let globaldom = self.globaldom();
        let mip = lprelaxation.get_mip_solver();
        let mipdata = mip.mipdata();
        let feastol = mipdata.feastol;
        let slack_offset = lprelaxation.num_cols();

        let mut num_nz = inds.len() as HighsInt;

        let get_lb = |col: HighsInt| -> f64 {
            if col < slack_offset {
                globaldom.col_lower_[col as usize]
            } else {
                lprelaxation.slack_lower(col - slack_offset, globaldom)
            }
        };

        let get_ub = |col: HighsInt| -> f64 {
            if col < slack_offset {
                globaldom.col_upper_[col as usize]
            } else {
                lprelaxation.slack_upper(col - slack_offset, globaldom)
            }
        };

        let remove = |inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, num_nz: &mut HighsInt, position: HighsInt| {
            *num_nz -= 1;
            let p = position as usize;
            let n = *num_nz as usize;
            inds[p] = inds[n];
            vals[p] = vals[n];
            inds[n] = 0;
            vals[n] = 0.;
        };

        let mut i: HighsInt = 0;
        while i < num_nz {
            let iu = i as usize;
            let col = inds[iu];
            let c = col as usize;

            let lb = get_lb(col);
            let ub = get_ub(col);

            if ub - lb < mip.options().small_matrix_value {
                tmp_rhs -= min_f(lb, ub) * vals[iu];
                remove(inds, vals, &mut num_nz, i);
                continue;
            }

            if lb == -kHighsInf && ub == kHighsInf {
                self.vectorsum.clear();
                return false;
            }

            // the code below uses the difference between the column upper and
            // lower bounds as the upper bound for the slack from the variable
            // upper bound constraint (upper[j] = ub - lb) and thus assumes that
            // the variable upper bound constraints are tight. this assumption may
            // not be satisfied when new bound changes were derived during cut
            // generation and, therefore, we tighten the best variable upper
            // bound.
            if self.best_vub[c].0 != -1 && self.best_vub[c].1.max_value() > ub + feastol {
                let mut redundant = false;
                let mut infeasible = false;
                let vub_col = self.best_vub[c].0;
                mipdata.implications.cleanup_vub(
                    col,
                    vub_col,
                    &mut self.best_vub[c].1,
                    ub,
                    &mut redundant,
                    &mut infeasible,
                    false,
                );
                if redundant {
                    self.best_vub[c].0 = -1;
                    self.ub_dist[c] = self.simple_ub_dist[c];
                    self.bound_dist[c] = min_f(self.lb_dist[c], self.ub_dist[c]);
                }
            }

            // the code below uses the difference between the column upper and
            // lower bounds as the upper bound for the slack from the variable
            // lower bound constraint (upper[j] = ub - lb) and thus assumes that
            // the variable lower bound constraints are tight. this assumption may
            // not be satisfied when new bound changes were derived during cut
            // generation and, therefore, we tighten the best variable lower
            // bound.
            if self.best_vlb[c].0 != -1 && self.best_vlb[c].1.min_value() < lb - feastol {
                let mut redundant = false;
                let mut infeasible = false;
                let vlb_col = self.best_vlb[c].0;
                mipdata.implications.cleanup_vlb(
                    col,
                    vlb_col,
                    &mut self.best_vlb[c].1,
                    lb,
                    &mut redundant,
                    &mut infeasible,
                    false,
                );
                if redundant {
                    self.best_vlb[c].0 = -1;
                    self.lb_dist[c] = self.simple_lb_dist[c];
                    self.bound_dist[c] = min_f(self.lb_dist[c], self.ub_dist[c]);
                }
            }

            // store the old bound type so that we can restore it if the
            // continuous column is relaxed out anyways. This allows to correctly
            // transform and then untransform multiple base rows which is useful
            // to compute cuts based on several transformed base rows. It could
            // otherwise lead to bugs if a column is first transformed with a
            // simple bound and not relaxed but for another base row is
            // transformed and relaxed with a variable bound. Should the
            // non-relaxed column now be untransformed we would wrongly use the
            // variable bound even though this is not the correct way to
            // untransform the column.
            let old_bound_type = self.bound_types[c];

            if enforce_same_bds && old_bound_type != BoundType::kUnused {
                // Don't allow different bound types to be used in stacked
                // transformations unless they're going to be relaxed out
                // This ensures that a single call to untransform remains valid
                if lprelaxation.is_col_integral(col)
                    && (ub - lb <= 1.5
                        || self.bound_dist[c] != 0.0
                        || self.simple_lb_dist[c] == 0.
                        || self.simple_ub_dist[c] == 0.)
                {
                    i += 1;
                    continue;
                }
                if old_bound_type == BoundType::kSimpleLb || old_bound_type == BoundType::kSimpleUb {
                    if self.lb_dist[c] < self.ub_dist[c] && vals[iu] > 0. {
                        self.bound_types[c] = BoundType::kSimpleLb;
                    } else if self.ub_dist[c] < self.lb_dist[c] && vals[iu] < 0. {
                        self.bound_types[c] = BoundType::kSimpleUb;
                    }
                }
            } else if lprelaxation.is_col_integral(col) {
                if ub - lb <= 1.5
                    || self.bound_dist[c] != 0.0
                    || self.simple_lb_dist[c] == 0.
                    || self.simple_ub_dist[c] == 0.
                {
                    // since we skip the handling of variable bound constraints
                    // for all binary and some general-integer variables here,
                    // the bound type used should be a simple lower or upper
                    // bound
                    if self.simple_lb_dist[c] < self.simple_ub_dist[c] - feastol {
                        self.bound_types[c] = BoundType::kSimpleLb;
                    } else if self.simple_ub_dist[c] < self.simple_lb_dist[c] - feastol {
                        self.bound_types[c] = BoundType::kSimpleUb;
                    } else if vals[iu] > 0. {
                        self.bound_types[c] = BoundType::kSimpleLb;
                    } else {
                        self.bound_types[c] = BoundType::kSimpleUb;
                    }
                    i += 1;
                    continue;
                }
                if self.best_vlb[c].0 == -1 || self.ub_dist[c] < self.lb_dist[c] - feastol {
                    debug_assert!(self.best_vub[c].0 != -1);
                    self.bound_types[c] = BoundType::kVariableUb;
                } else if self.best_vub[c].0 == -1 || self.lb_dist[c] < self.ub_dist[c] - feastol {
                    debug_assert!(self.best_vlb[c].0 != -1);
                    self.bound_types[c] = BoundType::kVariableLb;
                } else if vals[iu] > 0. {
                    debug_assert!(self.best_vub[c].0 != -1);
                    self.bound_types[c] = BoundType::kVariableUb;
                } else {
                    debug_assert!(self.best_vlb[c].0 != -1);
                    self.bound_types[c] = BoundType::kVariableLb;
                }
            } else {
                if self.lb_dist[c] < self.ub_dist[c] - feastol {
                    if self.best_vlb[c].0 == -1 {
                        self.bound_types[c] = BoundType::kSimpleLb;
                    } else if prefer_vbds || vals[iu] > 0. || self.simple_lb_dist[c] > self.lb_dist[c] + feastol {
                        self.bound_types[c] = BoundType::kVariableLb;
                    } else {
                        self.bound_types[c] = BoundType::kSimpleLb;
                    }
                } else if self.ub_dist[c] < self.lb_dist[c] - feastol {
                    if self.best_vub[c].0 == -1 {
                        self.bound_types[c] = BoundType::kSimpleUb;
                    } else if prefer_vbds || vals[iu] < 0. || self.simple_ub_dist[c] > self.ub_dist[c] + feastol {
                        self.bound_types[c] = BoundType::kVariableUb;
                    } else {
                        self.bound_types[c] = BoundType::kSimpleUb;
                    }
                } else if vals[iu] > 0. {
                    if self.best_vlb[c].0 != -1 {
                        self.bound_types[c] = BoundType::kVariableLb;
                    } else if prefer_vbds && self.best_vub[c].0 != -1 {
                        self.bound_types[c] = BoundType::kVariableUb;
                    } else {
                        self.bound_types[c] = BoundType::kSimpleLb;
                    }
                } else if self.best_vub[c].0 != -1 {
                    self.bound_types[c] = BoundType::kVariableUb;
                } else if prefer_vbds && self.best_vlb[c].0 != -1 {
                    self.bound_types[c] = BoundType::kVariableLb;
                } else {
                    self.bound_types[c] = BoundType::kSimpleUb;
                }
            }

            match self.bound_types[c] {
                BoundType::kSimpleLb => {
                    if vals[iu] > 0. {
                        // relax away using lower bound
                        tmp_rhs -= lb * vals[iu];
                        self.bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kSimpleUb => {
                    if vals[iu] < 0. {
                        // relax away using upper bound
                        tmp_rhs -= ub * vals[iu];
                        self.bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kVariableLb => {
                    tmp_rhs -= self.best_vlb[c].1.constant * vals[iu];
                    self.vectorsum.add(self.best_vlb[c].0, vals[iu] * self.best_vlb[c].1.coef);
                    if vals[iu] > 0. {
                        self.bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kVariableUb => {
                    tmp_rhs -= self.best_vub[c].1.constant * vals[iu];
                    self.vectorsum.add(self.best_vub[c].0, vals[iu] * self.best_vub[c].1.coef);
                    vals[iu] = -vals[iu];
                    if vals[iu] > 0. {
                        self.bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kUnused => {
                    debug_assert!(false);
                    self.vectorsum.clear();
                    return false;
                }
            }
            // move to next element
            i += 1;
        }

        if !self.vectorsum.get_nonzeros().is_empty() {
            for i in 0..num_nz as usize {
                if vals[i] != 0.0 {
                    self.vectorsum.add(inds[i], vals[i]);
                }
            }

            let max_error = 0.0;
            let epsilon = mipdata.epsilon;
            self.vectorsum
                .cleanup(|col: HighsInt, val: f64| term_is_zero(val, get_lb(col), get_ub(col), epsilon));
            if max_error > feastol {
                self.vectorsum.clear();
                return false;
            }

            inds.clear();
            inds.extend_from_slice(self.vectorsum.get_nonzeros());
            num_nz = inds.len() as HighsInt;

            vals.resize(num_nz as usize, 0.0);
            for j in 0..num_nz as usize {
                vals[j] = self.vectorsum.get_value(inds[j]);
            }

            self.vectorsum.clear();
        } else {
            vals.resize(num_nz as usize, 0.0);
            inds.resize(num_nz as usize, 0);
        }

        let num_nz = num_nz as usize;
        for j in 0..num_nz {
            let col = inds[j];
            let c = col as usize;

            if enforce_same_bds && self.bound_types[c] != BoundType::kUnused {
                continue;
            }

            // get bounds
            let lb = get_lb(col);
            let ub = get_ub(col);

            // variable should not be free
            debug_assert!(lb != -kHighsInf || ub != kHighsInf);

            // set bound type for previously unprocessed integer-constrained
            // variables
            if !lprelaxation.is_col_integral(col) && self.bound_types[c] != BoundType::kUnused {
                continue;
            }

            // do not overwrite bound type for integral slacks from vlb / vub
            // constraints
            if self.bound_types[c] == BoundType::kVariableLb || self.bound_types[c] == BoundType::kVariableUb {
                continue;
            }

            // complement integers to make coefficients positive if both bounds
            // are finite; otherwise, complement integers with closest bound.
            // take into account 'integersPositive' provided by caller.
            if *integers_positive {
                if (lb != -kHighsInf && vals[j] > 0.) || ub == kHighsInf {
                    self.bound_types[c] = BoundType::kSimpleLb;
                } else {
                    self.bound_types[c] = BoundType::kSimpleUb;
                }
            } else if self.lb_dist[c] < self.ub_dist[c] {
                self.bound_types[c] = BoundType::kSimpleLb;
            } else {
                self.bound_types[c] = BoundType::kSimpleUb;
            }
        }

        upper.resize(num_nz, 0.0);
        solval.resize(num_nz, 0.0);

        for j in 0..num_nz {
            let col = inds[j];
            let c = col as usize;

            let lb = get_lb(col);
            let ub = get_ub(col);

            upper[j] = ub - lb;

            match self.bound_types[c] {
                BoundType::kSimpleLb => {
                    // shift (lower bound)
                    debug_assert!(lb != -kHighsInf);
                    tmp_rhs -= lb * vals[j];
                    solval[j] = self.lb_dist[c];
                }
                BoundType::kSimpleUb => {
                    // complement (upper bound)
                    debug_assert!(ub != kHighsInf);
                    tmp_rhs -= ub * vals[j];
                    vals[j] = -vals[j];
                    solval[j] = self.ub_dist[c];
                }
                BoundType::kVariableLb => {
                    solval[j] = self.lb_dist[c];
                }
                BoundType::kVariableUb => {
                    solval[j] = self.ub_dist[c];
                }
                BoundType::kUnused => {
                    debug_assert!(false);
                    return false;
                }
            }

            // check if all integer-constrained variables have positive
            // coefficients
            if lprelaxation.is_col_integral(col) {
                *integers_positive = *integers_positive && vals[j] > 0.;
            }
        }

        *rhs = f64::from(tmp_rhs);

        if num_nz == 0 && *rhs >= -feastol {
            return false;
        }

        true
    }

    pub fn untransform(&mut self, vals: &mut Vec<f64>, inds: &mut Vec<HighsInt>, rhs: &mut f64, integral: bool) -> bool {
        let mut tmp_rhs = HighsCDouble::from(*rhs);
        let lprelaxation = self.lprelaxation();
        let globaldom = self.globaldom();
        let mip = lprelaxation.get_mip_solver();
        let slack_offset = mip.num_col();

        let num_nz = inds.len();

        for i in 0..num_nz {
            if vals[i] == 0.0 {
                continue;
            }
            let col = inds[i];
            let c = col as usize;

            match self.bound_types[c] {
                BoundType::kVariableLb => {
                    tmp_rhs += self.best_vlb[c].1.constant * vals[i];
                    self.vectorsum.add(self.best_vlb[c].0, -vals[i] * self.best_vlb[c].1.coef);
                    self.vectorsum.add(col, vals[i]);
                }
                BoundType::kVariableUb => {
                    tmp_rhs -= self.best_vub[c].1.constant * vals[i];
                    self.vectorsum.add(self.best_vub[c].0, vals[i] * self.best_vub[c].1.coef);
                    self.vectorsum.add(col, -vals[i]);
                }
                BoundType::kSimpleLb => {
                    if col < slack_offset {
                        tmp_rhs += vals[i] * globaldom.col_lower_[c];
                        self.vectorsum.add(col, vals[i]);
                    } else {
                        let row = col - slack_offset;
                        tmp_rhs += vals[i] * lprelaxation.slack_lower(row, globaldom);

                        let (rowinds, rowvals) = lprelaxation.get_row(row);

                        for j in 0..rowinds.len() {
                            self.vectorsum.add(rowinds[j], vals[i] * rowvals[j]);
                        }
                    }
                }
                BoundType::kSimpleUb => {
                    if col < slack_offset {
                        tmp_rhs -= vals[i] * globaldom.col_upper_[c];
                        self.vectorsum.add(col, -vals[i]);
                    } else {
                        let row = col - slack_offset;
                        tmp_rhs -= vals[i] * lprelaxation.slack_upper(row, globaldom);
                        vals[i] = -vals[i];

                        let (rowinds, rowvals) = lprelaxation.get_row(row);

                        for j in 0..rowinds.len() {
                            self.vectorsum.add(rowinds[j], vals[i] * rowvals[j]);
                        }
                    }
                }
                BoundType::kUnused => {
                    debug_assert!(false);
                    self.vectorsum.clear();
                    return false;
                }
            }
        }

        if integral {
            // if the cut is integral, we just round all coefficient values and
            // the right hand side to the nearest integral value, as small
            // deviation only come from numerical errors during resubstitution of
            // slack variables
            self.vectorsum.cleanup(|col: HighsInt, val: f64| {
                debug_assert!(col < mip.num_col());
                val.abs() < 0.5
            });
            *rhs = f64::from(tmp_rhs).round();
        } else {
            let mut abort = false;
            let epsilon = mip.mipdata().epsilon;
            let feastol = mip.mipdata().feastol;
            self.vectorsum.cleanup(|col: HighsInt, val: f64| {
                debug_assert!(col < mip.num_col());
                let c = col as usize;
                if term_is_zero(val, globaldom.col_lower_[c], globaldom.col_upper_[c], epsilon) {
                    return true;
                }
                let absval = val.abs();

                if absval <= feastol {
                    if val > 0. {
                        if globaldom.col_lower_[c] == -kHighsInf {
                            abort = true;
                        } else {
                            tmp_rhs -= val * globaldom.col_lower_[c];
                        }
                    } else if globaldom.col_upper_[c] == kHighsInf {
                        abort = true;
                    } else {
                        tmp_rhs -= val * globaldom.col_upper_[c];
                    }
                    return true;
                }
                false
            });
            if abort {
                self.vectorsum.clear();
                return false;
            }
            *rhs = f64::from(tmp_rhs);
        }

        inds.clear();
        inds.extend_from_slice(self.vectorsum.get_nonzeros());
        let num_nz = inds.len();
        vals.resize(num_nz, 0.0);

        if integral {
            for i in 0..num_nz {
                vals[i] = self.vectorsum.get_value(inds[i]).round();
            }
        } else {
            for i in 0..num_nz {
                vals[i] = self.vectorsum.get_value(inds[i]);
            }
        }
        self.vectorsum.clear();

        true
    }
}
