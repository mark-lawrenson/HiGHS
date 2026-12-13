//! Port of `mip/HighsRedcostFixing.h` and `mip/HighsRedcostFixing.cpp`:
//! reduced cost fixing using the current cutoff bound.
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::lp_data::h_const::{kHighsIInf, kHighsInf, kHighsInvMacheps};
use crate::util::highs_c_double::{std_frexp, HighsCDouble};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::highs_int::HighsInt;
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// A `double` key of a `std::map`/`std::multimap`, ordered by `operator<`.
/// The keys are never NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrdF64(pub f64);

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.0 < other.0 {
            Ordering::Less
        } else if other.0 < self.0 {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

/// `std::multimap<double, HighsInt>`: the values of one key in insertion
/// order, as the multimap keeps them.
pub type DoubleMultimap = BTreeMap<OrdF64, Vec<HighsInt>>;

#[derive(Clone, Debug, Default)]
pub struct HighsRedcostFixing {
    pub lurking_col_upper: Vec<DoubleMultimap>,
    pub lurking_col_lower: Vec<DoubleMultimap>,
}

impl HighsRedcostFixing {
    pub fn get_lurking_bounds(&self, mipsolver: &HighsMipSolver, globaldom: &HighsDomain) -> Vec<(f64, HighsDomainChange)> {
        let mut domchgs: Vec<(f64, HighsDomainChange)> = Vec::new();
        if self.lurking_col_lower.is_empty() {
            return domchgs;
        }

        for &col in &mipsolver.mipdata().integral_cols {
            let c = col as usize;
            for (key, vals) in &self.lurking_col_lower[c] {
                for &v in vals {
                    if (v as f64) > globaldom.col_lower_[c] {
                        domchgs.push((key.0, HighsDomainChange { boundval: v as f64, column: col, boundtype: HighsBoundType::kLower }));
                    }
                }
            }

            for (key, vals) in &self.lurking_col_upper[c] {
                for &v in vals {
                    if (v as f64) < globaldom.col_upper_[c] {
                        domchgs.push((key.0, HighsDomainChange { boundval: v as f64, column: col, boundtype: HighsBoundType::kUpper }));
                    }
                }
            }
        }

        domchgs
    }

    pub fn propagate_root_redcost(&mut self, mipsolver: &HighsMipSolver) {
        if self.lurking_col_lower.is_empty() {
            return;
        }
        // SAFETY: the global domain and this object are disjoint fields of
        // the solver data; nothing else holds a reference to the domain here.
        let mipdata = unsafe { &mut *mipsolver.mipdata_ptr() };
        let lower_bound = mipdata.lower_bound;
        let upper_limit = mipdata.upper_limit;
        let ctx = mipdata.implications.state(upper_limit, mipdata.parallel_lock_active()).with_cliques(&mipdata.cliquetable);
        let domain = &mut mipdata.domains[0];

        for &col in &mipdata.integral_cols {
            let c = col as usize;
            // erase(begin(), upper_bound(lower_bound)): drop keys <= lower_bound
            self.lurking_col_lower[c].retain(|k, _| lower_bound < k.0);
            self.lurking_col_upper[c].retain(|k, _| lower_bound < k.0);

            for (_, vals) in self.lurking_col_lower[c].range(OrdF64(upper_limit)..) {
                for &v in vals {
                    if (v as f64) > domain.col_lower_[c] {
                        domain.change_bound_col(ctx, HighsBoundType::kLower, col, v as f64, Reason::unspecified());
                        if domain.infeasible() {
                            return;
                        }
                    }
                }
            }

            for (_, vals) in self.lurking_col_upper[c].range(OrdF64(upper_limit)..) {
                for &v in vals {
                    if (v as f64) < domain.col_upper_[c] {
                        domain.change_bound_col(ctx, HighsBoundType::kUpper, col, v as f64, Reason::unspecified());
                        if domain.infeasible() {
                            return;
                        }
                    }
                }
            }
        }

        domain.propagate(ctx);
    }

    pub fn propagate_red_cost(
        mipsolver: &HighsMipSolver,
        localdomain: &mut HighsDomain,
        globaldom: &mut HighsDomain,
        lp: &HighsLpRelaxation,
        conflictpool: &mut HighsConflictPool,
        pseudocost: &mut HighsPseudocost,
        upper_limit: f64,
    ) {
        let mipdata = mipsolver.mipdata();
        let lpredcost: &[f64] = &lp.get_solution().col_dual;
        let lpobjective = lp.get_objective();
        let gap: HighsCDouble = HighsCDouble::from(upper_limit) - lpobjective;

        let tolerance = max_f(10.0 * mipdata.feastol, mipdata.epsilon * gap.to_f64());

        debug_assert!(!localdomain.infeasible());
        let mut bound_changes: Vec<HighsDomainChange> = Vec::with_capacity(mipdata.integral_cols.len());
        for &col in &mipdata.integral_cols {
            let c = col as usize;
            if localdomain.col_upper_[c] == localdomain.col_lower_[c] {
                continue;
            }
            if lpredcost[c].abs() <= tolerance {
                continue;
            }

            let max_increase = lpredcost[c] * (localdomain.col_upper_[c] - localdomain.col_lower_[c]);
            if max_increase > gap.to_f64() {
                debug_assert!(localdomain.col_lower_[c] != -kHighsInf);
                debug_assert!(lpredcost[c] > tolerance);
                let newub = (gap / lpredcost[c] + localdomain.col_lower_[c] + mipdata.feastol).floor().to_f64();
                if newub >= localdomain.col_upper_[c] {
                    continue;
                }

                if globaldom.is_binary(col) {
                    bound_changes.push(HighsDomainChange { boundval: newub, column: col, boundtype: HighsBoundType::kUpper });
                } else {
                    localdomain.change_bound_col(mipdata.propagation(), HighsBoundType::kUpper, col, newub, Reason::unspecified());
                    if localdomain.infeasible() {
                        return;
                    }
                }
            } else if max_increase < (-gap).to_f64() {
                debug_assert!(localdomain.col_upper_[c] != kHighsInf);
                debug_assert!(lpredcost[c] < -tolerance);
                let newlb = (gap / lpredcost[c] + localdomain.col_upper_[c] - mipdata.feastol).ceil().to_f64();

                if newlb <= localdomain.col_lower_[c] {
                    continue;
                }

                if globaldom.is_binary(col) {
                    bound_changes.push(HighsDomainChange { boundval: newlb, column: col, boundtype: HighsBoundType::kLower });
                } else {
                    localdomain.change_bound_col(mipdata.propagation(), HighsBoundType::kLower, col, newlb, Reason::unspecified());
                    if localdomain.infeasible() {
                        return;
                    }
                }
            }
        }

        if !bound_changes.is_empty() {
            let mut inds: Vec<HighsInt> = Vec::new();
            let mut vals: Vec<f64> = Vec::new();
            let mut rhs: f64 = 0.0;

            if bound_changes.len() <= 100 && lp.compute_dual_proof(globaldom, upper_limit, &mut inds, &mut vals, &mut rhs, false) {
                let old_num_conflicts = conflictpool.get_num_conflicts();
                for domchg in &bound_changes {
                    if localdomain.is_active(domchg) {
                        continue;
                    }
                    localdomain.conflict_analyze_reconvergence(mipdata.conflict_inputs(), domchg, &inds, &vals, rhs, conflictpool, globaldom, pseudocost);
                }
                let added_constraints = conflictpool.get_num_conflicts() != old_num_conflicts;

                if added_constraints {
                    localdomain.propagate(mipdata.propagation());
                    if localdomain.infeasible() {
                        return;
                    }

                    bound_changes.retain(|domchg| !localdomain.is_active(domchg));
                }

                if !bound_changes.is_empty() {
                    for domchg in &bound_changes {
                        localdomain.change_bound(mipdata.propagation(), *domchg, Reason::unspecified());
                        if localdomain.infeasible() {
                            break;
                        }
                    }

                    if !localdomain.infeasible() {
                        localdomain.propagate(mipdata.propagation());
                    }
                }
            } else {
                for domchg in &bound_changes {
                    localdomain.change_bound(mipdata.propagation(), *domchg, Reason::unspecified());
                    if localdomain.infeasible() {
                        break;
                    }
                }

                if !localdomain.infeasible() {
                    localdomain.propagate(mipdata.propagation());
                }
            }
        }
    }

    pub fn add_root_redcost(&mut self, mipsolver: &HighsMipSolver, lpredcost: &[f64], lpobjective: f64) {
        let ncol = mipsolver.num_col() as usize;
        self.lurking_col_lower.resize(ncol, DoubleMultimap::new());
        self.lurking_col_upper.resize(ncol, DoubleMultimap::new());

        // SAFETY: the root LP, domain, conflict pool and pseudocost are
        // disjoint fields of the solver data, apart from this object. The
        // domain is passed as both local and global domain, as in the C++;
        // with getdualproof false the call touches neither.
        let mipdata = unsafe { &mut *mipsolver.mipdata_ptr() };
        {
            let dom: *mut HighsDomain = mipdata.get_domain_mut();
            let pool: *mut HighsConflictPool = mipdata.get_conflict_pool_mut();
            let pc: *mut HighsPseudocost = mipdata.get_pseudo_cost_mut();
            let feastol = mipdata.feastol;
            // Provided domains won't be used (only used for dual proof)
            unsafe {
                mipdata.get_lp_mut().compute_basic_degenerate_duals(feastol, &mut *dom, &mut *dom, &mut *pool, &mut *pc, false);
            }
        }
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.feastol;
        let lower_bound = mipdata.lower_bound;
        let domain = mipdata.get_domain();

        // Compute maximum number of steps per column with large domain
        // max_steps = 2 ** k, k = max(5, min(10 ,round(log(|D| / 10)))),
        // D = {col : integral_cols | (ub - lb) >= 512}
        let mut num_redcost_large_domain_cols: HighsInt = 0;
        for &col in &mipdata.integral_cols {
            let c = col as usize;
            if (domain.col_upper_[c] - domain.col_lower_[c]) >= 512.0 && lpredcost[c].abs() > feastol {
                num_redcost_large_domain_cols += 1;
            }
        }
        let mut max_num_steps_exp: HighsInt = 10;
        let mut expshift: i32 = 0;
        std_frexp((num_redcost_large_domain_cols / 10) as f64, &mut expshift);
        if expshift > 5 {
            expshift = expshift.min(max_num_steps_exp as i32);
            max_num_steps_exp = max_num_steps_exp - expshift as HighsInt + 5;
        }
        let max_num_steps: HighsInt = (1u64 << max_num_steps_exp) as HighsInt;

        // bounds whose absolute value is at least this are not handled: they
        // cannot be cast to HighsInt (kHighsIInf) or, for 64-bit HighsInt, leave
        // no room for the integer arithmetic in findLurkingBounds and are not
        // exact integers in double precision (kHighsInvMacheps)
        let max_bound = min_f(kHighsIInf as f64, kHighsInvMacheps);

        let find_lurking_bounds = |direction: HighsInt,
                                   input_bound: f64,
                                   input_other_bound: f64,
                                   lp_objective: f64,
                                   red_cost: f64,
                                   max_num_steps: HighsInt,
                                   max_num_steps_exp: HighsInt,
                                   lurking_bounds: &mut DoubleMultimap,
                                   other_lurking_bounds: &mut DoubleMultimap| {
            // bounds whose absolute value is at least maxBound cannot be handled
            if input_bound.abs() >= max_bound {
                return;
            }
            let bound = input_bound as HighsInt;

            if direction as f64 * red_cost == kHighsInf {
                lurking_bounds.clear();
                other_lurking_bounds.clear();
                lurking_bounds.entry(OrdF64(-kHighsInf)).or_default().push(bound);
                return;
            }

            let dir = direction as i64;
            let mut last_bound: i64;
            if direction as f64 * input_other_bound >= max_bound {
                // other bound cannot be handled, treat it as infinite
                last_bound = bound as i64 + dir * max_num_steps as i64;
                // keep the lurking bounds in the range of HighsInt
                last_bound = dir * (dir * last_bound).min(kHighsIInf as i64);
            } else {
                last_bound = input_other_bound as i64 - dir;
            }
            let mut step: i64 = 1;
            let range = dir * (last_bound - bound as i64);
            if range > max_num_steps as i64 {
                step = (range + max_num_steps as i64 - 1) >> max_num_steps_exp;
            }
            let shift = direction as f64 * (1.0 - 10.0 * feastol);
            step *= dir;

            let mut lurking_bound: i64 = bound as i64;
            while dir * lurking_bound <= dir * last_bound {
                let frac_bound = (lurking_bound - bound as i64) as f64 + shift;
                let required_cutoff_bound = frac_bound * red_cost + lp_objective;
                if required_cutoff_bound < lower_bound + feastol {
                    lurking_bound += step;
                    continue;
                }

                // check if we already have a better lurking bound stored
                let mut useful = true;
                'outer: for (_, vals) in lurking_bounds.range(OrdF64(required_cutoff_bound)..) {
                    for &v in vals {
                        useful = dir * v as i64 >= dir * (lurking_bound + step);
                        if !useful {
                            break 'outer;
                        }
                    }
                }
                if !useful {
                    lurking_bound += step;
                    continue;
                }

                // we have no better lurking bound stored; store this lurking
                // bound and check if it dominates one that is already stored.
                // emplace_hint at lower_bound(key) puts it before any equal
                // keys, so the entries before it are those with smaller keys.
                lurking_bounds.entry(OrdF64(required_cutoff_bound)).or_default().insert(0, lurking_bound as HighsInt);

                let mut emptied: Vec<OrdF64> = Vec::new();
                for (k, vals) in lurking_bounds.range_mut(..OrdF64(required_cutoff_bound)) {
                    vals.retain(|&v| !(dir * v as i64 >= dir * lurking_bound));
                    if vals.is_empty() {
                        emptied.push(*k);
                    }
                }
                for k in emptied {
                    lurking_bounds.remove(&k);
                }

                lurking_bound += step;
            }
        };

        for &col in &mipdata.integral_cols {
            let c = col as usize;
            let lb = domain.col_lower_[c];
            let ub = domain.col_upper_[c];

            let (lower, upper) = (&mut self.lurking_col_lower[c] as *mut DoubleMultimap, &mut self.lurking_col_upper[c] as *mut DoubleMultimap);
            // SAFETY: two distinct vectors.
            let (lower, upper) = unsafe { (&mut *lower, &mut *upper) };
            if lpredcost[c] > feastol {
                // col <= (cutoffbound - lpobj)/redcost + lb
                //  cutoffbound = (lurkub - lb) * redcost + lpobj
                find_lurking_bounds(1, lb, ub, lpobjective, lpredcost[c], max_num_steps, max_num_steps_exp, upper, lower);
            } else if lpredcost[c] < -feastol {
                // col >= (cutoffbound - lpobj)/redcost + ub
                //  cutoffbound = (lurklb - ub) * redcost + lpobj
                find_lurking_bounds(-1, ub, lb, lpobjective, lpredcost[c], max_num_steps, max_num_steps_exp, lower, upper);
            }
        }
    }
}
/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}
