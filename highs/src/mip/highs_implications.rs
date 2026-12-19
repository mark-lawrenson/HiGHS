//! Port of `mip/HighsImplications.h` and `mip/HighsImplications.cpp`.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::mip::highs_domain::{HighsDomain, ImplicationState, Propagation};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange, HighsSubstitution};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::HighsInt;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::{HighsVarType, kHighsIInf, kHighsTiny};
use crate::mip::highs_clique_table::{CliqueUpdates, CliqueVar, HighsCliqueTable};
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_domain::Reason;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::mip::mip_timer::kMipClockProbingImplications;
use crate::util::std_algo::partition;

const K_SKIP_BAD_VBDS: bool = true;
const K_USE_DUALS_FOR_BREAKING_TIES: bool = true;

pub(super) struct Probing<'a, 'b> {
    pub updates: &'a mut CliqueUpdates<'b>,
    pub cliquetable: &'a mut HighsCliqueTable,
    pub pseudocost: &'a mut HighsPseudocost,
}

impl HighsMipSolverData {
    pub(super) fn cleanup_varbounds(&mut self, col: HighsInt) {
        let parallel = self.parallel_lock_active();
        self.implications.cleanup_varbounds(col, &mut self.domains[0], &self.cliquetable, self.progress.upper_limit, parallel);
    }

    pub fn run_probing(&mut self, col: HighsInt, reductions: &mut HighsInt) -> bool {
        let mut updates = CliqueUpdates {
            parallel: self.parallel_lock_active(),
            upper_limit: self.progress.upper_limit,
            debug_solution: &self.debug_solution,
            nodequeue: &mut self.nodequeue,
            pruned_treeweight: &mut self.pruned_treeweight,
        };
        let mut probe = Probing {
            updates: &mut updates,
            cliquetable: &mut self.cliquetable,
            pseudocost: &mut self.pseudocosts[0],
        };
        self.implications.run_probing(&mut probe, &mut self.domains[0], col, reductions)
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

/// `HighsImplications::Implication`.
#[derive(Clone, Copy, Debug)]
pub struct Implication {
    pub lb: f64,
    pub ub: f64,
}

impl Default for Implication {
    fn default() -> Self {
        Implication { lb: -kHighsInf, ub: kHighsInf }
    }
}

/// `HighsImplications::ImplIdx`.
#[derive(Clone, Copy, Debug)]
pub struct ImplIdx {
    pub col: HighsInt,
    pub val: HighsInt,
}

impl ImplIdx {
    /// `operator size_t`.
    #[inline]
    pub fn index(&self) -> usize {
        debug_assert!(self.col >= 0);
        debug_assert!(self.val == 0 || self.val == 1);
        (2 * self.col + self.val) as usize
    }
}

/// `HighsImplications::VarBound`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VarBound {
    pub coef: f64,
    pub constant: f64,
    pub origin: HighsInt,
}

impl VarBound {
    pub fn min_value(&self) -> f64 {
        let m = self.coef.min(0.0);
        if self.constant.abs() >= kHighsInf || m.abs() >= kHighsInf {
            return self.constant + m;
        }
        f64::from(HighsCDouble::from(self.constant) + m)
    }

    pub fn max_value(&self) -> f64 {
        let m = self.coef.max(0.0);
        if self.constant.abs() >= kHighsInf || m.abs() >= kHighsInf {
            return self.constant + m;
        }
        f64::from(HighsCDouble::from(self.constant) + m)
    }
}

/// `HighsImplications::TentativeFixing::Direction`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Direction {
    #[default]
    Undecided,
    FixLower,
    FixUpper,
}

/// `HighsImplications::TentativeFixing`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TentativeFixing {
    pub down_probe: Direction,
    pub up_probe: Direction,
}

impl TentativeFixing {
    pub fn is_undecided(&self) -> bool {
        self.down_probe == Direction::Undecided && self.up_probe == Direction::Undecided
    }

    pub fn record(&mut self, up_probing: bool, boundtype: HighsBoundType) {
        let probe = if up_probing { &mut self.up_probe } else { &mut self.down_probe };
        if *probe != Direction::Undecided {
            return;
        }
        *probe = if boundtype == HighsBoundType::kLower { Direction::FixUpper } else { Direction::FixLower };
    }

    pub fn clear(&mut self) {
        self.down_probe = Direction::Undecided;
        self.up_probe = Direction::Undecided;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BoundRules {
    feastol: f64,
    epsilon: f64,
    debug_solution: HighsDebugSol,
}

pub struct HighsImplications {
    pub next_cleanup_call: HighsInt,
    pub implications_down: Vec<HighsDomainChange>,
    pub implications_up: Vec<HighsDomainChange>,
    pub implications: Vec<HighsHashTree<HighsInt, Implication>>,
    pub reverse_implications: Vec<HighsHashTree<HighsInt, bool>>,
    pub has_probed: Vec<u8>,
    pub num_implications: i64,
    pub num_var_bounds: i64,
    pub max_var_bounds: i64,

    pub vubs: Vec<HighsHashTree<HighsInt, VarBound>>,
    pub vlbs: Vec<HighsHashTree<HighsInt, VarBound>>,

    pub dual_fix_probing_bin_inds_: Vec<HighsInt>,
    pub dual_fix_probing_bin_flags_: Vec<TentativeFixing>,
    pub row_to_var_bounds: Vec<HighsHashTree<HighsInt, HighsInt>>,

    pub(crate) rules: BoundRules,
    pub substitutions: Vec<HighsSubstitution>,
    pub colsubstituted: Vec<u8>,

    pub store_lifting_opportunity: Option<Box<dyn FnMut(HighsInt, HighsInt, HighsInt, f64) + Send + Sync>>,
}

impl HighsImplications {
    pub fn new(mipsolver: &HighsMipSolver) -> Self {
        let mut s = HighsImplications {
            next_cleanup_call: mipsolver.num_nonzero(),
            implications_down: Vec::new(),
            implications_up: Vec::new(),
            implications: Vec::new(),
            reverse_implications: Vec::new(),
            has_probed: Vec::new(),
            num_implications: 0,
            num_var_bounds: 0,
            max_var_bounds: 0,
            vubs: Vec::new(),
            vlbs: Vec::new(),
            dual_fix_probing_bin_inds_: Vec::new(),
            dual_fix_probing_bin_flags_: Vec::new(),
            row_to_var_bounds: Vec::new(),
            rules: BoundRules {
                feastol: mipsolver.options().mip_feasibility_tolerance,
                epsilon: mipsolver.options().small_matrix_value,
                debug_solution: HighsDebugSol::new(),
            },
            substitutions: Vec::new(),
            colsubstituted: Vec::new(),
            store_lifting_opportunity: None,
        };
        s.resize(mipsolver.num_col(), mipsolver.num_row());
        s
    }

    pub fn reset(&mut self, domain: &HighsDomain) {
        self.colsubstituted = Vec::new();
        self.implications = Vec::new();
        self.has_probed = Vec::new();
        self.reverse_implications = Vec::new();
        self.num_implications = 0;
        self.vubs = Vec::new();
        self.vlbs = Vec::new();
        self.dual_fix_probing_bin_inds_.clear();
        self.row_to_var_bounds = Vec::new();
        self.resize(domain.col_lower_.len() as HighsInt, domain.num_model_rows());
        self.num_var_bounds = 0;
        self.next_cleanup_call = domain.num_model_nonzeros();
    }

    pub fn resize(&mut self, ncols: HighsInt, nrows: HighsInt) {
        let n = ncols as usize;
        self.implications.resize_with(2 * n, Default::default);
        self.has_probed.resize(2 * n, 0);
        self.reverse_implications.resize_with(n, Default::default);
        self.colsubstituted.resize(n, 0);
        self.vubs.resize_with(n, Default::default);
        self.vlbs.resize_with(n, Default::default);
        self.row_to_var_bounds.resize_with(nrows as usize, Default::default);
        self.max_var_bounds = Self::calc_max_var_bounds(ncols);
        self.dual_fix_probing_bin_inds_.reserve(n);
        self.dual_fix_probing_bin_flags_.clear();
        self.dual_fix_probing_bin_flags_.resize(n, TentativeFixing::default());
    }

    pub const fn calc_max_var_bounds(numcol: HighsInt) -> i64 {
        5000000i64 + 10 * numcol as i64
    }

    pub fn get_num_implications(&self) -> HighsInt {
        self.num_implications as HighsInt
    }

    pub fn probed_before(&self, col: HighsInt, val: bool) -> bool {
        self.has_probed[ImplIdx { col, val: val as HighsInt }.index()] != 0
    }

    fn compute_implications(&mut self, md: &mut Probing<'_, '_>, globaldomain: &mut HighsDomain, col: HighsInt, val: bool) -> bool {
        let updates = &mut *md.updates;
        let state = ImplicationState { bounds: &self.implications, upper_limit: updates.upper_limit, parallel: updates.parallel };
        let cliquetable = &mut *md.cliquetable;
        let ctx = state.with_cliques(cliquetable);
        globaldomain.propagate(ctx);
        if globaldomain.infeasible() || globaldomain.is_fixed(col) {
            return true;
        }

        // record redundant rows for lifting
        debug_assert!(globaldomain.get_redundant_rows().size() == 0);
        if self.store_lifting_opportunity.is_some() {
            globaldomain.set_record_redundant_rows(true);
        }

        let changedend = globaldomain.get_changed_cols().len();

        let dual_fix_probing_active = globaldomain.get_dual_fix_probing_active();
        if dual_fix_probing_active {
            globaldomain.begin_probing();
        }

        let stackimplicstart = globaldomain.get_domain_change_stack().len() as HighsInt + 1;
        let mut num_implications = -stackimplicstart;
        // Backtrack must stop at the probe, preserving earlier global bounds.
        if val {
            globaldomain.change_bound_col(ctx, HighsBoundType::kLower, col, 1.0, Reason::branching());
        } else {
            globaldomain.change_bound_col(ctx, HighsBoundType::kUpper, col, 0.0, Reason::branching());
        }

        let mut store_lifting_opportunities = |globaldomain: &mut HighsDomain| {
            if let Some(f) = self.store_lifting_opportunity.as_mut() {
                let rows: Vec<HighsInt> = globaldomain.get_redundant_rows().iter().map(|e| *e.key()).collect();
                for row in rows {
                    f(row, col, if val { 1 } else { 0 }, (if val { -1.0 } else { 1.0 }) * globaldomain.get_redundant_row_value(row));
                }
                globaldomain.clear_redundant_rows();
                globaldomain.set_record_redundant_rows(false);
            }
        };

        let do_backtrack = |globaldomain: &mut HighsDomain| {
            globaldomain.backtrack(state.upper_limit);
            globaldomain.clear_changed_cols_from(changedend);
        };

        if !globaldomain.infeasible() {
            globaldomain.propagate_with_lifting(ctx, Some(&mut store_lifting_opportunities));
        }
        if dual_fix_probing_active {
            globaldomain.get_dual_fix_probing_propagation().end_probing();
        }

        if globaldomain.infeasible() {
            store_lifting_opportunities(globaldomain);
            do_backtrack(globaldomain);
            cliquetable.vertex_infeasible(state, globaldomain, col, val as HighsInt);
            return true;
        }

        let stackimplicend = globaldomain.get_domain_change_stack().len() as HighsInt;
        num_implications += stackimplicend;
        md.pseudocost.add_inference_observation(col, num_implications, val);

        let mut orig_stack_copy: Vec<HighsDomainChange> = Vec::new();
        if dual_fix_probing_active {
            orig_stack_copy = globaldomain.get_domain_change_stack()[stackimplicstart as usize..stackimplicend as usize].to_vec();
        }

        let mut implics = std::mem::take(if val { &mut self.implications_up } else { &mut self.implications_down });
        implics.clear();
        implics.reserve(num_implications.max(0) as usize);

        let num_entries = cliquetable.get_num_entries();
        let max_entries = 100000 + globaldomain.num_model_nonzeros();

        let unsafe_stack_start =
            if dual_fix_probing_active { globaldomain.get_dual_fix_probing_propagation().get_zero_cost_fixing_position() } else { stackimplicend };
        let mut safe_implics_end: HighsInt = 0;

        {
            let domchgstack = globaldomain.get_domain_change_stack();
            let domchgreason = globaldomain.get_domain_change_reason();
            for i in stackimplicstart..stackimplicend {
                let iu = i as usize;
                if domchgreason[iu].type_ == Reason::kCliqueTable && ((domchgreason[iu].index >> 1) == col || num_entries >= max_entries) {
                    continue;
                }

                implics.push(domchgstack[iu]);
                if i < unsafe_stack_start {
                    safe_implics_end += 1;
                }
            }
        }

        // inform caller about lifting opportunities
        store_lifting_opportunities(globaldomain);

        // backtrack
        do_backtrack(globaldomain);

        for implic in &orig_stack_copy {
            if globaldomain.is_binary(implic.column) {
                self.record_tentative_cliques(val as HighsInt, implic);
            }
        }

        let safe_end = safe_implics_end as usize;
        if safe_end < implics.len() {
            let binstart = safe_end + partition(&mut implics[safe_end..], |a| !globaldomain.is_binary(a.column));
            implics.truncate(binstart);
        }

        // add the implications of binary variables to the clique table
        let binstart = partition(&mut implics[..safe_end], |a| !globaldomain.is_binary(a.column));

        let mut clique = [CliqueVar::new(col, val as HighsInt), CliqueVar::default()];

        let state = self.state(updates.upper_limit, updates.parallel);
        for i in binstart..safe_end {
            if implics[i].boundtype == HighsBoundType::kLower {
                clique[1] = CliqueVar::new(implics[i].column, 0);
            } else {
                clique[1] = CliqueVar::new(implics[i].column, 1);
            }

            cliquetable.add_clique(updates, state, globaldomain, &mut clique, false, kHighsIInf);
            if globaldomain.infeasible() || globaldomain.is_fixed(col) {
                *if val { &mut self.implications_up } else { &mut self.implications_down } = implics;
                return true;
            }
        }

        let num_erased_binaries = (safe_end - binstart) as HighsInt;
        implics.drain(binstart..safe_end);
        safe_implics_end -= num_erased_binaries;

        // store variable bounds derived from implications
        for i in 0..safe_implics_end as usize {
            let d = implics[i];
            let c = d.column as usize;
            if d.boundtype == HighsBoundType::kLower {
                if val {
                    if globaldomain.col_lower_[c] != -kHighsInf {
                        self.add_vlb(globaldomain, d.column, col, d.boundval - globaldomain.col_lower_[c], globaldomain.col_lower_[c], -1);
                    }
                } else {
                    // in case the lower bound is infinite the varbound can
                    // still be tightened as soon as a finite upper bound is
                    // known because the offset is finite
                    self.add_vlb(globaldomain, d.column, col, globaldomain.col_lower_[c] - d.boundval, d.boundval, -1);
                }
            } else if val {
                if globaldomain.col_upper_[c] != kHighsInf {
                    self.add_vub(globaldomain, d.column, col, d.boundval - globaldomain.col_upper_[c], globaldomain.col_upper_[c], -1);
                }
            } else {
                self.add_vub(globaldomain, d.column, col, globaldomain.col_upper_[c] - d.boundval, d.boundval, -1);
            }
        }

        let idx = ImplIdx { col, val: val as HighsInt };
        self.has_probed[idx.index()] = 1;
        for i in 0..safe_implics_end as usize {
            let d = implics[i];
            let mut implication = Implication::default();
            if d.boundtype == HighsBoundType::kLower {
                implication.lb = d.boundval;
            } else {
                implication.ub = d.boundval;
            }
            self.add_implication(idx, d.column, implication);
        }

        pdqsort_by(&mut implics, |a, b| a.column < b.column);
        *if val { &mut self.implications_up } else { &mut self.implications_down } = implics;

        false
    }

    pub fn too_many_var_bounds(&self) -> bool {
        self.num_var_bounds >= self.max_var_bounds
    }

    pub fn add_implication(&mut self, idx: ImplIdx, impl_col: HighsInt, implic: Implication) {
        let (cur, inserted) = self.implications[idx.index()].insert_or_get(impl_col, implic);

        if !inserted {
            if cur.lb == -kHighsInf && implic.lb != -kHighsInf {
                self.num_implications += 1;
            }
            if cur.ub == kHighsInf && implic.ub != kHighsInf {
                self.num_implications += 1;
            }
            cur.lb = max_f(implic.lb, cur.lb);
            cur.ub = min_f(implic.ub, cur.ub);
        } else {
            if implic.lb != -kHighsInf {
                self.num_implications += 1;
            }
            if implic.ub != kHighsInf {
                self.num_implications += 1;
            }
        }

        self.reverse_implications[impl_col as usize].insert_or_get(idx.col, false);
    }

    pub fn strengthen_var_bound(&self, vbnd: &mut VarBound, multiplier: HighsInt) {
        // try to strengthen variable bound constraint x + a * y <= b by computing
        // MIR cut. since x is a general-integer variable (with integral bounds) and
        // its coefficient is 1.0, it is not shifted (or complemented). similarly,
        // since y is a binary variable (i.e., its lower bound is 0.0), it does not
        // need to be shifted, and we also do not try to complement it.
        if vbnd.coef.abs() == kHighsInf || vbnd.constant.abs() == kHighsInf {
            return;
        }
        const F0MIN: f64 = 0.005;
        const F0MAX: f64 = 0.995;
        let m = multiplier as f64;
        let downrhs = (m * vbnd.constant).floor();
        let f0 = m * vbnd.constant - downrhs;
        if f0 < F0MIN || f0 > F0MAX {
            return;
        }
        let downaj = (-m * vbnd.coef + kHighsTiny).floor();
        let fj = -m * vbnd.coef - downaj;
        vbnd.constant = m * downrhs;
        vbnd.coef = -m * (downaj + max_f(fj - f0, 0.0) / (1.0 - f0));
    }

    /// `addVUB(col, vubcol, vubcoef, vubconstant, origin = -1)`.
    pub fn add_vub(&mut self, domain: &HighsDomain, col: HighsInt, vubcol: HighsInt, vubcoef: f64, vubconstant: f64, origin: HighsInt) {
        let ub = domain.col_upper_[col as usize];
        let integral = domain.variable_type(col) != HighsVarType::kContinuous;
        self.add_vub_bound(col, vubcol, vubcoef, vubconstant, ub, integral, origin);
    }

    /// `addVUB(col, vubcol, vubcoef, vubconstant, colupperbound, colisinteger, origin = -1)`.
    pub fn add_vub_bound(
        &mut self,
        col: HighsInt,
        vubcol: HighsInt,
        vubcoef: f64,
        vubconstant: f64,
        colupperbound: f64,
        colisinteger: bool,
        origin: HighsInt,
    ) {
        // assume that VUBs do not have infinite coefficients and infinite constant
        // terms since such VUBs effectively evaluate to NaN.
        debug_assert!(vubcoef.abs() != kHighsInf || vubconstant.abs() != kHighsInf);
        if self.too_many_var_bounds() {
            return;
        }

        let mut vub = VarBound { coef: vubcoef, constant: vubconstant, origin };

        if colisinteger {
            // try to strengthen VUB
            self.strengthen_var_bound(&mut vub, 1);
            if vub.coef == 0.0 {
                return;
            }
        }

        let md = self.rules;
        md.debug_solution.check_vub(col, vubcol, vubcoef, vubconstant);

        let min_bound = vub.min_value();
        if min_bound >= colupperbound - md.feastol {
            return;
        }

        let (currentvub, inserted) = self.vubs[col as usize].insert_or_get(vubcol, vub);

        if !inserted {
            let current_min_bound = currentvub.min_value();
            if min_bound < current_min_bound - md.feastol {
                currentvub.coef = vub.coef;
                currentvub.constant = vub.constant;
                currentvub.origin = vub.origin;
            }
        } else {
            self.num_var_bounds += 1;
        }

        if origin >= 0 {
            self.row_to_var_bounds[origin as usize].insert(col, vubcol);
        }
    }

    /// `addVLB(col, vlbcol, vlbcoef, vlbconstant, origin = -1)`.
    pub fn add_vlb(&mut self, domain: &HighsDomain, col: HighsInt, vlbcol: HighsInt, vlbcoef: f64, vlbconstant: f64, origin: HighsInt) {
        let lb = domain.col_lower_[col as usize];
        let integral = domain.variable_type(col) != HighsVarType::kContinuous;
        self.add_vlb_bound(col, vlbcol, vlbcoef, vlbconstant, lb, integral, origin);
    }

    /// `addVLB(col, vlbcol, vlbcoef, vlbconstant, collowerbound, colisinteger, origin = -1)`.
    pub fn add_vlb_bound(
        &mut self,
        col: HighsInt,
        vlbcol: HighsInt,
        vlbcoef: f64,
        vlbconstant: f64,
        collowerbound: f64,
        colisinteger: bool,
        origin: HighsInt,
    ) {
        // assume that VLBs do not have infinite coefficients and infinite constant
        // terms since such VLBs effectively evaluate to NaN.
        debug_assert!(vlbcoef.abs() != kHighsInf || vlbconstant.abs() != kHighsInf);
        if self.too_many_var_bounds() {
            return;
        }

        let mut vlb = VarBound { coef: vlbcoef, constant: vlbconstant, origin };

        if colisinteger {
            // try to strengthen VLB
            self.strengthen_var_bound(&mut vlb, -1);
            if vlb.coef == 0.0 {
                return;
            }
        }

        let md = self.rules;
        md.debug_solution.check_vlb(col, vlbcol, vlbcoef, vlbconstant);

        let max_bound = vlb.max_value();
        if max_bound <= collowerbound + md.feastol {
            return;
        }

        let (currentvlb, inserted) = self.vlbs[col as usize].insert_or_get(vlbcol, vlb);

        if !inserted {
            let current_max_bound = currentvlb.max_value();
            if max_bound > current_max_bound + md.feastol {
                currentvlb.coef = vlb.coef;
                currentvlb.constant = vlb.constant;
                currentvlb.origin = vlb.origin;
            }
        } else {
            self.num_var_bounds += 1;
        }

        if origin >= 0 {
            self.row_to_var_bounds[origin as usize].insert(col, vlbcol);
        }
    }

    /// Inline in the C++ header.
    pub fn column_transformed(&mut self, col: HighsInt, scale: f64, constant: f64) {
        let c = col as usize;
        // Update implications affected by transformation
        let implications = &mut self.implications;
        self.reverse_implications[c].for_each(|&bin_col, _| {
            for val in 0..2 {
                if let Some(implic) = implications[ImplIdx { col: bin_col, val }.index()].find_mut(&col) {
                    if scale < 0.0 {
                        std::mem::swap(&mut implic.lb, &mut implic.ub);
                    }
                    implic.lb -= constant;
                    implic.lb /= scale;
                    implic.ub -= constant;
                    implic.ub /= scale;
                }
            }
        });

        // Update variable bounds affected by transformation
        if scale < 0.0 {
            std::mem::swap(&mut self.vubs[c], &mut self.vlbs[c]);
        }

        let transform_vbd = |_: &HighsInt, vbd: &mut VarBound| {
            vbd.constant -= constant;
            vbd.constant /= scale;
            vbd.coef /= scale;
        };

        self.vlbs[c].for_each_mut(transform_vbd);
        self.vubs[c].for_each_mut(transform_vbd);

        // Update substitutions affected by transformation
        for substitution in self.substitutions.iter_mut() {
            if substitution.substcol == col {
                substitution.offset -= constant;
                substitution.offset /= scale;
                substitution.scale /= scale;
            }
        }
    }

    pub fn get_vlbs(&self, col: HighsInt) -> &HighsHashTree<HighsInt, VarBound> {
        &self.vlbs[col as usize]
    }

    pub fn get_vubs(&self, col: HighsInt) -> &HighsHashTree<HighsInt, VarBound> {
        &self.vubs[col as usize]
    }

    pub fn row_modified(&mut self, row: HighsInt) {
        let (vlbs, vubs) = (&mut self.vlbs, &mut self.vubs);
        self.row_to_var_bounds[row as usize].for_each(|&col, &binary_col| {
            if let Some(vb) = vlbs[col as usize].find_mut(&binary_col) {
                if vb.origin == row {
                    vb.origin = -1;
                }
            }
            if let Some(vb) = vubs[col as usize].find_mut(&binary_col) {
                if vb.origin == row {
                    vb.origin = -1;
                }
            }
        });
        self.row_to_var_bounds[row as usize].clear();
    }

    pub fn get_row_var_bounds(&self, row: HighsInt) -> &HighsHashTree<HighsInt, HighsInt> {
        &self.row_to_var_bounds[row as usize]
    }

    pub fn get_best_vub(&self, nodequeue: &HighsNodeQueue, col: HighsInt, lp_solution: &HighsSolution, best_ub: &mut f64, globaldom: &HighsDomain) -> (HighsInt, VarBound) {
        let feastol = self.rules.feastol;
        let mut best_vub: (HighsInt, VarBound) = (-1, VarBound { coef: 0.0, constant: kHighsInf, origin: -1 });
        let mut minbest_ub = *best_ub;
        let mut best_ub_dist = kHighsInf;
        let mut bestvubnodes: i64 = 0;

        let c = col as usize;
        let mut scale = globaldom.col_upper_[c] - globaldom.col_lower_[c];
        if scale == kHighsInf {
            scale = 1.0;
        } else {
            scale = 1.0 / scale;
        }

        self.vubs[c].for_each(|&vub_col, vub| {
            if vub.coef == kHighsInf {
                return;
            }
            if globaldom.is_fixed(vub_col) {
                return;
            }
            debug_assert!(globaldom.is_binary(vub_col));
            let vc = vub_col as usize;
            let vubval = lp_solution.col_value[vc] * vub.coef + vub.constant;
            let mut ub_dist = max_f(0.0, vubval - lp_solution.col_value[c]);

            let y_dist = feastol + if vub.coef > 0.0 { 1.0 - lp_solution.col_value[vc] } else { lp_solution.col_value[vc] };
            // skip variable bound if the distance towards the variable bound
            // constraint is larger than the distance to the point where the
            // binary column is relaxed to its weakest bound
            let norm2 = 1.0 + vub.coef * vub.coef;
            if K_SKIP_BAD_VBDS && ub_dist * ub_dist > y_dist * y_dist * norm2 {
                return;
            }

            ub_dist *= scale;
            if ub_dist <= best_ub_dist + feastol {
                let minvubval = vub.min_value();
                let vubnodes = if vub.coef > 0.0 { nodequeue.num_nodes_down(vub_col) } else { nodequeue.num_nodes_up(vub_col) };

                // isVubBetter
                let better = 'b: {
                    if ub_dist < best_ub_dist - feastol {
                        break 'b true;
                    }
                    if vubnodes > bestvubnodes {
                        break 'b true;
                    }
                    if vubnodes < bestvubnodes {
                        break 'b false;
                    }
                    if minvubval < minbest_ub - feastol {
                        break 'b true;
                    }
                    if K_USE_DUALS_FOR_BREAKING_TIES {
                        if minvubval > minbest_ub + feastol {
                            break 'b false;
                        }
                        if lp_solution.col_dual[vc] / vub.coef - lp_solution.col_dual[best_vub.0 as usize] / best_vub.1.coef > feastol {
                            break 'b true;
                        }
                    }
                    false
                };

                if better {
                    *best_ub = vubval;
                    minbest_ub = minvubval;
                    best_vub = (vub_col, *vub);
                    bestvubnodes = vubnodes;
                    best_ub_dist = ub_dist;
                }
            }
        });

        best_vub
    }

    pub fn get_best_vlb(&self, nodequeue: &HighsNodeQueue, col: HighsInt, lp_solution: &HighsSolution, best_lb: &mut f64, globaldom: &HighsDomain) -> (HighsInt, VarBound) {
        let feastol = self.rules.feastol;
        let mut best_vlb: (HighsInt, VarBound) = (-1, VarBound { coef: 0.0, constant: -kHighsInf, origin: -1 });
        let mut maxbestlb = *best_lb;
        let mut best_lb_dist = kHighsInf;
        let mut bestvlbnodes: i64 = 0;

        let c = col as usize;
        let mut scale = globaldom.col_upper_[c] - globaldom.col_lower_[c];
        if scale == kHighsInf {
            scale = 1.0;
        } else {
            scale = 1.0 / scale;
        }

        self.vlbs[c].for_each(|&vlb_col, vlb| {
            if vlb.coef == -kHighsInf {
                return;
            }
            if globaldom.is_fixed(vlb_col) {
                return;
            }
            debug_assert!(globaldom.is_binary(vlb_col));
            let vc = vlb_col as usize;
            let vlbval = lp_solution.col_value[vc] * vlb.coef + vlb.constant;
            let mut lb_dist = max_f(0.0, lp_solution.col_value[c] - vlbval);

            let y_dist = feastol + if vlb.coef > 0.0 { lp_solution.col_value[vc] } else { 1.0 - lp_solution.col_value[vc] };

            let norm2 = 1.0 + vlb.coef * vlb.coef;
            if K_SKIP_BAD_VBDS && lb_dist * lb_dist > y_dist * y_dist * norm2 {
                return;
            }

            // scale the distance as if the bounded column was scaled to have ub-lb=1
            lb_dist *= scale;
            if lb_dist <= best_lb_dist + feastol {
                let maxvlbval = vlb.max_value();
                let vlbnodes = if vlb.coef > 0.0 { nodequeue.num_nodes_up(vlb_col) } else { nodequeue.num_nodes_down(vlb_col) };

                // isVlbBetter
                let better = 'b: {
                    if lb_dist < best_lb_dist - feastol {
                        break 'b true;
                    }
                    if vlbnodes > bestvlbnodes {
                        break 'b true;
                    }
                    if vlbnodes < bestvlbnodes {
                        break 'b false;
                    }
                    if maxvlbval > maxbestlb + feastol {
                        break 'b true;
                    }
                    if K_USE_DUALS_FOR_BREAKING_TIES {
                        if maxvlbval < maxbestlb - feastol {
                            break 'b false;
                        }
                        if lp_solution.col_dual[vc] / vlb.coef - lp_solution.col_dual[best_vlb.0 as usize] / best_vlb.1.coef < -feastol {
                            break 'b true;
                        }
                    }
                    false
                };

                if better {
                    *best_lb = vlbval;
                    maxbestlb = maxvlbval;
                    best_vlb = (vlb_col, *vlb);
                    bestvlbnodes = vlbnodes;
                    best_lb_dist = lb_dist;
                }
            }
        });

        best_vlb
    }

    fn run_probing(&mut self, md: &mut Probing<'_, '_>, globaldomain: &mut HighsDomain, col: HighsInt, num_reductions: &mut HighsInt) -> bool {
        if globaldomain.is_binary(col) && !self.probed_before(col, true) && !self.probed_before(col, false) && md.cliquetable.get_substitution(col).is_none() {
            let dual_fix_probing_active = globaldomain.get_dual_fix_probing_active();
            if dual_fix_probing_active {
                self.clear_tentative_cliques();
                globaldomain.get_dual_fix_probing_propagation().set_zero_cost_fixing_position(kHighsIInf);
            }

            let mut infeasible = self.compute_implications(md, globaldomain, col, true);
            if globaldomain.infeasible() {
                return true;
            }
            if infeasible {
                return true;
            }
            if md.cliquetable.get_substitution(col).is_some() {
                return true;
            }

            infeasible = self.compute_implications(md, globaldomain, col, false);
            if globaldomain.infeasible() {
                return true;
            }
            if infeasible {
                return true;
            }
            if md.cliquetable.get_substitution(col).is_some() {
                return true;
            }

            if dual_fix_probing_active && !self.dual_fix_probing_bin_inds_.is_empty() {
                let updates = &mut *md.updates;
                let state = self.state(updates.upper_limit, updates.parallel);
                let cliquetable = &mut *md.cliquetable;
                let mut clique = [CliqueVar::default(); 2];
                for &k in self.dual_fix_probing_bin_inds_.iter() {
                    let ku = k as usize;
                    if !globaldomain.is_binary(k) || self.colsubstituted[ku] != 0 {
                        continue;
                    }
                    if globaldomain.infeasible() {
                        return true;
                    }
                    let f = self.dual_fix_probing_bin_flags_[ku];
                    if f.is_undecided() {
                        continue;
                    }
                    if f.down_probe == Direction::FixLower && f.up_probe == Direction::FixLower {
                        let v = globaldomain.col_lower_[ku];
                        globaldomain.fix_col(state.with_cliques(cliquetable), k, v, Reason::unspecified());
                    } else if f.down_probe == Direction::FixUpper && f.up_probe == Direction::FixUpper {
                        let v = globaldomain.col_upper_[ku];
                        globaldomain.fix_col(state.with_cliques(cliquetable), k, v, Reason::unspecified());
                    } else if f.down_probe == Direction::FixUpper && f.up_probe == Direction::FixLower && !cliquetable.is_full() {
                        clique[0] = CliqueVar::new(col, 1);
                        clique[1] = CliqueVar::new(k, 1);
                        cliquetable.add_clique(updates, state, globaldomain, &mut clique, false, kHighsIInf);
                        clique[0] = CliqueVar::new(col, 0);
                        clique[1] = CliqueVar::new(k, 0);
                        cliquetable.add_clique(updates, state, globaldomain, &mut clique, false, kHighsIInf);
                    } else if f.down_probe == Direction::FixLower && f.up_probe == Direction::FixUpper && !cliquetable.is_full() {
                        clique[0] = CliqueVar::new(col, 1);
                        clique[1] = CliqueVar::new(k, 0);
                        cliquetable.add_clique(updates, state, globaldomain, &mut clique, false, kHighsIInf);
                        clique[0] = CliqueVar::new(col, 0);
                        clique[1] = CliqueVar::new(k, 1);
                        cliquetable.add_clique(updates, state, globaldomain, &mut clique, false, kHighsIInf);
                    }
                    if globaldomain.infeasible() {
                        return true;
                    }
                }

                self.clear_tentative_cliques();
            }

            let nimplicsdown = self.implications_down.len();
            let nimplicsup = self.implications_up.len();
            let mut u = 0usize;
            let mut d = 0usize;

            while u < nimplicsup && d < nimplicsdown {
                if self.implications_up[u].column < self.implications_down[d].column {
                    u += 1;
                } else if self.implications_down[d].column < self.implications_up[u].column {
                    d += 1;
                } else {
                    debug_assert!(self.implications_up[u].column == self.implications_down[d].column);
                    let implcol = self.implications_up[u].column;
                    let ic = implcol as usize;
                    let mut lb_down = globaldomain.col_lower_[ic];
                    let mut ub_down = globaldomain.col_upper_[ic];
                    let mut lb_up = lb_down;
                    let mut ub_up = ub_down;

                    loop {
                        let ch = self.implications_down[d];
                        if ch.boundtype == HighsBoundType::kLower {
                            lb_down = max_f(lb_down, ch.boundval);
                        } else {
                            ub_down = min_f(ub_down, ch.boundval);
                        }
                        d += 1;
                        if !(d < nimplicsdown && self.implications_down[d].column == implcol) {
                            break;
                        }
                    }

                    loop {
                        let ch = self.implications_up[u];
                        if ch.boundtype == HighsBoundType::kLower {
                            lb_up = max_f(lb_up, ch.boundval);
                        } else {
                            ub_up = min_f(ub_up, ch.boundval);
                        }
                        u += 1;
                        if !(u < nimplicsup && self.implications_up[u].column == implcol) {
                            break;
                        }
                    }

                    if self.colsubstituted[ic] != 0 || globaldomain.is_fixed(implcol) {
                        continue;
                    }

                    if lb_down == ub_down && lb_up == ub_up && (lb_down - lb_up).abs() > globaldomain.feastol() {
                        let substitution = HighsSubstitution { substcol: implcol, staycol: col, offset: lb_down, scale: lb_up - lb_down };
                        self.substitutions.push(substitution);
                        self.colsubstituted[ic] = 1;
                        *num_reductions += 1;
                    } else if !md.updates.parallel {
                        let lb = min_f(lb_down, lb_up);
                        let ub = max_f(ub_down, ub_up);
                        let ctx = self.state(md.updates.upper_limit, false).with_cliques(md.cliquetable);

                        if lb > globaldomain.col_lower_[ic] {
                            globaldomain.change_bound_col(ctx, HighsBoundType::kLower, implcol, lb, Reason::unspecified());
                            *num_reductions += 1;
                            if globaldomain.infeasible() {
                                return true;
                            }
                        }

                        if ub < globaldomain.col_upper_[ic] {
                            globaldomain.change_bound_col(ctx, HighsBoundType::kUpper, implcol, ub, Reason::unspecified());
                            *num_reductions += 1;
                            if globaldomain.infeasible() {
                                return true;
                            }
                        }
                    }
                }
            }

            self.has_probed[ImplIdx { col, val: 0 }.index()] = 1;
            self.has_probed[ImplIdx { col, val: 1 }.index()] = 1;
            return true;
        }

        false
    }

    pub fn reindex_rows(&mut self, nrows: HighsInt, new_row_index: &[HighsInt]) {
        self.row_to_var_bounds.clear();
        self.row_to_var_bounds.resize_with(nrows as usize, Default::default);

        let rtv = &mut self.row_to_var_bounds;
        for col in 0..self.vlbs.len() as HighsInt {
            self.vlbs[col as usize].for_each_mut(|&vlb_col, vlb| {
                if vlb.origin >= 0 {
                    vlb.origin = new_row_index[vlb.origin as usize];
                    if vlb.origin >= 0 {
                        rtv[vlb.origin as usize].insert(col, vlb_col);
                    }
                }
            });
            self.vubs[col as usize].for_each_mut(|&vub_col, vub| {
                if vub.origin >= 0 {
                    vub.origin = new_row_index[vub.origin as usize];
                    if vub.origin >= 0 {
                        rtv[vub.origin as usize].insert(col, vub_col);
                    }
                }
            });
        }
    }

    pub fn rebuild(&mut self, globaldomain: &HighsDomain, stack: &crate::presolve::highs_postsolve_stack::HighsPostsolveStack, orig2reducedcol: &[HighsInt], orig2reducedrow: &[HighsInt]) {
        let oldvlbs = std::mem::take(&mut self.vlbs);
        let oldvubs = std::mem::take(&mut self.vubs);
        let oldimplications = std::mem::take(&mut self.implications);

        let n = globaldomain.col_lower_.len();
        self.colsubstituted = Vec::new();
        self.implications = Vec::new();
        self.has_probed = Vec::new();
        self.reverse_implications = Vec::new();

        self.implications.resize_with(2 * n, Default::default);
        self.has_probed.resize(2 * n, 0);
        self.reverse_implications.resize_with(n, Default::default);
        self.colsubstituted.resize(n, 0);
        self.substitutions.clear();
        self.vubs = Vec::new();
        self.vubs.resize_with(n, Default::default);
        self.vlbs = Vec::new();
        self.vlbs.resize_with(n, Default::default);
        self.dual_fix_probing_bin_inds_.clear();
        self.dual_fix_probing_bin_inds_.reserve(n);
        self.dual_fix_probing_bin_flags_.clear();
        self.dual_fix_probing_bin_flags_.resize(n, TentativeFixing::default());
        self.row_to_var_bounds = Vec::new();
        self.row_to_var_bounds.resize_with(globaldomain.num_model_rows() as usize, Default::default);
        self.num_implications = 0;
        self.num_var_bounds = 0;
        let oldncols = oldvubs.len();

        self.next_cleanup_call = globaldomain.num_model_nonzeros();
        for i in 0..oldncols {
            if i >= orig2reducedcol.len() {
                println!("HighsImplications::rebuild i = {} orig2reducedcol.size = {}", i, orig2reducedcol.len());
                debug_assert!(false);
            }
            let newi = orig2reducedcol[i];

            if newi == -1 || !stack.is_col_linearly_transformable(newi) {
                continue;
            }

            oldvubs[i].for_each(|&vub_col, vub| {
                let new_vub_col = orig2reducedcol[vub_col as usize];
                if new_vub_col == -1 {
                    return;
                }

                if !globaldomain.is_binary(new_vub_col) || !stack.is_col_linearly_transformable(new_vub_col) {
                    return;
                }

                self.add_vub(globaldomain, newi, new_vub_col, vub.coef, vub.constant, if vub.origin >= 0 { orig2reducedrow[vub.origin as usize] } else { -1 });
            });

            oldvlbs[i].for_each(|&vlb_col, vlb| {
                let new_vlb_col = orig2reducedcol[vlb_col as usize];
                if new_vlb_col == -1 {
                    return;
                }

                if !globaldomain.is_binary(new_vlb_col) || !stack.is_col_linearly_transformable(new_vlb_col) {
                    return;
                }

                self.add_vlb(globaldomain, newi, new_vlb_col, vlb.coef, vlb.constant, if vlb.origin >= 0 { orig2reducedrow[vlb.origin as usize] } else { -1 });
            });

            if globaldomain.is_binary(newi) {
                for val in 0..2 {
                    oldimplications[ImplIdx { col: i as HighsInt, val }.index()].for_each(|&impl_col, implic| {
                        let new_impl_col = orig2reducedcol[impl_col as usize];
                        if new_impl_col == -1 || !stack.is_col_linearly_transformable(new_impl_col) {
                            return;
                        }
                        self.add_implication(ImplIdx { col: newi, val }, new_impl_col, *implic);
                    });
                }
            }
        }
    }

    pub fn build_from(&mut self, globaldomain: &HighsDomain, init: &HighsImplications) {
        let numcol = globaldomain.col_lower_.len() as HighsInt;

        for i in 0..numcol {
            let iu = i as usize;
            init.vubs[iu].for_each(|&vub_col, vub| {
                if !globaldomain.is_binary(vub_col) {
                    return;
                }
                self.add_vub(globaldomain, i, vub_col, vub.coef, vub.constant, vub.origin);
            });

            init.vlbs[iu].for_each(|&vlb_col, vlb| {
                if !globaldomain.is_binary(vlb_col) {
                    return;
                }
                self.add_vlb(globaldomain, i, vlb_col, vlb.coef, vlb.constant, vlb.origin);
            });

            if globaldomain.is_binary(i) {
                for val in 0..2 {
                    init.implications[ImplIdx { col: i, val }.index()].for_each(|&impl_col, implic| {
                        self.add_implication(ImplIdx { col: i, val }, impl_col, *implic);
                    });
                }
            }
        }
    }

    pub(super) fn probe_fractional_columns(
        &mut self,
        ms: &HighsMipSolver,
        lp_relaxation: &HighsLpRelaxation,
        globaldom: &mut HighsDomain,
        mut md: Probing<'_, '_>,
        mut master: Option<&mut HighsDomain>,
        initial_entries: HighsInt,
    ) -> bool {
        let mut numboundchgs: HighsInt = 0;

        // first do probing on all candidates that have not been probed yet
        if !md.cliquetable.is_full() {
            let old_num_queries = md.cliquetable.num_neighbourhood_queries;
            let old_num_entries = md.cliquetable.get_num_entries();

            for &(col, _) in lp_relaxation.get_fractional_integers().iter() {
                let c = col as usize;
                if globaldom.col_lower_[c] != 0.0 || globaldom.col_upper_[c] != 1.0 || (self.probed_before(col, false) && self.probed_before(col, true)) {
                    continue;
                }

                if let Some(mut profiling) = ms.profiling() {
                    profiling.start(kMipClockProbingImplications as HighsInt, false);
                }
                let probing_result = self.run_probing(&mut md, master.as_deref_mut().unwrap_or(globaldom), col, &mut numboundchgs);
                if let Some(mut profiling) = ms.profiling() {
                    profiling.stop(kMipClockProbingImplications as HighsInt);
                }
                if probing_result && globaldom.infeasible() {
                    return false;
                }

                if md.cliquetable.is_full() {
                    break;
                }
            }

            let num_new_entries = md.cliquetable.get_num_entries() - old_num_entries;

            self.next_cleanup_call -= num_new_entries.max(0);

            if self.next_cleanup_call < 0 {
                md.cliquetable.run_clique_merging(self.state(md.updates.upper_limit, false), globaldom);
                self.next_cleanup_call = initial_entries.min(md.cliquetable.get_num_entries());
            }

            md.cliquetable.num_neighbourhood_queries = old_num_queries;
        }
        true
    }

    pub(super) fn separate_implied_bounds(
        &self,
        ms: super::highs_mip_worker::MipView<'_>,
        lp_relaxation: &HighsLpRelaxation,
        cutpool: &mut HighsCutPool,
        feastol: f64,
        globaldom: &HighsDomain,
    ) {
        let sol = &lp_relaxation.get_solution().col_value;
        let mut inds: [HighsInt; 2] = [0; 2];
        let mut vals: [f64; 2] = [0.0; 2];
        let mut rhs: f64 = 0.0;

        let mut try_add_cut = |impl_col: HighsInt, inds: &mut [HighsInt; 2], vals: &mut [f64; 2], rhs: f64| {
            let viol = sol[inds[0] as usize] * vals[0] + sol[inds[1] as usize] * vals[1] - rhs;
            if viol > feastol {
                cutpool.insert_cut(ms.model(), ms.mipdata().debug_solution, ms.parallel_master_cuts(), inds, vals, rhs, !ms.is_col_continuous(impl_col), false, false);
            }
        };

        for &(col, _) in lp_relaxation.get_fractional_integers().iter() {
            let c = col as usize;
            // skip non binary variables
            if globaldom.col_lower_[c] != 0.0 || globaldom.col_upper_[c] != 1.0 {
                continue;
            }

            for val in 0..2 {
                self.implications[ImplIdx { col, val }.index()].for_each(|&impl_col, implic| {
                    let mut implic = *implic;
                    let ic = impl_col as usize;
                    // An implied bound of an integer column can be fractional, since
                    // columnTransformed divides it by the scale of the column. Round
                    // it, so that the cut below has integral coefficients and right
                    // hand side, as tryAddCut tells the cut pool it does.
                    if !ms.is_col_continuous(impl_col) {
                        implic.lb = (implic.lb - feastol).ceil();
                        implic.ub = (implic.ub + feastol).floor();
                    }
                    // Each cut below takes the global bound of implCol as its big-M,
                    // so it exists only where that bound is finite. At an infinite
                    // bound the coefficient of col is infinite, the row is no
                    // inequality at all, and an LP that holds it can be infeasible.
                    let finite_upper = globaldom.col_upper_[ic] != kHighsInf;
                    let finite_lower = globaldom.col_lower_[ic] != -kHighsInf;
                    if val == 1 {
                        if finite_upper && implic.ub + feastol < globaldom.col_upper_[ic] {
                            vals[0] = 1.0;
                            inds[0] = impl_col;
                            vals[1] = globaldom.col_upper_[ic] - implic.ub;
                            inds[1] = col;
                            rhs = globaldom.col_upper_[ic];
                            try_add_cut(impl_col, &mut inds, &mut vals, rhs);
                        }
                        if finite_lower && implic.lb - feastol > globaldom.col_lower_[ic] {
                            vals[0] = -1.0;
                            inds[0] = impl_col;
                            vals[1] = implic.lb - globaldom.col_lower_[ic];
                            inds[1] = col;
                            rhs = -globaldom.col_lower_[ic];
                            try_add_cut(impl_col, &mut inds, &mut vals, rhs);
                        }
                    } else {
                        if finite_upper && implic.ub + feastol < globaldom.col_upper_[ic] {
                            vals[0] = 1.0;
                            inds[0] = impl_col;
                            vals[1] = implic.ub - globaldom.col_upper_[ic];
                            inds[1] = col;
                            rhs = implic.ub;
                            try_add_cut(impl_col, &mut inds, &mut vals, rhs);
                        }
                        if finite_lower && implic.lb - feastol > globaldom.col_lower_[ic] {
                            vals[0] = -1.0;
                            inds[0] = impl_col;
                            vals[1] = globaldom.col_lower_[ic] - implic.lb;
                            inds[1] = col;
                            rhs = -implic.lb;
                            try_add_cut(impl_col, &mut inds, &mut vals, rhs);
                        }
                    }
                });
            }
        }
    }

    pub(super) fn cleanup_varbounds(&mut self, col: HighsInt, domain: &mut HighsDomain, cliques: &HighsCliqueTable, upper_limit: f64, parallel: bool) {
        let c = col as usize;
        let ub = domain.col_upper_[c];
        let lb = domain.col_lower_[c];

        if ub == lb {
            let mut num_vubs: i64 = 0;
            self.vubs[c].for_each(|_, _| num_vubs += 1);
            let mut num_vlbs: i64 = 0;
            self.vlbs[c].for_each(|_, _| num_vlbs += 1);
            self.num_var_bounds -= num_vubs + num_vlbs;
            self.vlbs[c].clear();
            self.vubs[c].clear();
            return;
        }

        let mut del_vbds: Vec<HighsInt> = Vec::new();

        let ctx = ImplicationState { bounds: &self.implications, upper_limit, parallel }.with_cliques(cliques);
        self.vubs[c].for_each_mut(|&vub_col, vub| {
            if self.rules.cleanup_vub(col, vub_col, vub, ub, Some((domain, ctx))) {
                del_vbds.push(vub_col);
            }
        });

        for vub_col in del_vbds.iter() {
            self.vubs[c].erase(vub_col);
        }
        self.num_var_bounds -= del_vbds.len() as i64;
        del_vbds.clear();

        self.vlbs[c].for_each_mut(|&vlb_col, vlb| {
            if self.rules.cleanup_vlb(col, vlb_col, vlb, lb, Some((domain, ctx))) {
                del_vbds.push(vlb_col);
            }
        });

        for vlb_col in del_vbds.iter() {
            self.vlbs[c].erase(vlb_col);
        }
        self.num_var_bounds -= del_vbds.len() as i64;
    }

    pub fn state(&self, upper_limit: f64, parallel: bool) -> ImplicationState<'_> {
        ImplicationState { bounds: &self.implications, upper_limit, parallel }
    }
}

impl BoundRules {
    pub fn redundant_vlb(&self, vlb: &VarBound, lb: f64) -> bool {
        vlb.max_value() <= lb + self.feastol
    }

    pub fn redundant_vub(&self, vub: &VarBound, ub: f64) -> bool {
        vub.min_value() >= ub - self.feastol
    }

    pub fn tighten_vlb(&self, vlb: &mut VarBound, lb: f64) -> bool {
        if self.redundant_vlb(vlb, lb) || vlb.min_value() >= lb - self.epsilon {
            return false;
        }
        let newcoef = (lb - HighsCDouble::from(vlb.max_value())).to_f64();
        if vlb.coef < 0.0 {
            vlb.coef = newcoef;
        } else {
            vlb.constant = lb;
            vlb.coef = -newcoef;
        }
        true
    }

    pub fn tighten_vub(&self, vub: &mut VarBound, ub: f64) -> bool {
        if self.redundant_vub(vub, ub) || vub.max_value() <= ub + self.epsilon {
            return false;
        }
        let newcoef = (ub - HighsCDouble::from(vub.min_value())).to_f64();
        if vub.coef > 0.0 {
            vub.coef = newcoef;
        } else {
            vub.constant = ub;
            vub.coef = -newcoef;
        }
        true
    }

    /// Return true if the bound is redundant. A transformed LP only tightens
    /// its local copy; cleaning the tree can also propagate a global fixing.
    pub fn cleanup_vlb(
        &self,
        col: HighsInt,
        vlb_col: HighsInt,
        vlb: &mut VarBound,
        lb: f64,
        propagation: Option<(&mut HighsDomain, Propagation<'_>)>,
    ) -> bool {
        if vlb_col == -1 {
            return false;
        }
        self.debug_solution.check_vlb(col, vlb_col, vlb.coef, vlb.constant);
        if self.redundant_vlb(vlb, lb) {
            return true;
        } else if self.tighten_vlb(vlb, lb) {
            self.debug_solution.check_vlb(col, vlb_col, vlb.coef, vlb.constant);
        } else if let Some((domain, ctx)) = propagation && vlb.min_value() > lb + self.epsilon {
            domain.change_bound_col(ctx, HighsBoundType::kLower, col, vlb.min_value(), Reason::unspecified());
        }
        false
    }

    pub fn cleanup_vub(
        &self,
        col: HighsInt,
        vub_col: HighsInt,
        vub: &mut VarBound,
        ub: f64,
        propagation: Option<(&mut HighsDomain, Propagation<'_>)>,
    ) -> bool {
        if vub_col == -1 {
            return false;
        }
        self.debug_solution.check_vub(col, vub_col, vub.coef, vub.constant);
        if self.redundant_vub(vub, ub) {
            return true;
        } else if self.tighten_vub(vub, ub) {
            self.debug_solution.check_vub(col, vub_col, vub.coef, vub.constant);
        } else if let Some((domain, ctx)) = propagation && vub.max_value() < ub - self.epsilon {
            domain.change_bound_col(ctx, HighsBoundType::kUpper, col, vub.max_value(), Reason::unspecified());
        }
        false
    }
}

impl Propagation<'_> {
    pub(super) fn apply_implications(self, domain: &mut HighsDomain, col: HighsInt, val: HighsInt) {
        debug_assert!(domain.is_fixed(col));

        self.state.bounds[ImplIdx { col, val }.index()].for_each_until(|&implcol, implic| {
            debug_assert!(!domain.infeasible());
            if domain.is_fixed(implcol) {
                return false;
            }
            let ic = implcol as usize;
            let isint = domain.variable_type(implcol) != HighsVarType::kContinuous;
            // Directly change bounds on all integer columns. Only change continuous
            // columns that fix the column, as changing their domains risks
            // suppressing further bound changes found in propagation, e.g.,
            // change [0, 100] -> [0, 50], propagation could tighten to [0, 48], but
            // such a tightening would not be applied due to min boundRange improvement.
            if (!isint && implic.lb > domain.col_upper_[ic] - domain.feastol()) || (isint && implic.lb > domain.col_lower_[ic] + domain.feastol()) {
                domain.change_bound_col(self, HighsBoundType::kLower, implcol, implic.lb, Reason::clique_table(col, val));
                if domain.infeasible() {
                    return true;
                }
            }
            if (!isint && implic.ub < domain.col_lower_[ic] + domain.feastol()) || (isint && implic.ub < domain.col_upper_[ic] - domain.feastol()) {
                domain.change_bound_col(self, HighsBoundType::kUpper, implcol, implic.ub, Reason::clique_table(col, val));
            }
            domain.infeasible()
        });
    }
}

impl HighsImplications {
    pub fn record_tentative_cliques(&mut self, val: HighsInt, domchg: &HighsDomainChange) {
        let col = domchg.column;
        let fixing = &mut self.dual_fix_probing_bin_flags_[col as usize];
        if fixing.is_undecided() {
            self.dual_fix_probing_bin_inds_.push(col);
        }
        fixing.record(val == 1, domchg.boundtype);
    }

    pub fn clear_tentative_cliques(&mut self) {
        for &col in self.dual_fix_probing_bin_inds_.iter() {
            self.dual_fix_probing_bin_flags_[col as usize].clear();
        }
        self.dual_fix_probing_bin_inds_.clear();
    }
}
