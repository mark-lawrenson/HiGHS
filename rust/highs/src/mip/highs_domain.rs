//! Port of `mip/HighsDomain.h` and `mip/HighsDomain.cpp`.
//!
//! The nested C++ types are module-level here: `HighsDomain::Reason` is
//! [`Reason`], `HighsDomain::ConflictSet` is [`ConflictSet`],
//! `HighsDomain::CutpoolPropagation` is [`CutpoolPropagation`], and so on.
//!
//! Back-pointers: a `HighsDomain` points at its `HighsMipSolver`, and its
//! propagation objects point back at the domain and at their pools, as in the
//! C++. A domain must not move once a pool is added to it: the pools hold
//! pointers to its propagation objects. Domains therefore live in a `Box`
//! (`mipdata_.domains`, `HighsSearch::localdom`). The C++ copy constructor is
//! [`HighsDomain::clone_boxed`], which fixes the back-pointers of the copy in
//! its final place, and `operator=` is [`HighsDomain::assign_from`].
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::{HighsVarType, kHighsIInf, kHighsInf, kHighsInvMacheps, kHighsTiny};
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::mip::highs_objective_function::HighsObjectiveFunction;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_rb_tree::{RbTree, RbTreeLinks};
use std::collections::BTreeMap;

/// `HighsDomain::Reason`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reason {
    pub type_: HighsInt,
    pub index: HighsInt,
}

impl Reason {
    pub const kBranching: HighsInt = -1;
    pub const kUnknown: HighsInt = -2;
    pub const kModelRowUpper: HighsInt = -3;
    pub const kModelRowLower: HighsInt = -4;
    pub const kCliqueTable: HighsInt = -5;
    pub const kConflictingBounds: HighsInt = -6;
    pub const kObjective: HighsInt = -7;

    pub fn branching() -> Reason {
        Reason { type_: Self::kBranching, index: 0 }
    }
    pub fn unspecified() -> Reason {
        Reason { type_: Self::kUnknown, index: 0 }
    }
    pub fn clique_table(col: HighsInt, val: HighsInt) -> Reason {
        Reason { type_: Self::kCliqueTable, index: 2 * col + val }
    }
    pub fn model_row_upper(row: HighsInt) -> Reason {
        Reason { type_: Self::kModelRowUpper, index: row }
    }
    pub fn model_row_lower(row: HighsInt) -> Reason {
        Reason { type_: Self::kModelRowLower, index: row }
    }
    pub fn cut(cutpool: HighsInt, cut: HighsInt) -> Reason {
        Reason { type_: cutpool, index: cut }
    }
    pub fn conflicting_bounds(pos: HighsInt) -> Reason {
        Reason { type_: Self::kConflictingBounds, index: pos }
    }
    pub fn objective() -> Reason {
        Reason { type_: Self::kObjective, index: 0 }
    }
}

/// `HighsDomain::ConflictSet::LocalDomChg`: ordered by `pos` alone. In the
/// C++ a `std::set<LocalDomChg>` keyed by `pos` holds a `mutable domchg`; here
/// a frontier is a [`Frontier`], `BTreeMap<pos, domchg>`, which iterates in
/// the same order.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalDomChg {
    pub pos: HighsInt,
    pub domchg: HighsDomainChange,
}

/// `std::set<HighsDomain::ConflictSet::LocalDomChg>`.
pub type Frontier = BTreeMap<HighsInt, HighsDomainChange>;

/// `HighsDomain::ConflictSet::ResolveCandidate`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveCandidate {
    pub delta: f64,
    pub base_bound: f64,
    pub prio: f64,
    pub bound_pos: HighsInt,
    pub value_pos: HighsInt,
}

impl ResolveCandidate {
    /// `operator<`: higher priority first, then lower bound position.
    pub fn lt_cpp(&self, other: &Self) -> bool {
        if self.prio > other.prio {
            return true;
        }
        if other.prio > self.prio {
            return false;
        }
        self.bound_pos < other.bound_pos
    }
}

/// `HighsDomain::ConflictSet`. Borrows a local and the global domain for the
/// time of one conflict analysis, as the C++ references do.
pub struct ConflictSet {
    // SAFETY: both point at domains that outlive the conflict set, which only
    // lives inside one call of conflict analysis.
    pub localdom: *mut HighsDomain,
    pub globaldom: *const HighsDomain,

    pub reason_side_frontier: Frontier,
    pub reconvergence_frontier: Frontier,
    /// `std::vector<std::set<LocalDomChg>::iterator>`: the `pos` keys of
    /// entries of `reason_side_frontier`, kept as a heap.
    pub resolve_queue: std::collections::BinaryHeap<HighsInt>,
    pub resolved_domain_changes: Vec<LocalDomChg>,
    pub resolve_buffer: Vec<ResolveCandidate>,
}

/// `HighsDomain::CutpoolPropagation`.
pub struct CutpoolPropagation {
    pub cutpoolindex: HighsInt,
    // SAFETY: the domain owns this object (boxed); the cut pool outlives every
    // domain that propagates it (both are owned by `HighsMipSolverData`).
    pub domain: *mut HighsDomain,
    pub cutpool: *mut HighsCutPool,
    pub activitycuts_: Vec<HighsCDouble>,
    pub activitycutsinf_: Vec<HighsInt>,
    pub propagatecutflags_: Vec<u8>,
    pub propagatecutinds_: Vec<HighsInt>,
    pub capacity_threshold_: Vec<f64>,
}

/// `HighsDomain::ConflictPoolPropagation::WatchedLiteral`.
#[derive(Clone, Copy, Debug)]
pub struct WatchedLiteral {
    pub domchg: HighsDomainChange,
    pub prev: HighsInt,
    pub next: HighsInt,
}

impl Default for WatchedLiteral {
    fn default() -> Self {
        WatchedLiteral { domchg: HighsDomainChange::new(0.0, -1, HighsBoundType::kLower), prev: -1, next: -1 }
    }
}

/// `HighsDomain::ConflictPoolPropagation`.
pub struct ConflictPoolPropagation {
    pub conflictpoolindex: HighsInt,
    // SAFETY: as for `CutpoolPropagation`.
    pub domain: *mut HighsDomain,
    pub conflictpool_: *mut HighsConflictPool,
    pub col_lower_watched_: Vec<HighsInt>,
    pub col_upper_watched_: Vec<HighsInt>,
    pub conflict_flag_: Vec<u8>,
    pub propagate_conflict_inds_: Vec<HighsInt>,
    pub watched_literals_: Vec<WatchedLiteral>,
}

/// `HighsDomain::DualFixProbingPropagation::RowSide`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RowSide {
    pub row: HighsInt,
    pub is_rhs: bool,
}

impl RowSide {
    /// `operator size_t`.
    pub fn index(&self) -> usize {
        (2 * self.row + self.is_rhs as HighsInt) as usize
    }
}

/// `HighsDomain::DualFixProbingPropagation::DualFixProbingFixDirection`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DualFixProbingFixDirection {
    #[default]
    FixUndecided,
    FixLowerBound,
    FixUpperBound,
}

/// `HighsDomain::DualFixProbingPropagation::FixedZeroCostColumn`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedZeroCostColumn {
    pub col: HighsInt,
    pub direction: DualFixProbingFixDirection,
}

/// `HighsDomain::DualFixProbingPropagation`.
pub struct DualFixProbingPropagation {
    // SAFETY: point at the owning domain and its MIP solver; fixed up whenever
    // the domain is copied.
    pub domain: *mut HighsDomain,
    pub mipsolver: *mut HighsMipSolver,

    pub redundant_row_flags_: Vec<u8>,
    pub redundant_row_inds_: Vec<RowSide>,
    pub previous_redundant_row_size: HighsInt,
    pub num_global_redundant_rows_: HighsInt,
    pub num_cached_global_redundant_rows_: HighsInt,

    pub zero_cost_directions_: Vec<DualFixProbingFixDirection>,
    pub fixed_zero_cost_columns_: Vec<FixedZeroCostColumn>,

    pub applying_zero_cost_fixings_: bool,
    pub zero_cost_start_pos_: HighsInt,
    pub store_lifting_opportunity: Option<Box<dyn FnMut()>>,

    pub enabled_: bool,

    pub col_lower_locks_original_: Vec<HighsInt>,
    pub col_upper_locks_original_: Vec<HighsInt>,
    pub col_lower_reduced_num_locks_: Vec<HighsInt>,
    pub col_upper_reduced_num_locks_: Vec<HighsInt>,
    pub clear_col_num_reduced_locks_: Vec<HighsInt>,

    pub candidate_fixed_cols_: Vec<HighsInt>,
    pub candidate_col_fixed_flags_: Vec<u8>,
    pub global_candidate_fixed_cols_: Vec<HighsInt>,
}

impl Default for DualFixProbingPropagation {
    fn default() -> Self {
        DualFixProbingPropagation {
            domain: std::ptr::null_mut(),
            mipsolver: std::ptr::null_mut(),
            redundant_row_flags_: Vec::new(),
            redundant_row_inds_: Vec::new(),
            previous_redundant_row_size: 0,
            num_global_redundant_rows_: 0,
            num_cached_global_redundant_rows_: 0,
            zero_cost_directions_: Vec::new(),
            fixed_zero_cost_columns_: Vec::new(),
            applying_zero_cost_fixings_: false,
            zero_cost_start_pos_: kHighsIInf,
            store_lifting_opportunity: None,
            enabled_: false,
            col_lower_locks_original_: Vec::new(),
            col_upper_locks_original_: Vec::new(),
            col_lower_reduced_num_locks_: Vec::new(),
            col_upper_reduced_num_locks_: Vec::new(),
            clear_col_num_reduced_locks_: Vec::new(),
            candidate_fixed_cols_: Vec::new(),
            candidate_col_fixed_flags_: Vec::new(),
            global_candidate_fixed_cols_: Vec::new(),
        }
    }
}

impl DualFixProbingPropagation {
    fn dom(&self) -> &HighsDomain {
        // SAFETY: see the field.
        unsafe { &*self.domain }
    }
    fn mip(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    pub fn set_enabled(&mut self, val: bool) {
        self.enabled_ = val;
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled_
    }

    /// active only when new redundant rows are found.
    pub fn is_active(&self) -> bool {
        self.enabled_ && (!self.candidate_fixed_cols_.is_empty() || self.redundant_row_inds_.len() as HighsInt > self.previous_redundant_row_size)
    }

    pub fn is_zero_cost_fixing_active(&self) -> bool {
        self.applying_zero_cost_fixings_
    }

    pub fn set_zero_cost_fixing_position(&mut self, v: HighsInt) {
        self.zero_cost_start_pos_ = v;
    }

    pub fn get_zero_cost_fixing_position(&self) -> HighsInt {
        self.zero_cost_start_pos_
    }

    pub fn able_to_fix_to_lb(&self, col: HighsInt) -> bool {
        self.dom().col_lower_[col as usize] != -kHighsInf && self.mip().model().col_cost_[col as usize] >= 0.0
    }

    pub fn able_to_fix_to_ub(&self, col: HighsInt) -> bool {
        self.dom().col_upper_[col as usize] != kHighsInf && self.mip().model().col_cost_[col as usize] <= 0.0
    }

    pub fn begin_probing(&mut self) {
        self.previous_redundant_row_size = self.num_global_redundant_rows_;
        debug_assert!(self.redundant_row_inds_.len() as HighsInt == self.num_global_redundant_rows_);
        self.fixed_zero_cost_columns_.clear();
        self.set_zero_cost_fixing_position(kHighsIInf);
        self.applying_zero_cost_fixings_ = false;
        self.set_enabled(true);

        for &col in self.clear_col_num_reduced_locks_.iter() {
            self.col_lower_reduced_num_locks_[col as usize] = 0;
            self.col_upper_reduced_num_locks_[col as usize] = 0;
        }
        self.clear_col_num_reduced_locks_.clear();
        self.cache_global_redundant_rows();
    }

    pub fn end_probing(&mut self) {
        self.set_enabled(false);
        for i in self.num_global_redundant_rows_ as usize..self.redundant_row_inds_.len() {
            let k = self.redundant_row_inds_[i].index();
            self.redundant_row_flags_[k] = 0;
        }
        self.redundant_row_inds_.truncate(self.num_global_redundant_rows_ as usize);
        self.fixed_zero_cost_columns_.clear();
        self.applying_zero_cost_fixings_ = false;
        self.store_lifting_opportunity = None;
        for &col in self.candidate_fixed_cols_.iter() {
            self.candidate_col_fixed_flags_[col as usize] = 0;
        }
        self.candidate_fixed_cols_.clear();
    }

    pub fn recompute_locks(&mut self) {
        self.mipsolver = self.domm().mipsolver;
        let m = self.mipu();
        let nrow = m.num_row() as usize;
        let ncol = m.num_col() as usize;
        self.redundant_row_flags_.clear();
        self.redundant_row_flags_.resize(2 * nrow, 0);
        self.redundant_row_inds_.clear();
        self.redundant_row_inds_.reserve(2 * nrow);
        self.zero_cost_directions_.clear();
        self.zero_cost_directions_.resize(ncol, DualFixProbingFixDirection::FixUndecided);
        self.fixed_zero_cost_columns_.clear();
        self.fixed_zero_cost_columns_.reserve(ncol);

        self.applying_zero_cost_fixings_ = false;
        self.previous_redundant_row_size = 0;
        self.num_global_redundant_rows_ = 0;
        self.num_cached_global_redundant_rows_ = 0;

        for v in [
            &mut self.col_lower_locks_original_,
            &mut self.col_upper_locks_original_,
            &mut self.col_lower_reduced_num_locks_,
            &mut self.col_upper_reduced_num_locks_,
        ] {
            v.clear();
            v.resize(ncol, 0);
        }

        self.candidate_fixed_cols_.clear();
        self.candidate_fixed_cols_.reserve(ncol);
        self.candidate_col_fixed_flags_.clear();
        self.candidate_col_fixed_flags_.resize(ncol, 0);
        self.clear_col_num_reduced_locks_.clear();
        self.clear_col_num_reduced_locks_.reserve(ncol);
        self.global_candidate_fixed_cols_.clear();
        self.global_candidate_fixed_cols_.reserve(ncol);

        // compute the locks for each variable
        let model = m.model();
        let a = &model.a_matrix_;
        for col in 0..a.num_col_ as usize {
            for k in a.start_[col] as usize..a.start_[col + 1] as usize {
                let row = a.index_[k] as usize;
                let val = a.value_[k];
                let lhs = model.row_lower_[row];
                let rhs = model.row_upper_[row];
                if (val > 0.0 && rhs != kHighsInf) || (val < 0.0 && lhs != -kHighsInf) {
                    self.col_upper_locks_original_[col] += 1;
                }
                if (val > 0.0 && lhs != -kHighsInf) || (val < 0.0 && rhs != kHighsInf) {
                    self.col_lower_locks_original_[col] += 1;
                }
            }
        }

        // Check for any pre-redundant rows
        for row in 0..m.num_row() {
            self.update_rhs_redundant(row);
            self.update_lhs_redundant(row);
        }
    }
    pub fn cache_global_redundant_rows(&mut self) {
        let m = self.mipu();
        let md = m.mipdata();
        // Go through rows made redundant via domain changes made while
        // dualFixProbingPropagation was not enabled
        while self.num_cached_global_redundant_rows_ < self.num_global_redundant_rows_ {
            let side = self.redundant_row_inds_[self.num_cached_global_redundant_rows_ as usize];
            let start = md.ar_start_[side.row as usize];
            let end = md.ar_start_[side.row as usize + 1];
            for i in start..end {
                let val = md.ar_value_[i as usize];
                if val == 0.0 {
                    continue;
                }
                let col = md.ar_index_[i as usize];
                let is_upper_lock = (val > 0.0) == side.is_rhs;
                let locks = if is_upper_lock {
                    &mut self.col_upper_locks_original_[col as usize]
                } else {
                    &mut self.col_lower_locks_original_[col as usize]
                };
                *locks -= 1;
                let cost = m.model().col_cost_[col as usize];
                if *locks == 0 && ((is_upper_lock && cost <= 0.0) || (!is_upper_lock && cost >= 0.0)) {
                    self.global_candidate_fixed_cols_.push(col);
                }
            }
            self.num_cached_global_redundant_rows_ += 1;
        }

        // Schedule candidate fixes. These will naturally get fixed in the
        // global domain over time.
        let dom = self.domm();
        let mut num_candidates = 0usize;
        for k in 0..self.global_candidate_fixed_cols_.len() {
            let col = self.global_candidate_fixed_cols_[k];
            if dom.is_fixed(col) || self.candidate_col_fixed_flags_[col as usize] != 0 {
                continue;
            }
            self.global_candidate_fixed_cols_[num_candidates] = col;
            num_candidates += 1;
            self.candidate_col_fixed_flags_[col as usize] = 1;
            self.candidate_fixed_cols_.push(col);
        }
        self.global_candidate_fixed_cols_.truncate(num_candidates);
    }
    pub fn update_rhs_redundant(&mut self, row: HighsInt) {
        let idx = RowSide { row, is_rhs: true };
        let dom = self.domm();
        if dom.activitymaxinf_[row as usize] != 0
            || self.redundant_row_flags_[idx.index()] != 0
            || self.mipu().model().row_upper_[row as usize] == kHighsInf
        {
            return;
        }
        if dom.is_row_upper_redundant(row) {
            self.redundant_row_inds_.push(idx);
            self.redundant_row_flags_[idx.index()] = 1;
            if !self.is_enabled() {
                self.num_global_redundant_rows_ += 1;
            }
        }
    }
    pub fn update_lhs_redundant(&mut self, row: HighsInt) {
        let idx = RowSide { row, is_rhs: false };
        let dom = self.domm();
        if dom.activitymininf_[row as usize] != 0
            || self.redundant_row_flags_[idx.index()] != 0
            || self.mipu().model().row_lower_[row as usize] == -kHighsInf
        {
            return;
        }
        if dom.is_row_lower_redundant(row) {
            self.redundant_row_inds_.push(idx);
            self.redundant_row_flags_[idx.index()] = 1;
            if !self.is_enabled() {
                self.num_global_redundant_rows_ += 1;
            }
        }
    }
    #[inline(never)]
    pub fn propagate(&mut self) {
        let this: *mut DualFixProbingPropagation = self;
        // SAFETY: `this` is the object borrowed here; bound changes reach it
        // again through the domain.
        unsafe { Self::propagate_raw(this) }
    }
    #[inline(never)]
    pub fn propagate_zero_costs(&mut self) {
        let this: *mut DualFixProbingPropagation = self;
        // SAFETY: as in `propagate`.
        unsafe { Self::propagate_zero_costs_raw(this) }
    }

    /// The domain, mutable and not tied to `self`: bound changes made through it
    /// come back into this object.
    #[allow(clippy::mut_from_ref)]
    fn domm<'a>(&self) -> &'a mut HighsDomain {
        // SAFETY: see the field.
        unsafe { &mut *self.domain }
    }

    fn mipu<'a>(&self) -> &'a HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    fn add_candidate_fixing(&mut self, col: HighsInt) {
        if self.candidate_col_fixed_flags_[col as usize] == 0 {
            self.candidate_fixed_cols_.push(col);
            self.candidate_col_fixed_flags_[col as usize] = 1;
        }
    }

    unsafe fn propagate_raw(this: *mut DualFixProbingPropagation) {
        let s = unsafe { &mut *this };
        if !s.is_active() {
            return;
        }
        let m = s.mipu();
        let md = m.mipdata();
        let dom = s.domm();
        let cost_of = |col: HighsInt| m.model().col_cost_[col as usize];

        let mut i = s.previous_redundant_row_size as usize;
        while i != s.redundant_row_inds_.len() {
            let idx = s.redundant_row_inds_[i];
            let row = idx.row;
            let is_lhs = !idx.is_rhs;
            let start = md.ar_start_[row as usize];
            let end = md.ar_start_[row as usize + 1];
            for j in start..end {
                let col = md.ar_index_[j as usize];
                if dom.is_fixed(col) {
                    continue;
                }
                let val = md.ar_value_[j as usize];
                let cost = cost_of(col);
                if val != 0.0 {
                    let c = col as usize;
                    // if LHS: Positive val removes a lower lock, negative an upper
                    // if RHS: Negative val removes a lower lock, positive an upper
                    let reduces_lower_lock = (val > 0.0) == is_lhs;
                    if reduces_lower_lock && cost >= 0.0 {
                        if s.col_lower_reduced_num_locks_[c] == 0 && s.col_upper_reduced_num_locks_[c] == 0 {
                            s.clear_col_num_reduced_locks_.push(col);
                        }
                        s.col_lower_reduced_num_locks_[c] += 1;
                        if s.col_lower_reduced_num_locks_[c] == s.col_lower_locks_original_[c] {
                            s.add_candidate_fixing(col);
                        }
                    } else if !reduces_lower_lock && cost <= 0.0 {
                        if s.col_lower_reduced_num_locks_[c] == 0 && s.col_upper_reduced_num_locks_[c] == 0 {
                            s.clear_col_num_reduced_locks_.push(col);
                        }
                        s.col_upper_reduced_num_locks_[c] += 1;
                        if s.col_upper_reduced_num_locks_[c] == s.col_upper_locks_original_[c] {
                            s.add_candidate_fixing(col);
                        }
                    }
                }
            }
            i += 1;
        }

        s.previous_redundant_row_size = s.redundant_row_inds_.len() as HighsInt;

        // The C++ iterates the vector by range-for; bound changes below only read
        // it (they reach `update_*_redundant`, which push to other vectors).
        let mut k = 0;
        while k < s.candidate_fixed_cols_.len() {
            let col = s.candidate_fixed_cols_[k];
            k += 1;
            let c = col as usize;
            if dom.is_fixed(col) {
                continue;
            }
            let can_be_fixed_to_lower = s.able_to_fix_to_lb(col) && s.col_lower_reduced_num_locks_[c] == s.col_lower_locks_original_[c];
            let can_be_fixed_to_upper = s.able_to_fix_to_ub(col) && s.col_upper_reduced_num_locks_[c] == s.col_upper_locks_original_[c];
            if !can_be_fixed_to_lower && !can_be_fixed_to_upper {
                continue;
            }
            let cost = cost_of(col);
            if cost == 0.0 {
                let mut direction = s.zero_cost_directions_[c];
                if direction == DualFixProbingFixDirection::FixUndecided {
                    direction = if can_be_fixed_to_lower {
                        DualFixProbingFixDirection::FixLowerBound
                    } else {
                        DualFixProbingFixDirection::FixUpperBound
                    };
                }
                if direction == DualFixProbingFixDirection::FixLowerBound && can_be_fixed_to_lower {
                    s.fixed_zero_cost_columns_.push(FixedZeroCostColumn { col, direction: DualFixProbingFixDirection::FixLowerBound });
                } else if direction == DualFixProbingFixDirection::FixUpperBound && can_be_fixed_to_upper {
                    s.fixed_zero_cost_columns_.push(FixedZeroCostColumn { col, direction: DualFixProbingFixDirection::FixUpperBound });
                }
            } else {
                if can_be_fixed_to_lower {
                    let v = dom.col_lower_[c];
                    dom.change_bound_col(HighsBoundType::kUpper, col, v, Reason::unspecified());
                } else if can_be_fixed_to_upper {
                    let v = dom.col_upper_[c];
                    dom.change_bound_col(HighsBoundType::kLower, col, v, Reason::unspecified());
                }
                if dom.infeasible() {
                    break;
                }
            }
        }

        for k in 0..s.candidate_fixed_cols_.len() {
            let x = s.candidate_fixed_cols_[k];
            s.candidate_col_fixed_flags_[x as usize] = 0;
        }
        s.candidate_fixed_cols_.clear();
    }

    unsafe fn propagate_zero_costs_raw(this: *mut DualFixProbingPropagation) {
        let s = unsafe { &mut *this };
        if s.fixed_zero_cost_columns_.is_empty() {
            return;
        }

        if let Some(mut f) = s.store_lifting_opportunity.take() {
            f();
        }

        s.applying_zero_cost_fixings_ = true;
        let dom = s.domm();
        if s.zero_cost_start_pos_ == kHighsIInf {
            s.set_zero_cost_fixing_position(dom.domchgstack_.len() as HighsInt);
        }

        let mut k = 0;
        while k < s.fixed_zero_cost_columns_.len() {
            let fixing = s.fixed_zero_cost_columns_[k];
            k += 1;
            let c = fixing.col as usize;
            if dom.is_fixed(fixing.col) {
                continue;
            }
            debug_assert!(
                s.zero_cost_directions_[c] == DualFixProbingFixDirection::FixUndecided
                    || s.zero_cost_directions_[c] == fixing.direction
            );
            if fixing.direction == DualFixProbingFixDirection::FixLowerBound {
                let v = dom.col_lower_[c];
                dom.change_bound_col(HighsBoundType::kUpper, fixing.col, v, Reason::unspecified());
            } else {
                let v = dom.col_upper_[c];
                dom.change_bound_col(HighsBoundType::kLower, fixing.col, v, Reason::unspecified());
            }
            if !dom.infeasible() {
                s.zero_cost_directions_[c] = fixing.direction;
            } else {
                break;
            }
        }

        s.fixed_zero_cost_columns_.clear();
    }
}

/// `HighsDomain::ObjectivePropagation::ObjectiveContribution`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObjectiveContribution {
    pub contribution: f64,
    pub col: HighsInt,
    pub partition: HighsInt,
    pub links: RbTreeLinks<HighsInt>,
}

/// `HighsDomain::ObjectivePropagation::PartitionCliqueData`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartitionCliqueData {
    pub multiplier: f64,
    pub rhs: HighsInt,
    pub changed: bool,
}

/// `HighsDomain::ObjectivePropagation`.
#[derive(Clone)]
pub struct ObjectivePropagation {
    // SAFETY: null when inactive, else the owning domain (fixed up on copy).
    pub domain: *mut HighsDomain,
    // SAFETY: the objective function of `mipdata_`, which outlives the domain.
    pub obj_func: *const HighsObjectiveFunction,
    // SAFETY: `col_cost_` of the MIP solver's model.
    pub cost: *const f64,
    pub objective_lower: HighsCDouble,
    pub num_inf_obj_lower: HighsInt,
    pub capacity_threshold: f64,
    pub is_propagated: bool,

    pub objective_lower_contributions: Vec<ObjectiveContribution>,
    pub contribution_partition_sets: Vec<(HighsInt, HighsInt)>,
    pub propagation_cons_buffer: Vec<f64>,
    pub partition_clique_data: Vec<PartitionCliqueData>,
}

impl Default for ObjectivePropagation {
    fn default() -> Self {
        ObjectivePropagation {
            domain: std::ptr::null_mut(),
            obj_func: std::ptr::null(),
            cost: std::ptr::null(),
            objective_lower: HighsCDouble::from(0.0),
            num_inf_obj_lower: 0,
            capacity_threshold: 0.0,
            is_propagated: false,
            objective_lower_contributions: Vec::new(),
            contribution_partition_sets: Vec::new(),
            propagation_cons_buffer: Vec::new(),
            partition_clique_data: Vec::new(),
        }
    }
}

impl ObjectivePropagation {
    /// `ObjectivePropagation(HighsDomain* domain)`.
    pub fn new(domain: *mut HighsDomain) -> Self {
        // SAFETY: the domain and the MIP solver's data outlive this object.
        let dom = unsafe { &*domain };
        let obj_func: *const HighsObjectiveFunction = &dom.md().objective_function;
        let cost: *const f64 = unsafe { (*(*dom.mipsolver).model_).col_cost_.as_ptr() };
        let mut s = ObjectivePropagation { domain, obj_func, cost, ..Default::default() };
        let of = s.of();
        let obj_nonzeros = of.get_objective_nonzeros();
        let partition_starts = of.get_clique_partition_starts();
        let num_partitions = of.get_num_clique_partitions();

        if num_partitions != 0 {
            s.propagation_cons_buffer = of.get_objective_values_packed().clone();
            s.partition_clique_data.resize(num_partitions as usize, PartitionCliqueData::default());
        }

        s.is_propagated = false;
        s.capacity_threshold = kHighsInf;
        s.objective_lower = HighsCDouble::from(0.0);
        s.num_inf_obj_lower = 0;
        s.objective_lower_contributions
            .resize(partition_starts[num_partitions as usize] as usize, ObjectiveContribution::default());
        s.contribution_partition_sets.resize(num_partitions as usize, (-1, -1));

        let sp: *mut ObjectivePropagation = &mut s;
        for i in 0..num_partitions {
            let mut tree = ObjectiveContributionTree::new(sp, i);
            let iu = i as usize;
            s.partition_clique_data[iu].rhs = 1;
            for j in partition_starts[iu]..partition_starts[iu + 1] {
                let ju = j as usize;
                let col = obj_nonzeros[ju];
                let cst = s.c(col);
                s.objective_lower_contributions[ju].col = col;
                s.objective_lower_contributions[ju].partition = i;
                if cst > 0.0 {
                    s.objective_lower += cst;
                    s.objective_lower_contributions[ju].contribution = cst;
                    s.partition_clique_data[iu].rhs -= 1;
                    if dom.col_lower_[col as usize] == 0.0 {
                        tree.link_by_key(j);
                    }
                } else {
                    s.objective_lower_contributions[ju].contribution = -cst;
                    if dom.col_upper_[col as usize] == 1.0 {
                        tree.link_by_key(j);
                    }
                }
            }
            let worst_pos = tree.first();
            if worst_pos != -1 {
                s.objective_lower -= s.objective_lower_contributions[worst_pos as usize].contribution;
            }
        }

        // add contribution of remaining objective nonzeros
        for i in partition_starts[num_partitions as usize] as usize..obj_nonzeros.len() {
            let col = obj_nonzeros[i];
            let cu = col as usize;
            let cst = s.c(col);
            if cst > 0.0 {
                if dom.col_lower_[cu] == -kHighsInf {
                    s.num_inf_obj_lower += 1;
                } else {
                    s.objective_lower += HighsCDouble::from(dom.col_lower_[cu]) * cst;
                }
            } else if dom.col_upper_[cu] == kHighsInf {
                s.num_inf_obj_lower += 1;
            } else {
                s.objective_lower += HighsCDouble::from(dom.col_upper_[cu]) * cst;
            }
        }

        s.recompute_capacity_threshold();
        s
    }

    pub fn is_active(&self) -> bool {
        !self.domain.is_null()
    }

    #[inline(never)]
    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        let this: *mut ObjectivePropagation = self;
        // SAFETY: `this` is the object borrowed here.
        unsafe { Self::update_activity_raw(this, col, oldbound, newbound, true) }
    }

    #[inline(never)]
    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        let this: *mut ObjectivePropagation = self;
        // SAFETY: `this` is the object borrowed here.
        unsafe { Self::update_activity_raw(this, col, oldbound, newbound, false) }
    }

    pub fn should_be_propagated(&self) -> bool {
        if self.is_propagated {
            return false;
        }
        if self.num_inf_obj_lower > 1 {
            return false;
        }
        let dom = self.dom();
        if dom.infeasible_ {
            return false;
        }
        let upper_limit = dom.md().upper_limit;
        if upper_limit == kHighsInf {
            return false;
        }
        if upper_limit - self.objective_lower > self.capacity_threshold {
            return false;
        }
        true
    }

    #[inline(never)]
    pub fn propagate(&mut self) {
        let this: *mut ObjectivePropagation = self;
        // SAFETY: `this` is the object borrowed here.
        unsafe { Self::propagate_raw(this) }
    }

    pub fn debug_check_objective_lower(&self) {}

    /// construct the proof constraint at the time when the domain change stack
    /// had the given size. Returns (vals, inds, rhs); `len` is their length.
    pub fn get_propagation_constraint(&mut self, domchgStackSize: HighsInt, domchgCol: HighsInt) -> (&[f64], &[HighsInt], f64) {
        let of = self.of();
        let num_partitions = of.get_num_clique_partitions();
        let inds: &[HighsInt] = of.get_objective_nonzeros();
        let dom = self.dom();
        if num_partitions == 0 {
            return (of.get_objective_values_packed(), inds, dom.md().upper_limit);
        }
        let partition_starts = of.get_clique_partition_starts();

        let mut tmp_rhs = HighsCDouble::from(dom.md().upper_limit);
        for i in 0..num_partitions as usize {
            let start = partition_starts[i] as usize;
            let end = partition_starts[i + 1] as usize;
            let mut largest = 0.0;
            for j in start..end {
                let c = inds[j];
                let mut pos: HighsInt = 0;
                // skip the column we might want to explain a bound change for and
                // take the second largest column instead.
                if c == domchgCol {
                    continue;
                }
                if self.c(c) > 0.0 {
                    let lb = dom.get_col_lower_pos(c, domchgStackSize, &mut pos);
                    if lb < 1.0 {
                        largest = dmax(largest, self.c(c));
                    }
                } else {
                    let ub = dom.get_col_upper_pos(c, domchgStackSize, &mut pos);
                    if ub > 0.0 {
                        largest = dmax(largest, -self.c(c));
                    }
                }
            }

            tmp_rhs += HighsCDouble::from(largest) * (self.partition_clique_data[i].rhs as f64);
            if self.partition_clique_data[i].multiplier != largest {
                self.partition_clique_data[i].multiplier = largest;
                let packed = of.get_objective_values_packed();
                for j in start..end {
                    self.propagation_cons_buffer[j] = packed[j] - largest.copysign(packed[j]);
                }
            }
        }

        (&self.propagation_cons_buffer, inds, f64::from(tmp_rhs))
    }

    pub fn recompute_capacity_threshold(&mut self) {
        let of = self.of();
        let partition_starts = of.get_clique_partition_starts();
        let num_partitions = of.get_num_clique_partitions();
        let dom = self.dom();
        let sp: *mut ObjectivePropagation = self;

        self.capacity_threshold = -dom.feastol();
        for i in 0..num_partitions {
            let tree = ObjectiveContributionTree::new(sp, i);
            let worst_pos = tree.first();
            if worst_pos == -1 {
                continue;
            }
            let olc = &self.objective_lower_contributions;
            if dom.is_fixed(olc[worst_pos as usize].col) {
                continue;
            }
            let mut contribution = olc[worst_pos as usize].contribution;
            let best_pos = tree.last();
            if best_pos != worst_pos {
                contribution -= olc[best_pos as usize].contribution;
            }
            self.capacity_threshold = dmax(self.capacity_threshold, contribution * (1.0 - dom.feastol()));
        }

        let obj_nonzeros = of.get_objective_nonzeros();
        for i in partition_starts[num_partitions as usize] as usize..obj_nonzeros.len() {
            let col = obj_nonzeros[i];
            let cu = col as usize;
            self.capacity_threshold = dmax(
                self.capacity_threshold,
                self.c(col).abs() * bound_range(dom.col_upper_[cu], dom.col_lower_[cu], dom.feastol(), dom.variable_type(col)),
            );
        }
    }

    #[inline]
    fn of<'a>(&self) -> &'a HighsObjectiveFunction {
        // SAFETY: see the field.
        unsafe { &*self.obj_func }
    }

    /// `cost[col]`.
    #[inline]
    fn c(&self, col: HighsInt) -> f64 {
        // SAFETY: see the field; `col` is a column of the model.
        unsafe { *self.cost.add(col as usize) }
    }

    #[inline]
    fn dom<'a>(&self) -> &'a mut HighsDomain {
        // SAFETY: see the field; called only while active.
        unsafe { &mut *self.domain }
    }

    /// Marks the domain infeasible by the objective.
    fn set_domain_infeasible(&self) {
        let dom = self.dom();
        dom.infeasible_ = true;
        dom.infeasible_pos = dom.domchgstack_.len() as HighsInt;
        dom.infeasible_reason = Reason::objective();
    }

    /// `updateActivityLbChange` (`lower`) and `updateActivityUbChange`. Written
    /// for a column of positive cost and its lower bound; for an upper bound the
    /// signs mirror: the cost is negative, the infinite bound is +inf, and in a
    /// clique partition the bound relaxes to 1 and tightens to 0.
    unsafe fn update_activity_raw(this: *mut ObjectivePropagation, col: HighsInt, oldbound: f64, newbound: f64, lower: bool) {
        let s = unsafe { &mut *this };
        let dom = s.dom();
        let cu = col as usize;
        let cst = s.c(col);
        // a lower bound counts for a positive cost, an upper bound for a negative
        if if lower { cst <= 0.0 } else { cst >= 0.0 } {
            if cst != 0.0 && (if lower { newbound < oldbound } else { newbound > oldbound }) {
                let range = if lower {
                    -cst * bound_range(dom.col_upper_[cu], newbound, dom.feastol(), dom.variable_type(col))
                } else {
                    cst * bound_range(newbound, dom.col_lower_[cu], dom.feastol(), dom.variable_type(col))
                };
                s.capacity_threshold = dmax(s.capacity_threshold, range);
                s.is_propagated = false;
            }
            return;
        }

        s.is_propagated = false;
        let inf = if lower { -kHighsInf } else { kHighsInf };

        let partition_pos = s.of().get_col_clique_partition(col);
        if partition_pos == -1 {
            if oldbound == inf {
                s.num_inf_obj_lower -= 1;
            } else {
                s.objective_lower -= HighsCDouble::from(oldbound) * cst;
            }
            if newbound == inf {
                s.num_inf_obj_lower += 1;
            } else {
                s.objective_lower += HighsCDouble::from(newbound) * cst;
            }

            if if lower { newbound < oldbound } else { newbound > oldbound } {
                let range = bound_range(dom.col_upper_[cu], dom.col_lower_[cu], dom.feastol(), dom.variable_type(col));
                s.capacity_threshold = dmax(s.capacity_threshold, if lower { cst * range } else { -cst * range });
            } else if s.num_inf_obj_lower == 0 && s.objective_lower > dom.md().upper_limit {
                s.set_domain_infeasible();
                unsafe { Self::update_activity_raw(this, col, newbound, oldbound, lower) };
            }
        } else {
            let ppu = partition_pos as usize;
            let relaxed = if lower { 0.0 } else { 1.0 };
            if newbound == relaxed {
                // binary bound of variable in clique partition is relaxed
                let partition = s.objective_lower_contributions[ppu].partition;
                let mut tree = ObjectiveContributionTree::new(this, partition);
                let curr_first = tree.first();

                tree.link_by_key(partition_pos);

                let mut old_contribution = 0.0;
                if curr_first != -1 {
                    old_contribution = s.objective_lower_contributions[curr_first as usize].contribution;
                }

                let pos_contribution = s.objective_lower_contributions[ppu].contribution;
                if partition_pos == tree.first() && pos_contribution != old_contribution {
                    s.objective_lower += old_contribution;
                    s.objective_lower -= pos_contribution;

                    // update the capacity threshold with the difference of the new
                    // highest contribution position to the lowest contribution as
                    // the column with the lowest contribution can be fixed to its
                    // bound that yields the highest objective value.
                    let best_pos = tree.last();
                    let mut delta = pos_contribution;
                    if best_pos != partition_pos {
                        delta -= s.objective_lower_contributions[best_pos as usize].contribution;
                    }
                    s.capacity_threshold = dmax(delta * (1.0 - dom.feastol()), s.capacity_threshold);
                } else {
                    // the new linked column could be the one with the new lowest
                    // contribution so update the capacity threshold to ensure
                    // propagation runs when it can be fixed to the bound that
                    // yields the highest objective value
                    s.capacity_threshold = dmax((old_contribution - pos_contribution) * (1.0 - dom.feastol()), s.capacity_threshold);
                }
            } else {
                // binary bound of variable in clique partition is tightened
                let partition = s.objective_lower_contributions[ppu].partition;
                let mut tree = ObjectiveContributionTree::new(this, partition);
                let was_first = tree.first() == partition_pos;
                if was_first {
                    s.objective_lower += s.objective_lower_contributions[ppu].contribution;
                }

                tree.unlink(partition_pos);

                if was_first {
                    let new_worst = tree.first();
                    if new_worst != -1 {
                        s.objective_lower -= s.objective_lower_contributions[new_worst as usize].contribution;
                    }
                }

                if s.num_inf_obj_lower == 0 && s.objective_lower > dom.md().upper_limit {
                    s.set_domain_infeasible();
                    unsafe { Self::update_activity_raw(this, col, newbound, oldbound, lower) };
                }
            }
        }
    }

    /// The body of `propagate`. The bound changes it makes come back into this
    /// object through the domain, so it works through a pointer.
    unsafe fn propagate_raw(this: *mut ObjectivePropagation) {
        let s = unsafe { &mut *this };
        if !s.should_be_propagated() {
            return;
        }
        let dom = s.dom();
        let of = s.of();

        let upper_limit = dom.md().upper_limit;
        if s.num_inf_obj_lower == 0 && s.objective_lower > upper_limit {
            s.set_domain_infeasible();
            return;
        }

        let obj_nonzeros = of.get_objective_nonzeros();

        let mut capacity = upper_limit - s.objective_lower;
        if s.num_inf_obj_lower == 1 {
            // Scan non-binary columns for infinite bound contribution until the
            // one column that contributes with an infinite bound is found which is
            // the only column that can be propagated
            for i in of.get_num_binaries_in_objective() as usize..obj_nonzeros.len() {
                let col = obj_nonzeros[i];
                let cu = col as usize;
                let cst = s.c(col);
                if (cst > 0.0 && dom.col_lower_[cu] != -kHighsInf) || (cst < 0.0 && dom.col_upper_[cu] != kHighsInf) {
                    continue;
                }
                dom.check_change_bound(
                    if cst > 0.0 { HighsBoundType::kUpper } else { HighsBoundType::kLower },
                    col,
                    capacity / cst,
                    Reason::objective(),
                );
                break;
            }
        } else {
            let num_partitions = of.get_num_clique_partitions();
            loop {
                let mut num_bound_changes: HighsInt = 0;
                for i in 0..num_partitions {
                    let tree = ObjectiveContributionTree::new(this, i);
                    let worst = tree.first();
                    if worst == -1 {
                        continue;
                    }

                    let mut contribution = s.objective_lower_contributions[worst as usize].contribution;

                    let second_worst = tree.successor(worst);
                    if second_worst != -1 {
                        contribution -= s.objective_lower_contributions[second_worst as usize].contribution;
                    }

                    // the upper limit already uses a tolerance, so we can do a hard
                    // cutoff
                    if contribution > f64::from(capacity) {
                        let col = s.objective_lower_contributions[worst as usize].col;
                        let cu = col as usize;
                        if s.c(col) > 0.0 {
                            if dom.col_upper_[cu] > 0.0 {
                                num_bound_changes += 1;
                                dom.change_bound_col(HighsBoundType::kUpper, col, 0.0, Reason::objective());
                                if dom.infeasible_ {
                                    break;
                                }
                            }
                        } else if dom.col_lower_[cu] < 1.0 {
                            num_bound_changes += 1;
                            dom.change_bound_col(HighsBoundType::kLower, col, 1.0, Reason::objective());
                            if dom.infeasible_ {
                                break;
                            }
                        }
                    } else if second_worst != -1 {
                        // it might be that we can the column with the lowest
                        // possible contribution to its bound value that yields the
                        // highest objective contribution.
                        let mut best = tree.last();
                        while best != tree.first() {
                            // difference to the column with the highest
                            // contribution is the objective increase when fixing
                            // the column to its bound with the lowest objective
                            // contribution. Due to the clique information that
                            // means the current column with the highest
                            // contribution will contribute with its worst bound.
                            let olc = &s.objective_lower_contributions;
                            if olc[tree.first() as usize].contribution - olc[best as usize].contribution > f64::from(capacity) {
                                let col = olc[best as usize].col;
                                if s.c(col) > 0.0 {
                                    debug_assert!(dom.col_lower_[col as usize] < 1.0);
                                    num_bound_changes += 1;
                                    dom.change_bound_col(HighsBoundType::kLower, col, 1.0, Reason::objective());
                                    if dom.infeasible_ {
                                        break;
                                    }
                                } else {
                                    debug_assert!(dom.col_upper_[col as usize] > 0.0);
                                    num_bound_changes += 1;
                                    dom.change_bound_col(HighsBoundType::kUpper, col, 0.0, Reason::objective());
                                    if dom.infeasible_ {
                                        break;
                                    }
                                }
                            } else {
                                break;
                            }

                            best = tree.last();
                        }

                        if dom.infeasible_ {
                            break;
                        }
                    }
                }

                if dom.infeasible_ {
                    break;
                }

                let start = of.get_clique_partition_starts()[num_partitions as usize] as usize;
                for i in start..obj_nonzeros.len() {
                    let col = obj_nonzeros[i];
                    let cu = col as usize;
                    let cst = s.c(col);
                    if cst > 0.0 {
                        let bound = (capacity + HighsCDouble::from(dom.col_lower_[cu]) * cst) / cst;
                        if dom.check_change_bound(HighsBoundType::kUpper, col, bound, Reason::objective()) {
                            num_bound_changes += 1;
                        }
                    } else {
                        let bound = (capacity + HighsCDouble::from(dom.col_upper_[cu]) * cst) / cst;
                        if dom.check_change_bound(HighsBoundType::kLower, col, bound, Reason::objective()) {
                            num_bound_changes += 1;
                        }
                    }
                    if dom.infeasible_ {
                        break;
                    }
                }
                if dom.infeasible_ {
                    break;
                }

                if num_bound_changes == 0 {
                    break;
                }
                capacity = upper_limit - s.objective_lower;
            }
        }

        s.recompute_capacity_threshold();
        s.is_propagated = true;
    }
}

/// `HighsDomain`.
pub struct HighsDomain {
    pub changedcolsflags_: Vec<u8>,
    pub changedcols_: Vec<HighsInt>,

    pub prop_row_num_changed_bounds_: Vec<(HighsInt, HighsInt)>,

    pub domchgstack_: Vec<HighsDomainChange>,
    pub domchgreason_: Vec<Reason>,
    pub prevboundval_: Vec<(f64, HighsInt)>,

    pub activitymin_: Vec<HighsCDouble>,
    pub activitymax_: Vec<HighsCDouble>,
    pub activitymininf_: Vec<HighsInt>,
    pub activitymaxinf_: Vec<HighsInt>,
    pub capacity_threshold_: Vec<f64>,
    pub propagateflags_: Vec<u8>,
    pub propagateinds_: Vec<HighsInt>,
    pub obj_prop_: ObjectivePropagation,

    // SAFETY: the MIP solver owns `mipdata_`, which owns (or outlives) every
    // domain of the solve.
    pub mipsolver: *mut HighsMipSolver,

    /// `std::deque<CutpoolPropagation>`: boxed so that the pools' pointers to
    /// the elements stay valid.
    pub cutpoolpropagation: Vec<Box<CutpoolPropagation>>,
    pub conflict_pool_propagation: Vec<Box<ConflictPoolPropagation>>,
    pub dual_fix_probing_propagation: DualFixProbingPropagation,

    pub infeasible_: bool,
    pub infeasible_reason: Reason,
    pub infeasible_pos: HighsInt,

    pub col_lower_pos_: Vec<HighsInt>,
    pub col_upper_pos_: Vec<HighsInt>,
    pub branch_pos_: Vec<HighsInt>,
    pub redundant_rows_: HighsHashTable<HighsInt>,
    pub record_redundant_rows_: bool,
    pub dual_fix_probing_active_: bool,

    pub col_lower_: Vec<f64>,
    pub col_upper_: Vec<f64>,
}

impl HighsDomain {
    /// `HighsDomain(HighsMipSolver& mipsolver)`.
    /// Boxed: its propagation objects point back at it.
    pub fn new(mipsolver: *mut HighsMipSolver) -> Box<Self> {
        // SAFETY: see the field `mipsolver`.
        let m = unsafe { &*mipsolver };
        let ncol = m.num_col() as usize;
        let mut d = Box::new(HighsDomain {
            changedcolsflags_: vec![0; ncol],
            changedcols_: Vec::with_capacity(ncol),
            prop_row_num_changed_bounds_: Vec::new(),
            domchgstack_: Vec::new(),
            domchgreason_: Vec::new(),
            prevboundval_: Vec::new(),
            activitymin_: Vec::new(),
            activitymax_: Vec::new(),
            activitymininf_: Vec::new(),
            activitymaxinf_: Vec::new(),
            capacity_threshold_: Vec::new(),
            propagateflags_: Vec::new(),
            propagateinds_: Vec::new(),
            obj_prop_: ObjectivePropagation::default(),
            mipsolver,
            cutpoolpropagation: Vec::new(),
            conflict_pool_propagation: Vec::new(),
            dual_fix_probing_propagation: DualFixProbingPropagation::default(),
            infeasible_: false,
            infeasible_reason: Reason::unspecified(),
            // uninitialised in the C++ until markInfeasible
            infeasible_pos: 0,
            col_lower_pos_: vec![-1; ncol],
            col_upper_pos_: vec![-1; ncol],
            branch_pos_: Vec::new(),
            redundant_rows_: HighsHashTable::new(),
            record_redundant_rows_: false,
            dual_fix_probing_active_: false,
            col_lower_: m.model().col_lower_.clone(),
            col_upper_: m.model().col_upper_.clone(),
        });
        let p: *mut HighsDomain = &mut *d;
        d.dual_fix_probing_propagation.domain = p;
        d.dual_fix_probing_propagation.mipsolver = mipsolver;
        d
    }

    /// The C++ copy constructor: a copy in a box, whose propagation objects
    /// point at it and are registered with their pools. As in the C++, the
    /// dual-fix probing state, the redundant rows and their flags are not
    /// copied but start empty.
    pub fn clone_boxed(other: &HighsDomain) -> Box<HighsDomain> {
        let mut d = Box::new(HighsDomain {
            changedcolsflags_: other.changedcolsflags_.clone(),
            changedcols_: other.changedcols_.clone(),
            prop_row_num_changed_bounds_: Vec::new(),
            domchgstack_: other.domchgstack_.clone(),
            domchgreason_: other.domchgreason_.clone(),
            prevboundval_: other.prevboundval_.clone(),
            activitymin_: other.activitymin_.clone(),
            activitymax_: other.activitymax_.clone(),
            activitymininf_: other.activitymininf_.clone(),
            activitymaxinf_: other.activitymaxinf_.clone(),
            capacity_threshold_: other.capacity_threshold_.clone(),
            propagateflags_: other.propagateflags_.clone(),
            propagateinds_: other.propagateinds_.clone(),
            obj_prop_: other.obj_prop_.clone(),
            mipsolver: other.mipsolver,
            cutpoolpropagation: Vec::new(),
            conflict_pool_propagation: Vec::new(),
            dual_fix_probing_propagation: DualFixProbingPropagation::default(),
            infeasible_: other.infeasible_,
            infeasible_reason: other.infeasible_reason,
            infeasible_pos: other.infeasible_pos,
            col_lower_pos_: other.col_lower_pos_.clone(),
            col_upper_pos_: other.col_upper_pos_.clone(),
            branch_pos_: other.branch_pos_.clone(),
            redundant_rows_: HighsHashTable::new(),
            record_redundant_rows_: false,
            dual_fix_probing_active_: false,
            col_lower_: other.col_lower_.clone(),
            col_upper_: other.col_upper_.clone(),
        });
        let p: *mut HighsDomain = &mut *d;
        d.copy_propagations_from(other, p);
        d
    }

    /// `operator=`. As in the C++, `infeasible_pos`, the redundant rows and the
    /// dual-fix probing state stay; probing ends.
    pub fn assign_from(&mut self, other: &HighsDomain) {
        if std::ptr::eq(self as *const HighsDomain, other) {
            return;
        }
        self.changedcolsflags_ = other.changedcolsflags_.clone();
        self.changedcols_ = other.changedcols_.clone();
        self.domchgstack_ = other.domchgstack_.clone();
        self.domchgreason_ = other.domchgreason_.clone();
        self.prevboundval_ = other.prevboundval_.clone();
        self.activitymin_ = other.activitymin_.clone();
        self.activitymax_ = other.activitymax_.clone();
        self.activitymininf_ = other.activitymininf_.clone();
        self.activitymaxinf_ = other.activitymaxinf_.clone();
        self.capacity_threshold_ = other.capacity_threshold_.clone();
        self.propagateflags_ = other.propagateflags_.clone();
        self.propagateinds_ = other.propagateinds_.clone();
        self.obj_prop_ = other.obj_prop_.clone();
        self.mipsolver = other.mipsolver;
        // the old objects unregister from their pools when dropped
        self.cutpoolpropagation.clear();
        self.conflict_pool_propagation.clear();
        self.infeasible_ = other.infeasible_;
        self.infeasible_reason = other.infeasible_reason;
        self.col_lower_pos_ = other.col_lower_pos_.clone();
        self.col_upper_pos_ = other.col_upper_pos_.clone();
        self.branch_pos_ = other.branch_pos_.clone();
        self.col_lower_ = other.col_lower_.clone();
        self.col_upper_ = other.col_upper_.clone();
        let p: *mut HighsDomain = self;
        self.copy_propagations_from(other, p);
        self.dual_fix_probing_active_ = false;
        self.dual_fix_probing_propagation.end_probing();
    }

    #[inline]
    pub fn mipsolver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    #[inline]
    pub fn mipdata(&self) -> &HighsMipSolverData {
        self.mipsolver().mipdata()
    }

    pub fn compute_min_activity(
        &self,
        start: HighsInt,
        end: HighsInt,
        ARindex: &[HighsInt],
        ARvalue: &[f64],
        ninfmin: &mut HighsInt,
        activitymin: &mut HighsCDouble,
    ) {
        *activitymin = HighsCDouble::from(0.0);
        *ninfmin = 0;
        if self.infeasible_ {
            for j in start..end {
                let col = ARindex[j as usize];
                let val = ARvalue[j as usize];
                debug_assert!((col as usize) < self.col_lower_.len());
                let mut tmp: HighsInt = 0;
                let lb = self.get_col_lower_pos(col, self.infeasible_pos - 1, &mut tmp);
                let ub = self.get_col_upper_pos(col, self.infeasible_pos - 1, &mut tmp);
                let contributionmin = activity_contribution_min(val, lb, ub);
                if contributionmin == -kHighsInf {
                    *ninfmin += 1;
                } else {
                    *activitymin += contributionmin;
                }
            }
        } else {
            for j in start..end {
                let col = ARindex[j as usize] as usize;
                let val = ARvalue[j as usize];
                debug_assert!(col < self.col_lower_.len());
                let contributionmin = activity_contribution_min(val, self.col_lower_[col], self.col_upper_[col]);
                if contributionmin == -kHighsInf {
                    *ninfmin += 1;
                } else {
                    *activitymin += contributionmin;
                }
            }
        }
        activitymin.renormalize();
    }

    pub fn compute_max_activity(
        &self,
        start: HighsInt,
        end: HighsInt,
        ARindex: &[HighsInt],
        ARvalue: &[f64],
        ninfmax: &mut HighsInt,
        activitymax: &mut HighsCDouble,
    ) {
        *activitymax = HighsCDouble::from(0.0);
        *ninfmax = 0;
        if self.infeasible_ {
            for j in start..end {
                let col = ARindex[j as usize];
                let val = ARvalue[j as usize];
                debug_assert!((col as usize) < self.col_lower_.len());
                let mut tmp: HighsInt = 0;
                let lb = self.get_col_lower_pos(col, self.infeasible_pos - 1, &mut tmp);
                let ub = self.get_col_upper_pos(col, self.infeasible_pos - 1, &mut tmp);
                let contribution = activity_contribution_max(val, lb, ub);
                if contribution == kHighsInf {
                    *ninfmax += 1;
                } else {
                    *activitymax += contribution;
                }
            }
        } else {
            for j in start..end {
                let col = ARindex[j as usize] as usize;
                let val = ARvalue[j as usize];
                debug_assert!(col < self.col_lower_.len());
                let contribution = activity_contribution_max(val, self.col_lower_[col], self.col_upper_[col]);
                if contribution == kHighsInf {
                    *ninfmax += 1;
                } else {
                    *activitymax += contribution;
                }
            }
        }
        activitymax.renormalize();
    }

    pub fn adjusted_ub(&self, col: HighsInt, boundVal: HighsCDouble, accept: &mut bool) -> f64 {
        let c = col as usize;
        let bound;
        if self.mipsolver().is_col_integral(col) {
            bound = f64::from((boundVal + self.feastol()).floor());
            *accept = bound < self.col_upper_[c] && self.col_upper_[c] - bound > 1000.0 * self.feastol() * bound.abs();
        } else {
            if (boundVal - self.col_lower_[c]).abs() <= self.epsilon() {
                bound = self.col_lower_[c];
            } else {
                bound = f64::from(boundVal);
            }
            if self.col_upper_[c] == kHighsInf {
                *accept = true;
            } else if bound + 1000.0 * self.feastol() < self.col_upper_[c] {
                let mut relative_improve = self.col_upper_[c] - bound;
                if self.col_lower_[c] != -kHighsInf {
                    relative_improve /= self.col_upper_[c] - self.col_lower_[c];
                } else {
                    relative_improve /= dmax(self.col_upper_[c].abs(), bound.abs());
                }
                *accept = relative_improve >= 0.3;
            } else {
                *accept = false;
            }
        }
        bound
    }

    pub fn adjusted_lb(&self, col: HighsInt, boundVal: HighsCDouble, accept: &mut bool) -> f64 {
        let c = col as usize;
        let bound;
        if self.mipsolver().is_col_integral(col) {
            bound = f64::from((boundVal - self.feastol()).ceil());
            *accept = bound > self.col_lower_[c] && bound - self.col_lower_[c] > 1000.0 * self.feastol() * bound.abs();
        } else {
            if (self.col_upper_[c] - boundVal).abs() <= self.epsilon() {
                bound = self.col_upper_[c];
            } else {
                bound = f64::from(boundVal);
            }
            if self.col_lower_[c] == -kHighsInf {
                *accept = true;
            } else if bound - 1000.0 * self.feastol() > self.col_lower_[c] {
                let mut relative_improve = bound - self.col_lower_[c];
                if self.col_upper_[c] != kHighsInf {
                    relative_improve /= self.col_upper_[c] - self.col_lower_[c];
                } else {
                    relative_improve /= dmax(self.col_lower_[c].abs(), bound.abs());
                }
                *accept = relative_improve >= 0.3;
            } else {
                *accept = false;
            }
        }
        bound
    }

    pub fn propagate_row_upper(
        &self,
        Rindex: &[HighsInt],
        Rvalue: &[f64],
        Rupper: f64,
        minactivity: &HighsCDouble,
        ninfmin: HighsInt,
        boundchgs: &mut [HighsDomainChange],
    ) -> HighsInt {
        debug_assert!(f64::from(*minactivity).is_finite());
        if ninfmin > 1 {
            return 0;
        }
        let mut numchgs: HighsInt = 0;
        for i in 0..Rindex.len() {
            let col = Rindex[i] as usize;
            let minresact;
            let actcontribution = activity_contribution_min(Rvalue[i], self.col_lower_[col], self.col_upper_[col]);
            if ninfmin == 1 {
                if actcontribution != -kHighsInf {
                    continue;
                }
                minresact = *minactivity;
            } else {
                minresact = *minactivity - actcontribution;
            }
            let bound_val = (Rupper - minresact) / Rvalue[i];
            if bound_val.abs() * kHighsTiny > self.feastol() {
                continue;
            }
            let mut accept = false;
            if Rvalue[i] > 0.0 {
                let bound = self.adjusted_ub(Rindex[i], bound_val, &mut accept);
                if accept {
                    boundchgs[numchgs as usize] = HighsDomainChange::new(bound, Rindex[i], HighsBoundType::kUpper);
                    numchgs += 1;
                }
            } else {
                let bound = self.adjusted_lb(Rindex[i], bound_val, &mut accept);
                if accept {
                    boundchgs[numchgs as usize] = HighsDomainChange::new(bound, Rindex[i], HighsBoundType::kLower);
                    numchgs += 1;
                }
            }
        }
        numchgs
    }

    pub fn propagate_row_lower(
        &self,
        Rindex: &[HighsInt],
        Rvalue: &[f64],
        Rlower: f64,
        maxactivity: &HighsCDouble,
        ninfmax: HighsInt,
        boundchgs: &mut [HighsDomainChange],
    ) -> HighsInt {
        debug_assert!(f64::from(*maxactivity).is_finite());
        if ninfmax > 1 {
            return 0;
        }
        let mut numchgs: HighsInt = 0;
        for i in 0..Rindex.len() {
            let col = Rindex[i] as usize;
            let maxresact;
            let actcontribution = activity_contribution_max(Rvalue[i], self.col_lower_[col], self.col_upper_[col]);
            if ninfmax == 1 {
                if actcontribution != kHighsInf {
                    continue;
                }
                maxresact = *maxactivity;
            } else {
                maxresact = *maxactivity - actcontribution;
            }
            let bound_val = (Rlower - maxresact) / Rvalue[i];
            if bound_val.abs() * kHighsTiny > self.feastol() {
                continue;
            }
            let mut accept = false;
            if Rvalue[i] < 0.0 {
                let bound = self.adjusted_ub(Rindex[i], bound_val, &mut accept);
                if accept {
                    boundchgs[numchgs as usize] = HighsDomainChange::new(bound, Rindex[i], HighsBoundType::kUpper);
                    numchgs += 1;
                }
            } else {
                let bound = self.adjusted_lb(Rindex[i], bound_val, &mut accept);
                if accept {
                    boundchgs[numchgs as usize] = HighsDomainChange::new(bound, Rindex[i], HighsBoundType::kLower);
                    numchgs += 1;
                }
            }
        }
        numchgs
    }

    pub fn get_changed_cols(&self) -> &Vec<HighsInt> {
        &self.changedcols_
    }

    pub fn add_cutpool(&mut self, cutpool: &mut HighsCutPool) {
        let cutpoolindex = self.cutpoolpropagation.len() as HighsInt;
        let p: *mut HighsDomain = self;
        let prop = CutpoolPropagation::new(cutpoolindex, p, cutpool);
        self.cutpoolpropagation.push(prop);
    }

    pub fn add_conflict_pool(&mut self, conflictPool: &mut HighsConflictPool) {
        let conflict_pool_index = self.conflict_pool_propagation.len() as HighsInt;
        let p: *mut HighsDomain = self;
        let prop = ConflictPoolPropagation::new(conflict_pool_index, p, conflictPool);
        self.conflict_pool_propagation.push(prop);
    }

    /// `clearChangedCols()`.
    pub fn clear_changed_cols(&mut self) {
        for &i in self.changedcols_.iter() {
            self.changedcolsflags_[i as usize] = 0;
        }
        self.changedcols_.clear();
    }

    pub fn remove_continuous_changed_cols(&mut self) {
        for &i in self.changedcols_.iter() {
            self.changedcolsflags_[i as usize] = self.mipsolver().is_col_integral(i) as u8;
        }
        let flags = &self.changedcolsflags_;
        self.changedcols_.retain(|&i| flags[i as usize] != 0);
    }

    /// `clearChangedCols(size_t start)`.
    pub fn clear_changed_cols_from(&mut self, start: usize) {
        for i in start..self.changedcols_.len() {
            let c = self.changedcols_[i] as usize;
            self.changedcolsflags_[c] = 0;
        }
        self.changedcols_.truncate(start);
    }

    pub fn is_changed_col(&self, col: HighsInt) -> bool {
        self.changedcolsflags_[col as usize] != 0
    }

    pub fn mark_propagate(&mut self, row: HighsInt) {
        let r = row as usize;
        if self.propagateflags_[r] == 0 {
            let m = self.mipsolver();
            let proplower = !self.is_row_lower_redundant(row)
                && (self.activitymaxinf_[r] == 1 || self.activitymax_[r] - m.row_lower(row) <= self.capacity_threshold_[r]);
            let propupper = !self.is_row_upper_redundant(row)
                && (self.activitymininf_[r] == 1 || m.row_upper(row) - self.activitymin_[r] <= self.capacity_threshold_[r]);
            if proplower || propupper {
                self.propagateinds_.push(row);
                self.propagateflags_[r] = 1;
            }
        }
    }

    pub fn is_active(&self, domchg: &HighsDomainChange) -> bool {
        if domchg.boundtype == HighsBoundType::kLower {
            domchg.boundval <= self.col_lower_[domchg.column as usize]
        } else {
            domchg.boundval >= self.col_upper_[domchg.column as usize]
        }
    }

    pub fn mark_propagate_cut(&mut self, reason: Reason) {
        match reason.type_ {
            Reason::kUnknown
            | Reason::kCliqueTable
            | Reason::kBranching
            | Reason::kModelRowLower
            | Reason::kModelRowUpper
            | Reason::kConflictingBounds
            | Reason::kObjective => {}
            t => {
                let ncut = self.cutpoolpropagation.len() as HighsInt;
                debug_assert!(t >= 0 && t < ncut + self.conflict_pool_propagation.len() as HighsInt);
                if t < ncut {
                    self.cutpoolpropagation[t as usize].mark_propagate_cut(reason.index);
                } else {
                    self.conflict_pool_propagation[(t - ncut) as usize].mark_propagate_conflict(reason.index);
                }
            }
        }
    }

    pub fn setup_objective_propagation(&mut self) {
        let p: *mut HighsDomain = self;
        self.obj_prop_ = ObjectivePropagation::new(p);
    }

    pub fn compute_row_activities(&mut self) {
        let nrow = self.mipsolver().num_row() as usize;
        self.activitymin_.resize(nrow, HighsCDouble::default());
        self.activitymininf_.resize(nrow, 0);
        self.activitymax_.resize(nrow, HighsCDouble::default());
        self.activitymaxinf_.resize(nrow, 0);
        self.capacity_threshold_.resize(nrow, 0.0);
        self.propagateflags_.resize(nrow, 0);
        self.propagateinds_.reserve(nrow);

        let md = self.md();
        for i in 0..nrow {
            let start = md.ar_start_[i];
            let end = md.ar_start_[i + 1];
            let (mut ninf, mut act) = (0, HighsCDouble::default());
            self.compute_min_activity(start, end, &md.ar_index_, &md.ar_value_, &mut ninf, &mut act);
            self.activitymininf_[i] = ninf;
            self.activitymin_[i] = act;
            self.compute_max_activity(start, end, &md.ar_index_, &md.ar_value_, &mut ninf, &mut act);
            self.activitymaxinf_[i] = ninf;
            self.activitymax_[i] = act;

            self.recompute_capacity_threshold(i as HighsInt);

            let row = i as HighsInt;
            if (self.activitymininf_[i] <= 1 && self.mipsolver().row_upper(row) != kHighsInf)
                || (self.activitymaxinf_[i] <= 1 && self.mipsolver().row_lower(row) != -kHighsInf)
            {
                self.mark_propagate(row);
            }
        }
    }

    /// `markInfeasible(Reason reason = Reason::unspecified())`.
    pub fn mark_infeasible(&mut self, reason: Reason) {
        self.infeasible_ = true;
        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
        self.infeasible_reason = reason;
    }

    pub fn infeasible(&self) -> bool {
        self.infeasible_
    }

    pub fn change_bound(&mut self, mut boundchg: HighsDomainChange, reason: Reason) {
        debug_assert!(boundchg.column >= 0);
        debug_assert!((boundchg.column as usize) < self.col_upper_.len());
        let c = boundchg.column as usize;

        let prev_pos;
        if boundchg.boundtype == HighsBoundType::kLower {
            if self.mipsolver().is_col_integral(boundchg.column) {
                boundchg.boundval = (boundchg.boundval - self.feastol()).ceil();
            }
            if boundchg.boundval <= self.col_lower_[c] {
                if reason.type_ != Reason::kBranching {
                    return;
                }
                boundchg.boundval = self.col_lower_[c];
            }
            if boundchg.boundval > self.col_upper_[c] {
                if boundchg.boundval - self.col_upper_[c] > self.feastol() {
                    self.md().debug_solution.node_pruned(self, kHighsInf);
                    if !self.infeasible_ {
                        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
                        self.infeasible_ = true;
                        self.infeasible_reason = Reason::conflicting_bounds(self.domchgstack_.len() as HighsInt);
                    }
                } else {
                    boundchg.boundval = self.col_upper_[c];
                    if boundchg.boundval == self.col_lower_[c] {
                        return;
                    }
                }
            }
            prev_pos = self.col_lower_pos_[c];
            self.col_lower_pos_[c] = self.domchgstack_.len() as HighsInt;
        } else {
            if self.mipsolver().is_col_integral(boundchg.column) {
                boundchg.boundval = (boundchg.boundval + self.feastol()).floor();
            }
            if boundchg.boundval >= self.col_upper_[c] {
                if reason.type_ != Reason::kBranching {
                    return;
                }
                boundchg.boundval = self.col_upper_[c];
            }
            if boundchg.boundval < self.col_lower_[c] {
                if self.col_lower_[c] - boundchg.boundval > self.feastol() {
                    self.md().debug_solution.node_pruned(self, kHighsInf);
                    if !self.infeasible_ {
                        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
                        self.infeasible_ = true;
                        self.infeasible_reason = Reason::conflicting_bounds(self.domchgstack_.len() as HighsInt);
                    }
                } else {
                    boundchg.boundval = self.col_lower_[c];
                    if boundchg.boundval == self.col_upper_[c] {
                        return;
                    }
                }
            }
            prev_pos = self.col_upper_pos_[c];
            self.col_upper_pos_[c] = self.domchgstack_.len() as HighsInt;
        }

        self.md().debug_solution.bound_change_added(self, &boundchg, reason.type_ == Reason::kBranching);

        if reason.type_ == Reason::kBranching {
            self.branch_pos_.push(self.domchgstack_.len() as HighsInt);
        }

        debug_assert!(prev_pos < self.domchgstack_.len() as HighsInt);

        let binary = self.is_binary(boundchg.column);

        let oldbound = self.do_change_bound(&boundchg);

        self.prevboundval_.push((oldbound, prev_pos));
        self.domchgstack_.push(boundchg);
        self.domchgreason_.push(reason);

        if binary && !self.infeasible_ && self.is_fixed(boundchg.column) {
            let val = (self.col_lower_[c] > 0.5) as HighsInt;
            // SAFETY: `mipdata_` outlives the domain; the clique table and the
            // implications are fields of it, separate from this domain.
            let md = unsafe { (*self.mipsolver).mipdata_ };
            unsafe { (*md).cliquetable.add_implications(self, boundchg.column, val) };
            if !self.infeasible_ {
                let val = (self.col_lower_[c] > 0.5) as HighsInt;
                unsafe { (*md).implications.apply_implications(self, boundchg.column, val) };
            }
        }
    }

    /// `changeBound(boundtype, col, boundval, reason)`.
    pub fn change_bound_col(&mut self, boundtype: HighsBoundType, col: HighsInt, boundval: f64, reason: Reason) {
        self.change_bound(HighsDomainChange::new(boundval, col, boundtype), reason);
    }

    pub fn check_change_bound(&mut self, boundtype: HighsBoundType, col: HighsInt, boundval: HighsCDouble, reason: Reason) -> bool {
        if boundval.abs() * kHighsTiny > self.feastol() {
            return false;
        }
        let mut accept = false;
        let bound = if boundtype == HighsBoundType::kLower {
            self.adjusted_lb(col, boundval, &mut accept)
        } else {
            self.adjusted_ub(col, boundval, &mut accept)
        };
        if !accept {
            return false;
        }
        self.change_bound_col(boundtype, col, bound, reason);
        true
    }

    /// `fixCol(col, val, Reason reason = Reason::unspecified())`.
    pub fn fix_col(&mut self, col: HighsInt, val: f64, reason: Reason) {
        let c = col as usize;
        if self.col_lower_[c] < val {
            self.change_bound(HighsDomainChange::new(val, col, HighsBoundType::kLower), reason);
            if !self.infeasible_ {
                self.propagate();
            }
        }

        if !self.infeasible_ && self.col_upper_[c] > val {
            self.change_bound(HighsDomainChange::new(val, col, HighsBoundType::kUpper), reason);
        }
    }

    pub fn backtrack_to_global(&mut self) {
        let mut k = self.domchgstack_.len() as HighsInt - 1;
        let old_infeasible = self.infeasible_;
        let old_reason = self.infeasible_reason;

        if self.infeasible_ && self.infeasible_pos == self.domchgstack_.len() as HighsInt {
            self.infeasible_ = false;
            self.infeasible_reason = Reason::unspecified();
        }

        while k >= 0 {
            let ku = k as usize;
            let (prevbound, prevpos) = self.prevboundval_[ku];
            debug_assert!(prevpos < k);
            let ch = self.domchgstack_[ku];
            self.md().debug_solution.bound_change_removed(self, &ch);

            if ch.boundtype == HighsBoundType::kLower {
                debug_assert!(self.col_lower_pos_[ch.column as usize] == k);
                self.col_lower_pos_[ch.column as usize] = prevpos;
            } else {
                debug_assert!(self.col_upper_pos_[ch.column as usize] == k);
                self.col_upper_pos_[ch.column as usize] = prevpos;
            }

            if prevbound != ch.boundval {
                // change back to global bound
                self.do_change_bound(&HighsDomainChange::new(prevbound, ch.column, ch.boundtype));
            }

            if self.infeasible_ && self.infeasible_pos == k {
                self.infeasible_ = false;
                self.infeasible_reason = Reason::unspecified();
            }

            k -= 1;
        }

        if old_infeasible {
            self.mark_propagate_cut(old_reason);
            self.infeasible_reason = Reason::unspecified();
            self.infeasible_ = false;
        }

        let numreason = self.domchgreason_.len() as HighsInt;
        for i in (k + 1)..numreason {
            let r = self.domchgreason_[i as usize];
            self.mark_propagate_cut(r);
        }

        self.domchgstack_.clear();
        self.prevboundval_.clear();
        self.domchgreason_.clear();
        self.branch_pos_.clear();
    }

    pub fn backtrack(&mut self) -> HighsDomainChange {
        let mut k = self.domchgstack_.len() as HighsInt - 1;
        let old_infeasible = self.infeasible_;
        let old_reason = self.infeasible_reason;

        if self.infeasible_ && self.infeasible_pos == self.domchgstack_.len() as HighsInt {
            self.infeasible_ = false;
            self.infeasible_reason = Reason::unspecified();
        }
        while k >= 0 {
            let ku = k as usize;
            let (prevbound, prevpos) = self.prevboundval_[ku];
            debug_assert!(prevpos < k);
            let ch = self.domchgstack_[ku];
            self.md().debug_solution.bound_change_removed(self, &ch);

            if ch.boundtype == HighsBoundType::kLower {
                debug_assert!(self.col_lower_pos_[ch.column as usize] == k);
                self.col_lower_pos_[ch.column as usize] = prevpos;
            } else {
                debug_assert!(self.col_upper_pos_[ch.column as usize] == k);
                self.col_upper_pos_[ch.column as usize] = prevpos;
            }

            // change back to global bound
            self.do_change_bound(&HighsDomainChange::new(prevbound, ch.column, ch.boundtype));

            if self.infeasible_ && self.infeasible_pos == k {
                self.infeasible_ = false;
                self.infeasible_reason = Reason::unspecified();
            }

            if self.domchgreason_[ku].type_ == Reason::kBranching {
                self.branch_pos_.pop();
                break;
            }

            k -= 1;
        }

        if old_infeasible {
            self.mark_propagate_cut(old_reason);
            self.infeasible_reason = Reason::unspecified();
            self.infeasible_ = false;
        }

        let numreason = self.domchgreason_.len() as HighsInt;
        for i in (k + 1)..numreason {
            let r = self.domchgreason_[i as usize];
            self.mark_propagate_cut(r);
        }

        if k < 0 {
            self.domchgstack_.clear();
            self.prevboundval_.clear();
            self.domchgreason_.clear();
            self.branch_pos_.clear();
            return HighsDomainChange::new(0.0, -1, HighsBoundType::kLower);
        }

        let ku = k as usize;
        let backtrackboundchg = self.domchgstack_[ku];
        self.domchgstack_.truncate(ku);
        self.domchgreason_.truncate(ku);
        self.prevboundval_.truncate(ku);

        backtrackboundchg
    }

    pub fn get_branching_positions(&self) -> &Vec<HighsInt> {
        &self.branch_pos_
    }

    pub fn get_previous_bounds(&self) -> &Vec<(f64, HighsInt)> {
        &self.prevboundval_
    }

    /// Walk the prevboundval_ chain until we find a position where the bound
    /// value is strictly past the target (in the given direction).
    pub fn walk_bound_chain(&self, pos: &mut HighsInt, target: f64, direction: HighsInt) -> bool {
        let dir = direction as f64;
        while *pos != -1 && dir * self.prevboundval_[*pos as usize].0 >= dir * target {
            *pos = self.prevboundval_[*pos as usize].1;
        }
        *pos != -1
    }

    pub fn get_domain_change_stack(&self) -> &Vec<HighsDomainChange> {
        &self.domchgstack_
    }

    pub fn get_domain_change_reason(&self) -> &Vec<Reason> {
        &self.domchgreason_
    }

    pub fn get_objective_lower_bound(&self) -> f64 {
        if self.obj_prop_.is_active() && self.obj_prop_.num_inf_obj_lower == 0 {
            return f64::from(self.obj_prop_.objective_lower);
        }
        -kHighsInf
    }

    /// `getCutoffConstraint(vals, inds, len, rhs)`: returns (vals, inds, rhs).
    pub fn get_cutoff_constraint(&mut self) -> (&[f64], &[HighsInt], f64) {
        let n = self.domchgstack_.len() as HighsInt;
        self.obj_prop_.get_propagation_constraint(n, -1)
    }

    pub fn get_num_domain_changes(&self) -> HighsInt {
        self.domchgstack_.len() as HighsInt
    }

    pub fn col_bounds_are_global(&self, col: HighsInt) -> bool {
        self.col_lower_pos_[col as usize] == -1 && self.col_upper_pos_[col as usize] == -1
    }

    pub fn get_branch_depth(&self) -> HighsInt {
        self.branch_pos_.len() as HighsInt
    }

    pub fn get_reduced_domain_change_stack(&self, branchingPositions: &mut Vec<HighsInt>) -> Vec<HighsDomainChange> {
        let mut reducedstack: Vec<HighsDomainChange> = Vec::new();
        if self.domchgstack_.is_empty() {
            return reducedstack;
        }
        let add_change_to_reduced_stack = |i: HighsInt, reducedstack: &mut Vec<HighsDomainChange>, branchingPositions: &mut Vec<HighsInt>| {
            let iu = i as usize;
            if self.domchgreason_[iu].type_ == Reason::kBranching {
                branchingPositions.push(reducedstack.len() as HighsInt);
            } else {
                let mut k = i;
                while self.prevboundval_[k as usize].1 != -1 {
                    k = self.prevboundval_[k as usize].1;
                    if self.domchgreason_[k as usize].type_ == Reason::kBranching {
                        branchingPositions.push(reducedstack.len() as HighsInt);
                        break;
                    }
                }
            }
            reducedstack.push(self.domchgstack_[iu]);
        };
        // Collect tightest bound on each column in stack order
        let stackSize = self.domchgstack_.len() as HighsInt;
        let numCols = self.mipsolver().num_col();
        let mut logNumCols: HighsInt = 0;
        let mut v = numCols - 1;
        while v > 0 {
            logNumCols += 1;
            v >>= 1;
        }
        if (stackSize - 1) / numCols <= logNumCols {
            // Stack smaller than n * (1 + ceil(log2(n)))
            reducedstack.reserve(stackSize as usize);
            branchingPositions.reserve(self.branch_pos_.len());
            for i in 0..stackSize {
                let d = &self.domchgstack_[i as usize];
                // keep only the tightest bound change for each variable
                if (d.boundtype == HighsBoundType::kLower && self.col_lower_pos_[d.column as usize] != i)
                    || (d.boundtype == HighsBoundType::kUpper && self.col_upper_pos_[d.column as usize] != i)
                {
                    continue;
                }
                add_change_to_reduced_stack(i, &mut reducedstack, branchingPositions);
            }
        } else {
            // Stack is large. Avoid iterating over entire stack to hedge
            // against worst-case performance
            let mut positions: Vec<HighsInt> = Vec::with_capacity(2 * numCols as usize);
            for col in 0..numCols as usize {
                if self.col_lower_pos_[col] != -1 {
                    positions.push(self.col_lower_pos_[col]);
                }
                if self.col_upper_pos_[col] != -1 {
                    positions.push(self.col_upper_pos_[col]);
                }
            }
            // pdqsort of distinct integers: any correct sort gives this order
            positions.sort_unstable();
            reducedstack.reserve(positions.len());
            branchingPositions.reserve(positions.len().min(self.branch_pos_.len()));
            for &i in positions.iter() {
                add_change_to_reduced_stack(i, &mut reducedstack, branchingPositions);
            }
        }

        reducedstack.shrink_to_fit();
        reducedstack
    }

    /// `setDomainChangeStack(domchgstack)`.
    pub fn set_domain_change_stack(&mut self, domchgstack: &[HighsDomainChange]) {
        self.infeasible_ = false;
        self.md().debug_solution.reset_domain(self);

        self.reset_stack_positions();
        for k in 0..domchgstack.len() {
            let ch = domchgstack[k];
            let c = ch.column as usize;
            if ch.boundtype == HighsBoundType::kLower && ch.boundval <= self.col_lower_[c] {
                continue;
            }
            if ch.boundtype == HighsBoundType::kUpper && ch.boundval >= self.col_upper_[c] {
                continue;
            }
            self.change_bound(ch, Reason::unspecified());
            if self.infeasible_ {
                break;
            }
        }
    }

    /// `setDomainChangeStack(domchgstack, branchingPositions)`.
    pub fn set_domain_change_stack_with_branching(&mut self, domchgstack: &[HighsDomainChange], branchingPositions: &[HighsInt]) {
        self.infeasible_ = false;
        self.md().debug_solution.reset_domain(self);
        let no_symmetry = !self.md().detect_symmetries;

        self.reset_stack_positions();
        let stacksize = domchgstack.len() as HighsInt;
        let mut k: HighsInt = 0;
        for &branch_pos in branchingPositions {
            while k < branch_pos {
                let ch = domchgstack[k as usize];
                let c = ch.column as usize;
                k += 1;
                if ch.boundtype == HighsBoundType::kLower && ch.boundval <= self.col_lower_[c] {
                    continue;
                }
                if ch.boundtype == HighsBoundType::kUpper && ch.boundval >= self.col_upper_[c] {
                    continue;
                }
                self.change_bound(ch, Reason::unspecified());
                if !self.infeasible_ {
                    self.propagate();
                }
                if self.infeasible_ {
                    return;
                }
            }

            if k == stacksize {
                return;
            }

            let ch = domchgstack[k as usize];
            let c = ch.column as usize;
            // Remove redundant branching changes unless symmetry is active
            if no_symmetry {
                if ch.boundtype == HighsBoundType::kLower {
                    if ch.boundval <= self.col_lower_[c] {
                        if ch.boundval < self.col_lower_[c] {
                            continue;
                        }
                        if self.col_lower_pos_[c] != -1 {
                            continue;
                        }
                    }
                } else if ch.boundval >= self.col_upper_[c] {
                    if ch.boundval > self.col_upper_[c] {
                        continue;
                    }
                    if self.col_upper_pos_[c] != -1 {
                        continue;
                    }
                }
            }

            self.change_bound(ch, Reason::branching());
            if !self.infeasible_ {
                self.propagate();
            }
            if self.infeasible_ {
                return;
            }
        }

        while k < stacksize {
            let ch = domchgstack[k as usize];
            let c = ch.column as usize;
            k += 1;
            if ch.boundtype == HighsBoundType::kLower && ch.boundval <= self.col_lower_[c] {
                continue;
            }
            if ch.boundtype == HighsBoundType::kUpper && ch.boundval >= self.col_upper_[c] {
                continue;
            }
            self.md().debug_solution.bound_change_added(self, &ch, true);
            self.change_bound(ch, Reason::unspecified());
            if !self.infeasible_ {
                self.propagate();
            }
            if self.infeasible_ {
                break;
            }
        }
    }

    pub fn propagate(&mut self) -> bool {
        let this: *mut HighsDomain = self;
        // SAFETY: `this` is the domain borrowed here.
        unsafe { Self::propagate_raw(this) }
    }

    pub fn get_col_lower_pos(&self, col: HighsInt, stackpos: HighsInt, pos: &mut HighsInt) -> f64 {
        let mut lb = self.col_lower_[col as usize];
        *pos = self.col_lower_pos_[col as usize];
        while *pos > stackpos || (*pos != -1 && self.prevboundval_[*pos as usize].0 == lb) {
            lb = self.prevboundval_[*pos as usize].0;
            *pos = self.prevboundval_[*pos as usize].1;
        }
        lb
    }

    pub fn get_col_upper_pos(&self, col: HighsInt, stackpos: HighsInt, pos: &mut HighsInt) -> f64 {
        let mut ub = self.col_upper_[col as usize];
        *pos = self.col_upper_pos_[col as usize];
        while *pos > stackpos || (*pos != -1 && self.prevboundval_[*pos as usize].0 == ub) {
            ub = self.prevboundval_[*pos as usize].0;
            *pos = self.prevboundval_[*pos as usize].1;
        }
        ub
    }

    pub fn conflict_analysis(&mut self, conflictPool: &mut HighsConflictPool, globaldom: &mut HighsDomain, pseudocost: &mut HighsPseudocost) {
        if std::ptr::eq(globaldom as *const HighsDomain, self) {
            return;
        }
        if globaldom.infeasible() || !self.infeasible_ {
            return;
        }
        globaldom.propagate();
        if globaldom.infeasible() {
            return;
        }
        let mut conflict_set = ConflictSet::new(self, globaldom);
        conflict_set.conflict_analysis(conflictPool, pseudocost);
    }

    pub fn conflict_analysis_proof(
        &mut self,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        globaldom: &mut HighsDomain,
        pseudocost: &mut HighsPseudocost,
    ) {
        if std::ptr::eq(globaldom as *const HighsDomain, self) {
            return;
        }
        if globaldom.infeasible() {
            return;
        }
        globaldom.propagate();
        if globaldom.infeasible() {
            return;
        }
        let mut conflict_set = ConflictSet::new(self, globaldom);
        conflict_set.conflict_analysis_proof(proofinds, proofvals, proofrhs, conflictPool, pseudocost);
    }

    pub fn conflict_analyze_reconvergence(
        &mut self,
        domchg: &HighsDomainChange,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        globaldom: &mut HighsDomain,
        pseudocost: &mut HighsPseudocost,
    ) {
        if std::ptr::eq(globaldom as *const HighsDomain, self) {
            return;
        }
        if globaldom.infeasible() {
            return;
        }
        globaldom.propagate();
        if globaldom.infeasible() {
            return;
        }

        let mut conflict_set = ConflictSet::new(self, globaldom);

        let mut ninfmin: HighsInt = 0;
        let mut activitymin = HighsCDouble::default();
        globaldom.compute_min_activity(0, proofinds.len() as HighsInt, proofinds, proofvals, &mut ninfmin, &mut activitymin);
        if ninfmin != 0 {
            return;
        }

        let frontier = std::mem::take(&mut conflict_set.reconvergence_frontier);
        let explained = conflict_set.explain_bound_change_leq(
            &frontier,
            &LocalDomChg { pos: self.domchgstack_.len() as HighsInt, domchg: *domchg },
            proofinds,
            proofvals,
            proofrhs,
            f64::from(activitymin),
        );
        conflict_set.reconvergence_frontier = frontier;
        if !explained {
            return;
        }

        if 10 * conflict_set.resolved_domain_changes.len() > 1000 + 3 * self.md().integral_cols.len() {
            return;
        }

        for ldc in &conflict_set.resolved_domain_changes {
            conflict_set.reconvergence_frontier.entry(ldc.pos).or_insert(ldc.domchg);
        }

        let mut depth = self.branch_pos_.len() as HighsInt;
        while depth > 0 {
            let branch_pos = self.branch_pos_[depth as usize - 1] as usize;
            if self.domchgstack_[branch_pos].boundval != self.prevboundval_[branch_pos].0 {
                break;
            }
            depth -= 1;
        }

        let mut frontier = std::mem::take(&mut conflict_set.reconvergence_frontier);
        conflict_set.resolve_depth(&mut frontier, depth, 0, pseudocost, 0, false);
        conflictPool.add_reconvergence_cut(self, &frontier, domchg);
    }

    pub fn tighten_coefficients(&self, inds: &mut [HighsInt], vals: &mut [f64], rhs: &mut f64) {
        let len = inds.len();
        let mut maxactivity = HighsCDouble::from(0.0);

        for i in 0..len {
            let c = inds[i] as usize;
            if vals[i] > 0.0 {
                if self.col_upper_[c] == kHighsInf {
                    return;
                }
                maxactivity += HighsCDouble::from(self.col_upper_[c]) * vals[i];
            } else {
                if self.col_lower_[c] == -kHighsInf {
                    return;
                }
                maxactivity += HighsCDouble::from(self.col_lower_[c]) * vals[i];
            }
        }

        let maxabscoef = maxactivity - *rhs;
        if maxabscoef > self.feastol() {
            let mut upper = HighsCDouble::from(*rhs);
            let mut tightened: HighsInt = 0;
            let mac = f64::from(maxabscoef);
            for i in 0..len {
                if self.mipsolver().is_col_continuous(inds[i]) {
                    continue;
                }
                let c = inds[i] as usize;
                if vals[i] > mac {
                    let delta = vals[i] - maxabscoef;
                    upper -= delta * self.col_upper_[c];
                    vals[i] = mac;
                    tightened += 1;
                } else if vals[i] < -mac {
                    let delta = -vals[i] - maxabscoef;
                    upper += delta * self.col_lower_[c];
                    vals[i] = -mac;
                    tightened += 1;
                }
            }

            if tightened != 0 {
                *rhs = f64::from(upper);
            }
        }
    }

    pub fn get_min_activity(&self, row: HighsInt) -> f64 {
        if self.activitymininf_[row as usize] == 0 { f64::from(self.activitymin_[row as usize]) } else { -kHighsInf }
    }

    pub fn get_max_activity(&self, row: HighsInt) -> f64 {
        if self.activitymaxinf_[row as usize] == 0 { f64::from(self.activitymax_[row as usize]) } else { kHighsInf }
    }

    // the differences between activities and row sides are computed in full
    // precision before comparing with the tolerance, since comparing a
    // HighsCDouble with a double rounds it first; this keeps the redundancy
    // and infeasibility checks consistent at the tolerance boundary
    pub fn is_row_lower_redundant(&self, row: HighsInt) -> bool {
        let r = row as usize;
        let lower = self.mipsolver().row_lower(row);
        lower == -kHighsInf || (self.activitymininf_[r] == 0 && f64::from(lower - self.activitymin_[r]) <= self.feastol())
    }

    pub fn is_row_upper_redundant(&self, row: HighsInt) -> bool {
        let r = row as usize;
        let upper = self.mipsolver().row_upper(row);
        upper == kHighsInf || (self.activitymaxinf_[r] == 0 && f64::from(self.activitymax_[r] - upper) <= self.feastol())
    }

    pub fn is_row_lower_infeasible(&self, row: HighsInt) -> bool {
        let r = row as usize;
        let lower = self.mipsolver().row_lower(row);
        lower != -kHighsInf && self.activitymaxinf_[r] == 0 && f64::from(lower - self.activitymax_[r]) > self.feastol()
    }

    pub fn is_row_upper_infeasible(&self, row: HighsInt) -> bool {
        let r = row as usize;
        let upper = self.mipsolver().row_upper(row);
        upper != kHighsInf && self.activitymininf_[r] == 0 && f64::from(self.activitymin_[r] - upper) > self.feastol()
    }

    pub fn get_min_cut_activity(&self, cutpool: &HighsCutPool, cut: HighsInt) -> f64 {
        for cutpoolprop in &self.cutpoolpropagation {
            if std::ptr::eq(cutpoolprop.cutpool as *const HighsCutPool, cutpool) {
                let c = cut as usize;
                return if c < cutpoolprop.propagatecutflags_.len()
                    && (cutpoolprop.propagatecutflags_[c] & 2) == 0
                    && cutpoolprop.activitycutsinf_[c] == 0
                {
                    f64::from(cutpoolprop.activitycuts_[c])
                } else {
                    -kHighsInf
                };
            }
        }
        -kHighsInf
    }

    pub fn is_binary(&self, col: HighsInt) -> bool {
        self.mipsolver().is_col_integral(col) && self.col_lower_[col as usize] == 0.0 && self.col_upper_[col as usize] == 1.0
    }

    pub fn is_global_binary(&self, col: HighsInt) -> bool {
        let m = self.mipsolver();
        m.is_col_integral(col) && m.model().col_lower_[col as usize] == 0.0 && m.model().col_upper_[col as usize] == 1.0
    }

    pub fn variable_type(&self, col: HighsInt) -> HighsVarType {
        self.mipsolver().variable_type(col)
    }

    pub fn is_fixed(&self, col: HighsInt) -> bool {
        self.col_lower_[col as usize] == self.col_upper_[col as usize]
    }

    pub fn is_fixed_to_val(&self, col: HighsInt, val: HighsInt) -> bool {
        self.col_lower_[col as usize] == val as f64 && self.col_upper_[col as usize] == val as f64
    }

    pub fn is_fixing(&self, domchg: &HighsDomainChange) -> bool {
        let otherbound = if domchg.boundtype == HighsBoundType::kUpper {
            self.col_lower_[domchg.column as usize]
        } else {
            self.col_upper_[domchg.column as usize]
        };
        (domchg.boundval - otherbound).abs() <= self.epsilon()
    }

    pub fn flip(&self, domchg: &HighsDomainChange) -> HighsDomainChange {
        if domchg.boundtype == HighsBoundType::kLower {
            let mut flipped = HighsDomainChange::new(domchg.boundval - self.feastol(), domchg.column, HighsBoundType::kUpper);
            if self.mipsolver().is_col_integral(domchg.column) {
                flipped.boundval = flipped.boundval.floor();
            }
            flipped
        } else {
            let mut flipped = HighsDomainChange::new(domchg.boundval + self.feastol(), domchg.column, HighsBoundType::kLower);
            if self.mipsolver().is_col_integral(domchg.column) {
                flipped.boundval = flipped.boundval.ceil();
            }
            flipped
        }
    }

    pub fn feastol(&self) -> f64 {
        self.mipdata().feastol
    }

    pub fn epsilon(&self) -> f64 {
        self.mipdata().epsilon
    }

    pub fn num_model_nonzeros(&self) -> HighsInt {
        self.mipsolver().num_nonzero()
    }

    pub fn in_submip(&self) -> bool {
        self.mipsolver().submip
    }

    pub fn clear_redundant_rows(&mut self) {
        self.redundant_rows_.clear();
    }

    pub fn get_redundant_rows(&self) -> &HighsHashTable<HighsInt> {
        &self.redundant_rows_
    }

    pub fn get_redundant_row_value(&self, row: HighsInt) -> f64 {
        let m = self.mipsolver();
        if m.row_lower(row) != -kHighsInf {
            debug_assert!(m.row_upper(row) == kHighsInf);
            f64::from(self.activitymin_[row as usize] - m.row_lower(row))
        } else {
            debug_assert!(m.row_upper(row) != kHighsInf);
            f64::from(self.activitymax_[row as usize] - m.row_upper(row))
        }
    }

    pub fn set_record_redundant_rows(&mut self, val: bool) {
        self.record_redundant_rows_ = val;
    }

    pub fn is_redundant_row(&self, row: HighsInt) -> bool {
        self.is_row_lower_redundant(row) && self.is_row_upper_redundant(row)
    }

    pub fn get_dual_fix_probing_propagation(&mut self) -> &mut DualFixProbingPropagation {
        &mut self.dual_fix_probing_propagation
    }

    pub fn set_dual_fix_probing_active(&mut self, val: bool) {
        self.dual_fix_probing_active_ = val;
    }

    pub fn get_dual_fix_probing_active(&self) -> bool {
        self.dual_fix_probing_active_
    }

    // private in the C++

    /// The propagation objects write the domain through their own pointers, so
    /// the body works through a raw pointer (see `update_activity_raw`).
    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        let this: *mut HighsDomain = self;
        // SAFETY: `this` is the domain borrowed here.
        unsafe { Self::update_activity_raw(this, col, oldbound, newbound, true) }
    }

    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        let this: *mut HighsDomain = self;
        // SAFETY: `this` is the domain borrowed here.
        unsafe { Self::update_activity_raw(this, col, oldbound, newbound, false) }
    }

    pub fn update_threshold_lb_change(&self, col: HighsInt, newbound: f64, val: f64, threshold: &mut f64) {
        let c = col as usize;
        if newbound != self.col_upper_[c] {
            let threshold_new = val.abs() * bound_range(self.col_upper_[c], newbound, self.feastol(), self.variable_type(col));
            // the new threshold is now the maximum of the new threshold and the
            // current one
            *threshold = dmax3(*threshold, threshold_new, self.feastol());
        }
    }

    pub fn update_threshold_ub_change(&self, col: HighsInt, newbound: f64, val: f64, threshold: &mut f64) {
        let c = col as usize;
        if newbound != self.col_lower_[c] {
            let threshold_new = val.abs() * bound_range(newbound, self.col_lower_[c], self.feastol(), self.variable_type(col));
            *threshold = dmax3(*threshold, threshold_new, self.feastol());
        }
    }

    pub fn recompute_capacity_threshold(&mut self, row: HighsInt) {
        let md = self.md();
        let start = md.ar_start_[row as usize];
        let end = md.ar_start_[row as usize + 1];
        let r = row as usize;
        self.capacity_threshold_[r] = -self.feastol();
        for i in start..end {
            let col = md.ar_index_[i as usize];
            let c = col as usize;
            if self.col_upper_[c] == self.col_lower_[c] {
                continue;
            }
            let threshold = md.ar_value_[i as usize].abs() * bound_range(self.col_upper_[c], self.col_lower_[c], self.feastol(), self.variable_type(col));
            self.capacity_threshold_[r] = dmax3(self.capacity_threshold_[r], threshold, self.feastol());
        }
    }

    pub fn update_redundant_rows(&mut self, row: HighsInt) {
        if !self.is_redundant_row(row) {
            // row that was found to be redundant should not be non-redundant
            debug_assert!(self.redundant_rows_.find(&row).is_none());
            return;
        }
        // row is redundant
        self.redundant_rows_.insert_key(row);
    }

    pub fn do_change_bound(&mut self, boundchg: &HighsDomainChange) -> f64 {
        let c = boundchg.column as usize;
        let oldbound;
        if boundchg.boundtype == HighsBoundType::kLower {
            oldbound = self.col_lower_[c];
            self.col_lower_[c] = boundchg.boundval;
            if oldbound != boundchg.boundval {
                if !self.infeasible_ {
                    self.update_activity_lb_change(boundchg.column, oldbound, boundchg.boundval);
                }
                if !self.is_changed_col(boundchg.column) {
                    self.changedcolsflags_[c] = 1;
                    self.changedcols_.push(boundchg.column);
                }
            }
        } else {
            oldbound = self.col_upper_[c];
            self.col_upper_[c] = boundchg.boundval;
            if oldbound != boundchg.boundval {
                if !self.infeasible_ {
                    self.update_activity_ub_change(boundchg.column, oldbound, boundchg.boundval);
                }
                if !self.is_changed_col(boundchg.column) {
                    self.changedcolsflags_[c] = 1;
                    self.changedcols_.push(boundchg.column);
                }
            }
        }
        oldbound
    }

    /// `mipsolver->mipdata_`, with a lifetime that is not tied to the domain:
    /// the data is a separate object that outlives it.
    #[inline]
    fn md<'a>(&self) -> &'a HighsMipSolverData {
        // SAFETY: see the field `mipsolver`; `mipdata_` is set while a domain lives.
        unsafe { &*(*self.mipsolver).mipdata_ }
    }

    /// `updateActivityLbChange` (`lower`) and `updateActivityUbChange`. The
    /// reference `d` is local, not an argument, so the compiler reloads the
    /// domain's fields after the calls into the propagation objects, which change
    /// `infeasible_` through their own pointer to the domain, as in the C++.
    unsafe fn update_activity_raw(this: *mut HighsDomain, col: HighsInt, mut oldbound: f64, mut newbound: f64, lower: bool) {
        let d = unsafe { &mut *this };
        // SAFETY: the model outlives the domain.
        let mip: &HighsLp = unsafe { &*(*d.mipsolver).model_ };
        let start = mip.a_matrix_.start_[col as usize];
        let mut end = mip.a_matrix_.start_[col as usize + 1];

        debug_assert!(!d.infeasible_);

        if d.obj_prop_.is_active() {
            if lower {
                d.obj_prop_.update_activity_lb_change(col, oldbound, newbound);
            } else {
                d.obj_prop_.update_activity_ub_change(col, oldbound, newbound);
            }
            if d.infeasible_ {
                return;
            }
        }

        let track_redundancy = (if lower { newbound > oldbound } else { newbound < oldbound }) && d.get_dual_fix_probing_active();
        // the infinite bound of the moving side
        let inf = if lower { -kHighsInf } else { kHighsInf };

        let mut i = start;
        while i != end {
            let iu = i as usize;
            let row = mip.a_matrix_.index_[iu];
            let r = row as usize;
            let val = mip.a_matrix_.value_[iu];
            // a lower bound moves the min activity of a positive entry, an upper
            // bound the max activity
            let moves_min = (val > 0.0) == lower;
            if moves_min {
                let deltamin = compute_delta(val, oldbound, newbound, inf, &mut d.activitymininf_[r]);
                d.activitymin_[r] += deltamin;

                if d.record_redundant_rows_
                    && !d.dual_fix_probing_propagation.is_zero_cost_fixing_active()
                    && mip.row_lower_[r] != -kHighsInf
                    && mip.row_upper_[r] == kHighsInf
                {
                    d.update_redundant_rows(row);
                }
                if track_redundancy {
                    d.dual_fix_probing_propagation.update_lhs_redundant(row);
                }

                if deltamin <= 0.0 {
                    let mut t = d.capacity_threshold_[r];
                    if lower {
                        d.update_threshold_lb_change(col, newbound, val, &mut t);
                    } else {
                        d.update_threshold_ub_change(col, newbound, val, &mut t);
                    }
                    d.capacity_threshold_[r] = t;
                    i += 1;
                    continue;
                }

                if d.is_row_upper_infeasible(row) {
                    d.md().debug_solution.node_pruned(d, kHighsInf);
                    d.infeasible_ = true;
                    d.infeasible_pos = d.domchgstack_.len() as HighsInt;
                    d.infeasible_reason = Reason::model_row_upper(row);
                    end = i + 1;
                    break;
                }

                if d.activitymininf_[r] <= 1 && d.propagateflags_[r] == 0 && mip.row_upper_[r] != kHighsInf {
                    d.mark_propagate(row);
                }
            } else {
                let deltamax = compute_delta(val, oldbound, newbound, inf, &mut d.activitymaxinf_[r]);
                d.activitymax_[r] += deltamax;

                if d.record_redundant_rows_
                    && !d.dual_fix_probing_propagation.is_zero_cost_fixing_active()
                    && mip.row_lower_[r] == -kHighsInf
                    && mip.row_upper_[r] != kHighsInf
                {
                    d.update_redundant_rows(row);
                }
                if track_redundancy {
                    d.dual_fix_probing_propagation.update_rhs_redundant(row);
                }

                if deltamax >= 0.0 {
                    let mut t = d.capacity_threshold_[r];
                    if lower {
                        d.update_threshold_lb_change(col, newbound, val, &mut t);
                    } else {
                        d.update_threshold_ub_change(col, newbound, val, &mut t);
                    }
                    d.capacity_threshold_[r] = t;
                    i += 1;
                    continue;
                }

                if d.is_row_lower_infeasible(row) {
                    d.md().debug_solution.node_pruned(d, kHighsInf);
                    d.infeasible_ = true;
                    d.infeasible_pos = d.domchgstack_.len() as HighsInt;
                    d.infeasible_reason = Reason::model_row_lower(row);
                    end = i + 1;
                    break;
                }

                if d.activitymaxinf_[r] <= 1 && d.propagateflags_[r] == 0 && mip.row_lower_[r] != -kHighsInf {
                    d.mark_propagate(row);
                }
            }
            i += 1;
        }

        if d.infeasible_ {
            debug_assert!(d.infeasible_reason.type_ == Reason::kModelRowLower || d.infeasible_reason.type_ == Reason::kModelRowUpper);
            debug_assert!(d.infeasible_reason.index == mip.a_matrix_.index_[end as usize - 1]);
        } else {
            // If cutpoolpropagation[i] returns infeasible, we still need to update
            // the domain threshold values using cutpoolpropagation[j], j > i, and
            // reverse the activity changes made by cutpoolpropagation[j] j < i.
            let mut infeascutpool: HighsInt = -1;
            let ncutpoolprop = d.cutpoolpropagation.len() as HighsInt;
            for k in 0..ncutpoolprop {
                let p: *mut CutpoolPropagation = &mut *d.cutpoolpropagation[k as usize];
                let infeasdomain = d.infeasible_;
                // SAFETY: the box is owned by the domain and stays in place.
                let p = unsafe { &mut *p };
                if !infeasdomain {
                    if lower {
                        p.update_activity_lb_change(col, oldbound, newbound, true, true, infeasdomain);
                    } else {
                        p.update_activity_ub_change(col, oldbound, newbound, true, true, infeasdomain);
                    }
                    if d.infeasible_ {
                        infeascutpool = k;
                    }
                } else if lower {
                    p.update_activity_lb_change(col, oldbound, newbound, true, false, infeasdomain);
                } else {
                    p.update_activity_ub_change(col, oldbound, newbound, true, false, infeasdomain);
                }
            }
            for k in 0..infeascutpool {
                let p: *mut CutpoolPropagation = &mut *d.cutpoolpropagation[k as usize];
                let infeasdomain = d.infeasible_;
                let p = unsafe { &mut *p };
                if lower {
                    p.update_activity_lb_change(col, oldbound, newbound, false, true, infeasdomain);
                } else {
                    p.update_activity_ub_change(col, oldbound, newbound, false, true, infeasdomain);
                }
            }
        }

        if d.infeasible_ {
            std::mem::swap(&mut oldbound, &mut newbound);
            for i in start..end {
                let iu = i as usize;
                let r = mip.a_matrix_.index_[iu] as usize;
                let val = mip.a_matrix_.value_[iu];
                if (val > 0.0) == lower {
                    d.activitymin_[r] += compute_delta(val, oldbound, newbound, inf, &mut d.activitymininf_[r]);
                } else {
                    d.activitymax_[r] += compute_delta(val, oldbound, newbound, inf, &mut d.activitymaxinf_[r]);
                }
            }
            if d.obj_prop_.is_active() {
                if lower {
                    d.obj_prop_.update_activity_lb_change(col, oldbound, newbound);
                } else {
                    d.obj_prop_.update_activity_ub_change(col, oldbound, newbound);
                }
            }
        } else {
            for k in 0..d.conflict_pool_propagation.len() {
                let p: *mut ConflictPoolPropagation = &mut *d.conflict_pool_propagation[k];
                let p = unsafe { &mut *p };
                if lower {
                    p.update_activity_lb_change(col, oldbound, newbound);
                } else {
                    p.update_activity_ub_change(col, oldbound, newbound);
                }
            }
        }
    }

    /// The part both `setDomainChangeStack` start with: forget the positions of
    /// the stack's changes and clear it.
    fn reset_stack_positions(&mut self) {
        for domchg in &self.domchgstack_ {
            if domchg.boundtype == HighsBoundType::kLower {
                self.col_lower_pos_[domchg.column as usize] = -1;
            } else {
                self.col_upper_pos_[domchg.column as usize] = -1;
            }
        }
        self.prevboundval_.clear();
        self.domchgstack_.clear();
        self.domchgreason_.clear();
        self.branch_pos_.clear();
    }

    fn have_propagation_rows(&self) -> bool {
        if !self.propagateinds_.is_empty() {
            return true;
        }
        if self.obj_prop_.is_active() && self.obj_prop_.should_be_propagated() {
            return true;
        }
        for cutpoolprop in &self.cutpoolpropagation {
            if !cutpoolprop.propagatecutinds_.is_empty() {
                return true;
            }
        }
        for conflictprop in &self.conflict_pool_propagation {
            if !conflictprop.propagate_conflict_inds_.is_empty() {
                return true;
            }
        }
        if !self.infeasible_ && self.dual_fix_probing_propagation.is_active() {
            return true;
        }
        false
    }

    /// The body of `propagate`. As in `update_activity_raw`, the reference `d` is
    /// local, because the propagation objects write the domain through their own
    /// pointers.
    unsafe fn propagate_raw(this: *mut HighsDomain) -> bool {
        let d = unsafe { &mut *this };
        let mut propagateinds: Vec<HighsInt> = Vec::new();

        if !d.have_propagation_rows() {
            return false;
        }

        let md = d.md();
        let mut changedboundsize = 2 * md.ar_value_.len();
        for cutpoolprop in &d.cutpoolpropagation {
            changedboundsize = changedboundsize.max(cutpoolprop.cp().get_matrix().nonzero_capacity());
        }
        let mut changedbounds = vec![HighsDomainChange::default(); changedboundsize];

        while d.have_propagation_rows() {
            if d.obj_prop_.is_active() {
                let op: *mut ObjectivePropagation = &mut d.obj_prop_;
                // SAFETY: a field of the domain, which stays in place.
                unsafe { (*op).propagate() };
            }

            let num_conflict_pools = d.conflict_pool_propagation.len();
            for conflict_pool in 0..num_conflict_pools {
                let cp: *mut ConflictPoolPropagation = &mut *d.conflict_pool_propagation[conflict_pool];
                // SAFETY: the box is owned by the domain and stays in place.
                let conflictprop = unsafe { &mut *cp };
                while !conflictprop.propagate_conflict_inds_.is_empty() {
                    std::mem::swap(&mut propagateinds, &mut conflictprop.propagate_conflict_inds_);
                    for &conflict in &propagateinds {
                        conflictprop.propagate_conflict(conflict);
                    }
                    propagateinds.clear();
                }
            }

            if !d.propagateinds_.is_empty() {
                std::mem::swap(&mut propagateinds, &mut d.propagateinds_);

                let numproprows = propagateinds.len();
                for &row in &propagateinds {
                    d.propagateflags_[row as usize] = 0;
                }

                if !d.infeasible_ {
                    d.prop_row_num_changed_bounds_.clear();
                    d.prop_row_num_changed_bounds_.resize(numproprows, (0, 0));

                    for k in 0..numproprows {
                        let i = propagateinds[k];
                        let iu = i as usize;
                        let start = md.ar_start_[iu] as usize;
                        let end = md.ar_start_[iu + 1] as usize;
                        let rindex = &md.ar_index_[start..end];
                        let rvalue = &md.ar_value_[start..end];
                        let mut recompute_cap_threshold = false;

                        if !d.is_row_upper_redundant(i) {
                            d.activitymin_[iu].renormalize();
                            let act = d.activitymin_[iu];
                            let n = d.propagate_row_upper(
                                rindex,
                                rvalue,
                                d.mipsolver().row_upper(i),
                                &act,
                                d.activitymininf_[iu],
                                &mut changedbounds[2 * start..],
                            );
                            d.prop_row_num_changed_bounds_[k].0 = n;
                            recompute_cap_threshold = true;
                        }

                        if !d.is_row_lower_redundant(i) {
                            d.activitymax_[iu].renormalize();
                            let act = d.activitymax_[iu];
                            let off = 2 * start + d.prop_row_num_changed_bounds_[k].0 as usize;
                            let n = d.propagate_row_lower(
                                rindex,
                                rvalue,
                                d.mipsolver().row_lower(i),
                                &act,
                                d.activitymaxinf_[iu],
                                &mut changedbounds[off..],
                            );
                            d.prop_row_num_changed_bounds_[k].1 = n;
                            recompute_cap_threshold = true;
                        }

                        if recompute_cap_threshold {
                            d.recompute_capacity_threshold(i);
                        }
                    }

                    for k in 0..numproprows {
                        let i = propagateinds[k];
                        let (first, second) = d.prop_row_num_changed_bounds_[k];

                        if first != 0 {
                            let start = 2 * md.ar_start_[i as usize];
                            let end = start + first;
                            let mut j = start;
                            while j != end && !d.infeasible_ {
                                d.change_bound(changedbounds[j as usize], Reason::model_row_upper(i));
                                j += 1;
                            }
                            if d.infeasible_ {
                                break;
                            }
                        }
                        if second != 0 {
                            let start = 2 * md.ar_start_[i as usize] + first;
                            let end = start + second;
                            let mut j = start;
                            while j != end && !d.infeasible_ {
                                d.change_bound(changedbounds[j as usize], Reason::model_row_lower(i));
                                j += 1;
                            }
                            if d.infeasible_ {
                                break;
                            }
                        }
                    }
                }

                propagateinds.clear();
            }

            let numpools = d.cutpoolpropagation.len();
            for cutpool in 0..numpools {
                let pp: *mut CutpoolPropagation = &mut *d.cutpoolpropagation[cutpool];
                // SAFETY: the box is owned by the domain and stays in place.
                let cutpoolprop = unsafe { &mut *pp };
                if cutpoolprop.propagatecutinds_.is_empty() {
                    continue;
                }
                std::mem::swap(&mut propagateinds, &mut cutpoolprop.propagatecutinds_);

                let numproprows = propagateinds.len();
                for &cut in &propagateinds {
                    cutpoolprop.propagatecutflags_[cut as usize] &= 2;
                }

                if !d.infeasible_ {
                    d.prop_row_num_changed_bounds_.clear();
                    d.prop_row_num_changed_bounds_.resize(numproprows, (0, 0));

                    let pool = cutpoolprop.cp();
                    for k in 0..numproprows {
                        let i = propagateinds[k];
                        let iu = i as usize;
                        // first check if cut is marked as deleted
                        if cutpoolprop.propagatecutflags_[iu] & 2 != 0 {
                            continue;
                        }
                        let (rindex, rvalue) = pool.get_cut(i);
                        cutpoolprop.activitycuts_[iu].renormalize();
                        let act = cutpoolprop.activitycuts_[iu];
                        let off = pool.get_matrix().get_row_start(i) as usize;
                        let n = d.propagate_row_upper(
                            rindex,
                            rvalue,
                            pool.get_rhs()[iu],
                            &act,
                            cutpoolprop.activitycutsinf_[iu],
                            &mut changedbounds[off..],
                        );
                        d.prop_row_num_changed_bounds_[k].0 = n;
                        cutpoolprop.recompute_capacity_threshold(i);
                    }

                    for k in 0..numproprows {
                        let i = propagateinds[k];
                        let first = d.prop_row_num_changed_bounds_[k].0;
                        if first != 0 {
                            pool.reset_age(i, d.md().parallel_lock_active());
                            let start = pool.get_matrix().get_row_start(i);
                            let end = start + first;
                            let mut j = start;
                            while j != end && !d.infeasible_ {
                                d.change_bound(changedbounds[j as usize], Reason::cut(cutpool as HighsInt, i));
                                j += 1;
                            }
                        }
                        if d.infeasible_ {
                            break;
                        }
                    }
                }

                propagateinds.clear();
            }

            if !d.infeasible_ && d.dual_fix_probing_propagation.is_active() {
                let dp: *mut DualFixProbingPropagation = &mut d.dual_fix_probing_propagation;
                // SAFETY: a field of the domain, which stays in place.
                unsafe { (*dp).propagate() };
            }
            if !d.infeasible_ && d.dual_fix_probing_propagation.is_enabled() && !d.have_propagation_rows() {
                let dp: *mut DualFixProbingPropagation = &mut d.dual_fix_probing_propagation;
                unsafe { (*dp).propagate_zero_costs() };
            }
        }

        true
    }

    /// The part both copies share: the propagation objects of `other`, copied
    /// and pointed at `p` (this domain).
    fn copy_propagations_from(&mut self, other: &HighsDomain, p: *mut HighsDomain) {
        for cp in &other.cutpoolpropagation {
            self.cutpoolpropagation.push(CutpoolPropagation::clone_for(cp, p));
        }
        for cp in &other.conflict_pool_propagation {
            self.conflict_pool_propagation.push(ConflictPoolPropagation::clone_for(cp, p));
        }
        if !self.obj_prop_.domain.is_null() {
            self.obj_prop_.domain = p;
        }
        self.dual_fix_probing_propagation.domain = p;
        self.dual_fix_probing_propagation.mipsolver = self.mipsolver;
    }
}

impl CutpoolPropagation {
    /// `CutpoolPropagation(cutpoolindex, domain, cutpool)`: boxed and
    /// registered with the cut pool.
    pub fn new(cutpoolindex: HighsInt, domain: *mut HighsDomain, cutpool: &mut HighsCutPool) -> Box<Self> {
        let mut p = Box::new(CutpoolPropagation {
            cutpoolindex,
            domain,
            cutpool,
            activitycuts_: Vec::new(),
            activitycutsinf_: Vec::new(),
            propagatecutflags_: Vec::new(),
            propagatecutinds_: Vec::new(),
            capacity_threshold_: Vec::new(),
        });
        let ptr: *mut CutpoolPropagation = &mut *p;
        cutpool.add_propagation_domain(ptr);
        p
    }
    /// The copy constructor: boxed, pointing at `domain`, registered unless the
    /// parallel lock is active and the pool is the global one.
    pub fn clone_for(other: &CutpoolPropagation, domain: *mut HighsDomain) -> Box<Self> {
        let mut p = Box::new(CutpoolPropagation {
            cutpoolindex: other.cutpoolindex,
            domain,
            cutpool: other.cutpool,
            activitycuts_: other.activitycuts_.clone(),
            activitycutsinf_: other.activitycutsinf_.clone(),
            propagatecutflags_: other.propagatecutflags_.clone(),
            propagatecutinds_: other.propagatecutinds_.clone(),
            capacity_threshold_: other.capacity_threshold_.clone(),
        });
        let mipdata = p.dom().md();
        let global: *const HighsCutPool = mipdata.get_cut_pool();
        if !mipdata.parallel_lock_active() || p.cutpool as *const HighsCutPool != global {
            let ptr: *mut CutpoolPropagation = &mut *p;
            p.cp().add_propagation_domain(ptr);
        }
        p
    }
    pub fn recompute_capacity_threshold(&mut self, cut: HighsInt) {
        let m = self.cp().get_matrix();
        let start = m.get_row_start(cut);
        let end = m.get_row_end(cut);
        let arindex = m.get_ar_index();
        let arvalue = m.get_ar_value();
        let dom = self.dom();
        let c = cut as usize;
        self.capacity_threshold_[c] = -dom.feastol();
        for i in start..end {
            let col = arindex[i as usize];
            let cu = col as usize;
            if dom.col_upper_[cu] == dom.col_lower_[cu] {
                continue;
            }
            let threshold = arvalue[i as usize].abs() * bound_range(dom.col_upper_[cu], dom.col_lower_[cu], dom.feastol(), dom.variable_type(col));
            self.capacity_threshold_[c] = dmax3(self.capacity_threshold_[c], threshold, dom.feastol());
        }
    }
    pub fn cut_added(&mut self, cut: HighsInt, propagate: bool) {
        let dom = self.dom();
        if !propagate && !std::ptr::eq(self.domain as *const HighsDomain, dom.md().get_domain()) {
            return;
        }
        let m = self.cp().get_matrix();
        let start = m.get_row_start(cut);
        let end = m.get_row_end(cut);

        if self.activitycuts_.len() as HighsInt <= cut {
            let n = cut as usize + 1;
            self.activitycuts_.resize(n, HighsCDouble::default());
            self.activitycutsinf_.resize(n, 0);
            self.propagatecutflags_.resize(n, 2);
            self.capacity_threshold_.resize(n, 0.0);
        }

        let c = cut as usize;
        self.propagatecutflags_[c] &= !2u8;
        let (mut ninf, mut act) = (0, HighsCDouble::default());
        dom.compute_min_activity(start, end, m.get_ar_index(), m.get_ar_value(), &mut ninf, &mut act);
        self.activitycutsinf_[c] = ninf;
        self.activitycuts_[c] = act;

        if propagate {
            self.recompute_capacity_threshold(cut);
            self.mark_propagate_cut(cut);
        }
    }
    pub fn cut_deleted(&mut self, cut: HighsInt, deletedOnlyForPropagation: bool) {
        let dom = self.dom();
        if deletedOnlyForPropagation && std::ptr::eq(self.domain as *const HighsDomain, dom.md().get_domain()) {
            debug_assert!(dom.branch_pos_.is_empty());
            return;
        }
        if (cut as usize) < self.propagatecutflags_.len() {
            self.propagatecutflags_[cut as usize] |= 2;
        }
    }
    pub fn mark_propagate_cut(&mut self, cut: HighsInt) {
        let c = cut as usize;
        if self.propagatecutflags_[c] == 0
            && (self.activitycutsinf_[c] == 1 || self.cp().get_rhs()[c] - self.activitycuts_[c] <= self.capacity_threshold_[c])
        {
            self.propagatecutinds_.push(cut);
            self.propagatecutflags_[c] |= 1;
        }
    }
    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64, threshold: bool, activity: bool, infeasdomain: bool) {
        self.update_activity(col, oldbound, newbound, threshold, activity, infeasdomain, true)
    }
    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64, threshold: bool, activity: bool, infeasdomain: bool) {
        self.update_activity(col, oldbound, newbound, threshold, activity, infeasdomain, false)
    }

    #[inline]
    fn dom<'a>(&self) -> &'a HighsDomain {
        // SAFETY: see the field; the domain is a separate object.
        unsafe { &*self.domain }
    }

    #[inline]
    fn cp<'a>(&self) -> &'a mut HighsCutPool {
        // SAFETY: see the field; the pool is a separate object.
        unsafe { &mut *self.cutpool }
    }

    /// The part of `updateActivity*Change` that marks the domain infeasible.
    fn set_infeasible(&self, row: HighsInt) {
        // SAFETY: see the field `domain`.
        let d = unsafe { &mut *self.domain };
        d.md().debug_solution.node_pruned(d, kHighsInf);
        d.infeasible_ = true;
        d.infeasible_pos = d.domchgstack_.len() as HighsInt;
        d.infeasible_reason = Reason::cut(self.cutpoolindex, row);
    }

    /// `updateActivityLbChange` (`lower`) and `updateActivityUbChange`. A lower
    /// bound moves the activity of the positive entries and the threshold of
    /// the negative ones; an upper bound the other way round.
    fn update_activity(&mut self, col: HighsInt, mut oldbound: f64, mut newbound: f64, threshold: bool, activity: bool, infeasdomain: bool, lower: bool) {
        if !infeasdomain {
            debug_assert!(!self.dom().infeasible_);
        }
        let m = self.cp().get_matrix();
        let c = col as usize;
        // (head, next) of the entries whose threshold moves and of those whose
        // activity moves
        let (thr_head, thr_next, act_head, act_next) = if lower {
            (m.ahead_neg_[c], &m.anext_neg_, m.ahead_pos_[c], &m.anext_pos_)
        } else {
            (m.ahead_pos_[c], &m.anext_pos_, m.ahead_neg_[c], &m.anext_neg_)
        };
        let inf = if lower { -kHighsInf } else { kHighsInf };

        if threshold && (if lower { newbound < oldbound } else { newbound > oldbound }) {
            let dom = self.dom();
            let mut iter = thr_head;
            while iter != -1 {
                let iu = iter as usize;
                let row = m.ar_rowindex_[iu] as usize;
                let val = m.ar_value_[iu];
                if lower {
                    dom.update_threshold_lb_change(col, newbound, val, &mut self.capacity_threshold_[row]);
                } else {
                    dom.update_threshold_ub_change(col, newbound, val, &mut self.capacity_threshold_[row]);
                }
                iter = thr_next[iu];
            }
        }

        if !activity {
            return;
        }

        if !infeasdomain {
            let mut iter = act_head;
            while iter != -1 {
                let iu = iter as usize;
                let row = m.ar_rowindex_[iu];
                let r = row as usize;
                let val = m.ar_value_[iu];
                debug_assert!((val > 0.0) == lower);
                let deltamin = compute_delta(val, oldbound, newbound, inf, &mut self.activitycutsinf_[r]);
                self.activitycuts_[r] += deltamin;

                if deltamin <= 0.0 {
                    let dom = self.dom();
                    if lower {
                        dom.update_threshold_lb_change(col, newbound, val, &mut self.capacity_threshold_[r]);
                    } else {
                        dom.update_threshold_ub_change(col, newbound, val, &mut self.capacity_threshold_[r]);
                    }
                    iter = act_next[iu];
                    continue;
                }

                if self.activitycutsinf_[r] == 0 && self.activitycuts_[r] - self.cp().get_rhs()[r] > self.dom().feastol() {
                    self.set_infeasible(row);
                    break;
                }

                self.mark_propagate_cut(row);
                iter = act_next[iu];
            }
        }

        if self.dom().infeasible_ {
            debug_assert!(self.dom().infeasible_reason.index >= 0);
            std::mem::swap(&mut oldbound, &mut newbound);
            let mut iter = act_head;
            while iter != -1 {
                let iu = iter as usize;
                let row = m.ar_rowindex_[iu];
                let r = row as usize;
                let val = m.ar_value_[iu];
                self.activitycuts_[r] += compute_delta(val, oldbound, newbound, inf, &mut self.activitycutsinf_[r]);
                let reason = self.dom().infeasible_reason;
                if reason.index == row && reason.type_ == self.cutpoolindex {
                    break;
                }
                iter = act_next[iu];
            }
        }
    }
}

impl Drop for CutpoolPropagation {
    /// `~CutpoolPropagation`: unregister from the cut pool.
    fn drop(&mut self) {
        if !self.cutpool.is_null() {
            // SAFETY: the cut pool outlives the propagation objects of its
            // domains (see the field).
            unsafe { (*self.cutpool).remove_propagation_domain(self as *mut CutpoolPropagation) };
        }
    }
}

impl ConflictPoolPropagation {
    #[inline]
    fn dom(&self) -> &HighsDomain {
        // SAFETY: see the field.
        unsafe { &*self.domain }
    }
    #[inline]
    fn dom_mut<'a>(&self) -> &'a mut HighsDomain {
        // SAFETY: see the field; the domain owns this object, as in the C++
        // where it is reached through the `domain` pointer.
        unsafe { &mut *self.domain }
    }
    #[inline]
    fn pool<'a>(&self) -> &'a mut HighsConflictPool {
        // SAFETY: see the field; the pool is a separate object, so its borrow
        // is not tied to this one.
        unsafe { &mut *self.conflictpool_ }
    }

    /// `ConflictPoolPropagation(conflictpoolindex, domain, conflictpool)`:
    /// boxed and registered with the pool.
    pub fn new(conflictpoolindex: HighsInt, domain: *mut HighsDomain, conflictpool: &mut HighsConflictPool) -> Box<Self> {
        // SAFETY: the domain that is adding this object.
        let ncol = unsafe { (*domain).mipsolver().num_col() } as usize;
        let mut p = Box::new(ConflictPoolPropagation {
            conflictpoolindex,
            domain,
            conflictpool_: conflictpool,
            col_lower_watched_: vec![-1; ncol],
            col_upper_watched_: vec![-1; ncol],
            conflict_flag_: Vec::new(),
            propagate_conflict_inds_: Vec::new(),
            watched_literals_: Vec::new(),
        });
        let ptr: *mut ConflictPoolPropagation = &mut *p;
        conflictpool.add_propagation_domain(ptr);
        p
    }

    /// The copy constructor: boxed, pointing at `domain`, registered unless
    /// the parallel lock is active and the pool is the global one.
    pub fn clone_for(other: &ConflictPoolPropagation, domain: *mut HighsDomain) -> Box<Self> {
        let mut p = Box::new(ConflictPoolPropagation {
            conflictpoolindex: other.conflictpoolindex,
            domain,
            conflictpool_: other.conflictpool_,
            col_lower_watched_: other.col_lower_watched_.clone(),
            col_upper_watched_: other.col_upper_watched_.clone(),
            conflict_flag_: other.conflict_flag_.clone(),
            propagate_conflict_inds_: other.propagate_conflict_inds_.clone(),
            watched_literals_: other.watched_literals_.clone(),
        });
        let mipdata = p.dom().mipdata();
        let global: *const HighsConflictPool = mipdata.get_conflict_pool();
        if !mipdata.parallel_lock_active() || p.conflictpool_ as *const HighsConflictPool != global {
            let ptr: *mut ConflictPoolPropagation = &mut *p;
            p.pool().add_propagation_domain(ptr);
        }
        p
    }

    fn watched_head(&mut self, link_pos: HighsInt) -> &mut HighsInt {
        let d = self.watched_literals_[link_pos as usize].domchg;
        if d.boundtype == HighsBoundType::kLower {
            &mut self.col_lower_watched_[d.column as usize]
        } else {
            &mut self.col_upper_watched_[d.column as usize]
        }
    }

    pub fn link_watched_literal(&mut self, link_pos: HighsInt) {
        debug_assert!(self.watched_literals_[link_pos as usize].domchg.column != -1);
        let head = *self.watched_head(link_pos);
        let lp = link_pos as usize;
        self.watched_literals_[lp].prev = -1;
        self.watched_literals_[lp].next = head;
        if head != -1 {
            self.watched_literals_[head as usize].prev = link_pos;
        }
        *self.watched_head(link_pos) = link_pos;
    }

    pub fn unlink_watched_literal(&mut self, link_pos: HighsInt) {
        let lp = link_pos as usize;
        if self.watched_literals_[lp].domchg.column == -1 {
            return;
        }
        // the C++ takes a reference to the head before clearing the column
        let d = self.watched_literals_[lp].domchg;
        self.watched_literals_[lp].domchg.column = -1;
        let prev = self.watched_literals_[lp].prev;
        let next = self.watched_literals_[lp].next;
        if prev != -1 {
            self.watched_literals_[prev as usize].next = next;
        } else if d.boundtype == HighsBoundType::kLower {
            self.col_lower_watched_[d.column as usize] = next;
        } else {
            self.col_upper_watched_[d.column as usize] = next;
        }
        if next != -1 {
            self.watched_literals_[next as usize].prev = prev;
        }
    }

    pub fn conflict_deleted(&mut self, conflict: HighsInt) {
        debug_assert!((conflict as usize) < self.conflict_flag_.len());
        self.conflict_flag_[conflict as usize] |= 8;
        self.unlink_watched_literal(2 * conflict);
        self.unlink_watched_literal(2 * conflict + 1);
    }

    fn entry_pos(&self, e: &HighsDomainChange) -> HighsInt {
        let d = self.dom();
        if e.boundtype == HighsBoundType::kLower {
            d.col_lower_pos_[e.column as usize]
        } else {
            d.col_upper_pos_[e.column as usize]
        }
    }

    pub fn conflict_added(&mut self, conflict: HighsInt) {
        let pool = self.pool();
        let (start, end) = pool.get_conflict_ranges()[conflict as usize];
        let conflict_entries: &Vec<HighsDomainChange> = pool.get_conflict_entry_vector();

        if self.conflict_flag_.len() as HighsInt <= conflict {
            self.watched_literals_.resize(2 * conflict as usize + 2, WatchedLiteral::default());
            self.conflict_flag_.resize(conflict as usize + 1, 0);
        }

        let mut num_watched: HighsInt = 0;
        for i in start..end {
            let e = conflict_entries[i as usize];
            if self.dom().is_active(&e) {
                continue;
            }
            let watch_pos = 2 * conflict + num_watched;
            self.watched_literals_[watch_pos as usize].domchg = e;
            self.link_watched_literal(watch_pos);
            num_watched += 1;
            if num_watched == 2 {
                break;
            }
        }
        match num_watched {
            0 => {
                let mut latest_active: [(HighsInt, HighsInt); 2] = [(0, 0); 2];
                let mut num_active: HighsInt = 0;
                for i in start..end {
                    let pos = self.entry_pos(&conflict_entries[i as usize]);
                    match num_active {
                        0 => {
                            latest_active[0] = (pos, i);
                            num_active = 1;
                        }
                        1 => {
                            latest_active[1] = (pos, i);
                            num_active = 2;
                            if latest_active[0].0 < latest_active[1].0 {
                                latest_active.swap(0, 1);
                            }
                        }
                        _ => {
                            if pos > latest_active[1].0 {
                                latest_active[1] = (pos, i);
                                if latest_active[0].0 < latest_active[1].0 {
                                    latest_active.swap(0, 1);
                                }
                            }
                        }
                    }
                }
                for i in 0..num_active {
                    let watch_pos = 2 * conflict + i;
                    self.watched_literals_[watch_pos as usize].domchg = conflict_entries[latest_active[i as usize].1 as usize];
                    self.link_watched_literal(watch_pos);
                }
            }
            1 => {
                let mut latest_active: HighsInt = -1;
                let mut latest_pos: HighsInt = -1;
                for i in start..end {
                    let e = &conflict_entries[i as usize];
                    // the inactive literal is already watched, so only consider
                    // the active ones
                    if !self.dom().is_active(e) {
                        continue;
                    }
                    let pos = self.entry_pos(e);
                    if pos > latest_pos {
                        latest_active = i;
                        latest_pos = pos;
                    }
                }
                if latest_active != -1 {
                    let watch_pos = 2 * conflict + 1;
                    self.watched_literals_[watch_pos as usize].domchg = conflict_entries[latest_active as usize];
                    self.link_watched_literal(watch_pos);
                }
            }
            _ => {}
        }

        let c = conflict as usize;
        self.conflict_flag_[c] = num_watched as u8 | (self.conflict_flag_[c] & 4);
        self.mark_propagate_conflict(conflict);
    }

    pub fn mark_propagate_conflict(&mut self, conflict: HighsInt) {
        let c = conflict as usize;
        if self.conflict_flag_[c] < 2 {
            self.propagate_conflict_inds_.push(conflict);
            self.conflict_flag_[c] |= 4;
        }
    }

    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        debug_assert!(!self.dom().infeasible_);
        let mut i = self.col_lower_watched_[col as usize];
        while i != -1 {
            let conflict = i >> 1;
            let domchg = self.watched_literals_[i as usize].domchg;
            // uint8_t in the C++: -1 wraps to 255
            let num_inactive_delta = ((domchg.boundval > newbound) as u8).wrapping_sub((domchg.boundval > oldbound) as u8);
            if num_inactive_delta != 0 {
                let c = conflict as usize;
                self.conflict_flag_[c] = self.conflict_flag_[c].wrapping_add(num_inactive_delta);
                self.mark_propagate_conflict(conflict);
            }
            i = self.watched_literals_[i as usize].next;
        }
    }

    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        debug_assert!(!self.dom().infeasible_);
        let mut i = self.col_upper_watched_[col as usize];
        while i != -1 {
            let conflict = i >> 1;
            let domchg = self.watched_literals_[i as usize].domchg;
            let num_inactive_delta = ((domchg.boundval < newbound) as u8).wrapping_sub((domchg.boundval < oldbound) as u8);
            if num_inactive_delta != 0 {
                let c = conflict as usize;
                self.conflict_flag_[c] = self.conflict_flag_[c].wrapping_add(num_inactive_delta);
                self.mark_propagate_conflict(conflict);
            }
            i = self.watched_literals_[i as usize].next;
        }
    }

    pub fn propagate_conflict(&mut self, conflict: HighsInt) {
        let c = conflict as usize;
        // remove propagate flag, but keep watched and deleted information
        self.conflict_flag_[c] &= 3 | 8;
        // if two inactive literals are watched or conflict has been deleted skip
        if self.conflict_flag_[c] >= 2 {
            return;
        }
        if self.dom().infeasible_ {
            return;
        }

        let pool = self.pool();
        let entries: &Vec<HighsDomainChange> = pool.get_conflict_entry_vector();
        let start = pool.get_conflict_ranges()[c].0;
        if start == -1 {
            self.unlink_watched_literal(2 * conflict);
            self.unlink_watched_literal(2 * conflict + 1);
            return;
        }
        let end = pool.get_conflict_ranges()[c].1;

        let mut inactive: [HighsInt; 2] = [0; 2];
        let mut num_inactive: u8 = 0;
        for i in start..end {
            if self.dom().is_active(&entries[i as usize]) {
                continue;
            }
            inactive[num_inactive as usize] = i;
            num_inactive += 1;
            if num_inactive == 2 {
                break;
            }
        }

        self.conflict_flag_[c] = num_inactive;

        match num_inactive {
            0 => {
                let dom = self.dom_mut();
                debug_assert!(!dom.infeasible_);
                dom.mipdata().debug_solution.node_pruned(dom, kHighsInf);
                dom.infeasible_ = true;
                dom.infeasible_reason = Reason::cut(dom.cutpoolpropagation.len() as HighsInt + self.conflictpoolindex, conflict);
                dom.infeasible_pos = dom.domchgstack_.len() as HighsInt;
                pool.reset_age(conflict);
            }
            1 => {
                let dom = self.dom_mut();
                let domchg = dom.flip(&entries[inactive[0] as usize]);
                if !dom.is_active(&domchg) {
                    let reason = Reason::cut(dom.cutpoolpropagation.len() as HighsInt + self.conflictpoolindex, conflict);
                    let flipped = dom.flip(&entries[inactive[0] as usize]);
                    dom.change_bound(flipped, reason);
                    pool.reset_age(conflict);
                }
            }
            _ => {
                let w0 = 2 * conflict;
                if self.watched_literals_[w0 as usize].domchg != entries[inactive[0] as usize] {
                    self.unlink_watched_literal(w0);
                    self.watched_literals_[w0 as usize].domchg = entries[inactive[0] as usize];
                    self.link_watched_literal(w0);
                }
                let w1 = 2 * conflict + 1;
                if self.watched_literals_[w1 as usize].domchg != entries[inactive[1] as usize] {
                    self.unlink_watched_literal(w1);
                    self.watched_literals_[w1 as usize].domchg = entries[inactive[1] as usize];
                    self.link_watched_literal(w1);
                }
            }
        }
    }
}

impl Drop for ConflictPoolPropagation {
    fn drop(&mut self) {
        if !self.conflictpool_.is_null() {
            // SAFETY: as for `CutpoolPropagation`.
            unsafe { (*self.conflictpool_).remove_propagation_domain(self as *mut ConflictPoolPropagation) };
        }
    }
}

impl ConflictSet {
    /// `ConflictSet(HighsDomain& localdom, const HighsDomain& globaldom)`.
    pub fn new(localdom: &mut HighsDomain, globaldom: &HighsDomain) -> Self {
        ConflictSet {
            localdom,
            globaldom,
            reason_side_frontier: Frontier::new(),
            reconvergence_frontier: Frontier::new(),
            resolve_queue: std::collections::BinaryHeap::new(),
            resolved_domain_changes: Vec::new(),
            resolve_buffer: Vec::new(),
        }
    }

    /// `conflictAnalysis(conflictPool, pseudocost)`.
    pub fn conflict_analysis(&mut self, conflictPool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) {
        let n = self.ld().domchgstack_.len();
        self.resolved_domain_changes.reserve(n);

        if !self.explain_infeasibility() {
            return;
        }
        if !self.score_resolved(pseudocost) {
            return;
        }

        let mut frontier = std::mem::take(&mut self.reason_side_frontier);
        for locdomchg in &self.resolved_domain_changes {
            Self::insert_into_frontier(&mut frontier, locdomchg);
        }
        self.reason_side_frontier = frontier;

        self.resolve_depths(conflictPool, pseudocost);
    }

    /// `conflictAnalysis(proofinds, proofvals, prooflen, proofrhs, conflictPool, pseudocost)`.
    pub fn conflict_analysis_proof(
        &mut self,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        pseudocost: &mut HighsPseudocost,
    ) {
        let n = self.ld().domchgstack_.len();
        self.resolved_domain_changes.reserve(n);

        let mut ninfmin: HighsInt = 0;
        let mut activitymin = HighsCDouble::default();
        self.gd().compute_min_activity(0, proofinds.len() as HighsInt, proofinds, proofvals, &mut ninfmin, &mut activitymin);
        if ninfmin != 0 {
            return;
        }

        if !self.explain_infeasibility_leq(proofinds, proofvals, proofrhs, f64::from(activitymin)) {
            return;
        }
        if !self.score_resolved(pseudocost) {
            return;
        }

        // `std::set::insert` of a range: the first entry of a position stays
        for ldc in &self.resolved_domain_changes {
            self.reason_side_frontier.entry(ldc.pos).or_insert(ldc.domchg);
        }

        self.resolve_depths(conflictPool, pseudocost);
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    fn ld<'a>(&self) -> &'a mut HighsDomain {
        // SAFETY: see the field.
        unsafe { &mut *self.localdom }
    }

    #[inline]
    fn gd<'a>(&self) -> &'a HighsDomain {
        // SAFETY: see the field.
        unsafe { &*self.globaldom }
    }

    /// The bound of the explained change, relaxed as `explainBoundChange*` do
    /// and multiplied by its coefficient.
    fn relax_b0(&self, domchg: &LocalDomChg, domchg_val: f64) -> f64 {
        let ld = self.ld();
        let mut b0 = domchg.domchg.boundval;
        if !ld.mipsolver().is_col_continuous(domchg.domchg.column) {
            // in case of an integral variable the bound was rounded and can be
            // relaxed by 1-feastol. We use 1 - 10 * feastol for numerical safety.
            if domchg.domchg.boundtype == HighsBoundType::kLower {
                b0 -= 1.0 - 10.0 * ld.feastol();
            } else {
                b0 += 1.0 - 10.0 * ld.feastol();
            }
        } else {
            // for a continuous variable we relax the bound by epsilon to
            // accommodate for tiny rounding errors
            if domchg.domchg.boundtype == HighsBoundType::kLower {
                b0 -= ld.epsilon();
            } else {
                b0 += ld.epsilon();
            }
        }
        b0 * domchg_val
    }

    pub fn explain_bound_change_geq(
        &mut self,
        current_frontier: &Frontier,
        domchg: &LocalDomChg,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
        maxAct: f64,
    ) -> bool {
        if maxAct == kHighsInf || maxAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        let mut domchg_val = 0.0;
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = &ld.md().nodequeue;
        let mut m = HighsCDouble::from(maxAct);
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            if col == domchg.domchg.column {
                domchg_val = vals[i];
                continue;
            }
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let ub = ld.get_col_upper_pos(col, domchg.pos, &mut cand.bound_pos);
                if gd.col_upper_[cu] <= ub || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != gd.col_upper_[cu] {
                        m += vals[i] * (HighsCDouble::from(cand.base_bound) - gd.col_upper_[cu]);
                    }
                    if cand.base_bound <= ub {
                        continue;
                    }
                } else {
                    cand.base_bound = gd.col_upper_[cu];
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            } else {
                let lb = ld.get_col_lower_pos(col, domchg.pos, &mut cand.bound_pos);
                if gd.col_lower_[cu] >= lb || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != gd.col_lower_[cu] {
                        m += vals[i] * (HighsCDouble::from(cand.base_bound) - gd.col_lower_[cu]);
                    }
                    if cand.base_bound >= lb {
                        continue;
                    }
                } else {
                    cand.base_bound = gd.col_lower_[cu];
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            }
            self.resolve_buffer.push(cand);
        }

        if domchg_val == 0.0 {
            return false;
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        let b0 = self.relax_b0(domchg, domchg_val);
        // compute the lower bound of M that is necessary
        let m_upper = rhs - b0;

        // M is the current residual activity initially
        let c = domchg.domchg.column as usize;
        if domchg_val < 0.0 {
            m -= HighsCDouble::from(domchg_val) * gd.col_lower_[c];
        } else {
            m -= HighsCDouble::from(domchg_val) * gd.col_upper_[c];
        }

        self.resolve_linear_geq(m, m_upper, vals)
    }

    pub fn explain_bound_change_leq(
        &mut self,
        current_frontier: &Frontier,
        domchg: &LocalDomChg,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
        minAct: f64,
    ) -> bool {
        if minAct == -kHighsInf || minAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        let mut domchg_val = 0.0;
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = &ld.md().nodequeue;
        let mut m = HighsCDouble::from(minAct);
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            if col == domchg.domchg.column {
                domchg_val = vals[i];
                continue;
            }
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let lb = ld.get_col_lower_pos(col, domchg.pos, &mut cand.bound_pos);
                if gd.col_lower_[cu] >= lb || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != gd.col_lower_[cu] {
                        m += vals[i] * (HighsCDouble::from(cand.base_bound) - gd.col_lower_[cu]);
                    }
                    if cand.base_bound >= lb {
                        continue;
                    }
                } else {
                    cand.base_bound = gd.col_lower_[cu];
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            } else {
                let ub = ld.get_col_upper_pos(col, domchg.pos, &mut cand.bound_pos);
                if gd.col_upper_[cu] <= ub || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != gd.col_upper_[cu] {
                        m += vals[i] * (HighsCDouble::from(cand.base_bound) - gd.col_upper_[cu]);
                    }
                    if cand.base_bound <= ub {
                        continue;
                    }
                } else {
                    cand.base_bound = gd.col_upper_[cu];
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            }
            self.resolve_buffer.push(cand);
        }

        if domchg_val == 0.0 {
            return false;
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        let b0 = self.relax_b0(domchg, domchg_val);
        // compute the lower bound of M that is necessary
        let m_lower = rhs - b0;

        // M is the global residual activity initially
        let c = domchg.domchg.column as usize;
        if domchg_val < 0.0 {
            m -= HighsCDouble::from(domchg_val) * gd.col_upper_[c];
        } else {
            m -= HighsCDouble::from(domchg_val) * gd.col_lower_[c];
        }

        self.resolve_linear_leq(m, m_lower, vals)
    }

    pub fn resolve_linear_geq(&mut self, mut m: HighsCDouble, m_upper: f64, vals: &[f64]) -> bool {
        let ld = self.ld();
        self.resolved_domain_changes.clear();
        let mut covered = f64::from(m - m_upper);
        if covered > 0.0 {
            for reason_domchg in &self.resolve_buffer {
                let pos = reason_domchg.bound_pos;
                m += reason_domchg.delta;
                self.resolved_domain_changes.push(LocalDomChg { pos, domchg: ld.domchgstack_[pos as usize] });
                covered = f64::from(m - m_upper);
                if covered <= 0.0 {
                    break;
                }
            }

            if covered > 0.0 {
                return false;
            }

            if covered < -ld.feastol() {
                // there is room for relaxing bounds / dropping unneeded bound
                // changes from the explanation
                let mut k = self.resolved_domain_changes.len() as HighsInt - 1;
                while k >= 0 {
                    let ku = k as usize;
                    k -= 1;
                    let reason_domchg = self.resolve_buffer[ku];
                    let i = reason_domchg.value_pos as usize;
                    let col = self.resolved_domain_changes[ku].domchg.column;
                    if self.resolved_domain_changes[ku].domchg.boundtype == HighsBoundType::kLower {
                        let lb = self.resolved_domain_changes[ku].domchg.boundval;
                        let glb = reason_domchg.base_bound;
                        let mut relax_lb = f64::from(((m_upper - (m - reason_domchg.delta)) / vals[i]) + glb);
                        if !ld.mipsolver().is_col_continuous(col) {
                            relax_lb = relax_lb.ceil();
                        }
                        if relax_lb - lb >= -ld.feastol() {
                            continue;
                        }
                        self.resolved_domain_changes[ku].domchg.boundval = relax_lb;

                        // only drop if explanation stays valid without this entry
                        if relax_lb - glb <= ld.epsilon() && m - reason_domchg.delta - m_upper <= ld.feastol() {
                            // domain change can be fully removed from conflict
                            self.resolved_domain_changes.swap_remove(ku);
                            m -= reason_domchg.delta;
                        } else {
                            if !ld.walk_bound_chain(&mut self.resolved_domain_changes[ku].pos, relax_lb, 1) {
                                return false;
                            }
                            // bound can be relaxed
                            m += vals[i] * (HighsCDouble::from(relax_lb) - lb);
                        }

                        covered = f64::from(m - m_upper);
                        if covered >= -ld.feastol() {
                            break;
                        }
                    } else {
                        let ub = self.resolved_domain_changes[ku].domchg.boundval;
                        let gub = reason_domchg.base_bound;
                        let mut relax_ub = f64::from(((m_upper - (m - reason_domchg.delta)) / vals[i]) + gub);
                        if !ld.mipsolver().is_col_continuous(col) {
                            relax_ub = relax_ub.floor();
                        }
                        if relax_ub - ub <= ld.feastol() {
                            continue;
                        }
                        self.resolved_domain_changes[ku].domchg.boundval = relax_ub;

                        // only drop if explanation stays valid without this entry
                        if relax_ub - gub >= -ld.epsilon() && m - reason_domchg.delta - m_upper <= ld.feastol() {
                            // domain change can be fully removed from conflict
                            self.resolved_domain_changes.swap_remove(ku);
                            m -= reason_domchg.delta;
                        } else {
                            // bound can be relaxed
                            if !ld.walk_bound_chain(&mut self.resolved_domain_changes[ku].pos, relax_ub, -1) {
                                return false;
                            }
                            m += vals[i] * (HighsCDouble::from(relax_ub) - ub);
                        }

                        covered = f64::from(m - m_upper);
                        if covered >= -ld.feastol() {
                            break;
                        }
                    }
                }
                debug_assert!(covered <= ld.feastol());
            }
        }
        true
    }

    pub fn resolve_linear_leq(&mut self, mut m: HighsCDouble, m_lower: f64, vals: &[f64]) -> bool {
        let ld = self.ld();
        self.resolved_domain_changes.clear();
        let mut covered = f64::from(m - m_lower);
        if covered < 0.0 {
            for reason_domchg in &self.resolve_buffer {
                let pos = reason_domchg.bound_pos;
                m += reason_domchg.delta;
                self.resolved_domain_changes.push(LocalDomChg { pos, domchg: ld.domchgstack_[pos as usize] });
                covered = f64::from(m - m_lower);
                if covered >= 0.0 {
                    break;
                }
            }

            if covered < 0.0 {
                return false;
            }

            if covered > ld.feastol() {
                // there is room for relaxing bounds / dropping unneeded bound
                // changes from the explanation
                let mut k = self.resolved_domain_changes.len() as HighsInt - 1;
                while k >= 0 {
                    let ku = k as usize;
                    k -= 1;
                    let reason_domchg = self.resolve_buffer[ku];
                    let i = reason_domchg.value_pos as usize;
                    let col = self.resolved_domain_changes[ku].domchg.column;
                    if self.resolved_domain_changes[ku].domchg.boundtype == HighsBoundType::kLower {
                        let lb = self.resolved_domain_changes[ku].domchg.boundval;
                        let glb = reason_domchg.base_bound;
                        let mut relax_lb = f64::from(((m_lower - (m - reason_domchg.delta)) / vals[i]) + glb);
                        if !ld.mipsolver().is_col_continuous(col) {
                            relax_lb = relax_lb.ceil();
                        }
                        if relax_lb - lb >= -ld.feastol() {
                            continue;
                        }
                        self.resolved_domain_changes[ku].domchg.boundval = relax_lb;

                        // only drop if explanation stays valid without this entry
                        if relax_lb - glb <= ld.epsilon() && m - reason_domchg.delta - m_lower >= -ld.feastol() {
                            // domain change can be fully removed from conflict
                            self.resolved_domain_changes.swap_remove(ku);
                            m -= reason_domchg.delta;
                        } else {
                            // bound can be relaxed
                            if !ld.walk_bound_chain(&mut self.resolved_domain_changes[ku].pos, relax_lb, 1) {
                                return false;
                            }
                            m += vals[i] * (HighsCDouble::from(relax_lb) - lb);
                        }

                        covered = f64::from(m - m_lower);
                        if covered <= ld.feastol() {
                            break;
                        }
                    } else {
                        let ub = self.resolved_domain_changes[ku].domchg.boundval;
                        let gub = reason_domchg.base_bound;
                        let mut relax_ub = f64::from(((m_lower - (m - reason_domchg.delta)) / vals[i]) + gub);
                        if !ld.mipsolver().is_col_continuous(col) {
                            relax_ub = relax_ub.floor();
                        }
                        if relax_ub - ub <= ld.feastol() {
                            continue;
                        }
                        self.resolved_domain_changes[ku].domchg.boundval = relax_ub;

                        // only drop if explanation stays valid without this entry
                        if relax_ub - gub >= -ld.epsilon() && m - reason_domchg.delta - m_lower >= -ld.feastol() {
                            // domain change can be fully removed from conflict
                            self.resolved_domain_changes.swap_remove(ku);
                            m -= reason_domchg.delta;
                        } else {
                            // bound can be relaxed
                            if !ld.walk_bound_chain(&mut self.resolved_domain_changes[ku].pos, relax_ub, -1) {
                                return false;
                            }
                            m += vals[i] * (HighsCDouble::from(relax_ub) - ub);
                        }

                        covered = f64::from(m - m_lower);
                        if covered <= ld.feastol() {
                            break;
                        }
                    }
                }
                debug_assert!(covered >= -ld.feastol());
            }
        }
        true
    }

    pub fn explain_infeasibility(&mut self) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        let reason = ld.infeasible_reason;
        match reason.type_ {
            Reason::kUnknown | Reason::kBranching => false,
            Reason::kConflictingBounds => {
                self.resolved_domain_changes.clear();
                let conflicting_bound_pos = reason.index;
                let ch = ld.domchgstack_[conflicting_bound_pos as usize];
                self.resolved_domain_changes.push(LocalDomChg { pos: conflicting_bound_pos, domchg: ch });
                let mut other_bound_pos: HighsInt = -1;
                if ch.boundtype == HighsBoundType::kLower {
                    ld.get_col_upper_pos(ch.column, conflicting_bound_pos, &mut other_bound_pos);
                } else {
                    ld.get_col_lower_pos(ch.column, conflicting_bound_pos, &mut other_bound_pos);
                }
                if other_bound_pos != -1 {
                    self.resolved_domain_changes
                        .push(LocalDomChg { pos: other_bound_pos, domchg: ld.domchgstack_[other_bound_pos as usize] });
                }
                true
            }
            Reason::kCliqueTable => {
                debug_assert!(false);
                false
            }
            Reason::kModelRowLower => {
                let row = reason.index;
                let (inds, vals) = ld.md().get_row(row);
                let max_act = gd.get_max_activity(row);
                self.explain_infeasibility_geq(inds, vals, ld.mipsolver().row_lower(row), max_act)
            }
            Reason::kModelRowUpper => {
                let row = reason.index;
                let (inds, vals) = ld.md().get_row(row);
                let min_act = gd.get_min_activity(row);
                self.explain_infeasibility_leq(inds, vals, ld.mipsolver().row_upper(row), min_act)
            }
            Reason::kObjective => {
                let (vals, inds, rhs) = ld.obj_prop_.get_propagation_constraint(ld.infeasible_pos, -1);
                let mut ninfmin: HighsInt = 0;
                let mut min_act = HighsCDouble::default();
                gd.compute_min_activity(0, inds.len() as HighsInt, inds, vals, &mut ninfmin, &mut min_act);
                // This case should only happen when a globally unbounded column is
                // bounded in the local domain, e.g., by a branching choice in some
                // heuristic.
                if ninfmin > 0 {
                    return false;
                }
                self.explain_infeasibility_leq(inds, vals, rhs, f64::from(min_act))
            }
            t => {
                let ncut = ld.cutpoolpropagation.len() as HighsInt;
                if t < ncut {
                    let cut_index = reason.index;
                    let pool = ld.cutpoolpropagation[t as usize].cp();
                    let (inds, vals) = pool.get_cut(cut_index);
                    let min_act = gd.get_min_cut_activity(pool, cut_index);
                    self.explain_infeasibility_leq(inds, vals, pool.get_rhs()[cut_index as usize], min_act)
                } else {
                    let cpp = &ld.conflict_pool_propagation[(t - ncut) as usize];
                    let conflict_index = reason.index as usize;
                    if cpp.conflict_flag_[conflict_index] & 8 != 0 {
                        return false;
                    }
                    // SAFETY: see the field `conflictpool_`.
                    let pool = unsafe { &*cpp.conflictpool_ };
                    let (start, end) = pool.get_conflict_ranges()[conflict_index];
                    let conflict = &pool.get_conflict_entry_vector()[start as usize..end as usize];
                    self.explain_infeasibility_conflict(conflict)
                }
            }
        }
    }

    pub fn explain_infeasibility_conflict(&mut self, conflict: &[HighsDomainChange]) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        self.resolved_domain_changes.clear();
        for c in conflict {
            if gd.is_active(c) {
                continue;
            }
            let mut pos: HighsInt = -1;
            if c.boundtype == HighsBoundType::kLower {
                let lb = ld.get_col_lower_pos(c.column, ld.infeasible_pos, &mut pos);
                if pos == -1 || lb < c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, 1) {
                    return false;
                }
            } else {
                let ub = ld.get_col_upper_pos(c.column, ld.infeasible_pos, &mut pos);
                if pos == -1 || ub > c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, -1) {
                    return false;
                }
            }
            self.resolved_domain_changes.push(LocalDomChg { pos, domchg: *c });
        }
        true
    }

    pub fn explain_infeasibility_geq(&mut self, inds: &[HighsInt], vals: &[f64], rhs: f64, maxAct: f64) -> bool {
        if maxAct == kHighsInf || maxAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        let mut infeasible_pos = kHighsIInf;
        if ld.infeasible_ {
            infeasible_pos = ld.infeasible_pos;
        }
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = &ld.md().nodequeue;
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let ub = ld.get_col_upper_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_upper_[cu];
                if cand.base_bound <= ub || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            } else {
                let lb = ld.get_col_lower_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_lower_[cu];
                if cand.base_bound >= lb || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            }
            self.resolve_buffer.push(cand);
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        // compute the lower bound of M that is necessary
        let m_upper = rhs - dmax(10.0, rhs.abs()) * ld.feastol();

        debug_assert!(self.reason_side_frontier.is_empty());
        self.resolve_linear_geq(HighsCDouble::from(maxAct), m_upper, vals)
    }

    pub fn explain_infeasibility_leq(&mut self, inds: &[HighsInt], vals: &[f64], rhs: f64, minAct: f64) -> bool {
        if minAct == -kHighsInf || minAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        let mut infeasible_pos = kHighsIInf;
        if ld.infeasible_ {
            infeasible_pos = ld.infeasible_pos;
        }
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = &ld.md().nodequeue;
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let lb = ld.get_col_lower_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_lower_[cu];
                if cand.base_bound >= lb || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            } else {
                let ub = ld.get_col_upper_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_upper_[cu];
                if cand.base_bound <= ub || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            }
            self.resolve_buffer.push(cand);
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        // compute the lower bound of M that is necessary
        let m_lower = rhs + dmax(10.0, rhs.abs()) * ld.feastol();

        self.resolve_linear_leq(HighsCDouble::from(minAct), m_lower, vals)
    }

    pub fn explain_bound_change(&mut self, current_frontier: &Frontier, domchg: LocalDomChg) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        let reason = ld.domchgreason_[domchg.pos as usize];
        match reason.type_ {
            Reason::kUnknown | Reason::kBranching | Reason::kConflictingBounds => false,
            Reason::kCliqueTable => {
                let col = reason.index >> 1;
                let val = reason.index & 1;
                self.resolved_domain_changes.clear();
                let mut bound_pos: HighsInt = -1;
                if val != 0 {
                    ld.get_col_lower_pos(col, domchg.pos, &mut bound_pos);
                } else {
                    ld.get_col_upper_pos(col, domchg.pos, &mut bound_pos);
                }
                if bound_pos != -1 {
                    self.resolved_domain_changes.push(LocalDomChg { pos: bound_pos, domchg: ld.domchgstack_[bound_pos as usize] });
                }
                true
            }
            Reason::kModelRowLower => {
                let row = reason.index;
                let (inds, vals) = ld.md().get_row(row);
                let max_act = gd.get_max_activity(row);
                self.explain_bound_change_geq(current_frontier, &domchg, inds, vals, ld.mipsolver().row_lower(row), max_act)
            }
            Reason::kModelRowUpper => {
                let row = reason.index;
                let (inds, vals) = ld.md().get_row(row);
                let min_act = gd.get_min_activity(row);
                self.explain_bound_change_leq(current_frontier, &domchg, inds, vals, ld.mipsolver().row_upper(row), min_act)
            }
            Reason::kObjective => {
                let (vals, inds, rhs) = ld.obj_prop_.get_propagation_constraint(domchg.pos, domchg.domchg.column);
                let mut ninfmin: HighsInt = 0;
                let mut min_act = HighsCDouble::default();
                gd.compute_min_activity(0, inds.len() as HighsInt, inds, vals, &mut ninfmin, &mut min_act);
                // todo: treat case with a single infinite contribution
                if ninfmin > 0 {
                    return false;
                }
                self.explain_bound_change_leq(current_frontier, &domchg, inds, vals, rhs, f64::from(min_act))
            }
            t => {
                let ncut = ld.cutpoolpropagation.len() as HighsInt;
                if t < ncut {
                    let cut_index = reason.index;
                    let pool = ld.cutpoolpropagation[t as usize].cp();
                    let (inds, vals) = pool.get_cut(cut_index);
                    let min_act = gd.get_min_cut_activity(pool, cut_index);
                    self.explain_bound_change_leq(current_frontier, &domchg, inds, vals, pool.get_rhs()[cut_index as usize], min_act)
                } else {
                    let cpp = &ld.conflict_pool_propagation[(t - ncut) as usize];
                    let conflict_index = reason.index as usize;
                    if cpp.conflict_flag_[conflict_index] & 8 != 0 {
                        return false;
                    }
                    // SAFETY: see the field `conflictpool_`.
                    let pool = unsafe { &*cpp.conflictpool_ };
                    let (start, end) = pool.get_conflict_ranges()[conflict_index];
                    let conflict = &pool.get_conflict_entry_vector()[start as usize..end as usize];
                    self.explain_bound_change_conflict(&domchg, conflict)
                }
            }
        }
    }

    pub fn explain_bound_change_conflict(&mut self, locdomchg: &LocalDomChg, conflict: &[HighsDomainChange]) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        self.resolved_domain_changes.clear();
        let domchg = ld.flip(&locdomchg.domchg);
        let mut found_domchg = false;
        for c in conflict {
            if !found_domchg && c.column == domchg.column && c.boundtype == domchg.boundtype {
                if c.boundtype == HighsBoundType::kLower {
                    if c.boundval <= domchg.boundval {
                        found_domchg = true;
                        continue;
                    }
                } else if c.boundval >= domchg.boundval {
                    found_domchg = true;
                    continue;
                }
            }
            if gd.is_active(c) {
                continue;
            }
            let mut pos: HighsInt = -1;
            if c.boundtype == HighsBoundType::kLower {
                let lb = ld.get_col_lower_pos(c.column, locdomchg.pos - 1, &mut pos);
                if pos == -1 || lb < c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, 1) {
                    return false;
                }
            } else {
                let ub = ld.get_col_upper_pos(c.column, locdomchg.pos - 1, &mut pos);
                if pos == -1 || ub > c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, -1) {
                    return false;
                }
            }
            self.resolved_domain_changes.push(LocalDomChg { pos, domchg: ld.domchgstack_[pos as usize] });
        }
        found_domchg
    }

    pub fn resolvable(&self, dom_chg_pos: HighsInt) -> bool {
        !matches!(self.ld().domchgreason_[dom_chg_pos as usize].type_, Reason::kBranching | Reason::kUnknown)
    }

    /// `insertIntoFrontier`: true if the position was new. The frontier is
    /// ordered by stack position only, so if an entry for the same position
    /// already exists, keep the stronger of the two relaxed bounds.
    pub fn insert_into_frontier(frontier: &mut Frontier, locdomchg: &LocalDomChg) -> bool {
        match frontier.entry(locdomchg.pos) {
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(locdomchg.domchg);
                true
            }
            std::collections::btree_map::Entry::Occupied(mut e) => {
                let bound = &mut e.get_mut().boundval;
                if locdomchg.domchg.boundtype == HighsBoundType::kLower {
                    *bound = dmax(*bound, locdomchg.domchg.boundval);
                } else if locdomchg.domchg.boundval < *bound {
                    // std::min(bound, new): `bound` unless `new < bound`
                    *bound = locdomchg.domchg.boundval;
                }
                false
            }
        }
    }

    pub fn resolve_depth(
        &mut self,
        frontier: &mut Frontier,
        mut depth_level: HighsInt,
        stop_size: HighsInt,
        pseudocost: &mut HighsPseudocost,
        min_resolve: HighsInt,
        increase_conflict_score: bool,
    ) -> HighsInt {
        let ld = self.ld();
        self.resolve_queue.clear();
        let start_pos = if depth_level == 0 { 0 } else { ld.branch_pos_[depth_level as usize - 1] + 1 };
        while depth_level < ld.branch_pos_.len() as HighsInt {
            let branch_pos = ld.branch_pos_[depth_level as usize] as usize;
            if ld.domchgstack_[branch_pos].boundval != ld.prevboundval_[branch_pos].0 {
                break;
            }
            depth_level += 1;
        }

        let mut empty = true;
        let range: Vec<HighsInt> = if depth_level == ld.branch_pos_.len() as HighsInt {
            frontier.range(start_pos..).map(|(&p, _)| p).collect()
        } else {
            let end = ld.branch_pos_[depth_level as usize];
            if end < start_pos { Vec::new() } else { frontier.range(start_pos..=end).map(|(&p, _)| p).collect() }
        };
        for p in range {
            empty = false;
            if self.resolvable(p) {
                self.resolve_queue.push(p);
            }
        }

        if empty {
            return -1;
        }

        let mut num_resolved: HighsInt = 0;

        while self.resolve_queue.len() as HighsInt > stop_size || (!self.resolve_queue.is_empty() && num_resolved < min_resolve) {
            let pos = self.resolve_queue.pop().unwrap();
            let ldc = LocalDomChg { pos, domchg: frontier[&pos] };
            if !self.explain_bound_change(frontier, ldc) {
                continue;
            }

            num_resolved += 1;
            frontier.remove(&pos);
            for k in 0..self.resolved_domain_changes.len() {
                let i = self.resolved_domain_changes[k];
                if Self::insert_into_frontier(frontier, &i) {
                    if increase_conflict_score {
                        let ch = ld.domchgstack_[i.pos as usize];
                        if ch.boundtype == HighsBoundType::kLower {
                            pseudocost.increase_conflict_score_up(ch.column);
                        } else {
                            pseudocost.increase_conflict_score_down(ch.column);
                        }
                    }
                    if i.pos >= start_pos && self.resolvable(i.pos) {
                        self.resolve_queue.push(i.pos);
                    }
                }
            }
        }

        num_resolved
    }

    pub fn compute_cuts(&mut self, depth_level: HighsInt, conflict_pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) -> HighsInt {
        let ld = self.ld();
        let mut frontier = std::mem::take(&mut self.reason_side_frontier);
        let min_resolve = if depth_level == ld.branch_pos_.len() as HighsInt { 1 } else { 0 };
        let num_resolved = self.resolve_depth(&mut frontier, depth_level, 1, pseudocost, min_resolve, true);
        self.reason_side_frontier = frontier;
        if num_resolved == -1 {
            return -1;
        }
        let mut num_conflicts: HighsInt = 0;
        if num_resolved > 0 {
            // add conflict cut
            ld.md().debug_solution.check_conflict_reason_frontier(&self.reason_side_frontier, &ld.domchgstack_);
            conflict_pool.add_conflict_cut(ld, &self.reason_side_frontier);
            num_conflicts += 1;
        }

        // if the queue size is 1 then we have a resolvable UIP that is not the
        // branch vertex
        if self.resolve_queue.len() == 1 {
            let uip_pos = self.resolve_queue.pop().unwrap();
            let uip = LocalDomChg { pos: uip_pos, domchg: self.reason_side_frontier[&uip_pos] };
            self.resolve_queue.clear();

            // compute the UIP reconvergence cut
            let mut frontier = std::mem::take(&mut self.reconvergence_frontier);
            frontier.clear();
            frontier.insert(uip.pos, uip.domchg);
            let num_resolved = self.resolve_depth(&mut frontier, depth_level, 0, pseudocost, 0, false);

            if num_resolved > 0 && !frontier.contains_key(&uip.pos) {
                conflict_pool.add_reconvergence_cut(ld, &frontier, &uip.domchg);
                num_conflicts += 1;
            }
            self.reconvergence_frontier = frontier;
        }

        num_conflicts
    }

    /// The loop over the depth levels both `conflictAnalysis` end with.
    fn resolve_depths(&mut self, conflict_pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) {
        let ld = self.ld();
        ld.md().debug_solution.check_conflict_reason_frontier(&self.reason_side_frontier, &ld.domchgstack_);

        let mut num_conflicts: HighsInt = 0;
        let mut last_depth = ld.branch_pos_.len() as HighsInt;
        let mut curr_depth = last_depth;
        while curr_depth >= 0 {
            if curr_depth > 0 {
                // skip redundant branching changes which are just added for
                // symmetry handling
                let branchpos = ld.branch_pos_[curr_depth as usize - 1] as usize;
                if ld.domchgstack_[branchpos].boundval == ld.prevboundval_[branchpos].0 {
                    last_depth -= 1;
                    curr_depth -= 1;
                    continue;
                }
            }
            let num_new_conflicts = self.compute_cuts(curr_depth, conflict_pool, pseudocost);
            // if the depth level was empty, do not consider it
            if num_new_conflicts == -1 {
                last_depth -= 1;
                curr_depth -= 1;
                continue;
            }

            num_conflicts += num_new_conflicts;
            // if no conflict was found in the first non-empty depth level we stop
            // here
            if num_conflicts == 0 {
                break;
            }
            // if no conflict was found in this depth level and all conflicts of
            // the first 5 non-empty depth levels are generated we stop here
            if last_depth - curr_depth >= 4 && num_new_conflicts == 0 {
                break;
            }
            curr_depth -= 1;
        }

        // if we stopped in the highest non-empty depth it means no conflicts
        // where added yet. We want to at least add the current conflict frontier
        // as it means the bound change leading to infeasibility was the last
        // branching itself and hence should have been propagated in the previous
        // depth but was not, e.g. because the threshold for an integral variable
        // was not reached.
        if curr_depth == last_depth {
            conflict_pool.add_conflict_cut(ld, &self.reason_side_frontier);
        }
    }

    /// The conflict weight and scores both `conflictAnalysis` add; false if the
    /// explanation is too long to go on.
    fn score_resolved(&mut self, pseudocost: &mut HighsPseudocost) -> bool {
        pseudocost.increase_conflict_weight();
        for locdomchg in &self.resolved_domain_changes {
            if locdomchg.domchg.boundtype == HighsBoundType::kLower {
                pseudocost.increase_conflict_score_up(locdomchg.domchg.column);
            } else {
                pseudocost.increase_conflict_score_down(locdomchg.domchg.column);
            }
        }
        10 * self.resolved_domain_changes.len() <= 1000 + 3 * self.ld().md().integral_cols.len()
    }
}

/// `std::max(a, b)` for doubles: `a` unless `a < b`.
#[inline]
fn dmax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::max({a, b, c})`: the first largest.
#[inline]
fn dmax3(a: f64, b: f64, c: f64) -> f64 {
    let mut m = a;
    if m < b {
        m = b;
    }
    if m < c {
        m = c;
    }
    m
}

fn bound_range(upper_bound: f64, lower_bound: f64, tolerance: f64, var_type: HighsVarType) -> f64 {
    // the range is infinite if one of the bounds is infinite
    if lower_bound <= -kHighsInf || upper_bound >= kHighsInf {
        return kHighsInf;
    }
    let range = upper_bound - lower_bound;
    range - if var_type == HighsVarType::kContinuous { dmax(0.3 * range, 1000.0 * tolerance) } else { tolerance }
}

fn activity_contribution_min(coef: f64, lb: f64, ub: f64) -> HighsCDouble {
    if coef < 0.0 {
        if ub == kHighsInf {
            return HighsCDouble::from(-kHighsInf);
        }
        coef * HighsCDouble::from(ub)
    } else {
        if lb == -kHighsInf {
            return HighsCDouble::from(-kHighsInf);
        }
        coef * HighsCDouble::from(lb)
    }
}

fn activity_contribution_max(coef: f64, lb: f64, ub: f64) -> HighsCDouble {
    if coef < 0.0 {
        if lb == -kHighsInf {
            return HighsCDouble::from(kHighsInf);
        }
        coef * HighsCDouble::from(lb)
    } else {
        if ub == kHighsInf {
            return HighsCDouble::from(kHighsInf);
        }
        coef * HighsCDouble::from(ub)
    }
}

fn compute_delta(val: f64, oldbound: f64, newbound: f64, inf: f64, numinfs: &mut HighsInt) -> HighsCDouble {
    if oldbound == inf {
        *numinfs -= 1;
        HighsCDouble::from(newbound) * val
    } else if newbound == inf {
        *numinfs += 1;
        HighsCDouble::from(-oldbound) * val
    } else {
        (HighsCDouble::from(newbound) - HighsCDouble::from(oldbound)) * val
    }
}

/// `ObjectivePropagation::ObjectiveContributionTree`: the tree of the columns
/// of one clique partition, by largest contribution first. The C++ holds
/// references into the propagation object; this holds a pointer to it, so
/// that a tree lives across bound changes that update the same object.
struct ObjectiveContributionTree {
    // SAFETY: the propagation object outlives the tree, which is local.
    op: *mut ObjectivePropagation,
    partition: usize,
}

impl ObjectiveContributionTree {
    fn new(op: *mut ObjectivePropagation, partition: HighsInt) -> Self {
        ObjectiveContributionTree { op, partition: partition as usize }
    }

    #[allow(clippy::mut_from_ref)]
    fn op<'a>(&self) -> &'a mut ObjectivePropagation {
        // SAFETY: see the field.
        unsafe { &mut *self.op }
    }
}

impl RbTree for ObjectiveContributionTree {
    type Key = (f64, HighsInt);
    type Link = HighsInt;

    fn root_node(&self) -> HighsInt {
        self.op().contribution_partition_sets[self.partition].0
    }
    fn set_root_node(&mut self, root: HighsInt) {
        self.op().contribution_partition_sets[self.partition].0 = root
    }
    fn get_rb_tree_links(&self, node: HighsInt) -> &RbTreeLinks<HighsInt> {
        &self.op().objective_lower_contributions[node as usize].links
    }
    fn get_rb_tree_links_mut(&mut self, node: HighsInt) -> &mut RbTreeLinks<HighsInt> {
        &mut self.op().objective_lower_contributions[node as usize].links
    }
    fn get_key(&self, node: HighsInt) -> (f64, HighsInt) {
        let c = &self.op().objective_lower_contributions[node as usize];
        (-c.contribution, c.col)
    }
    fn cached_first(&self) -> Option<HighsInt> {
        Some(self.op().contribution_partition_sets[self.partition].1)
    }
    fn set_cached_first(&mut self, first: HighsInt) {
        self.op().contribution_partition_sets[self.partition].1 = first
    }
}

#[inline]
fn compute_prio(val: f64, bound: f64, globalbound: f64, numnodes: i64) -> f64 {
    (val * (bound - globalbound) * ((1 + numnodes) as f64)).abs()
}

/// `ResolveCandidate::operator<`.
#[inline]
fn resolve_candidate_less(a: &ResolveCandidate, b: &ResolveCandidate) -> bool {
    if a.prio > b.prio {
        return true;
    }
    if b.prio > a.prio {
        return false;
    }
    a.bound_pos < b.bound_pos
}
