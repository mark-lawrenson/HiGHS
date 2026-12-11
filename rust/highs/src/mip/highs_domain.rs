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
use crate::lp_data::h_const::{HighsVarType, kHighsIInf, kHighsInf};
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
use crate::util::highs_rb_tree::RbTreeLinks;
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
    pub resolve_queue: Vec<HighsInt>,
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
        todo!("HighsDomain::DualFixProbingPropagation::recomputeLocks")
    }
    pub fn cache_global_redundant_rows(&mut self) {
        todo!("HighsDomain::DualFixProbingPropagation::cacheGlobalRedundantRows")
    }
    pub fn update_rhs_redundant(&mut self, row: HighsInt) {
        todo!("HighsDomain::DualFixProbingPropagation::updateRhsRedundant")
    }
    pub fn update_lhs_redundant(&mut self, row: HighsInt) {
        todo!("HighsDomain::DualFixProbingPropagation::updateLhsRedundant")
    }
    pub fn propagate(&mut self) {
        todo!("HighsDomain::DualFixProbingPropagation::propagate")
    }
    pub fn propagate_zero_costs(&mut self) {
        todo!("HighsDomain::DualFixProbingPropagation::propagateZeroCosts")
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
        todo!("HighsDomain::ObjectivePropagation::ObjectivePropagation")
    }

    pub fn is_active(&self) -> bool {
        !self.domain.is_null()
    }

    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        todo!("HighsDomain::ObjectivePropagation::updateActivityLbChange")
    }

    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        todo!("HighsDomain::ObjectivePropagation::updateActivityUbChange")
    }

    pub fn should_be_propagated(&self) -> bool {
        todo!("HighsDomain::ObjectivePropagation::shouldBePropagated")
    }

    pub fn propagate(&mut self) {
        todo!("HighsDomain::ObjectivePropagation::propagate")
    }

    pub fn debug_check_objective_lower(&self) {}

    /// construct the proof constraint at the time when the domain change stack
    /// had the given size. Returns (vals, inds, rhs); `len` is their length.
    pub fn get_propagation_constraint(
        &mut self,
        domchgStackSize: HighsInt,
        domchgCol: HighsInt,
    ) -> (&[f64], &[HighsInt], f64) {
        todo!("HighsDomain::ObjectivePropagation::getPropagationConstraint")
    }

    pub fn recompute_capacity_threshold(&mut self) {
        todo!("HighsDomain::ObjectivePropagation::recomputeCapacityThreshold")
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
    /// point at it and are registered with their pools.
    pub fn clone_boxed(other: &HighsDomain) -> Box<HighsDomain> {
        todo!("HighsDomain::HighsDomain(const HighsDomain&)")
    }

    /// `operator=`.
    pub fn assign_from(&mut self, other: &HighsDomain) {
        todo!("HighsDomain::operator=")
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

    /// `computeMinActivity(start, end, ARindex, ARvalue, ninfmin, activitymin)`.
    pub fn compute_min_activity(
        &self,
        start: HighsInt,
        end: HighsInt,
        ARindex: &[HighsInt],
        ARvalue: &[f64],
        ninfmin: &mut HighsInt,
        activitymin: &mut HighsCDouble,
    ) {
        todo!("HighsDomain::computeMinActivity")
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
        todo!("HighsDomain::computeMaxActivity")
    }

    pub fn adjusted_ub(&self, col: HighsInt, boundVal: HighsCDouble, accept: &mut bool) -> f64 {
        todo!("HighsDomain::adjustedUb")
    }

    pub fn adjusted_lb(&self, col: HighsInt, boundVal: HighsCDouble, accept: &mut bool) -> f64 {
        todo!("HighsDomain::adjustedLb")
    }

    /// `propagateRowUpper(Rindex, Rvalue, Rlen, ...)`: `Rlen` is the length
    /// of the slices; `boundchgs` has room for `Rlen` changes.
    pub fn propagate_row_upper(
        &self,
        Rindex: &[HighsInt],
        Rvalue: &[f64],
        Rupper: f64,
        minactivity: &HighsCDouble,
        ninfmin: HighsInt,
        boundchgs: &mut [HighsDomainChange],
    ) -> HighsInt {
        todo!("HighsDomain::propagateRowUpper")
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
        todo!("HighsDomain::propagateRowLower")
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
        todo!("HighsDomain::markPropagate")
    }

    pub fn is_active(&self, domchg: &HighsDomainChange) -> bool {
        if domchg.boundtype == HighsBoundType::kLower {
            domchg.boundval <= self.col_lower_[domchg.column as usize]
        } else {
            domchg.boundval >= self.col_upper_[domchg.column as usize]
        }
    }

    pub fn mark_propagate_cut(&mut self, reason: Reason) {
        todo!("HighsDomain::markPropagateCut")
    }

    pub fn setup_objective_propagation(&mut self) {
        let p: *mut HighsDomain = self;
        self.obj_prop_ = ObjectivePropagation::new(p);
    }

    pub fn compute_row_activities(&mut self) {
        todo!("HighsDomain::computeRowActivities")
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

    /// `changeBound(HighsDomainChange boundchg, Reason reason = Reason::branching())`.
    pub fn change_bound(&mut self, boundchg: HighsDomainChange, reason: Reason) {
        todo!("HighsDomain::changeBound")
    }

    /// `changeBound(boundtype, col, boundval, reason)`.
    pub fn change_bound_col(&mut self, boundtype: HighsBoundType, col: HighsInt, boundval: f64, reason: Reason) {
        self.change_bound(HighsDomainChange::new(boundval, col, boundtype), reason);
    }

    pub fn check_change_bound(&mut self, boundtype: HighsBoundType, col: HighsInt, boundval: HighsCDouble, reason: Reason) -> bool {
        todo!("HighsDomain::checkChangeBound")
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
        todo!("HighsDomain::backtrackToGlobal")
    }

    pub fn backtrack(&mut self) -> HighsDomainChange {
        todo!("HighsDomain::backtrack")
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
        todo!("HighsDomain::setDomainChangeStack")
    }

    /// `setDomainChangeStack(domchgstack, branchingPositions)`.
    pub fn set_domain_change_stack_with_branching(&mut self, domchgstack: &[HighsDomainChange], branchingPositions: &[HighsInt]) {
        todo!("HighsDomain::setDomainChangeStack")
    }

    pub fn propagate(&mut self) -> bool {
        todo!("HighsDomain::propagate")
    }

    pub fn get_col_lower_pos(&self, col: HighsInt, stackpos: HighsInt, pos: &mut HighsInt) -> f64 {
        todo!("HighsDomain::getColLowerPos")
    }

    pub fn get_col_upper_pos(&self, col: HighsInt, stackpos: HighsInt, pos: &mut HighsInt) -> f64 {
        todo!("HighsDomain::getColUpperPos")
    }

    /// `conflictAnalysis(conflictPool, globaldom, pseudocost)`.
    pub fn conflict_analysis(&mut self, conflictPool: &mut HighsConflictPool, globaldom: &mut HighsDomain, pseudocost: &mut HighsPseudocost) {
        todo!("HighsDomain::conflictAnalysis")
    }

    /// `conflictAnalysis(proofinds, proofvals, prooflen, proofrhs, conflictPool, globaldom, pseudocost)`.
    pub fn conflict_analysis_proof(
        &mut self,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        globaldom: &mut HighsDomain,
        pseudocost: &mut HighsPseudocost,
    ) {
        todo!("HighsDomain::conflictAnalysis")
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
        todo!("HighsDomain::conflictAnalyzeReconvergence")
    }

    /// `tightenCoefficients(inds, vals, len, rhs)`.
    pub fn tighten_coefficients(&self, inds: &mut [HighsInt], vals: &mut [f64], rhs: &mut f64) {
        todo!("HighsDomain::tightenCoefficients")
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
        todo!("HighsDomain::getMinCutActivity")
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
        todo!("HighsDomain::getRedundantRowValue")
    }

    pub fn set_record_redundant_rows(&mut self, val: bool) {
        self.record_redundant_rows_ = val;
    }

    pub fn is_redundant_row(&self, row: HighsInt) -> bool {
        todo!("HighsDomain::isRedundantRow")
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

    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        todo!("HighsDomain::updateActivityLbChange")
    }

    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        todo!("HighsDomain::updateActivityUbChange")
    }

    pub fn update_threshold_lb_change(&self, col: HighsInt, newbound: f64, val: f64, threshold: &mut f64) {
        todo!("HighsDomain::updateThresholdLbChange")
    }

    pub fn update_threshold_ub_change(&self, col: HighsInt, newbound: f64, val: f64, threshold: &mut f64) {
        todo!("HighsDomain::updateThresholdUbChange")
    }

    pub fn recompute_capacity_threshold(&mut self, row: HighsInt) {
        todo!("HighsDomain::recomputeCapacityThreshold")
    }

    pub fn update_redundant_rows(&mut self, row: HighsInt) {
        todo!("HighsDomain::updateRedundantRows")
    }

    pub fn do_change_bound(&mut self, boundchg: &HighsDomainChange) -> f64 {
        todo!("HighsDomain::doChangeBound")
    }
}

impl CutpoolPropagation {
    /// `CutpoolPropagation(cutpoolindex, domain, cutpool)`: boxed and
    /// registered with the cut pool.
    pub fn new(cutpoolindex: HighsInt, domain: *mut HighsDomain, cutpool: &mut HighsCutPool) -> Box<Self> {
        todo!("HighsDomain::CutpoolPropagation::CutpoolPropagation")
    }
    /// The copy constructor: boxed, pointing at `domain`, registered.
    pub fn clone_for(other: &CutpoolPropagation, domain: *mut HighsDomain) -> Box<Self> {
        todo!("HighsDomain::CutpoolPropagation::CutpoolPropagation(const&)")
    }
    pub fn recompute_capacity_threshold(&mut self, cut: HighsInt) {
        todo!("HighsDomain::CutpoolPropagation::recomputeCapacityThreshold")
    }
    pub fn cut_added(&mut self, cut: HighsInt, propagate: bool) {
        todo!("HighsDomain::CutpoolPropagation::cutAdded")
    }
    pub fn cut_deleted(&mut self, cut: HighsInt, deletedOnlyForPropagation: bool) {
        todo!("HighsDomain::CutpoolPropagation::cutDeleted")
    }
    pub fn mark_propagate_cut(&mut self, cut: HighsInt) {
        todo!("HighsDomain::CutpoolPropagation::markPropagateCut")
    }
    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64, threshold: bool, activity: bool, infeasdomain: bool) {
        todo!("HighsDomain::CutpoolPropagation::updateActivityLbChange")
    }
    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64, threshold: bool, activity: bool, infeasdomain: bool) {
        todo!("HighsDomain::CutpoolPropagation::updateActivityUbChange")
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
            resolve_queue: Vec::new(),
            resolved_domain_changes: Vec::new(),
            resolve_buffer: Vec::new(),
        }
    }

    /// `conflictAnalysis(conflictPool, pseudocost)`.
    pub fn conflict_analysis(&mut self, conflictPool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) {
        todo!("HighsDomain::ConflictSet::conflictAnalysis")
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
        todo!("HighsDomain::ConflictSet::conflictAnalysis")
    }
}
