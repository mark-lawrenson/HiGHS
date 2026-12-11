//! Port of `mip/HighsImplications.h` and `mip/HighsImplications.cpp`.
use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange, HighsSubstitution};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::HighsInt;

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

    // SAFETY: the solver that owns the `mipdata_` holding this object.
    pub mipsolver: *const HighsMipSolver,
    pub substitutions: Vec<HighsSubstitution>,
    pub colsubstituted: Vec<u8>,

    pub store_lifting_opportunity: Option<Box<dyn FnMut(HighsInt, HighsInt, HighsInt, f64)>>,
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
            mipsolver,
            substitutions: Vec::new(),
            colsubstituted: Vec::new(),
            store_lifting_opportunity: None,
        };
        s.resize(mipsolver.num_col(), mipsolver.num_row());
        s
    }

    #[inline]
    pub fn mipsolver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    pub fn reset(&mut self) {
        self.colsubstituted = Vec::new();
        self.implications = Vec::new();
        self.has_probed = Vec::new();
        self.reverse_implications = Vec::new();
        self.num_implications = 0;
        self.vubs = Vec::new();
        self.vlbs = Vec::new();
        self.dual_fix_probing_bin_inds_.clear();
        self.row_to_var_bounds = Vec::new();
        let (ncol, nrow, nnz) = {
            let m = self.mipsolver();
            (m.num_col(), m.num_row(), m.num_nonzero())
        };
        self.resize(ncol, nrow);
        self.num_var_bounds = 0;
        self.next_cleanup_call = nnz;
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

    fn compute_implications(&mut self, col: HighsInt, val: bool) -> bool {
        todo!("HighsImplications::computeImplications")
    }

    pub fn add_implication(&mut self, idx: ImplIdx, impl_col: HighsInt, implic: Implication) {
        todo!("HighsImplications::addImplication")
    }

    pub fn too_many_var_bounds(&self) -> bool {
        self.num_var_bounds >= self.max_var_bounds
    }

    pub fn strengthen_var_bound(&self, vbnd: &mut VarBound, multiplier: HighsInt) {
        todo!("HighsImplications::strengthenVarBound")
    }

    /// `addVUB(col, vubcol, vubcoef, vubconstant, origin = -1)`.
    pub fn add_vub(&mut self, col: HighsInt, vubcol: HighsInt, vubcoef: f64, vubconstant: f64, origin: HighsInt) {
        todo!("HighsImplications::addVUB")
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
        todo!("HighsImplications::addVUB")
    }

    /// `addVLB(col, vlbcol, vlbcoef, vlbconstant, origin = -1)`.
    pub fn add_vlb(&mut self, col: HighsInt, vlbcol: HighsInt, vlbcoef: f64, vlbconstant: f64, origin: HighsInt) {
        todo!("HighsImplications::addVLB")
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
        todo!("HighsImplications::addVLB")
    }

    /// Inline in the C++ header; ported with the hash tree's iteration.
    pub fn column_transformed(&mut self, col: HighsInt, scale: f64, constant: f64) {
        todo!("HighsImplications::columnTransformed")
    }

    pub fn get_vlbs(&self, col: HighsInt) -> &HighsHashTree<HighsInt, VarBound> {
        &self.vlbs[col as usize]
    }

    pub fn get_vubs(&self, col: HighsInt) -> &HighsHashTree<HighsInt, VarBound> {
        &self.vubs[col as usize]
    }

    pub fn row_modified(&mut self, row: HighsInt) {
        todo!("HighsImplications::rowModified")
    }

    pub fn get_row_var_bounds(&self, row: HighsInt) -> &HighsHashTree<HighsInt, HighsInt> {
        &self.row_to_var_bounds[row as usize]
    }

    pub fn get_best_vub(&self, col: HighsInt, lp_solution: &HighsSolution, best_ub: &mut f64, globaldom: &HighsDomain) -> (HighsInt, VarBound) {
        todo!("HighsImplications::getBestVub")
    }

    pub fn get_best_vlb(&self, col: HighsInt, lp_solution: &HighsSolution, best_lb: &mut f64, globaldom: &HighsDomain) -> (HighsInt, VarBound) {
        todo!("HighsImplications::getBestVlb")
    }

    pub fn run_probing(&mut self, col: HighsInt, num_reductions: &mut HighsInt) -> bool {
        todo!("HighsImplications::runProbing")
    }

    pub fn reindex_rows(&mut self, nrows: HighsInt, new_row_index: &[HighsInt]) {
        todo!("HighsImplications::reindexRows")
    }

    pub fn rebuild(&mut self, ncols: HighsInt, c_index: &[HighsInt], r_index: &[HighsInt]) {
        todo!("HighsImplications::rebuild")
    }

    pub fn build_from(&mut self, init: &HighsImplications) {
        todo!("HighsImplications::buildFrom")
    }

    pub fn separate_implied_bounds(
        &mut self,
        lp_relaxation: &HighsLpRelaxation,
        sol: &[f64],
        cutpool: &mut HighsCutPool,
        feastol: f64,
        globaldom: &mut HighsDomain,
        thread_safe: bool,
    ) {
        todo!("HighsImplications::separateImpliedBounds")
    }

    pub fn cleanup_varbounds(&mut self, col: HighsInt) {
        todo!("HighsImplications::cleanupVarbounds")
    }

    pub fn redundant_vlb(&self, vlb: &VarBound, lb: f64) -> bool {
        todo!("HighsImplications::redundantVlb")
    }

    pub fn redundant_vub(&self, vub: &VarBound, ub: f64) -> bool {
        todo!("HighsImplications::redundantVub")
    }

    pub fn tighten_vlb(&self, vlb: &mut VarBound, lb: f64) -> bool {
        todo!("HighsImplications::tightenVlb")
    }

    pub fn tighten_vub(&self, vub: &mut VarBound, ub: f64) -> bool {
        todo!("HighsImplications::tightenVub")
    }

    /// `cleanupVlb(col, vlbCol, vlb, lb, redundant, infeasible, allowBoundChanges = true)`.
    pub fn cleanup_vlb(
        &self,
        col: HighsInt,
        vlb_col: HighsInt,
        vlb: &mut VarBound,
        lb: f64,
        redundant: &mut bool,
        infeasible: &mut bool,
        allow_bound_changes: bool,
    ) {
        todo!("HighsImplications::cleanupVlb")
    }

    /// `cleanupVub(col, vubCol, vub, ub, redundant, infeasible, allowBoundChanges = true)`.
    pub fn cleanup_vub(
        &self,
        col: HighsInt,
        vub_col: HighsInt,
        vub: &mut VarBound,
        ub: f64,
        redundant: &mut bool,
        infeasible: &mut bool,
        allow_bound_changes: bool,
    ) {
        todo!("HighsImplications::cleanupVub")
    }

    pub fn apply_implications(&mut self, domain: &mut HighsDomain, col: HighsInt, val: HighsInt) {
        todo!("HighsImplications::applyImplications")
    }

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
