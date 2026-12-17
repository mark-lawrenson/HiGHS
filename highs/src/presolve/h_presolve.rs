//! Port of `highs/presolve/HPresolve.cpp`, `highs/presolve/HPresolve.h`.
use super::h_presolve_analysis::HPresolveAnalysis;
use super::h_presolve_clique_table::HPresolveCliqueTable;
use super::h_presolve_initial_sweep::HPresolveInitialSweep;
use super::h_presolve_utils::{compute_singleton_row_bounds, SingletonRowResult};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::{may_require_basis_postsolve, may_require_dual_postsolve, use_pdlp, HighsOptions};
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::mip::highs_mip_solver::{HighsMipSolver, PresolveMip};
use crate::presolve::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_linear_sum_bounds::{HighsLinearSumBounds, VarBounds};
use crate::util::highs_matrix_slice::{
    HighsSliceNonzero, HighsTripletListSlice, HighsTripletTreeSliceInOrder, HighsTripletTreeSlicePreOrder,
    ListCursor, PreOrderCursor,
};
use crate::util::highs_splay::{highs_splay, highs_splay_link, highs_splay_unlink};
use crate::util::highs_timer::HighsTimer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Result {
    kOk,
    kPrimalInfeasible,
    kDualInfeasible,
    kStopped,
    kOutOfMemory,
    kException,
}

macro_rules! checked {
    ($call:expr) => {
        match $call {
            Result::kOk => (),
            other => return other,
        }
    };
}
pub(super) use checked;

/// Settings read by reductions after setup. Keep the scalar values, not the
/// solver's option registry and callback state.
#[derive(Clone, Copy, Default)]
pub(super) struct PresolveOptions {
    pub small_matrix_value: f64,
    pub dual_feasibility_tolerance: f64,
    pub mip_feasibility_tolerance: f64,
    pub time_limit: f64,
    pub random_seed: HighsInt,
    pub presolve_pivot_threshold: f64,
    pub presolve_substitution_maxfillin: HighsInt,
    pub presolve_fm_obj_reformulation: bool,
    presolve_off: bool,
    presolve_rule_test: HighsInt,
    mip_pool_age_limit: HighsInt,
    mip_pool_soft_limit: HighsInt,
}

#[derive(Default)]
pub(super) enum Input<'a> {
    #[default]
    Unset,
    Lp(&'a mut HighsLp),
    Mip(PresolveMip<'a>),
}

impl<'a> Input<'a> {
    pub(super) fn is_mip(&self) -> bool {
        matches!(self, Self::Mip(_))
    }
    pub(super) fn solver(&self) -> &PresolveMip<'a> {
        let Self::Mip(solver) = self else { unreachable!() };
        solver
    }
    pub(super) fn solver_mut(&mut self) -> &mut PresolveMip<'a> {
        let Self::Mip(solver) = self else { unreachable!() };
        solver
    }
    pub(super) fn model_mut(&mut self) -> &mut HighsLp {
        match self {
            Self::Lp(lp) => lp,
            Self::Mip(mip) => mip.solver.model_mut(),
            Self::Unset => unreachable!(),
        }
    }
}

/// `liftingOpportunities` (row -> (col, val) -> coefficient) and
/// `numLiftOpps`.
#[derive(Default)]
pub(super) struct LiftingOpportunities {
    pub rows: std::collections::BTreeMap<HighsInt, crate::util::highs_hash_tree::HighsHashTree<(HighsInt, HighsInt), f64>>,
    pub num: usize,
}

#[derive(Default)]
pub struct HPresolve<'a> {
    pub(super) input: Input<'a>,
    pub(super) options: PresolveOptions,
    timer: Option<HighsTimer>,
    pub presolve_clique_table: HPresolveCliqueTable,
    pub analysis_: HPresolveAnalysis,
    pub primal_feastol: f64,
    pub reduction_limit: usize,
    pub allow_rule_: Vec<bool>,
    pub may_require_basis_postsolve_: bool,
    pub may_require_dual_postsolve_: bool,
    pub probing_contingent: i64,
    pub(super) num_probed: i64,
    pub(super) probing_num_del_col: HighsInt,
    pub(super) probing_early_abort: bool,
    pub num_probes: Vec<u16>,
    pub num_deleted_rows: HighsInt,
    pub num_deleted_cols: HighsInt,
    old_num_col: HighsInt,
    old_num_row: HighsInt,
    pub row_deleted: Vec<bool>,
    pub col_deleted: Vec<bool>,
    pub changed_row_flag: Vec<bool>,
    pub changed_col_flag: Vec<bool>,
    pub changed_row_indices: Vec<HighsInt>,
    pub changed_col_indices: Vec<HighsInt>,
    pub singleton_rows: Vec<HighsInt>,
    pub singleton_columns: Vec<HighsInt>,
    pub single_equation_checked: Vec<bool>,
    pub(super) num_single_equation_checked: usize,
    pub a_row: Vec<HighsInt>,
    pub a_col: Vec<HighsInt>,
    pub a_value: Vec<f64>,
    pub freeslots: Vec<usize>,
    pub equations: std::collections::BTreeSet<(HighsInt, usize)>,
    pub a_next: Vec<HighsInt>,
    pub a_prev: Vec<HighsInt>,
    pub ar_left: Vec<HighsInt>,
    pub ar_right: Vec<HighsInt>,
    pub rowroot: Vec<HighsInt>,
    pub colhead: Vec<HighsInt>,
    pub rowsize: Vec<HighsInt>,
    pub colsize: Vec<HighsInt>,
    pub impl_col_lower: Vec<f64>,
    pub impl_col_upper: Vec<f64>,
    pub col_lower_source: Vec<HighsInt>,
    pub col_upper_source: Vec<HighsInt>,
    pub(super) col_impl_source_by_row: Vec<std::collections::BTreeSet<usize>>,
    pub(super) impl_row_dual_source_by_col: Vec<std::collections::BTreeSet<usize>>,
    pub(super) row_dual_lower: Vec<f64>,
    pub(super) row_dual_upper: Vec<f64>,
    pub(super) impl_row_dual_lower: Vec<f64>,
    pub(super) impl_row_dual_upper: Vec<f64>,
    pub(super) row_dual_lower_source: Vec<HighsInt>,
    pub(super) row_dual_upper_source: Vec<HighsInt>,
    pub implied_row_bounds: HighsLinearSumBounds,
    pub(super) implied_dual_row_bounds: HighsLinearSumBounds,
    pub(super) substitution_opportunities: Vec<(HighsInt, HighsInt)>,
    /// `liftingOpportunities` with the count `numLiftOpps` of
    /// `runProbing`, shared with the closure that probing calls. The C++
    /// iterates a `std::unordered_map`; this iterates rows in index order.
    pub(super) lifting_opportunities: std::sync::Arc<std::sync::Mutex<LiftingOpportunities>>,
    pub presolve_status_: HighsPresolveStatus,
}

impl<'a> HPresolve<'a> {
    pub fn set_input(
        &mut self,
        model: &'a mut HighsLp,
        options: &HighsOptions,
        presolve_reduction_limit: HighsInt,
        timer: Option<&HighsTimer>,
    ) {
        self.configure(model, options, presolve_reduction_limit, timer, false);
        model.integrality_ = vec![HighsVarType::kContinuous; model.num_col_ as usize];
        self.input = Input::Lp(model);
    }
    fn configure(&mut self, model: &HighsLp, options: &HighsOptions, presolve_reduction_limit: HighsInt, timer: Option<&HighsTimer>, mip: bool) {
        self.options = PresolveOptions {
            small_matrix_value: options.small_matrix_value,
            dual_feasibility_tolerance: options.dual_feasibility_tolerance,
            mip_feasibility_tolerance: options.mip_feasibility_tolerance,
            time_limit: options.time_limit,
            random_seed: options.random_seed,
            presolve_pivot_threshold: options.presolve_pivot_threshold,
            presolve_substitution_maxfillin: options.presolve_substitution_maxfillin,
            presolve_fm_obj_reformulation: options.presolve_fm_obj_reformulation,
            presolve_off: options.presolve == kHighsOffString,
            presolve_rule_test: options.presolve_rule_test,
            mip_pool_age_limit: options.mip_pool_age_limit,
            mip_pool_soft_limit: options.mip_pool_soft_limit,
        };
        // Clock zero runs uninterrupted during presolve. Its copy reads the
        // same monotonic clock from the same start time.
        self.timer = timer.filter(|_| options.time_limit < kHighsInf).cloned();
        self.choose_rules(options, mip);
        self.analysis_.setup(model, options);
        self.analysis_.presolve_timer_start(0);
        self.primal_feastol = if mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
        self.reduction_limit = if presolve_reduction_limit < 0 {
            kHighsSize_tInf
        } else {
            presolve_reduction_limit as usize
        };
    }
    pub fn set_input_mip(&mut self, mipsolver: &'a mut HighsMipSolver, presolve_reduction_limit: HighsInt) {
        self.set_mip(PresolveMip { solver: mipsolver, active: None }, presolve_reduction_limit);
    }

    pub(crate) fn set_mip(&mut self, mut mip: PresolveMip<'a>, presolve_reduction_limit: HighsInt) {
        self.presolve_clique_table.rebuild(&mip.mipdata().cliquetable);
        self.probing_contingent = 1000;
        self.num_probed = 0;
        self.probing_num_del_col = 0;
        self.num_probes = vec![0; mip.solver.num_col() as usize];
        mip.prepare_presolve();
        self.configure(
            mip.solver.model(),
            mip.solver.options(),
            presolve_reduction_limit,
            Some(&mip.solver.timer_),
            true,
        );
        self.input = Input::Mip(mip);
    }
    pub fn model(&self) -> &HighsLp {
        match &self.input {
            Input::Lp(lp) => lp,
            Input::Mip(mip) => mip.solver.model(),
            Input::Unset => unreachable!(),
        }
    }
    pub(super) fn var_bounds(&self, col: HighsInt) -> VarBounds {
        let c = col as usize;
        let lp = self.model();
        VarBounds {
            lower: lp.col_lower_[c],
            upper: lp.col_upper_[c],
            implied_lower: self.impl_col_lower[c],
            implied_upper: self.impl_col_upper[c],
            lower_source: self.col_lower_source[c],
            upper_source: self.col_upper_source[c],
        }
    }
    fn choose_rules(&mut self, options: &HighsOptions, mip: bool) {
        let mode = options.presolve_mode as u8;
        let rules = &mut self.allow_rule_;
        *rules = vec![true; kPresolveRuleCount as usize];
        if mode == kPresolveModeInitialSweep {
            rules.fill(false);
            for rule in [
                kPresolveRuleEmptyRow,
                kPresolveRuleSingletonRow,
                kPresolveRuleRedundantRow,
                kPresolveRuleEmptyCol,
                kPresolveRuleFixedCol,
                kPresolveRuleInitialSweep,
            ] {
                rules[rule as usize] = true;
            }
        } else if mode == kPresolveModeLight || (mode == kPresolveModeDefault && use_pdlp(&options.solver)) {
            for rule in [
                kPresolveRuleDominatedCol,
                kPresolveRuleDependentEquations,
                kPresolveRuleDependentFreeCols,
                kPresolveRuleAggregator,
                kPresolveRuleParallelRowsAndCols,
                kPresolveRuleSparsify,
                kPresolveRuleProbing,
                kPresolveRuleEnumeration,
                kPresolveRuleDualFixing,
                kPresolveRuleZeroCostSingleton,
                kPresolveRuleColStuffing,
                kPresolveRuleFourierMotzkin,
            ] {
                rules[rule as usize] = false;
            }
        }
        for i in kPresolveRuleMin..kPresolveRuleCount {
            if options.presolve_rule_off & (1 << i) != 0 {
                rules[i as usize] = false;
            }
        }
        self.may_require_dual_postsolve_ = !mip && may_require_dual_postsolve(options);
        self.may_require_basis_postsolve_ = !mip && may_require_basis_postsolve(options);
        if self.may_require_dual_postsolve_ {
            rules[kPresolveRuleWeaklyDominatedCol as usize] = false;
            rules[kPresolveRuleDualFixing as usize] = false;
            rules[kPresolveRuleZeroCostSingleton as usize] = false;
        }
        if self.may_require_basis_postsolve_ {
            rules[kPresolveRuleSparsify as usize] = false;
        }
        if self.may_require_dual_postsolve_ || self.may_require_basis_postsolve_ {
            rules[kPresolveRuleDominatedCol as usize] = false;
        }
        if !rules[kPresolveRuleDominatedCol as usize] {
            rules[kPresolveRuleWeaklyDominatedCol as usize] = false;
        }
    }
    pub fn ok_setup_presolve_data_structures(&mut self) -> bool {
        let lp = self.input.model_mut();
        let (m, n) = (lp.num_row_ as usize, lp.num_col_ as usize);
        self.impl_col_lower.resize(n, -kHighsInf);
        self.impl_col_upper.resize(n, kHighsInf);
        self.col_lower_source.resize(n, -1);
        self.col_upper_source.resize(n, -1);
        self.col_impl_source_by_row.resize_with(m, Default::default);
        self.impl_row_dual_source_by_col.resize_with(n, Default::default);
        self.row_dual_lower.resize(m, -kHighsInf);
        self.row_dual_upper.resize(m, kHighsInf);
        self.impl_row_dual_lower.resize(m, -kHighsInf);
        self.impl_row_dual_upper.resize(m, kHighsInf);
        self.row_dual_upper_source.resize(m, -1);
        self.row_dual_lower_source.resize(m, -1);
        for i in 0..m {
            if lp.row_lower_[i] == -kHighsInf {
                self.row_dual_upper[i] = 0.;
            }
            if lp.row_upper_[i] == kHighsInf {
                self.row_dual_lower[i] = 0.;
            }
        }
        if !self.ok_from_csc() {
            return false;
        }
        self.num_deleted_cols = 0;
        self.num_deleted_rows = 0;
        self.analysis_.reset_num_deleted();
        self.changed_row_flag.resize(m, true);
        self.changed_col_flag.resize(n, true);
        self.row_deleted.resize(m, false);
        self.col_deleted.resize(n, false);
        true
    }

    /// `okFromCSC`: rebuilds the linked matrix and both activity sums from
    /// the model's matrix, keeping the implied bounds and their sources.
    pub(super) fn ok_from_csc(&mut self) -> bool {
        let lp = self.input.model_mut();
        let (m, n) = (lp.num_row_ as usize, lp.num_col_ as usize);
        self.implied_row_bounds.set_num_sums(0);
        self.implied_dual_row_bounds.set_num_sums(0);
        self.implied_row_bounds.set_num_sums(lp.num_row_);
        self.implied_dual_row_bounds.set_num_sums(lp.num_col_);
        self.rowroot = vec![-1; m];
        self.colhead = vec![-1; n];
        self.rowsize = vec![0; m];
        self.single_equation_checked.resize(m, false);
        self.colsize = vec![0; n];
        let a = &lp.a_matrix_;
        self.a_value.clone_from(&a.value_);
        self.a_col.clear();
        self.a_row.clear();
        self.freeslots.clear();
        self.equations.clear();
        let nnz = self.a_value.len();
        if self.a_col.try_reserve(nnz).is_err() || self.a_row.try_reserve(nnz).is_err() {
            return false;
        }
        for i in 0..a.start_.len() - 1 {
            for p in a.start_[i]..a.start_[i + 1] {
                let j = a.index_[p as usize];
                let (r, c) = if a.is_rowwise() {
                    (i as HighsInt, j)
                } else {
                    (j, i as HighsInt)
                };
                self.a_col.push(c);
                self.a_row.push(r);
            }
        }
        self.a_next.resize(nnz, -1);
        self.a_prev.resize(nnz, -1);
        self.ar_left.resize(nnz, -1);
        self.ar_right.resize(nnz, -1);
        // matrixNonZeroChanged cannot be used here: after shrinkProblem,
        // implied bound source sets are non-empty and resets would destroy
        // preserved implied bounds
        for p in 0..nnz {
            self.link(p);
            self.implied_row_bounds
                .add(self.a_row[p], self.var_bounds(self.a_col[p]), self.a_value[p]);
            self.implied_dual_row_bounds
                .add(self.a_col[p], self.dual_bounds(self.a_row[p]), self.a_value[p]);
        }
        let lp = self.input.model_mut();
        for r in 0..m {
            if lp.row_lower_[r] == lp.row_upper_[r] {
                self.equations.insert((self.rowsize[r], r));
            }
        }
        true
    }

    fn link(&mut self, p: usize) {
        let (r, c) = (self.a_row[p] as usize, self.a_col[p] as usize);
        let next = self.colhead[c];
        self.a_next[p] = next;
        self.a_prev[p] = -1;
        self.colhead[c] = p as HighsInt;
        if next != -1 {
            self.a_prev[next as usize] = p as HighsInt;
        }
        self.colsize[c] += 1;
        highs_splay_link(
            p as HighsInt,
            &mut self.rowroot[r],
            &mut self.ar_left,
            &mut self.ar_right,
            |i| self.a_col[i as usize],
        );
        self.rowsize[r] += 1;
    }

    pub(super) fn unlink(&mut self, p: usize) {
        let (r, c) = (self.a_row[p] as usize, self.a_col[p] as usize);
        let (next, prev) = (self.a_next[p], self.a_prev[p]);
        if next != -1 {
            self.a_prev[next as usize] = prev;
        }
        if prev != -1 {
            self.a_next[prev as usize] = next;
        } else {
            self.colhead[c] = next;
        }
        self.colsize[c] -= 1;
        if !self.col_deleted[c] {
            if self.colsize[c] == 1 {
                self.singleton_columns.push(c as HighsInt);
            } else {
                self.mark_changed_col(c);
            }
        }
        highs_splay_unlink(
            p as HighsInt,
            &mut self.rowroot[r],
            &mut self.ar_left,
            &mut self.ar_right,
            |i| self.a_col[i as usize],
        );
        self.rowsize[r] -= 1;
        if !self.row_deleted[r] {
            if self.rowsize[r] == 1 {
                self.singleton_rows.push(r as HighsInt);
            } else {
                self.mark_changed_row(r);
            }
        }
        self.matrix_non_zero_changed(
            r as HighsInt,
            c as HighsInt,
            self.a_value[p],
            0.0,
            self.row_deleted[r],
            self.col_deleted[c],
        );
        self.a_value[p] = 0.0;
        self.freeslots.push(p);
    }

    fn reset_single_equation_checked(&mut self, r: usize) {
        if std::mem::take(&mut self.single_equation_checked[r]) {
            self.num_single_equation_checked -= 1;
        }
    }

    pub(super) fn mark_changed_col(&mut self, c: usize) {
        if !self.changed_col_flag[c] {
            self.changed_col_indices.push(c as HighsInt);
            self.changed_col_flag[c] = true;
        }
        // Removing a lock can enable dual fixing in another equation even
        // when that equation's own coefficients did not change.
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            if self.num_single_equation_checked == 0 {
                break;
            }
            self.reset_single_equation_checked(nz.index() as usize);
        }
    }

    pub(super) fn mark_changed_row(&mut self, r: usize) {
        self.reset_single_equation_checked(r);
        if !self.changed_row_flag[r] {
            self.changed_row_indices.push(r as HighsInt);
            self.changed_row_flag[r] = true;
        }
    }
    pub(super) fn add_to_matrix(&mut self, row: HighsInt, col: HighsInt, val: f64) {
        let (r, c) = (row as usize, col as usize);
        let root = highs_splay(&col, self.rowroot[r], &mut self.ar_left, &mut self.ar_right, |i| {
            self.a_col[i as usize]
        });
        self.rowroot[r] = root;
        self.mark_changed_row(r);
        self.mark_changed_col(c);
        if root == -1 || self.a_col[root as usize] != col {
            let p = if let Some(p) = self.freeslots.pop() {
                self.a_row[p] = row;
                self.a_col[p] = col;
                self.a_value[p] = val;
                p
            } else {
                let p = self.a_value.len();
                self.a_row.push(row);
                self.a_col.push(col);
                self.a_value.push(val);
                self.a_next.push(-1);
                self.a_prev.push(-1);
                self.ar_left.push(-1);
                self.ar_right.push(-1);
                p
            };
            self.link(p);
            self.matrix_non_zero_changed(row, col, 0.0, val, false, false);
        } else {
            let p = root as usize;
            let old = self.a_value[p];
            let sum = old + val;
            if sum.abs() <= self.options.small_matrix_value {
                self.unlink(p);
            } else {
                self.a_value[p] = sum;
                self.matrix_non_zero_changed(row, col, old, sum, false, false);
            }
        }
    }
    pub fn add_row_to_matrix(
        &mut self,
        stack: &mut HighsPostsolveStack,
        lower: f64,
        upper: f64,
        indices: &[HighsInt],
        values: &[f64],
    ) -> bool {
        self.add_rows_to_matrix(stack, &[lower], &[upper], &[indices.to_vec()], &[values.to_vec()])
    }
    pub fn add_rows_to_matrix(
        &mut self,
        stack: &mut HighsPostsolveStack,
        lower: &[f64],
        upper: &[f64],
        indices: &[Vec<HighsInt>],
        values: &[Vec<f64>],
    ) -> bool {
        if indices.is_empty() {
            return true;
        }
        let lp = self.input.model_mut();
        let old = lp.num_row_;
        let count = indices.len() as HighsInt;
        lp.num_row_ += count;
        lp.a_matrix_.num_row_ += count;
        stack.append_rows_to_model(count);
        lp.row_lower_.extend_from_slice(lower);
        lp.row_upper_.extend_from_slice(upper);
        let m = lp.num_row_ as usize;
        self.rowsize.resize(m, 0);
        self.single_equation_checked.resize(m, false);
        self.row_dual_lower.resize(m, -kHighsInf);
        self.row_dual_upper.resize(m, kHighsInf);
        for i in old as usize..m {
            if lp.row_lower_[i] == -kHighsInf {
                self.row_dual_upper[i] = 0.;
            }
            if lp.row_upper_[i] == kHighsInf {
                self.row_dual_lower[i] = 0.;
            }
        }
        self.impl_row_dual_lower.resize(m, -kHighsInf);
        self.impl_row_dual_upper.resize(m, kHighsInf);
        self.row_dual_lower_source.resize(m, -1);
        self.row_dual_upper_source.resize(m, -1);
        self.col_impl_source_by_row.resize_with(m, Default::default);
        self.rowroot.resize(m, -1);
        self.changed_row_flag.resize(m, false);
        self.row_deleted.resize(m, false);
        lp.row_names_.resize(m, String::new());
        self.implied_row_bounds.set_num_sums(lp.num_row_);
        let (cols, rows) = (lp.num_col_, lp.num_row_);
        if self.input.is_mip() {
            self.input.solver_mut()
                .mipdata_mut()
                .implications
                .resize(cols, rows);
        }
        for (i, cols) in indices.iter().enumerate() {
            let row = old + i as HighsInt;
            for (&col, &val) in cols.iter().zip(&values[i]) {
                self.add_to_matrix(row, col, val);
            }
            if self.rowsize[row as usize] == 1 {
                self.singleton_rows.push(row);
            }
            if lower[i] == upper[i] {
                self.equations.insert((self.rowsize[row as usize], row as usize));
            }
        }
        true
    }
    pub fn shrink_problem(&mut self, stack: &mut HighsPostsolveStack) {
        if self.col_deleted.is_empty() && self.row_deleted.is_empty() {
            return;
        }
        let mip = self.input.is_mip();
        let lp = self.input.model_mut();
        let mut cols = vec![-1; lp.num_col_ as usize];
        let mut rows = vec![-1; lp.num_row_ as usize];
        lp.num_col_ = 0;
        lp.num_row_ = 0;
        for (i, index) in cols.iter_mut().enumerate() {
            if self.col_deleted[i] {
                continue;
            }
            *index = lp.num_col_;
            lp.num_col_ += 1;
            let j = *index as usize;
            if j < i {
                lp.col_cost_[j] = lp.col_cost_[i];
                lp.col_lower_[j] = lp.col_lower_[i];
                lp.col_upper_[j] = lp.col_upper_[i];
                lp.integrality_[j] = lp.integrality_[i];
                self.colsize[j] = self.colsize[i];
                self.colhead[j] = self.colhead[i];
                self.impl_col_lower[j] = self.impl_col_lower[i];
                self.impl_col_upper[j] = self.impl_col_upper[i];
                self.col_lower_source[j] = self.col_lower_source[i];
                self.col_upper_source[j] = self.col_upper_source[i];
                self.impl_row_dual_source_by_col[j] = std::mem::take(&mut self.impl_row_dual_source_by_col[i]);
                self.changed_col_flag[j] = self.changed_col_flag[i];
                if !lp.col_names_.is_empty() {
                    lp.col_names_.swap(i, j);
                }
                if mip {
                    self.num_probes[j] = self.num_probes[i];
                }
            }
        }
        if lp.fme_obj_col_ >= 0 {
            lp.fme_obj_col_ = cols[lp.fme_obj_col_ as usize];
        }
        let n = lp.num_col_ as usize;
        lp.col_cost_.truncate(n);
        lp.col_lower_.truncate(n);
        lp.col_upper_.truncate(n);
        lp.integrality_.truncate(n);
        lp.col_names_.truncate(n);
        self.colsize.truncate(n);
        self.colhead.truncate(n);
        self.impl_col_lower.truncate(n);
        self.impl_col_upper.truncate(n);
        self.col_lower_source.truncate(n);
        self.col_upper_source.truncate(n);
        self.impl_row_dual_source_by_col.truncate(n);
        self.changed_col_flag.truncate(n);
        self.num_probes.truncate(n);
        for (i, index) in rows.iter_mut().enumerate() {
            if self.row_deleted[i] {
                continue;
            }
            *index = lp.num_row_;
            lp.num_row_ += 1;
            let j = *index as usize;
            if j < i {
                lp.row_lower_[j] = lp.row_lower_[i];
                lp.row_upper_[j] = lp.row_upper_[i];
                self.rowsize[j] = self.rowsize[i];
                self.rowroot[j] = self.rowroot[i];
                self.row_dual_lower[j] = self.row_dual_lower[i];
                self.row_dual_upper[j] = self.row_dual_upper[i];
                self.impl_row_dual_lower[j] = self.impl_row_dual_lower[i];
                self.impl_row_dual_upper[j] = self.impl_row_dual_upper[i];
                self.row_dual_lower_source[j] = self.row_dual_lower_source[i];
                self.row_dual_upper_source[j] = self.row_dual_upper_source[i];
                self.col_impl_source_by_row[j] = std::mem::take(&mut self.col_impl_source_by_row[i]);
                self.changed_row_flag[j] = self.changed_row_flag[i];
                self.single_equation_checked[j] = self.single_equation_checked[i];
                if !lp.row_names_.is_empty() {
                    lp.row_names_.swap(i, j);
                }
            }
        }
        let m = lp.num_row_ as usize;
        lp.row_lower_.truncate(m);
        lp.row_upper_.truncate(m);
        lp.row_names_.truncate(m);
        self.rowsize.truncate(m);
        self.rowroot.truncate(m);
        self.row_dual_lower.truncate(m);
        self.row_dual_upper.truncate(m);
        self.impl_row_dual_lower.truncate(m);
        self.impl_row_dual_upper.truncate(m);
        self.row_dual_lower_source.truncate(m);
        self.row_dual_upper_source.truncate(m);
        self.col_impl_source_by_row.truncate(m);
        self.changed_row_flag.truncate(m);
        self.single_equation_checked.truncate(m);
        for i in 0..n {
            if self.col_lower_source[i] != -1 {
                self.col_lower_source[i] = rows[self.col_lower_source[i] as usize];
            }
            if self.col_upper_source[i] != -1 {
                self.col_upper_source[i] = rows[self.col_upper_source[i] as usize];
            }
        }
        for i in 0..m {
            if self.row_dual_lower_source[i] != -1 {
                self.row_dual_lower_source[i] = cols[self.row_dual_lower_source[i] as usize];
            }
            if self.row_dual_upper_source[i] != -1 {
                self.row_dual_upper_source[i] = cols[self.row_dual_upper_source[i] as usize];
            }
        }
        for set in &mut self.impl_row_dual_source_by_col {
            *set = set.iter().filter(|&&r| rows[r] != -1).map(|&r| rows[r] as usize).collect();
        }
        for set in &mut self.col_impl_source_by_row {
            *set = set.iter().filter(|&&c| cols[c] != -1).map(|&c| cols[c] as usize).collect();
        }
        self.implied_row_bounds.shrink(&rows, lp.num_row_);
        self.implied_dual_row_bounds.shrink(&cols, lp.num_col_);
        for (queue, map) in [
            (&mut self.singleton_columns, &cols),
            (&mut self.changed_col_indices, &cols),
            (&mut self.singleton_rows, &rows),
            (&mut self.changed_row_indices, &rows),
        ] {
            queue.retain_mut(|index| {
                *index = map[*index as usize];
                *index != -1
            });
        }
        for pair in &mut self.substitution_opportunities {
            // skip deleted elements
            if pair.0 == -1 {
                continue;
            }
            pair.0 = rows[pair.0 as usize];
            pair.1 = cols[pair.1 as usize];
        }
        self.substitution_opportunities.retain(|p| p.0 != -1 && p.1 != -1);
        self.equations = self
            .equations
            .iter()
            .filter_map(|&(size, r)| (rows[r] != -1).then_some((size, rows[r] as usize)))
            .collect();
        self.row_deleted = vec![false; m];
        self.col_deleted = vec![false; n];
        self.num_deleted_rows = 0;
        self.num_deleted_cols = 0;
        stack.compress_index_maps(&rows, &cols);
        for p in 0..self.a_value.len() {
            if self.a_value[p] == 0.0 {
                continue;
            }
            self.a_col[p] = cols[self.a_col[p] as usize];
            self.a_row[p] = rows[self.a_row[p] as usize];
        }
        if self.input.is_mip() {
            use crate::mip::{
                highs_conflict_pool::HighsConflictPool, highs_cut_pool::HighsCutPool, highs_domain::HighsDomain,
                highs_objective_function::HighsObjectiveFunction,
            };
            let mip = self.input.solver_mut();
            let options = self.options;
            mip.mipdata_mut().row_matrix_set = false;
            mip.mipdata_mut().progress.objective_function = HighsObjectiveFunction::new(mip.solver);
            mip.mipdata_mut().domains[0] = HighsDomain::new(mip.solver);
            let data = mip.mipdata_mut();
            data.cliquetable
                .rebuild(n as HighsInt, stack, &data.domains[0], &cols, &rows);
            self.presolve_clique_table.rebuild(&data.cliquetable);
            data.implications.rebuild(&data.domains[0], stack, &cols, &rows);
            *data.cutpools[0] = HighsCutPool::new(
                n as HighsInt,
                options.mip_pool_age_limit,
                options.mip_pool_soft_limit,
                0,
            );
            *data.conflictpools[0] =
                HighsConflictPool::new(5 * options.mip_pool_age_limit, options.mip_pool_soft_limit);
            data.debug_solution.shrink(&cols);
        }
        self.input.model_mut().set_matrix_dimensions();
        self.analysis_.reset_num_deleted();
    }

    pub(super) fn to_csc(&mut self) {
        let a = &mut self.input.model_mut().a_matrix_;
        a.format_ = MatrixFormat::kColwise;
        a.start_.clear();
        a.start_.push(0);
        let mut nnz = 0;
        for &size in &self.colsize {
            nnz += size;
            a.start_.push(nnz);
        }
        a.value_.resize(nnz as usize, 0.0);
        a.index_.resize(nnz as usize, 0);
        for p in 0..self.a_value.len() {
            if self.a_value[p] == 0.0 {
                continue;
            }
            let c = self.a_col[p] as usize;
            let i = (a.start_[c + 1] - self.colsize[c]) as usize;
            self.colsize[c] -= 1;
            a.index_[i] = self.a_row[p];
            a.value_[i] = self.a_value[p];
        }
    }

    fn move_cuts_to_pool(&mut self, stack: &HighsPostsolveStack) {
        use crate::util::highs_utils::fractionality;

        let cuts = stack.get_cut_rows();
        if cuts.is_empty() {
            return;
        }
        let small = self.options.small_matrix_value;
        let mut inds = Vec::with_capacity(self.model().num_col_ as usize);
        let mut vals = Vec::with_capacity(inds.capacity());
        for row in cuts {
            let r = row as usize;
            inds.clear();
            vals.clear();
            let mut integral = true;
            for nz in HighsTripletTreeSliceInOrder::new(
                &self.a_col,
                &self.a_value,
                &self.ar_left,
                &self.ar_right,
                self.rowroot[r],
            ) {
                inds.push(nz.index());
                vals.push(nz.value());
                integral &= matches!(
                    self.model().integrality_[nz.index() as usize],
                    HighsVarType::kInteger | HighsVarType::kImplicitInteger
                ) && fractionality(nz.value(), None) <= small;
            }
            let rhs = self.model().row_upper_[r];
            let (model, data) = self.input.solver_mut().model_and_data_mut();
            data.cutpools[0].insert_cut(
                model, &data.debug_solution, None, &mut inds, &mut vals, rhs, integral, true, false,
            );
            self.remove_row(r);
        }

        // shrink_problem would replace the pool we just populated.
        let lp = self.input.model_mut();
        let mut new_row_index = vec![-1; lp.num_row_ as usize];
        let mut n = 0;
        for (i, index) in new_row_index.iter_mut().enumerate() {
            if self.row_deleted[i] {
                continue;
            }
            *index = n as HighsInt;
            if n != i {
                lp.row_lower_[n] = lp.row_lower_[i];
                lp.row_upper_[n] = lp.row_upper_[i];
            }
            n += 1;
        }
        lp.num_row_ = n as HighsInt;
        lp.row_lower_.truncate(n);
        lp.row_upper_.truncate(n);
        lp.row_names_.resize(n, String::new());
        for (row, &value) in self.a_row.iter_mut().zip(&self.a_value) {
            if value != 0.0 {
                *row = new_row_index[*row as usize];
                debug_assert_ne!(*row, -1);
            }
        }
        self.input.solver_mut().mipdata_mut().implications.reindex_rows(n as HighsInt, &new_row_index);
    }

    pub(crate) fn run_mip(&mut self) -> HighsModelStatus {
        // Even with reductions off, return restart cuts to the pool before
        // perform_restart removes their postsolve indices.
        let mut stack = std::mem::take(&mut self.input.solver_mut().mipdata_mut().progress.post_solve_stack);
        let status = self.run(&mut stack);
        let data = self.input.solver_mut().mipdata_mut();
        data.presolve_status = self.presolve_status_;
        data.progress.post_solve_stack = stack;
        status
    }

    pub fn run(&mut self, stack: &mut HighsPostsolveStack) -> HighsModelStatus {
        use HighsModelStatus as M;
        use HighsPresolveStatus as P;
        self.presolve_status_ = P::kNotSet;
        let result = self.presolve(stack);
        self.analysis_
            .stop_presolve_rule_log(-1, self.num_deleted_rows, self.num_deleted_cols);
        let size = (self.model().num_row_, self.model().num_col_);
        self.analysis_
            .analyse_presolve_rule_log(true, self.num_deleted_rows, self.num_deleted_cols, size);
        match result {
            Result::kOk | Result::kStopped => (),
            Result::kPrimalInfeasible => {
                self.presolve_status_ = P::kInfeasible;
                return M::kInfeasible;
            }
            Result::kDualInfeasible => {
                self.presolve_status_ = P::kUnboundedOrInfeasible;
                return M::kUnboundedOrInfeasible;
            }
            Result::kOutOfMemory => {
                self.presolve_status_ = P::kOutOfMemory;
                return M::kMemoryLimit;
            }
            Result::kException => {
                self.presolve_status_ = P::kException;
                return M::kSolveError;
            }
        }
        let setup = !self.col_deleted.is_empty() || !self.row_deleted.is_empty();
        self.shrink_problem(stack);
        if self.input.is_mip() {
            let data = self.input.solver_mut().mipdata_mut();
            data.cliquetable.set_max_entries(self.colsize.iter().sum());
            data.domains[0].add_cutpool(&mut data.cutpools[0]);
            data.domains[0].add_conflict_pool(&mut data.conflictpools[0]);
            if data.num_restarts != 0 {
                self.move_cuts_to_pool(stack);
            }
        }
        if setup {
            self.to_csc();
        }
        self.analysis_.presolve_timer_stop(0);
        self.analysis_.report_presolve_timer();
        if self.model().num_col_ == 0 {
            if self.input.is_mip() {
                let (model, data) = self.input.solver_mut().model_and_data_mut();
                if model.offset_ > data.progress.upper_limit {
                    self.presolve_status_ = P::kInfeasible;
                    return M::kInfeasible;
                }
                data.progress.lower_bound = 0.0;
            } else if self.model().num_row_ != 0 && stack.num_reductions() < self.reduction_limit {
                self.presolve_status_ = P::kNotPresolved;
                return M::kNotset;
            }
            self.presolve_status_ = P::kReducedToEmpty;
            if self
                .model()
                .row_lower_
                .iter()
                .zip(&self.model().row_upper_)
                .any(|(&lo, &hi)| lo > self.primal_feastol || hi < -self.primal_feastol)
            {
                return M::kInfeasible;
            }
            return M::kOptimal;
        }
        self.presolve_status_ = if stack.num_reductions() > 0 {
            P::kReduced
        } else {
            P::kNotReduced
        };
        M::kNotset
    }
    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        self.presolve_status_
    }
    pub fn failed(&self) -> bool {
        matches!(
            self.presolve_status_,
            HighsPresolveStatus::kOutOfMemory
                | HighsPresolveStatus::kException
                | HighsPresolveStatus::kMatrixValueError
        )
    }
    pub fn presolve_test_substitute(
        &mut self,
        stack: &mut HighsPostsolveStack,
        substcol: HighsInt,
        staycol: HighsInt,
        offset: f64,
        scale: f64,
    ) -> Result {
        checked!(self.substitute(substcol as usize, staycol as usize, offset, scale, None));
        self.shrink_problem(stack);
        self.to_csc();
        Result::kOk
    }
    pub fn presolve_test_transform_column(
        &mut self,
        stack: &mut HighsPostsolveStack,
        col: HighsInt,
        scale: f64,
        constant: f64,
    ) -> Result {
        self.transform_column(stack, col as usize, scale, constant)
    }

    fn transform_column(&mut self, stack: &mut HighsPostsolveStack, c: usize, scale: f64, constant: f64) -> Result {
        let col = c as HighsInt;
        if self.input.is_mip() {
            self.input.solver_mut()
                .mipdata_mut()
                .implications
                .column_transformed(col, scale, constant);
        }
        let lp = self.model();
        if lp.integrality_[c] == HighsVarType::kInteger && lp.col_lower_[c] == 0.0 && lp.col_upper_[c] == 1.0 {
            self.eliminate_clique_col(col);
        }
        stack.linear_transform(col, scale, constant);
        if constant != 0.0 {
            let lp = self.input.model_mut();
            let (lo, hi) = (lp.col_lower_[c], lp.col_upper_[c]);
            lp.col_upper_[c] -= constant;
            lp.col_lower_[c] -= constant;
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.implied_row_bounds
                    .updated_var_lower(nz.index(), self.var_bounds(col), nz.value(), lo);
                self.implied_row_bounds
                    .updated_var_upper(nz.index(), self.var_bounds(col), nz.value(), hi);
            }
            let (lo, hi) = (self.impl_col_lower[c], self.impl_col_upper[c]);
            self.impl_col_lower[c] -= constant;
            self.impl_col_upper[c] -= constant;
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.implied_row_bounds.updated_impl_var_lower(
                    nz.index(),
                    self.var_bounds(col),
                    nz.value(),
                    lo,
                    self.col_lower_source[c],
                );
                self.implied_row_bounds.updated_impl_var_upper(
                    nz.index(),
                    self.var_bounds(col),
                    nz.value(),
                    hi,
                    self.col_upper_source[c],
                );
            }
        }
        // the scaling does not change the contributions to the implied row
        // bounds, but the implied bounds of the column's dual constraint
        self.implied_dual_row_bounds.sum_scaled(col, scale);
        let lp = self.input.model_mut();
        let bound_scale = 1.0 / scale;
        lp.col_lower_[c] *= bound_scale;
        lp.col_upper_[c] *= bound_scale;
        self.impl_col_lower[c] *= bound_scale;
        self.impl_col_upper[c] *= bound_scale;
        if scale < 0.0 {
            std::mem::swap(&mut lp.col_lower_[c], &mut lp.col_upper_[c]);
            std::mem::swap(&mut self.impl_col_lower[c], &mut self.impl_col_upper[c]);
            std::mem::swap(&mut self.col_lower_source[c], &mut self.col_upper_source[c]);
        }
        lp.offset_ += lp.col_cost_[c] * constant;
        lp.col_cost_[c] *= scale;
        let mut pos = self.colhead[c];
        while pos != -1 {
            let p = pos as usize;
            let r = self.a_row[p] as usize;
            let shift = self.a_value[p] * constant;
            self.a_value[p] *= scale;
            if lp.row_lower_[r] != -kHighsInf {
                lp.row_lower_[r] -= shift;
            }
            if lp.row_upper_[r] != kHighsInf {
                lp.row_upper_[r] -= shift;
            }
            pos = self.a_next[p];
        }
        if lp.integrality_[c] != HighsVarType::kContinuous {
            let (lo, hi) = (lp.col_lower_[c], lp.col_upper_[c]);
            checked!(self.change_col_bounds(c, lo, hi));
        }
        self.mark_changed_col(c);
        Result::kOk
    }

    fn scale_mip(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        if !self.input.is_mip() {
            return Result::kOk;
        }
        for r in 0..self.rowsize.len() {
            if self.row_deleted[r] || self.rowsize[r] < 1 {
                continue;
            }
            let positions = self.get_row_positions(r);
            let mut max = 0.0f64;
            for &p in &positions {
                if self.model().integrality_[self.a_col[p] as usize] == HighsVarType::kContinuous {
                    max = max.max(self.a_value[p].abs());
                }
            }
            if max == 0.0 {
                continue;
            }
            let mut scale = (-max.log2()).round().exp2();
            if scale == 1.0 {
                continue;
            }
            if self.model().row_upper_[r] == kHighsInf {
                scale = -scale;
            }
            self.scale_stored_row(r, positions, scale, false);
        }
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] || self.colsize[c] < 1 || self.model().integrality_[c] != HighsVarType::kContinuous {
                continue;
            }
            let max = self.get_column_vector(c).fold(0.0f64, |m, nz| m.max(nz.value().abs()));
            let scale = (-max.log2()).round().exp2();
            if scale != 1.0 {
                checked!(self.transform_column(stack, c, scale, 0.0));
            }
        }
        Result::kOk
    }

    pub(super) fn scale_stored_row(&mut self, r: usize, positions: Vec<usize>, scale: f64, integral: bool) {
        let small = self.options.small_matrix_value;
        let lp = self.input.model_mut();
        lp.row_upper_[r] *= scale;
        lp.row_lower_[r] *= scale;
        self.impl_row_dual_lower[r] /= scale;
        self.impl_row_dual_upper[r] /= scale;
        self.row_dual_lower[r] /= 1.0f64.copysign(scale);
        self.row_dual_upper[r] /= 1.0f64.copysign(scale);
        for &p in &positions {
            self.a_value[p] *= scale;
        }
        self.implied_row_bounds.sum_scaled(r as HighsInt, scale);
        if scale < 0.0 {
            std::mem::swap(&mut self.row_dual_lower[r], &mut self.row_dual_upper[r]);
            std::mem::swap(&mut self.impl_row_dual_lower[r], &mut self.impl_row_dual_upper[r]);
            std::mem::swap(&mut self.row_dual_lower_source[r], &mut self.row_dual_upper_source[r]);
            std::mem::swap(&mut lp.row_lower_[r], &mut lp.row_upper_[r]);
        }
        for p in positions {
            if self.a_value[p].abs() <= small {
                self.unlink(p);
            }
        }
        if integral {
            let upper = self.model().row_upper_[r];
            if upper != kHighsInf {
                self.change_row_upper(r, (upper + self.primal_feastol).floor(), false);
            }
            let lower = self.model().row_lower_[r];
            if lower != -kHighsInf {
                self.change_row_lower(r, (lower - self.primal_feastol).ceil(), false);
            }
        }
    }

    pub(super) fn check_time_limit(&self) -> Result {
        if self.timer.as_ref().is_some_and(|timer| timer.read(0) >= self.options.time_limit) {
            Result::kStopped
        } else {
            Result::kOk
        }
    }

    /// The time check of `runProbing`: `timer->read() > time_limit`.
    pub(super) fn probing_time_limit_reached(&self) -> bool {
        self.timer.as_ref().is_some_and(|timer| timer.read(0) > self.options.time_limit)
    }

    pub(super) fn check_limits(&self, stack: &HighsPostsolveStack) -> Result {
        let n = stack.num_reductions();
        if n & 1023 == 0 {
            checked!(self.check_time_limit());
        }
        if n >= self.reduction_limit {
            Result::kStopped
        } else {
            Result::kOk
        }
    }

    pub(super) fn start_rule(&mut self, rule: HighsInt) -> bool {
        let on = self.analysis_.logging_on_;
        if on {
            self.analysis_
                .start_presolve_rule_log(rule, self.num_deleted_rows, self.num_deleted_cols);
        }
        on
    }
    pub(super) fn stop_rule(&mut self, rule: HighsInt, on: bool) {
        self.analysis_.logging_on_ = on;
        if on {
            self.analysis_
                .stop_presolve_rule_log(rule, self.num_deleted_rows, self.num_deleted_cols);
        }
    }

    fn presolve(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let options = self.options;
        let mip = self.input.is_mip();
        let lp = self.input.model_mut();
        if lp.sense_ == ObjSense::kMaximize {
            for cost in &mut lp.col_cost_ {
                *cost = -*cost;
            }
            lp.offset_ = -lp.offset_;
            lp.sense_ = ObjSense::kMinimize;
        }
        for c in 0..lp.num_col_ as usize {
            if mip && lp.integrality_[c] != HighsVarType::kContinuous {
                lp.col_lower_[c] = (lp.col_lower_[c] - self.primal_feastol).ceil();
                lp.col_upper_[c] = (lp.col_upper_[c] + self.primal_feastol).floor();
            }
            if lp.col_lower_[c] > lp.col_upper_[c] {
                return Result::kPrimalInfeasible;
            }
        }
        for r in 0..lp.num_row_ as usize {
            if lp.row_lower_[r] > lp.row_upper_[r] {
                return Result::kPrimalInfeasible;
            }
        }
        if !options.presolve_off
            && !mip
            && options.presolve_rule_test == 0
            && self.allow_rule_[kPresolveRuleInitialSweep as usize]
        {
            let on = self.start_rule(kPresolveRuleInitialSweep as HighsInt);
            let mut sweep = HPresolveInitialSweep {
                lp_: self.input.model_mut(),
                dual_feastol_: options.dual_feasibility_tolerance,
                allow_rule_: &self.allow_rule_,
                primal_feastol_: self.primal_feastol,
                num_deleted_cols_: 0,
                num_deleted_rows_: 0,
            };
            let result = sweep.run(stack);
            self.num_deleted_cols = sweep.num_deleted_cols_;
            self.num_deleted_rows = sweep.num_deleted_rows_;
            self.stop_rule(kPresolveRuleInitialSweep as HighsInt, on);
            checked!(result);
            checked!(self.check_limits(stack));
        }
        if !self.ok_setup_presolve_data_structures() {
            return Result::kOutOfMemory;
        }
        // initialize substitution opportunities
        self.setup_substitution_opportunities();
        if options.presolve_off {
            return self.scale_mip(stack);
        }
        if options.presolve_rule_test != 0 {
            checked!(self.presolve_rule_test(stack, options.presolve_rule_test));
            return self.scale_mip(stack);
        }
        for r in 0..self.rowsize.len() {
            if self.row_deleted[r] {
                continue;
            }
            checked!(self.row_presolve(stack, r));
            self.changed_row_flag[r] = false;
        }
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] {
                continue;
            }
            checked!(self.col_presolve(stack, c));
            self.changed_col_flag[c] = false;
        }
        checked!(self.check_limits(stack));
        let mut parallel_calls = 0;
        let mut try_sparsify = !self.may_require_basis_postsolve_;
        let mut try_probing = self.input.is_mip();
        let mut try_fm = self.input.is_mip();
        let mut num_cliques_before_probing: HighsInt = -1;
        let mut domcol_after_probing_called = false;
        let mut dependent_equations_called = self.input.is_mip();
        loop {
            checked!(self.fast_presolve_loop(stack));
            self.store_current_problem_size();
            if self.input.is_mip() {
                checked!(self.apply_conflict_graph_substitutions(stack, false));
            }
            if try_fm && self.allow_rule_[kPresolveRuleFourierMotzkin as usize] {
                checked!(self.fourier_motzkin(stack));
                try_fm = false;
            }
            if self.reduced_to_empty() {
                break;
            }
            if self.allow_rule_[kPresolveRuleAggregator as usize] {
                checked!(self.aggregator(stack));
            }
            if self.problem_size_reduction() > 0.05 {
                continue;
            }
            if try_sparsify && self.allow_rule_[kPresolveRuleSparsify as usize] {
                let nz = self.a_value.len() - self.freeslots.len();
                checked!(self.sparsify(stack));
                if self.a_value.len() - self.freeslots.len() < nz {
                    checked!(self.fast_presolve_loop(stack));
                }
                try_sparsify = false;
            }
            if self.allow_rule_[kPresolveRuleParallelRowsAndCols as usize] && parallel_calls < 5 {
                checked!(self.shrink_if_half_deleted(stack));
                self.store_current_problem_size();
                checked!(self.detect_parallel_rows_and_cols(stack));
                parallel_calls += 1;
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            checked!(self.fast_presolve_loop(stack));
            if self.input.is_mip() {
                checked!(self.strengthen_inequalities(stack));
            }
            checked!(self.fast_presolve_loop(stack));
            if self.input.is_mip() && num_cliques_before_probing == -1 {
                num_cliques_before_probing = self.input.solver().mipdata().cliquetable.num_cliques();
                self.store_current_problem_size();
                checked!(self.dominated_columns(stack));
                if self.problem_size_reduction() > 0.0 {
                    checked!(self.fast_presolve_loop(stack));
                }
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            if self.input.is_mip() && self.allow_rule_[kPresolveRuleEnumeration as usize] {
                self.store_current_problem_size();
                checked!(self.run_probing(stack, true));
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            if try_probing && self.allow_rule_[kPresolveRuleProbing as usize] {
                for c in 0..self.colsize.len() {
                    checked!(self.convert_implied_integer(c));
                }
                self.store_current_problem_size();
                checked!(self.run_probing(stack, false));
                try_probing = self.probing_contingent > self.num_probed
                    && (self.problem_size_reduction() > 1.0 || self.probing_early_abort);
                try_sparsify = true;
                if self.problem_size_reduction() > 0.05 || try_probing {
                    continue;
                }
                checked!(self.fast_presolve_loop(stack));
            }
            if !dependent_equations_called {
                checked!(self.shrink_if_half_deleted(stack));
                self.store_current_problem_size();
                if self.allow_rule_[kPresolveRuleDependentEquations as usize] {
                    self.remove_dependent_equations(stack);
                    dependent_equations_called = true;
                }
                // removeDependentFreeCols returns kOk without changing anything.
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            if self.input.is_mip()
                && self.input.solver().mipdata().cliquetable.num_cliques() > num_cliques_before_probing
                && !domcol_after_probing_called
            {
                domcol_after_probing_called = true;
                self.store_current_problem_size();
                checked!(self.dominated_columns(stack));
                if self.problem_size_reduction() > 0.0 {
                    checked!(self.fast_presolve_loop(stack));
                }
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            break;
        }
        self.scale_mip(stack)
    }

    fn shrink_if_half_deleted(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        if self.num_deleted_cols >= self.model().num_col_ / 2 || self.num_deleted_rows >= self.model().num_row_ / 2 {
            self.shrink_problem(stack);
            self.to_csc();
            if !self.ok_from_csc() {
                return Result::kOutOfMemory;
            }
        }
        Result::kOk
    }

    fn reduced_to_empty(&self) -> bool {
        self.num_deleted_cols == self.model().num_col_ && self.num_deleted_rows == self.model().num_row_
    }

    fn store_current_problem_size(&mut self) {
        self.old_num_col = self.model().num_col_ - self.num_deleted_cols;
        self.old_num_row = self.model().num_row_ - self.num_deleted_rows;
    }

    /// `std::max(rowReduction, colReduction)`: NaN in the row reduction (no
    /// rows left) is returned as it is, as in C++.
    fn problem_size_reduction(&self) -> f64 {
        let col_reduction = 100.0
            * (self.old_num_col - (self.model().num_col_ - self.num_deleted_cols)) as f64
            / self.old_num_col as f64;
        let row_reduction = 100.0
            * (self.old_num_row - (self.model().num_row_ - self.num_deleted_rows)) as f64
            / self.old_num_row as f64;
        if row_reduction < col_reduction { col_reduction } else { row_reduction }
    }

    pub(super) fn remove_row_singletons(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let mut i = 0;
        while i < self.singleton_rows.len() {
            let r = self.singleton_rows[i] as usize;
            i += 1;
            if !self.row_deleted[r] && self.rowsize[r] <= 1 {
                checked!(self.row_presolve(stack, r));
            }
        }
        self.singleton_rows.clear();
        Result::kOk
    }

    pub(super) fn remove_doubleton_equations(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        use std::ops::Bound::{Excluded, Unbounded};
        let mut from = Unbounded;
        while let Some(&key) = self.equations.range((from, Unbounded)).next() {
            if key.0 > 2 {
                break;
            }
            checked!(self.row_presolve(stack, key.1));
            from = if self.row_deleted[key.1] {
                Unbounded
            } else {
                Excluded(key)
            };
        }
        Result::kOk
    }

    fn fast_presolve_loop(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        loop {
            self.store_current_problem_size();
            checked!(self.remove_row_singletons(stack));
            for row in std::mem::take(&mut self.changed_row_indices) {
                let r = row as usize;
                if self.row_deleted[r] {
                    continue;
                }
                checked!(self.row_presolve(stack, r));
                self.changed_row_flag[r] = self.row_deleted[r];
            }
            checked!(self.remove_doubleton_equations(stack));
            let mut i = 0;
            while i < self.singleton_columns.len() {
                let c = self.singleton_columns[i] as usize;
                i += 1;
                if !self.col_deleted[c] {
                    checked!(self.col_presolve(stack, c));
                }
            }
            self.singleton_columns
                .retain(|&c| !self.col_deleted[c as usize] && self.colsize[c as usize] <= 1);
            for col in std::mem::take(&mut self.changed_col_indices) {
                let c = col as usize;
                if self.col_deleted[c] {
                    continue;
                }
                checked!(self.col_presolve(stack, c));
                self.changed_col_flag[c] = self.col_deleted[c];
            }
            if !(self.problem_size_reduction() > 0.01) {
                break;
            }
        }
        Result::kOk
    }

    pub(super) fn column_cursor(&self, c: usize) -> ListCursor {
        ListCursor::new(self.colhead[c])
    }
    pub(super) fn next_column_entry(&self, cursor: &mut ListCursor) -> Option<HighsSliceNonzero> {
        let p = cursor.next(&self.a_next)?;
        Some(HighsSliceNonzero { index_: self.a_row[p], value_: self.a_value[p] })
    }
    pub(super) fn get_column_vector(&self, c: usize) -> HighsTripletListSlice<'_> {
        HighsTripletListSlice::new(&self.a_row, &self.a_value, &self.a_next, self.colhead[c])
    }
    pub(super) fn get_row_vector(&self, r: usize) -> HighsTripletTreeSlicePreOrder<'_> {
        HighsTripletTreeSlicePreOrder::new(
            &self.a_col,
            &self.a_value,
            &self.ar_left,
            &self.ar_right,
            self.rowroot[r],
        )
    }
    pub(super) fn get_row_positions(&self, r: usize) -> Vec<usize> {
        let mut it = HighsTripletTreeSliceInOrder::new(
            &self.a_col,
            &self.a_value,
            &self.ar_left,
            &self.ar_right,
            self.rowroot[r],
        );
        let mut positions = Vec::with_capacity(self.rowsize[r] as usize);
        while it.next().is_some() {
            positions.push(it.position() as usize);
        }
        positions
    }
    /// `reinsertEquation(row)`: `old_size` is the size the row was stored
    /// with in the equation set.
    pub(super) fn reinsert_equation(&mut self, r: usize, old_size: HighsInt) {
        if old_size != self.rowsize[r] && self.equations.remove(&(old_size, r)) {
            self.equations.insert((self.rowsize[r], r));
        }
    }
    pub(super) fn mark_row_deleted(&mut self, r: usize) {
        self.equations.remove(&(self.rowsize[r], r));
        self.reset_single_equation_checked(r);
        self.changed_row_flag[r] = true;
        self.row_deleted[r] = true;
        self.num_deleted_rows += 1;
    }
    pub(super) fn remove_row(&mut self, r: usize) {
        self.mark_row_deleted(r);
        for p in self.get_row_positions(r) {
            self.unlink(p);
        }
    }
    fn probe_single_equation(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        positions: &[usize],
        bin: usize,
    ) -> Result {
        let row = r as HighsInt;
        let bin_col = self.a_col[bin];
        let bin_coef = self.a_value[bin];
        // Substituting a column can invalidate the implied bounds of later columns.
        let bounds: Vec<_> = positions.iter().map(|&p| {
            let col = self.a_col[p];
            (self.implied_row_bounds.get_impl_var_lower(row, self.var_bounds(col)), self.implied_row_bounds.get_impl_var_upper(row, self.var_bounds(col)))
        }).collect();
        for (&p, (lower, upper)) in positions.iter().zip(bounds) {
            let col = self.a_col[p];
            if col == bin_col {
                continue;
            }
            // Avoid cascading clique fixings while traversing the stored row.
            self.eliminate_clique_col(col);
            let c = col as usize;
            let fixed = self.model().col_lower_[c];
            if fixed == self.model().col_upper_[c] {
                stack.removed_fixed_col(col, fixed, 0., []);
                checked!(self.remove_fixed_col(c, fixed));
                continue;
            }
            let same_sign = bin_coef.is_sign_negative() == self.a_value[p].is_sign_negative();
            let bound = if same_sign { upper } else { lower };
            let scale = if same_sign { lower - upper } else { -(lower - upper) };
            let offset = bound - self.model().col_lower_[bin_col as usize] * scale;
            stack.doubleton_equation(-1, col, bin_col, 1., -scale, offset, lower, upper, 0., false, false, RowType::kEq, []);
            checked!(self.substitute(c, bin_col as usize, offset, scale, None));
        }
        self.remove_row(r);
        checked!(self.check_limits(stack));
        self.remove_row_singletons(stack)
    }

    fn presolve_integer_equation(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        use crate::util::highs_integers::HighsIntegers;
        use crate::util::highs_utils::fractionality;

        let mut positions = self.get_row_positions(r);
        let small = self.options.small_matrix_value;
        let lo = self.implied_row_bounds.get_sum_lower(r as HighsInt, 0.);
        let hi = self.implied_row_bounds.get_sum_upper(r as HighsInt, 0.);
        let rhs = self.model().row_upper_[r];
        // A unit-width integer spanning half the activity range forces all other terms to their endpoints.
        if lo != -kHighsInf && hi != kHighsInf && (lo + hi - 2. * rhs).abs() <= small {
            let magnitude = (hi - rhs).abs();
            for &p in &positions {
                let c = self.a_col[p] as usize;
                if (self.a_value[p].abs() - magnitude).abs() <= small
                    && self.model().integrality_[c] == HighsVarType::kInteger
                    && (self.model().col_upper_[c] - self.model().col_lower_[c] - 1.).abs() <= self.primal_feastol
                {
                    return self.probe_single_equation(stack, r, &positions, p);
                }
            }
        }
        // rowsizeInteger + rowsizeImplInt >= rowsize - 1, with
        // rowsizeInteger + rowsizeImplInt != 0
        let num_continuous = positions
            .iter()
            .filter(|&&p| self.model().integrality_[self.a_col[p] as usize] == HighsVarType::kContinuous)
            .count();
        if num_continuous > 1 || num_continuous == positions.len() {
            return Result::kOk;
        }
        let mut continuous_col = -1;
        let mut continuous_coef = 0.0;
        let mut values = Vec::with_capacity(positions.len());
        for &p in &positions {
            if self.model().integrality_[self.a_col[p] as usize] == HighsVarType::kContinuous {
                continuous_coef = self.a_value[p];
                continuous_col = self.a_col[p];
                continue;
            }
            values.push(self.a_value[p]);
        }
        if continuous_coef != 0.0 {
            values.push(self.model().row_upper_[r]);
            let int_scale = HighsIntegers::integral_scale(&values, small, small);
            if int_scale != 0. && int_scale <= 1e3 {
                let scale = 1.0 / (continuous_coef * int_scale).abs();
                if scale != 1.0 {
                    // transform continuous column x to implicit integer z with x = scale * z
                    let c = continuous_col as usize;
                    checked!(self.transform_column(stack, c, scale, 0.0));
                    checked!(self.convert_implied_integer_checked(c, true));
                    if int_scale != 1.0 {
                        self.scale_stored_row(r, positions, int_scale, true);
                    }
                }
            }
            return Result::kOk;
        }
        let mut scale = HighsIntegers::integral_scale(&values, small, small);
        if scale == 0. || scale > 1e3 {
            return Result::kOk;
        }
        let rhs = self.model().row_upper_[r] * scale;
        if fractionality(rhs, None) > self.primal_feastol {
            return Result::kPrimalInfeasible;
        }
        let rhs = rhs.round();

        // If just one coefficient breaks the common divisor of the others,
        // its variable has a fixed residue modulo that divisor.
        let mut candidate = None;
        let mut d = 0;
        for (i, &value) in values.iter().enumerate() {
            let gcd = HighsIntegers::gcd((scale * value).round().abs() as i64, d);
            if gcd == 1 {
                if candidate.is_some() {
                    candidate = None;
                    break;
                }
                candidate = Some(i);
            } else {
                d = gcd;
            }
        }
        if let Some(i) = candidate {
            let col = self.a_col[positions[i]];
            let c = col as usize;
            let divisor = d as f64;
            let epsilon = self.input.solver().mipdata().progress.epsilon;
            if fractionality(rhs / divisor, None) <= epsilon {
                checked!(self.transform_column(stack, c, divisor, 0.));
            } else {
                let a = HighsIntegers::mod_i64((scale * values[i]).round() as i64, d);
                let inverse = HighsIntegers::modular_inverse(a, d);
                let b = HighsIntegers::mod_f64(inverse as f64 * rhs, divisor);
                let lower = ((self.model().col_lower_[c] - b) / divisor - self.primal_feastol).ceil();
                let upper = ((self.model().col_upper_[c] - b) / divisor + self.primal_feastol).floor();
                if lower == upper {
                    let fixed = lower * divisor + b;
                    checked!(self.change_col_bounds(c, fixed, fixed));
                    stack.removed_fixed_col(
                        col,
                        fixed,
                        self.model().col_cost_[c],
                        self.get_column_vector(c).map(|nz| (nz.index(), nz.value())),
                    );
                    checked!(self.remove_fixed_col(c, fixed));
                    positions.remove(i);
                } else {
                    checked!(self.transform_column(stack, c, divisor, b));
                }
            }
            scale /= divisor;
        }
        if scale != 1. {
            self.scale_stored_row(r, positions, scale, true);
        }
        Result::kOk
    }

    /// `checkRedundantBounds` of `rowPresolve`: a column singleton whose
    /// bound is implied by the row loses the bound.
    fn check_redundant_bounds(&mut self, col: HighsInt, _row: HighsInt) -> Result {
        let c = col as usize;
        debug_assert!(self.model().col_cost_[c] != 0.0);
        if self.colsize[c] != 1 {
            return Result::kOk;
        }
        if self.model().col_cost_[c] > 0. {
            if self.model().col_lower_[c] > self.impl_col_lower[c] - self.primal_feastol {
                checked!(self.change_col_lower(c, -kHighsInf));
            }
        } else if self.model().col_upper_[c] < self.impl_col_upper[c] + self.primal_feastol {
            checked!(self.change_col_upper(c, kHighsInf));
        }
        Result::kOk
    }

    pub(super) fn row_presolve(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let row = r as HighsInt;
        let lo = self.implied_row_bounds.get_sum_lower(row, 0.0);
        let hi = self.implied_row_bounds.get_sum_upper(row, 0.0);
        let (lower, upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        if lo > upper + self.primal_feastol || hi < lower - self.primal_feastol {
            return Result::kPrimalInfeasible;
        }
        let tol = self.options.dual_feasibility_tolerance;
        if (self.impl_row_dual_lower[r] > tol && lower == -kHighsInf)
            || (self.impl_row_dual_upper[r] < -tol && upper == kHighsInf)
        {
            return Result::kDualInfeasible;
        }
        if self.rowsize[r] == 1 {
            let on = self.start_rule(kPresolveRuleSingletonRow as HighsInt);
            let p = self.rowroot[r] as usize;
            let (col, val) = (self.a_col[p], self.a_value[p]);
            let c = col as usize;
            self.remove_row(r);
            let lp = self.input.model_mut();
            match compute_singleton_row_bounds(
                val,
                lower,
                upper,
                lp.col_lower_[c],
                lp.col_upper_[c],
                self.primal_feastol,
                lp.integrality_[c] != HighsVarType::kContinuous,
            ) {
                SingletonRowResult::kPrimalInfeasible => return Result::kPrimalInfeasible,
                SingletonRowResult::kRedundant => stack.redundant_row(row),
                SingletonRowResult::kBoundsTightened {
                    lb,
                    ub,
                    lower_tightened,
                    upper_tightened,
                } => {
                    stack.singleton_row(row, col, val, lower_tightened, upper_tightened);
                    if lower_tightened {
                        checked!(self.change_col_bound(c, lb, true));
                    }
                    if lb == ub {
                        stack.removed_fixed_col(
                            col,
                            lb,
                            self.model().col_cost_[c],
                            self.get_column_vector(c).map(|v| (v.index(), v.value())),
                        );
                        checked!(self.remove_fixed_col(c, lb));
                    } else if upper_tightened {
                        checked!(self.change_col_bound(c, ub, false));
                    }
                    if !self.col_deleted[c] && self.colsize[c] == 0 {
                        checked!(self.col_presolve(stack, c));
                    }
                }
            }
            self.stop_rule(kPresolveRuleSingletonRow as HighsInt, on);
            return self.check_limits(stack);
        }
        if lo >= lower - self.primal_feastol && hi <= upper + self.primal_feastol {
            let rule = if self.rowsize[r] == 0 {
                kPresolveRuleEmptyRow
            } else {
                kPresolveRuleRedundantRow
            };
            let on = self.start_rule(rule as HighsInt);
            stack.redundant_row(row);
            self.remove_row(r);
            self.stop_rule(rule as HighsInt, on);
            return self.check_limits(stack);
        }
        if self.input.is_mip() {
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                let c = self.a_col[p] as usize;
                let v = self.a_value[p];
                if self.model().integrality_[c] == HighsVarType::kContinuous
                    || self.model().col_upper_[c] != self.model().col_lower_[c] + 1.0
                {
                    continue;
                }
                for dir in [1.0, -1.0] {
                    let (lb, ub) = (self.model().col_lower_[c], self.model().col_upper_[c]);
                    let offset = v.abs() * (HighsCDouble::from(ub) - HighsCDouble::from(lb));
                    let (bound, side) = if dir > 0.0 {
                        (self.implied_row_bounds.get_sum_upper_orig(row, -offset), lower)
                    } else {
                        (self.implied_row_bounds.get_sum_lower_orig(row, offset), upper)
                    };
                    if dir * bound >= dir * side - self.primal_feastol {
                        continue;
                    }
                    if dir * v > 0.0 {
                        checked!(self.change_col_bound(c, lb + 1.0, true));
                    } else {
                        checked!(self.change_col_bound(c, ub - 1.0, false));
                    }
                }
            }
            if self.implied_row_bounds.get_sum_lower(row, 0.0) >= lower - self.primal_feastol
                && self.implied_row_bounds.get_sum_upper(row, 0.0) <= upper + self.primal_feastol
            {
                stack.redundant_row(row);
                self.remove_row(r);
                return self.check_limits(stack);
            }
        }
        // Store original bounds
        let (orig_row_lower, orig_row_upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        // Convert to equality constraint and record for dual postsolve
        if !self.is_equation_row(row) {
            if self.is_implied_equation_at_lower(row) {
                // save source before changeRowUpper resets it
                let dual_lower_source_col = self.row_dual_lower_source[r];
                let side = self.model().row_lower_[r];
                self.change_row_upper(r, side, false);
                stack.implied_equation(row, true, self.get_row_vector(r).map(|nz| (nz.index(), nz.value())));
                if !self.input.is_mip() {
                    checked!(self.check_redundant_bounds(dual_lower_source_col, row));
                }
            } else if self.is_implied_equation_at_upper(row) {
                // save source before changeRowLower resets it
                let dual_upper_source_col = self.row_dual_upper_source[r];
                let side = self.model().row_upper_[r];
                self.change_row_lower(r, side, false);
                stack.implied_equation(row, false, self.get_row_vector(r).map(|nz| (nz.index(), nz.value())));
                if !self.input.is_mip() {
                    checked!(self.check_redundant_bounds(dual_upper_source_col, row));
                }
            }
        }
        let kind = if orig_row_lower == orig_row_upper {
            RowType::kEq
        } else if orig_row_upper != kHighsInf {
            RowType::kLeq
        } else {
            RowType::kGeq
        };
        let (lower, upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        if self.rowsize[r] == 2 && lower == upper && self.allow_rule_[kPresolveRuleDoubletonEquation as usize] {
            return self.doubleton_eq(stack, r, kind);
        }
        if self.input.is_mip() {
            if lower == upper {
                checked!(self.presolve_integer_equation(stack, r));
            } else {
                checked!(self.tighten_mip_row(stack, r));
            }
            if self.row_deleted[r] {
                return Result::kOk;
            }
        }
        let (lower, upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        if self.allow_rule_[kPresolveRuleForcingRow as usize] {
            let positions = self.get_row_positions(r);
            let (mut min, mut max) = (kHighsInf, -kHighsInf);
            for &p in &positions {
                let val = self.a_value[p].abs();
                min = min.min(val);
                max = max.max(val);
            }
            let dynamism = HighsCDouble::from(max) / HighsCDouble::from(min);
            let tol = (self.primal_feastol / dynamism).to_f64().max(f64::EPSILON);
            for (dir, side, bound, kind) in [
                (
                    1.,
                    lower,
                    self.implied_row_bounds.get_sum_upper_orig(row, 0.),
                    RowType::kGeq,
                ),
                (
                    -1.,
                    upper,
                    self.implied_row_bounds.get_sum_lower_orig(row, 0.),
                    RowType::kLeq,
                ),
            ] {
                if dir * side == -kHighsInf
                    || dir * bound == kHighsInf
                    || (HighsCDouble::from(side) - HighsCDouble::from(bound)).abs() > tol
                {
                    continue;
                }
                if !positions.iter().all(|&p| {
                    let c = self.a_col[p] as usize;
                    if dir * self.a_value[p] > 0. {
                        self.model().col_upper_[c] <= self.impl_col_upper[c]
                    } else {
                        self.model().col_lower_[c] >= self.impl_col_lower[c]
                    }
                }) {
                    continue;
                }
                let on = self.start_rule(kPresolveRuleForcingRow as HighsInt);
                stack.forcing_row(
                    row,
                    positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
                    side,
                    kind,
                );
                // Keep the entries for fixed-column postsolve but don't queue this row as a singleton.
                self.mark_row_deleted(r);
                for p in positions {
                    checked!(self.fix_col_to_bound(stack, self.a_col[p] as usize, dir * self.a_value[p] < 0.));
                }
                stack.redundant_row(row);
                checked!(self.remove_row_singletons(stack));
                self.stop_rule(kPresolveRuleForcingRow as HighsInt, on);
                return self.check_limits(stack);
            }
        }
        checked!(self.update_col_implied_bounds(stack, row));
        self.extract_var_bounds(r);
        self.check_limits(stack)
    }

    /// The bounds of the row dual `row` as a term of the column sums of
    /// `impliedDualRowBounds`.
    pub(super) fn dual_bounds(&self, row: HighsInt) -> VarBounds {
        let r = row as usize;
        VarBounds {
            lower: self.row_dual_lower[r],
            upper: self.row_dual_upper[r],
            implied_lower: self.impl_row_dual_lower[r],
            implied_upper: self.impl_row_dual_upper[r],
            lower_source: self.row_dual_lower_source[r],
            upper_source: self.row_dual_upper_source[r],
        }
    }

    /// `isLowerImplied(col, implLower)`.
    pub(super) fn is_lower_implied_by(&self, col: HighsInt, impl_lower: f64) -> bool {
        let lower = self.model().col_lower_[col as usize];
        lower == -kHighsInf || impl_lower >= lower - self.primal_feastol
    }

    /// `isUpperImplied(col, implUpper)`.
    pub(super) fn is_upper_implied_by(&self, col: HighsInt, impl_upper: f64) -> bool {
        let upper = self.model().col_upper_[col as usize];
        upper == kHighsInf || impl_upper <= upper + self.primal_feastol
    }

    /// `isLowerStrictlyImplied(col, tolerance)`.
    fn is_lower_strictly_implied(&self, col: HighsInt, tolerance: f64) -> bool {
        let c = col as usize;
        let lower = self.model().col_lower_[c];
        lower == -kHighsInf || self.impl_col_lower[c] > lower + tolerance
    }

    /// `isUpperStrictlyImplied(col, tolerance)`.
    fn is_upper_strictly_implied(&self, col: HighsInt, tolerance: f64) -> bool {
        let c = col as usize;
        let upper = self.model().col_upper_[c];
        upper == kHighsInf || self.impl_col_upper[c] < upper - tolerance
    }

    /// `isStrictlyImpliedForDual(col, isLowerBound)`.
    fn is_strictly_implied_for_dual(&self, col: HighsInt, is_lower_bound: bool) -> bool {
        let implied_margin = if self.colsize[col as usize] != 1 {
            self.primal_feastol
        } else {
            -self.primal_feastol
        };
        if is_lower_bound {
            self.is_lower_strictly_implied(col, implied_margin)
        } else {
            self.is_upper_strictly_implied(col, implied_margin)
        }
    }

    /// `isImpliedFree(col)`.
    pub(super) fn is_implied_free(&self, col: HighsInt) -> bool {
        self.is_lower_implied(col) && self.is_upper_implied(col)
    }

    /// `isEquation(row)`.
    pub(super) fn is_equation_row(&self, row: HighsInt) -> bool {
        let lp = self.model();
        lp.row_lower_[row as usize] == lp.row_upper_[row as usize]
    }

    /// `isDualImpliedFree(row)`.
    pub(super) fn is_dual_implied_free(&self, row: HighsInt) -> bool {
        self.is_equation_row(row) || self.is_dual_implied_leq(row) || self.is_dual_implied_geq(row)
    }

    /// `isDualImpliedLeq(row)`.
    fn is_dual_implied_leq(&self, row: HighsInt) -> bool {
        self.is_dual_implied_leq_by(row, self.impl_row_dual_upper[row as usize])
    }

    /// `isDualImpliedLeq(row, implUpper)`.
    fn is_dual_implied_leq_by(&self, row: HighsInt, impl_upper: f64) -> bool {
        self.model().row_upper_[row as usize] != kHighsInf && impl_upper <= self.options.dual_feasibility_tolerance
    }

    /// `isDualImpliedGeq(row)`.
    fn is_dual_implied_geq(&self, row: HighsInt) -> bool {
        self.is_dual_implied_geq_by(row, self.impl_row_dual_lower[row as usize])
    }

    /// `isDualImpliedGeq(row, implLower)`.
    fn is_dual_implied_geq_by(&self, row: HighsInt, impl_lower: f64) -> bool {
        self.model().row_lower_[row as usize] != -kHighsInf && impl_lower >= -self.options.dual_feasibility_tolerance
    }

    /// `dualImpliedFreeGetRhsAndRowType(row, rhs, rowType,
    /// relaxRowDualBounds)`: returns `(rhs, rowType)`.
    pub(super) fn dual_implied_free_get_rhs_and_row_type(
        &mut self,
        row: HighsInt,
        relax_row_dual_bounds: bool,
    ) -> (f64, RowType) {
        debug_assert!(self.is_dual_implied_free(row));
        let r = row as usize;
        if self.is_equation_row(row) {
            (self.model().row_upper_[r], RowType::kEq)
        } else if self.is_dual_implied_leq(row) {
            let rhs = self.model().row_upper_[r];
            if relax_row_dual_bounds {
                self.change_row_dual_upper(row, kHighsInf);
            }
            (rhs, RowType::kLeq)
        } else {
            let rhs = self.model().row_lower_[r];
            if relax_row_dual_bounds {
                self.change_row_dual_lower(row, -kHighsInf);
            }
            (rhs, RowType::kGeq)
        }
    }

    /// `isImpliedEquationAtLower(row)`.
    pub(super) fn is_implied_equation_at_lower(&self, row: HighsInt) -> bool {
        self.is_implied_equation_at_lower_by(row, self.impl_row_dual_lower[row as usize])
    }

    /// `isImpliedEquationAtLower(row, implDualLower)`.
    fn is_implied_equation_at_lower_by(&self, row: HighsInt, impl_dual_lower: f64) -> bool {
        self.model().row_lower_[row as usize] != -kHighsInf && impl_dual_lower > self.options.dual_feasibility_tolerance
    }

    /// `isImpliedEquationAtUpper(row)`.
    pub(super) fn is_implied_equation_at_upper(&self, row: HighsInt) -> bool {
        self.is_implied_equation_at_upper_by(row, self.impl_row_dual_upper[row as usize])
    }

    /// `isImpliedEquationAtUpper(row, implDualUpper)`.
    fn is_implied_equation_at_upper_by(&self, row: HighsInt, impl_dual_upper: f64) -> bool {
        self.model().row_upper_[row as usize] != kHighsInf && impl_dual_upper < -self.options.dual_feasibility_tolerance
    }

    /// `checkUpdateRowDualImpliedBounds(col, dualRowLower, dualRowUpper)`:
    /// returns the result and `(dualRowLower, dualRowUpper)`.
    fn check_update_row_dual_implied_bounds(&self, col: HighsInt) -> (bool, f64, f64) {
        let cost = self.model().col_cost_[col as usize];
        let my_dual_row_lower = if self.is_strictly_implied_for_dual(col, true) { cost } else { -kHighsInf };
        let my_dual_row_upper = if self.is_strictly_implied_for_dual(col, false) { cost } else { kHighsInf };
        let ok = (my_dual_row_lower != -kHighsInf && self.implied_dual_row_bounds.get_num_inf_sum_upper_orig(col) <= 1)
            || (my_dual_row_upper != kHighsInf && self.implied_dual_row_bounds.get_num_inf_sum_lower_orig(col) <= 1);
        (ok, my_dual_row_lower, my_dual_row_upper)
    }

    /// `updateRowDualImpliedBounds(row, col, val)`.
    pub(super) fn update_row_dual_implied_bounds_nz(&mut self, row: HighsInt, col: HighsInt, val: f64) {
        let (ok, dual_row_lower, dual_row_upper) = self.check_update_row_dual_implied_bounds(col);
        if !ok {
            return;
        }
        let threshold = 1000. * self.options.dual_feasibility_tolerance;
        let check_implied_bound =
            |h: &mut Self, dual_row_bnd: f64, residual_act: f64, direction: f64| {
                if direction * residual_act <= -kHighsInf {
                    return;
                }
                let implied_bound = ((HighsCDouble::from(dual_row_bnd) - residual_act) / val).to_f64();
                if implied_bound.abs() * kHighsTiny > h.options.dual_feasibility_tolerance {
                    return;
                }
                if direction * val > 0. {
                    // only tighten bound if it is tighter by a wide enough margin
                    if implied_bound < h.impl_row_dual_upper[row as usize] - threshold {
                        h.change_impl_row_dual_upper(row, implied_bound, col);
                    }
                } else if implied_bound > h.impl_row_dual_lower[row as usize] + threshold {
                    h.change_impl_row_dual_lower(row, implied_bound, col);
                }
            };
        if dual_row_upper != kHighsInf {
            let residual =
                self.implied_dual_row_bounds
                    .get_residual_sum_lower_orig(col, self.dual_bounds(row), val, None, 0., 0.);
            check_implied_bound(self, dual_row_upper, residual, 1.);
        }
        if dual_row_lower != -kHighsInf {
            let residual =
                self.implied_dual_row_bounds
                    .get_residual_sum_upper_orig(col, self.dual_bounds(row), val, None, 0., 0.);
            check_implied_bound(self, dual_row_lower, residual, -1.);
        }
    }

    /// `updateRowDualImpliedBounds(col)`.
    pub(super) fn update_row_dual_implied_bounds(&mut self, col: HighsInt) {
        if !self.check_update_row_dual_implied_bounds(col).0 {
            return;
        }
        let mut cursor = self.column_cursor(col as usize);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.update_row_dual_implied_bounds_nz(nz.index(), col, nz.value());
        }
    }

    /// `checkUpdateColImpliedBounds(row, rowLower, rowUpper)`: returns the
    /// result and `(rowLower, rowUpper)`.
    fn check_update_col_implied_bounds(&self, row: HighsInt) -> (bool, f64, f64) {
        let r = row as usize;
        let lp = self.model();
        let my_row_lower = if self.is_implied_equation_at_upper(row) { lp.row_upper_[r] } else { lp.row_lower_[r] };
        let my_row_upper = if self.is_implied_equation_at_lower(row) { lp.row_lower_[r] } else { lp.row_upper_[r] };
        let ok = (my_row_lower != -kHighsInf && self.implied_row_bounds.get_num_inf_sum_upper_orig(row) <= 1)
            || (my_row_upper != kHighsInf && self.implied_row_bounds.get_num_inf_sum_lower_orig(row) <= 1);
        (ok, my_row_lower, my_row_upper)
    }

    /// `updateColImpliedBounds(row, col, val)`.
    fn update_col_implied_bounds_nz(&mut self, stack: &HighsPostsolveStack, row: HighsInt, col: HighsInt, val: f64) -> Result {
        let (ok, row_lower, row_upper) = self.check_update_col_implied_bounds(row);
        if !ok {
            return Result::kOk;
        }
        let threshold = 1000. * self.primal_feastol;
        let c = col as usize;
        let check_implied_bound = |h: &mut Self, row_bnd: f64, residual_act: f64, direction: f64| -> Result {
            if direction * residual_act <= -kHighsInf {
                return Result::kOk;
            }
            let implied_bound = ((HighsCDouble::from(row_bnd) - residual_act) / val).to_f64();
            if implied_bound.abs() * kHighsTiny > h.primal_feastol {
                return Result::kOk;
            }
            // do not use the implied bound if this a not a model row
            let use_impl_bound = !h.input.is_mip() || !stack.is_cut_row(row);
            let mip = h.input.is_mip();
            let integral = h.model().integrality_[c] != HighsVarType::kContinuous;
            if direction * val > 0. {
                let col_upper = h.model().col_upper_[c];
                let update_col_bound = mip
                    && ((integral && implied_bound < col_upper - h.primal_feastol)
                        || (!use_impl_bound && implied_bound < col_upper - threshold));
                if use_impl_bound && implied_bound < h.impl_col_upper[c] - threshold {
                    h.change_impl_col_upper(col, implied_bound, row);
                }
                if update_col_bound {
                    checked!(h.change_col_upper(c, implied_bound));
                }
            } else {
                let col_lower = h.model().col_lower_[c];
                let update_col_bound = mip
                    && ((integral && implied_bound > col_lower + h.primal_feastol)
                        || (!use_impl_bound && implied_bound > col_lower + threshold));
                if use_impl_bound && implied_bound > h.impl_col_lower[c] + threshold {
                    h.change_impl_col_lower(col, implied_bound, row);
                }
                if update_col_bound {
                    checked!(h.change_col_lower(c, implied_bound));
                }
            }
            Result::kOk
        };
        if row_upper != kHighsInf {
            let residual =
                self.implied_row_bounds
                    .get_residual_sum_lower_orig(row, self.var_bounds(col), val, None, 0., 0.);
            checked!(check_implied_bound(self, row_upper, residual, 1.));
        }
        if row_lower != -kHighsInf {
            let residual =
                self.implied_row_bounds
                    .get_residual_sum_upper_orig(row, self.var_bounds(col), val, None, 0., 0.);
            checked!(check_implied_bound(self, row_lower, residual, -1.));
        }
        Result::kOk
    }

    /// `updateColImpliedBounds(row)`.
    pub(super) fn update_col_implied_bounds(&mut self, stack: &HighsPostsolveStack, row: HighsInt) -> Result {
        if !self.check_update_col_implied_bounds(row).0 {
            return Result::kOk;
        }
        let mut cursor = PreOrderCursor::new(self.rowroot[row as usize]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            checked!(self.update_col_implied_bounds_nz(stack, row, self.a_col[p], self.a_value[p]));
        }
        Result::kOk
    }

    /// `resetColImpliedBounds(col, row)`.
    pub(super) fn reset_col_implied_bounds(&mut self, c: usize, r: HighsInt) {
        if !self.col_deleted[c] {
            let col = c as HighsInt;
            if self.col_lower_source[c] != -1 && (r == -1 || self.col_lower_source[c] == r) {
                self.change_impl_col_lower(col, -kHighsInf, -1);
            }
            if self.col_upper_source[c] != -1 && (r == -1 || self.col_upper_source[c] == r) {
                self.change_impl_col_upper(col, kHighsInf, -1);
            }
        } else if r != -1 && !self.row_deleted[r as usize] {
            self.col_impl_source_by_row[r as usize].remove(&c);
        }
    }

    /// `resetRowDualImpliedBounds(row, col)`.
    pub(super) fn reset_row_dual_implied_bounds(&mut self, r: usize, col: HighsInt) {
        let row = r as HighsInt;
        if !self.row_deleted[r] {
            if self.row_dual_lower_source[r] != -1 && (col == -1 || self.row_dual_lower_source[r] == col) {
                self.change_impl_row_dual_lower(row, -kHighsInf, -1);
            }
            if self.row_dual_upper_source[r] != -1 && (col == -1 || self.row_dual_upper_source[r] == col) {
                self.change_impl_row_dual_upper(row, kHighsInf, -1);
            }
        } else if col != -1 && !self.col_deleted[col as usize] {
            self.impl_row_dual_source_by_col[col as usize].remove(&r);
        }
    }

    /// `resetColImpliedBoundsDerivedFromRow(row)`.
    pub(super) fn reset_col_implied_bounds_derived_from_row(&mut self, r: usize) {
        if self.col_impl_source_by_row[r].is_empty() {
            return;
        }
        let row = r as HighsInt;
        for c in std::mem::take(&mut self.col_impl_source_by_row[r]) {
            if self.col_lower_source[c] != row && self.col_upper_source[c] != row {
                continue;
            }
            self.reset_col_implied_bounds(c, row);
        }
    }

    /// `resetColImpliedBoundsDerivedFromRowSide(row, isLowerSide, skipCol)`.
    fn reset_col_implied_bounds_derived_from_row_side(&mut self, r: usize, is_lower_side: bool, skip_col: HighsInt) {
        if self.col_impl_source_by_row[r].is_empty() {
            return;
        }
        let row = r as HighsInt;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            if col == skip_col {
                continue;
            }
            let c = col as usize;
            if (self.a_value[p] > 0.) == is_lower_side {
                if self.col_lower_source[c] == row {
                    self.change_impl_col_lower(col, -kHighsInf, -1);
                }
            } else if self.col_upper_source[c] == row {
                self.change_impl_col_upper(col, kHighsInf, -1);
            }
        }
    }

    /// `resetRowDualImpliedBoundsDerivedFromCol(col)`.
    pub(super) fn reset_row_dual_implied_bounds_derived_from_col(&mut self, c: usize) {
        if self.impl_row_dual_source_by_col[c].is_empty() {
            return;
        }
        let col = c as HighsInt;
        for r in std::mem::take(&mut self.impl_row_dual_source_by_col[c]) {
            if self.row_dual_lower_source[r] != col && self.row_dual_upper_source[r] != col {
                continue;
            }
            self.reset_row_dual_implied_bounds(r, col);
        }
    }

    /// `resetRowDualImpliedBoundsIfDualSideLost(col, isLowerBound)`.
    fn reset_row_dual_implied_bounds_if_dual_side_lost(&mut self, c: usize, is_lower_bound: bool) {
        let col = c as HighsInt;
        if self.is_strictly_implied_for_dual(col, is_lower_bound) {
            return;
        }
        if self.impl_row_dual_source_by_col[c].is_empty() {
            return;
        }
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            let row = nz.index();
            let r = row as usize;
            if (nz.value() > 0.) == is_lower_bound {
                if self.row_dual_lower_source[r] == col {
                    self.change_impl_row_dual_lower(row, -kHighsInf, -1);
                }
            } else if self.row_dual_upper_source[r] == col {
                self.change_impl_row_dual_upper(row, kHighsInf, -1);
            }
        }
    }

    /// `matrixNonZeroChanged(row, col, oldCoef, newCoef, rowIsDeleted,
    /// colIsDeleted)`.
    pub(super) fn matrix_non_zero_changed(
        &mut self,
        row: HighsInt,
        col: HighsInt,
        old_coef: f64,
        new_coef: f64,
        row_is_deleted: bool,
        col_is_deleted: bool,
    ) {
        let (r, c) = (row as usize, col as usize);
        let reset_all_derived_from_col = col_is_deleted || {
            let dual = self.dual_bounds(row);
            !self.implied_dual_row_bounds.impl_bnds_valid_after_coef_change(col, dual, old_coef, new_coef)
        };
        let reset_all_derived_from_row = row_is_deleted || {
            let primal = self.var_bounds(col);
            !self.implied_row_bounds.impl_bnds_valid_after_coef_change(row, primal, old_coef, new_coef)
        };
        if reset_all_derived_from_col {
            self.reset_row_dual_implied_bounds_derived_from_col(c);
        } else if self.row_dual_lower_source[r] == col || self.row_dual_upper_source[r] == col {
            self.reset_row_dual_implied_bounds(r, col);
        }
        if reset_all_derived_from_row {
            self.reset_col_implied_bounds_derived_from_row(r);
        } else if self.col_lower_source[c] == row || self.col_upper_source[c] == row {
            self.reset_col_implied_bounds(c, row);
        }
        // modifications to row invalidate lifting opportunities
        self.clear_lifting_opportunities(row);
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.row_modified(row);
        }
    }

    /// `changeRowLower(row, newLower, skipRowDualUpdate)`.
    pub(super) fn change_row_lower(&mut self, r: usize, new_lower: f64, skip_row_dual_update: bool) {
        let row = r as HighsInt;
        let old_lower = self.model().row_lower_[r];
        if old_lower == new_lower {
            return;
        }
        self.input.model_mut().row_lower_[r] = new_lower;
        if !skip_row_dual_update {
            if old_lower == -kHighsInf && new_lower != -kHighsInf {
                self.change_row_dual_upper(row, kHighsInf);
                let mut cursor = PreOrderCursor::new(self.rowroot[r]);
                while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                    self.reset_row_dual_implied_bounds_derived_from_col(self.a_col[p] as usize);
                }
            } else if old_lower != -kHighsInf && new_lower == -kHighsInf {
                self.change_row_dual_upper(row, 0.0);
            }
        }
        if new_lower < old_lower {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.row_modified(row);
        }
        self.mark_changed_row(r);
    }

    /// `changeRowUpper(row, newUpper, skipRowDualUpdate)`.
    pub(super) fn change_row_upper(&mut self, r: usize, new_upper: f64, skip_row_dual_update: bool) {
        let row = r as HighsInt;
        let old_upper = self.model().row_upper_[r];
        if old_upper == new_upper {
            return;
        }
        self.input.model_mut().row_upper_[r] = new_upper;
        if !skip_row_dual_update {
            if old_upper == kHighsInf && new_upper != kHighsInf {
                self.change_row_dual_lower(row, -kHighsInf);
                let mut cursor = PreOrderCursor::new(self.rowroot[r]);
                while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                    self.reset_row_dual_implied_bounds_derived_from_col(self.a_col[p] as usize);
                }
            } else if old_upper != kHighsInf && new_upper == kHighsInf {
                self.change_row_dual_lower(row, 0.0);
            }
        }
        if new_upper > old_upper {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.row_modified(row);
        }
        self.mark_changed_row(r);
    }

    /// `addToRowLower(row, delta)`.
    pub(super) fn add_to_row_lower(&mut self, r: usize, delta: HighsCDouble) {
        let lower = self.model().row_lower_[r];
        if lower == -kHighsInf {
            return;
        }
        self.change_row_lower(r, (lower + delta).to_f64(), false);
    }

    /// `addToRowUpper(row, delta)`.
    pub(super) fn add_to_row_upper(&mut self, r: usize, delta: HighsCDouble) {
        let upper = self.model().row_upper_[r];
        if upper == kHighsInf {
            return;
        }
        self.change_row_upper(r, (upper + delta).to_f64(), false);
    }

    /// `changeRowDualUpper(row, newUpper)`.
    pub(super) fn change_row_dual_upper(&mut self, row: HighsInt, new_upper: f64) {
        let r = row as usize;
        let old_upper = self.row_dual_upper[r];
        self.row_dual_upper[r] = new_upper;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            self.implied_dual_row_bounds
                .updated_var_upper(col, self.dual_bounds(row), self.a_value[p], old_upper);
            self.mark_changed_col(col as usize);
        }
    }

    /// `changeRowDualLower(row, newLower)`.
    pub(super) fn change_row_dual_lower(&mut self, row: HighsInt, new_lower: f64) {
        let r = row as usize;
        let old_lower = self.row_dual_lower[r];
        self.row_dual_lower[r] = new_lower;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            self.implied_dual_row_bounds
                .updated_var_lower(col, self.dual_bounds(row), self.a_value[p], old_lower);
            self.mark_changed_col(col as usize);
        }
    }

    /// `changeImplColUpper(col, newUpper, originRow)`.
    pub(super) fn change_impl_col_upper(&mut self, col: HighsInt, new_upper: f64, origin_row: HighsInt) {
        let c = col as usize;
        let old_impl_upper = self.impl_col_upper[c];
        let old_upper_source = self.col_upper_source[c];
        let col_upper = self.model().col_upper_[c];
        if old_impl_upper >= col_upper - self.primal_feastol && new_upper < col_upper - self.primal_feastol {
            self.mark_changed_col(c);
        }
        let new_implied_free = self.is_lower_implied(col)
            && !self.is_upper_implied(col)
            && self.is_upper_implied_by(col, new_upper);
        if old_upper_source != origin_row {
            if old_upper_source != -1 && old_upper_source != self.col_lower_source[c] {
                self.col_impl_source_by_row[old_upper_source as usize].remove(&c);
            }
            if origin_row != -1 {
                self.col_impl_source_by_row[origin_row as usize].insert(c);
            }
            self.col_upper_source[c] = origin_row;
        }
        self.impl_col_upper[c] = new_upper;
        // std::min(oldImplUpper, newUpper)
        let min = if new_upper < old_impl_upper { new_upper } else { old_impl_upper };
        if new_implied_free || min < self.model().col_upper_[c] {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.implied_row_bounds.updated_impl_var_upper(
                    nz.index(),
                    self.var_bounds(col),
                    nz.value(),
                    old_impl_upper,
                    old_upper_source,
                );
                if new_implied_free && self.is_dual_implied_free(nz.index()) {
                    self.substitution_opportunities.push((nz.index(), col));
                }
                self.mark_changed_row(nz.index() as usize);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, false);
    }

    /// `changeImplColLower(col, newLower, originRow)`.
    pub(super) fn change_impl_col_lower(&mut self, col: HighsInt, new_lower: f64, origin_row: HighsInt) {
        let c = col as usize;
        let old_impl_lower = self.impl_col_lower[c];
        let old_lower_source = self.col_lower_source[c];
        let col_lower = self.model().col_lower_[c];
        if old_impl_lower <= col_lower + self.primal_feastol && new_lower > col_lower + self.primal_feastol {
            self.mark_changed_col(c);
        }
        let new_implied_free = self.is_upper_implied(col)
            && !self.is_lower_implied(col)
            && self.is_lower_implied_by(col, new_lower);
        if old_lower_source != origin_row {
            if old_lower_source != -1 && old_lower_source != self.col_upper_source[c] {
                self.col_impl_source_by_row[old_lower_source as usize].remove(&c);
            }
            if origin_row != -1 {
                self.col_impl_source_by_row[origin_row as usize].insert(c);
            }
            self.col_lower_source[c] = origin_row;
        }
        self.impl_col_lower[c] = new_lower;
        // std::max(oldImplLower, newLower)
        let max = if old_impl_lower < new_lower { new_lower } else { old_impl_lower };
        if new_implied_free || max > self.model().col_lower_[c] {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.implied_row_bounds.updated_impl_var_lower(
                    nz.index(),
                    self.var_bounds(col),
                    nz.value(),
                    old_impl_lower,
                    old_lower_source,
                );
                if new_implied_free && self.is_dual_implied_free(nz.index()) {
                    self.substitution_opportunities.push((nz.index(), col));
                }
                self.mark_changed_row(nz.index() as usize);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, true);
    }

    /// `changeImplRowDualUpper(row, newUpper, originCol)`.
    pub(super) fn change_impl_row_dual_upper(&mut self, row: HighsInt, new_upper: f64, origin_col: HighsInt) {
        let r = row as usize;
        let old_impl_upper = self.impl_row_dual_upper[r];
        let old_upper_source = self.row_dual_upper_source[r];
        let tol = self.options.dual_feasibility_tolerance;
        if old_impl_upper >= -tol && new_upper < -tol {
            self.mark_changed_row(r);
        }
        let new_dual_implied = !self.is_dual_implied_free(row) && self.is_dual_implied_leq_by(row, new_upper);
        let lost_implied_equation = !self.is_equation_row(row)
            && self.is_implied_equation_at_upper(row)
            && !self.is_implied_equation_at_upper_by(row, new_upper);
        if old_upper_source != origin_col {
            if old_upper_source != -1 && old_upper_source != self.row_dual_lower_source[r] {
                self.impl_row_dual_source_by_col[old_upper_source as usize].remove(&r);
            }
            if origin_col != -1 {
                self.impl_row_dual_source_by_col[origin_col as usize].insert(r);
            }
            self.row_dual_upper_source[r] = origin_col;
        }
        self.impl_row_dual_upper[r] = new_upper;
        // std::min(oldImplUpper, newUpper)
        let min = if new_upper < old_impl_upper { new_upper } else { old_impl_upper };
        if new_dual_implied || min < self.row_dual_upper[r] {
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                let col = self.a_col[p];
                self.implied_dual_row_bounds.updated_impl_var_upper(
                    col,
                    self.dual_bounds(row),
                    self.a_value[p],
                    old_impl_upper,
                    old_upper_source,
                );
                self.mark_changed_col(col as usize);
                if new_dual_implied && self.is_implied_free(col) {
                    self.substitution_opportunities.push((row, col));
                }
            }
        }
        if lost_implied_equation {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
    }

    /// `changeImplRowDualLower(row, newLower, originCol)`.
    pub(super) fn change_impl_row_dual_lower(&mut self, row: HighsInt, new_lower: f64, origin_col: HighsInt) {
        let r = row as usize;
        let old_impl_lower = self.impl_row_dual_lower[r];
        let old_lower_source = self.row_dual_lower_source[r];
        let tol = self.options.dual_feasibility_tolerance;
        if old_impl_lower <= tol && new_lower > tol {
            self.mark_changed_row(r);
        }
        let new_dual_implied = !self.is_dual_implied_free(row) && self.is_dual_implied_geq_by(row, new_lower);
        let lost_implied_equation = !self.is_equation_row(row)
            && self.is_implied_equation_at_lower(row)
            && !self.is_implied_equation_at_lower_by(row, new_lower);
        if old_lower_source != origin_col {
            if old_lower_source != -1 && old_lower_source != self.row_dual_upper_source[r] {
                self.impl_row_dual_source_by_col[old_lower_source as usize].remove(&r);
            }
            if origin_col != -1 {
                self.impl_row_dual_source_by_col[origin_col as usize].insert(r);
            }
            self.row_dual_lower_source[r] = origin_col;
        }
        self.impl_row_dual_lower[r] = new_lower;
        // std::max(oldImplLower, newLower)
        let max = if old_impl_lower < new_lower { new_lower } else { old_impl_lower };
        if new_dual_implied || max > self.row_dual_lower[r] {
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                let col = self.a_col[p];
                self.implied_dual_row_bounds.updated_impl_var_lower(
                    col,
                    self.dual_bounds(row),
                    self.a_value[p],
                    old_impl_lower,
                    old_lower_source,
                );
                self.mark_changed_col(col as usize);
                if new_dual_implied && self.is_implied_free(col) {
                    self.substitution_opportunities.push((row, col));
                }
            }
        }
        if lost_implied_equation {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
    }

    /// `changeColUpper(col, newUpper)`.
    pub(super) fn change_col_upper(&mut self, c: usize, mut new_upper: f64) -> Result {
        let col = c as HighsInt;
        if self.model().integrality_[c] != HighsVarType::kContinuous {
            new_upper = (new_upper + self.primal_feastol).floor();
            if new_upper == self.model().col_upper_[c] {
                return Result::kOk;
            }
        }
        let old_upper = self.model().col_upper_[c];
        self.input.model_mut().col_upper_[c] = new_upper;
        checked!(self.check_col_bounds(c).0);
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.implied_row_bounds
                .updated_var_upper(nz.index(), self.var_bounds(col), nz.value(), old_upper);
            self.mark_changed_row(nz.index() as usize);
        }
        if new_upper > old_upper {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.reset_col_implied_bounds_derived_from_row_side(nz.index() as usize, nz.value() > 0., col);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, false);
        let lp = self.model();
        if self.input.is_mip() && lp.col_lower_[c] == lp.col_upper_[c] {
            let value = lp.col_lower_[c];
            checked!(self.update_clique_table_fixed_col(c, value));
        }
        Result::kOk
    }

    /// `changeColLower(col, newLower)`.
    pub(super) fn change_col_lower(&mut self, c: usize, mut new_lower: f64) -> Result {
        let col = c as HighsInt;
        if self.model().integrality_[c] != HighsVarType::kContinuous {
            new_lower = (new_lower - self.primal_feastol).ceil();
            if new_lower == self.model().col_lower_[c] {
                return Result::kOk;
            }
        }
        let old_lower = self.model().col_lower_[c];
        self.input.model_mut().col_lower_[c] = new_lower;
        checked!(self.check_col_bounds(c).0);
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.implied_row_bounds
                .updated_var_lower(nz.index(), self.var_bounds(col), nz.value(), old_lower);
            self.mark_changed_row(nz.index() as usize);
        }
        if new_lower < old_lower {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.reset_col_implied_bounds_derived_from_row_side(nz.index() as usize, nz.value() < 0., col);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, true);
        let lp = self.model();
        if self.input.is_mip() && lp.col_lower_[c] == lp.col_upper_[c] {
            let value = lp.col_lower_[c];
            checked!(self.update_clique_table_fixed_col(c, value));
        }
        Result::kOk
    }

    /// `clearLiftingOpportunities(row)`.
    pub(super) fn clear_lifting_opportunities(&mut self, row: HighsInt) {
        let mut opps = self.lifting_opportunities.lock().unwrap();
        if let Some(tree) = opps.rows.get_mut(&row) {
            tree.clear();
        }
    }

    /// `changeColLower` if `lower`, else `changeColUpper`.
    pub(super) fn change_col_bound(&mut self, c: usize, value: f64, lower: bool) -> Result {
        if lower { self.change_col_lower(c, value) } else { self.change_col_upper(c, value) }
    }

    /// `changeColBounds(col, newLower, newUpper)`.
    pub(super) fn change_col_bounds(&mut self, c: usize, new_lower: f64, new_upper: f64) -> Result {
        if new_lower > self.model().col_upper_[c] {
            checked!(self.change_col_upper(c, new_upper));
            checked!(self.change_col_lower(c, new_lower));
        } else {
            checked!(self.change_col_lower(c, new_lower));
            checked!(self.change_col_upper(c, new_upper));
        }
        Result::kOk
    }

    /// `checkColBounds(col, isFixed)`: returns the result and `isFixed`.
    pub(super) fn check_col_bounds(&self, c: usize) -> (Result, bool) {
        let lp = self.model();
        let bound_diff = lp.col_upper_[c] - lp.col_lower_[c];
        if bound_diff <= 0. {
            if bound_diff < -self.primal_feastol {
                return (Result::kPrimalInfeasible, false);
            }
            if lp.col_lower_[c].abs() == kHighsInf {
                return (Result::kDualInfeasible, false);
            }
            return (Result::kOk, true);
        }
        (Result::kOk, false)
    }

    fn singleton_col(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let p = self.colhead[c] as usize;
        let r = self.a_row[p] as usize;
        if self.rowsize[r] == 1 {
            checked!(self.row_presolve(stack, r));
            return if self.col_deleted[c] {
                Result::kOk
            } else {
                self.col_presolve(stack, c)
            };
        }
        if self.allow_rule_[kPresolveRuleDominatedCol as usize] {
            checked!(self.detect_dominated_col(stack, c, false));
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        if self.input.is_mip() {
            checked!(self.convert_implied_integer(c));
        }
        if self.allow_rule_[kPresolveRuleDualFixing as usize] {
            checked!(self.dual_fixing(stack, c));
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        if self.allow_rule_[kPresolveRuleColStuffing as usize] {
            let on = self.start_rule(kPresolveRuleColStuffing as HighsInt);
            checked!(self.singleton_col_stuffing(stack, c));
            self.stop_rule(kPresolveRuleColStuffing as HighsInt, on);
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        let (row, col, col_coef) = (r as HighsInt, c as HighsInt, self.a_value[p]);
        checked!(self.update_col_implied_bounds_nz(stack, row, col, col_coef));
        // update row dual implied bounds
        if self.model().integrality_[c] != HighsVarType::kInteger {
            self.update_row_dual_implied_bounds_nz(row, col, col_coef);
        }
        // now check if column is implied free within an equation and
        // substitute the column if that is the case
        if self.is_dual_implied_free(row) && self.is_implied_free(col) {
            if self.allow_rule_[kPresolveRuleFreeColSubstitution as usize] {
                if self.model().integrality_[c] == HighsVarType::kInteger {
                    match self.is_implied_integral(c) {
                        Err(status) => return status,
                        Ok(false) => return Result::kOk,
                        Ok(true) => (),
                    }
                }
                let on = self.start_rule(kPresolveRuleFreeColSubstitution as HighsInt);
                self.substitute_free_col(stack, r, c, false);
                self.stop_rule(kPresolveRuleFreeColSubstitution as HighsInt, on);
                return self.check_limits(stack);
            }
        }
        if self.allow_rule_[kPresolveRuleZeroCostSingleton as usize] {
            return self.zero_cost_singleton(stack, c);
        }
        Result::kOk
    }

    /// `modifyImpliedRowDualBound` of `colPresolve` (MIP only).
    fn modify_implied_row_dual_bound(
        &mut self,
        col: HighsInt,
        row: HighsInt,
        direction: f64,
        is_bound_implied: bool,
        num_inf: HighsInt,
    ) {
        let c = col as usize;
        if is_bound_implied && row != -1 && num_inf == 1 && direction * self.model().col_cost_[c] >= 0. && !self.is_ranged(row) {
            let r = row as usize;
            let nz_pos = self.find_nonzero(r, col).unwrap();
            let lp = self.model();
            let all_integer = || {
                self.get_row_vector(r)
                    .all(|nz| lp.integrality_[nz.index() as usize] == HighsVarType::kInteger)
            };
            if lp.integrality_[c] != HighsVarType::kInteger
                || (all_integer() && self.row_coefficients_integral(r, 1.0 / self.a_value[nz_pos]))
            {
                if direction * self.a_value[nz_pos] > 0. {
                    self.change_impl_row_dual_lower(row, 0.0, col);
                } else {
                    self.change_impl_row_dual_upper(row, 0.0, col);
                }
            }
        }
    }

    pub(super) fn col_presolve(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let col = c as HighsInt;
        let (lo, hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
        let mut cost = self.model().col_cost_[c];
        if hi - lo <= 0.0 {
            if hi - lo < -self.primal_feastol {
                return Result::kPrimalInfeasible;
            }
            if lo.abs() == kHighsInf {
                return Result::kDualInfeasible;
            }
            stack.removed_fixed_col(col, lo, cost, self.get_column_vector(c).map(|v| (v.index(), v.value())));
            let on = self.start_rule(kPresolveRuleFixedCol as HighsInt);
            checked!(self.remove_fixed_col(c, lo));
            self.stop_rule(kPresolveRuleFixedCol as HighsInt, on);
            return self.check_limits(stack);
        }
        if self.colsize[c] == 1 {
            return self.singleton_col(stack, c);
        }
        if self.colsize[c] != 0 {
            if self.allow_rule_[kPresolveRuleDominatedCol as usize] {
                checked!(self.detect_dominated_col(stack, c, true));
                if self.col_deleted[c] {
                    return Result::kOk;
                }
            }
            if self.input.is_mip() {
                // if there is an infinite or redundant column lower bound, the
                // reduced cost of the column must not be positive
                let source = self.col_lower_source[c];
                let implied = self.is_lower_implied(col);
                let num_inf = self.implied_dual_row_bounds.get_num_inf_sum_upper_orig(col);
                self.modify_implied_row_dual_bound(col, source, 1., implied, num_inf);
                // if there is an infinite or redundant column upper bound, the
                // reduced cost of the column must not be negative
                let source = self.col_upper_source[c];
                let implied = self.is_upper_implied(col);
                let num_inf = self.implied_dual_row_bounds.get_num_inf_sum_lower_orig(col);
                self.modify_implied_row_dual_bound(col, source, -1., implied, num_inf);
                checked!(self.convert_implied_integer(c));
                let (lo, hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
                if self.model().integrality_[c] != HighsVarType::kContinuous
                    && lo != 0.
                    && hi - lo > 0.5
                    && hi - lo < 1.5
                {
                    let (scale, constant) = if hi.abs() > lo.abs() { (1., lo) } else { (-1., hi) };
                    if constant.abs() < 1000.5 {
                        checked!(self.transform_column(stack, c, scale, constant));
                    }
                }
            }
            if self.allow_rule_[kPresolveRuleDualFixing as usize] {
                checked!(self.dual_fixing(stack, c));
                if self.col_deleted[c] {
                    return Result::kOk;
                }
            }
            // update dual implied bounds of all rows in given column
            if self.model().integrality_[c] != HighsVarType::kInteger {
                self.update_row_dual_implied_bounds(col);
            }
            return Result::kOk;
        }
        let on = self.start_rule(kPresolveRuleEmptyCol as HighsInt);
        if (cost > 0.0 && lo == -kHighsInf) || (cost < 0.0 && hi == kHighsInf) {
            if cost.abs() > self.options.dual_feasibility_tolerance {
                return Result::kDualInfeasible;
            }
            cost = 0.0;
            self.input.model_mut().col_cost_[c] = 0.0;
        }
        let fixval;
        if cost > 0.0 || (cost == 0.0 && hi.abs() >= lo.abs() && lo != -kHighsInf) {
            fixval = lo;
            stack.fixed_col_at_lower(col, lo, cost, []);
        } else if cost < 0.0 || hi.abs() < lo.abs() {
            fixval = hi;
            stack.fixed_col_at_upper(col, hi, cost, []);
        } else {
            fixval = 0.0;
            stack.fixed_col_at_zero(col, cost, []);
        }
        checked!(self.remove_fixed_col(c, fixval));
        self.stop_rule(kPresolveRuleEmptyCol as HighsInt, on);
        self.check_limits(stack)
    }

    pub(super) fn mark_col_deleted(&mut self, c: usize) {
        self.changed_col_flag[c] = true;
        self.col_deleted[c] = true;
        self.num_deleted_cols += 1;
        self.eliminate_clique_col(c as HighsInt);
        let lp = self.input.model_mut();
        if lp.fme_obj_col_ == c as HighsInt {
            lp.fme_obj_col_ = -1;
        }
    }

    fn clique_tables(&mut self) -> Option<(&mut HPresolveCliqueTable, &mut HighsCliqueTable)> {
        if !self.input.is_mip() {
            return None;
        }
        let table = &mut self.input.solver_mut().mipdata_mut().cliquetable;
        Some((&mut self.presolve_clique_table, table))
    }

    pub(super) fn eliminate_clique_col(&mut self, col: HighsInt) {
        if let Some((state, table)) = self.clique_tables() {
            state.eliminate_col(table, col);
        }
    }

    fn apply_clique_fixings(&mut self, fixings: Vec<CliqueVar>) -> Result {
        for v in fixings {
            let c = v.col() as usize;
            if self.col_deleted[c] {
                continue;
            }
            let value = v.val() as f64;
            let (lo, hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
            if value < lo - self.primal_feastol || value > hi + self.primal_feastol {
                return Result::kPrimalInfeasible;
            }
            checked!(self.change_col_bound(c, value, value <= hi));
            checked!(self.change_col_bound(c, value, value > hi));
        }
        Result::kOk
    }

    fn update_clique_table_fixed_col(&mut self, c: usize, value: f64) -> Result {
        if self.model().integrality_[c] == HighsVarType::kContinuous || (value != 0.0 && value != 1.0) {
            return Result::kOk;
        }
        let Some((state, table)) = self.clique_tables() else {
            return Result::kOk;
        };
        let mut fixings = Vec::new();
        if !state.fix_col(table, c as HighsInt, value != 0.0, &mut fixings) {
            return Result::kPrimalInfeasible;
        }
        self.apply_clique_fixings(fixings)
    }

    pub(super) fn fix_col_to_bound(&mut self, stack: &mut HighsPostsolveStack, c: usize, lower: bool) -> Result {
        let lp = self.model();
        let bound = if lower { lp.col_lower_[c] } else { lp.col_upper_[c] };
        if bound.abs() == kHighsInf {
            return Result::kDualInfeasible;
        }
        let cost = lp.col_cost_[c];
        let on = self.start_rule(kPresolveRuleFixedCol as HighsInt);
        let entries = self.get_column_vector(c).map(|v| (v.index(), v.value()));
        if lower {
            stack.fixed_col_at_lower(c as HighsInt, bound, cost, entries);
        } else {
            stack.fixed_col_at_upper(c as HighsInt, bound, cost, entries);
        }
        let result = self.remove_fixed_col(c, bound);
        self.stop_rule(kPresolveRuleFixedCol as HighsInt, on);
        result
    }

    pub(super) fn remove_fixed_col(&mut self, c: usize, fixval: f64) -> Result {
        checked!(self.update_clique_table_fixed_col(c, fixval));
        self.mark_col_deleted(c);
        while self.colhead[c] != -1 {
            let p = self.colhead[c] as usize;
            let r = self.a_row[p] as usize;
            let delta = -HighsCDouble::from(self.a_value[p]) * fixval;
            self.add_to_row_lower(r, delta);
            self.add_to_row_upper(r, delta);
            let old_size = self.rowsize[r];
            self.unlink(p);
            self.reinsert_equation(r, old_size);
        }
        let lp = self.input.model_mut();
        lp.offset_ += lp.col_cost_[c] * fixval;
        lp.col_cost_[c] = 0.0;
        Result::kOk
    }

    fn doubleton_eq(&mut self, stack: &mut HighsPostsolveStack, r: usize, row_type: RowType) -> Result {
        let on = self.start_rule(kPresolveRuleDoubletonEquation as HighsInt);
        let p = self.rowroot[r] as usize;
        let q = if self.ar_right[p] != -1 {
            self.ar_right[p]
        } else {
            self.ar_left[p]
        } as usize;
        let (i, j) = (self.a_col[p] as usize, self.a_col[q] as usize);
        let (a, b) = (self.a_value[p].abs(), self.a_value[q].abs());
        let (ni, nj) = (self.colsize[i], self.colsize[j]);
        let small = self.options.small_matrix_value;
        let lp = self.model();
        let int_i = lp.integrality_[i] == HighsVarType::kInteger;
        let int_j = lp.integrality_[j] == HighsVarType::kInteger;
        let first = if int_i && int_j {
            if a < b - small {
                true
            } else if b < a - small {
                false
            } else {
                ni < nj
            }
        } else if int_i != int_j {
            !int_i
        } else if ni == 1 {
            true
        } else if nj == 1 {
            false
        } else if ni != nj && a.max(b) <= 2.0 * a.min(b) {
            ni < nj
        } else {
            a > b
        };
        let (subst, stay, sc, mut tc) = if first {
            (i, j, self.a_value[p], self.a_value[q])
        } else {
            (j, i, self.a_value[q], self.a_value[p])
        };
        let mut rhs = lp.row_upper_[r];
        if int_i && int_j {
            let rounded = (tc / sc).round() * sc;
            if (rounded - tc).abs() > small {
                self.stop_rule(kPresolveRuleDoubletonEquation as HighsInt, on);
                return Result::kOk;
            }
            tc = rounded;
            let rounded = (rhs / sc).round() * sc;
            if (rhs - rounded).abs() > self.primal_feastol {
                return Result::kPrimalInfeasible;
            }
            rhs = rounded;
        }
        let (lower, upper) = (lp.col_lower_[subst], lp.col_upper_[subst]);
        let (lo, hi) = if sc.is_sign_negative() != tc.is_sign_negative() {
            (lower, upper)
        } else {
            (upper, lower)
        };
        let implied_lower = if lo.abs() == kHighsInf {
            -kHighsInf
        } else {
            ((HighsCDouble::from(rhs) - sc * lo) / tc).to_f64()
        };
        let implied_upper = if hi.abs() == kHighsInf {
            kHighsInf
        } else {
            ((HighsCDouble::from(rhs) - sc * hi) / tc).to_f64()
        };
        let tighten_lower = implied_lower > lp.col_lower_[stay] + self.primal_feastol;
        let tighten_upper = implied_upper < lp.col_upper_[stay] - self.primal_feastol;
        if tighten_lower {
            checked!(self.change_col_bound(stay, implied_lower, true));
        }
        if tighten_upper {
            checked!(self.change_col_bound(stay, implied_upper, false));
        }
        stack.doubleton_equation(
            r as HighsInt,
            subst as HighsInt,
            stay as HighsInt,
            sc,
            tc,
            rhs,
            lower,
            upper,
            self.model().col_cost_[subst],
            tighten_lower,
            tighten_upper,
            row_type,
            self.get_column_vector(subst).map(|v| (v.index(), v.value())),
        );
        checked!(self.substitute(subst, stay, rhs / sc, -tc / sc, Some(r)));
        self.stop_rule(kPresolveRuleDoubletonEquation as HighsInt, on);
        checked!(self.remove_row_singletons(stack));
        self.check_limits(stack)
    }

    pub(super) fn substitute(
        &mut self,
        subst: usize,
        stay: usize,
        offset: f64,
        scale: f64,
        row: Option<usize>,
    ) -> Result {
        if scale == 0.0 {
            if let Some(r) = row {
                self.remove_row(r);
            }
            return self.remove_fixed_col(subst, offset);
        }
        if [subst, stay].iter().all(|&c| {
                self.model().integrality_[c] != HighsVarType::kContinuous
                    && self.model().col_lower_[c] == 0.0
                    && self.model().col_upper_[c] == 1.0
            })
            && ((offset == 0.0 && scale == 1.0) || (offset == 1.0 && scale == -1.0))
            && let Some((state, table)) = self.clique_tables()
        {
            let replacement = CliqueVar::new(stay as HighsInt, (scale == 1.0) as HighsInt);
            let mut fixings = Vec::new();
            if !state.substitute_col(table, subst as HighsInt, replacement, &mut fixings) {
                return Result::kPrimalInfeasible;
            }
            checked!(self.apply_clique_fixings(fixings));
        }
        self.mark_col_deleted(subst);
        if let Some(r) = row {
            self.remove_row(r);
        }
        let lp = self.input.model_mut();
        if lp.integrality_[subst] == HighsVarType::kInteger && lp.integrality_[stay] == HighsVarType::kImplicitInteger {
            lp.integrality_[stay] = HighsVarType::kInteger;
        }
        while self.colhead[subst] != -1 {
            let p = self.colhead[subst] as usize;
            let r = self.a_row[p] as usize;
            let val = self.a_value[p];
            let old_size = self.rowsize[r];
            self.unlink(p);
            let delta = -HighsCDouble::from(val) * offset;
            self.add_to_row_lower(r, delta);
            self.add_to_row_upper(r, delta);
            self.add_to_matrix(r as HighsInt, stay as HighsInt, scale * val);
            self.reinsert_equation(r, old_size);
        }
        let lp = self.input.model_mut();
        let cost = lp.col_cost_[subst];
        if cost != 0.0 {
            lp.offset_ += cost * offset;
            lp.col_cost_[stay] += scale * cost;
            if lp.col_cost_[stay].abs() <= self.options.small_matrix_value {
                lp.col_cost_[stay] = 0.0;
            }
            lp.col_cost_[subst] = 0.0;
        }
        Result::kOk
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presolve_counts_time_already_spent() {
        let mut presolve = HPresolve::default();
        let mut lp = HighsLp::default();
        let mut timer = HighsTimer::default();
        timer.clock_time[0] = 7.;
        let mut options = HighsOptions::default();
        options.time_limit = 7.;
        presolve.set_input(&mut lp, &options, -1, Some(&timer));
        assert_eq!(presolve.check_time_limit(), Result::kStopped);
        options.time_limit = 8.;
        let mut presolve = HPresolve::default();
        presolve.set_input(&mut lp, &options, -1, Some(&timer));
        assert_eq!(presolve.check_time_limit(), Result::kOk);
    }
}
