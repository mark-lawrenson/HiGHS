//! Port of `mip/HighsSearch.h` and `mip/HighsSearch.cpp`.
use crate::lp_data::h_const::{HighsModelStatus, kHighsIInf, kHighsInf};
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_domain::Reason;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_utils::fractionality;
use crate::lp_data::h_struct::HighsBasis;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_node_queue::{HighsNodeQueue, OpenNode};
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::presolve::highs_symmetry::{HighsSymmetries, StabilizerOrbitWorkspace, StabilizerOrbits};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use std::sync::Arc;

/// `HighsSearch::ChildSelectionRule`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChildSelectionRule {
    #[default]
    kUp,
    kDown,
    kRootSol,
    kObj,
    kRandom,
    kBestCost,
    kWorstCost,
    kDisjunction,
    kHybridInferenceCost,
}

/// `HighsSearch::NodeResult`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeResult {
    kBoundExceeding,
    kDomainInfeasible,
    kLpInfeasible,
    kBranched,
    kSubOptimal,
    kOpen,
}

/// `HighsSearch::NodeData`.
#[derive(Clone, Debug)]
pub struct NodeData {
    pub lower_bound: f64,
    pub estimate: f64,
    pub branching_point: f64,
    pub lp_objective: f64,
    pub other_child_lb: f64,
    pub node_basis: Option<Arc<HighsBasis>>,
    pub stabilizer_orbits: Option<Arc<StabilizerOrbits>>,
    pub branchingdecision: HighsDomainChange,
    pub domgchg_stack_pos: HighsInt,
    pub skip_depth_count: u8,
    pub opensubtrees: u8,
}

impl NodeData {
    /// `NodeData(parentlb = -kHighsInf, parentestimate = -kHighsInf,
    /// parentBasis = nullptr, stabilizerOrbits = nullptr)`.
    pub fn new(parentlb: f64, parentestimate: f64, parent_basis: Option<Arc<HighsBasis>>, stabilizer_orbits: Option<Arc<StabilizerOrbits>>) -> Self {
        NodeData {
            lower_bound: parentlb,
            estimate: parentestimate,
            branching_point: 0.0,
            lp_objective: -kHighsInf,
            other_child_lb: parentlb,
            node_basis: parent_basis,
            stabilizer_orbits,
            branchingdecision: HighsDomainChange::new(0.0, -1, HighsBoundType::kLower),
            domgchg_stack_pos: -1,
            skip_depth_count: 0,
            opensubtrees: 2,
        }
    }
}

impl Default for NodeData {
    fn default() -> Self {
        NodeData::new(-kHighsInf, -kHighsInf, None, None)
    }
}

/// `HighsSearch::ReliableFlags` (an unscoped enum).
pub const kUpReliable: i32 = 1;
pub const kDownReliable: i32 = 2;
pub const kReliable: i32 = kDownReliable | kUpReliable;

pub struct HighsSearch {
    // SAFETY (raw pointers): the worker owns this search (`search_ptr_`); the
    // solver, the relaxation and the pseudocost belong to `mipdata_` or to
    // the worker and outlive it.
    pub mipworker: *mut HighsMipWorker,
    pub mipsolver: *const HighsMipSolver,
    pub lp: *mut HighsLpRelaxation,
    pub localdom: Box<HighsDomain>,
    pub pseudocost: *mut HighsPseudocost,
    pub random: HighsRandom,
    pub nnodes: i64,
    pub nleaves: i64,
    pub lpiterations: i64,
    pub heurlpiterations: i64,
    pub sblpiterations: i64,
    pub upper_limit: f64,
    pub treeweight: HighsCDouble,
    pub inds: Vec<HighsInt>,
    pub vals: Vec<f64>,
    pub depthoffset: HighsInt,
    pub inbranching: bool,
    pub inheuristic: bool,
    pub count_tree_weight: bool,

    pub childselrule: ChildSelectionRule,

    pub subrootsol: Vec<f64>,
    pub nodestack: Vec<NodeData>,
    pub stabilizer_orbit_workspace: StabilizerOrbitWorkspace,
    pub reliableatnode: HighsHashTable<HighsInt, i32>,
}

impl HighsSearch {
    pub fn new(mipworker: &mut HighsMipWorker, pseudocost: &mut HighsPseudocost) -> Self {
        let mipsolver: *const HighsMipSolver = mipworker.get_mip_solver();
        // SAFETY: the solver outlives the search.
        let ms = unsafe { &*mipsolver };
        let mut localdom = HighsDomain::clone_boxed(mipworker.get_global_domain());
        let childselrule = if ms.submip { ChildSelectionRule::kHybridInferenceCost } else { ChildSelectionRule::kRootSol };
        // the infeasibility flag is overwritten and lost when setDomainChangeStack
        // is called. therefore, assert that localdom is not infeasible here.
        debug_assert!(!localdom.infeasible());
        localdom.set_domain_change_stack(&[]);
        HighsSearch {
            mipworker,
            mipsolver,
            lp: std::ptr::null_mut(),
            localdom,
            pseudocost,
            random: HighsRandom::default(),
            nnodes: 0,
            nleaves: 0,
            lpiterations: 0,
            heurlpiterations: 0,
            sblpiterations: 0,
            upper_limit: kHighsInf,
            treeweight: HighsCDouble::from(0.0),
            inds: Vec::new(),
            vals: Vec::new(),
            depthoffset: 0,
            inbranching: false,
            inheuristic: false,
            count_tree_weight: true,
            childselrule,
            subrootsol: Vec::new(),
            nodestack: Vec::new(),
            stabilizer_orbit_workspace: StabilizerOrbitWorkspace::default(),
            reliableatnode: HighsHashTable::new(),
        }
    }

    #[inline]
    pub fn mipsolver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    pub fn branching_var_reliable_at_node_flags(&self, col: HighsInt) -> i32 {
        match self.reliableatnode.find(&col) {
            None => 0,
            Some(&v) => v,
        }
    }

    pub fn branching_var_reliable_at_node(&self, col: HighsInt) -> bool {
        matches!(self.reliableatnode.find(&col), Some(&v) if v == kReliable)
    }

    pub fn mark_branching_var_up_reliable_at_node(&mut self, col: HighsInt) {
        *self.reliableatnode.index_mut(&col) |= kUpReliable;
    }

    pub fn mark_branching_var_down_reliable_at_node(&mut self, col: HighsInt) {
        *self.reliableatnode.index_mut(&col) |= kDownReliable;
    }

    pub fn orbits_valid_in_child_node(&self, branch_chg: &HighsDomainChange) -> bool {
        let branch_col = branch_chg.column;
        // if the variable is integral or we are in an up branch the stabilizer
        // only stays valid if the column has been stabilized
        let curr_node = self.nodestack.last().unwrap();
        match &curr_node.stabilizer_orbits {
            None => return true,
            Some(o) => {
                if o.orbit_cols.is_empty() || o.is_stabilized(branch_col) {
                    return true;
                }
            }
        }
        // a down branch stays valid if the variable is binary
        branch_chg.boundtype == HighsBoundType::kUpper && self.localdom.is_global_binary(branch_chg.column)
    }

    pub fn open_child_node(&mut self, col: HighsInt, boundval: f64, branchpoint: f64, boundtype: HighsBoundType) {
        {
            let currnode = self.nodestack.last_mut().unwrap();
            debug_assert!(currnode.opensubtrees == 2);
            currnode.opensubtrees = 1;
            currnode.branching_point = branchpoint;
            currnode.branchingdecision.column = col;
            currnode.branchingdecision.boundval = boundval;
            currnode.branchingdecision.boundtype = boundtype;
        }
        let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        let decision = self.nodestack.last().unwrap().branchingdecision;
        let pass_stabilizer = self.orbits_valid_in_child_node(&decision);
        self.localdom.change_bound(decision, Reason::branching());
        let currnode = self.nodestack.last().unwrap();
        let mut child = NodeData::new(
            currnode.lower_bound,
            currnode.estimate,
            currnode.node_basis.clone(),
            if pass_stabilizer { currnode.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);
    }

    pub fn stash_node_to_processed(&mut self, lb: f64, estimate: f64, depth: HighsInt) {
        let mut branch_positions: Vec<HighsInt> = Vec::new();
        let domchg_stack = self.localdom.get_reduced_domain_change_stack(&mut branch_positions);
        self.worker()
            .processed_nodes
            .push((OpenNode::new(domchg_stack, branch_positions, lb, estimate, depth), self.count_tree_weight));
    }

    pub fn set_rins_neighbourhood(&mut self, basesol: &[f64], relaxsol: &[f64]) {
        let ms = self.ms();
        let feastol = self.get_feas_tol();
        let ld = &mut self.localdom;
        for i in 0..ms.num_col() {
            let iu = i as usize;
            if !ms.is_col_integer(i) {
                continue;
            }
            if ld.col_lower_[iu] == ld.col_upper_[iu] {
                continue;
            }
            let intval = (basesol[iu] + 0.5).floor();
            if (relaxsol[iu] - intval).abs() < feastol {
                if ld.col_lower_[iu] < intval {
                    let v = if ld.col_upper_[iu] < intval { ld.col_upper_[iu] } else { intval };
                    ld.change_bound_col(HighsBoundType::kLower, i, v, Reason::unspecified());
                }
                if ld.col_upper_[iu] > intval {
                    let v = if intval < ld.col_lower_[iu] { ld.col_lower_[iu] } else { intval };
                    ld.change_bound_col(HighsBoundType::kUpper, i, v, Reason::unspecified());
                }
            }
        }
    }

    pub fn set_rens_neighbourhood(&mut self, lpsol: &[f64]) {
        let ms = self.ms();
        let feastol = self.get_feas_tol();
        let ld = &mut self.localdom;
        for i in 0..ms.num_col() {
            let iu = i as usize;
            if !ms.is_col_integer(i) {
                continue;
            }
            if ld.col_lower_[iu] == ld.col_upper_[iu] {
                continue;
            }
            let downval = (lpsol[iu] + feastol).floor();
            let upval = (lpsol[iu] - feastol).ceil();
            if ld.col_lower_[iu] < downval {
                let v = if ld.col_upper_[iu] < downval { ld.col_upper_[iu] } else { downval };
                ld.change_bound_col(HighsBoundType::kLower, i, v, Reason::unspecified());
                if ld.infeasible() {
                    return;
                }
            }
            if ld.col_upper_[iu] > upval {
                let v = if upval < ld.col_lower_[iu] { ld.col_lower_[iu] } else { upval };
                ld.change_bound_col(HighsBoundType::kUpper, i, v, Reason::unspecified());
                if ld.infeasible() {
                    return;
                }
            }
        }
    }

    pub fn get_cutoff_bound(&self) -> f64 {
        // std::min(a, b): `a` unless `b < a`
        let a = self.get_upper_limit();
        if self.upper_limit < a { self.upper_limit } else { a }
    }

    pub fn set_lp_relaxation(&mut self, lp: *mut HighsLpRelaxation) {
        self.lp = lp;
    }

    pub fn check_sol(&self, sol: &[f64], integerfeasible: &mut bool) -> f64 {
        let ms = self.ms();
        let mut objval = HighsCDouble::from(0.0);
        *integerfeasible = true;
        for i in 0..ms.num_col() {
            objval += HighsCDouble::from(sol[i as usize]) * ms.col_cost(i);
            if !*integerfeasible || !ms.is_col_integer(i) {
                continue;
            }
            if fractionality(sol[i as usize], None) > self.get_feas_tol() {
                *integerfeasible = false;
            }
        }
        f64::from(objval)
    }

    pub fn create_new_node(&mut self) {
        let pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        self.nodestack.push(NodeData::default());
        self.nodestack.last_mut().unwrap().domgchg_stack_pos = pos;
    }

    pub fn cutoff_node(&mut self) {
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
    }

    pub fn branch_downwards(&mut self, col: HighsInt, newub: f64, branchpoint: f64) {
        self.open_child_node(col, newub, branchpoint, HighsBoundType::kUpper);
    }

    pub fn branch_upwards(&mut self, col: HighsInt, newlb: f64, branchpoint: f64) {
        self.open_child_node(col, newlb, branchpoint, HighsBoundType::kLower);
    }

    pub fn flip_branching_decision(&mut self, node: &mut NodeData) {
        Self::flip_branching_decision_of(node);
    }

    pub fn set_min_reliable(&mut self, minreliable: HighsInt) {
        self.pc().set_min_reliable(minreliable);
    }

    pub fn set_heuristic(&mut self, inheuristic: bool) {
        self.inheuristic = inheuristic;
        if inheuristic {
            self.childselrule = ChildSelectionRule::kHybridInferenceCost;
        }
    }

    pub fn add_bound_exceeding_conflict(&mut self) {
        if self.get_upper_limit() != kHighsInf {
            let mut rhs = 0.0;
            let ul = self.get_upper_limit();
            if self.lpr().compute_dual_proof(self.get_domain(), ul, &mut self.inds, &mut self.vals, &mut rhs, true) {
                if self.get_domain().infeasible() {
                    return;
                }
                self.conflict_from_proof(rhs);
            }
        }
    }

    pub fn reset_local_domain(&mut self) {
        self.lpr().reset_to_global_domain(self.get_domain());
        self.localdom.assign_from(self.get_domain());
    }

    pub fn get_heuristic_lp_iterations(&self) -> i64 {
        self.heurlpiterations + self.md().heuristic_lp_iterations
    }

    pub fn get_total_lp_iterations(&self) -> i64 {
        self.lpiterations + self.md().total_lp_iterations
    }

    pub fn get_local_lp_iterations(&self) -> i64 {
        self.lpiterations
    }

    pub fn get_local_nodes(&mut self) -> &mut i64 {
        &mut self.nnodes
    }

    pub fn get_local_leaves(&mut self) -> &mut i64 {
        &mut self.nleaves
    }

    pub fn get_strong_branching_lp_iterations(&self) -> i64 {
        self.sblpiterations + self.md().sb_lp_iterations
    }

    pub fn has_node(&self) -> bool {
        !self.nodestack.is_empty()
    }

    pub fn current_node_pruned(&self) -> bool {
        self.nodestack.last().unwrap().opensubtrees == 0
    }

    pub fn get_current_estimate(&self) -> f64 {
        self.nodestack.last().unwrap().estimate
    }

    pub fn get_current_lower_bound(&self) -> f64 {
        self.nodestack.last().unwrap().lower_bound
    }

    pub fn get_current_depth(&self) -> HighsInt {
        self.nodestack.len() as HighsInt + self.depthoffset
    }

    pub fn stash_open_nodes(&mut self) {
        if self.nodestack.is_empty() {
            return;
        }

        // get the basis of the node highest up in the tree
        let mut basis: Option<Arc<HighsBasis>> = None;
        for node_data in self.nodestack.iter_mut() {
            if node_data.node_basis.is_some() {
                basis = node_data.node_basis.take();
                break;
            }
        }

        if self.nodestack.last().unwrap().opensubtrees == 0 {
            self.backtrack(false);
        }

        while !self.nodestack.is_empty() {
            self.stash_top_node();
            self.backtrack(false);
        }

        self.lpr().flush_domain(&mut self.localdom, false);
        if let Some(basis) = basis {
            if basis.row_status.len() as HighsInt == self.lpr().num_rows() {
                self.lpr().set_stored_basis(Some(basis));
            }
            self.lpr().recover_basis();
        }
    }

    pub fn stash_current_node(&mut self) {
        self.stash_top_node();
    }

    pub fn flush_statistics(&mut self, mipsolver: &mut HighsMipSolver) {
        let md = mipsolver.mipdata_mut();
        md.num_nodes += self.nnodes;
        md.num_leaves += self.nleaves;
        md.pruned_treeweight += self.treeweight;
        md.total_lp_iterations += self.lpiterations;
        md.heuristic_lp_iterations += self.heurlpiterations;
        md.sb_lp_iterations += self.sblpiterations;
        self.reset_statistics();
    }

    pub fn reset_statistics(&mut self) {
        self.nnodes = 0;
        self.nleaves = 0;
        self.treeweight = HighsCDouble::from(0.0);
        self.lpiterations = 0;
        self.heurlpiterations = 0;
        self.sblpiterations = 0;
    }

    pub fn install_node(&mut self, node: OpenNode) {
        self.localdom.set_domain_change_stack_with_branching(&node.domchgstack, &node.branchings);
        let md = self.md();
        let mut global_symmetries_valid = true;
        if md.global_orbits.is_some() {
            // if global orbits have been computed we check whether they are still
            // valid in this node
            let domchgstack = self.localdom.get_domain_change_stack();
            for &i in self.localdom.get_branching_positions() {
                let ch = domchgstack[i as usize];
                let col = ch.column;
                if md.symmetries.column_position[col as usize] == -1 {
                    continue;
                }
                if !self.get_domain().is_binary(col) || (ch.boundtype == HighsBoundType::kLower && ch.boundval == 1.0) {
                    global_symmetries_valid = false;
                    break;
                }
            }
        }
        let orbits = if global_symmetries_valid { md.global_orbits.clone() } else { None };
        self.nodestack.push(NodeData::new(node.lower_bound, node.estimate, None, orbits));
        self.subrootsol.clear();
        self.depthoffset = node.depth - 1;
    }

    pub fn add_infeasible_conflict(&mut self) {
        let mut rhs = 0.0;
        if *self.lpr().get_lp_solver().get_model_status() == HighsModelStatus::kObjectiveBound {
            self.lpr().perform_aging(true);
        }
        if self.lpr().compute_dual_inf_proof(self.get_domain(), &mut self.inds, &mut self.vals, &mut rhs) {
            if self.get_domain().infeasible() {
                return;
            }
            self.conflict_from_proof(rhs);
        }
    }

    pub fn select_branching_candidate(&mut self, max_sb_iters: i64, down_node_lb: &mut f64, up_node_lb: &mut f64) -> HighsInt {
        todo!("HighsSearch::selectBranchingCandidate")
    }

    pub fn eval_unreliable_branch_cands(&mut self) {
        todo!("HighsSearch::evalUnreliableBranchCands")
    }

    pub fn get_parent_node_data(&self) -> Option<&NodeData> {
        if self.nodestack.len() <= 1 {
            return None;
        }
        Some(&self.nodestack[self.nodestack.len() - 2])
    }

    pub fn evaluate_node(&mut self) -> NodeResult {
        todo!("HighsSearch::evaluateNode")
    }

    pub fn branch(&mut self) -> NodeResult {
        todo!("HighsSearch::branch")
    }

    /// `backtrack(recoverBasis = true)`.
    pub fn backtrack(&mut self, recover_basis: bool) -> bool {
        self.backtrack_impl(recover_basis, false)
    }

    pub fn backtrack_plunge(&mut self) -> bool {
        self.backtrack_impl(true, true)
    }

    pub fn backtrack_until_depth(&mut self, target_depth: HighsInt) -> bool {
        if self.nodestack.is_empty() {
            return false;
        }
        if self.get_current_depth() >= target_depth {
            self.nodestack.last_mut().unwrap().opensubtrees = 0;
        }

        while self.nodestack.last().unwrap().opensubtrees == 0 {
            self.depthoffset += self.nodestack.last().unwrap().skip_depth_count as HighsInt;
            self.nodestack.pop();
            self.localdom.backtrack();
            if self.nodestack.is_empty() {
                self.lpr().flush_domain(&mut self.localdom, false);
                return false;
            }
            if self.get_current_depth() >= target_depth {
                self.nodestack.last_mut().unwrap().opensubtrees = 0;
            }
        }

        {
            let currnode = self.nodestack.last_mut().unwrap();
            debug_assert!(currnode.opensubtrees == 1);
            currnode.opensubtrees = 0;
            Self::flip_branching_decision_of(currnode);
        }

        let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        let decision = self.nodestack.last().unwrap().branchingdecision;
        let pass_stabilizer = self.orbits_valid_in_child_node(&decision);
        self.localdom.change_bound(decision, Reason::branching());
        let c = self.nodestack.last().unwrap();
        let mut child = NodeData::new(
            c.lower_bound,
            c.estimate,
            c.node_basis.clone(),
            if pass_stabilizer { c.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);

        self.lpr().flush_domain(&mut self.localdom, false);
        let num_row = self.lpr().get_lp().num_row_;
        if let Some(b) = self.nodestack.last().unwrap().node_basis.clone() {
            if b.row_status.len() as HighsInt == num_row {
                self.lpr().set_stored_basis(Some(b));
            }
        }
        self.lpr().recover_basis();

        true
    }

    /// `printDisplayLine(first, header = false)`.
    pub fn print_display_line(&mut self, first: u8, header: bool) {
        todo!("HighsSearch::printDisplayLine")
    }

    pub fn dive(&mut self, node_lim: i64) -> NodeResult {
        self.reliableatnode.clear();
        loop {
            self.nnodes += 1;
            let mut result = self.evaluate_node();
            if self.check_limits(self.nnodes) {
                return result;
            }
            if result != NodeResult::kOpen {
                return result;
            }
            result = self.branch();
            if result != NodeResult::kBranched {
                return result;
            }
            if self.nnodes >= node_lim {
                return result;
            }
        }
    }

    pub fn get_local_domain(&self) -> &HighsDomain {
        &self.localdom
    }

    pub fn get_local_domain_mut(&mut self) -> &mut HighsDomain {
        &mut self.localdom
    }

    pub fn get_pseudo_cost(&self) -> &HighsPseudocost {
        // SAFETY: see the field.
        unsafe { &*self.pseudocost }
    }

    pub fn get_pseudo_cost_mut(&mut self) -> &mut HighsPseudocost {
        // SAFETY: see the field.
        unsafe { &mut *self.pseudocost }
    }

    pub fn solve_depth_first(&mut self, mut maxbacktracks: i64, maxnodes: i64) {
        loop {
            if maxbacktracks == 0 {
                break;
            }
            let result = self.dive(maxnodes);
            // if a limit was reached the result might be open
            if result == NodeResult::kOpen {
                break;
            }
            if self.nnodes >= maxnodes {
                break;
            }
            maxbacktracks -= 1;
            if !self.backtrack(true) {
                break;
            }
        }
    }

    pub fn get_feas_tol(&self) -> f64 {
        self.md().feastol
    }

    pub fn get_upper_limit(&self) -> f64 {
        let md = self.md();
        if !md.parallel_lock_active() { md.upper_limit } else { self.worker().upper_limit }
    }

    pub fn get_epsilon(&self) -> f64 {
        self.md().epsilon
    }

    pub fn get_root_lp_sol(&self) -> &Vec<f64> {
        &self.md().rootlpsol
    }

    pub fn get_integral_cols(&self) -> &Vec<HighsInt> {
        &self.md().integral_cols
    }

    #[allow(clippy::mut_from_ref)]
    pub fn get_domain<'a>(&self) -> &'a mut HighsDomain {
        self.worker().get_global_domain()
    }

    #[allow(clippy::mut_from_ref)]
    pub fn get_conflict_pool<'a>(&self) -> &'a mut HighsConflictPool {
        self.worker().get_conflict_pool()
    }

    #[allow(clippy::mut_from_ref)]
    pub fn get_cut_pool<'a>(&self) -> &'a mut HighsCutPool {
        self.worker().get_cut_pool()
    }

    pub fn get_node_queue(&self) -> &HighsNodeQueue {
        &self.md().nodequeue
    }

    /// `checkLimits(nodeOffset = 0)`.
    pub fn check_limits(&self, node_offset: i64) -> bool {
        if self.md().parallel_lock_active() {
            return self.check_local_limits();
        }
        self.md().check_limits(node_offset)
    }

    pub fn check_local_limits(&self) -> bool {
        let ms = self.ms();
        let md = self.md();
        let o = ms.options();
        let w = self.worker();
        if md.terminator_active() && md.terminator_terminated() {
            return true;
        }
        let stop = md.worker_lp_iterations_stop.load(std::sync::atomic::Ordering::Relaxed);
        if stop <= self.lpiterations {
            return true;
        }
        if !ms.submip && w.upper_bound < kHighsInf && o.objective_target > -kHighsInf {
            let internal_target = (ms.orig_model().sense_ as HighsInt) as f64 * o.objective_target - ms.model().offset_;
            if w.upper_bound < internal_target {
                return true;
            }
        }
        if o.mip_max_nodes != kHighsIInf && md.num_nodes + self.nnodes >= o.mip_max_nodes as i64 {
            return true;
        }
        if o.mip_max_leaves != kHighsIInf && md.num_leaves + self.nleaves >= o.mip_max_leaves as i64 {
            return true;
        }
        if o.time_limit < kHighsInf && ms.timer_.read(0) >= o.time_limit {
            return true;
        }
        false
    }

    #[allow(clippy::mut_from_ref)]
    pub fn get_symmetries<'a>(&self) -> &'a mut HighsSymmetries {
        &mut self.md().symmetries
    }

    /// `addIncumbent(sol, solobj, solution_source, print_display_line = true)`.
    pub fn add_incumbent(&mut self, sol: &[f64], solobj: f64, solution_source: i32, print_display_line: bool) -> bool {
        if self.md().parallel_lock_active() {
            self.worker().add_incumbent(sol, solobj, solution_source)
        } else {
            self.md().add_incumbent(sol, solobj, solution_source, print_display_line, false)
        }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    fn worker<'a>(&self) -> &'a mut HighsMipWorker {
        // SAFETY: the worker owns the search and outlives it.
        unsafe { &mut *self.mipworker }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    fn lpr<'a>(&self) -> &'a mut HighsLpRelaxation {
        // SAFETY: set by `set_lp_relaxation`; the relaxation outlives the search.
        unsafe { &mut *self.lp }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    fn pc<'a>(&self) -> &'a mut HighsPseudocost {
        // SAFETY: see the field.
        unsafe { &mut *self.pseudocost }
    }

    #[inline]
    fn ms<'a>(&self) -> &'a HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline]
    fn md<'a>(&self) -> &'a mut HighsMipSolverData {
        // SAFETY: `mipdata_` outlives the search; the C++ writes it through
        // the solver's pointer from const methods.
        unsafe { &mut *self.ms().mipdata_ptr() }
    }

    /// `flipBranchingDecision(currnode)`, which reads nothing but the node.
    fn flip_branching_decision_of(currnode: &mut NodeData) {
        let fallbackbranch = currnode.branchingdecision.boundval == currnode.branching_point;
        if currnode.branchingdecision.boundtype == HighsBoundType::kLower {
            currnode.branchingdecision.boundtype = HighsBoundType::kUpper;
            currnode.branchingdecision.boundval = (currnode.branchingdecision.boundval - 0.5).floor();
        } else {
            currnode.branchingdecision.boundtype = HighsBoundType::kLower;
            currnode.branchingdecision.boundval = (currnode.branchingdecision.boundval + 0.5).ceil();
        }
        if fallbackbranch {
            currnode.branching_point = currnode.branchingdecision.boundval;
        }
    }

    /// The part both conflict functions end with: conflict analysis of the proof
    /// in `inds`, `vals` and `rhs`, then a conflict cut from it.
    fn conflict_from_proof(&mut self, mut rhs: f64) {
        let globaldom = self.worker().get_global_domain();
        let pool = self.get_conflict_pool();
        let pc = self.pc();
        self.localdom.conflict_analysis_proof(&self.inds, &self.vals, rhs, pool, globaldom, pc);
        let mut cut_gen = HighsCutGeneration::new(self.lpr(), self.get_cut_pool());
        self.md().debug_solution.check_cut(&self.inds, &self.vals, rhs);
        let globaldom = self.worker().get_global_domain();
        cut_gen.generate_conflict(&self.localdom, globaldom, &mut self.inds, &mut self.vals, &mut rhs);
    }

    /// The body both `stashCurrentNode` and `stashOpenNodes` repeat for the
    /// node on top of the stack.
    fn stash_top_node(&mut self) {
        let oldchangedcols = self.localdom.get_changed_cols().len();
        let mut prune = self.nodestack.last().unwrap().lower_bound > self.get_cutoff_bound();
        if !prune {
            self.localdom.propagate();
            self.localdom.clear_changed_cols_from(oldchangedcols);
            prune = self.localdom.infeasible();
            if prune {
                let globaldom = self.worker().get_global_domain();
                let pool = self.get_conflict_pool();
                let pc = self.pc();
                self.localdom.conflict_analysis(pool, globaldom, pc);
            }
        }
        if !prune {
            let top = self.nodestack.last().unwrap();
            let olb = self.localdom.get_objective_lower_bound();
            // std::max(a, b): `a` unless `a < b`
            let lb = if top.lower_bound < olb { olb } else { top.lower_bound };
            let estimate = top.estimate;
            let depth = self.get_current_depth();
            self.stash_node_to_processed(lb, estimate, depth);
        } else {
            self.md().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound());
            if self.count_tree_weight {
                self.treeweight += std_ldexp(1.0, 1 - self.get_current_depth());
            }
        }
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
    }

    /// The body of `backtrack` and of `backtrackPlunge` (`plunge`), which
    /// always recovers the basis and sends a child whose bound exceeds the
    /// optimality limit to the processed nodes instead of diving into it.
    fn backtrack_impl(&mut self, recover_basis: bool, plunge: bool) -> bool {
        if self.nodestack.is_empty() {
            return false;
        }
        debug_assert!(self.nodestack.last().unwrap().opensubtrees == 0);
        loop {
            while self.nodestack.last().unwrap().opensubtrees == 0 {
                self.count_tree_weight = true;
                self.depthoffset += self.nodestack.last().unwrap().skip_depth_count as HighsInt;
                if self.nodestack.len() == 1 {
                    if recover_basis {
                        if let Some(b) = self.nodestack.last_mut().unwrap().node_basis.take() {
                            self.lpr().set_stored_basis(Some(b));
                        }
                    }
                    self.nodestack.pop();
                    self.localdom.backtrack_to_global();
                    self.lpr().flush_domain(&mut self.localdom, false);
                    if recover_basis {
                        self.lpr().recover_basis();
                    }
                    return false;
                }

                self.nodestack.pop();
                self.localdom.backtrack();

                if self.nodestack.last().unwrap().opensubtrees != 0 {
                    self.count_tree_weight = self.nodestack.last().unwrap().skip_depth_count == 0;
                    // repropagate the node, as it may have become infeasible due
                    // to conflicts
                    let old_num_domchgs = self.localdom.get_num_domain_changes();
                    let old_num_changed_cols = self.localdom.get_changed_cols().len();
                    self.localdom.propagate();
                    if !self.localdom.infeasible() && old_num_domchgs != self.localdom.get_num_domain_changes() {
                        let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
                        if let Some(o) = orbits {
                            o.orbital_fixing(&mut self.localdom);
                        } else {
                            self.get_symmetries().propagate_orbitopes(&mut self.localdom);
                        }
                    }
                    if self.localdom.infeasible() {
                        self.localdom.clear_changed_cols_from(old_num_changed_cols);
                        if self.count_tree_weight {
                            self.treeweight += std_ldexp(1.0, -self.get_current_depth());
                        }
                        self.nodestack.last_mut().unwrap().opensubtrees = 0;
                    }
                }
            }

            {
                let currnode = self.nodestack.last_mut().unwrap();
                debug_assert!(currnode.opensubtrees == 1);
                currnode.opensubtrees = 0;
                Self::flip_branching_decision_of(currnode);
            }
            let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
            let num_changed_cols = self.localdom.get_changed_cols().len();
            let decision = self.nodestack.last().unwrap().branchingdecision;
            let pass_stabilizer = self.orbits_valid_in_child_node(&decision);
            self.localdom.change_bound(decision, Reason::branching());
            let (lower_bound, other_child_lb, estimate) = {
                let c = self.nodestack.last().unwrap();
                (c.lower_bound, c.other_child_lb, c.estimate)
            };
            // std::max(a, b): `a` unless `a < b`
            let mut nodelb = if lower_bound < other_child_lb { other_child_lb } else { lower_bound };
            let mut prune = nodelb > self.get_cutoff_bound() || self.localdom.infeasible();
            if !prune {
                self.localdom.propagate();
                prune = self.localdom.infeasible();
                if prune {
                    let globaldom = self.worker().get_global_domain();
                    let pool = self.get_conflict_pool();
                    let pc = self.pc();
                    self.localdom.conflict_analysis(pool, globaldom, pc);
                }
            }
            if !prune {
                self.get_symmetries().propagate_orbitopes(&mut self.localdom);
                prune = self.localdom.infeasible();
            }
            let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
            if !prune && pass_stabilizer {
                if let Some(o) = &orbits {
                    o.orbital_fixing(&mut self.localdom);
                    prune = self.localdom.infeasible();
                }
            }
            if prune {
                self.localdom.backtrack();
                self.localdom.clear_changed_cols_from(num_changed_cols);
                if self.count_tree_weight {
                    self.treeweight += std_ldexp(1.0, -self.get_current_depth());
                }
                continue;
            }

            if plunge {
                let olb = self.localdom.get_objective_lower_bound();
                if nodelb < olb {
                    nodelb = olb;
                }
                let node_to_queue = nodelb > self.worker().get_optimality_limit();
                if node_to_queue {
                    let depth = self.get_current_depth() + 1;
                    self.stash_node_to_processed(nodelb, estimate, depth);
                    self.localdom.backtrack();
                    self.localdom.clear_changed_cols_from(num_changed_cols);
                    continue;
                }
            }

            let basis = self.nodestack.last().unwrap().node_basis.clone();
            let mut child = NodeData::new(nodelb, estimate, basis, if pass_stabilizer { orbits } else { None });
            self.lpr().flush_domain(&mut self.localdom, false);
            child.domgchg_stack_pos = domchg_pos;
            self.nodestack.push(child);
            break;
        }

        if recover_basis {
            if let Some(b) = self.nodestack.last().unwrap().node_basis.clone() {
                self.lpr().set_stored_basis(Some(b));
                self.lpr().recover_basis();
            }
        }

        true
    }
}
