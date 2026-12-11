//! Port of `mip/HighsSearch.h` and `mip/HighsSearch.cpp`.
use crate::lp_data::h_const::kHighsInf;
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
        todo!("HighsSearch::HighsSearch")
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
        todo!("HighsSearch::orbitsValidInChildNode")
    }

    pub fn open_child_node(&mut self, col: HighsInt, boundval: f64, branchpoint: f64, boundtype: HighsBoundType) {
        todo!("HighsSearch::openChildNode")
    }

    pub fn stash_node_to_processed(&mut self, lb: f64, estimate: f64, depth: HighsInt) {
        todo!("HighsSearch::stashNodeToProcessed")
    }

    pub fn set_rins_neighbourhood(&mut self, basesol: &[f64], relaxsol: &[f64]) {
        todo!("HighsSearch::setRINSNeighbourhood")
    }

    pub fn set_rens_neighbourhood(&mut self, lpsol: &[f64]) {
        todo!("HighsSearch::setRENSNeighbourhood")
    }

    pub fn get_cutoff_bound(&self) -> f64 {
        todo!("HighsSearch::getCutoffBound")
    }

    pub fn set_lp_relaxation(&mut self, lp: *mut HighsLpRelaxation) {
        self.lp = lp;
    }

    pub fn check_sol(&self, sol: &[f64], integerfeasible: &mut bool) -> f64 {
        todo!("HighsSearch::checkSol")
    }

    pub fn create_new_node(&mut self) {
        todo!("HighsSearch::createNewNode")
    }

    pub fn cutoff_node(&mut self) {
        todo!("HighsSearch::cutoffNode")
    }

    pub fn branch_downwards(&mut self, col: HighsInt, newub: f64, branchpoint: f64) {
        todo!("HighsSearch::branchDownwards")
    }

    pub fn branch_upwards(&mut self, col: HighsInt, newlb: f64, branchpoint: f64) {
        todo!("HighsSearch::branchUpwards")
    }

    pub fn flip_branching_decision(&mut self, node: &mut NodeData) {
        todo!("HighsSearch::flipBranchingDecision")
    }

    pub fn set_min_reliable(&mut self, minreliable: HighsInt) {
        todo!("HighsSearch::setMinReliable")
    }

    pub fn set_heuristic(&mut self, inheuristic: bool) {
        self.inheuristic = inheuristic;
        if inheuristic {
            self.childselrule = ChildSelectionRule::kHybridInferenceCost;
        }
    }

    pub fn add_bound_exceeding_conflict(&mut self) {
        todo!("HighsSearch::addBoundExceedingConflict")
    }

    pub fn reset_local_domain(&mut self) {
        todo!("HighsSearch::resetLocalDomain")
    }

    pub fn get_heuristic_lp_iterations(&self) -> i64 {
        todo!("HighsSearch::getHeuristicLpIterations")
    }

    pub fn get_total_lp_iterations(&self) -> i64 {
        todo!("HighsSearch::getTotalLpIterations")
    }

    pub fn get_local_lp_iterations(&self) -> i64 {
        todo!("HighsSearch::getLocalLpIterations")
    }

    pub fn get_local_nodes(&mut self) -> &mut i64 {
        &mut self.nnodes
    }

    pub fn get_local_leaves(&mut self) -> &mut i64 {
        &mut self.nleaves
    }

    pub fn get_strong_branching_lp_iterations(&self) -> i64 {
        todo!("HighsSearch::getStrongBranchingLpIterations")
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
        todo!("HighsSearch::stashOpenNodes")
    }

    pub fn stash_current_node(&mut self) {
        todo!("HighsSearch::stashCurrentNode")
    }

    pub fn flush_statistics(&mut self, mipsolver: &mut HighsMipSolver) {
        todo!("HighsSearch::flushStatistics")
    }

    pub fn reset_statistics(&mut self) {
        todo!("HighsSearch::resetStatistics")
    }

    pub fn install_node(&mut self, node: OpenNode) {
        todo!("HighsSearch::installNode")
    }

    pub fn add_infeasible_conflict(&mut self) {
        todo!("HighsSearch::addInfeasibleConflict")
    }

    pub fn select_branching_candidate(&mut self, max_sb_iters: i64, down_node_lb: &mut f64, up_node_lb: &mut f64) -> HighsInt {
        todo!("HighsSearch::selectBranchingCandidate")
    }

    pub fn eval_unreliable_branch_cands(&mut self) {
        todo!("HighsSearch::evalUnreliableBranchCands")
    }

    pub fn get_parent_node_data(&self) -> Option<&NodeData> {
        todo!("HighsSearch::getParentNodeData")
    }

    pub fn evaluate_node(&mut self) -> NodeResult {
        todo!("HighsSearch::evaluateNode")
    }

    pub fn branch(&mut self) -> NodeResult {
        todo!("HighsSearch::branch")
    }

    /// `backtrack(recoverBasis = true)`.
    pub fn backtrack(&mut self, recover_basis: bool) -> bool {
        todo!("HighsSearch::backtrack")
    }

    pub fn backtrack_plunge(&mut self) -> bool {
        todo!("HighsSearch::backtrackPlunge")
    }

    pub fn backtrack_until_depth(&mut self, target_depth: HighsInt) -> bool {
        todo!("HighsSearch::backtrackUntilDepth")
    }

    /// `printDisplayLine(first, header = false)`.
    pub fn print_display_line(&mut self, first: u8, header: bool) {
        todo!("HighsSearch::printDisplayLine")
    }

    /// `dive(nodeLim = INT64_MAX)`.
    pub fn dive(&mut self, node_lim: i64) -> NodeResult {
        todo!("HighsSearch::dive")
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

    /// `solveDepthFirst(maxbacktracks = 1, maxnodes = INT64_MAX)`.
    pub fn solve_depth_first(&mut self, maxbacktracks: i64, maxnodes: i64) {
        todo!("HighsSearch::solveDepthFirst")
    }

    pub fn get_feas_tol(&self) -> f64 {
        todo!("HighsSearch::getFeasTol")
    }

    pub fn get_upper_limit(&self) -> f64 {
        todo!("HighsSearch::getUpperLimit")
    }

    pub fn get_epsilon(&self) -> f64 {
        todo!("HighsSearch::getEpsilon")
    }

    pub fn get_root_lp_sol(&self) -> &Vec<f64> {
        todo!("HighsSearch::getRootLpSol")
    }

    pub fn get_integral_cols(&self) -> &Vec<HighsInt> {
        todo!("HighsSearch::getIntegralCols")
    }

    /// `getDomain() const`: the global domain of the worker.
    pub fn get_domain(&self) -> &mut HighsDomain {
        todo!("HighsSearch::getDomain")
    }

    pub fn get_conflict_pool(&self) -> &mut HighsConflictPool {
        todo!("HighsSearch::getConflictPool")
    }

    pub fn get_cut_pool(&self) -> &mut HighsCutPool {
        todo!("HighsSearch::getCutPool")
    }

    pub fn get_node_queue(&self) -> &HighsNodeQueue {
        todo!("HighsSearch::getNodeQueue")
    }

    /// `checkLimits(nodeOffset = 0)`.
    pub fn check_limits(&self, node_offset: i64) -> bool {
        todo!("HighsSearch::checkLimits")
    }

    pub fn check_local_limits(&self) -> bool {
        todo!("HighsSearch::checkLocalLimits")
    }

    pub fn get_symmetries(&self) -> &mut HighsSymmetries {
        todo!("HighsSearch::getSymmetries")
    }

    /// `addIncumbent(sol, solobj, solution_source, print_display_line = true)`.
    pub fn add_incumbent(&mut self, sol: &[f64], solobj: f64, solution_source: i32, print_display_line: bool) -> bool {
        todo!("HighsSearch::addIncumbent")
    }
}
