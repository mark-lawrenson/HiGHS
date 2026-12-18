//! Port of `mip/HighsSearch.h` and `mip/HighsSearch.cpp`.
#![forbid(unsafe_code)]
use crate::lp_data::h_const::{HighsModelStatus, kHighsIInf, kHighsInf};
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_domain::{Propagation, Reason};
use crate::mip::highs_mip_solver_data::MipProgress;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_utils::fractionality;
use crate::lp_data::h_struct::HighsBasis;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_lp_relaxation::{DualProofTargets, HighsLpRelaxation, LpDomain, Playground, Status};
use crate::mip::highs_mip_solver_data::{kSolutionSourceBranching, kSolutionSourceEvaluateNode, kSolutionSourceHeuristic};
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::lp_data::h_const::{kHighsOnString, kSolutionStatusFeasible};
use crate::simplex::simplex_const::{kSimplexStrategyDual, kSimplexStrategyPrimal};
use crate::io::highs_io::{c_format_g, highs_log_user};
use crate::lp_data::h_const::HighsLogType;
use crate::mip::highs_mip_worker::ActiveWorker;
use crate::mip::highs_node_queue::OpenNode;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::presolve::highs_symmetry::{StabilizerOrbitWorkspace, StabilizerOrbits};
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

pub(super) struct SearchStatistics {
    nodes: i64,
    leaves: i64,
    treeweight: HighsCDouble,
    lpiterations: i64,
    heurlpiterations: i64,
    sblpiterations: i64,
}

impl SearchStatistics {
    pub(super) fn merge(self, progress: &mut MipProgress, pruned: &mut HighsCDouble, heur_iters: &mut i64, sb_iters: &mut i64) {
        progress.num_nodes += self.nodes;
        progress.num_leaves += self.leaves;
        *pruned += self.treeweight;
        progress.total_lp_iterations += self.lpiterations;
        *heur_iters += self.heurlpiterations;
        *sb_iters += self.sblpiterations;
    }
}

pub struct HighsSearch {
    pub localdom: Box<HighsDomain>,
    // RENS and RINS learn branching costs on a private copy.
    heuristic_costs: Option<HighsPseudocost>,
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
    pub count_tree_weight: bool,

    pub childselrule: ChildSelectionRule,

    pub subrootsol: Vec<f64>,
    pub nodestack: Vec<NodeData>,
    pub stabilizer_orbit_workspace: StabilizerOrbitWorkspace,
    pub reliableatnode: HighsHashTable<HighsInt, i32>,
}

impl HighsSearch {
    pub fn new(submip: bool, global: &HighsDomain, propagation: Propagation<'_>) -> Self {
        // Worker searches are created between batches, before the master pools lock.
        debug_assert!(!propagation.state.parallel);
        let localdom = HighsDomain::clone_boxed(global, None);
        let childselrule = if submip { ChildSelectionRule::kHybridInferenceCost } else { ChildSelectionRule::kRootSol };
        Self::from_domain(localdom, propagation, childselrule)
    }

    fn from_domain(mut localdom: Box<HighsDomain>, propagation: Propagation<'_>, childselrule: ChildSelectionRule) -> Self {
        // the infeasibility flag is overwritten and lost when setDomainChangeStack
        // is called. therefore, assert that localdom is not infeasible here.
        debug_assert!(!localdom.infeasible());
        localdom.set_domain_change_stack(propagation, &[]);
        HighsSearch {
            localdom,
            heuristic_costs: None,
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
            count_tree_weight: true,
            childselrule,
            subrootsol: Vec::new(),
            nodestack: Vec::new(),
            stabilizer_orbit_workspace: StabilizerOrbitWorkspace::default(),
            reliableatnode: HighsHashTable::new(),
        }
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

    pub fn orbits_valid_in_child_node(&self, worker: &ActiveWorker<'_>, branch_chg: &HighsDomainChange) -> bool {
        let branch_col = branch_chg.column;
        // if the variable is integral or we are in an up branch the stabilizer
        // only stays valid if the column has been stabilized
        let curr_node = self.nodestack.last().unwrap();
        match &curr_node.stabilizer_orbits {
            None => return true,
            Some(o) => {
                if o.orbit_cols.is_empty() || o.is_stabilized(worker.context.plan().symmetries, branch_col) {
                    return true;
                }
            }
        }
        // a down branch stays valid if the variable is binary
        branch_chg.boundtype == HighsBoundType::kUpper && self.localdom.is_global_binary(branch_chg.column)
    }

    pub fn open_child_node(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, boundval: f64, branchpoint: f64, boundtype: HighsBoundType) {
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
        let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
        self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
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

    pub fn stash_node_to_processed(&mut self, worker: &mut ActiveWorker<'_>, lb: f64, estimate: f64, depth: HighsInt) {
        let mut branch_positions: Vec<HighsInt> = Vec::new();
        let domchg_stack = self.localdom.get_reduced_domain_change_stack(&mut branch_positions);
        worker.state.processed_nodes
            .push((OpenNode::new(domchg_stack, branch_positions, lb, estimate, depth), self.count_tree_weight));
    }

    pub fn set_rins_neighbourhood(&mut self, worker: &ActiveWorker<'_>, basesol: &[f64], relaxsol: &[f64]) {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let feastol = inputs.progress.feastol;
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
                    ld.change_bound_col(inputs.propagation(), HighsBoundType::kLower, i, v, Reason::unspecified());
                }
                if ld.col_upper_[iu] > intval {
                    let v = if intval < ld.col_lower_[iu] { ld.col_lower_[iu] } else { intval };
                    ld.change_bound_col(inputs.propagation(), HighsBoundType::kUpper, i, v, Reason::unspecified());
                }
            }
        }
    }

    pub fn set_rens_neighbourhood(&mut self, worker: &ActiveWorker<'_>, lpsol: &[f64]) {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let feastol = inputs.progress.feastol;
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
                ld.change_bound_col(inputs.propagation(), HighsBoundType::kLower, i, v, Reason::unspecified());
                if ld.infeasible() {
                    return;
                }
            }
            if ld.col_upper_[iu] > upval {
                let v = if upval < ld.col_lower_[iu] { ld.col_lower_[iu] } else { upval };
                ld.change_bound_col(inputs.propagation(), HighsBoundType::kUpper, i, v, Reason::unspecified());
                if ld.infeasible() {
                    return;
                }
            }
        }
    }

    pub fn get_cutoff_bound(&self, worker: &ActiveWorker<'_>) -> f64 {
        // std::min(a, b): `a` unless `b < a`
        let a = worker.get_upper_limit();
        if self.upper_limit < a { self.upper_limit } else { a }
    }

    pub fn check_sol(&self, worker: &ActiveWorker<'_>, sol: &[f64], integerfeasible: &mut bool) -> f64 {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let mut objval = HighsCDouble::from(0.0);
        *integerfeasible = true;
        for i in 0..ms.num_col() {
            objval += HighsCDouble::from(sol[i as usize]) * ms.col_cost(i);
            if !*integerfeasible || !ms.is_col_integer(i) {
                continue;
            }
            if fractionality(sol[i as usize], None) > inputs.progress.feastol {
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

    pub fn branch_downwards(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, newub: f64, branchpoint: f64) {
        self.open_child_node(worker, col, newub, branchpoint, HighsBoundType::kUpper);
    }

    pub fn branch_upwards(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, newlb: f64, branchpoint: f64) {
        self.open_child_node(worker, col, newlb, branchpoint, HighsBoundType::kLower);
    }

    pub fn flip_branching_decision(&mut self, node: &mut NodeData) {
        Self::flip_branching_decision_of(node);
    }

    pub(super) fn heuristic(worker: &ActiveWorker<'_>) -> Self {
        let localdom = HighsDomain::clone_boxed(worker.global, worker.locked_pools());
        let mut search = Self::from_domain(localdom, worker.mipdata().propagation(), ChildSelectionRule::kHybridInferenceCost);
        search.heuristic_costs = Some(worker.pc.clone());
        search
    }

    fn add_bound_exceeding_conflict(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation) {
        if worker.get_upper_limit() != kHighsInf {
            let mut rhs = 0.0;
            let ul = worker.get_upper_limit();
            if lp.compute_dual_proof(worker.context.view(&worker.context.inputs()), worker.global, ul, &mut self.inds, &mut self.vals, &mut rhs) {
                if let Some(serial) = &mut worker.context.cliques {
                    serial.extract(worker.global, &self.inds, &self.vals, rhs);
                }
                if worker.global.infeasible() {
                    return;
                }
                self.conflict_from_proof(worker, lp, rhs);
            }
        }
    }

    pub fn reset_local_domain(&mut self, global: &HighsDomain, lp: &mut HighsLpRelaxation) {
        lp.reset_to_global_domain(global);
        self.localdom.assign_from(global, None);
    }

    pub fn get_heuristic_lp_iterations(&self, worker: &ActiveWorker<'_>) -> i64 {
        self.heurlpiterations + worker.mipdata().heuristic_lp_iterations
    }

    pub fn get_total_lp_iterations(&self, worker: &ActiveWorker<'_>) -> i64 {
        self.lpiterations + worker.mipdata().progress.total_lp_iterations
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

    pub fn get_strong_branching_lp_iterations(&self, worker: &ActiveWorker<'_>) -> i64 {
        self.sblpiterations + worker.mipdata().sb_lp_iterations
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

    pub fn stash_open_nodes(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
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
            self.backtrack(worker, lp, false);
        }

        while !self.nodestack.is_empty() {
            self.stash_top_node(worker);
            self.backtrack(worker, lp, false);
        }

        lp.flush_domain(&mut self.localdom, false);
        if let Some(basis) = basis {
            if basis.row_status.len() as HighsInt == lp.num_rows() {
                lp.set_stored_basis(Some(basis));
            }
            lp.recover_basis();
        }
    }

    pub fn stash_current_node(&mut self, worker: &mut ActiveWorker<'_>) {
        self.stash_top_node(worker);
    }

    pub(super) fn take_statistics(&mut self) -> SearchStatistics {
        let stats = SearchStatistics {
            nodes: self.nnodes,
            leaves: self.nleaves,
            treeweight: self.treeweight,
            lpiterations: self.lpiterations,
            heurlpiterations: self.heurlpiterations,
            sblpiterations: self.sblpiterations,
        };
        self.reset_statistics();
        stats
    }

    pub fn reset_statistics(&mut self) {
        self.nnodes = 0;
        self.nleaves = 0;
        self.treeweight = HighsCDouble::from(0.0);
        self.lpiterations = 0;
        self.heurlpiterations = 0;
        self.sblpiterations = 0;
    }

    pub fn install_node(&mut self, worker: &mut ActiveWorker<'_>, node: OpenNode) {
        let md = worker.mipdata();
        self.localdom.set_domain_change_stack_with_branching(md.propagation(), md.detect_symmetries, &node.domchgstack, &node.branchings);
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
                if !worker.global.is_binary(col) || (ch.boundtype == HighsBoundType::kLower && ch.boundval == 1.0) {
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

    fn add_infeasible_conflict(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        let mut rhs = 0.0;
        if *lp.get_lp_solver().get_model_status() == HighsModelStatus::kObjectiveBound {
            lp.perform_aging(worker.context.view(&worker.context.inputs()), None);
        }
        if lp.compute_dual_inf_proof(worker.global, &mut self.inds, &mut self.vals, &mut rhs) {
            if worker.global.infeasible() {
                return;
            }
            self.conflict_from_proof(worker, lp, rhs);
        }
    }

    pub(super) fn select_branching_candidate(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, max_sb_iters: i64, down_node_lb: &mut f64, up_node_lb: &mut f64) -> HighsInt {
        debug_assert!(!lp.get_fractional_integers().is_empty());
        // the C++ holds a reference; only `resolveLp` changes the list, and
        // strong branching solves with `run`
        let fracints: Vec<(HighsInt, f64)> = lp.get_fractional_integers().clone();
        let numfrac = fracints.len();
        let lb = self.get_current_lower_bound();
        let mut sb = SbScores {
            upscore: vec![kHighsInf; numfrac],
            downscore: vec![kHighsInf; numfrac],
            upscorereliable: vec![false; numfrac],
            downscorereliable: vec![false; numfrac],
            upbound: vec![lb; numfrac],
            downbound: vec![lb; numfrac],
        };

        // initialize up and down scores of variables that have a reliable
        // pseudocost so that they do not get evaluated
        let inputs = worker.context.inputs();
        let feastol = inputs.progress.feastol;
        let log_options = &worker.context.view(&inputs).options().log_options;
        for k in 0..numfrac {
            let (col, fracval) = fracints[k];
            let c = col as usize;

            let lower_residual = (fracval - self.localdom.col_lower_[c]) - feastol;
            if !(lower_residual > 0.0) {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "HighsSearch::selectBranchingCandidate Error fracval = {} <= {} = {} + {} = localdom.col_lower_[col] + getFeasTol(): Residual {}\n",
                        c_format_g(fracval, 6),
                        c_format_g(self.localdom.col_lower_[c] + feastol, 6),
                        c_format_g(self.localdom.col_lower_[c], 6),
                        c_format_g(feastol, 6),
                        c_format_g(lower_residual, 6)
                    ),
                );
            }
            let upper_residual = (self.localdom.col_upper_[c] - fracval) - feastol;
            if !(upper_residual > 0.0) {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "HighsSearch::selectBranchingCandidate Error fracval = {} >= {} = {} - {} = localdom.col_upper_[col] - getFeasTol(): Residual {}\n",
                        c_format_g(fracval, 6),
                        c_format_g(self.localdom.col_upper_[c] - feastol, 6),
                        c_format_g(self.localdom.col_upper_[c], 6),
                        c_format_g(feastol, 6),
                        c_format_g(upper_residual, 6)
                    ),
                );
            }

            let pc = self.pc(worker);
            if pc.is_reliable(col) {
                sb.upscore[k] = pc.get_pseudocost_up(col, fracval);
                sb.downscore[k] = pc.get_pseudocost_down(col, fracval);
                sb.upscorereliable[k] = true;
                sb.downscorereliable[k] = true;
            } else {
                let flags = self.branching_var_reliable_at_node_flags(col);
                if flags & kUpReliable != 0 {
                    sb.upscore[k] = pc.get_pseudocost_up(col, fracval);
                    sb.upscorereliable[k] = true;
                }
                if flags & kDownReliable != 0 {
                    sb.downscore[k] = pc.get_pseudocost_down(col, fracval);
                    sb.downscorereliable[k] = true;
                }
            }
        }

        let mut min_score = feastol;
        let mut playground = lp.playground(worker);

        loop {
            let worker = &mut *playground.worker;
            let must_stop = self.get_strong_branching_lp_iterations(worker) >= max_sb_iters || self.check_limits(worker, 0);

            let candidate = self.select_best_score(worker, &fracints, &mut sb, &mut min_score, must_stop);
            let cu = candidate as usize;

            if (sb.upscorereliable[cu] && sb.downscorereliable[cu]) || must_stop {
                *down_node_lb = sb.downbound[cu];
                *up_node_lb = sb.upbound[cu];
                return candidate;
            }

            let ul = worker.get_upper_limit();
            playground.lp.set_objective_limit(worker.context.view(&worker.context.inputs()), ul);

            let col = fracints[cu].0;
            let pc = self.pc(worker);
            // std::make_pair(downscore, avgInfDown) >= std::make_pair(upscore, avgInfUp)
            let (d0, d1) = (sb.downscore[cu], pc.get_avg_inferences_down(col));
            let (u0, u1) = (sb.upscore[cu], pc.get_avg_inferences_up(col));
            let down_not_less = !(d0 < u0 || (!(u0 < d0) && d1 < u1));
            let upbranch = !(!sb.downscorereliable[cu] && (sb.upscorereliable[cu] || down_not_less));
            if self.strong_branch(&mut playground, &fracints, &mut sb, candidate, upbranch) {
                return -1;
            }
        }
    }


    pub fn get_parent_node_data(&self) -> Option<&NodeData> {
        if self.nodestack.len() <= 1 {
            return None;
        }
        Some(&self.nodestack[self.nodestack.len() - 2])
    }

    pub(super) fn evaluate_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> NodeResult {
        self.evaluate_node_lp(worker, lp, true)
    }

    fn evaluate_node_lp(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, use_worker: bool) -> NodeResult {
        debug_assert!(!self.nodestack.is_empty());
        let top = self.nodestack.len() - 1;
        let parent = self.parent_info();

        if self.heuristic_costs.is_none() && self.nodestack[top].lower_bound > worker.get_optimality_limit() {
            return NodeResult::kSubOptimal;
        }

        self.localdom.propagate(worker.mipdata().propagation());

        if self.heuristic_costs.is_none() && !self.localdom.infeasible() {
            let sym = worker.context.plan().symmetries;
            if sym.num_perms > 0
                && self.nodestack[top].stabilizer_orbits.is_none()
                && parent.as_ref().map_or(true, |p| !p.has_orbits || !p.orbit_cols_empty)
            {
                let orbits = sym.compute_stabilizer_orbits(&self.localdom, &mut self.stabilizer_orbit_workspace);
                self.nodestack[top].stabilizer_orbits = Some(orbits);
            }
            if let Some(o) = self.nodestack[top].stabilizer_orbits.clone() {
                o.orbital_fixing(worker.mipdata().propagation(), sym, &mut self.localdom);
            } else {
                sym.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
            }
        }
        if let Some(p) = &parent {
            let inferences = self.localdom.get_domain_change_stack().len() as i64 - (self.nodestack[top].domgchg_stack_pos as i64 + 1);
            self.pc_mut(worker).add_inference_observation(p.branchingdecision.column,
            inferences as HighsInt,
            p.branchingdecision.boundtype == HighsBoundType::kLower,);
        }

        let mut result = NodeResult::kOpen;

        if self.localdom.infeasible() {
            result = NodeResult::kDomainInfeasible;
            self.node_domain_infeasible(worker, &parent);
        } else {
            lp.flush_domain(&mut self.localdom, false);
            let inputs = worker.context.inputs();
            let solver = worker.context.view(&inputs);
            lp.set_objective_limit(solver, worker.get_upper_limit());

            let oldnumiters = lp.get_num_lp_iterations();
            let result_lp = if use_worker {
                lp.resolve_worker_lp(worker, Some(&mut self.localdom))
            } else {
                // The fresh model-only LP uses the master's proof bounds even in a parallel dive.
                let domain = LpDomain::Local { changes: Some(&mut self.localdom), global: solver.master_domain(worker.global) };
                lp.resolve_lp(solver, worker.cutpool, domain, inputs.progress.upper_limit)
            };
            let status = result_lp.finish_worker(worker);
            self.lpiterations += lp.get_num_lp_iterations() - oldnumiters;
            // As in C++, a node LP that fails without hitting a limit stays
            // open: branch() finds no candidate and resolves the node with a
            // fresh LP
            if status == Status::kError && lp.failure_status() != HighsModelStatus::kSolveError {
                if use_worker && self.heuristic_costs.is_none() {
                    worker.state.lp_stop = Some(lp.failure_status());
                }
                return NodeResult::kOpen;
            }

            let olb = self.localdom.get_objective_lower_bound();
            self.nodestack[top].lower_bound = smax(olb, self.nodestack[top].lower_bound);

            if self.localdom.infeasible() {
                result = NodeResult::kDomainInfeasible;
                self.node_domain_infeasible(worker, &parent);
            } else if HighsLpRelaxation::scaled_optimal(status) {
                lp.store_basis();
                let inputs = worker.context.inputs();
                let solver = worker.context.view(&inputs);
                lp.perform_aging(solver, None);

                {
                    let estimate = lp.compute_best_estimate(solver, self.pc(worker));
                    let cn = &mut self.nodestack[top];
                    cn.node_basis = lp.get_stored_basis();
                    cn.estimate = estimate;
                    cn.lp_objective = lp.get_objective();
                }

                if let Some(p) = &parent {
                    if p.lp_objective != -kHighsInf && p.branching_point != p.branchingdecision.boundval {
                        let delta = p.branchingdecision.boundval - p.branching_point;
                        let objdelta = smax(0.0, self.nodestack[top].lp_objective - p.lp_objective);
                        self.pc_mut(worker).add_observation(p.branchingdecision.column, delta, objdelta);
                    }
                }

                if HighsLpRelaxation::unscaled_primal_feasible(status) && lp.get_fractional_integers().is_empty() {
                    let cutoffbnd = self.get_cutoff_bound(worker);
                    let source = if self.heuristic_costs.is_some() { kSolutionSourceHeuristic } else { kSolutionSourceEvaluateNode };
                    let sol: &[f64] = &lp.get_lp_solver().get_solution().col_value;
                    worker.publish(sol, lp.get_objective(), source, true);
                    if worker.get_upper_limit() < cutoffbnd {
                        lp.set_objective_limit(worker.context.view(&worker.context.inputs()), worker.get_upper_limit());
                    }
                }

                if result == NodeResult::kOpen {
                    if HighsLpRelaxation::unscaled_dual_feasible(status) {
                        let inputs = worker.context.inputs();
                        let solver = worker.context.view(&inputs);
                        let cn = &mut self.nodestack[top];
                        cn.lower_bound = smax(cn.lp_objective, cn.lower_bound);

                        if self.nodestack[top].lower_bound > self.get_cutoff_bound(worker) {
                            result = NodeResult::kBoundExceeding;
                            self.add_bound_exceeding_conflict(worker, lp);
                        } else if worker.get_upper_limit() != kHighsInf {
                            if self.heuristic_costs.is_none() {
                                let gap = worker.get_upper_limit() - lp.get_objective();
                                let threshold = gap + smax(10.0 * inputs.progress.feastol, inputs.progress.epsilon * gap);
                                let globaldom = &mut *worker.global;
                                let pool = &mut *worker.conflicts;
                                let pc = &mut *worker.pc;
                                lp.compute_basic_degenerate_duals(solver, worker.cutpool, threshold, Some(DualProofTargets {
                                    local: &mut self.localdom, global: globaldom, conflicts: pool, pseudocost: pc,
                                }));
                            }
                            let ul = worker.get_upper_limit();
                            HighsRedcostFixing::propagate_red_cost(solver, &mut self.localdom, worker.global, lp, worker.conflicts, worker.pc, ul);
                            self.localdom.propagate(worker.mipdata().propagation());
                            if self.localdom.infeasible() {
                                result = NodeResult::kDomainInfeasible;
                                self.node_domain_infeasible(worker, &parent);
                            } else if !self.localdom.get_changed_cols().is_empty() {
                                return self.evaluate_node_lp(worker, lp, use_worker);
                            }
                        } else if self.heuristic_costs.is_none() {
                            let globaldom = &mut *worker.global;
                            let pool = &mut *worker.conflicts;
                            let pc = &mut *worker.pc;
                            lp.compute_basic_degenerate_duals(solver, worker.cutpool, kHighsInf, Some(DualProofTargets {
                                local: &mut self.localdom, global: globaldom, conflicts: pool, pseudocost: pc,
                            }));
                            self.localdom.propagate(worker.mipdata().propagation());
                            if self.localdom.infeasible() {
                                result = NodeResult::kDomainInfeasible;
                                self.node_domain_infeasible(worker, &parent);
                            } else if !self.localdom.get_changed_cols().is_empty() {
                                return self.evaluate_node_lp(worker, lp, use_worker);
                            }
                        }
                    } else if lp.get_objective() > self.get_cutoff_bound(worker) {
                        // the LP is not solved to dual feasibility due to
                        // scaling/numerics therefore we compute a conflict
                        // constraint as if the LP was bound exceeding and
                        // propagate the local domain again.
                        self.add_bound_exceeding_conflict(worker, lp);
                        self.localdom.propagate(worker.mipdata().propagation());
                        if self.localdom.infeasible() {
                            result = NodeResult::kBoundExceeding;
                        }
                    }
                }
            } else if status == Status::kInfeasible {
                if *lp.get_lp_solver().get_model_status() == HighsModelStatus::kObjectiveBound {
                    result = NodeResult::kBoundExceeding;
                } else {
                    result = NodeResult::kLpInfeasible;
                }
                self.add_infeasible_conflict(worker, lp);
                self.parent_cutoff_observation(worker, &parent);
            }
        }

        if result != NodeResult::kOpen {
            worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
            self.treeweight += std_ldexp(1.0, (1 - self.get_current_depth()) as i32);
            self.nodestack[top].opensubtrees = 0;
        } else if self.heuristic_costs.is_none() && self.nodestack[top].lower_bound > worker.get_optimality_limit() {
            result = NodeResult::kSubOptimal;
            self.add_bound_exceeding_conflict(worker, lp);
        }

        result
    }

    pub(super) fn branch(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> NodeResult {
        debug_assert!(self.localdom.get_changed_cols().is_empty());
        debug_assert!(self.nodestack.last().unwrap().opensubtrees == 2);
        self.nodestack.last_mut().unwrap().branchingdecision.column = -1;
        self.inbranching = true;

        let minrel = self.pc(worker).get_min_reliable();
        let mut child_lb = self.get_current_lower_bound();
        let mut result = NodeResult::kOpen;
        while self.nodestack.last().unwrap().opensubtrees == 2
            && HighsLpRelaxation::scaled_optimal(lp.get_status())
            && !lp.get_fractional_integers().is_empty()
        {
            let mut sbmaxiters: i64 = 0;
            if minrel > 0 {
                let sbiters = self.get_strong_branching_lp_iterations(worker);
                sbmaxiters = 100000
                    + ((self.get_total_lp_iterations(worker) - self.get_heuristic_lp_iterations(worker) - self.get_strong_branching_lp_iterations(worker)) >> 1);
                if worker.context.plan().num_restarts <= 2 {
                    sbmaxiters >>= 2;
                }
                if sbiters > sbmaxiters {
                    self.pc_mut(worker).set_min_reliable(0);
                } else if sbiters > (sbmaxiters >> 1) {
                    let reductionratio = (sbiters - (sbmaxiters >> 1)) as f64 / (sbmaxiters - (sbmaxiters >> 1)) as f64;
                    let minrelreduced = (minrel as f64 - reductionratio * (minrel - 1) as f64) as HighsInt;
                    self.pc_mut(worker).set_min_reliable(minrel.min(minrelreduced));
                }
            }

            let degeneracy_fac = lp.compute_lp_degneracy(&self.localdom);
            let pc = self.pc_mut(worker);
            pc.set_degeneracy_factor(degeneracy_fac);
            if degeneracy_fac >= 10.0 {
                pc.set_min_reliable(0);
            }
            let mut down_node_lb = self.get_current_lower_bound();
            let mut up_node_lb = self.get_current_lower_bound();
            let branchcand = self.select_branching_candidate(worker, lp, sbmaxiters, &mut down_node_lb, &mut up_node_lb);
            if lp.get_status() == Status::kError && lp.failure_status() != HighsModelStatus::kSolveError {
                if self.heuristic_costs.is_none() {
                    worker.state.lp_stop = Some(lp.failure_status());
                }
                break;
            }
            let top = self.nodestack.len() - 1;
            child_lb = self.nodestack[top].lower_bound;
            if branchcand != -1 {
                let branching = lp.get_fractional_integers()[branchcand as usize];
                let col = branching.0;
                let bp = branching.1;
                self.nodestack[top].branchingdecision.column = col;
                self.nodestack[top].branching_point = bp;

                let eps = worker.mipdata().progress.epsilon;
                let feastol = worker.mipdata().progress.feastol;
                let pc = self.pc(worker);
                let up = match self.childselrule {
                    ChildSelectionRule::kUp => true,
                    ChildSelectionRule::kDown => false,
                    ChildSelectionRule::kRootSol => {
                        let mut down_prio = pc.get_avg_inferences_down(col) + eps;
                        let mut up_prio = pc.get_avg_inferences_up(col) + eps;
                        let down_val = bp.floor();
                        let up_val = bp.ceil();
                        if !self.subrootsol.is_empty() {
                            let mut rootsol = self.subrootsol[col as usize];
                            if rootsol < down_val {
                                rootsol = down_val;
                            } else if rootsol > up_val {
                                rootsol = up_val;
                            }
                            up_prio *= 1.0 + (bp - rootsol);
                            down_prio *= 1.0 + (rootsol - bp);
                        } else {
                            if self.nodestack[top].lp_objective != -kHighsInf {
                                self.subrootsol = lp.get_solution().col_value.clone();
                            }
                            if !worker.context.plan().rootlpsol.is_empty() {
                                let mut rootsol = worker.context.plan().rootlpsol[col as usize];
                                if rootsol < down_val {
                                    rootsol = down_val;
                                } else if rootsol > up_val {
                                    rootsol = up_val;
                                }
                                up_prio *= 1.0 + (bp - rootsol);
                                down_prio *= 1.0 + (rootsol - bp);
                            }
                        }
                        up_prio + eps >= down_prio
                    }
                    ChildSelectionRule::kObj => worker.context.model().col_cost_[col as usize] >= 0.0,
                    ChildSelectionRule::kRandom => self.random.bit(),
                    ChildSelectionRule::kBestCost => {
                        !(pc.get_pseudocost_up_offset(col, bp, feastol) > pc.get_pseudocost_down_offset(col, bp, feastol))
                    }
                    ChildSelectionRule::kWorstCost => pc.get_pseudocost_up(col, bp) >= pc.get_pseudocost_down(col, bp),
                    ChildSelectionRule::kDisjunction => {
                        let nq = &worker.mipdata().nodequeue;
                        let numnodesup = nq.num_nodes_up(col);
                        let numnodesdown = nq.num_nodes_down(col);
                        if numnodesup > numnodesdown {
                            true
                        } else if numnodesdown > numnodesup {
                            false
                        } else {
                            worker.context.model().col_cost_[col as usize] >= 0.0
                        }
                    }
                    ChildSelectionRule::kHybridInferenceCost => {
                        let up_score = (1.0 + pc.get_avg_inferences_up(col)) / pc.get_pseudocost_up_offset(col, bp, feastol);
                        let down_score = (1.0 + pc.get_avg_inferences_down(col)) / pc.get_pseudocost_down_offset(col, bp, feastol);
                        up_score >= down_score
                    }
                };
                let cn = &mut self.nodestack[top];
                if up {
                    cn.branchingdecision.boundtype = HighsBoundType::kLower;
                    cn.branchingdecision.boundval = bp.ceil();
                    cn.other_child_lb = down_node_lb;
                    child_lb = up_node_lb;
                } else {
                    cn.branchingdecision.boundtype = HighsBoundType::kUpper;
                    cn.branchingdecision.boundval = bp.floor();
                    cn.other_child_lb = up_node_lb;
                    child_lb = down_node_lb;
                }
                result = NodeResult::kBranched;
                break;
            }

            debug_assert!(!self.localdom.get_changed_cols().is_empty());
            result = self.evaluate_node(worker, lp);
            if result == NodeResult::kSubOptimal {
                break;
            }
        }
        self.inbranching = false;
        let pc = self.pc_mut(worker);
        pc.set_min_reliable(minrel);
        pc.set_degeneracy_factor(1.0);

        let top = self.nodestack.len() - 1;
        debug_assert!(self.nodestack[top].opensubtrees == 2 || self.nodestack[top].opensubtrees == 0);

        if self.nodestack[top].opensubtrees != 2 || result == NodeResult::kSubOptimal {
            return result;
        }

        if self.nodestack[top].branchingdecision.column == -1 {
            let mut bestscore = -1.0;
            // solution branching failed, so choose any integer variable to
            // branch on in case we have a different solution status could happen
            // due to a fail in the LP solution process
            self.pc_mut(worker).set_degeneracy_factor(1e6);
            let feastol = worker.mipdata().progress.feastol;

            for &i in worker.context.plan().integral_cols {
                let iu = i as usize;
                let (lo, hi) = (self.localdom.col_lower_[iu], self.localdom.col_upper_[iu]);
                if hi - lo < 0.5 {
                    continue;
                }
                let fracval = if lo != -kHighsInf && hi != kHighsInf {
                    (0.5 * (lo + hi + 0.5)).floor() + 0.5
                } else if lo != -kHighsInf {
                    lo + 0.5
                } else if hi != kHighsInf {
                    hi - 0.5
                } else {
                    0.5
                };

                let pc = self.pc(worker);
                let score = pc.get_score(i, fracval);
                debug_assert!(score >= 0.0);

                if score > bestscore {
                    bestscore = score;
                    let cost = if HighsLpRelaxation::unscaled_dual_feasible(lp.get_status()) {
                        lp.get_solution().col_dual[iu]
                    } else {
                        worker.context.model().col_cost_[i as usize]
                    };
                    let branch_upwards = if cost.abs() > feastol && self.get_cutoff_bound(worker) < kHighsInf {
                        // branch in direction of worsening cost first
                        cost > 0.0
                    } else if pc.get_avg_inferences_up(i) > pc.get_avg_inferences_down(i) + feastol {
                        true
                    } else if pc.get_avg_inferences_up(i) < pc.get_avg_inferences_down(i) - feastol {
                        false
                    } else {
                        // tie: branch in the direction with the less recent
                        // domain change
                        let mut col_lower_pos: HighsInt = -1;
                        let mut col_upper_pos: HighsInt = -1;
                        let nch = self.localdom.get_num_domain_changes();
                        self.localdom.get_col_lower_pos(i, nch, &mut col_lower_pos);
                        self.localdom.get_col_upper_pos(i, nch, &mut col_upper_pos);
                        col_lower_pos <= col_upper_pos
                    };
                    let cn = &mut self.nodestack[top];
                    if branch_upwards {
                        let upval = fracval.ceil();
                        cn.branching_point = upval;
                        cn.branchingdecision.boundtype = HighsBoundType::kLower;
                        cn.branchingdecision.column = i;
                        cn.branchingdecision.boundval = upval;
                    } else {
                        let downval = fracval.floor();
                        cn.branching_point = downval;
                        cn.branchingdecision.boundtype = HighsBoundType::kUpper;
                        cn.branchingdecision.column = i;
                        cn.branchingdecision.boundval = downval;
                    }
                }
            }

            self.pc_mut(worker).set_degeneracy_factor(1.0);
        }

        if self.nodestack[top].branchingdecision.column == -1 {
            if self.lp_unbounded(worker, lp) {
                return NodeResult::kLpInfeasible;
            }
            if lp.get_status() == Status::kOptimal {
                // if the LP was solved to optimality and all columns are fixed,
                // this assignment is not feasible or has a worse objective in the
                // original space, otherwise the node would not be open
                self.nodestack[top].opensubtrees = 0;
                return NodeResult::kLpInfeasible;
            }
            lp.set_iteration_limit(kHighsIInf);

            // create a fresh LP only with model rows since all integer columns
            // are fixed
            let inputs = worker.context.inputs();
            let ms = worker.context.view(&inputs);
            let mut lp_copy = Box::new(HighsLpRelaxation::new(ms.options()));
            // The fresh LP uses the master bounds even inside a parallel dive.
            if lp_copy.load_model(ms, ms.master_domain(worker.global)).is_err()
                || lp_copy.get_lp_solver_mut().change_cols_bounds_by_range(
                    0, ms.num_col() - 1, &self.localdom.col_lower_, &self.localdom.col_upper_,
                ) == HighsStatus::kError
            {
                if self.heuristic_costs.is_none() {
                    worker.state.lp_stop = Some(HighsModelStatus::kSolveError);
                }
                return NodeResult::kOpen;
            }
            let lp = lp_copy.as_mut();

            // reevaluate the node with LP presolve enabled
            lp.get_lp_solver_mut().set_option_value("presolve", kHighsOnString);
            result = self.evaluate_node_lp(worker, lp, false);
            if result == NodeResult::kOpen && self.lp_unbounded(worker, lp) {
                result = NodeResult::kLpInfeasible;
            }

            if result == NodeResult::kOpen {
                // LP still not solved, reevaluate with primal simplex
                lp.get_lp_solver_mut().clear_solver();
                lp.get_lp_solver_mut().set_option_value("simplex_strategy", kSimplexStrategyPrimal);
                result = self.evaluate_node_lp(worker, lp, false);
                lp.get_lp_solver_mut().set_option_value("simplex_strategy", kSimplexStrategyDual);
                if result == NodeResult::kOpen && self.lp_unbounded(worker, lp) {
                    result = NodeResult::kLpInfeasible;
                }
                if result == NodeResult::kOpen {
                    // LP still not solved, reevaluate with IPM instead of simplex
                    lp.get_lp_solver_mut().clear_solver();
                    lp.get_lp_solver_mut().set_option_value("solver", "ipm");
                    result = self.evaluate_node_lp(worker, lp, false);
                    if result == NodeResult::kOpen && self.lp_unbounded(worker, lp) {
                        result = NodeResult::kLpInfeasible;
                    }
                    if result == NodeResult::kOpen && self.heuristic_costs.is_none() {
                        // Exhausting the fixed-node retries is not an infeasibility proof.
                        worker.state.lp_stop = Some(lp.failure_status());
                    }
                }
            }

            return result;
        }

        // finally open a new node with the branching decision added and
        // remember that we have one open subtree left
        let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        let decision = self.nodestack[top].branchingdecision;
        let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
        self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
        let cn = &mut self.nodestack[top];
        cn.opensubtrees = 1;
        let mut child = NodeData::new(
            smax(child_lb, cn.lower_bound),
            cn.estimate,
            cn.node_basis.clone(),
            if pass_stabilizer { cn.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);

        NodeResult::kBranched
    }

    /// `backtrack(recoverBasis = true)`.
    pub fn backtrack(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, recover_basis: bool) -> bool {
        self.backtrack_impl(worker, lp, recover_basis, false)
    }

    pub fn backtrack_plunge(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> bool {
        self.backtrack_impl(worker, lp, true, true)
    }

    pub fn backtrack_until_depth(&mut self, worker: &ActiveWorker<'_>, lp: &mut HighsLpRelaxation, target_depth: HighsInt) -> bool {
        if self.nodestack.is_empty() {
            return false;
        }
        if self.get_current_depth() >= target_depth {
            self.nodestack.last_mut().unwrap().opensubtrees = 0;
        }

        while self.nodestack.last().unwrap().opensubtrees == 0 {
            self.depthoffset += self.nodestack.last().unwrap().skip_depth_count as HighsInt;
            self.nodestack.pop();
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            if self.nodestack.is_empty() {
                lp.flush_domain(&mut self.localdom, false);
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
        let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
        self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
        let c = self.nodestack.last().unwrap();
        let mut child = NodeData::new(
            c.lower_bound,
            c.estimate,
            c.node_basis.clone(),
            if pass_stabilizer { c.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);

        lp.flush_domain(&mut self.localdom, false);
        let num_row = lp.get_lp().num_row_;
        if let Some(b) = self.nodestack.last().unwrap().node_basis.clone() {
            if b.row_status.len() as HighsInt == num_row {
                lp.set_stored_basis(Some(b));
            }
        }
        lp.recover_basis();

        true
    }


    pub(super) fn dive(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, node_lim: i64) -> NodeResult {
        self.reliableatnode.clear();
        loop {
            self.nnodes += 1;
            let mut result = self.evaluate_node(worker, lp);
            if self.check_limits(worker, self.nnodes) {
                return result;
            }
            if result != NodeResult::kOpen {
                return result;
            }
            result = self.branch(worker, lp);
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

    pub(super) fn solve_depth_first(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, mut maxbacktracks: i64, maxnodes: i64) {
        loop {
            if maxbacktracks == 0 {
                break;
            }
            let result = self.dive(worker, lp, maxnodes);
            // if a limit was reached the result might be open
            if result == NodeResult::kOpen {
                break;
            }
            if self.nnodes >= maxnodes {
                break;
            }
            maxbacktracks -= 1;
            if !self.backtrack(worker, lp, true) {
                break;
            }
        }
    }

    /// `checkLimits(nodeOffset = 0)`.
    pub fn check_limits(&self, worker: &ActiveWorker<'_>, node_offset: i64) -> bool {
        self.check_limits_message(worker, node_offset, "MIP check limits")
    }

    /// `checkLimits(nodeOffset, message)`: `message` is what the interrupt
    /// callback is told.
    pub fn check_limits_message(&self, worker: &ActiveWorker<'_>, node_offset: i64, message: &str) -> bool {
        if worker.state.lp_stop.is_some() { return true; }
        if worker.context.parallel() {
            return self.check_local_limits(worker);
        }
        worker.mipdata().check_limits_message(worker.context.serial(), node_offset, message)
    }

    pub fn check_local_limits(&self, worker: &ActiveWorker<'_>) -> bool {
        let md = worker.mipdata();
        let ms = worker.context.view(&md);
        let o = ms.options();
        if ms.terminator().concurrency() > 0 && ms.terminator_terminated() {
            return true;
        }
        let stop = md.worker_lp_iterations_stop.load(std::sync::atomic::Ordering::Relaxed);
        if stop <= self.lpiterations {
            return true;
        }
        if !ms.submip() && worker.state.upper_bound < kHighsInf && o.objective_target > -kHighsInf {
            let internal_target = (ms.orig_model().sense_ as HighsInt) as f64 * o.objective_target - ms.model().offset_;
            if worker.state.upper_bound < internal_target {
                return true;
            }
        }
        if o.mip_max_nodes != kHighsIInf && md.progress.num_nodes + self.nnodes >= o.mip_max_nodes as i64 {
            return true;
        }
        if o.mip_max_leaves != kHighsIInf && md.progress.num_leaves + self.nleaves >= o.mip_max_leaves as i64 {
            return true;
        }
        if o.time_limit < kHighsInf && ms.timer().read(0) >= o.time_limit {
            return true;
        }
        false
    }


    fn pc<'a>(&'a self, worker: &'a ActiveWorker<'_>) -> &'a HighsPseudocost {
        self.heuristic_costs.as_ref().unwrap_or(worker.pc)
    }

    pub(super) fn pc_mut<'a>(&'a mut self, worker: &'a mut ActiveWorker<'_>) -> &'a mut HighsPseudocost {
        self.heuristic_costs.as_mut().unwrap_or(worker.pc)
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
    fn conflict_from_proof(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation, mut rhs: f64) {
        let inputs = worker.context.inputs();
        let pc = self.heuristic_costs.as_mut().unwrap_or(worker.pc);
        self.localdom.conflict_analysis_proof(inputs.conflict_inputs(), &self.inds, &self.vals, rhs, worker.conflicts, worker.global, pc);
        let mut cut_gen = HighsCutGeneration::new(worker.context.view(&inputs), lp, worker.cutpool);
        inputs.debug_solution.check_cut(&self.inds, &self.vals, rhs);
        let globaldom = &mut *worker.global;
        if cut_gen.generate_conflict(&self.localdom, globaldom, &mut self.inds, &mut self.vals, &mut rhs) {
            let serial = worker.context.cliques.as_mut().expect("global conflict outside serial search");
            serial.extract(globaldom, &self.inds, &self.vals, rhs);
        }
    }

    /// The body both `stashCurrentNode` and `stashOpenNodes` repeat for the
    /// node on top of the stack.
    fn stash_top_node(&mut self, worker: &mut ActiveWorker<'_>) {
        let oldchangedcols = self.localdom.get_changed_cols().len();
        let mut prune = self.nodestack.last().unwrap().lower_bound > self.get_cutoff_bound(worker);
        if !prune {
            self.localdom.propagate(worker.mipdata().propagation());
            self.localdom.clear_changed_cols_from(oldchangedcols);
            prune = self.localdom.infeasible();
            if prune {
                self.analyze_conflict(worker);
            }
        }
        if !prune {
            let top = self.nodestack.last().unwrap();
            let olb = self.localdom.get_objective_lower_bound();
            // std::max(a, b): `a` unless `a < b`
            let lb = if top.lower_bound < olb { olb } else { top.lower_bound };
            let estimate = top.estimate;
            let depth = self.get_current_depth();
            self.stash_node_to_processed(worker, lb, estimate, depth);
        } else {
            worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
            if self.count_tree_weight {
                self.treeweight += std_ldexp(1.0, (1 - self.get_current_depth()) as i32);
            }
        }
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
    }

    /// The body of `backtrack` and of `backtrackPlunge` (`plunge`), which
    /// always recovers the basis and sends a child whose bound exceeds the
    /// optimality limit to the processed nodes instead of diving into it.
    fn backtrack_impl(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, recover_basis: bool, plunge: bool) -> bool {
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
                            lp.set_stored_basis(Some(b));
                        }
                    }
                    self.nodestack.pop();
                    self.localdom.backtrack_to_global(worker.mipdata().progress.upper_limit);
                    lp.flush_domain(&mut self.localdom, false);
                    if recover_basis {
                        lp.recover_basis();
                    }
                    return false;
                }

                self.nodestack.pop();
                self.localdom.backtrack(worker.mipdata().progress.upper_limit);

                if self.nodestack.last().unwrap().opensubtrees != 0 {
                    self.count_tree_weight = self.nodestack.last().unwrap().skip_depth_count == 0;
                    // repropagate the node, as it may have become infeasible due
                    // to conflicts
                    let old_num_domchgs = self.localdom.get_num_domain_changes();
                    let old_num_changed_cols = self.localdom.get_changed_cols().len();
                    self.localdom.propagate(worker.mipdata().propagation());
                    if !self.localdom.infeasible() && old_num_domchgs != self.localdom.get_num_domain_changes() {
                        let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
                        let sym = worker.context.plan().symmetries;
                        if let Some(o) = orbits {
                            o.orbital_fixing(worker.mipdata().propagation(), sym, &mut self.localdom);
                        } else {
                            sym.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
                        }
                    }
                    if self.localdom.infeasible() {
                        self.localdom.clear_changed_cols_from(old_num_changed_cols);
                        if self.count_tree_weight {
                            self.treeweight += std_ldexp(1.0, (-self.get_current_depth()) as i32);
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
            let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
            self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
            let (lower_bound, other_child_lb, estimate) = {
                let c = self.nodestack.last().unwrap();
                (c.lower_bound, c.other_child_lb, c.estimate)
            };
            // std::max(a, b): `a` unless `a < b`
            let mut nodelb = if lower_bound < other_child_lb { other_child_lb } else { lower_bound };
            let mut prune = nodelb > self.get_cutoff_bound(worker) || self.localdom.infeasible();
            if !prune {
                self.localdom.propagate(worker.mipdata().propagation());
                prune = self.localdom.infeasible();
                if prune {
                    self.analyze_conflict(worker);
                }
            }
            if !prune {
                worker.context.plan().symmetries.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
                prune = self.localdom.infeasible();
            }
            let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
            if !prune && pass_stabilizer {
                if let Some(o) = &orbits {
                    o.orbital_fixing(worker.mipdata().propagation(), worker.context.plan().symmetries, &mut self.localdom);
                    prune = self.localdom.infeasible();
                }
            }
            if prune {
                self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                self.localdom.clear_changed_cols_from(num_changed_cols);
                if self.count_tree_weight {
                    self.treeweight += std_ldexp(1.0, (-self.get_current_depth()) as i32);
                }
                continue;
            }

            if plunge {
                let olb = self.localdom.get_objective_lower_bound();
                if nodelb < olb {
                    nodelb = olb;
                }
                let node_to_queue = nodelb > worker.get_optimality_limit();
                if node_to_queue {
                    let depth = self.get_current_depth() + 1;
                    self.stash_node_to_processed(worker, nodelb, estimate, depth);
                    self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                    self.localdom.clear_changed_cols_from(num_changed_cols);
                    continue;
                }
            }

            let basis = self.nodestack.last().unwrap().node_basis.clone();
            let mut child = NodeData::new(nodelb, estimate, basis, if pass_stabilizer { orbits } else { None });
            lp.flush_domain(&mut self.localdom, false);
            child.domgchg_stack_pos = domchg_pos;
            self.nodestack.push(child);
            break;
        }

        if recover_basis {
            if let Some(b) = self.nodestack.last().unwrap().node_basis.clone() {
                lp.set_stored_basis(Some(b));
                lp.recover_basis();
            }
        }

        true
    }

    /// The lambda `selectBestScore` of `selectBranchingCandidate`.
    fn select_best_score(&self, worker: &ActiveWorker<'_>, fracints: &[(HighsInt, f64)], sb: &mut SbScores, min_score: &mut f64, final_selection: bool) -> HighsInt {
        let pc = self.pc(worker);
        let nq = &worker.mipdata().nodequeue;
        let feastol = worker.mipdata().progress.feastol;
        let mut best: HighsInt = -1;
        let mut bestscore = -1.0;
        let mut bestnodes = -1.0;
        let mut bestnumnodes: i64 = 0;

        let oldminscore = *min_score;
        for k in 0..fracints.len() {
            if sb.upscore[k] <= oldminscore {
                sb.upscorereliable[k] = true;
            }
            if sb.downscore[k] <= oldminscore {
                sb.downscorereliable[k] = true;
            }

            let s = 1e-3
                * smin(
                    if sb.upscorereliable[k] { sb.upscore[k] } else { 0.0 },
                    if sb.downscorereliable[k] { sb.downscore[k] } else { 0.0 },
                );
            *min_score = smax(s, *min_score);

            let col = fracints[k].0;
            let score = if sb.upscore[k] <= oldminscore || sb.downscore[k] <= oldminscore {
                pc.get_score_costs(col, smin(sb.upscore[k], oldminscore), smin(sb.downscore[k], oldminscore))
            } else if sb.upscore[k] == kHighsInf || sb.downscore[k] == kHighsInf {
                if final_selection { pc.get_score(col, fracints[k].1) } else { kHighsInf }
            } else {
                pc.get_score_costs(col, sb.upscore[k], sb.downscore[k])
            };

            debug_assert!(score >= 0.0);
            let upnodes = nq.num_nodes_up(col);
            let downnodes = nq.num_nodes_down(col);
            let mut nodes = 0.0;
            let numnodes = upnodes + downnodes;
            if upnodes != 0 || downnodes != 0 {
                nodes = (downnodes as f64 / numnodes as f64) * (upnodes as f64 / numnodes as f64);
            }
            // std::make_pair(nodes, numnodes) > std::make_pair(bestnodes, bestnumnodes)
            let pair_greater = bestnodes < nodes || (!(nodes < bestnodes) && bestnumnodes < numnodes);
            if score > bestscore || (score > bestscore - feastol && pair_greater) {
                bestscore = score;
                best = k as HighsInt;
                bestnodes = nodes;
                bestnumnodes = numnodes;
            }
        }
        best
    }

    /// The step `strongBranch` ends with when a branch is pruned or exceeds the
    /// optimality limit: open the other child, with the parent closed or not.
    fn open_other_child_after_strong_branch(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, upbranch: bool, downval: f64, upval: f64, fracval: f64, opensubtrees: u8) {
        if upbranch {
            self.branch_downwards(worker, col, downval, fracval);
        } else {
            self.branch_upwards(worker, col, upval, fracval);
        }
        let n = self.nodestack.len();
        self.nodestack[n - 2].opensubtrees = opensubtrees;
        self.nodestack[n - 2].skip_depth_count = 1;
        self.depthoffset -= 1;
    }

    /// The lambda `strongBranch` of `selectBranchingCandidate`: true if the
    /// node was branched on its result.
    fn strong_branch(&mut self, playground: &mut Playground<'_, '_>, fracints: &[(HighsInt, f64)], sb: &mut SbScores, candidate: HighsInt, upbranch: bool) -> bool {
        let worker = &mut *playground.worker;
        let cu = candidate as usize;
        let (col, fracval) = fracints[cu];
        let upval = fracval.ceil();
        let downval = fracval.floor();

        let mut inferences: i64 = -(self.localdom.get_domain_change_stack().len() as i64) - 1;
        let boundtype = if upbranch { HighsBoundType::kLower } else { HighsBoundType::kUpper };
        let boundval = if upbranch { upval } else { downval };
        let domchg = HighsDomainChange::new(boundval, col, boundtype);

        let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
        let orbital_fixing = orbits.is_some() && self.orbits_valid_in_child_node(worker, &domchg);
        self.localdom.change_bound(worker.mipdata().propagation(), domchg, Reason::branching());
        self.localdom.propagate(worker.mipdata().propagation());

        if !self.localdom.infeasible() {
            let sym = worker.context.plan().symmetries;
            if orbital_fixing {
                orbits.as_ref().unwrap().orbital_fixing(worker.mipdata().propagation(), sym, &mut self.localdom);
            } else {
                sym.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
            }
        }

        inferences += self.localdom.get_domain_change_stack().len() as i64;
        if self.localdom.infeasible() {
            self.analyze_conflict(worker);
            self.pc_mut(worker).add_cutoff_observation(col, upbranch);
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            self.localdom.clear_changed_cols();
            self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, 0);
            return true;
        }

        self.pc_mut(worker).add_inference_observation(col, inferences as HighsInt, upbranch);

        let mut numiters = playground.lp.get_num_lp_iterations();
        let status = playground.solve_lp(&mut self.localdom);
        let worker = &mut *playground.worker;
        let lp = &mut *playground.lp;
        numiters = lp.get_num_lp_iterations() - numiters;
        self.lpiterations += numiters;
        self.sblpiterations += numiters;

        if HighsLpRelaxation::scaled_optimal(status) {
            lp.perform_aging(worker.context.view(&worker.context.inputs()), None);

            let delta = if upbranch { upval - fracval } else { downval - fracval };
            let mut integerfeasible = false;
            let sol: &[f64] = &lp.get_solution().col_value;
            let solobj = self.check_sol(worker, sol, &mut integerfeasible);

            let mut objdelta = smax(solobj - lp.get_objective(), 0.0);
            if objdelta <= worker.mipdata().progress.epsilon {
                objdelta = 0.0;
            }

            if upbranch {
                sb.upscore[cu] = objdelta;
                sb.upscorereliable[cu] = true;
                self.mark_branching_var_up_reliable_at_node(col);
            } else {
                sb.downscore[cu] = objdelta;
                sb.downscorereliable[cu] = true;
                self.mark_branching_var_down_reliable_at_node(col);
            }
            self.pc_mut(worker).add_observation(col, delta, objdelta);
            self.analyze_solution(worker, fracints, sb, col, objdelta, sol);

            if HighsLpRelaxation::unscaled_primal_feasible(status) && integerfeasible {
                let cutoffbnd = self.get_cutoff_bound(worker);
                let source = if self.heuristic_costs.is_some() { kSolutionSourceHeuristic } else { kSolutionSourceBranching };
                let lpsol: &[f64] = &lp.get_lp_solver().get_solution().col_value;
                worker.publish(lpsol, solobj, source, true);
                if worker.get_upper_limit() < cutoffbnd {
                    lp.set_objective_limit(worker.context.view(&worker.context.inputs()), worker.get_upper_limit());
                }
            }

            if HighsLpRelaxation::unscaled_dual_feasible(status) {
                if upbranch {
                    sb.upbound[cu] = solobj;
                } else {
                    sb.downbound[cu] = solobj;
                }
                if solobj > worker.get_optimality_limit() {
                    self.add_bound_exceeding_conflict(worker, lp);

                    let pruned = solobj > self.get_cutoff_bound(worker);
                    if pruned {
                        worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
                    }

                    self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                    lp.flush_domain(&mut self.localdom, false);

                    self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, if pruned { 0 } else { 1 });
                    let n = self.nodestack.len();
                    self.nodestack[n - 2].other_child_lb = solobj;
                    return true;
                }
            } else if solobj > self.get_cutoff_bound(worker) {
                self.add_bound_exceeding_conflict(worker, lp);
                self.localdom.propagate(worker.mipdata().propagation());
                if self.localdom.infeasible() {
                    self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                    lp.flush_domain(&mut self.localdom, false);
                    self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, 0);
                    return true;
                }
            }
        } else if status == Status::kInfeasible {
            worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
            self.add_infeasible_conflict(worker, lp);
            self.pc_mut(worker).add_cutoff_observation(col, upbranch);
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            lp.flush_domain(&mut self.localdom, false);
            self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, 0);
            return true;
        } else {
            // in case of an LP error we set the score of this variable to zero
            // to avoid choosing it as branching candidate if possible
            sb.downscore[cu] = 0.0;
            sb.upscore[cu] = 0.0;
            sb.downscorereliable[cu] = true;
            sb.upscorereliable[cu] = true;
            self.mark_branching_var_up_reliable_at_node(col);
            self.mark_branching_var_down_reliable_at_node(col);
        }

        self.localdom.backtrack(worker.mipdata().progress.upper_limit);
        lp.flush_domain(&mut self.localdom, false);
        false
    }

    /// One side of the lambda `analyzeSolution`: fixes `col` to `bound` by
    /// `boundtype`, propagates, and says whether the strong branching solution
    /// stays valid under the implied changes (false also when infeasible).
    fn probe_other_fixing(&mut self, worker: &mut ActiveWorker<'_>, boundtype: HighsBoundType, col: HighsInt, bound: f64, sol: &[f64]) -> bool {
        let feastol = worker.mipdata().progress.feastol;
        let num_changed_cols = self.localdom.get_changed_cols().len();
        let domchg_stack_size = self.localdom.get_domain_change_stack().len();

        // `changeBound(boundtype, col, val)`: the reason defaults to branching
        self.localdom.change_bound_col(worker.mipdata().propagation(), boundtype, col, bound, Reason::branching());
        if !self.localdom.infeasible() {
            self.localdom.propagate(worker.mipdata().propagation());
        }
        if self.localdom.infeasible() {
            self.analyze_conflict(worker);
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            self.localdom.clear_changed_cols_from(num_changed_cols);
            return false;
        }

        let domchgstack = self.localdom.get_domain_change_stack();
        let new_stack_size = domchgstack.len();
        let mut solution_valid = true;
        for j in domchg_stack_size + 1..new_stack_size {
            let ch = &domchgstack[j];
            if ch.boundtype == HighsBoundType::kLower {
                if ch.boundval > sol[ch.column as usize] + feastol {
                    solution_valid = false;
                    break;
                }
            } else if ch.boundval < sol[ch.column as usize] - feastol {
                solution_valid = false;
                break;
            }
        }

        self.localdom.backtrack(worker.mipdata().progress.upper_limit);
        self.localdom.clear_changed_cols_from(num_changed_cols);
        solution_valid
    }

    /// The lambda `analyzeSolution` of `selectBranchingCandidate`.
    fn analyze_solution(&mut self, worker: &mut ActiveWorker<'_>, fracints: &[(HighsInt, f64)], sb: &mut SbScores, col: HighsInt, objdelta: f64, sol: &[f64]) {
        let feastol = worker.mipdata().progress.feastol;
        for k in 0..fracints.len() {
            let (kcol, otherfracval) = fracints[k];
            if kcol == col {
                continue;
            }
            let kc = kcol as usize;
            let otherdownval = otherfracval.floor();
            let otherupval = otherfracval.ceil();
            if sol[kc] <= otherdownval + feastol {
                if self.localdom.col_upper_[kc] > otherdownval + feastol
                    && !self.probe_other_fixing(worker, HighsBoundType::kUpper, kcol, otherdownval, sol)
                {
                    continue;
                }
                if objdelta <= feastol {
                    self.pc_mut(worker).add_observation(kcol, otherdownval - otherfracval, objdelta);
                    self.mark_branching_var_down_reliable_at_node(kcol);
                }
                sb.downscore[k] = smin(sb.downscore[k], objdelta);
            } else if sol[kc] >= otherupval - feastol {
                if self.localdom.col_lower_[kc] < otherupval - feastol
                    && !self.probe_other_fixing(worker, HighsBoundType::kLower, kcol, otherupval, sol)
                {
                    continue;
                }
                if objdelta <= feastol {
                    self.pc_mut(worker).add_observation(kcol, otherupval - otherfracval, objdelta);
                    self.mark_branching_var_up_reliable_at_node(kcol);
                }
                sb.upscore[k] = smin(sb.upscore[k], objdelta);
            }
        }
    }

    fn parent_info(&self) -> Option<ParentInfo> {
        self.get_parent_node_data().map(|p| ParentInfo {
            branchingdecision: p.branchingdecision,
            lp_objective: p.lp_objective,
            branching_point: p.branching_point,
            has_orbits: p.stabilizer_orbits.is_some(),
            orbit_cols_empty: p.stabilizer_orbits.as_ref().map_or(true, |o| o.orbit_cols.is_empty()),
        })
    }

    /// The cutoff observation `evaluateNode` records for the parent's branching.
    fn parent_cutoff_observation(&mut self, worker: &mut ActiveWorker<'_>, parent: &Option<ParentInfo>) {
        if let Some(p) = parent {
            if p.lp_objective != -kHighsInf && p.branching_point != p.branchingdecision.boundval {
                let upbranch = p.branchingdecision.boundtype == HighsBoundType::kLower;
                self.pc_mut(worker).add_cutoff_observation(p.branchingdecision.column, upbranch);
            }
        }
    }

    /// The block `evaluateNode` repeats when the local domain is infeasible.
    fn node_domain_infeasible(&mut self, worker: &mut ActiveWorker<'_>, parent: &Option<ParentInfo>) {
        self.localdom.clear_changed_cols();
        self.parent_cutoff_observation(worker, parent);
        self.analyze_conflict(worker);
    }

    fn analyze_conflict(&mut self, worker: &mut ActiveWorker<'_>) {
        let inputs = worker.context.inputs().conflict_inputs();
        let pc = self.heuristic_costs.as_mut().unwrap_or(worker.pc);
        self.localdom.conflict_analysis(inputs, worker.conflicts, worker.global, pc);
    }

    /// The lambda `lpUnbounded` of `branch` (fix 3bdad90): with all integer
    /// columns fixed, an LP unbounded at a primal feasible point proves the MIP
    /// unbounded. Check the LP that produced the current result.
    fn lp_unbounded(&mut self, worker: &ActiveWorker<'_>, lp: &HighsLpRelaxation) -> bool {
        if lp.get_status() != Status::kUnbounded || lp.get_lp_solver().get_info().primal_solution_status != kSolutionStatusFeasible {
            return false;
        }
        worker.context.plan().unbounded_node_found.store(true, std::sync::atomic::Ordering::Relaxed);
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
        true
    }
}

/// The scores `selectBranchingCandidate` keeps per fractional column; the
/// C++ lambdas capture them by reference.
struct SbScores {
    upscore: Vec<f64>,
    downscore: Vec<f64>,
    upscorereliable: Vec<bool>,
    downscorereliable: Vec<bool>,
    upbound: Vec<f64>,
    downbound: Vec<f64>,
}

/// `std::min(a, b)`: `a` unless `b < a`.
#[inline]
fn smin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max(a, b)`: `a` unless `a < b`.
#[inline]
fn smax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// What `evaluateNode` reads of the parent node, which it never changes.
#[derive(Clone)]
struct ParentInfo {
    branchingdecision: HighsDomainChange,
    lp_objective: f64,
    branching_point: f64,
    has_orbits: bool,
    orbit_cols_empty: bool,
}
