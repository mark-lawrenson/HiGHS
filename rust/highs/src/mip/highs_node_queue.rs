//! Port of `mip/HighsNodeQueue.h` and `mip/HighsNodeQueue.cpp`.
//!
//! The C++ `NodeSet` is a `std::set<std::pair<double, int64_t>>` with a pool
//! allocator; the allocator only manages memory, so here a node set is a
//! `BTreeSet` with the same order. An `OpenNode`'s `domchglinks` (iterators
//! into those sets) are the keys of its entries, which are unique.
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain_change::HighsDomainChange;
use crate::mip::highs_redcost_fixing::OrdF64;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_rb_tree::RbTreeLinks;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::ops::Bound;

/// `HighsNodeQueue::NodeSet`.
pub type NodeSet = BTreeSet<(OrdF64, i64)>;

/// `HighsNodeQueue::OpenNode`.
#[derive(Debug)]
pub struct OpenNode {
    pub domchgstack: Vec<HighsDomainChange>,
    pub branchings: Vec<HighsInt>,
    pub domchglinks: Vec<(OrdF64, i64)>,
    pub lower_bound: f64,
    pub estimate: f64,
    pub depth: HighsInt,
    pub lower_links: RbTreeLinks<i64>,
    pub hybrid_estim_links: RbTreeLinks<i64>,
}

impl Default for OpenNode {
    fn default() -> Self {
        OpenNode {
            domchgstack: Vec::new(),
            branchings: Vec::new(),
            domchglinks: Vec::new(),
            lower_bound: -kHighsInf,
            estimate: -kHighsInf,
            depth: 0,
            lower_links: RbTreeLinks::default(),
            hybrid_estim_links: RbTreeLinks::default(),
        }
    }
}

impl OpenNode {
    pub fn new(domchgstack: Vec<HighsDomainChange>, branchings: Vec<HighsInt>, lower_bound: f64, estimate: f64, depth: HighsInt) -> Self {
        OpenNode { domchgstack, branchings, domchglinks: Vec::new(), lower_bound, estimate, depth, ..Default::default() }
    }
}

pub struct HighsNodeQueue {
    pub nodes: Vec<OpenNode>,
    /// `std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>>`:
    /// the smallest free slot first. The slots are distinct, so the order in
    /// which they come out does not depend on the heap's layout.
    pub freeslots: BinaryHeap<Reverse<i64>>,
    pub col_lower_nodes_ptr: Vec<NodeSet>,
    pub col_upper_nodes_ptr: Vec<NodeSet>,
    pub lower_root: i64,
    pub lower_min: i64,
    pub hybrid_estim_root: i64,
    pub hybrid_estim_min: i64,
    pub suboptimal_root: i64,
    pub suboptimal_min: i64,
    pub num_suboptimal: i64,
    pub optimality_limit: f64,
    pub num_col: HighsInt,
}

impl Default for HighsNodeQueue {
    fn default() -> Self {
        HighsNodeQueue {
            nodes: Vec::new(),
            freeslots: BinaryHeap::new(),
            col_lower_nodes_ptr: Vec::new(),
            col_upper_nodes_ptr: Vec::new(),
            lower_root: -1,
            lower_min: -1,
            hybrid_estim_root: -1,
            hybrid_estim_min: -1,
            suboptimal_root: -1,
            suboptimal_min: -1,
            num_suboptimal: 0,
            optimality_limit: kHighsInf,
            num_col: 0,
        }
    }
}

impl HighsNodeQueue {
    pub fn check_global_bounds(&mut self, col: HighsInt, lb: f64, ub: f64, feastol: f64, treeweight: &mut HighsCDouble) {
        todo!("HighsNodeQueue::checkGlobalBounds")
    }

    fn link_estim(&mut self, node: i64) {
        todo!("HighsNodeQueue::link_estim")
    }
    fn unlink_estim(&mut self, node: i64) {
        todo!("HighsNodeQueue::unlink_estim")
    }
    fn link_lower(&mut self, node: i64) {
        todo!("HighsNodeQueue::link_lower")
    }
    fn unlink_lower(&mut self, node: i64) {
        todo!("HighsNodeQueue::unlink_lower")
    }
    fn link_suboptimal(&mut self, node: i64) {
        todo!("HighsNodeQueue::link_suboptimal")
    }
    fn unlink_suboptimal(&mut self, node: i64) {
        todo!("HighsNodeQueue::unlink_suboptimal")
    }
    fn link_domchgs(&mut self, node: i64) {
        todo!("HighsNodeQueue::link_domchgs")
    }
    fn unlink_domchgs(&mut self, node: i64) {
        todo!("HighsNodeQueue::unlink_domchgs")
    }
    fn link(&mut self, node: i64) -> f64 {
        todo!("HighsNodeQueue::link")
    }
    fn unlink(&mut self, node: i64) {
        todo!("HighsNodeQueue::unlink")
    }

    pub fn set_optimality_limit(&mut self, optimality_limit: f64) {
        self.optimality_limit = optimality_limit;
    }

    pub fn perform_bounding(&mut self, upper_limit: f64) -> f64 {
        todo!("HighsNodeQueue::performBounding")
    }

    pub fn set_num_col(&mut self, numcol: HighsInt) {
        todo!("HighsNodeQueue::setNumCol")
    }

    pub fn emplace_node(&mut self, domchgs: Vec<HighsDomainChange>, branchings: Vec<HighsInt>, lower_bound: f64, estimate: f64, depth: HighsInt) -> f64 {
        todo!("HighsNodeQueue::emplaceNode")
    }

    /// `popBestNode()`: the C++ returns an rvalue reference to the node in
    /// its slot, which the caller moves from; this moves it out.
    pub fn pop_best_node(&mut self) -> OpenNode {
        todo!("HighsNodeQueue::popBestNode")
    }

    pub fn pop_best_bound_node(&mut self) -> OpenNode {
        todo!("HighsNodeQueue::popBestBoundNode")
    }

    pub fn num_nodes_up(&self, col: HighsInt) -> i64 {
        self.col_lower_nodes_ptr[col as usize].len() as i64
    }

    pub fn num_nodes_down(&self, col: HighsInt) -> i64 {
        self.col_upper_nodes_ptr[col as usize].len() as i64
    }

    /// `numNodesUp(col, val)`: the nodes whose lower bound on `col` is above
    /// `val`.
    pub fn num_nodes_up_val(&self, col: HighsInt, val: f64) -> i64 {
        debug_assert!(self.num_col > col);
        let set = &self.col_lower_nodes_ptr[col as usize];
        set.range((Bound::Excluded((OrdF64(val), kHighsIInf as i64)), Bound::Unbounded)).count() as i64
    }

    /// `numNodesDown(col, val)`: the nodes whose upper bound on `col` is below
    /// `val`.
    pub fn num_nodes_down_val(&self, col: HighsInt, val: f64) -> i64 {
        debug_assert!(self.num_col > col);
        let set = &self.col_upper_nodes_ptr[col as usize];
        set.range(..(OrdF64(val), -1i64)).count() as i64
    }

    pub fn get_up_nodes(&self, col: HighsInt) -> &NodeSet {
        &self.col_lower_nodes_ptr[col as usize]
    }

    pub fn get_down_nodes(&self, col: HighsInt) -> &NodeSet {
        &self.col_upper_nodes_ptr[col as usize]
    }

    pub fn prune_infeasible_nodes(&mut self, globaldomain: &mut HighsDomain, feastol: f64) -> f64 {
        todo!("HighsNodeQueue::pruneInfeasibleNodes")
    }

    pub fn prune_node(&mut self, node_id: i64) -> f64 {
        todo!("HighsNodeQueue::pruneNode")
    }

    pub fn get_best_lower_bound(&self) -> f64 {
        todo!("HighsNodeQueue::getBestLowerBound")
    }

    pub fn get_best_bound_domchg_stack_size(&self) -> HighsInt {
        todo!("HighsNodeQueue::getBestBoundDomchgStackSize")
    }

    pub fn clear(&mut self) {
        todo!("HighsNodeQueue::clear")
    }

    pub fn num_nodes(&self) -> i64 {
        (self.nodes.len() - self.freeslots.len()) as i64
    }

    pub fn num_active_nodes(&self) -> i64 {
        (self.nodes.len() - self.freeslots.len()) as i64 - self.num_suboptimal
    }

    pub fn empty(&self) -> bool {
        self.num_active_nodes() == 0
    }
}
