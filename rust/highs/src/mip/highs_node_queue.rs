//! Port of `mip/HighsNodeQueue.h` and `mip/HighsNodeQueue.cpp`.
//!
//! The C++ `NodeSet` is a `std::set<std::pair<double, int64_t>>` with a pool
//! allocator; the allocator only manages memory, so here a node set is a
//! `BTreeSet` with the same order. An `OpenNode`'s `domchglinks` (iterators
//! into those sets) are the keys of its entries, which are unique.
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::mip::highs_domain::{HighsDomain, Propagation};
use crate::mip::highs_domain_change::HighsDomainChange;
use crate::mip::highs_redcost_fixing::OrdF64;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_rb_tree::{RbTree, RbTreeLinks};
use crate::util::highs_c_double::std_ldexp;
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::HighsBoundType;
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
    /// the slot of the node, which the C++ trees take from the link itself
    pub self_index: i64,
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
            self_index: -1,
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
        let c = col as usize;
        let mut delnodes: BTreeSet<i64> = BTreeSet::new();

        for &(_, node) in self.col_lower_nodes_ptr[c].range((OrdF64(ub + feastol), -1i64)..) {
            delnodes.insert(node);
        }
        for &(_, node) in self.col_upper_nodes_ptr[c].range(..=(OrdF64(lb - feastol), kHighsIInf as i64)) {
            delnodes.insert(node);
        }

        for delnode in delnodes {
            let n = &self.nodes[delnode as usize];
            if n.estimate != kHighsInf {
                *treeweight += depth_weight(n.depth);
            }
            self.unlink(delnode);
        }
    }

    fn link_estim(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeHybridEstimRbTree { q: self }.link_by_key(node);
    }
    fn unlink_estim(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeHybridEstimRbTree { q: self }.unlink(node);
    }
    fn link_lower(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeLowerRbTree { q: self }.link_by_key(node);
    }
    fn unlink_lower(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeLowerRbTree { q: self }.unlink(node);
    }
    fn link_suboptimal(&mut self, node: i64) {
        debug_assert!(node != -1);
        SuboptimalNodeRbTree { q: self }.link_by_key(node);
        self.num_suboptimal += 1;
    }
    fn unlink_suboptimal(&mut self, node: i64) {
        debug_assert!(node != -1);
        SuboptimalNodeRbTree { q: self }.unlink(node);
        self.num_suboptimal -= 1;
    }
    fn link_domchgs(&mut self, node: i64) {
        debug_assert!(node != -1);
        let n = &mut self.nodes[node as usize];
        n.domchglinks.clear();
        for ch in &n.domchgstack {
            let key = (OrdF64(ch.boundval), node);
            let set = match ch.boundtype {
                HighsBoundType::kLower => &mut self.col_lower_nodes_ptr[ch.column as usize],
                HighsBoundType::kUpper => &mut self.col_upper_nodes_ptr[ch.column as usize],
            };
            set.insert(key);
            n.domchglinks.push(key);
        }
    }
    fn unlink_domchgs(&mut self, node: i64) {
        debug_assert!(node != -1);
        let n = &mut self.nodes[node as usize];
        for (ch, key) in n.domchgstack.iter().zip(n.domchglinks.iter()) {
            let set = match ch.boundtype {
                HighsBoundType::kLower => &mut self.col_lower_nodes_ptr[ch.column as usize],
                HighsBoundType::kUpper => &mut self.col_upper_nodes_ptr[ch.column as usize],
            };
            set.remove(key);
        }
        n.domchglinks = Vec::new();
    }
    fn link(&mut self, node: i64) -> f64 {
        let nu = node as usize;
        if self.nodes[nu].lower_bound > self.optimality_limit {
            debug_assert!(self.nodes[nu].estimate != kHighsInf);
            self.nodes[nu].estimate = kHighsInf;
            self.link_suboptimal(node);
            self.link_domchgs(node);
            return depth_weight(self.nodes[nu].depth);
        }
        self.link_estim(node);
        self.link_lower(node);
        self.link_domchgs(node);
        0.0
    }
    fn unlink(&mut self, node: i64) {
        if self.nodes[node as usize].estimate == kHighsInf {
            self.unlink_suboptimal(node);
        } else {
            self.unlink_estim(node);
            self.unlink_lower(node);
        }
        self.unlink_domchgs(node);
        self.freeslots.push(Reverse(node));
    }

    pub fn set_optimality_limit(&mut self, optimality_limit: f64) {
        self.optimality_limit = optimality_limit;
    }

    pub fn perform_bounding(&mut self, upper_limit: f64) -> f64 {
        let q: *mut HighsNodeQueue = self;
        let lower_tree = NodeLowerRbTree { q };
        if lower_tree.empty() {
            return 0.0;
        }

        let mut treeweight = HighsCDouble::from(0.0);

        let mut max_lb_node = lower_tree.last();
        while max_lb_node != -1 {
            if self.nodes[max_lb_node as usize].lower_bound < upper_limit {
                break;
            }
            let next = lower_tree.predecessor(max_lb_node);
            treeweight += self.prune_node(max_lb_node);
            max_lb_node = next;
        }

        if self.optimality_limit < upper_limit {
            while max_lb_node != -1 {
                let nu = max_lb_node as usize;
                if self.nodes[nu].lower_bound < self.optimality_limit {
                    break;
                }
                let next = lower_tree.predecessor(max_lb_node);
                debug_assert!(self.nodes[nu].estimate != kHighsInf);
                self.unlink_estim(max_lb_node);
                self.unlink_lower(max_lb_node);
                treeweight += depth_weight(self.nodes[nu].depth);
                self.nodes[nu].estimate = kHighsInf;
                self.link_suboptimal(max_lb_node);
                max_lb_node = next;
            }
        }

        if self.num_suboptimal != 0 {
            let suboptimal_tree = SuboptimalNodeRbTree { q };
            max_lb_node = suboptimal_tree.last();
            while max_lb_node != -1 {
                if self.nodes[max_lb_node as usize].lower_bound < upper_limit {
                    break;
                }
                let next = suboptimal_tree.predecessor(max_lb_node);
                self.unlink(max_lb_node);
                max_lb_node = next;
            }
        }

        f64::from(treeweight)
    }

    pub fn set_num_col(&mut self, numcol: HighsInt) {
        if self.num_col == numcol {
            return;
        }
        self.num_col = numcol;
        self.col_lower_nodes_ptr = Vec::new();
        self.col_upper_nodes_ptr = Vec::new();
        if numcol == 0 {
            return;
        }
        self.col_lower_nodes_ptr.resize_with(numcol as usize, NodeSet::new);
        self.col_upper_nodes_ptr.resize_with(numcol as usize, NodeSet::new);
    }

    pub fn emplace_node(&mut self, domchgs: Vec<HighsDomainChange>, branchings: Vec<HighsInt>, lower_bound: f64, estimate: f64, depth: HighsInt) -> f64 {
        debug_assert!(estimate != kHighsInf);
        let pos: i64;
        let mut node = OpenNode::new(domchgs, branchings, lower_bound, estimate, depth);
        if let Some(Reverse(p)) = self.freeslots.pop() {
            pos = p;
            node.self_index = pos;
            self.nodes[pos as usize] = node;
        } else {
            pos = self.nodes.len() as i64;
            node.self_index = pos;
            self.nodes.push(node);
        }
        self.link(pos)
    }

    /// `popBestNode()`: the C++ returns an rvalue reference to the node in
    /// its slot, which the caller moves from; this moves it out.
    pub fn pop_best_node(&mut self) -> OpenNode {
        let best_node = self.hybrid_estim_min;
        self.unlink(best_node);
        self.take_node(best_node)
    }

    pub fn pop_best_bound_node(&mut self) -> OpenNode {
        let best_bound_node = self.lower_min;
        self.unlink(best_bound_node);
        self.take_node(best_bound_node)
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

    pub fn prune_infeasible_nodes(&mut self, ctx: Propagation<'_>, globaldomain: &mut HighsDomain, feastol: f64) -> f64 {
        let mut treeweight = HighsCDouble::from(0.0);
        loop {
            if globaldomain.infeasible() {
                break;
            }
            let numchgs = globaldomain.get_domain_change_stack().len();
            debug_assert!(self.num_col as usize == globaldomain.col_lower_.len());

            for i in 0..self.num_col {
                let (lb, ub) = (globaldomain.col_lower_[i as usize], globaldomain.col_upper_[i as usize]);
                self.check_global_bounds(i, lb, ub, feastol, &mut treeweight);
            }

            let numopennodes = self.num_nodes() as usize;
            if numopennodes == 0 {
                break;
            }

            for i in 0..self.num_col {
                let iu = i as usize;
                if self.col_lower_nodes_ptr[iu].len() == numopennodes {
                    let globallb = self.col_lower_nodes_ptr[iu].first().unwrap().0 .0;
                    if globallb > globaldomain.col_lower_[iu] {
                        globaldomain.change_bound_col(ctx, HighsBoundType::kLower, i, globallb, Reason::unspecified());
                        if globaldomain.infeasible() {
                            break;
                        }
                    }
                }
                if self.col_upper_nodes_ptr[iu].len() == numopennodes {
                    let globalub = self.col_upper_nodes_ptr[iu].last().unwrap().0 .0;
                    if globalub < globaldomain.col_upper_[iu] {
                        globaldomain.change_bound_col(ctx, HighsBoundType::kUpper, i, globalub, Reason::unspecified());
                        if globaldomain.infeasible() {
                            break;
                        }
                    }
                }
            }

            globaldomain.propagate(ctx);
            if numchgs == globaldomain.get_domain_change_stack().len() {
                break;
            }
        }
        f64::from(treeweight)
    }

    pub fn prune_node(&mut self, node_id: i64) -> f64 {
        let n = &self.nodes[node_id as usize];
        let treeweight = if n.estimate != kHighsInf { depth_weight(n.depth) } else { 0.0 };
        self.unlink(node_id);
        treeweight
    }

    pub fn get_best_lower_bound(&self) -> f64 {
        let lb = if self.lower_min == -1 { kHighsInf } else { self.nodes[self.lower_min as usize].lower_bound };
        if self.suboptimal_min == -1 {
            return lb;
        }
        // std::min(a, b): `a` unless `b < a`
        let a = self.nodes[self.suboptimal_min as usize].lower_bound;
        if lb < a { lb } else { a }
    }

    pub fn get_best_bound_domchg_stack_size(&self) -> HighsInt {
        let size = if self.lower_min == -1 { kHighsIInf } else { self.nodes[self.lower_min as usize].domchgstack.len() as HighsInt };
        if self.suboptimal_min == -1 {
            return size;
        }
        (self.nodes[self.suboptimal_min as usize].domchgstack.len() as HighsInt).min(size)
    }

    /// `clear()`: everything back to a fresh queue of the same columns.
    pub fn clear(&mut self) {
        let num_col = self.num_col;
        *self = HighsNodeQueue::default();
        self.set_num_col(num_col);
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

    /// The C++ `std::move(nodes[node])`: the node's vectors move out, its
    /// numbers stay in the slot.
    fn take_node(&mut self, node: i64) -> OpenNode {
        let n = &mut self.nodes[node as usize];
        let kept = OpenNode {
            lower_bound: n.lower_bound,
            estimate: n.estimate,
            depth: n.depth,
            self_index: n.self_index,
            lower_links: n.lower_links,
            hybrid_estim_links: n.hybrid_estim_links,
            ..Default::default()
        };
        std::mem::replace(n, kept)
    }
}

/// The three trees of the C++ over the queue's nodes. Each holds a pointer
/// to the queue, as the C++ classes do, so that a tree lives while the
/// queue changes the nodes.
macro_rules! node_tree {
    ($name:ident, $root:ident, $min:ident, $links:ident, $key:ty, |$q:ident, $n:ident| $getkey:expr) => {
        struct $name {
            // SAFETY: the queue outlives the tree, which is local.
            q: *mut HighsNodeQueue,
        }
        impl $name {
            #[allow(clippy::mut_from_ref)]
            fn q<'a>(&self) -> &'a mut HighsNodeQueue {
                // SAFETY: see the field.
                unsafe { &mut *self.q }
            }
        }
        impl RbTree for $name {
            type Key = $key;
            type Link = i64;
            fn root_node(&self) -> i64 {
                self.q().$root
            }
            fn set_root_node(&mut self, root: i64) {
                self.q().$root = root;
            }
            fn get_rb_tree_links(&self, node: i64) -> &RbTreeLinks<i64> {
                &self.q().nodes[node as usize].$links
            }
            fn get_rb_tree_links_mut(&mut self, node: i64) -> &mut RbTreeLinks<i64> {
                &mut self.q().nodes[node as usize].$links
            }
            fn get_key(&self, node: i64) -> $key {
                let $q = self.q();
                let $n = &$q.nodes[node as usize];
                $getkey
            }
            fn cached_first(&self) -> Option<i64> {
                Some(self.q().$min)
            }
            fn set_cached_first(&mut self, first: i64) {
                self.q().$min = first;
            }
        }
    };
}

node_tree!(NodeLowerRbTree, lower_root, lower_min, lower_links, (f64, HighsInt, f64, i64), |q, n| {
    let _ = q;
    (n.lower_bound, n.domchgstack.len() as HighsInt, n.estimate, n.self_index)
});
node_tree!(NodeHybridEstimRbTree, hybrid_estim_root, hybrid_estim_min, hybrid_estim_links, (f64, HighsInt, i64), |q, n| {
    let _ = q;
    const K_LB_WEIGHT: f64 = 0.5;
    const K_ESTIM_WEIGHT: f64 = 0.5;
    (K_LB_WEIGHT * n.lower_bound + K_ESTIM_WEIGHT * n.estimate, -(n.domchgstack.len() as HighsInt), n.self_index)
});
node_tree!(SuboptimalNodeRbTree, suboptimal_root, suboptimal_min, lower_links, (f64, i64), |q, n| {
    let _ = q;
    (n.lower_bound, n.self_index)
});

#[inline]
fn depth_weight(depth: HighsInt) -> f64 {
    std_ldexp(1.0, 1 - depth)
}
