//! Port of `highs/ipm/hipo/factorhighs/Symbolic.cpp`, `Symbolic.h`.
//! See Symbolic.h for what the relative indices and consecutive sums mean.
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};
use crate::ipm::hipo::auxiliary::logger::{Logger, fix, integer, sci, textline};

/// Both elimination trees number children before parents. Nodes at the same
/// depth can run together, with a barrier before their results are consumed.
pub(super) fn tree_levels(parents: &[Int]) -> Vec<Vec<usize>> {
    let mut depth = vec![0; parents.len()];
    let mut levels = Vec::new();
    for (i, &parent) in parents.iter().enumerate().rev() {
        if parent >= 0 {
            debug_assert!(parent as usize > i);
            depth[i] = depth[parent as usize] + 1;
        }
        if depth[i] == levels.len() {
            levels.push(Vec::new());
        }
        levels[depth[i]].push(i);
    }
    levels
}

/// Object to manage the parallel schedule of supernodes for tree parallelism
#[derive(Default, Clone)]
pub struct TreeSchedule {
    pub valid: bool,
    /// sn_per_task[i] contains the supernodes to process as part of task i,
    /// in increasing order, to be processed in the given order.
    pub sn_per_task: Vec<Vec<Int>>,
    /// task elimination tree, giving the tree of dependencies among tasks
    pub task_parent: Vec<Int>,
}

impl TreeSchedule {
    pub fn clear(&mut self) {
        self.sn_per_task.clear();
        self.task_parent.clear();
        self.valid = false;
    }
    pub fn count(&self) -> Int {
        self.task_parent.len() as Int
    }
}

/// Symbolic factorisation object
#[derive(Clone)]
pub struct Symbolic {
    pub empty_: bool,

    // Statistics about symbolic factorisation
    pub n_: Int,
    pub nz_: Int64,
    pub sn_: Int,
    pub fillin_: f64,
    pub flops_: f64,
    pub spops_: f64,
    pub critops_: f64,
    pub artificial_nz_: Int64,
    pub artificial_ops_: f64,
    pub serial_storage_: f64,
    pub largest_front_: Int,
    pub largest_sn_: Int,
    pub sn_size_1_: Int,
    pub sn_size_10_: Int,
    pub sn_size_100_: Int,
    pub ops_solve_: f64,
    pub critops_solve_: f64,

    /// Inverse permutation
    pub iperm_: Vec<Int>,

    /// Sparsity pattern of each supernode of L
    pub rows_: Vec<Int>,
    pub ptr_: Vec<Int64>,

    /// Supernodal elimination tree
    pub sn_parent_: Vec<Int>,
    /// Supernode initial node
    pub sn_start_: Vec<Int>,
    /// Relative indices of original columns wrt columns of L.
    pub relind_cols_: Vec<Int>,
    /// Relative indices of clique wrt parent supernode.
    pub relind_clique_: Vec<Vec<Int>>,
    /// Number of consecutive sums that can be done with one BLAS call.
    pub consecutive_sums_: Vec<Vec<Int>>,
    /// Sign of each pivot (for indefinite factorisation)
    pub pivot_sign_: Vec<Int>,
    /// Starting position of diagonal blocks for hybrid formats
    pub clique_block_start_: Vec<Vec<Int64>>,

    pub max_stack_size_: Int64,
    pub tree_depth_: Int,

    pub schedule_solve_: TreeSchedule,
}

impl Default for Symbolic {
    fn default() -> Self {
        Symbolic {
            empty_: true,
            n_: 0,
            nz_: 0,
            sn_: 0,
            fillin_: 0.0,
            flops_: 0.0,
            spops_: 0.0,
            critops_: 0.0,
            artificial_nz_: 0,
            artificial_ops_: 0.0,
            serial_storage_: 0.0,
            largest_front_: 0,
            largest_sn_: 0,
            sn_size_1_: 0,
            sn_size_10_: 0,
            sn_size_100_: 0,
            ops_solve_: 0.0,
            critops_solve_: 0.0,
            iperm_: Vec::new(),
            rows_: Vec::new(),
            ptr_: Vec::new(),
            sn_parent_: Vec::new(),
            sn_start_: Vec::new(),
            relind_cols_: Vec::new(),
            relind_clique_: Vec::new(),
            consecutive_sums_: Vec::new(),
            pivot_sign_: Vec::new(),
            clique_block_start_: Vec::new(),
            max_stack_size_: 0,
            tree_depth_: 0,
            schedule_solve_: TreeSchedule::default(),
        }
    }
}

fn memory_string(mem: f64) -> String {
    if mem < 1024.0 {
        format!("{} B", sci(mem, 0, 1))
    } else if mem < 1024.0 * 1024.0 {
        format!("{} KB", sci(mem / 1024.0, 0, 1))
    } else if mem < 1024.0 * 1024.0 * 1024.0 {
        format!("{} MB", sci(mem / 1024.0 / 1024.0, 0, 1))
    } else {
        format!("{} GB", sci(mem / 1024.0 / 1024.0 / 1024.0, 0, 1))
    }
}

impl Symbolic {
    pub fn empty(&self) -> bool {
        self.empty_
    }
    pub fn nz(&self) -> Int64 {
        self.nz_
    }
    pub fn flops(&self) -> f64 {
        self.flops_
    }
    pub fn spops(&self) -> f64 {
        self.spops_
    }
    pub fn critops(&self) -> f64 {
        self.critops_
    }
    pub fn size(&self) -> Int {
        self.n_
    }
    pub fn sn(&self) -> Int {
        self.sn_
    }
    pub fn fillin(&self) -> f64 {
        self.fillin_
    }
    pub fn rows(&self, i: Int64) -> Int {
        self.rows_[i as usize]
    }
    pub fn ptr_at(&self, i: Int) -> Int64 {
        self.ptr_[i as usize]
    }
    pub fn sn_start_at(&self, i: Int) -> Int {
        self.sn_start_[i as usize]
    }
    pub fn sn_parent_at(&self, i: Int) -> Int {
        self.sn_parent_[i as usize]
    }
    pub fn relind_cols(&self, i: Int) -> Int {
        self.relind_cols_[i as usize]
    }
    pub fn relind_clique(&self, i: Int, j: Int) -> Int {
        self.relind_clique_[i as usize][j as usize]
    }
    pub fn consecutive_sums(&self, i: Int, j: Int) -> Int {
        self.consecutive_sums_[i as usize][j as usize]
    }
    pub fn clique_block_start(&self, sn: Int, bl: Int) -> Int64 {
        self.clique_block_start_[sn as usize][bl as usize]
    }
    pub fn clique_size(&self, sn: Int) -> Int64 {
        *self.clique_block_start_[sn as usize].last().unwrap()
    }
    pub fn max_stack_size(&self) -> Int64 {
        self.max_stack_size_
    }
    pub fn largest_front(&self) -> Int {
        self.largest_front_
    }
    pub fn storage(&self) -> f64 {
        self.serial_storage_
    }
    pub fn depth(&self) -> Int {
        self.tree_depth_
    }
    pub fn solve_tree_speedup(&self) -> f64 {
        self.ops_solve_ / self.critops_solve_
    }
    pub fn ptr(&self) -> &Vec<Int64> {
        &self.ptr_
    }
    pub fn iperm(&self) -> &Vec<Int> {
        &self.iperm_
    }
    pub fn sn_parent(&self) -> &Vec<Int> {
        &self.sn_parent_
    }
    pub fn sn_start(&self) -> &Vec<Int> {
        &self.sn_start_
    }
    pub fn pivot_sign(&self) -> &Vec<Int> {
        &self.pivot_sign_
    }
    pub fn schedule(&self) -> &TreeSchedule {
        &self.schedule_solve_
    }

    pub fn print(&self, logger: &Logger, verbose: bool) {
        let mut s = String::new();
        s += "\nFactorisation statistics\n";
        s += &format!("{}{}\n", textline("Size:"), sci(self.n_ as f64, 0, 2));
        s += &format!("{}{}\n", textline("Nnz:"), sci(self.nz_ as f64, 0, 2));
        s += &format!("{}{}\n", textline("Fill-in:"), fix(self.fillin_, 0, 2));
        s += &format!("{}{}\n", textline("Serial memory:"), memory_string(self.serial_storage_));
        s += &format!("{}{}\n", textline("Flops:"), sci(self.flops_, 0, 1));
        if verbose {
            s += &format!("{}{}\n", textline("Sparse ops:"), sci(self.spops_, 0, 1));
            s += &format!("{}{}\n", textline("Critical ops:"), sci(self.critops_, 0, 1));
            s += &format!("{}{}\n", textline("Max tree speedup:"), fix(self.flops_ / self.critops_, 0, 2));
            s += &format!("{}{}\n", textline("Tree depth:"), integer(self.tree_depth_, 0));
            s += &format!("{}{}\n", textline("Number of solve tasks:"), integer(self.schedule_solve_.count(), 0));
            s += &format!("{}{}\n", textline("Solve tree speedup:"), fix(self.ops_solve_ / self.critops_solve_, 0, 2));
            s += &format!("{}{}\n", textline("Artificial nz:"), sci(self.artificial_nz_ as f64, 0, 1));
            s += &format!("{}{}\n", textline("Artificial ops:"), sci(self.artificial_ops_, 0, 1));
            s += &format!("{}{}\n", textline("Largest front:"), integer(self.largest_front_, 0));
            s += &format!("{}{}\n", textline("Largest supernode:"), integer(self.largest_sn_, 0));
            s += &format!("{}{}\n", textline("Supernodes:"), integer(self.sn_, 0));
            s += &format!("{}{}\n", textline("Sn size <= 1:"), integer(self.sn_size_1_, 0));
            s += &format!("{}{}\n", textline("Sn size <= 10:"), integer(self.sn_size_10_, 0));
            s += &format!("{}{}\n", textline("Sn size <= 100:"), integer(self.sn_size_100_, 0));
            s += &format!("{}{}\n", textline("Sn avg size:"), sci(self.n_ as f64 / self.sn_ as f64, 0, 1));
        }
        logger.print(&s);
    }
}
