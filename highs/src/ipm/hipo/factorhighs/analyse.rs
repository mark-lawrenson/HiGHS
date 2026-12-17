//! Port of `highs/ipm/hipo/factorhighs/Analyse.cpp`, `highs/ipm/hipo/factorhighs/Analyse.h`.
//!
//! Class to perform the analyse phase of the factorisation. The final symbolic
//! factorisation is stored in an object of type Symbolic. The timing clocks of
//! the C++ (HIPO_TIMING_LEVEL 0) expand to nothing and are not ported.
use super::data_collector::DataCollector;
use super::factor_highs_options::FHoptions;
use super::factor_highs_settings::*;
use super::return_values::*;
use super::symbolic::{Symbolic, TreeSchedule};
use crate::ipm::hipo::auxiliary::auxiliary::*;
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};
use crate::ipm::hipo::auxiliary::logger::Logger;
use crate::lp_data::h_const::kHighsInf;
use crate::util::highs_disjoint_sets::HighsDisjointSets;
use crate::util::std_algo;
use std::collections::BTreeMap;

const int32_limit: Int64 = i32::MAX as Int64;
const int64_limit: Int64 = i64::MAX;

pub struct Analyse<'a> {
    ready_: bool,

    // Matrix to be factorised, stored in upper and lower triangular format
    rows_upper_: Vec<Int>,
    ptr_upper_: Vec<Int>,
    rows_lower_: Vec<Int>,
    ptr_lower_: Vec<Int>,

    // info about matrix and factor
    n_: Int,
    nz_: Int,
    nz_factor_: Int64,
    dense_ops_: f64,
    dense_ops_norelax_: f64,
    sparse_ops_: f64,
    critical_ops_: f64,
    signs_: Vec<Int>,

    // Permutation and inverse permutation
    perm_: Vec<Int>,
    iperm_: Vec<Int>,

    // Elimination tree
    parent_: Vec<Int>,
    // postorder of the elimination tree
    postorder_: Vec<Int>,
    // number of entries in each column of L
    col_count_: Vec<Int>,

    // sparsity pattern of supernodes of L
    rows_sn_: Vec<Int>,
    ptr_sn_: Vec<Int64>,
    sn_indices_: Vec<Int>,

    // fundamental supernodes information
    sn_count_: Int,
    artificial_nz_: Int64,
    sn_belong_: Vec<Int>,
    sn_start_: Vec<Int>,
    sn_parent_: Vec<Int>,

    // temporary storage for relaxing supernodes
    fake_nz_: Vec<Int64>,
    merged_into_: Vec<Int>,
    merged_sn_: Int,

    relind_cols_: Vec<Int>,
    relind_clique_: Vec<Vec<Int>>,
    consecutive_sums_: Vec<Vec<Int>>,

    // estimate of maximum storage
    serial_storage_: f64,
    max_stack_size_: Int64,

    clique_block_start_: Vec<Vec<Int64>>,

    FH_opt_: &'a FHoptions,
    logger_: Option<&'a Logger>,
    #[allow(dead_code)]
    data_: &'a mut DataCollector,

    schedule_solve_: TreeSchedule,
    ops_solve_: f64,
    critical_ops_solve_: f64,
    task_ops_solve_: Vec<f64>,
}

impl<'a> Analyse<'a> {
    /// Constructor: matrix must be in lower triangular format.
    /// Input the symmetric matrix to be analysed in CSC format. rows contains
    /// the row indices, ptr the starting points of each column. Only the lower
    /// triangular part is used. Diagonal entries must be stored for each
    /// column, even if zero. signs contains the sign that each pivot should
    /// have.
    pub fn new(
        n: Int,
        nz: Int,
        rows: &[Int],
        ptr: &[Int],
        signs: &[Int],
        FH_opt: &'a FHoptions,
        logger: Option<&'a Logger>,
        data: &'a mut DataCollector,
        perm: &[Int],
    ) -> Self {
        let nu = n as usize;
        let mut a = Analyse {
            ready_: false,
            rows_upper_: Vec::new(),
            ptr_upper_: Vec::new(),
            rows_lower_: rows[..nz as usize].to_vec(),
            ptr_lower_: ptr[..nu + 1].to_vec(),
            n_: n,
            nz_: nz,
            nz_factor_: 0,
            dense_ops_: 0.0,
            dense_ops_norelax_: 0.0,
            sparse_ops_: 0.0,
            critical_ops_: 0.0,
            signs_: signs[..nu].to_vec(),
            perm_: perm[..nu].to_vec(),
            iperm_: Vec::new(),
            parent_: Vec::new(),
            postorder_: Vec::new(),
            col_count_: Vec::new(),
            rows_sn_: Vec::new(),
            ptr_sn_: Vec::new(),
            sn_indices_: Vec::new(),
            sn_count_: 0,
            artificial_nz_: 0,
            sn_belong_: Vec::new(),
            sn_start_: Vec::new(),
            sn_parent_: Vec::new(),
            fake_nz_: Vec::new(),
            merged_into_: Vec::new(),
            merged_sn_: 0,
            relind_cols_: Vec::new(),
            relind_clique_: Vec::new(),
            consecutive_sums_: Vec::new(),
            serial_storage_: 0.0,
            max_stack_size_: 0,
            clique_block_start_: Vec::new(),
            FH_opt_: FH_opt,
            logger_: logger,
            data_: data,
            schedule_solve_: TreeSchedule::default(),
            ops_solve_: 0.0,
            critical_ops_solve_: 0.0,
            task_ops_solve_: Vec::new(),
        };

        // adjust data if one-based indexing is used
        if a.FH_opt_.one_indexing {
            for i in a.rows_lower_.iter_mut() {
                *i -= 1;
            }
            for i in a.ptr_lower_.iter_mut() {
                *i -= 1;
            }
            for i in a.perm_.iter_mut() {
                *i -= 1;
            }
        }

        // Create upper triangular part
        a.rows_upper_.resize(a.nz_ as usize, 0);
        a.ptr_upper_.resize(nu + 1, 0);
        transpose_vec(&a.ptr_lower_, &a.rows_lower_, &mut a.ptr_upper_, &mut a.rows_upper_);

        // Permute the matrix with identical permutation, to extract upper
        // triangular part, if the input is not lower triangular.
        let id_perm: Vec<Int> = (0..n).collect();
        a.permute(&id_perm);

        // actual number of nonzeros of only upper triangular part
        a.nz_ = *a.ptr_upper_.last().unwrap();

        // number of nonzeros potentially changed after Permute.
        a.rows_upper_.resize(a.nz_ as usize, 0);

        // double transpose to sort columns
        a.ptr_lower_.resize(nu + 1, 0);
        a.rows_lower_.resize(a.nz_ as usize, 0);
        a.double_transpose();

        a.iperm_.resize(nu, 0);
        inverse_perm(&a.perm_, &mut a.iperm_);

        a.ready_ = true;
        a
    }

    /// transpose upper into lower, then lower into upper: sorts the columns
    fn double_transpose(&mut self) {
        transpose_vec(&self.ptr_upper_, &self.rows_upper_, &mut self.ptr_lower_, &mut self.rows_lower_);
        transpose_vec(&self.ptr_lower_, &self.rows_lower_, &mut self.ptr_upper_, &mut self.rows_upper_);
    }

    fn permute(&mut self, iperm: &[Int]) {
        let mut empty_vals: Vec<f64> = Vec::new();
        permute_sym(iperm, &mut self.ptr_upper_, &mut self.rows_upper_, &mut empty_vals, false);
    }

    /// Find elimination tree (Liu 1986; Davis 2006), for upper triangular
    /// matrices. parent[i] = j means that j is the parent of i; roots have -1.
    fn e_tree(&mut self) {
        let n = self.n_ as usize;
        self.parent_.clear();
        self.parent_.resize(n, -1);
        let mut subtrees = HighsDisjointSets::<false>::new(self.n_);
        let mut set_top: Vec<Int> = (0..self.n_).collect();

        for j in 0..n {
            for el in self.ptr_upper_[j]..self.ptr_upper_[j + 1] {
                let i = self.rows_upper_[el as usize];
                if i as usize >= j {
                    continue;
                }

                let root = set_top[subtrees.get_set(i) as usize];
                if root as usize == j {
                    continue;
                }

                self.parent_[root as usize] = j as Int;
                subtrees.merge(root, j as Int);
                set_top[subtrees.get_set(j as Int) as usize] = j as Int;
            }
        }
    }

    /// Find a postordering of the elimination tree using depth first search
    fn postorder(&mut self) {
        let n = self.n_ as usize;
        self.postorder_.resize(n, 0);

        // create linked list of children
        let (mut head, mut next) = (Vec::new(), Vec::new());
        children_linked_list(&self.parent_, &mut head, &mut next);

        // Execute depth first search only for root node(s)
        let mut start: Int = 0;
        for node in 0..n {
            if self.parent_[node] == -1 {
                dfs_postorder(node as Int, &mut start, &mut head, &next, &mut self.postorder_);
            }
        }

        // Permute elimination tree based on postorder
        let mut ipost = vec![0 as Int; n];
        inverse_perm(&self.postorder_, &mut ipost);
        let mut new_parent = vec![0 as Int; n];
        for i in 0..n {
            if self.parent_[i] != -1 {
                new_parent[ipost[i] as usize] = ipost[self.parent_[i] as usize];
            } else {
                new_parent[ipost[i] as usize] = -1;
            }
        }
        self.parent_ = new_parent;

        // Permute matrix based on postorder
        self.permute(&ipost);

        // double transpose to sort columns and compute lower part
        self.double_transpose();

        // Update perm and iperm
        permute_vector(&mut self.perm_, &self.postorder_);
        inverse_perm(&self.perm_, &mut self.iperm_);
    }

    /// Column counts of L via row subtrees (Gilbert, Ng, Peyton 1994; Davis
    /// 2006). Requires a postordered etree.
    fn col_count(&mut self) {
        let n = self.n_ as usize;
        let mut first_desc = Vec::new();
        first_descendant(&self.parent_, &mut first_desc);

        self.col_count_.clear();
        self.col_count_.resize(n, 0);
        for node in 0..n {
            // row subtree of an etree leaf consists only of the leaf itself
            if first_desc[node] as usize == node {
                self.col_count_[node] += 1;
            }
            // row subtree of node ends at node
            if self.parent_[node] != -1 {
                self.col_count_[self.parent_[node] as usize] -= 1;
            }
        }

        // last column with a nonzero in each row, and last leaf of each row
        // subtree
        let mut last_nz_col = vec![-1 as Int; n];
        let mut last_leaf_col = vec![-1 as Int; n];

        // sets of processed nodes; set_top gives the highest etree node of
        // each set
        let mut processed = HighsDisjointSets::<false>::new(self.n_);
        let mut set_top: Vec<Int> = (0..self.n_).collect();

        for col in 0..n {
            for el in self.ptr_lower_[col]..self.ptr_lower_[col + 1] {
                let row = self.rows_lower_[el as usize] as usize;
                if row <= col {
                    continue;
                }

                // col is a new leaf unless the previous nonzero of row is
                // below col
                let new_leaf = last_nz_col[row] < first_desc[col];
                last_nz_col[row] = col as Int;
                if !new_leaf {
                    continue;
                }

                self.col_count_[col] += 1;
                let prev = last_leaf_col[row];
                if prev != -1 {
                    self.col_count_[set_top[processed.get_set(prev) as usize] as usize] -= 1;
                }
                last_leaf_col[row] = col as Int;
            }

            // attach col to its parent
            let up = self.parent_[col];
            if up != -1 {
                processed.merge(col as Int, up);
                set_top[processed.get_set(up) as usize] = up;
            }
        }

        // accumulate contributions up the etree
        for j in 0..n {
            if self.parent_[j] != -1 {
                let p = self.parent_[j] as usize;
                self.col_count_[p] += self.col_count_[j];
            }
        }

        // compute nonzeros of L
        self.dense_ops_norelax_ = 0.0;
        self.nz_factor_ = 0;
        for j in 0..n {
            self.nz_factor_ += self.col_count_[j] as Int64;
            self.dense_ops_norelax_ += (self.col_count_[j] - 1) as f64 * (self.col_count_[j] - 1) as f64;
        }
    }

    /// Find fundamental supernodes.
    fn fundamental_supernodes(&mut self) {
        let n = self.n_ as usize;
        // is_sn[i] is true if node i is the start of a fundamental supernode
        let mut is_sn = vec![false; n];
        let mut prev_nonz = vec![-1 as Int; n];

        // tree is postordered, so the subtree of j is [first_desc[j], j]
        let mut first_desc = Vec::new();
        first_descendant(&self.parent_, &mut first_desc);

        for j in 0..n {
            for el in self.ptr_lower_[j]..self.ptr_lower_[j + 1] {
                let i = self.rows_lower_[el as usize] as usize;
                let k = prev_nonz[i];

                // mark as fundamental sn, nodes which are leaf of subtrees
                if k < first_desc[j] {
                    is_sn[j] = true;
                }

                // mark as fundamental sn, nodes which have more than one
                // child, i.e. whose subtree is not the subtree of i plus the
                // node itself
                let p = self.parent_[i];
                if p != -1 && (i as Int != p - 1 || first_desc[i] != first_desc[p as usize]) {
                    is_sn[p as usize] = true;
                }

                prev_nonz[i] = j as Int;
            }
        }

        // create information about fundamental supernodes
        self.sn_belong_.resize(n, 0);
        let mut sn_number: Int = -1;
        for i in 0..n {
            // if is_sn[i] is true, then node i is the start of a new supernode
            if is_sn[i] {
                sn_number += 1;
            }
            // mark node i as belonging to the current supernode
            self.sn_belong_[i] = sn_number;
        }

        // number of supernodes found
        self.sn_count_ = *self.sn_belong_.last().unwrap() + 1;
        let snc = self.sn_count_ as usize;

        // sn_start_ contains pointers to the starting node of each supernode
        self.sn_start_.resize(snc + 1, 0);
        let mut next = 0;
        for i in 0..n {
            if is_sn[i] {
                self.sn_start_[next] = i as Int;
                next += 1;
            }
        }
        self.sn_start_[next] = self.n_;

        // build supernodal elimination tree
        self.sn_parent_.resize(snc, 0);
        for i in 0..snc.saturating_sub(1) {
            let j = self.parent_[(self.sn_start_[i + 1] - 1) as usize];
            if j != -1 {
                self.sn_parent_[i] = self.sn_belong_[j as usize];
            } else {
                self.sn_parent_[i] = -1;
            }
        }
        *self.sn_parent_.last_mut().unwrap() = -1;
    }

    /// Choose which strategy to use for supernode amalgamation, and run it
    /// again to set the information.
    fn relax_supernodes(&mut self) {
        let (mut flops_1, mut spops_1) = (0.0, 0.0);
        self.relax_sn_max_nz(&mut flops_1, &mut spops_1);
        let ops_1 = flops_1 + kSpopsWeightSn * spops_1;

        let (mut flops_2, mut spops_2) = (0.0, 0.0);
        self.relax_sn_net_ops(&mut flops_2, &mut spops_2);
        let ops_2 = flops_2 + kSpopsWeightSn * spops_2;

        let total_ops_reduced = ops_2 < ops_1;
        let spops_reduced_enough = spops_2 < spops_1 * 0.6;

        if total_ops_reduced && spops_reduced_enough {
            self.relax_sn_net_ops(&mut flops_2, &mut spops_2);
        } else {
            self.relax_sn_max_nz(&mut flops_1, &mut spops_1);
        }
    }

    fn sn_sizes(&mut self) -> (Vec<Int>, Vec<Int>) {
        let snc = self.sn_count_ as usize;
        let mut sn_size = vec![0 as Int; snc];
        let mut clique_size = vec![0 as Int; snc];
        self.fake_nz_.clear();
        self.fake_nz_.resize(snc, 0);
        for i in 0..snc {
            sn_size[i] = self.sn_start_[i + 1] - self.sn_start_[i];
            clique_size[i] = self.col_count_[self.sn_start_[i] as usize] - sn_size[i];
        }
        (sn_size, clique_size)
    }

    fn relax_sn_net_ops(&mut self, flops: &mut f64, spops: &mut f64) {
        let snc = self.sn_count_ as usize;
        let (mut sn_size, clique_size) = self.sn_sizes();

        // build linked lists of children
        let (mut first_child, mut next_child) = (Vec::new(), Vec::new());
        children_linked_list(&self.sn_parent_, &mut first_child, &mut next_child);

        // Merge supernodes
        self.merged_into_.clear();
        self.merged_into_.resize(snc, -1);
        self.merged_sn_ = 0;

        for sn in 0..snc {
            // sort children by increasing size
            let mut children: Vec<Int> = Vec::new();
            let mut child = first_child[sn];
            while child != -1 {
                children.push(child);
                child = next_child[child as usize];
            }
            {
                let ss = &sn_size;
                std_algo::sort_by(&mut children, |&a, &b| ss[a as usize] < ss[b as usize]);
            }

            for &child in &children {
                let c = child as usize;
                // how many zero rows would become nonzero
                let rows_filled: Int = sn_size[sn] + clique_size[sn] - clique_size[c];

                // how many zero entries would become nonzero
                let nz_added: Int64 = rows_filled as Int64 * sn_size[c] as Int64;

                // how many artificial nonzeros would the merged supernode have
                let total_art_nz: Int64 = nz_added + self.fake_nz_[sn] + self.fake_nz_[c];

                // Int arithmetic, as in the C++
                let sc = sn_size[c];
                let flops_added_i: Int = rows_filled.wrapping_mul(rows_filled).wrapping_mul(sc).wrapping_add(
                    (2 as Int).wrapping_mul(rows_filled).wrapping_mul(
                        sc.wrapping_mul(sc + clique_size[c]).wrapping_sub(sc.wrapping_mul(sc + 1) / 2),
                    ),
                );
                let flops_added = flops_added_i as f64;

                let spops_removed = (clique_size[c].wrapping_mul(clique_size[c] + 1) / 2) as f64;

                let net_ops = flops_added - kSpopsWeightSn * spops_removed;

                if net_ops < 0.0 {
                    // merge child with parent
                    sn_size[sn] += sn_size[c];
                    self.fake_nz_[sn] = total_art_nz;
                    self.merged_sn_ += 1;
                    self.merged_into_[c] = sn as Int;
                }
            }
        }

        *flops = 0.0;
        *spops = 0.0;
        for i in 0..snc {
            if self.merged_into_[i] == -1 {
                *spops += sn_spops(clique_size[i] as f64);
                *flops += sn_flops(sn_size[i] as f64, clique_size[i] as f64);
            }
        }
    }

    fn do_relax_sn_max_nz(&mut self, flops: &mut f64, spops: &mut f64, max_artificial_nz: Int64) -> f64 {
        let snc = self.sn_count_ as usize;
        let (mut sn_size, clique_size) = self.sn_sizes();

        // build linked lists of children
        let (mut first_child, mut next_child) = (Vec::new(), Vec::new());
        children_linked_list(&self.sn_parent_, &mut first_child, &mut next_child);

        // Merge supernodes
        self.merged_into_.clear();
        self.merged_into_.resize(snc, -1);
        self.merged_sn_ = 0;

        for sn in 0..snc {
            // keep iterating through the children of the supernode, until
            // there's no more child to merge with
            loop {
                let mut child = first_child[sn];

                // info for first criterion
                let mut nz_fakenz: Int64 = int64_limit;
                let mut size_fakenz: Int = 0;
                let mut child_fakenz: Int = -1;

                while child != -1 {
                    let c = child as usize;
                    // how many zero rows would become nonzero
                    let rows_filled = sn_size[sn] + clique_size[sn] - clique_size[c];

                    // how many zero entries would become nonzero
                    let nz_added = rows_filled as Int64 * sn_size[c] as Int64;

                    // how many artificial nonzeros would the merged supernode
                    // have
                    let total_art_nz = nz_added + self.fake_nz_[sn] + self.fake_nz_[c];

                    // Save child with smallest number of artificial zeros
                    // created. Ties are broken based on size of child.
                    if total_art_nz < nz_fakenz || (total_art_nz == nz_fakenz && size_fakenz < sn_size[c]) {
                        nz_fakenz = total_art_nz;
                        size_fakenz = sn_size[c];
                        child_fakenz = child;
                    }

                    child = next_child[c];
                }

                if nz_fakenz <= max_artificial_nz {
                    // merging creates fewer nonzeros than the maximum allowed

                    // update information of parent
                    sn_size[sn] += size_fakenz;
                    self.fake_nz_[sn] = nz_fakenz;

                    // count number of merged supernodes
                    self.merged_sn_ += 1;

                    // save information about merging of supernodes
                    self.merged_into_[child_fakenz as usize] = sn as Int;

                    // remove child from linked list of children
                    child = first_child[sn];
                    if child == child_fakenz {
                        // child_smallest is the first child
                        first_child[sn] = next_child[child_fakenz as usize];
                    } else {
                        while next_child[child as usize] != child_fakenz {
                            child = next_child[child as usize];
                        }
                        // now child is the previous child of child_smallest
                        next_child[child as usize] = next_child[child_fakenz as usize];
                    }
                } else {
                    // no more children can be merged with parent
                    break;
                }
            }
        }

        *flops = 0.0;
        *spops = 0.0;
        for i in 0..snc {
            if self.merged_into_[i] == -1 {
                *spops += sn_spops(clique_size[i] as f64);
                *flops += sn_flops(sn_size[i] as f64, clique_size[i] as f64);
            }
        }

        // compute total number of artificial nonzeros and artificial ops for
        // this value of max_artificial_nz
        let mut temp_art_nz: f64 = 0.0;
        let mut temp_art_ops: f64 = 0.0;
        for sn in 0..snc {
            if self.merged_into_[sn] == -1 {
                temp_art_nz += self.fake_nz_[sn] as f64;
                temp_art_ops += sn_flops(sn_size[sn] as f64, clique_size[sn] as f64);
            }
        }
        let _ = temp_art_nz;
        temp_art_ops -= self.dense_ops_norelax_;

        // if enough fake nz or ops have been added, stop.
        temp_art_ops / (temp_art_ops + self.dense_ops_norelax_)
    }

    /// Child which produces smallest number of fake nonzeros is merged if
    /// resulting sn has fewer than max_artificial_nz fake nonzeros. Values of
    /// max_artificial_nz are chosen with bisection until the ratio of
    /// artificial ops is in [1,2]%.
    fn relax_sn_max_nz(&mut self, flops: &mut f64, spops: &mut f64) {
        let mut max_artificial_nz: Int64 = kStartThreshRelax as Int64;
        let mut largest_below: Int64 = -1;
        let mut smallest_above: Int64 = -1;

        let mut best_dist_ratio = kHighsInf;
        let mut best_max_art_nz: Int64 = -1;

        for _iter in 0..kMaxIterRelax {
            let ratio_fake = self.do_relax_sn_max_nz(flops, spops, max_artificial_nz);

            // store the best ratio, in case a good ratio is never found
            let dist_ratio_fake = (ratio_fake - kLowerRatioRelax).abs().min((ratio_fake - kUpperRatioRelax).abs());
            if dist_ratio_fake < best_dist_ratio {
                best_dist_ratio = dist_ratio_fake;
                best_max_art_nz = max_artificial_nz;
            }

            // try to find ratio in interval [0.01,0.02] using bisection
            if ratio_fake < kLowerRatioRelax {
                // ratio too small
                largest_below = max_artificial_nz;
                if smallest_above == -1 {
                    max_artificial_nz *= 2;
                } else {
                    max_artificial_nz = (largest_below + smallest_above) / 2;
                }
            } else if ratio_fake > kUpperRatioRelax {
                // ratio too large
                smallest_above = max_artificial_nz;
                if largest_below == -1 {
                    max_artificial_nz /= 2;
                } else {
                    max_artificial_nz = (largest_below + smallest_above) / 2;
                }
            } else {
                // good ratio
                return;
            }
        }

        // If reach here, no good ratio was found within kMaxIterRelax: choose
        // the best ratio found
        self.do_relax_sn_max_nz(flops, spops, best_max_art_nz);
    }

    fn after_relax_sn(&mut self) {
        let n = self.n_ as usize;
        let snc = self.sn_count_ as usize;

        // number of new supernodes
        let new_sn_count = (self.sn_count_ - self.merged_sn_) as usize;

        // keep track of number of row indices needed for each supernode
        self.sn_indices_.clear();
        self.sn_indices_.resize(new_sn_count, 0);

        // Create supernodal permutation
        let mut sn_perm = vec![0 as Int; snc];
        // number of new sn that includes the old sn
        let mut new_id = vec![0 as Int; snc];
        // new sn pointer vector
        let mut new_sn_start = vec![0 as Int; new_sn_count + 1];
        // keep track of the children merged into a given supernode
        let mut received_from: Vec<Vec<Int>> = vec![Vec::new(); snc];

        let mut start_perm: usize = 0;
        let mut sn_start_ind: usize = 0;
        let mut next_id: usize = 0;

        for sn in 0..snc {
            if self.merged_into_[sn] > -1 {
                // Current sn was merged into its parent.
                received_from[self.merged_into_[sn] as usize].push(sn as Int);
            } else {
                // Current sn is one of the new sn. Add merged supernodes to
                // the permutation, recursively.
                sn_start_ind += 1;

                let mut toadd: Vec<Int> = vec![sn as Int];
                while let Some(&current) = toadd.last() {
                    let cu = current as usize;
                    if !received_from[cu].is_empty() {
                        let rf = std::mem::take(&mut received_from[cu]);
                        toadd.extend_from_slice(&rf);
                    } else {
                        toadd.pop();
                        sn_perm[start_perm] = current;
                        start_perm += 1;
                        new_id[cu] = next_id as Int;

                        // count number of nodes in each new supernode
                        new_sn_start[sn_start_ind] += self.sn_start_[cu + 1] - self.sn_start_[cu];
                    }
                }

                // keep track of total number of artificial nonzeros
                self.artificial_nz_ += self.fake_nz_[sn];

                // Compute number of indices for new sn: columns in the new sn
                // plus the clique size of the original supernode.
                self.sn_indices_[next_id] = new_sn_start[sn_start_ind] + self.col_count_[self.sn_start_[sn] as usize]
                    - self.sn_start_[sn + 1]
                    + self.sn_start_[sn];

                next_id += 1;
            }
        }

        // sum the number of cols in each new sn to obtain the sn pointers.
        for i in 0..new_sn_count {
            new_sn_start[i + 1] += new_sn_start[i];
        }

        // include artificial nonzeros in the nonzeros of the factor
        self.nz_factor_ += self.artificial_nz_;

        // compute number of flops needed for the factorisation
        self.dense_ops_ = 0.0;
        for sn in 0..new_sn_count {
            let colcount_sn = self.sn_indices_[sn] as f64;
            for i in 0..(new_sn_start[sn + 1] - new_sn_start[sn]) {
                let i = i as f64;
                self.dense_ops_ += (colcount_sn - i - 1.0) * (colcount_sn - i - 1.0);
            }
        }

        // Create nodal permutation
        let mut new_perm = vec![0 as Int; n];
        let mut start = 0;
        for i in 0..snc {
            let sn = sn_perm[i] as usize;
            for j in self.sn_start_[sn]..self.sn_start_[sn + 1] {
                new_perm[start] = j;
                start += 1;
            }
        }
        let mut new_iperm = vec![0 as Int; n];
        inverse_perm(&new_perm, &mut new_iperm);

        // Create new sn elimination tree
        let mut new_sn_parent = vec![-1 as Int; new_sn_count];
        for i in 0..snc {
            if self.sn_parent_[i] == -1 {
                continue;
            }
            let ii = new_id[i];
            let pp = new_id[self.sn_parent_[i] as usize];
            if ii == pp {
                continue;
            }
            new_sn_parent[ii as usize] = pp;
        }

        // build new snBelong, i.e., the sn to which each column belongs
        for sn in 0..snc {
            for i in self.sn_start_[sn]..self.sn_start_[sn + 1] {
                self.sn_belong_[i as usize] = new_id[sn];
            }
        }
        permute_vector(&mut self.sn_belong_, &new_perm);
        permute_vector(&mut self.col_count_, &new_perm);

        // Overwrite previous data
        self.sn_parent_ = new_sn_parent;
        self.sn_start_ = new_sn_start;
        self.sn_count_ = new_sn_count as Int;

        // Permute matrix based on new permutation
        self.permute(&new_iperm);
        self.double_transpose();

        // Update perm and iperm
        permute_vector(&mut self.perm_, &new_perm);
        inverse_perm(&self.perm_, &mut self.iperm_);
    }

    fn sn_pattern(&mut self) {
        let n = self.n_ as usize;
        let snc = self.sn_count_ as usize;

        // number of total indices needed
        let mut indices: Int64 = 0;
        for &i in &self.sn_indices_ {
            indices += i as Int64;
        }

        // allocate space for sn pattern
        self.rows_sn_.resize(indices as usize, 0);
        self.ptr_sn_.resize(snc + 1, 0);

        // keep track of visited supernodes
        let mut mark = vec![-1 as Int; snc];

        // compute column pointers of L
        let mut work: Vec<Int64> = self.sn_indices_.iter().map(|&i| i as Int64).collect();
        counts2_ptr(work.len() as Int, &mut self.ptr_sn_, &mut work);

        // consider each row
        for i in 0..n {
            // for all entries in the row of lower triangle
            for el in self.ptr_upper_[i]..self.ptr_upper_[i + 1] {
                // there is nonzero (i,j)
                let j = self.rows_upper_[el as usize] as usize;

                // supernode to which column j belongs to
                let mut snj = self.sn_belong_[j];

                // while supernodes are not yet considered
                while snj != -1 && mark[snj as usize] != i as Int {
                    // we may end up too far
                    if self.sn_start_[snj as usize] > i as Int {
                        break;
                    }
                    // supernode snj is now considered for row i
                    mark[snj as usize] = i as Int;

                    // there is a nonzero entry in supernode snj at row i
                    self.rows_sn_[work[snj as usize] as usize] = i as Int;
                    work[snj as usize] += 1;

                    // go up the elimination tree
                    snj = self.sn_parent_[snj as usize];
                }
            }
        }
    }

    /// Relative indices of the original columns wrt the frontal matrix of the
    /// corresponding supernode
    fn relative_ind_cols(&mut self) {
        self.relind_cols_.resize(self.nz_ as usize, 0);

        for sn in 0..self.sn_count_ as usize {
            let ptl_start = self.ptr_sn_[sn];
            let ptl_end = self.ptr_sn_[sn + 1];

            for col in self.sn_start_[sn] as usize..self.sn_start_[sn + 1] as usize {
                let mut pt_a = self.ptr_lower_[col] as usize;
                let mut pt_l = ptl_start;
                let mut index: Int = 0;
                let col_size = self.ptr_lower_[col + 1] - self.ptr_lower_[col];

                while pt_l < ptl_end {
                    // if found all the relative indices that are needed, stop
                    if index == col_size {
                        break;
                    }
                    // check if indices coincide
                    if self.rows_sn_[pt_l as usize] == self.rows_lower_[pt_a] {
                        self.relind_cols_[(self.ptr_lower_[col] + index) as usize] = (pt_l - ptl_start) as Int;
                        index += 1;
                        pt_l += 1;
                        pt_a += 1;
                    } else {
                        pt_l += 1;
                    }
                }
            }
        }
    }

    /// Relative indices of the child clique wrt the frontal matrix of the
    /// parent supernode
    fn relative_ind_clique(&mut self) {
        let snc = self.sn_count_ as usize;
        self.relind_clique_.resize(snc, Vec::new());
        self.consecutive_sums_.resize(snc, Vec::new());

        for sn in 0..snc {
            // if there is no parent, skip supernode
            if self.sn_parent_[sn] == -1 {
                continue;
            }
            let parent = self.sn_parent_[sn] as usize;

            let sn_size = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let sn_column_size = (self.ptr_sn_[sn + 1] - self.ptr_sn_[sn]) as Int;
            let sn_clique_size = sn_column_size - sn_size;

            // count number of assembly operations during factorise
            self.sparse_ops_ += sn_spops(sn_clique_size as f64);

            self.relind_clique_[sn].resize(sn_clique_size as usize, 0);

            let mut ptr_current = self.ptr_sn_[sn] + sn_size as Int64;
            let mut ptr_parent = self.ptr_sn_[parent];
            let ptr_parent_start = ptr_parent;
            let ptr_parent_end = self.ptr_sn_[parent + 1];

            let mut index: Int = 0;
            while ptr_parent < ptr_parent_end {
                if index == sn_clique_size {
                    break;
                }
                if self.rows_sn_[ptr_current as usize] == self.rows_sn_[ptr_parent as usize] {
                    self.relind_clique_[sn][index as usize] = (ptr_parent - ptr_parent_start) as Int;
                    index += 1;
                    ptr_parent += 1;
                    ptr_current += 1;
                } else {
                    ptr_parent += 1;
                }
            }

            // Difference between consecutive relative indices.
            let cs = &mut self.consecutive_sums_[sn];
            let rc = &self.relind_clique_[sn];
            cs.resize(sn_clique_size as usize, 0);
            for i in 0..(sn_clique_size - 1).max(0) as usize {
                cs[i] = rc[i + 1] - rc[i];
            }

            // Number of consecutive sums that can be done in one blas call.
            if let Some(b) = cs.last_mut() {
                *b = 1;
            }
            let mut i = sn_clique_size - 2;
            while i >= 0 {
                let iu = i as usize;
                if cs[iu] > 1 {
                    cs[iu] = 1;
                } else if cs[iu] == 1 {
                    cs[iu] = cs[iu + 1] + 1;
                } else if let Some(l) = self.logger_ {
                    l.print_info("Error in consecutiveSums\n");
                }
                i -= 1;
            }
        }
    }

    /// storage required by frontal and clique, based on the format used
    fn compute_storage(&self, fr: Int, sz: Int, fr_entries: &mut Int64, cl_entries: &mut Int64) {
        let cl = fr - sz;
        let nb = self.FH_opt_.nb;

        let mut n_blocks = (sz - 1) / nb + 1;
        let mut temp: Vec<Int64> = Vec::new();
        *fr_entries = get_diag_start(fr, sz, nb, n_blocks, &mut temp, false);

        // clique is stored as a collection of rectangles
        n_blocks = (cl - 1) / nb + 1;
        let mut schur_size: Int64 = 0;
        for j in 0..n_blocks {
            let jb = nb.min(cl - j * nb);
            schur_size += (cl - j * nb) as Int64 * jb as Int64;
        }
        *cl_entries = schur_size;
    }

    /// Critical path within the supernodal elimination tree
    fn compute_critical_path(&mut self) {
        let snc = self.sn_count_ as usize;
        let mut critical_ops = vec![0.0f64; snc];

        let (mut head, mut next) = (Vec::new(), Vec::new());
        children_linked_list(&self.sn_parent_, &mut head, &mut next);

        for sn in 0..snc {
            let sz = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let fr = (self.ptr_sn_[sn + 1] - self.ptr_sn_[sn]) as Int;
            critical_ops[sn] = sn_flops(sz as f64, (fr - sz) as f64);
        }

        for sn in 0..snc {
            if head[sn] == -1 {
                continue;
            }
            let mut max_ops: f64 = 0.0;
            let mut child = head[sn];
            while child != -1 {
                max_ops = max_ops.max(critical_ops[sn] + critical_ops[child as usize]);
                child = next[child as usize];
            }
            critical_ops[sn] = max_ops;
        }

        for sn in 0..snc {
            self.critical_ops_ = self.critical_ops_.max(critical_ops[sn]);
        }
    }

    /// Critical path within the task elimination tree of the solve
    fn compute_critical_path_solve(&mut self) {
        let tc = self.schedule_solve_.count() as usize;
        let mut critical_ops = vec![0.0f64; tc];

        let (mut head, mut next) = (Vec::new(), Vec::new());
        children_linked_list(&self.schedule_solve_.task_parent, &mut head, &mut next);

        self.ops_solve_ = 0.0;
        self.critical_ops_solve_ = 0.0;

        for task in 0..tc {
            critical_ops[task] = self.task_ops_solve_[task];
            self.ops_solve_ += self.task_ops_solve_[task];
        }

        for task in 0..tc {
            if head[task] == -1 {
                continue;
            }
            let mut max_ops: f64 = 0.0;
            let mut child = head[task];
            while child != -1 {
                max_ops = max_ops.max(critical_ops[task] + critical_ops[child as usize]);
                child = next[child as usize];
            }
            critical_ops[task] = max_ops;
        }

        for task in 0..tc {
            self.critical_ops_solve_ = self.critical_ops_solve_.max(critical_ops[task]);
        }
    }

    fn reorder_children(&mut self) {
        let n = self.n_ as usize;
        let snc = self.sn_count_ as usize;
        let mut clique_entries = vec![0 as Int64; snc];
        let mut frontal_entries = vec![0 as Int64; snc];
        let mut storage = vec![0.0f64; snc];
        let mut storage_factors = vec![0.0f64; snc];

        // initialise data of supernodes
        for sn in 0..snc {
            let sz = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let fr = self.col_count_[self.sn_start_[sn] as usize];
            let (mut fe, mut ce) = (0, 0);
            self.compute_storage(fr, sz, &mut fe, &mut ce);
            frontal_entries[sn] = fe;
            clique_entries[sn] = ce;

            // number of entries in factors within the subtree
            storage_factors[sn] += frontal_entries[sn] as f64;
            if self.sn_parent_[sn] != -1 {
                let p = self.sn_parent_[sn] as usize;
                storage_factors[p] += storage_factors[sn];
            }
        }

        let (mut head, mut next) = (Vec::new(), Vec::new());
        children_linked_list(&self.sn_parent_, &mut head, &mut next);

        for sn in 0..snc {
            // leaf node
            if head[sn] == -1 {
                storage[sn] = (frontal_entries[sn] + clique_entries[sn]) as f64;
                continue;
            }

            // save children and values to sort
            let mut children: Vec<(Int, f64)> = Vec::new();
            let mut child = head[sn];
            while child != -1 {
                let c = child as usize;
                let value = storage[c] - clique_entries[c] as f64 - storage_factors[c];
                children.push((child, value));
                child = next[c];
            }

            // sort children in decreasing order of the values
            std_algo::sort_by(&mut children, |a, b| a.1 > b.1);

            // modify linked lists with new order of children
            head[sn] = children[0].0;
            for i in 0..children.len() - 1 {
                next[children[i].0 as usize] = children[i + 1].0;
            }
            next[children.last().unwrap().0 as usize] = -1;
        }

        // build supernodal permutation with dfs
        let mut sn_perm = vec![0 as Int; snc];
        let mut start: Int = 0;
        for sn in 0..snc {
            if self.sn_parent_[sn] == -1 {
                dfs_postorder(sn as Int, &mut start, &mut head, &next, &mut sn_perm);
            }
        }

        // Create nodal permutation
        let mut new_perm = vec![0 as Int; n];
        let mut st = 0usize;
        for i in 0..snc {
            let sn = sn_perm[i] as usize;
            for j in self.sn_start_[sn]..self.sn_start_[sn + 1] {
                new_perm[st] = j;
                st += 1;
            }
        }
        let mut new_iperm = vec![0 as Int; n];
        inverse_perm(&new_perm, &mut new_iperm);

        // Create new sn elimination tree
        let mut isn_perm = vec![0 as Int; snc];
        inverse_perm(&sn_perm, &mut isn_perm);
        let mut new_sn_parent = vec![0 as Int; snc];
        for i in 0..snc {
            if self.sn_parent_[i] != -1 {
                new_sn_parent[isn_perm[i] as usize] = isn_perm[self.sn_parent_[i] as usize];
            } else {
                new_sn_parent[isn_perm[i] as usize] = -1;
            }
        }

        // build new snBelong
        for sn in 0..snc {
            for i in self.sn_start_[sn]..self.sn_start_[sn + 1] {
                self.sn_belong_[i as usize] = isn_perm[sn];
            }
        }
        permute_vector(&mut self.sn_belong_, &new_perm);

        // permute other vectors that may be needed
        permute_vector(&mut self.col_count_, &new_perm);
        permute_vector(&mut self.sn_indices_, &sn_perm);

        // Create new snStart
        let mut cols_per_sn = vec![0 as Int; snc];
        for sn in 0..snc {
            cols_per_sn[sn] = self.sn_start_[sn + 1] - self.sn_start_[sn];
        }
        permute_vector(&mut cols_per_sn, &sn_perm);
        for i in 0..snc.saturating_sub(1) {
            cols_per_sn[i + 1] += cols_per_sn[i];
        }
        for i in 0..snc {
            self.sn_start_[i + 1] = cols_per_sn[i];
        }

        // Overwrite previous data
        self.sn_parent_ = new_sn_parent;

        // Permute matrix based on new permutation
        self.permute(&new_iperm);
        self.double_transpose();

        // Update perm and iperm
        permute_vector(&mut self.perm_, &new_perm);
        inverse_perm(&self.perm_, &mut self.iperm_);
    }

    fn compute_block_start(&mut self) {
        let nb = self.FH_opt_.nb;
        let snc = self.sn_count_ as usize;
        self.clique_block_start_.resize(snc, Vec::new());
        for sn in 0..snc {
            let sn_size = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let ldf = (self.ptr_sn_[sn + 1] - self.ptr_sn_[sn]) as Int;
            let ldc = ldf - sn_size;
            let n_blocks = (ldc - 1) / nb + 1;

            let schur_size = get_diag_start(ldc, ldc, nb, n_blocks, &mut self.clique_block_start_[sn], false);
            self.clique_block_start_[sn].push(schur_size);
        }
    }

    /// BLAS is 32-bit: front_size * min(block_size, sn_size) must fit.
    fn check_overflow(&self) -> Int {
        for sn in 0..self.sn_count_ as usize {
            let sn_size = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let front_size = self.ptr_sn_[sn + 1] - self.ptr_sn_[sn];
            if front_size * sn_size.min(self.FH_opt_.nb) as Int64 > int32_limit {
                return 1;
            }
        }
        0
    }

    /// Minimum size of the stack to process the elimination tree serially.
    fn compute_stack_size(&mut self) {
        let snc = self.sn_count_ as usize;
        let mut clique_entries = vec![0 as Int64; snc];
        let mut stack_subtrees = vec![0 as Int64; snc];
        let mut total_frontal: Int64 = 0;

        for sn in 0..snc {
            let sz = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let fr = (self.ptr_sn_[sn + 1] - self.ptr_sn_[sn]) as Int;
            let mut frontal_entries: Int64 = 0;
            let mut ce = 0;
            self.compute_storage(fr, sz, &mut frontal_entries, &mut ce);
            clique_entries[sn] = ce;
            total_frontal += frontal_entries;
        }

        let (mut head, mut next) = (Vec::new(), Vec::new());
        children_linked_list(&self.sn_parent_, &mut head, &mut next);

        for sn in 0..snc {
            if head[sn] == -1 {
                stack_subtrees[sn] = clique_entries[sn];
                continue;
            }

            let mut clique_partial_entries: Int64 = 0;
            let mut storage_1: Int64 = 0;

            let mut child = head[sn];
            while child != -1 {
                let c = child as usize;
                let current = stack_subtrees[c] + clique_partial_entries;
                clique_partial_entries += clique_entries[c];
                storage_1 = storage_1.max(current);
                child = next[c];
            }

            let storage_2 = clique_partial_entries + clique_entries[sn];

            stack_subtrees[sn] = storage_1.max(storage_2);
            self.max_stack_size_ = self.max_stack_size_.max(stack_subtrees[sn]);
        }

        // bytes for the factorisation and the stack
        self.serial_storage_ = ((total_frontal + self.max_stack_size_) * 8) as f64;
    }

    fn compute_tree_schedule_solve(&mut self) {
        let snc = self.sn_count_ as usize;

        // compute number of operations for each supernode
        let mut sn_ops = vec![0.0f64; snc];
        let mut total_ops: f64 = 0.0;
        for sn in 0..snc {
            let sz = self.sn_start_[sn + 1] - self.sn_start_[sn];
            let fr = (self.ptr_sn_[sn + 1] - self.ptr_sn_[sn]) as Int;
            let this_sn_dense_ops = sz as f64 * (sz + 1) as f64 / 2.0 + sz as f64 * (fr - sz) as f64;
            sn_ops[sn] += this_sn_dense_ops;
            total_ops += this_sn_dense_ops;
        }

        let (mut head, mut next) = (Vec::new(), Vec::new());
        children_linked_list(&self.sn_parent_, &mut head, &mut next);

        let task_ops_thresh = (total_ops * kLargeTaskRelativeThresh).max(kLargeTaskAbsoluteThres);

        let mut sets = HighsDisjointSets::<false>::new(self.sn_count_);
        let mut child_ops = vec![0.0f64; snc];
        let mut task_numbering: BTreeMap<Int, Int> = BTreeMap::new();
        let mut task_count: Int = 0;

        // Assign supernodes to tasks
        for sn in 0..snc {
            let mut this_sn_task_ops = sn_ops[sn];
            let mut child = head[sn];
            while child != -1 {
                this_sn_task_ops += child_ops[child as usize];
                child = next[child as usize];
            }

            let task_large = this_sn_task_ops > task_ops_thresh;
            let task_root = self.sn_parent_[sn] == -1;

            if task_large || task_root {
                // completed a task
                child_ops[sn] = 0.0;
                task_numbering.insert(sets.get_set(sn as Int), task_count);
                task_count += 1;
            } else {
                // task still incomplete
                child_ops[sn] = this_sn_task_ops;
                sets.merge(sn as Int, self.sn_parent_[sn]);
            }
        }

        let tc = task_count as usize;
        self.schedule_solve_.sn_per_task.resize(tc, Vec::new());
        self.task_ops_solve_.clear();
        self.task_ops_solve_.resize(tc, 0.0);
        for sn in 0..snc {
            let task_id = *task_numbering.entry(sets.get_set(sn as Int)).or_insert(0) as usize;
            self.schedule_solve_.sn_per_task[task_id].push(sn as Int);
            self.task_ops_solve_[task_id] += sn_ops[sn];
        }

        // Create tree of dependencies among tasks.
        self.schedule_solve_.task_parent.clear();
        self.schedule_solve_.task_parent.resize(tc, -1);
        for task in 0..tc {
            for k in 0..self.schedule_solve_.sn_per_task[task].len() {
                let sn = self.schedule_solve_.sn_per_task[task][k] as usize;
                let mut child = head[sn];
                while child != -1 {
                    let child_task = *task_numbering.entry(sets.get_set(child)).or_insert(0);
                    if child_task as usize != task {
                        debug_assert!((child_task as usize) < task);
                        debug_assert!(self.schedule_solve_.task_parent[child_task as usize] == -1);
                        self.schedule_solve_.task_parent[child_task as usize] = task as Int;
                    }
                    child = next[child as usize];
                }
            }
        }

        self.schedule_solve_.valid = true;

        // verify that task elimination tree has topological ordering
        for task in 0..tc {
            let this_parent = self.schedule_solve_.task_parent[task];
            if this_parent != -1 && this_parent <= task as Int {
                self.schedule_solve_.clear();
                if let Some(l) = self.logger_ {
                    l.print_info("Task tree does not have topological ordering\n");
                }
                break;
            }
        }
    }

    /// Perform analyse phase and store the result into the symbolic object S.
    /// After run returns, the Analyse object is not valid.
    pub fn run(&mut self, S: &mut Symbolic) -> Int {
        if !self.ready_ {
            return kRetGeneric;
        }
        if self.n_ == 0 {
            return kRetOk;
        }

        let iperm = self.iperm_.clone();
        self.permute(&iperm);
        self.e_tree();
        self.postorder();

        self.col_count();

        self.fundamental_supernodes();
        self.relax_supernodes();
        self.after_relax_sn();

        self.reorder_children();

        self.sn_pattern();

        self.relative_ind_cols();
        self.relative_ind_clique();

        self.compute_block_start();
        self.compute_critical_path();
        self.compute_stack_size();

        self.compute_tree_schedule_solve();
        self.compute_critical_path_solve();

        // move relevant stuff into S
        S.n_ = self.n_;
        S.sn_ = self.sn_count_;
        S.nz_ = self.nz_factor_;
        S.fillin_ = self.nz_factor_ as f64 / self.nz_ as f64;
        S.artificial_nz_ = self.artificial_nz_;
        S.artificial_ops_ = self.dense_ops_ - self.dense_ops_norelax_;
        S.spops_ = self.sparse_ops_;
        S.critops_ = self.critical_ops_;
        S.largest_front_ = *self.sn_indices_.iter().max().unwrap();
        S.serial_storage_ = self.serial_storage_;
        S.flops_ = self.dense_ops_;
        S.max_stack_size_ = self.max_stack_size_;
        S.tree_depth_ = max_depth_tree(&self.sn_parent_);
        S.ops_solve_ = self.ops_solve_;
        S.critops_solve_ = self.critical_ops_solve_;

        // compute largest supernode
        let snc = self.sn_count_ as usize;
        let mut sn_size: Vec<Int> = self.sn_start_[1..].to_vec();
        for i in (1..snc).rev() {
            sn_size[i] -= sn_size[i - 1];
        }
        S.largest_sn_ = *sn_size.iter().max().unwrap();

        // build statistics about supernodes size
        for &i in &sn_size {
            if i == 1 {
                S.sn_size_1_ += 1;
            }
            if i <= 10 {
                S.sn_size_10_ += 1;
            }
            if i <= 100 {
                S.sn_size_100_ += 1;
            }
        }

        if self.check_overflow() != 0 {
            if let Some(l) = self.logger_ {
                l.printe("Integer overflow in analyse phase\n");
            }
            return kRetIntOverflow;
        }

        // permute signs of pivots
        S.pivot_sign_ = std::mem::take(&mut self.signs_);
        permute_vector(&mut S.pivot_sign_, &self.perm_);

        S.iperm_ = std::mem::take(&mut self.iperm_);
        S.rows_ = std::mem::take(&mut self.rows_sn_);
        S.ptr_ = std::mem::take(&mut self.ptr_sn_);
        S.sn_parent_ = std::mem::take(&mut self.sn_parent_);
        S.sn_start_ = std::mem::take(&mut self.sn_start_);
        S.relind_cols_ = std::mem::take(&mut self.relind_cols_);
        S.relind_clique_ = std::mem::take(&mut self.relind_clique_);
        S.consecutive_sums_ = std::mem::take(&mut self.consecutive_sums_);
        S.clique_block_start_ = std::mem::take(&mut self.clique_block_start_);
        S.schedule_solve_ = std::mem::take(&mut self.schedule_solve_);

        S.empty_ = false;

        kRetOk
    }
}
