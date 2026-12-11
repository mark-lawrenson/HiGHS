//! Port of `mip/HighsCutPool.h` and `mip/HighsCutPool.cpp`.
use crate::lp_data::h_const::kHighsInf;
use crate::mip::highs_domain::{CutpoolPropagation, HighsDomain};
use crate::mip::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::util::highs_int::HighsInt;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicI16, AtomicU8, Ordering};

#[derive(Clone, Debug, Default)]
pub struct HighsCutSet {
    pub cutindices: Vec<HighsInt>,
    pub cutpools: Vec<HighsInt>,
    pub ar_start_: Vec<HighsInt>,
    pub ar_index_: Vec<HighsInt>,
    pub ar_value_: Vec<f64>,
    /// Currently only ever contains -kHighsInf
    pub lower_: Vec<f64>,
    pub upper_: Vec<f64>,
}

impl HighsCutSet {
    pub fn num_cuts(&self) -> HighsInt {
        self.cutindices.len() as HighsInt
    }

    pub fn resize(&mut self, nnz: HighsInt) {
        let ncuts = self.num_cuts() as usize;
        self.lower_.resize(ncuts, -kHighsInf);
        self.upper_.resize(ncuts, 0.0);
        self.ar_start_.resize(ncuts + 1, 0);
        self.ar_index_.resize(nnz as usize, 0);
        self.ar_value_.resize(nnz as usize, 0.0);
    }

    pub fn clear(&mut self) {
        self.cutindices.clear();
        self.cutpools.clear();
        self.upper_.clear();
        self.ar_start_.clear();
        self.ar_index_.clear();
        self.ar_value_.clear();
    }

    pub fn empty(&self) -> bool {
        self.cutindices.is_empty()
    }
}

pub struct HighsCutPool {
    pub matrix_: HighsDynamicRowMatrix,
    pub rhs_: Vec<f64>,
    pub ages_: Vec<i16>,
    /// `std::deque<std::atomic<int16_t>>`
    pub num_lps_: Vec<AtomicI16>,
    /// Was the cut propagated?
    pub age_reset_while_locked_: Vec<AtomicU8>,
    /// Has the cut been globally synced?
    pub has_synced_: Vec<u8>,
    pub rownormalization_: Vec<f64>,
    pub maxabscoef_: Vec<f64>,
    pub rowintegral: Vec<u8>,
    /// `std::unordered_multimap<uint64_t, HighsInt>`. Only looked up by key
    /// (`equal_range`) and erased by (key, cut), so its iteration order never
    /// reaches the result; each key keeps its cuts in insertion order.
    pub hash_to_cut_map: HashMap<u64, Vec<HighsInt>>,
    // SAFETY: each points at a boxed propagation object of a domain, which
    // unregisters itself here when dropped.
    pub propagation_domains: Vec<*mut CutpoolPropagation>,
    pub prop_rows: BTreeSet<(HighsInt, HighsInt)>,

    pub best_observed_score: f64,
    pub min_score_factor: f64,
    pub min_density_lim: f64,

    pub agelim_: HighsInt,
    pub softlimit_: HighsInt,
    pub num_lp_cuts: HighsInt,
    pub num_prop_nzs: HighsInt,
    pub num_prop_rows: HighsInt,
    pub age_distribution: Vec<HighsInt>,
    pub sort_buffer: Vec<(HighsInt, f64)>,

    pub index_: HighsInt,
}

impl HighsCutPool {
    pub fn new(ncols: HighsInt, agelim: HighsInt, softlimit: HighsInt, index: HighsInt) -> Self {
        HighsCutPool {
            matrix_: HighsDynamicRowMatrix::new(ncols),
            rhs_: Vec::new(),
            ages_: Vec::new(),
            num_lps_: Vec::new(),
            age_reset_while_locked_: Vec::new(),
            has_synced_: Vec::new(),
            rownormalization_: Vec::new(),
            maxabscoef_: Vec::new(),
            rowintegral: Vec::new(),
            hash_to_cut_map: HashMap::new(),
            propagation_domains: Vec::new(),
            prop_rows: BTreeSet::new(),
            best_observed_score: 0.0,
            min_score_factor: 0.9,
            min_density_lim: 0.1 * ncols as f64,
            agelim_: agelim,
            softlimit_: softlimit,
            num_lp_cuts: 0,
            num_prop_nzs: 0,
            num_prop_rows: 0,
            age_distribution: vec![0; agelim.max(1) as usize + 1],
            sort_buffer: Vec::new(),
            index_: index,
        }
    }

    pub fn get_matrix(&self) -> &HighsDynamicRowMatrix {
        &self.matrix_
    }

    pub fn get_rhs(&self) -> &Vec<f64> {
        &self.rhs_
    }

    pub fn is_duplicate(&mut self, hash: u64, norm: f64, Rindex: &[HighsInt], Rvalue: &[f64], rhs: f64) -> bool {
        todo!("HighsCutPool::isDuplicate")
    }

    /// `resetAge(cut, thread_safe = false)`.
    pub fn reset_age(&mut self, cut: HighsInt, thread_safe: bool) {
        let c = cut as usize;
        if self.ages_[c] > 0 {
            if thread_safe {
                self.age_reset_while_locked_[c].store(1, Ordering::Relaxed);
                return;
            }
            if self.matrix_.columns_linked(cut) {
                self.prop_rows.remove(&(self.ages_[c] as HighsInt, cut));
                self.prop_rows.insert((0, cut));
            }
            self.age_distribution[self.ages_[c] as usize] -= 1;
            self.age_distribution[0] += 1;
            self.ages_[c] = 0;
            self.age_reset_while_locked_[c].store(0, Ordering::Relaxed);
        }
    }

    /// `getParallelism(row1, row2)`.
    pub fn get_parallelism(&self, row1: HighsInt, row2: HighsInt) -> f64 {
        todo!("HighsCutPool::getParallelism")
    }

    /// `getParallelism(row1, row2, pool2)`.
    pub fn get_parallelism_pool(&self, row1: HighsInt, row2: HighsInt, pool2: &HighsCutPool) -> f64 {
        todo!("HighsCutPool::getParallelism")
    }

    pub fn perform_aging(&mut self) {
        todo!("HighsCutPool::performAging")
    }

    /// `lpCutRemoved(cut, thread_safe = false)`.
    pub fn lp_cut_removed(&mut self, cut: HighsInt, thread_safe: bool) {
        todo!("HighsCutPool::lpCutRemoved")
    }

    pub fn add_propagation_domain(&mut self, domain: *mut CutpoolPropagation) {
        self.propagation_domains.push(domain);
    }

    pub fn remove_propagation_domain(&mut self, domain: *mut CutpoolPropagation) {
        let mut k = self.propagation_domains.len() as HighsInt - 1;
        while k >= 0 {
            if self.propagation_domains[k as usize] == domain {
                self.propagation_domains.remove(k as usize);
                return;
            }
            k -= 1;
        }
    }

    pub fn set_age_limit(&mut self, agelim: HighsInt) {
        self.agelim_ = agelim;
        self.age_distribution.resize(self.agelim_.max(1) as usize + 1, 0);
    }

    pub fn increase_num_lps(&self, cut: HighsInt, n: HighsInt) {
        debug_assert!(self.num_lps_[cut as usize].load(Ordering::Relaxed) >= 1);
        self.num_lps_[cut as usize].fetch_add(n as i16, Ordering::Relaxed);
    }

    /// `separate(sol, domprop, cutset, feastol, cutpools, thread_safe = false)`.
    pub fn separate(
        &mut self,
        sol: &[f64],
        domprop: &HighsDomain,
        cutset: &mut HighsCutSet,
        feastol: f64,
        cutpools: &[Box<HighsCutPool>],
        thread_safe: bool,
    ) {
        todo!("HighsCutPool::separate")
    }

    pub fn separate_lp_cuts_after_restart(&mut self, cutset: &mut HighsCutSet) {
        todo!("HighsCutPool::separateLpCutsAfterRestart")
    }

    pub fn cut_is_integral(&self, cut: HighsInt) -> bool {
        self.rowintegral[cut as usize] != 0
    }

    pub fn get_num_cuts(&self) -> HighsInt {
        self.matrix_.get_num_rows() - self.matrix_.get_num_del_rows()
    }

    pub fn get_num_available_cuts(&self) -> HighsInt {
        self.get_num_cuts() - self.num_lp_cuts
    }

    pub fn get_max_abs_cut_coef(&self, cut: HighsInt) -> f64 {
        self.maxabscoef_[cut as usize]
    }

    pub fn get_row_normalization(&self, cut: HighsInt) -> f64 {
        self.rownormalization_[cut as usize]
    }

    /// `addCut(mipsolver, Rindex, Rvalue, Rlen, rhs, integral = false,
    /// propagate = true, extractCliques = true, isConflict = false)`.
    /// `Rindex` and `Rvalue` hold `Rlen` entries; the C++ may reorder them.
    pub fn add_cut(
        &mut self,
        mipsolver: &HighsMipSolver,
        Rindex: &mut [HighsInt],
        Rvalue: &mut [f64],
        rhs: f64,
        integral: bool,
        propagate: bool,
        extractCliques: bool,
        isConflict: bool,
    ) -> HighsInt {
        todo!("HighsCutPool::addCut")
    }

    pub fn get_row_length(&self, row: HighsInt) -> HighsInt {
        self.matrix_.get_row_end(row) - self.matrix_.get_row_start(row)
    }

    /// `getCut(cut, cutlen, cutinds, cutvals)`: the indices and values.
    pub fn get_cut(&self, cut: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.matrix_.get_row_start(cut) as usize;
        let end = self.matrix_.get_row_end(cut) as usize;
        (&self.matrix_.get_ar_index()[start..end], &self.matrix_.get_ar_value()[start..end])
    }

    pub fn sync_cut_pool(&mut self, mipsolver: &HighsMipSolver, syncpool: &mut HighsCutPool) {
        todo!("HighsCutPool::syncCutPool")
    }
}
