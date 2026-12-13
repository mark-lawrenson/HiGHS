//! Port of `mip/HighsCutPool.h` and `mip/HighsCutPool.cpp`.
use crate::ext::pdqsort::pdqsort::{pdqsort_branchless_by, pdqsort_by};
use crate::lp_data::h_const::kHighsInf;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::mip::highs_domain::{HighsDomain, Registrations};
use crate::mip::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::util::highs_int::HighsInt;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicI16, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};

// The LP borrows slices directly from the pool. Domains share a separate
// column index, updated in the same order, without borrowing the LP's rows.
pub(super) struct CutRows {
    pub matrix: HighsDynamicRowMatrix,
    pub rhs: Vec<f64>,
    pub resets: Mutex<Vec<(HighsInt, bool)>>,
}

#[derive(Clone)]
pub(super) enum CutEvent {
    Added { cut: HighsInt, propagate: bool, indices: Arc<[HighsInt]>, values: Arc<[f64]>, rhs: f64 },
    Deleted { cut: HighsInt, propagation_only: bool },
}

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
    pub(super) propagation_domains: Arc<Registrations<CutEvent>>,
    pub(super) rows: Arc<RwLock<CutRows>>,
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
            propagation_domains: Registrations::new(),
            rows: Arc::new(RwLock::new(CutRows {
                matrix: HighsDynamicRowMatrix::new(ncols),
                rhs: Vec::new(),
                resets: Mutex::default(),
            })),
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

    pub fn is_duplicate(&self, hash: u64, norm: f64, Rindex: &[HighsInt], Rvalue: &[f64], _rhs: f64) -> bool {
        let Some(range) = self.hash_to_cut_map.get(&hash) else {
            return false;
        };
        let arvalue = self.matrix_.get_ar_value();
        let arindex = self.matrix_.get_ar_index();
        let rlen = Rindex.len();
        for &rowindex in range {
            let start = self.matrix_.get_row_start(rowindex) as usize;
            let end = self.matrix_.get_row_end(rowindex) as usize;
            if end - start != rlen {
                continue;
            }
            if Rindex == &arindex[start..end] {
                let mut dotprod = 0.0;
                for i in 0..rlen {
                    dotprod += Rvalue[i] * arvalue[start + i];
                }
                let parallelism = dotprod * self.rownormalization_[rowindex as usize] * norm;
                if parallelism >= 1.0 - 1e-6 {
                    return true;
                }
            }
        }
        false
    }

    // Propagation only borrows the pool. Apply serial requests before the
    // next operation on ages, including selection of rows to unlink. Parallel
    // requests still reach the original atomic flags for worker sync.
    fn apply_age_resets(&mut self) {
        let resets = std::mem::take(&mut *self.rows.read().unwrap().resets.lock().unwrap());
        for (cut, thread_safe) in resets {
            self.reset_age(cut, thread_safe);
        }
    }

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
        let (i1, v1) = self.get_cut(row1);
        let (i2, v2) = self.get_cut(row2);
        sparse_dot(i1, v1, i2, v2) * self.rownormalization_[row1 as usize] * self.rownormalization_[row2 as usize]
    }

    /// `getParallelism(row1, row2, pool2)`.
    pub fn get_parallelism_pool(&self, row1: HighsInt, row2: HighsInt, pool2: &HighsCutPool) -> f64 {
        let (i1, v1) = self.get_cut(row1);
        let (i2, v2) = pool2.get_cut(row2);
        sparse_dot(i1, v1, i2, v2) * self.rownormalization_[row1 as usize] * pool2.rownormalization_[row2 as usize]
    }

    pub fn perform_aging(&mut self) {
        self.apply_age_resets();
        let cut_index_end = self.matrix_.get_num_rows();

        let mut agelim = self.agelim_;
        let mut num_available_cuts = self.get_num_available_cuts();
        while agelim > 5 && num_available_cuts > self.softlimit_ {
            num_available_cuts -= self.age_distribution[agelim as usize];
            agelim -= 1;
        }

        for i in 0..cut_index_end {
            let iu = i as usize;
            let num_lps = self.num_lps_[iu].load(Ordering::Relaxed);
            // Catch buffered changes (should only occur in parallel case)
            if num_lps > 0 && self.ages_[iu] >= 0 {
                // Cut has been added to the LP, but age changes haven't been made
                self.age_distribution[self.ages_[iu] as usize] -= 1;
                if self.matrix_.columns_linked(i) {
                    self.prop_rows.remove(&(self.ages_[iu] as HighsInt, i));
                    self.prop_rows.insert((-1, i));
                }
                self.ages_[iu] = -1;
                self.num_lp_cuts += 1;
                self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
            } else if num_lps == 0 && self.ages_[iu] == -1 && self.rhs_[iu] != kHighsInf {
                // Cut was removed from the LP, but age changes haven't been made
                if self.matrix_.columns_linked(i) {
                    self.prop_rows.remove(&(self.ages_[iu] as HighsInt, i));
                    self.prop_rows.insert((1, i));
                }
                self.ages_[iu] = 1;
                self.num_lp_cuts -= 1;
                self.age_distribution[1] += 1;
                self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
                continue;
            } else if self.age_reset_while_locked_[iu].load(Ordering::Relaxed) == 1 {
                self.reset_age(i, false);
            }
            self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
            if self.ages_[iu] < 0 {
                continue;
            }

            let is_propagated = self.matrix_.columns_linked(i);
            if is_propagated {
                self.prop_rows.remove(&(self.ages_[iu] as HighsInt, i));
            }
            self.age_distribution[self.ages_[iu] as usize] -= 1;
            self.ages_[iu] += 1;

            if self.ages_[iu] as HighsInt > agelim {
                self.notify_cut_deleted(i, false);
                if is_propagated {
                    self.num_prop_rows -= 1;
                    self.num_prop_nzs -= self.get_row_length(i);
                }
                self.matrix_.remove_row(i);
                self.ages_[iu] = -1;
                self.rhs_[iu] = kHighsInf;
                self.has_synced_[iu] = 0;
            } else {
                if is_propagated {
                    self.prop_rows.insert((self.ages_[iu] as HighsInt, i));
                }
                self.age_distribution[self.ages_[iu] as usize] += 1;
            }
        }

        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
    }

    /// `lpCutRemoved(cut, thread_safe = false)`.
    pub fn lp_cut_removed(&mut self, cut: HighsInt, thread_safe: bool) {
        let c = cut as usize;
        let n = self.num_lps_[c].fetch_add(-1, Ordering::Relaxed);
        if thread_safe || n > 1 {
            return;
        }
        self.apply_age_resets();
        if self.matrix_.columns_linked(cut) {
            self.prop_rows.remove(&(self.ages_[c] as HighsInt, cut));
            self.prop_rows.insert((1, cut));
        }
        self.ages_[c] = 1;
        self.num_lp_cuts -= 1;
        self.age_distribution[1] += 1;
    }

    pub fn set_age_limit(&mut self, agelim: HighsInt) {
        self.apply_age_resets();
        self.agelim_ = agelim;
        self.age_distribution.resize(self.agelim_.max(1) as usize + 1, 0);
    }

    pub fn increase_num_lps(&self, cut: HighsInt, n: HighsInt) {
        debug_assert!(self.num_lps_[cut as usize].load(Ordering::Relaxed) >= 1);
        self.num_lps_[cut as usize].fetch_add(n as i16, Ordering::Relaxed);
    }

    /// The global pass also checks cuts selected by this worker's first pass.
    pub fn separate(
        &mut self,
        sol: &[f64],
        domprop: &HighsDomain,
        cutset: &mut HighsCutSet,
        feastol: f64,
        worker_pool: Option<&HighsCutPool>,
        thread_safe: bool,
    ) {
        if !thread_safe {
            self.apply_age_resets();
        }
        let nrows = self.matrix_.get_num_rows();

        let mut efficacious_cuts: Vec<(f64, HighsInt)> = Vec::new();

        let mut agelim = self.agelim_;
        let mut num_cuts = self.get_num_cuts() - self.num_lp_cuts;
        while agelim > 1 && num_cuts > self.softlimit_ {
            num_cuts -= self.age_distribution[agelim as usize];
            agelim -= 1;
        }

        for i in 0..nrows {
            let iu = i as usize;
            // cuts with an age of -1 are already in the LP and are therefore skipped
            if self.ages_[iu] < 0 {
                continue;
            }

            let start = self.matrix_.get_row_start(i) as usize;
            let end = self.matrix_.get_row_end(i) as usize;

            let mut viol = -self.rhs_[iu];
            {
                let arindex = self.matrix_.get_ar_index();
                let arvalue = self.matrix_.get_ar_value();
                for j in start..end {
                    viol += arvalue[j] * sol[arindex[j] as usize];
                }
            }

            // if the cut is not violated more than feasibility tolerance
            // we skip it and increase its age, otherwise we reset its age
            let is_propagated = self.matrix_.columns_linked(i);
            if !thread_safe {
                self.age_distribution[self.ages_[iu] as usize] -= 1;
                if is_propagated {
                    self.prop_rows.remove(&(self.ages_[iu] as HighsInt, i));
                }
            }
            if viol <= feastol {
                if thread_safe {
                    continue;
                }
                self.ages_[iu] += 1;
                if self.ages_[iu] as HighsInt >= agelim {
                    let h = {
                        let arindex = self.matrix_.get_ar_index();
                        let arvalue = self.matrix_.get_ar_value();
                        compute_cut_hash(&arindex[start..end], &arvalue[start..end], self.maxabscoef_[iu])
                    };

                    self.notify_cut_deleted(i, false);

                    if is_propagated {
                        self.num_prop_rows -= 1;
                        self.num_prop_nzs -= self.get_row_length(i);
                    }

                    self.matrix_.remove_row(i);
                    self.ages_[iu] = -1;
                    self.rhs_[iu] = kHighsInf;
                    self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
                    self.has_synced_[iu] = 0;
                    if let Some(v) = self.hash_to_cut_map.get_mut(&h) {
                        if let Some(p) = v.iter().position(|&r| r == i) {
                            v.remove(p);
                        }
                        if v.is_empty() {
                            self.hash_to_cut_map.remove(&h);
                        }
                    }
                } else {
                    if is_propagated {
                        self.prop_rows.insert((self.ages_[iu] as HighsInt, i));
                    }
                    self.age_distribution[self.ages_[iu] as usize] += 1;
                }
                continue;
            }

            // compute the norm only for those entries that do not sit at their
            // minimal activity in the current solution
            let mut rownorm = HighsCDouble::from(0.0);
            let mut num_active_nzs: HighsInt = 0;
            {
                let arindex = self.matrix_.get_ar_index();
                let arvalue = self.matrix_.get_ar_value();
                for j in start..end {
                    let col = arindex[j] as usize;
                    let solval = sol[col];
                    if arvalue[j] > 0.0 {
                        if solval > domprop.col_lower_[col] + feastol {
                            rownorm += arvalue[j] * arvalue[j];
                            num_active_nzs += 1;
                        }
                    } else if solval < domprop.col_upper_[col] - feastol {
                        rownorm += arvalue[j] * arvalue[j];
                        num_active_nzs += 1;
                    }
                }
            }

            if !thread_safe {
                self.ages_[iu] = 0;
                self.age_distribution[0] += 1;
                if is_propagated {
                    self.prop_rows.insert((0, i));
                }
            }
            let score = viol / (num_active_nzs as f64 * f64::from(rownorm).sqrt());

            efficacious_cuts.push((score, i));
        }
        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
        if efficacious_cuts.is_empty() {
            return;
        }

        let n = efficacious_cuts.len() as u64;
        pdqsort_by(&mut efficacious_cuts, |a, b| {
            if a.0 > b.0 {
                return true;
            }
            if a.0 < b.0 {
                return false;
            }
            let ha: u64 = ((a.1 as u64) << 32).wrapping_add(n);
            let hb: u64 = ((b.1 as u64) << 32).wrapping_add(n);
            (HighsHashHelpers::hash(&ha), a.1) > (HighsHashHelpers::hash(&hb), b.1)
        });

        let mut best_observed_score_copy = self.best_observed_score;
        let mut min_score_factor_copy = self.min_score_factor;
        let (best_observed_score_, min_score_factor_): (&mut f64, &mut f64) = if thread_safe {
            (&mut best_observed_score_copy, &mut min_score_factor_copy)
        } else {
            (&mut self.best_observed_score, &mut self.min_score_factor)
        };
        // std::max(a, b): `a` unless `a < b`
        let b = *best_observed_score_;
        *best_observed_score_ = if efficacious_cuts[0].0 < b { b } else { efficacious_cuts[0].0 };
        let min_score = *min_score_factor_ * *best_observed_score_;

        // std::upper_bound with `mscore > c.first`: the first c with c.first < minScore
        let mut numefficacious = efficacious_cuts.partition_point(|c| !(min_score > c.0)) as HighsInt;

        let lower_threshold = (efficacious_cuts.len() / 20) as HighsInt;
        let upper_threshold = efficacious_cuts.len() as HighsInt - 1;

        if numefficacious <= lower_threshold {
            numefficacious = (efficacious_cuts.len() / 2).max(1) as HighsInt;
            *min_score_factor_ = efficacious_cuts[numefficacious as usize - 1].0 / *best_observed_score_;
        } else if numefficacious > upper_threshold {
            *min_score_factor_ = efficacious_cuts[upper_threshold as usize].0 / *best_observed_score_;
        }

        efficacious_cuts.truncate(numefficacious as usize);

        let orignumcuts = cutset.num_cuts();
        let origselectednnz = cutset.ar_index_.len() as HighsInt;
        let mut selectednnz = origselectednnz;

        for p in &efficacious_cuts {
            let mut discard = false;
            let maxpar = 0.1;
            for i in 0..cutset.cutindices.len() {
                if cutset.cutpools[i] == self.index_ {
                    if self.get_parallelism(cutset.cutindices[i], p.1) > maxpar {
                        discard = true;
                        break;
                    }
                } else {
                    let pool = worker_pool.expect("worker cuts precede global cuts");
                    debug_assert_eq!(cutset.cutpools[i], pool.index_);
                    if self.get_parallelism_pool(p.1, cutset.cutindices[i], pool) > maxpar {
                        discard = true;
                        break;
                    }
                }
            }

            if discard {
                continue;
            }

            let pu = p.1 as usize;
            self.num_lps_[pu].fetch_add(1, Ordering::Relaxed);
            if !thread_safe {
                self.age_distribution[self.ages_[pu] as usize] -= 1;
                self.num_lp_cuts += 1;
                if self.matrix_.columns_linked(p.1) {
                    self.prop_rows.remove(&(self.ages_[pu] as HighsInt, p.1));
                    self.prop_rows.insert((-1, p.1));
                }
                self.ages_[pu] = -1;
            }
            cutset.cutindices.push(p.1);
            cutset.cutpools.push(self.index_);
            selectednnz += self.get_row_length(p.1);
        }

        cutset.resize(selectednnz);

        let arindex = self.matrix_.get_ar_index();
        let arvalue = self.matrix_.get_ar_value();
        let mut offset = origselectednnz as usize;
        for i in orignumcuts..cutset.num_cuts() {
            let iu = i as usize;
            cutset.ar_start_[iu] = offset as HighsInt;
            let cut = cutset.cutindices[iu];
            let start = self.matrix_.get_row_start(cut) as usize;
            let end = self.matrix_.get_row_end(cut) as usize;
            cutset.upper_[iu] = self.rhs_[cut as usize];
            for j in start..end {
                cutset.ar_value_[offset] = arvalue[j];
                cutset.ar_index_[offset] = arindex[j];
                offset += 1;
            }
        }

        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
        let nc = cutset.num_cuts() as usize;
        cutset.ar_start_[nc] = offset as HighsInt;
    }

    pub fn separate_lp_cuts_after_restart(&mut self, cutset: &mut HighsCutSet) {
        self.apply_age_resets();
        // should only be called after a restart with a fresh row matrix right now
        debug_assert!(self.matrix_.get_num_del_rows() == 0);
        let numcuts = self.matrix_.get_num_rows() as usize;

        cutset.cutindices.resize(numcuts, 0);
        cutset.cutpools.resize(numcuts, self.index_);
        for (k, c) in cutset.cutindices.iter_mut().enumerate() {
            *c = k as HighsInt;
        }
        cutset.resize(self.matrix_.nonzero_capacity() as HighsInt);

        let mut offset = 0usize;
        for i in 0..cutset.num_cuts() {
            let iu = i as usize;
            self.age_distribution[self.ages_[iu] as usize] -= 1;
            self.num_lp_cuts += 1;
            if self.matrix_.columns_linked(i) {
                self.prop_rows.remove(&(self.ages_[iu] as HighsInt, i));
                self.prop_rows.insert((-1, i));
            }
            self.num_lps_[iu].store(1, Ordering::Relaxed);
            self.ages_[iu] = -1;
            cutset.ar_start_[iu] = offset as HighsInt;
            let cut = cutset.cutindices[iu];
            let start = self.matrix_.get_row_start(cut) as usize;
            let end = self.matrix_.get_row_end(cut) as usize;
            cutset.upper_[iu] = self.rhs_[cut as usize];
            let arindex = self.matrix_.get_ar_index();
            let arvalue = self.matrix_.get_ar_value();
            for j in start..end {
                cutset.ar_value_[offset] = arvalue[j];
                cutset.ar_index_[offset] = arindex[j];
                offset += 1;
            }
        }

        let nc = cutset.num_cuts() as usize;
        cutset.ar_start_[nc] = offset as HighsInt;
        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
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
    /// `Rindex` and `Rvalue` hold `Rlen` entries; they come back sorted by index.
    pub fn add_cut(
        &mut self,
        mipsolver: &HighsMipSolver,
        Rindex: &mut [HighsInt],
        Rvalue: &mut [f64],
        rhs: f64,
        integral: bool,
        mut propagate: bool,
        extractCliques: bool,
        isConflict: bool,
    ) -> HighsInt {
        self.apply_age_resets();
        let mipdata = mipsolver.mipdata();
        mipdata.debug_solution.check_cut(Rindex, Rvalue, rhs);

        let rlen = Rindex.len();
        self.sort_buffer.resize(rlen, (0, 0.0));

        // compute 1/||a|| for the cut as it is only computed once
        let mut norm = 0.0;
        let mut maxabscoef = 0.0f64;
        for i in 0..rlen {
            norm += Rvalue[i] * Rvalue[i];
            // std::max(maxabscoef, |v|)
            if maxabscoef < Rvalue[i].abs() {
                maxabscoef = Rvalue[i].abs();
            }
            self.sort_buffer[i] = (Rindex[i], Rvalue[i]);
        }
        pdqsort_branchless_by(&mut self.sort_buffer, |a, b| a.0 < b.0);
        for i in 0..rlen {
            Rindex[i] = self.sort_buffer[i].0;
            Rvalue[i] = self.sort_buffer[i].1;
        }
        let h = compute_cut_hash(Rindex, Rvalue, maxabscoef);
        let normalization = 1.0 / norm.sqrt();

        let global = mipdata.get_cut_pool();
        let is_global = Arc::ptr_eq(&self.propagation_domains, &global.propagation_domains);
        if !is_global && global.is_duplicate(h, normalization, Rindex, Rvalue, rhs) {
            return -1;
        }
        if self.is_duplicate(h, normalization, Rindex, Rvalue, rhs) {
            return -1;
        }

        if propagate {
            let new_prop_nzs = self.num_prop_nzs + rlen as HighsInt;
            let avg_model_nzs = mipsolver.num_nonzero() as f64 / mipsolver.num_row() as f64;
            let new_avg_prop_nzs = new_prop_nzs as f64 / (self.num_prop_rows + 1) as f64;
            const ALPHA: f64 = 2.0;
            let lim = {
                let a = ALPHA * avg_model_nzs;
                if a < self.min_density_lim { self.min_density_lim } else { a }
            };
            if isConflict {
                // for conflicts we allow an increased average propagation density
                if new_avg_prop_nzs > lim {
                    propagate = false;
                } else {
                    self.num_prop_rows += 1;
                    self.num_prop_nzs = new_prop_nzs;
                }
            } else {
                // for cuts we do not want to accept any dense cuts and don't use
                // the average but its actual length
                if rlen as f64 >= lim {
                    propagate = false;
                } else {
                    self.num_prop_rows += 1;
                    self.num_prop_nzs = new_prop_nzs;
                }
            }
        }

        // if we have more than twice the number of nonzeros of the model in use
        // for propagation we stop propagating the rows with the highest age
        let mut prop_row_excess_nzs = self.num_prop_nzs - 2 * mipsolver.num_nonzero();
        if prop_row_excess_nzs > 0 {
            let mut removed: Vec<(HighsInt, HighsInt)> = Vec::new();
            for &e in self.prop_rows.iter().rev() {
                if prop_row_excess_nzs <= 0 {
                    break;
                }
                let len = self.get_row_length(e.1);
                prop_row_excess_nzs -= len;
                self.num_prop_nzs -= len;
                self.num_prop_rows -= 1;
                removed.push(e);
            }
            for &(_, row) in &removed {
                self.matrix_.unlink_columns(row);
                self.notify_cut_deleted(row, true);
            }
            for e in &removed {
                self.prop_rows.remove(e);
            }
        }

        // if no such cut exists we append the new cut
        let rowindex = self.matrix_.add_row(Rindex, Rvalue, rlen as HighsInt, propagate);
        self.hash_to_cut_map.entry(h).or_default().push(rowindex);

        let ru = rowindex as usize;
        if ru == self.rhs_.len() {
            let n = ru + 1;
            self.rhs_.resize(n, 0.0);
            self.ages_.resize(n, 0);
            self.num_lps_.resize_with(n, Default::default);
            self.age_reset_while_locked_.resize_with(n, Default::default);
            self.has_synced_.resize(n, 0);
            self.rownormalization_.resize(n, 0.0);
            self.maxabscoef_.resize(n, 0.0);
            self.rowintegral.resize(n, 0);
        }

        // set the right hand side and reset the age
        self.rhs_[ru] = rhs;
        self.ages_[ru] = (self.agelim_ - 5).max(0) as i16;
        self.age_distribution[self.ages_[ru] as usize] += 1;
        self.rowintegral[ru] = integral as u8;
        self.num_lps_[ru].store(0, Ordering::Relaxed);
        self.age_reset_while_locked_[ru].store(0, Ordering::Relaxed);
        self.has_synced_[ru] = 0;
        if propagate {
            self.prop_rows.insert((self.ages_[ru] as HighsInt, rowindex));
        }
        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);

        self.rownormalization_[ru] = normalization;
        self.maxabscoef_[ru] = maxabscoef;

        {
            let mut rows = self.rows.write().unwrap();
            let index = rows.matrix.add_row(Rindex, Rvalue, rlen as HighsInt, propagate);
            assert_eq!(index, rowindex);
            rows.rhs.resize(self.rhs_.len(), 0.0);
            rows.rhs[ru] = rhs;
        }
        self.propagation_domains.notify(CutEvent::Added {
            cut: rowindex,
            propagate,
            indices: Arc::from(&*Rindex),
            values: Arc::from(&*Rvalue),
            rhs,
        });

        if extractCliques && is_global && rlen <= 100 {
            // if this is the global cutpool extract cliques from the cut
            // SAFETY: the clique table is a separate field of `mipdata_`.
            let md = mipsolver.mipdata_ptr();
            unsafe { (*md).cliquetable.extract_cliques_from_cut(mipsolver, Rindex, Rvalue, rhs) };
        }

        rowindex
    }

    pub fn get_row_length(&self, row: HighsInt) -> HighsInt {
        self.matrix_.get_row_end(row) - self.matrix_.get_row_start(row)
    }

    /// `getCut(cut, cutlen, cutinds, cutvals)`: the indices and values.
    pub fn get_cut(&self, cut: HighsInt) -> (&[HighsInt], &[f64]) {
        self.matrix_.cut_slice(cut)
    }
}

impl HighsDynamicRowMatrix {
    pub(super) fn cut_slice(&self, cut: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.get_row_start(cut);
        let end = self.get_row_end(cut);
        // Conflict analysis can revisit an expired cut. Its (-1, -1) range
        // has length zero in C++, but -1 is not a valid slice offset.
        if (start, end) == (-1, -1) {
            return (&[], &[]);
        }
        let range = start as usize..end as usize;
        (&self.get_ar_index()[range.clone()], &self.get_ar_value()[range])
    }
}

impl HighsCutPool {
    pub fn sync_cut_pool(&mut self, mipsolver: &HighsMipSolver, syncpool: &mut HighsCutPool) {
        self.apply_age_resets();
        let cut_index_end = self.matrix_.get_num_rows();
        let mut idxs: Vec<HighsInt> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();

        for i in 0..cut_index_end {
            let iu = i as usize;
            // Only sync cuts in the LP that are not already synced
            if (self.num_lps_[iu].load(Ordering::Relaxed) > 0 || self.age_reset_while_locked_[iu].load(Ordering::Relaxed) == 1)
                && self.has_synced_[iu] == 0
            {
                let (rindex, rvalue) = self.get_cut(i);
                idxs.clear();
                idxs.extend_from_slice(rindex);
                vals.clear();
                vals.extend_from_slice(rvalue);
                syncpool.add_cut(mipsolver, &mut idxs, &mut vals, self.rhs_[iu], self.rowintegral[iu] != 0, true, true, false);
                self.has_synced_[iu] = 1;
            }
        }

        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
    }

    /// Tells every propagation domain that `cut` is deleted.
    fn notify_cut_deleted(&self, cut: HighsInt, deleted_only_for_propagation: bool) {
        let mut rows = self.rows.write().unwrap();
        if deleted_only_for_propagation {
            rows.matrix.unlink_columns(cut);
        } else {
            rows.matrix.remove_row(cut);
            rows.rhs[cut as usize] = kHighsInf;
        }
        self.propagation_domains.notify(CutEvent::Deleted { cut, propagation_only: deleted_only_for_propagation });
    }
}

fn compute_cut_hash(Rindex: &[HighsInt], Rvalue: &[f64], maxabscoef: f64) -> u64 {
    let scale = 1.0 / maxabscoef;
    let value_hash_codes: Vec<u32> = Rvalue.iter().map(|&v| HighsHashHelpers::double_hash_code(scale * v)).collect();
    HighsHashHelpers::vector_hash(Rindex) ^ (HighsHashHelpers::vector_hash(&value_hash_codes[..]) >> 32)
}

/// The dot product of two rows sorted by column.
fn sparse_dot(ind1: &[HighsInt], val1: &[f64], ind2: &[HighsInt], val2: &[f64]) -> f64 {
    let (mut i1, mut i2) = (0usize, 0usize);
    let mut dotprod = 0.0;
    while i1 != ind1.len() && i2 != ind2.len() {
        let col1 = ind1[i1];
        let col2 = ind2[i2];
        if col1 < col2 {
            i1 += 1;
        } else if col2 < col1 {
            i2 += 1;
        } else {
            dotprod += val1[i1] * val2[i2];
            i1 += 1;
            i2 += 1;
        }
    }
    dotprod
}
