//! Port of `highs/simplex/HEkkDualRow.cpp`, `highs/simplex/HEkkDualRow.h`.
//!
//! The C++ keeps pointers into the HEkk's arrays (workMove, workDual,
//! workRange, ...); here they are read through the HEkk each time. The
//! heap-sort CHUZC (`use_heap_sort`) is off in the C++ and not ported;
//! nor is quadChooseFinalWorkGroupQuad, which nothing calls.
use std::collections::BTreeSet;

use crate::lp_data::h_const::*;
use crate::simplex::h_ekk::{f64_max, f64_min, HEkk};
use crate::simplex::h_simplex_debug::{debug_dual_chuzc_fail_quad0, debug_dual_chuzc_fail_quad1};
use crate::simplex::highs_simplex_analysis::HighsSimplexAnalysis;
use crate::simplex::simplex_timer::*;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::highs_is_infinity;
use crate::ext::pdqsort::pdqsort::pdqsort;

pub const kInitialTotalChange: f64 = 1e-12;
pub const kInitialRemainTheta: f64 = 1e100;
pub const kMaxSelectTheta: f64 = 1e18;

pub struct HEkkDualRow {
    // SAFETY: the HEkk outlives the HEkkDual that owns this row.
    pub ekk_instance_: *mut HEkk,
    pub work_size: HighsInt,
    pub free_list: BTreeSet<HighsInt>,
    pub pack_count: HighsInt,
    pub pack_index: Vec<HighsInt>,
    pub pack_value: Vec<f64>,
    pub computed_edge_weight: f64,
    pub work_delta: f64,
    pub work_alpha: f64,
    pub work_theta: f64,
    pub work_pivot: HighsInt,
    pub work_count: HighsInt,
    pub work_data: Vec<(HighsInt, f64)>,
    pub work_group: Vec<HighsInt>,
    pub analysis: *mut HighsSimplexAnalysis,
}

impl HEkkDualRow {
    pub fn new(simplex: *mut HEkk) -> Self {
        HEkkDualRow {
            ekk_instance_: simplex,
            work_size: -1,
            free_list: BTreeSet::new(),
            pack_count: 0,
            pack_index: Vec::new(),
            pack_value: Vec::new(),
            computed_edge_weight: 0.0,
            work_delta: 0.0,
            work_alpha: 0.0,
            work_theta: 0.0,
            work_pivot: 0,
            work_count: 0,
            work_data: Vec::new(),
            work_group: Vec::new(),
            analysis: std::ptr::null_mut(),
        }
    }

    #[allow(clippy::mut_from_ref)]
    fn ekk<'a>(&self) -> &'a mut HEkk {
        // SAFETY: see ekk_instance_.
        unsafe { &mut *self.ekk_instance_ }
    }

    #[allow(clippy::mut_from_ref)]
    fn analysis<'a>(&self) -> &'a mut HighsSimplexAnalysis {
        // SAFETY: points at the analysis_ of the HEkk (see ekk_instance_).
        unsafe { &mut *self.analysis }
    }

    pub fn setup_slice(&mut self, size: HighsInt) {
        self.work_size = size;
        self.pack_count = 0;
        self.pack_index.resize(size as usize, 0);
        self.pack_value.resize(size as usize, 0.0);
        self.work_count = 0;
        self.work_data.resize(size as usize, (0, 0.0));
        self.analysis = &mut self.ekk().analysis_;
    }

    pub fn setup(&mut self) {
        let ekk = self.ekk();
        let num_tot = ekk.lp_.num_col_ + ekk.lp_.num_row_;
        self.setup_slice(num_tot);
        self.free_list.clear();
    }

    pub fn clear(&mut self) {
        self.pack_count = 0;
        self.work_count = 0;
    }

    pub fn choose_makepack(&mut self, row: &HVector, offset: HighsInt) {
        for i in 0..row.count as usize {
            let index = row.index[i];
            let value = row.array[index as usize];
            self.pack_index[self.pack_count as usize] = index + offset;
            self.pack_value[self.pack_count as usize] = value;
            self.pack_count += 1;
        }
    }

    pub fn choose_possible(&mut self) {
        // SAFETY: all slices read the same HEkk during pricing. Only their
        // own packs change until the task group has joined.
        let ekk = unsafe { &*self.ekk_instance_ };
        let uc = ekk.info_.update_count;
        let ta = if uc < 10 {
            1e-9
        } else if uc < 20 {
            3e-8
        } else {
            1e-6
        };
        let td = ekk.options().dual_feasibility_tolerance;
        let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
        self.work_theta = kHighsInf;
        self.work_count = 0;
        let work_move = &ekk.basis_.nonbasicMove_;
        let work_dual = &ekk.info_.workDual_;
        for i in 0..self.pack_count as usize {
            let i_col = self.pack_index[i];
            let move_ = work_move[i_col as usize] as HighsInt;
            let alpha = self.pack_value[i] * move_out as f64 * move_ as f64;
            if alpha > ta {
                self.work_data[self.work_count as usize] = (i_col, alpha);
                self.work_count += 1;
                let relax = work_dual[i_col as usize] * move_ as f64 + td;
                if self.work_theta * alpha > relax {
                    self.work_theta = relax / alpha;
                }
            }
        }
    }

    pub fn choose_joinpack(&mut self, other_row: &HEkkDualRow) {
        let other_count = other_row.work_count as usize;
        let wc = self.work_count as usize;
        self.work_data[wc..wc + other_count].copy_from_slice(&other_row.work_data[..other_count]);
        self.work_count += other_count as HighsInt;
        self.work_theta = f64_min(self.work_theta, other_row.work_theta);
    }

    pub fn choose_final(&mut self) -> HighsInt {
        let ekk = self.ekk();
        let analysis = self.analysis();
        // 1. Reduce by large step BFRT
        analysis.simplex_timer_start(Chuzc3Clock);
        let mut full_count = self.work_count;
        self.work_count = 0;
        let mut total_change = 0.0;
        let total_delta = self.work_delta.abs();
        let mut select_theta = 10.0 * self.work_theta + 1e-7;
        loop {
            for i in self.work_count as usize..full_count as usize {
                let i_col = self.work_data[i].0 as usize;
                let alpha = self.work_data[i].1;
                let tight = ekk.basis_.nonbasicMove_[i_col] as f64 * ekk.info_.workDual_[i_col];
                if alpha * select_theta >= tight {
                    self.work_data.swap(self.work_count as usize, i);
                    self.work_count += 1;
                    total_change += ekk.info_.workRange_[i_col] * alpha;
                }
            }
            select_theta *= 10.0;
            if total_change >= total_delta || self.work_count == full_count {
                break;
            }
        }
        analysis.simplex_timer_stop(Chuzc3Clock);
        // 2. Choose by small step BFRT: the quadratic sort
        analysis.num_quad_chuzc += 1;
        analysis.sum_quad_chuzc_size += self.work_count as f64;
        analysis.max_quad_chuzc_size = std::cmp::max(self.work_count, analysis.max_quad_chuzc_size);
        analysis.simplex_timer_start(Chuzc4Clock);
        analysis.simplex_timer_start(Chuzc4a0Clock);
        let choose_ok = self.choose_final_work_group_quad();
        analysis.simplex_timer_stop(Chuzc4a0Clock);
        if !choose_ok {
            analysis.simplex_timer_stop(Chuzc4Clock);
            return -1;
        }
        debug_assert!(self.work_group.len() > 1);

        // 3. Choose large alpha
        analysis.simplex_timer_start(Chuzc4bClock);
        let mut break_index: HighsInt = -1;
        let mut break_group: HighsInt = -1;
        self.choose_final_large_alpha(&mut break_index, &mut break_group);
        analysis.simplex_timer_stop(Chuzc4bClock);
        analysis.simplex_timer_start(Chuzc4cClock);
        let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
        debug_assert!(break_index >= 0);
        self.work_pivot = self.work_data[break_index as usize].0;
        let wp = self.work_pivot as usize;
        let work_move_pivot = ekk.basis_.nonbasicMove_[wp] as HighsInt;
        self.work_alpha = self.work_data[break_index as usize].1 * move_out as f64 * work_move_pivot as f64;
        if ekk.info_.workDual_[wp] * work_move_pivot as f64 > 0.0 {
            self.work_theta = ekk.info_.workDual_[wp] / self.work_alpha;
        } else {
            self.work_theta = 0.0;
        }
        analysis.simplex_timer_stop(Chuzc4cClock);

        analysis.simplex_timer_start(Chuzc4dClock);
        // 4. Determine BFRT flip index: flip all
        full_count = break_index;
        let _ = full_count;
        self.work_count = 0;
        for i in 0..self.work_group[break_group as usize] as usize {
            let i_col = self.work_data[i].0;
            let move_ = ekk.basis_.nonbasicMove_[i_col as usize] as f64;
            self.work_data[self.work_count as usize] = (i_col, move_ * ekk.info_.workRange_[i_col as usize]);
            self.work_count += 1;
        }
        if self.work_theta == 0.0 {
            self.work_count = 0;
        }
        analysis.simplex_timer_stop(Chuzc4dClock);

        analysis.simplex_timer_start(Chuzc4eClock);
        pdqsort(&mut self.work_data[..self.work_count as usize]);
        analysis.simplex_timer_stop(Chuzc4eClock);
        analysis.simplex_timer_stop(Chuzc4Clock);
        0
    }

    pub fn choose_final_work_group_quad(&mut self) -> bool {
        let ekk = self.ekk();
        let td = ekk.options().dual_feasibility_tolerance;
        let full_count = self.work_count;
        self.work_count = 0;
        let mut total_change = kInitialTotalChange;
        let mut select_theta = self.work_theta;
        let total_delta = self.work_delta.abs();
        self.work_group.clear();
        self.work_group.push(0);
        let mut prev_work_count = self.work_count;
        let mut prev_remain_theta = kInitialRemainTheta;
        let mut prev_select_theta = select_theta;
        while select_theta < kMaxSelectTheta {
            let mut remain_theta = kInitialRemainTheta;
            for i in self.work_count as usize..full_count as usize {
                let i_col = self.work_data[i].0 as usize;
                let value = self.work_data[i].1;
                let dual = ekk.basis_.nonbasicMove_[i_col] as f64 * ekk.info_.workDual_[i_col];
                if dual <= select_theta * value {
                    self.work_data.swap(self.work_count as usize, i);
                    self.work_count += 1;
                    total_change += value * ekk.info_.workRange_[i_col];
                } else if dual + td < remain_theta * value {
                    remain_theta = (dual + td) / value;
                }
            }
            self.work_group.push(self.work_count);
            select_theta = remain_theta;
            if self.work_count == prev_work_count && prev_select_theta == select_theta && prev_remain_theta == remain_theta {
                let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
                debug_dual_chuzc_fail_quad0(
                    ekk.options(),
                    self.work_count,
                    &self.work_data,
                    num_var,
                    &ekk.info_.workDual_,
                    select_theta,
                    remain_theta,
                    true,
                );
                return false;
            }
            prev_work_count = self.work_count;
            prev_remain_theta = remain_theta;
            prev_select_theta = select_theta;
            if total_change >= total_delta || self.work_count == full_count {
                break;
            }
        }
        if self.work_group.len() <= 1 {
            let num_var = ekk.lp_.num_col_ + ekk.lp_.num_row_;
            debug_dual_chuzc_fail_quad1(
                ekk.options(),
                self.work_count,
                &self.work_data,
                num_var,
                &ekk.info_.workDual_,
                select_theta,
                true,
            );
            return false;
        }
        true
    }

    /// chooseFinalLargeAlpha on this row's workCount, workData and workGroup
    pub fn choose_final_large_alpha(&self, break_index: &mut HighsInt, break_group: &mut HighsInt) {
        let ekk = self.ekk();
        let work_num_tot_permutation = &ekk.info_.numTotPermutation_;
        let mut final_compare = 0.0;
        for i in 0..self.work_count as usize {
            final_compare = f64_max(final_compare, self.work_data[i].1);
        }
        final_compare = f64_min(0.1 * final_compare, 1.0);
        let count_group = self.work_group.len() as HighsInt - 1;
        *break_group = -1;
        *break_index = -1;
        let mut i_group = count_group - 1;
        while i_group >= 0 {
            let mut d_max_final = 0.0;
            let mut i_max_final: HighsInt = -1;
            let g = i_group as usize;
            for i in self.work_group[g] as usize..self.work_group[g + 1] as usize {
                if d_max_final < self.work_data[i].1 {
                    d_max_final = self.work_data[i].1;
                    i_max_final = i as HighsInt;
                } else if d_max_final == self.work_data[i].1 {
                    let j_col = self.work_data[i_max_final as usize].0 as usize;
                    let i_col = self.work_data[i].0 as usize;
                    if work_num_tot_permutation[i_col] < work_num_tot_permutation[j_col] {
                        i_max_final = i as HighsInt;
                    }
                }
            }
            if self.work_data[i_max_final as usize].1 > final_compare {
                *break_index = i_max_final;
                *break_group = i_group;
                break;
            }
            i_group -= 1;
        }
    }

    pub fn update_flip(&mut self, bfrt_column: &mut HVector) {
        let ekk = self.ekk();
        let mut dual_objective_value_change = 0.0;
        bfrt_column.clear();
        for i in 0..self.work_count as usize {
            let i_col = self.work_data[i].0;
            let change = self.work_data[i].1;
            let mut local_dual_objective_change = change * ekk.info_.workDual_[i_col as usize];
            local_dual_objective_change *= ekk.cost_scale_;
            dual_objective_value_change += local_dual_objective_change;
            ekk.flip_bound(i_col);
            ekk.lp_.a_matrix_.collect_aj(bfrt_column, i_col, change);
        }
        ekk.info_.updated_dual_objective_value += dual_objective_value_change;
    }

    pub fn update_dual(&mut self, theta: f64) {
        let ekk = self.ekk();
        self.analysis().simplex_timer_start(UpdateDualClock);
        let mut dual_objective_value_change = 0.0;
        for i in 0..self.pack_count as usize {
            let i_col = self.pack_index[i] as usize;
            ekk.info_.workDual_[i_col] -= theta * self.pack_value[i];
            let delta_dual = theta * self.pack_value[i];
            let local_value = ekk.info_.workValue_[i_col];
            let mut local_dual_objective_change = ekk.basis_.nonbasicFlag_[i_col] as f64 * (-local_value * delta_dual);
            local_dual_objective_change *= ekk.cost_scale_;
            dual_objective_value_change += local_dual_objective_change;
        }
        ekk.info_.updated_dual_objective_value += dual_objective_value_change;
        self.analysis().simplex_timer_stop(UpdateDualClock);
    }

    pub fn create_freelist(&mut self) {
        let ekk = self.ekk();
        self.free_list.clear();
        for i in 0..(ekk.lp_.num_col_ + ekk.lp_.num_row_) as usize {
            if ekk.basis_.nonbasicFlag_[i] != 0
                && highs_is_infinity(-ekk.info_.workLower_[i])
                && highs_is_infinity(ekk.info_.workUpper_[i])
            {
                self.free_list.insert(i as HighsInt);
            }
        }
    }

    pub fn create_freemove(&mut self, row_ep: &HVector) {
        if !self.free_list.is_empty() {
            let ekk = self.ekk();
            let uc = ekk.info_.update_count;
            let ta = if uc < 10 {
                1e-9
            } else if uc < 20 {
                3e-8
            } else {
                1e-6
            };
            let move_out: HighsInt = if self.work_delta < 0.0 { -1 } else { 1 };
            for &i_var in self.free_list.iter() {
                debug_assert!(i_var < ekk.lp_.num_col_ + ekk.lp_.num_row_);
                let alpha = ekk.lp_.a_matrix_.compute_dot_hvector(row_ep, i_var);
                if alpha.abs() > ta {
                    ekk.basis_.nonbasicMove_[i_var as usize] = if alpha * move_out as f64 > 0.0 { 1 } else { -1 };
                }
            }
        }
    }

    pub fn debug_choose_column_infeasibilities(&self) -> HighsInt {
        let ekk = self.ekk();
        if ekk.options().highs_debug_level < kHighsDebugLevelCheap {
            return 0;
        }
        let mut unpack_value = vec![0.0; (ekk.lp_.num_col_ + ekk.lp_.num_row_) as usize];
        for ix in 0..self.pack_count as usize {
            unpack_value[self.pack_index[ix] as usize] = self.pack_value[ix];
        }
        let td = ekk.options().dual_feasibility_tolerance;
        let mut num_infeasibility = 0;
        for &(i_col, _) in &self.work_data[..self.work_count as usize] {
            let c = i_col as usize;
            let new_dual = ekk.info_.workDual_[c] - self.work_theta * unpack_value[c];
            let infeasibility_after_flip = -(ekk.basis_.nonbasicMove_[c] as f64) * new_dual;
            if infeasibility_after_flip < -td {
                num_infeasibility += 1;
            }
        }
        debug_assert!(num_infeasibility == 0);
        num_infeasibility
    }

    pub fn delete_freemove(&mut self) {
        if !self.free_list.is_empty() {
            let ekk = self.ekk();
            for &i_var in self.free_list.iter() {
                ekk.basis_.nonbasicMove_[i_var as usize] = 0;
            }
        }
    }

    pub fn delete_freelist(&mut self, i_var: HighsInt) {
        if !self.free_list.is_empty() {
            self.free_list.remove(&i_var);
        }
    }

    pub fn compute_devex_weight(&mut self, _slice: HighsInt) {
        let ekk = self.ekk();
        self.computed_edge_weight = 0.0;
        for el_n in 0..self.pack_count as usize {
            let vr_n = self.pack_index[el_n] as usize;
            if ekk.basis_.nonbasicFlag_[vr_n] == 0 {
                continue;
            }
            let pv = ekk.info_.devex_index_[vr_n] as f64 * self.pack_value[el_n];
            if pv != 0.0 {
                self.computed_edge_weight += pv * pv;
            }
        }
    }
}
