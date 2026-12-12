//! Port of `highs/simplex/HEkkDualMulti.cpp` (PAMI).
//!
//! The C++ `MFinish` points at the row_ep, col_aq and col_BFRT of one
//! `multi_choice` entry; here it holds that entry's index (`choice`).
//! Each parallel solve borrows its own right-hand side and shares the factor.
#![allow(non_snake_case)]
use crate::io::highs_io::highs_log_dev;
use crate::lp_data::h_const::*;
use crate::parallel::highs_parallel::TaskGroup;
use crate::simplex::h_ekk::f64_max;
use crate::simplex::h_ekk_dual::HEkkDual;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::*;
use crate::util::h_factor_const::{
    kMultiBuildSyntheticTickMu, kMultiNumericalTroubleTolerance, kMultiSyntheticTickReinversionMinUpdateCount,
};
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;

// The same midpoint split and grain size as parallel::for_each, with
// exclusive access to the part of the dense vector owned by each task.
fn dense_update(values: &mut [f64], start: usize, update: &(impl Fn(usize, &mut f64) + Sync)) {
    if values.len() <= 100 {
        for (i, value) in values.iter_mut().enumerate() {
            update(start + i, value);
        }
        return;
    }
    let mid = values.len() / 2;
    let (left, right) = values.split_at_mut(mid);
    let group = TaskGroup::new();
    group.spawn(move || dense_update(right, start + mid, update));
    dense_update(left, start, update);
    group.task_wait();
}

impl HEkkDual {
    pub fn iterate_multi(&mut self) {
        self.slice_PRICE = 1;

        // Report candidate
        self.major_choose_row();
        self.minor_choose_row();
        if self.row_out == kNoRowChosen {
            self.rebuild_reason = kRebuildReasonPossiblyOptimal;
            return;
        }

        // Assign the slice_row_ep, skip if possible
        let c = self.multi_finish[self.multi_nFinish as usize].choice;
        if 1.0 * self.multi_choice[c].row_ep.count as f64 / (self.solver_num_row as f64) < 0.01 {
            self.slice_PRICE = 0;
        }

        let mut row_ep = std::mem::take(&mut self.multi_choice[c].row_ep);
        if self.slice_PRICE != 0 {
            self.choose_column_slice(&row_ep);
        } else {
            self.choose_column(&mut row_ep);
        }
        self.multi_choice[c].row_ep = row_ep;
        // If we failed.
        if self.rebuild_reason != 0 {
            if self.multi_nFinish != 0 {
                self.major_update();
            } else {
                highs_log_dev(
                    &self.options().log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "PAMI skipping majorUpdate() due to multi_nFinish = {}; rebuild_reason = {}\n",
                        self.multi_nFinish, self.rebuild_reason
                    ),
                );
            }
            return;
        }

        self.minor_update();
        self.major_update();
    }

    pub fn major_choose_row(&mut self) {
        let ekk = self.ekk();
        // 0. Initial check to see if we need to do it again
        if ekk.info_.update_count == 0 {
            self.multi_chooseAgain = 1;
        }
        if self.multi_chooseAgain == 0 {
            return;
        }
        self.multi_chooseAgain = 0;
        self.multi_iteration += 1;
        let multi_num = self.multi_num as usize;
        // Major loop: repeat 1-5, until we found a good sets of choices
        let mut choice_index: Vec<HighsInt> = vec![0; multi_num];
        loop {
            // 1. Multiple CHUZR
            let mut initial_count: HighsInt = 0;
            // Call the hyper-graph method, but partSwitch=0 so just uses
            // choose_multi_global
            self.dualRHS
                .choose_multi_hyper_graph_auto(&mut choice_index, &mut initial_count, self.multi_num);
            if initial_count == 0 && self.dualRHS.workCutoff == 0.0 {
                // OPTIMAL
                return;
            }

            // 2. Shrink the size by cutoff
            let mut choice_count: HighsInt = 0;
            for i in 0..initial_count as usize {
                let i_row = choice_index[i];
                let r = i_row as usize;
                if self.dualRHS.work_infeasibility[r] / ekk.dual_edge_weight_[r] >= self.dualRHS.workCutoff {
                    choice_index[choice_count as usize] = i_row;
                    choice_count += 1;
                }
            }

            if initial_count == 0 || choice_count <= initial_count / 3 {
                // Need to do the list again
                self.dualRHS.create_infeas_list(ekk.info_.col_aq_density);
                continue;
            }

            // 3. Store the choiceIndex to buffer
            for ich in 0..multi_num {
                self.multi_choice[ich].row_out = kNoRowChosen;
            }
            for ich in 0..choice_count as usize {
                self.multi_choice[ich].row_out = choice_index[ich];
            }

            // 4. Parallel BTRAN and compute weight
            self.major_choose_row_btran();

            // 5. Update row densities
            for ich in 0..multi_num {
                if self.multi_choice[ich].row_out >= 0 {
                    let local_row_ep_density = self.multi_choice[ich].row_ep.count as f64 / self.solver_num_row as f64;
                    let mut d = ekk.info_.row_ep_density;
                    ekk.update_operation_result_density(local_row_ep_density, &mut d);
                    ekk.info_.row_ep_density = d;
                }
            }

            if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
                // 6. Check updated and computed weight - just for dual
                // steepest edge
                let mut count_wrong_ed_wt: HighsInt = 0;
                for i in 0..multi_num {
                    let i_row = self.multi_choice[i].row_out;
                    if i_row < 0 {
                        continue;
                    }
                    let r = i_row as usize;
                    let updated_edge_weight = ekk.dual_edge_weight_[r];
                    ekk.dual_edge_weight_[r] = self.multi_choice[i].infeasEdWt;
                    self.computed_edge_weight = ekk.dual_edge_weight_[r];
                    if !self.accept_dual_steepest_edge_weight(updated_edge_weight) {
                        self.multi_choice[i].row_out = kNoRowChosen;
                        count_wrong_ed_wt += 1;
                    }
                }
                if count_wrong_ed_wt <= choice_count / 3 {
                    break;
                }
            } else {
                // No checking required if not using dual steepest edge so
                // break
                break;
            }
        }

        // 6. Take other info associated with choices
        self.multi_chosen = 0;
        let k_pami_cutoff = 0.95;
        for i in 0..multi_num {
            let i_row = self.multi_choice[i].row_out;
            if i_row < 0 {
                continue;
            }
            let r = i_row as usize;
            self.multi_chosen += 1;
            // Other info
            let ch = &mut self.multi_choice[i];
            ch.baseValue = ekk.info_.baseValue_[r];
            ch.baseLower = ekk.info_.baseLower_[r];
            ch.baseUpper = ekk.info_.baseUpper_[r];
            ch.infeasValue = self.dualRHS.work_infeasibility[r];
            ch.infeasEdWt = ekk.dual_edge_weight_[r];
            ch.infeasLimit = self.dualRHS.work_infeasibility[r] / ekk.dual_edge_weight_[r];
            ch.infeasLimit *= k_pami_cutoff;
        }

        // 6. Finish count
        self.multi_nFinish = 0;
    }

    pub fn major_choose_row_btran(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(BtranClock);

        let nla = &ekk.simplex_nla_;
        let density = ekk.info_.row_ep_density;
        let steepest = self.edge_weight_mode == EdgeWeightMode::kSteepestEdge;
        {
            let group = TaskGroup::new();
            for ch in self.multi_choice.iter_mut().rev().filter(|ch| ch.row_out >= 0) {
                if analysis.analyse_simplex_summary_data {
                    analysis.operation_record_before_count(kSimplexNlaBtranEp, 1, density);
                }
                let i_row = ch.row_out;
                let updated = ekk.dual_edge_weight_[i_row as usize];
                group.spawn(move || {
                    let work_ep = &mut ch.row_ep;
                    work_ep.clear();
                    work_ep.count = 1;
                    work_ep.index[0] = i_row;
                    work_ep.array[i_row as usize] = 1.0;
                    work_ep.pack_flag = true;
                    nla.btran(work_ep, density, None);
                    ch.infeasEdWt = if steepest { work_ep.norm2() } else { updated };
                });
            }
            group.task_wait();
        }

        if analysis.analyse_simplex_summary_data {
            for ch in self.multi_choice.iter().filter(|ch| ch.row_out >= 0) {
                analysis.operation_record_after_count(kSimplexNlaBtranEp, ch.row_ep.count);
            }
        }

        analysis.simplex_timer_stop(BtranClock);
    }

    pub fn minor_choose_row(&mut self) {
        // 1. Find which to go out
        self.multi_iChoice = -1;
        let mut best_merit = 0.0;
        for ich in 0..self.multi_num as usize {
            let i_row = self.multi_choice[ich].row_out;
            if i_row < 0 {
                continue;
            }
            let infeas_value = self.multi_choice[ich].infeasValue;
            let infeas_ed_wt = self.multi_choice[ich].infeasEdWt;
            let infeas_merit = infeas_value / infeas_ed_wt;
            if best_merit < infeas_merit {
                best_merit = infeas_merit;
                self.multi_iChoice = ich as HighsInt;
            }
        }

        // 2. Obtain other info for current sub-optimization choice
        self.row_out = kNoRowChosen;
        if self.multi_iChoice != -1 {
            let ic = self.multi_iChoice as usize;
            let ekk = self.ekk();
            // Assign useful variables
            self.row_out = self.multi_choice[ic].row_out;
            self.variable_out = ekk.basis_.basicIndex_[self.row_out as usize];
            let value_out = self.multi_choice[ic].baseValue;
            let lower_out = self.multi_choice[ic].baseLower;
            let upper_out = self.multi_choice[ic].baseUpper;
            self.delta_primal = value_out - if value_out < lower_out { lower_out } else { upper_out };
            self.move_out = if self.delta_primal < 0.0 { -1 } else { 1 };

            // Assign buffers
            let finish = &mut self.multi_finish[self.multi_nFinish as usize];
            finish.row_out = self.row_out;
            finish.variable_out = self.variable_out;
            finish.choice = ic;
            // Save the edge weight - over-written later when using Devex
            finish.EdWt = self.multi_choice[ic].infeasEdWt;

            // Disable current row
            self.multi_choice[ic].row_out = kNoRowChosen;
        }
    }

    pub fn minor_update(&mut self) {
        let ekk = self.ekk();
        // Minor update - store roll back data
        let nf = self.multi_nFinish as usize;
        let finish = &mut self.multi_finish[nf];
        finish.move_in = ekk.basis_.nonbasicMove_[self.variable_in as usize];
        finish.shiftOut = ekk.info_.workShift_[self.variable_out as usize];
        finish.flipList.clear();
        for i in 0..self.dualRow.work_count as usize {
            finish.flipList.push(self.dualRow.work_data[i].0);
        }

        // Minor update - key parts
        self.minor_update_dual();
        self.minor_update_primal();
        self.minor_update_pivots();
        self.minor_update_rows();
        if self.minor_new_devex_framework {
            self.minor_initialise_devex_framework();
        }
        self.multi_nFinish += 1;
        // Analyse the iteration: possibly report; possibly switch strategy
        self.iteration_analysis_minor();

        // Minor update - check for the next iteration
        let mut count_remain: HighsInt = 0;
        for i in 0..self.multi_num as usize {
            let i_row = self.multi_choice[i].row_out;
            if i_row < 0 {
                continue;
            }
            let my_infeas = self.multi_choice[i].infeasValue;
            let my_weight = self.multi_choice[i].infeasEdWt;
            count_remain += (my_infeas / my_weight > self.multi_choice[i].infeasLimit) as HighsInt;
        }
        if count_remain == 0 {
            self.multi_chooseAgain = 1;
        }
    }

    pub fn minor_update_dual(&mut self) {
        let ekk = self.ekk();
        let vi = self.variable_in as usize;
        let vo = self.variable_out as usize;
        // 1. Update the dual solution
        if self.theta_dual == 0.0 {
            let amount = -ekk.info_.workDual_[vi];
            self.shift_cost(self.variable_in, amount);
        } else {
            self.dualRow.update_dual(self.theta_dual);
            if self.slice_PRICE != 0 {
                for i in 0..self.slice_num as usize {
                    self.slice_dualRow[i].update_dual(self.theta_dual);
                }
            }
        }
        ekk.info_.workDual_[vi] = 0.0;
        ekk.info_.workDual_[vo] = -self.theta_dual;
        self.shift_back(self.variable_out);

        // 2. Apply global bound flip
        let c = self.multi_finish[self.multi_nFinish as usize].choice;
        self.dualRow.update_flip(&mut self.multi_choice[c].col_BFRT);

        // 3. Apply local bound flips
        let a_matrix = &ekk.lp_.a_matrix_;
        for ich in 0..self.multi_num as usize {
            if ich as HighsInt == self.multi_iChoice || self.multi_choice[ich].row_out >= 0 {
                for i in 0..self.dualRow.work_count as usize {
                    let dot = a_matrix.compute_dot(&self.multi_choice[ich].row_ep.array, self.dualRow.work_data[i].0);
                    self.multi_choice[ich].baseValue -= self.dualRow.work_data[i].1 * dot;
                }
            }
        }
    }

    pub fn minor_update_primal(&mut self) {
        let ekk = self.ekk();
        let ic = self.multi_iChoice as usize;
        let nf = self.multi_nFinish as usize;
        let value_out = self.multi_choice[ic].baseValue;
        let lower_out = self.multi_choice[ic].baseLower;
        let upper_out = self.multi_choice[ic].baseUpper;
        if self.delta_primal < 0.0 {
            self.theta_primal = (value_out - lower_out) / self.alpha_row;
            self.multi_finish[nf].basicBound = lower_out;
        }
        if self.delta_primal > 0.0 {
            self.theta_primal = (value_out - upper_out) / self.alpha_row;
            self.multi_finish[nf].basicBound = upper_out;
        }
        self.multi_finish[nf].theta_primal = self.theta_primal;

        if self.edge_weight_mode == EdgeWeightMode::kDevex && !self.new_devex_framework {
            debug_assert!(self.row_out >= 0);
            if self.row_out < 0 {
                println!("ERROR: row_out = {} in minorUpdatePrimal", self.row_out);
            }
            let updated_edge_weight = ekk.dual_edge_weight_[self.row_out as usize];
            self.new_devex_framework = self.new_devex_framework_check(updated_edge_weight);
            self.minor_new_devex_framework = self.new_devex_framework;
            // Transform the edge weight of the pivotal row according to the
            // simplex update
            let mut new_pivotal_edge_weight = self.computed_edge_weight / (self.alpha_row * self.alpha_row);
            new_pivotal_edge_weight = f64_max(1.0, new_pivotal_edge_weight);
            // Store the Devex weight of the leaving row now
            self.multi_finish[nf].EdWt = new_pivotal_edge_weight;
        }

        // 5. Update the other primal value By the pivot (theta_primal)
        let a_matrix = &ekk.lp_.a_matrix_;
        for ich in 0..self.multi_num as usize {
            if self.multi_choice[ich].row_out >= 0 {
                let ch = &mut self.multi_choice[ich];
                let dot = a_matrix.compute_dot(&ch.row_ep.array, self.variable_in);
                ch.baseValue -= self.theta_primal * dot;
                let value = ch.baseValue;
                let lower = ch.baseLower;
                let upper = ch.baseUpper;
                let mut infeas = 0.0;
                if value < lower - self.Tp {
                    infeas = value - lower;
                }
                if value > upper + self.Tp {
                    infeas = value - upper;
                }
                infeas *= infeas;
                ch.infeasValue = infeas;
                if self.edge_weight_mode == EdgeWeightMode::kDevex {
                    // Update the other Devex weights
                    let new_pivotal_edge_weight = self.multi_finish[nf].EdWt;
                    let aa_i_row = dot;
                    ch.infeasEdWt = f64_max(ch.infeasEdWt, new_pivotal_edge_weight * aa_i_row * aa_i_row);
                }
            }
        }
    }

    pub fn minor_update_pivots(&mut self) {
        let ekk = self.ekk();
        let nf = self.multi_nFinish as usize;
        ekk.update_pivots(self.variable_in, self.row_out, self.move_out);
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            // Transform the edge weight of the pivotal row according to the
            // simplex update
            self.multi_finish[nf].EdWt /= self.alpha_row * self.alpha_row;
        }
        self.multi_finish[nf].basicValue = ekk.info_.workValue_[self.variable_in as usize] + self.theta_primal;
        ekk.update_matrix(self.variable_in, self.variable_out);
        self.multi_finish[nf].variable_in = self.variable_in;
        self.multi_finish[nf].alpha_row = self.alpha_row;
        // numericalTrouble is not set in minor iterations, only in
        // majorUpdate, so set it to an illegal value so that its
        // distribution is not updated
        self.numericalTrouble = -1.0;
        ekk.iteration_count_ += 1;
    }

    pub fn minor_update_rows(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(UpdateRowClock);
        let a_matrix = &ekk.lp_.a_matrix_;
        let c_row = self.multi_finish[self.multi_nFinish as usize].choice;
        let (before, rest) = self.multi_choice.split_at_mut(c_row);
        let (pivot, after) = rest.split_first_mut().unwrap();
        let row = &pivot.row_ep;
        let row_count = row.count;
        let update_rows_in_dense = row_count < 0 || row_count as f64 > 0.1 * self.solver_num_row as f64;
        let steepest = self.edge_weight_mode == EdgeWeightMode::kSteepestEdge;
        let group = update_rows_in_dense.then(TaskGroup::new);
        for ch in before.iter_mut().chain(after).filter(|ch| ch.row_out >= 0) {
            let pivot_x = a_matrix.compute_dot(&ch.row_ep.array, self.variable_in);
            if pivot_x.abs() < kHighsTiny {
                continue;
            }
            let xp = -pivot_x / self.alpha_row;
            let mut update = move || {
                ch.row_ep.saxpy(xp, row);
                ch.row_ep.tight();
                if steepest {
                    ch.infeasEdWt = ch.row_ep.norm2();
                }
            };
            if let Some(group) = &group {
                group.spawn(update);
            } else {
                update();
            }
        }
        if let Some(group) = group {
            group.task_wait();
        }
        analysis.simplex_timer_stop(UpdateRowClock);
    }

    pub fn minor_initialise_devex_framework(&mut self) {
        // Set the local Devex weights to 1
        for i in 0..self.multi_num as usize {
            self.multi_choice[i].infeasEdWt = 1.0;
        }
        self.minor_new_devex_framework = false;
    }

    pub fn major_update(&mut self) {
        // 0. See if it's ready to perform a major update
        if self.rebuild_reason != 0 {
            self.multi_chooseAgain = 1;
        }
        if self.multi_chooseAgain == 0 {
            return;
        }
        let ekk = self.ekk();

        // Major update - FTRANs
        self.major_update_ftran_prepare();
        self.major_update_ftran_parallel();
        self.major_update_ftran_final();

        // Major update - check for roll back
        for i_fn in 0..self.multi_nFinish as usize {
            let c = self.multi_finish[i_fn].choice;
            let i_row_out = self.multi_finish[i_fn].row_out;
            let alpha_from_col = self.multi_choice[c].col_aq.array[i_row_out as usize];
            let alpha_from_row = self.multi_finish[i_fn].alpha_row;
            // Use the two pivot values to identify numerical trouble
            if ekk.reinvert_on_numerical_trouble(
                "HEkkDual::majorUpdate",
                &mut self.numericalTrouble,
                alpha_from_col,
                alpha_from_row,
                kMultiNumericalTroubleTolerance,
            ) {
                self.rebuild_reason = kRebuildReasonPossiblySingularBasis;
                self.major_rollback();
                return;
            }
        }

        // Major update - primal and factor
        self.major_update_primal();
        self.major_update_factor();
        if self.new_devex_framework {
            self.initialise_devex_framework();
        }
        self.iteration_analysis_major();
    }

    pub fn major_update_ftran_prepare(&mut self) {
        let ekk = self.ekk();
        let a_matrix = &ekk.lp_.a_matrix_;
        // Prepare FTRAN BFRT buffer
        self.col_BFRT.clear();
        for i_fn in 0..self.multi_nFinish as usize {
            let c = self.multi_finish[i_fn].choice;
            let mut buffer = std::mem::take(&mut self.multi_choice[c].col_BFRT);
            let vec = &mut buffer;
            a_matrix.collect_aj(
                vec,
                self.multi_finish[i_fn].variable_in,
                self.multi_finish[i_fn].theta_primal,
            );

            // Update this buffer by previous Row_ep
            for j_fn in (0..i_fn).rev() {
                let j_finish = &self.multi_finish[j_fn];
                let j_row_ep_array = &self.multi_choice[j_finish.choice].row_ep.array;
                let mut pivot_x = 0.0;
                for k in 0..vec.count as usize {
                    let i_row = vec.index[k] as usize;
                    pivot_x += vec.array[i_row] * j_row_ep_array[i_row];
                }
                if pivot_x.abs() > kHighsTiny {
                    pivot_x /= j_finish.alpha_row;
                    a_matrix.collect_aj(vec, j_finish.variable_in, -pivot_x);
                    a_matrix.collect_aj(vec, j_finish.variable_out, pivot_x);
                }
            }
            self.col_BFRT.saxpy(1.0, vec);
            self.multi_choice[c].col_BFRT = buffer;
        }

        // Prepare regular FTRAN buffer
        for i_fn in 0..self.multi_nFinish as usize {
            let c = self.multi_finish[i_fn].choice;
            let i_column = &mut self.multi_choice[c].col_aq;
            i_column.clear();
            i_column.pack_flag = true;
            a_matrix.collect_aj(i_column, self.multi_finish[i_fn].variable_in, 1.0);
        }
    }

    pub fn major_update_ftran_parallel(&mut self) {
        let ekk = self.ekk();
        let analysis = self.analysis();
        analysis.simplex_timer_start(FtranMixParClock);
        let nf = self.multi_nFinish as usize;
        let steepest = self.edge_weight_mode == EdgeWeightMode::kSteepestEdge;

        // Prepare buffers
        // Each finished pivot owns one choice. Take each buffer once, in
        // finish order, without sharing mutable access to the choice table.
        let mut choices: Vec<_> = self
            .multi_choice
            .iter_mut()
            .map(|ch| (Some(&mut ch.row_ep), Some(&mut ch.col_aq)))
            .collect();
        let mut multi_vector = Vec::with_capacity(2 * nf + 1);
        // BFRT first
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_before_count(kSimplexNlaFtranBfrt, self.col_BFRT.count, ekk.info_.col_aq_density);
        }
        multi_vector.push((&mut self.col_BFRT, ekk.info_.col_aq_density));
        if steepest {
            // Then DSE
            for i_fn in 0..nf {
                let c = self.multi_finish[i_fn].choice;
                let row = choices[c].0.take().unwrap();
                if analysis.analyse_simplex_summary_data {
                    analysis.operation_record_before_count(kSimplexNlaFtranDse, row.count, ekk.info_.row_DSE_density);
                }
                multi_vector.push((row, ekk.info_.row_DSE_density));
            }
        }
        // Then Column
        for i_fn in 0..nf {
            let c = self.multi_finish[i_fn].choice;
            let col = choices[c].1.take().unwrap();
            if analysis.analyse_simplex_summary_data {
                analysis.operation_record_before_count(kSimplexNlaFtran, col.count, ekk.info_.col_aq_density);
            }
            multi_vector.push((col, ekk.info_.col_aq_density));
        }

        // Perform FTRAN
        {
            let nla = &ekk.simplex_nla_;
            let group = TaskGroup::new();
            for (rhs, density) in multi_vector.into_iter().rev() {
                group.spawn(move || nla.ftran(rhs, density, None));
            }
            group.task_wait();
        }

        // Update ticks
        for i_fn in 0..nf {
            let ch = &self.multi_choice[self.multi_finish[i_fn].choice];
            ekk.total_synthetic_tick_ += ch.col_aq.synthetic_tick;
            ekk.total_synthetic_tick_ += ch.row_ep.synthetic_tick;
        }

        // Update rates
        if analysis.analyse_simplex_summary_data {
            analysis.operation_record_after_count(kSimplexNlaFtranBfrt, self.col_BFRT.count);
        }
        for i_fn in 0..nf {
            let ch = &self.multi_choice[self.multi_finish[i_fn].choice];
            let local_col_aq_density = ch.col_aq.count as f64 / self.solver_num_row as f64;
            let mut d = ekk.info_.col_aq_density;
            ekk.update_operation_result_density(local_col_aq_density, &mut d);
            ekk.info_.col_aq_density = d;
            if analysis.analyse_simplex_summary_data {
                analysis.operation_record_after_count(kSimplexNlaFtran, ch.col_aq.count);
            }
            if steepest {
                let local_row_dse_density = ch.row_ep.count as f64 / self.solver_num_row as f64;
                let mut d = ekk.info_.row_DSE_density;
                ekk.update_operation_result_density(local_row_dse_density, &mut d);
                ekk.info_.row_DSE_density = d;
                if analysis.analyse_simplex_summary_data {
                    analysis.operation_record_after_count(kSimplexNlaFtranDse, ch.row_ep.count);
                }
            }
        }
        analysis.simplex_timer_stop(FtranMixParClock);
    }

    pub fn major_update_ftran_final(&mut self) {
        let analysis = self.analysis();
        analysis.simplex_timer_start(FtranMixFinalClock);
        let nf = self.multi_nFinish as usize;
        let solver_num_row = self.solver_num_row;
        let update_ftran_in_dense = self.dualRHS.workCount < 0;
        if update_ftran_in_dense {
            for i_fn in 0..nf {
                let ci = self.multi_finish[i_fn].choice;
                self.multi_choice[ci].col_aq.count = -1;
                self.multi_choice[ci].row_ep.count = -1;
                for j_fn in 0..i_fn {
                    let pivot_row = self.multi_finish[j_fn].row_out as usize;
                    let pivot_alpha = self.multi_finish[j_fn].alpha_row;
                    let cj = self.multi_finish[j_fn].choice;
                    let [ch, prev] = self.multi_choice.get_disjoint_mut([ci, cj]).unwrap();
                    let pivot_array = &prev.col_aq.array;
                    // Regular FTRAN, then FTRAN-DSE.
                    for buffer in [&mut ch.col_aq.array, &mut ch.row_ep.array] {
                        let x = buffer[pivot_row];
                        if x.abs() > kHighsTiny {
                            let pivot = x / pivot_alpha;
                            dense_update(&mut buffer[..solver_num_row as usize], 0, &|i, v| {
                                *v -= pivot * pivot_array[i]
                            });
                            buffer[pivot_row] = pivot;
                        }
                    }
                }
            }
        } else {
            for i_fn in 0..nf {
                let ci = self.multi_finish[i_fn].choice;
                for j_fn in 0..i_fn {
                    let j_finish = &self.multi_finish[j_fn];
                    let [ch, prev] = self.multi_choice.get_disjoint_mut([ci, j_finish.choice]).unwrap();
                    let col = &mut ch.col_aq;
                    let row = &mut ch.row_ep;
                    let j_col = &prev.col_aq;
                    let pivot_row = j_finish.row_out as usize;
                    let mut pivot_x1 = col.array[pivot_row];
                    // The FTRAN regular buffer
                    if pivot_x1.abs() > kHighsTiny {
                        pivot_x1 /= j_finish.alpha_row;
                        col.saxpy(-pivot_x1, j_col);
                        col.array[pivot_row] = pivot_x1;
                    }
                    // The FTRAN-DSE buffer
                    let mut pivot_x2 = row.array[pivot_row];
                    if pivot_x2.abs() > kHighsTiny {
                        pivot_x2 /= j_finish.alpha_row;
                        row.saxpy(-pivot_x2, j_col);
                        row.array[pivot_row] = pivot_x2;
                    }
                }
            }
        }
        analysis.simplex_timer_stop(FtranMixFinalClock);
    }

    pub fn major_update_primal(&mut self) {
        let ekk = self.ekk();
        let nf = self.multi_nFinish as usize;
        let solver_num_row = self.solver_num_row;
        let update_primal_in_dense = self.dualRHS.workCount < 0;
        if update_primal_in_dense {
            // Dense update of primal values, infeasibility list and
            // non-pivotal edge weights
            let mix_array = &self.col_BFRT.array;
            let n = solver_num_row as usize;
            let base_value = &mut ekk.info_.baseValue_[..n];
            let base_lower = &ekk.info_.baseLower_;
            let base_upper = &ekk.info_.baseUpper_;
            let tp = self.Tp;
            let store_squared = ekk.info_.store_squared_primal_infeasibility;
            dense_update(base_value, 0, &|i, value| *value -= mix_array[i]);
            dense_update(&mut self.dualRHS.work_infeasibility[..n], 0, &|i, work| {
                let less = base_lower[i] - base_value[i];
                let more = base_value[i] - base_upper[i];
                let infeas = if less > tp {
                    less
                } else if more > tp {
                    more
                } else {
                    0.0
                };
                *work = if store_squared { infeas * infeas } else { infeas.abs() };
            });

            if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge
                || (self.edge_weight_mode == EdgeWeightMode::kDevex && !self.new_devex_framework)
            {
                // Dense update of any edge weights (except weights for
                // pivotal rows)
                for i_fn in 0..nf {
                    // multi_finish[iFn].EdWt has already been transformed to
                    // correspond to the new basis
                    let new_pivotal_edge_weight = self.multi_finish[i_fn].EdWt;
                    let ch = &self.multi_choice[self.multi_finish[i_fn].choice];
                    let col_array = &ch.col_aq.array;
                    if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
                        // Update steepest edge weights
                        let dse_array = &ch.row_ep.array;
                        let kai = -2.0 / self.multi_finish[i_fn].alpha_row;
                        dense_update(&mut ekk.dual_edge_weight_[..n], 0, &|i, w| {
                            let aa_i_row = col_array[i];
                            *w += aa_i_row * (new_pivotal_edge_weight * aa_i_row + kai * dse_array[i]);
                            *w = f64_max(kMinDualSteepestEdgeWeight, *w);
                        });
                    } else {
                        // Update Devex weights
                        for i_row in 0..solver_num_row as usize {
                            let aa_i_row = ch.col_aq.array[i_row];
                            ekk.dual_edge_weight_[i_row] = f64_max(
                                ekk.dual_edge_weight_[i_row],
                                new_pivotal_edge_weight * aa_i_row * aa_i_row,
                            );
                        }
                    }
                }
            }
        } else {
            // Sparse update of primal values, infeasibility list and
            // non-pivotal edge weights
            self.dualRHS.update_primal(&self.col_BFRT, 1.0);
            self.dualRHS.update_infeas_list(&self.col_BFRT);

            // Sparse update of any edge weights and infeasList
            for i_fn in 0..nf {
                let finish = &self.multi_finish[i_fn];
                let ch = &self.multi_choice[finish.choice];
                let col = &ch.col_aq;
                let new_pivotal_edge_weight = finish.EdWt;
                if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
                    // Update steepest edge weights
                    let row = &ch.row_ep;
                    let kai = -2.0 / finish.alpha_row;
                    ekk.update_dual_steepest_edge_weights(
                        finish.row_out,
                        finish.variable_in,
                        col,
                        new_pivotal_edge_weight,
                        kai,
                        &row.array,
                    );
                } else if self.edge_weight_mode == EdgeWeightMode::kDevex && !self.new_devex_framework {
                    // Update Devex weights
                    ekk.update_dual_devex_weights(col, new_pivotal_edge_weight);
                }
                self.dualRHS.update_infeas_list(col);
            }
        }

        // Update primal value for the rows pivotal in this set of MI
        for i_fn in 0..nf {
            let finish = &self.multi_finish[i_fn];
            let i_row = finish.row_out;
            let value = ekk.info_.baseValue_[i_row as usize] - finish.basicBound + finish.basicValue;
            self.dualRHS.update_pivots(i_row, value);
        }

        // Update any edge weights for the rows pivotal in this set of MI.
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge
            || (self.edge_weight_mode == EdgeWeightMode::kDevex && !self.new_devex_framework)
        {
            // Update weights for the pivots using the computed values.
            let edge_weight = &mut ekk.dual_edge_weight_;
            for i_fn in 0..nf {
                let i_row = self.multi_finish[i_fn].row_out as usize;
                let new_pivotal_edge_weight = self.multi_finish[i_fn].EdWt;
                let ch = &self.multi_choice[self.multi_finish[i_fn].choice];
                let col_array = &ch.col_aq.array;
                // The weight for this pivot is known, but weights for rows
                // pivotal earlier need to be updated
                if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
                    // Steepest edge
                    let dse_array = &ch.row_ep.array;
                    let kai = -2.0 / self.multi_finish[i_fn].alpha_row;
                    for j_fn in 0..i_fn {
                        let j_row = self.multi_finish[j_fn].row_out as usize;
                        let value = col_array[j_row];
                        edge_weight[j_row] += value * (new_pivotal_edge_weight * value + kai * dse_array[j_row]);
                        edge_weight[j_row] = f64_max(kMinDualSteepestEdgeWeight, edge_weight[j_row]);
                    }
                    edge_weight[i_row] = new_pivotal_edge_weight;
                } else {
                    // Devex
                    for j_fn in 0..i_fn {
                        let j_row = self.multi_finish[j_fn].row_out as usize;
                        let value = col_array[j_row];
                        edge_weight[j_row] = f64_max(edge_weight[j_row], new_pivotal_edge_weight * value * value);
                    }
                    edge_weight[i_row] = new_pivotal_edge_weight;
                    self.num_devex_iterations += 1;
                }
            }
        }
        self.check_non_unit_weight_error("999");
    }

    pub fn major_update_factor(&mut self) {
        let ekk = self.ekk();
        // 9. Update the factor by CFT
        let nf = self.multi_nFinish as usize;
        let mut i_rows: Vec<HighsInt> = vec![0; nf];
        for i_ch in 0..nf.saturating_sub(1) {
            let c0 = self.multi_finish[i_ch].choice;
            let c1 = self.multi_finish[i_ch + 1].choice;
            let next_ep: *mut HVector = &mut self.multi_choice[c1].row_ep;
            let next_aq: *mut HVector = &mut self.multi_choice[c1].col_aq;
            self.multi_choice[c0].row_ep.next = next_ep;
            self.multi_choice[c0].col_aq.next = next_aq;
            i_rows[i_ch] = self.multi_finish[i_ch].row_out;
        }
        if nf > 0 {
            i_rows[nf - 1] = self.multi_finish[nf - 1].row_out;
            let c0 = self.multi_finish[0].choice;
            let ch = &mut self.multi_choice[c0];
            ekk.update_factor(&mut ch.col_aq, &mut ch.row_ep, &i_rows, &mut self.rebuild_reason);
        }

        // Determine whether to reinvert based on the synthetic clock
        let use_build_synthetic_tick = ekk.build_synthetic_tick_ * kMultiBuildSyntheticTickMu;
        let reinvert_synthetic_clock = ekk.total_synthetic_tick_ >= use_build_synthetic_tick;
        let performed_min_updates = ekk.info_.update_count >= kMultiSyntheticTickReinversionMinUpdateCount;
        if reinvert_synthetic_clock && performed_min_updates {
            self.rebuild_reason = kRebuildReasonSyntheticClockSaysInvert;
        }
    }

    pub fn major_rollback(&mut self) {
        let ekk = self.ekk();
        for i_fn in (0..self.multi_nFinish as usize).rev() {
            let finish = &self.multi_finish[i_fn];
            let vi = finish.variable_in as usize;
            let vo = finish.variable_out as usize;

            // 1. Roll back pivot
            ekk.basis_.nonbasicMove_[vi] = finish.move_in;
            ekk.basis_.nonbasicFlag_[vi] = 1;
            ekk.basis_.nonbasicMove_[vo] = 0;
            ekk.basis_.nonbasicFlag_[vo] = 0;
            ekk.basis_.basicIndex_[finish.row_out as usize] = finish.variable_out;

            // 2. Roll back matrix
            ekk.update_matrix(finish.variable_out, finish.variable_in);

            // 3. Roll back flips
            for &var in finish.flipList.iter() {
                ekk.flip_bound(var);
            }

            // 4. Roll back cost
            ekk.info_.workShift_[vi] = 0.0;
            ekk.info_.workShift_[vo] = finish.shiftOut;

            // 5. The iteration count
            ekk.iteration_count_ -= 1;
        }
    }

    pub fn check_non_unit_weight_error(&self, message: &str) -> bool {
        let mut error_found = false;
        if self.edge_weight_mode == EdgeWeightMode::kDantzig {
            let edge_weight = &self.ekk().dual_edge_weight_;
            let mut unit_wt_error = 0.0;
            for i_row in 0..self.solver_num_row as usize {
                unit_wt_error += (edge_weight[i_row] - 1.0).abs();
            }
            error_found = unit_wt_error > 1e-4;
            if error_found {
                println!(
                    "Non-unit Edge weight error of {}: {}",
                    crate::io::highs_io::c_format_g(unit_wt_error, 6),
                    message
                );
            }
        }
        error_found
    }

    pub fn iteration_analysis_minor_data(&mut self) {
        let analysis = self.analysis();
        analysis.multi_iteration_count = self.multi_iteration;
        analysis.multi_chosen = self.multi_chosen;
        analysis.multi_finished = self.multi_nFinish;
    }

    pub fn iteration_analysis_minor(&mut self) {
        // Possibly report on the iteration. PAMI uses alpha_row but serial
        // solver uses alpha
        self.alpha_col = self.alpha_row;
        self.iteration_analysis_data();
        self.iteration_analysis_minor_data();
        let analysis = self.analysis();
        analysis.iteration_report();
        if analysis.analyse_simplex_summary_data {
            analysis.iteration_record();
        }
    }

    pub fn iteration_analysis_major_data(&mut self) {
        let info = &self.ekk().info_;
        let analysis = self.analysis();
        analysis.numerical_trouble = self.numericalTrouble;
        analysis.min_concurrency = info.min_concurrency;
        analysis.num_concurrency = info.num_concurrency;
        analysis.max_concurrency = info.max_concurrency;
    }

    pub fn iteration_analysis_major(&mut self) {
        self.iteration_analysis_major_data();
        // Possibly switch from DSE to Devex
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            let switch_to_devex = self.ekk().switch_to_devex();
            if switch_to_devex {
                self.edge_weight_mode = EdgeWeightMode::kDevex;
                // Set up the Devex framework
                self.initialise_devex_framework();
            }
        }
        let analysis = self.analysis();
        if analysis.analyse_simplex_summary_data {
            analysis.iteration_record();
            analysis.iteration_record_major();
        }
    }
}
