//! Port of `highs/simplex/HEkkControl.cpp`.
use crate::io::highs_io::{c_format_g, highs_log_dev};
use crate::lp_data::h_const::*;
use crate::simplex::h_ekk::{f64_max, HEkk};
use crate::simplex::simplex_const::*;
use crate::util::highs_int::HighsInt;

impl HEkk {
    pub fn initialise_control(&mut self) {
        let options = self.options();
        let allow = options.simplex_dual_edge_weight_strategy == kSimplexEdgeWeightStrategyChoose;
        let threshold = options.dual_steepest_edge_weight_log_error_threshold;
        let info = &mut self.info_;
        info.allow_dual_steepest_edge_to_devex_switch = allow;
        info.dual_steepest_edge_weight_log_error_threshold = threshold;
        info.control_iteration_count0 = self.iteration_count_;
        info.col_aq_density = 0.0;
        info.row_ep_density = 0.0;
        info.row_ap_density = 0.0;
        info.row_DSE_density = 0.0;
        info.col_steepest_edge_density = 0.0;
        info.col_basic_feasibility_change_density = 0.0;
        info.row_basic_feasibility_change_density = 0.0;
        info.col_BFRT_density = 0.0;
        info.primal_col_density = 0.0;
        // Assume all costs are at least perturbed from zero
        info.dual_col_density = 1.0;
        info.costly_DSE_frequency = 0.0;
        info.num_costly_DSE_iteration = 0;
        info.costly_DSE_measure = 0.0;
        info.average_log_low_DSE_weight_error = 0.0;
        info.average_log_high_DSE_weight_error = 0.0;
    }

    pub fn update_operation_result_density(&self, local_density: f64, density: &mut f64) {
        *density = (1.0 - kRunningAverageMultiplier) * *density + kRunningAverageMultiplier * local_density;
    }

    pub fn assess_dse_weight_error(&mut self, computed_edge_weight: f64, updated_edge_weight: f64) {
        self.edge_weight_error_ = (updated_edge_weight - computed_edge_weight).abs() / f64_max(1.0, computed_edge_weight);
        if self.edge_weight_error_ > self.options().dual_steepest_edge_weight_error_tolerance {
            highs_log_dev(
                &self.options().log_options,
                HighsLogType::kInfo,
                &format!("Dual steepest edge weight error is {}\n", c_format_g(self.edge_weight_error_, 6)),
            );
        }
        if updated_edge_weight < computed_edge_weight {
            let weight_relative_deviation = computed_edge_weight / updated_edge_weight;
            self.info_.average_log_low_DSE_weight_error =
                0.99 * self.info_.average_log_low_DSE_weight_error + 0.01 * weight_relative_deviation.ln();
        } else {
            let weight_relative_deviation = updated_edge_weight / computed_edge_weight;
            self.info_.average_log_high_DSE_weight_error =
                0.99 * self.info_.average_log_high_DSE_weight_error + 0.01 * weight_relative_deviation.ln();
        }
    }

    pub fn switch_to_devex(&mut self) -> bool {
        let k_costly_dse_measure_limit = 1000.0;
        let k_costly_dse_minimum_density = 0.01;
        let k_costly_dse_fraction_num_total_iteration_before_switch = 0.1;
        let k_costly_dse_fraction_num_costly_dse_iteration_before_switch = 0.05;
        let mut switch_to_devex = false;
        let info = &mut self.info_;
        let denominator = f64_max(f64_max(info.row_ep_density, info.col_aq_density), info.row_ap_density);
        if denominator > 0.0 {
            info.costly_DSE_measure = info.row_DSE_density / denominator;
            info.costly_DSE_measure = info.costly_DSE_measure * info.costly_DSE_measure;
        } else {
            info.costly_DSE_measure = 0.0;
        }
        let costly_dse_iteration =
            info.costly_DSE_measure > k_costly_dse_measure_limit && info.row_DSE_density > k_costly_dse_minimum_density;
        info.costly_DSE_frequency = (1.0 - kRunningAverageMultiplier) * info.costly_DSE_frequency;
        let log_options = unsafe { &(*self.options_).log_options };
        if costly_dse_iteration {
            info.num_costly_DSE_iteration += 1;
            info.costly_DSE_frequency += kRunningAverageMultiplier * 1.0;
            let local_iteration_count: HighsInt = self.iteration_count_ - info.control_iteration_count0;
            let local_num_tot: HighsInt = self.lp_.num_col_ + self.lp_.num_row_;
            switch_to_devex = info.allow_dual_steepest_edge_to_devex_switch
                && (info.num_costly_DSE_iteration as f64
                    > local_iteration_count as f64 * k_costly_dse_fraction_num_costly_dse_iteration_before_switch)
                && (local_iteration_count as f64
                    > k_costly_dse_fraction_num_total_iteration_before_switch * local_num_tot as f64);
            if switch_to_devex {
                let g = |v: f64| format!("{:>11}", c_format_g(v, 4));
                highs_log_dev(
                    log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Switch from DSE to Devex after {} costly DSE iterations of {} with densities C_Aq = {}; R_Ep = {}; R_Ap = {}; DSE = {}\n",
                        info.num_costly_DSE_iteration,
                        local_iteration_count,
                        g(info.col_aq_density),
                        g(info.row_ep_density),
                        g(info.row_ap_density),
                        g(info.row_DSE_density)
                    ),
                );
            }
        }
        if !switch_to_devex {
            let local_measure = info.average_log_low_DSE_weight_error + info.average_log_high_DSE_weight_error;
            let local_threshold = info.dual_steepest_edge_weight_log_error_threshold;
            switch_to_devex = info.allow_dual_steepest_edge_to_devex_switch && local_measure > local_threshold;
            if switch_to_devex {
                highs_log_dev(
                    log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Switch from DSE to Devex with log error measure of {} > {} = threshold\n",
                        c_format_g(local_measure, 6),
                        c_format_g(local_threshold, 6)
                    ),
                );
            }
        }
        switch_to_devex
    }
}
