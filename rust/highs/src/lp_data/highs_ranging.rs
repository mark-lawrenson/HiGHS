//! Port of `highs/lp_data/HighsRanging.cpp`, `highs/lp_data/HighsRanging.h`.
use crate::io::highs_io::{c_format_g, highs_double_to_string, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use crate::lp_data::highs_model_utils::status_to_string;
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::h_ekk::{f64_max, f64_min};
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use std::io::Write;

#[derive(Clone, Debug, Default)]
pub struct HighsRangingRecord {
    pub value_: Vec<f64>,
    pub objective_: Vec<f64>,
    pub in_var_: Vec<HighsInt>,
    pub ou_var_: Vec<HighsInt>,
}

impl HighsRangingRecord {
    fn clear(&mut self) {
        self.value_.clear();
        self.objective_.clear();
        self.in_var_.clear();
        self.ou_var_.clear();
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsRanging {
    pub valid: bool,
    pub col_cost_up: HighsRangingRecord,
    pub col_cost_dn: HighsRangingRecord,
    pub col_bound_up: HighsRangingRecord,
    pub col_bound_dn: HighsRangingRecord,
    pub row_bound_up: HighsRangingRecord,
    pub row_bound_dn: HighsRangingRecord,
}

impl HighsRanging {
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    pub fn clear(&mut self) {
        self.invalidate();
        self.col_cost_up.clear();
        self.col_cost_dn.clear();
        self.col_bound_up.clear();
        self.col_bound_dn.clear();
        self.row_bound_up.clear();
        self.row_bound_dn.clear();
    }
}


fn inf_product(value: f64) -> f64 {
    // Multiplying value and kHighsInf
    if value == 0.0 { 0.0 } else { value * kHighsInf }
}

fn poss_inf_product(poss_inf: f64, value: f64) -> f64 {
    // Multiplying something that could be infinite and value
    if value == 0.0 { 0.0 } else { poss_inf * value }
}

pub fn get_ranging_data(ranging: &mut HighsRanging, solver_object: &mut HighsLpSolverObject) -> HighsStatus {
    ranging.clear();
    let options = &*solver_object.options_;
    if solver_object.model_status_ != HighsModelStatus::kOptimal {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            "Cannot get ranging without an optimal solution\n",
        );
        return HighsStatus::kError;
    }
    let ekk_instance = &mut *solver_object.ekk_instance_;
    if !ekk_instance.status_.initialised_for_solve {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            "Cannot get ranging without a valid Simplex instance\n",
        );
        return HighsStatus::kError;
    }
    let use_lp = &*solver_object.lp_;
    ekk_instance.unscale_simplex(use_lp);
    let num_row = use_lp.num_row_ as usize;
    let num_col = use_lp.num_col_ as usize;
    let num_total = num_col + num_row;
    let h_tt = 1e-13;
    let h_inf = kHighsInf;
    let objective = solver_object.highs_info_.objective_function_value;
    let sense: f64 = if use_lp.sense_ == ObjSense::kMaximize { -1.0 } else { 1.0 };

    let mut i_work: Vec<usize> = vec![0; num_total];
    let mut d_work: Vec<f64> = vec![0.0; num_total];
    let mut column = HVector::default();
    column.setup(num_row as HighsInt);

    // Copies, so that ftran (which borrows the instance mutably) can be called
    let value_ = ekk_instance.info_.workValue_.clone();
    let dual_ = ekk_instance.info_.workDual_.clone();
    let cost_ = ekk_instance.info_.workCost_.clone();
    let lower_ = ekk_instance.info_.workLower_.clone();
    let upper_ = ekk_instance.info_.workUpper_.clone();
    let b_value = &ekk_instance.info_.baseValue_;
    let b_lower = ekk_instance.info_.baseLower_.clone();
    let b_upper = ekk_instance.info_.baseUpper_.clone();
    let n_flag = ekk_instance.basis_.nonbasicFlag_.clone();
    let n_move = ekk_instance.basis_.nonbasicMove_.clone();
    let b_index = ekk_instance.basis_.basicIndex_.clone();

    let mut xi = b_value.clone();
    for i in 0..num_row {
        xi[i] = f64_max(xi[i], b_lower[i]);
        xi[i] = f64_min(xi[i], b_upper[i]);
    }
    let mut dj = dual_.clone();
    for j in 0..num_total {
        if n_flag[j] != 0 && lower_[j] != upper_[j] {
            if value_[j] == lower_[j] {
                dj[j] = f64_max(dj[j], 0.0);
            }
            if value_[j] == upper_[j] {
                dj[j] = f64_min(dj[j], 0.0);
            }
            if lower_[j] == -h_inf && upper_[j] == h_inf {
                dj[j] = 0.0;
            }
        }
    }
    let mut dxi_inc = vec![0.0; num_row];
    let mut dxi_dec = vec![0.0; num_row];
    for i in 0..num_row {
        dxi_inc[i] = b_upper[i] - xi[i];
        dxi_dec[i] = b_lower[i] - xi[i];
    }
    let mut ddj_inc = vec![0.0; num_total];
    let mut ddj_dec = vec![0.0; num_total];
    for j in 0..num_total {
        if n_flag[j] != 0 {
            ddj_inc[j] = if value_[j] == lower_[j] { h_inf } else { -dj[j] };
            ddj_dec[j] = if value_[j] == upper_[j] { -h_inf } else { -dj[j] };
        }
    }

    let tol_a = 1e-9;
    let theta_inf = h_inf / 1e40;
    let mut txj_inc = vec![theta_inf; num_total];
    let mut axj_inc = vec![0.0; num_total];
    let mut ixj_inc: Vec<HighsInt> = vec![-1; num_total];
    let mut wxj_inc: Vec<HighsInt> = vec![0; num_total];
    let mut jxj_inc: Vec<HighsInt> = vec![-1; num_total];
    let mut txj_dec = vec![-theta_inf; num_total];
    let mut axj_dec = vec![0.0; num_total];
    let mut ixj_dec: Vec<HighsInt> = vec![-1; num_total];
    let mut wxj_dec: Vec<HighsInt> = vec![0; num_total];
    let mut jxj_dec: Vec<HighsInt> = vec![-1; num_total];
    let mut tci_inc = vec![theta_inf; num_row];
    let mut aci_inc = vec![0.0; num_row];
    let mut jci_inc: Vec<HighsInt> = vec![-1; num_row];
    let mut tci_dec = vec![-theta_inf; num_row];
    let mut aci_dec = vec![0.0; num_row];
    let mut jci_dec: Vec<HighsInt> = vec![-1; num_row];

    for j in 0..num_total {
        if n_flag[j] == 0 {
            continue;
        }
        column.clear();
        use_lp.a_matrix_.collect_aj(&mut column, j as HighsInt, 1.0);
        let expected_density = ekk_instance.info_.col_aq_density;
        ekk_instance.nla_for(use_lp).ftran(&mut column, expected_density, None);
        let mut n_work = 0usize;
        for k in 0..column.count as usize {
            let i_row = column.index[k] as usize;
            let alpha = column.array[i_row];
            if alpha.abs() > tol_a {
                i_work[n_work] = i_row;
                d_work[n_work] = alpha;
                n_work += 1;
            }
        }
        let mut myt_inc = theta_inf;
        let mut myt_dec = -theta_inf;
        let mut myk_inc: Option<usize> = None;
        let mut myk_dec: Option<usize> = None;
        for k in 0..n_work {
            let i = i_work[k];
            let alpha = d_work[k];
            let theta_inc = (if alpha < 0.0 { dxi_inc[i] } else { dxi_dec[i] }) / -alpha;
            let theta_dec = (if alpha > 0.0 { dxi_inc[i] } else { dxi_dec[i] }) / -alpha;
            if myt_inc > theta_inc {
                myt_inc = theta_inc;
                myk_inc = Some(k);
            }
            if myt_dec < theta_dec {
                myt_dec = theta_dec;
                myk_dec = Some(k);
            }
        }
        if let Some(k) = myk_inc {
            let i = i_work[k];
            let alpha = d_work[k];
            ixj_inc[j] = i as HighsInt;
            axj_inc[j] = alpha;
            txj_inc[j] = (if alpha < 0.0 { dxi_inc[i] } else { dxi_dec[i] }) / -alpha;
            wxj_inc[j] = if alpha < 0.0 { 1 } else { -1 };
        }
        if let Some(k) = myk_dec {
            let i = i_work[k];
            let alpha = d_work[k];
            ixj_dec[j] = i as HighsInt;
            axj_dec[j] = alpha;
            txj_dec[j] = (if alpha > 0.0 { dxi_inc[i] } else { dxi_dec[i] }) / -alpha;
            wxj_dec[j] = if alpha > 0.0 { 1 } else { -1 };
        }
        let myd_inc = ddj_inc[j];
        let myd_dec = ddj_dec[j];
        for k in 0..n_work {
            let i = i_work[k];
            let alpha = d_work[k];
            let theta_inc = (if alpha < 0.0 { myd_inc } else { myd_dec }) / -alpha;
            let theta_dec = (if alpha > 0.0 { myd_inc } else { myd_dec }) / -alpha;
            if tci_inc[i] > theta_inc {
                tci_inc[i] = theta_inc;
                aci_inc[i] = alpha;
                jci_inc[i] = j as HighsInt;
            }
            if tci_dec[i] < theta_dec {
                tci_dec[i] = theta_dec;
                aci_dec[i] = alpha;
                jci_dec[i] = j as HighsInt;
            }
        }
    }

    for j in 0..num_total {
        if n_flag[j] != 0 {
            if n_move[j] == 1 {
                let value = value_[j] + txj_inc[j];
                if ixj_inc[j] != -1 && value <= upper_[j] {
                    jxj_inc[j] = b_index[ixj_inc[j] as usize];
                } else if value > upper_[j] {
                    jxj_inc[j] = j as HighsInt;
                }
            }
            if n_move[j] == -1 {
                let value = value_[j] + txj_dec[j];
                if ixj_dec[j] != -1 && value >= lower_[j] {
                    jxj_dec[j] = b_index[ixj_dec[j] as usize];
                } else if value < lower_[j] {
                    jxj_dec[j] = j as HighsInt;
                }
            }
            if lower_[j] == -h_inf && upper_[j] == h_inf {
                if ixj_inc[j] != -1 {
                    jxj_dec[j] = b_index[ixj_inc[j] as usize];
                    jxj_inc[j] = jxj_dec[j];
                }
                if ixj_dec[j] != -1 {
                    jxj_dec[j] = b_index[ixj_dec[j] as usize];
                    jxj_inc[j] = jxj_dec[j];
                }
            }
        }
    }

    let mut c_up_c = vec![0.0; num_total];
    let mut c_dn_c = vec![0.0; num_total];
    let mut c_up_f = vec![0.0; num_total];
    let mut c_dn_f = vec![0.0; num_total];
    let mut c_up_e: Vec<HighsInt> = vec![0; num_total];
    let mut c_dn_e: Vec<HighsInt> = vec![0; num_total];
    let mut c_up_l: Vec<HighsInt> = vec![0; num_total];
    let mut c_dn_l: Vec<HighsInt> = vec![0; num_total];

    let sign_of = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
    for j in 0..num_col {
        if n_flag[j] != 0 {
            let value = value_[j];
            let vsign = sign_of(value);
            if ddj_inc[j] != h_inf {
                c_up_c[j] = cost_[j] + ddj_inc[j];
                c_up_f[j] = objective + sense * poss_inf_product(ddj_inc[j], value);
                c_up_e[j] = j as HighsInt;
                c_up_l[j] = jxj_dec[j];
            } else {
                c_up_c[j] = h_inf;
                c_up_f[j] = objective + sense * inf_product(vsign);
                c_up_e[j] = -1;
                c_up_l[j] = -1;
            }
            if ddj_dec[j] != h_inf {
                c_dn_c[j] = cost_[j] + ddj_dec[j];
                c_dn_f[j] = objective + sense * poss_inf_product(ddj_dec[j], value);
                c_dn_e[j] = j as HighsInt;
                c_dn_l[j] = jxj_inc[j];
            } else {
                // As in the C++, this branch writes the "up" arrays
                c_up_c[j] = -h_inf;
                c_up_f[j] = objective - sense * inf_product(vsign);
                c_up_e[j] = -1;
                c_up_l[j] = -1;
            }
        }
    }
    for i in 0..num_row {
        if (b_index[i] as usize) < num_col {
            let j = b_index[i] as usize;
            let value = xi[i];
            let vsign = sign_of(value);
            if jci_inc[i] != -1 {
                c_up_c[j] = cost_[j] + tci_inc[i];
                c_up_f[j] = objective + sense * poss_inf_product(tci_inc[i], value);
                let je = jci_inc[i] as usize;
                c_up_e[j] = je as HighsInt;
                c_up_l[j] = if n_move[je] > 0 { jxj_inc[je] } else { jxj_dec[je] };
            } else {
                c_up_c[j] = h_inf;
                c_up_f[j] = objective + sense * inf_product(vsign);
                c_up_e[j] = -1;
                c_up_l[j] = -1;
            }
            if jci_dec[i] != -1 {
                c_dn_c[j] = cost_[j] + tci_dec[i];
                c_dn_f[j] = objective + sense * poss_inf_product(tci_dec[i], value);
                let je = jci_dec[i] as usize;
                c_dn_e[j] = je as HighsInt;
                c_dn_l[j] = if n_move[je] > 0 { jxj_inc[je] } else { jxj_dec[je] };
            } else {
                c_dn_c[j] = -h_inf;
                c_dn_f[j] = objective - sense * inf_product(vsign);
                c_dn_e[j] = -1;
                c_dn_l[j] = -1;
            }
        }
    }

    let mut b_up_b = vec![0.0; num_total];
    let mut b_dn_b = vec![0.0; num_total];
    let mut b_up_f = vec![0.0; num_total];
    let mut b_dn_f = vec![0.0; num_total];
    let mut b_up_e: Vec<HighsInt> = vec![0; num_total];
    let mut b_dn_e: Vec<HighsInt> = vec![0; num_total];
    let mut b_up_l: Vec<HighsInt> = vec![0; num_total];
    let mut b_dn_l: Vec<HighsInt> = vec![0; num_total];
    for j in 0..num_total {
        if n_flag[j] == 0 {
            continue;
        }
        if lower_[j] == -h_inf && upper_[j] == h_inf {
            b_up_b[j] = h_inf;
            b_up_f[j] = objective;
            b_up_e[j] = -1;
            b_up_l[j] = -1;
            b_dn_b[j] = -h_inf;
            b_dn_f[j] = objective;
            b_dn_e[j] = -1;
            b_dn_l[j] = -1;
            continue;
        }
        let dualv = dj[j];
        let dsign = sign_of(dualv);
        if ixj_inc[j] != -1 {
            let i = ixj_inc[j] as usize;
            b_up_b[j] = value_[j] + txj_inc[j];
            b_up_f[j] = objective + sense * poss_inf_product(txj_inc[j], dualv);
            b_up_e[j] = if wxj_inc[j] > 0 { jci_inc[i] } else { jci_dec[i] };
            b_up_l[j] = b_index[i];
        } else {
            b_up_b[j] = h_inf;
            b_up_f[j] = objective + sense * inf_product(dsign);
            b_up_e[j] = -1;
            b_up_l[j] = -1;
        }
        if value_[j] != upper_[j] && b_up_b[j] > upper_[j] {
            b_up_b[j] = upper_[j];
            debug_assert!(lower_[j] > -kHighsInf);
            b_up_f[j] = objective + sense * (upper_[j] - lower_[j]) * dualv;
            b_up_e[j] = j as HighsInt;
            b_up_l[j] = j as HighsInt;
        }
        if ixj_dec[j] != -1 {
            let i = ixj_dec[j] as usize;
            b_dn_b[j] = value_[j] + txj_dec[j];
            b_dn_f[j] = objective + sense * poss_inf_product(txj_dec[j], dualv);
            b_dn_e[j] = if wxj_dec[j] > 0 { jci_inc[i] } else { jci_dec[i] };
            b_dn_l[j] = b_index[i];
        } else {
            b_dn_b[j] = -h_inf;
            b_dn_f[j] = objective - sense * inf_product(dsign);
            b_dn_e[j] = -1;
            b_dn_l[j] = -1;
        }
        if value_[j] != lower_[j] && b_dn_b[j] < lower_[j] {
            b_dn_b[j] = lower_[j];
            debug_assert!(upper_[j] < kHighsInf);
            b_dn_f[j] = objective + sense * (lower_[j] - upper_[j]) * dualv;
            b_dn_e[j] = j as HighsInt;
            b_dn_l[j] = j as HighsInt;
        }
    }

    for i in 0..num_row {
        for dir in [-1, 1] {
            let j = b_index[i] as usize;
            let j_in = if dir == -1 { jci_inc[i] } else { jci_dec[i] };
            let a_in = if dir == -1 { aci_inc[i] } else { aci_dec[i] };
            let (newx, newf, j_enter, j_leave);
            if j_in != -1 {
                let jin = j_in as usize;
                let jmove = n_move[jin] as HighsInt;
                let i_out = if jmove > 0 { ixj_inc[jin] } else { ixj_dec[jin] };
                let j_out = if jmove > 0 { jxj_inc[jin] } else { jxj_dec[jin] };
                let w_out = if jmove > 0 { wxj_inc[jin] } else { wxj_dec[jin] };
                let tt = if jmove > 0 { txj_inc[jin] } else { txj_dec[jin] };
                if j_out == j_in {
                    let delta = jmove as f64 * (upper_[jin] - lower_[jin]);
                    newx = xi[i] - delta * a_in;
                    newf = objective + sense * delta * dual_[jin];
                    j_enter = j_in;
                    j_leave = j_out;
                } else if j_out != -1 {
                    let io = i_out as usize;
                    let delta = if w_out > 0 { dxi_inc[io] } else { dxi_dec[io] };
                    let a_out = if jmove > 0 { axj_inc[jin] } else { axj_dec[jin] };
                    newx = xi[i] + delta * a_in / a_out;
                    newf = objective + sense * tt * dual_[jin];
                    j_enter = j_in;
                    j_leave = j_out;
                } else {
                    newx = if dir == -1 { lower_[j] } else { upper_[j] };
                    newf = objective;
                    j_enter = -1;
                    j_leave = -1;
                }
            } else {
                newx = xi[i];
                newf = objective;
                j_enter = -1;
                j_leave = -1;
            }
            if dir == -1 {
                b_dn_b[j] = newx;
                b_dn_f[j] = newf;
                b_dn_e[j] = j_enter;
                b_dn_l[j] = j_leave;
            } else {
                b_up_b[j] = newx;
                b_up_f[j] = newf;
                b_up_e[j] = j_enter;
                b_up_l[j] = j_leave;
            }
        }
    }

    for j in 0..num_col {
        if c_up_c[j].abs() < h_tt {
            c_up_c[j] = 0.0;
        }
        if c_dn_c[j].abs() < h_tt {
            c_dn_c[j] = 0.0;
        }
        if b_up_b[j].abs() < h_tt {
            b_up_b[j] = 0.0;
        }
        if b_dn_b[j].abs() < h_tt {
            b_dn_b[j] = 0.0;
        }
    }
    for j in num_col..num_total {
        if b_up_b[j].abs() < h_tt {
            b_up_b[j] = 0.0;
        }
        if b_dn_b[j].abs() < h_tt {
            b_dn_b[j] = 0.0;
        }
    }

    if sense > 0.0 {
        ranging.col_cost_up.value_ = c_up_c;
        ranging.col_cost_dn.value_ = c_dn_c;
        ranging.col_cost_up.objective_ = c_up_f;
        ranging.col_cost_dn.objective_ = c_dn_f;
        ranging.col_cost_up.in_var_ = c_up_e;
        ranging.col_cost_dn.in_var_ = c_dn_e;
        ranging.col_cost_up.ou_var_ = c_up_l;
        ranging.col_cost_dn.ou_var_ = c_dn_l;
    } else {
        ranging.col_cost_up.value_ = c_dn_c;
        ranging.col_cost_dn.value_ = c_up_c;
        ranging.col_cost_up.objective_ = c_dn_f;
        ranging.col_cost_dn.objective_ = c_up_f;
        ranging.col_cost_up.in_var_ = c_dn_e;
        ranging.col_cost_dn.in_var_ = c_up_e;
        ranging.col_cost_up.ou_var_ = c_dn_l;
        ranging.col_cost_dn.ou_var_ = c_up_l;
        for v in ranging.col_cost_up.value_.iter_mut() {
            *v = -*v;
        }
        for v in ranging.col_cost_dn.value_.iter_mut() {
            *v = -*v;
        }
    }
    ranging.col_bound_up.value_ = b_up_b[..num_col].to_vec();
    ranging.col_bound_dn.value_ = b_dn_b[..num_col].to_vec();
    ranging.col_bound_up.objective_ = b_up_f[..num_col].to_vec();
    ranging.col_bound_dn.objective_ = b_dn_f[..num_col].to_vec();
    ranging.col_bound_up.in_var_ = b_up_e[..num_col].to_vec();
    ranging.col_bound_dn.in_var_ = b_dn_e[..num_col].to_vec();
    ranging.col_bound_up.ou_var_ = b_up_l[..num_col].to_vec();
    ranging.col_bound_dn.ou_var_ = b_dn_l[..num_col].to_vec();
    ranging.row_bound_up.value_ = b_dn_b[num_col..].iter().map(|v| -v).collect();
    ranging.row_bound_dn.value_ = b_up_b[num_col..].iter().map(|v| -v).collect();
    ranging.row_bound_up.objective_ = b_dn_f[num_col..].to_vec();
    ranging.row_bound_dn.objective_ = b_up_f[num_col..].to_vec();
    ranging.row_bound_up.in_var_ = b_dn_e[num_col..].to_vec();
    ranging.row_bound_dn.in_var_ = b_up_e[num_col..].to_vec();
    ranging.row_bound_up.ou_var_ = b_dn_l[num_col..].to_vec();
    ranging.row_bound_dn.ou_var_ = b_up_l[num_col..].to_vec();
    ranging.valid = true;

    if options.log_dev_level != 0 {
        write_ranging_file(
            &mut std::io::stdout(),
            use_lp,
            solver_object.highs_info_.objective_function_value,
            solver_object.basis_,
            solver_object.solution_,
            ranging,
            kSolutionStylePretty,
        );
    }
    HighsStatus::kOk
}

/// `%-10.4g`
fn g10(v: f64) -> String {
    format!("{:<10}", c_format_g(v, 4))
}

/// Output errors are ignored, as the C++ ignores those of fprintf.
pub fn write_ranging_file(
    file: &mut dyn Write,
    lp: &HighsLp,
    objective_function_value: f64,
    basis: &HighsBasis,
    solution: &HighsSolution,
    ranging: &HighsRanging,
    style: HighsInt,
) {
    if !ranging.valid {
        let _ = write!(file, "None\n");
        return;
    }
    let _ = write!(file, "Valid\n");
    debug_assert!(lp.col_names_.len() == lp.num_col_ as usize);
    debug_assert!(lp.row_names_.len() == lp.num_row_ as usize);
    let pretty = style == kSolutionStylePretty;
    let tol = kRangingValueToStringTolerance;
    let objective = highs_double_to_string(objective_function_value, tol);
    let _ = write!(file, "Objective {}\n", objective);
    if pretty {
        let _ = write!(
            file,
            "\n                                            Cost ranging\nColumn Status  DownObj    Down                  Value                 Up         UpObj      Name\n"
        );
    } else {
        let _ = write!(file, "\n# Cost ranging\n");
    }
    let raw = |file: &mut dyn Write, name: &str, dn_obj: f64, dn_val: f64, up_val: f64, up_obj: f64| {
        let _ = write!(
            file,
            "{} {} {} {} {}\n",
            name,
            highs_double_to_string(dn_obj, tol),
            highs_double_to_string(dn_val, tol),
            highs_double_to_string(up_val, tol),
            highs_double_to_string(up_obj, tol)
        );
    };
    for i_col in 0..lp.num_col_ as usize {
        let name = &lp.col_names_[i_col];
        if pretty {
            let _ = write!(
                file,
                "{:>6}   {:>4}  {} {}            {}            {} {} {}\n",
                i_col,
                status_to_string(basis.col_status[i_col], lp.col_lower_[i_col], lp.col_upper_[i_col]),
                g10(ranging.col_cost_dn.objective_[i_col]),
                g10(ranging.col_cost_dn.value_[i_col]),
                g10(lp.col_cost_[i_col]),
                g10(ranging.col_cost_up.value_[i_col]),
                g10(ranging.col_cost_up.objective_[i_col]),
                name
            );
        } else {
            raw(
                file,
                name,
                ranging.col_cost_dn.objective_[i_col],
                ranging.col_cost_dn.value_[i_col],
                ranging.col_cost_up.value_[i_col],
                ranging.col_cost_up.objective_[i_col],
            );
        }
    }
    if pretty {
        let _ = write!(
            file,
            "\n                                            Bound ranging\nColumn Status  DownObj    Down       Lower      Value      Upper      Up         UpObj      Name\n"
        );
    } else {
        let _ = write!(file, "\n# Bound ranging\n# Columns\n");
    }
    for i_col in 0..lp.num_col_ as usize {
        let name = &lp.col_names_[i_col];
        if pretty {
            let _ = write!(
                file,
                "{:>6}   {:>4}  {} {} {} {} {} {} {} {}\n",
                i_col,
                status_to_string(basis.col_status[i_col], lp.col_lower_[i_col], lp.col_upper_[i_col]),
                g10(ranging.col_bound_dn.objective_[i_col]),
                g10(ranging.col_bound_dn.value_[i_col]),
                g10(lp.col_lower_[i_col]),
                g10(solution.col_value[i_col]),
                g10(lp.col_upper_[i_col]),
                g10(ranging.col_bound_up.value_[i_col]),
                g10(ranging.col_bound_up.objective_[i_col]),
                name
            );
        } else {
            raw(
                file,
                name,
                ranging.col_bound_dn.objective_[i_col],
                ranging.col_bound_dn.value_[i_col],
                ranging.col_bound_up.value_[i_col],
                ranging.col_bound_up.objective_[i_col],
            );
        }
    }
    if pretty {
        let _ = write!(
            file,
            "                                            Bound ranging\n   Row Status  DownObj    Down       Lower      Value      Upper      Up         UpObj      Name\n"
        );
    } else {
        let _ = write!(file, "# Rows\n");
    }
    for i_row in 0..lp.num_row_ as usize {
        let name = &lp.row_names_[i_row];
        if pretty {
            let _ = write!(
                file,
                "{:>6}   {:>4}  {} {} {} {} {} {} {} {}\n",
                i_row,
                status_to_string(basis.row_status[i_row], lp.row_lower_[i_row], lp.row_upper_[i_row]),
                g10(ranging.row_bound_dn.objective_[i_row]),
                g10(ranging.row_bound_dn.value_[i_row]),
                g10(lp.row_lower_[i_row]),
                g10(solution.row_value[i_row]),
                g10(lp.row_upper_[i_row]),
                g10(ranging.row_bound_up.value_[i_row]),
                g10(ranging.row_bound_up.objective_[i_row]),
                name
            );
        } else {
            raw(
                file,
                name,
                ranging.row_bound_dn.objective_[i_row],
                ranging.row_bound_dn.value_[i_row],
                ranging.row_bound_up.value_[i_row],
                ranging.row_bound_up.objective_[i_row],
            );
        }
    }
}
