//! Port of `highs/lp_data/HighsInterface.cpp`.

// Signature added by api-checks for TestRunData; the api thread owns this file.
impl crate::lp_data::h_struct::HighsProfiling {
    pub fn initialize(&mut self, subsolver_profiling: bool, mip_profiling: bool) {
        use crate::lp_data::h_const::*;
        use crate::lp_data::h_struct::HighsProfilingRecord;
        self.num_profiling_clock_ = kToPresolveSolvePostsolve as _;
        self.name = vec![String::new(); self.num_profiling_clock_ as usize];
        self.name[kPresolveTime as usize] = "Presolve".to_string();
        self.name[kSolveTime as usize] = "Solve".to_string();
        self.name[kPostsolveTime as usize] = "Postsolve".to_string();
        // Now add clocks if performing subsolver profiling
        self.sub_solver_ = subsolver_profiling;
        if self.sub_solver_ {
            self.num_profiling_clock_ = kToSubSolver as _;
            self.name.resize(self.num_profiling_clock_ as usize, String::new());
            self.name[kSubSolverDuSimplexBasis as usize] = "Du simplex (basis)".to_string();
            self.name[kSubSolverDuSimplexNoBasis as usize] = "Du simplex (no basis)".to_string();
            self.name[kSubSolverPrSimplexBasis as usize] = "Pr simplex (basis)".to_string();
            self.name[kSubSolverPrSimplexNoBasis as usize] = "Pr simplex (no basis)".to_string();
            self.name[kSubSolverHipo as usize] = "HiPO".to_string();
            self.name[kSubSolverIpx as usize] = "IPX".to_string();
            self.name[kSubSolverHipoAc as usize] = "HiPO (AC)".to_string();
            self.name[kSubSolverIpxAc as usize] = "IPX (AC)".to_string();
            self.name[kSubSolverPdlp as usize] = "PDLP".to_string();
            self.name[kSubSolverQpAsm as usize] = "QP ASM".to_string();
            self.name[kSubSolverMip as usize] = "MIP".to_string();
            self.name[kSubSolverSubMip as usize] = "Sub-MIP".to_string();
        }
        // Now add clocks if also performing MIP profiling
        // Cannot perform MIP profiling without subsolver profiling
        if mip_profiling {
            debug_assert!(subsolver_profiling);
        }
        self.mip_ = subsolver_profiling && mip_profiling;
        if self.mip_ {
            self.num_profiling_clock_ = crate::mip::mip_timer::kToMipClock as _;
            self.name.resize(self.num_profiling_clock_ as usize, String::new());
            crate::mip::mip_timer::initialise_mip_profiling_names(&mut self.name);
        }
        let n = self.num_profiling_clock_ as usize;
        let thread_record = HighsProfilingRecord { num_call: vec![0; n], run_time: vec![0.0; n], start_time: vec![1.0; n] };
        let num_thread = self.num_thread();
        debug_assert!(num_thread > 0);
        self.submip = vec![0; num_thread as usize];
        self.record = vec![thread_record.clone(); num_thread as usize];
        self.submip_record = vec![thread_record; num_thread as usize];
        self.initialized = true;
    }

    pub fn clear(&mut self) {
        self.multi_threaded = true;
        self.model_name_ = String::new();
        self.sub_solver_ = false;
        self.mip_ = false;
        self.num_profiling_clock_ = -1;
        self.name.clear();
        self.submip.clear();
        self.record.clear();
        self.submip_record.clear();
        self.initialized = false;
    }
}

use crate::highs_api::highs::{Highs, LpTarget};
use crate::io::highs_io::{c_format_g, highs_int_to_plural, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsIllConditioning, HighsIllConditioningRecord, HighsUserScaleData};
use crate::lp_data::highs_iis::*;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

impl Highs {
    pub(crate) fn compute_ill_conditioning(&mut self, ill: &mut HighsIllConditioning, constraint: bool,
                                          method: HighsInt, bound: f64) -> HighsStatus {
        ill.record.clear();
        let mut conditioning = Highs::new();
        conditioning.set_option_value("output_flag", false);
        let mut basic = Vec::new();
        self.form_ill_conditioning_lp(&mut conditioning.model_.lp_, &mut basic, constraint, method, bound);
        let status = conditioning.run();
        let model_status = conditioning.model_status_;
        let view = if constraint { "Constraint" } else { "Column" };
        let log = |s: &str| highs_log_user(&self.options_.log_options, HighsLogType::kInfo, s);
        if status != HighsStatus::kOk || (method == 0 && model_status != HighsModelStatus::kOptimal)
            || (method == 1 && !matches!(model_status, HighsModelStatus::kOptimal | HighsModelStatus::kInfeasible)) {
            log(&format!("\n{view} view ill-conditioning analysis has failed\n"));
            return HighsStatus::kError;
        }
        if method == 1 && model_status == HighsModelStatus::kInfeasible {
            log(&format!("\n{view} view ill-conditioning bound of {} is insufficient for analysis: try {}\n",
                c_format_g(bound, 6), c_format_g(10. * bound, 6)));
            return HighsStatus::kOk;
        }
        let lp = &self.model_.lp_;
        let y = &conditioning.solution_.col_value[..lp.num_row_ as usize];
        let norm: f64 = y.iter().map(|v| v.abs()).sum();
        debug_assert!(norm > 0.);
        let measure = if method == 0 { conditioning.info_.objective_function_value }
            else { conditioning.solution_.row_value[conditioning.get_num_row() as usize - 1] } / norm;
        log(&format!("\n{view} view ill-conditioning analysis: 1-norm distance of basis matrix from singularity is estimated to be {}\n",
            c_format_g(measure, 6)));
        let mut abs_list = Vec::new();
        for (i, v) in y.iter().enumerate() {
            let abs_multiplier = v.abs() / norm;
            if abs_multiplier > 1e-6 { abs_list.push((abs_multiplier, i)); }
        }
        crate::util::std_algo::sort(&mut abs_list);
        for &(_, i) in abs_list.iter().rev() {
            ill.record.push(HighsIllConditioningRecord { index: i as HighsInt, multiplier: y[i] / norm });
        }
        let row_name = |r: usize| if lp.row_names_.len() == lp.num_row_ as usize { lp.row_names_[r].clone() } else { format!("R{r}") };
        let col_name = |c: usize| if lp.col_names_.len() == lp.num_col_ as usize { lp.col_names_[c].clone() } else { format!("C{c}") };
        let coefficient = |v: f64, first: bool| {
            if v.abs() < 1e-8 { return "+ 0".to_string(); }
            let sign = match (v < 0., first) { (true, true) => "-", (true, false) => "- ", (false, true) => "", (false, false) => "+ " };
            if (v.abs() - 1.).abs() < 1e-8 { sign.to_string() } else { format!("{sign}{} ", c_format_g(v.abs(), 6)) }
        };
        let matrix = &lp.a_matrix_;
        let mut index = vec![0; lp.num_col_ as usize];
        let mut value = vec![0.; index.len()];
        for record in &ill.record {
            let r = record.index as usize;
            let mut line = format!("(Mu={})", c_format_g(record.multiplier, 6));
            if constraint {
                let mut nz = 0;
                matrix.get_row(record.index, &mut nz, &mut index, &mut value);
                line += &format!("{}: ", row_name(r));
                let (lo, hi) = (lp.row_lower_[r], lp.row_upper_[r]);
                if lo > -kHighsInf && lo != hi { line += &format!("{} <= ", c_format_g(lo, 6)); }
                for k in 0..nz as usize {
                    line += &coefficient(value[k], k == 0);
                    line += &format!("{} ", col_name(index[k] as usize));
                    if line.len() > 72 && k + 1 < nz as usize {
                        log(&format!("{line}\n"));
                        line = "  ".into();
                    }
                }
                if hi < kHighsInf {
                    line += if lo == hi { "= " } else { "<= " };
                    line += &c_format_g(hi, 6);
                }
            } else if basic[r] < lp.num_col_ {
                let c = basic[r] as usize;
                line += &format!("{}: ", col_name(c));
                let start = matrix.start_[c] as usize;
                let end = matrix.start_[c + 1] as usize;
                for k in start..end {
                    if k > start && line != "  " { line += " | "; }
                    line += &coefficient(matrix.value_[k], true);
                    line += &row_name(matrix.index_[k] as usize);
                    if line.len() > 72 && k + 1 < end {
                        log(&format!("{line} | \n"));
                        line = "  ".into();
                    }
                }
            } else {
                line += &format!("Slack_{}: ", row_name((basic[r] - lp.num_col_) as usize));
            }
            log(&format!("{line}\n"));
        }
        HighsStatus::kOk
    }

    // formIllConditioningLp0 and formIllConditioningLp1 share the basis block.
    fn form_ill_conditioning_lp(&mut self, lp: &mut crate::lp_data::highs_lp::HighsLp, basic: &mut Vec<HighsInt>,
                                constraint: bool, method: HighsInt, bound: f64) {
        let original = &mut self.model_.lp_;
        let n = original.num_row_;
        let normalization = if method == 0 { n } else { 3 * n };
        lp.row_lower_ = vec![0.; normalization as usize];
        lp.row_lower_.push(1.);
        lp.row_upper_ = lp.row_lower_.clone();
        if method != 0 {
            debug_assert!(bound > 0.);
            lp.row_lower_.push(-kHighsInf);
            lp.row_upper_.push(bound);
        }
        let a = &mut original.a_matrix_;
        a.ensure_colwise();
        let m = &mut lp.a_matrix_;
        for col in 0..original.num_col_ + n {
            if col < original.num_col_ {
                let c = col as usize;
                if self.basis_.col_status[c] != HighsBasisStatus::kBasic { continue; }
                let range = a.start_[c] as usize..a.start_[c + 1] as usize;
                m.index_.extend_from_slice(&a.index_[range.clone()]);
                m.value_.extend_from_slice(&a.value_[range]);
            } else {
                let row = col - original.num_col_;
                if self.basis_.row_status[row as usize] != HighsBasisStatus::kBasic { continue; }
                m.index_.push(row);
                m.value_.push(-1.);
            }
            let k = basic.len() as HighsInt;
            basic.push(col);
            if method != 0 { lp.col_names_.push(format!("y_{k}")); }
            lp.col_cost_.push(0.);
            lp.col_lower_.push(-kHighsInf);
            lp.col_upper_.push(kHighsInf);
            if !constraint {
                if method != 0 {
                    m.index_.push(n + k);
                    m.value_.push(1.);
                }
                m.index_.push(normalization);
                m.value_.push(1.);
            }
            m.start_.push(m.index_.len() as HighsInt);
        }
        debug_assert_eq!(basic.len(), n as usize);
        if constraint {
            if method != 0 {
                for i in 0..n {
                    m.index_.push(i);
                    m.value_.push(1.);
                    m.start_.push(m.index_.len() as HighsInt);
                }
                m.start_.resize(3 * n as usize + 1, m.index_.len() as HighsInt);
            }
            m.index_.extend(0..n);
            m.value_.resize(m.index_.len(), 1.);
            m.start_.push(m.index_.len() as HighsInt);
            m.num_row_ = n;
            m.num_col_ = normalization + 1;
            m.ensure_rowwise();
            m.format_ = MatrixFormat::kColwise;
        }
        if method != 0 {
            for (offset, names) in [(n, ["u", "w"]), (0, ["s", "t"])] {
                for i in 0..n {
                    for (name, sign) in names.into_iter().zip([-1., 1.]) {
                        lp.col_names_.push(format!("{name}_{i}"));
                        lp.col_cost_.push(0.);
                        lp.col_lower_.push(0.);
                        lp.col_upper_.push(kHighsInf);
                        m.index_.extend([offset + i, if offset == n { 2 * n + i } else { 3 * n + 1 }]);
                        m.value_.extend([sign, 1.]);
                        m.start_.push(m.index_.len() as HighsInt);
                    }
                }
            }
        }
        for i in 0..n {
            for (name, sign) in [("IfsPlus", -1.), ("IfsMinus", 1.)] {
                if method != 0 { lp.col_names_.push(format!("{name}_{i}")); }
                lp.col_cost_.push(1.);
                lp.col_lower_.push(0.);
                lp.col_upper_.push(kHighsInf);
                m.index_.push(if method == 0 { i } else { 2 * n + i });
                m.value_.push(if method == 0 { -sign } else { sign });
                m.start_.push(m.index_.len() as HighsInt);
            }
        }
        lp.num_col_ = lp.col_cost_.len() as HighsInt;
        lp.num_row_ = lp.row_lower_.len() as HighsInt;
        m.num_col_ = lp.num_col_;
        m.num_row_ = lp.num_row_;
    }

    pub(crate) fn get_iis_interface(&mut self) -> HighsStatus {
        use HighsModelStatus::*;
        let lp = &self.model_.lp_;
        if matches!(self.model_status_, kOptimal | kUnbounded) {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
                "Calling Highs::getIis for a model that is known to be feasible\n");
            self.iis_.clear();
            self.iis_.valid_ = true;
            self.iis_.status_ = kIisModelStatusFeasible;
        }
        if self.iis_.valid_ { return self.get_iis_interface_return(HighsStatus::kOk); }
        self.iis_.clear();
        if self.iis_.trivial(lp, &self.options_) { return self.get_iis_interface_return(HighsStatus::kOk); }
        if lp.num_row_ == 0 {
            self.iis_.valid_ = true;
            return self.get_iis_interface_return(HighsStatus::kOk);
        }
        if self.iis_.row_value_bounds(lp, &self.options_) || self.options_.iis_strategy == kIisStrategyLight as HighsInt {
            return self.get_iis_interface_return(HighsStatus::kOk);
        }
        self.iis_.clear();
        let options = self.options_.clone();
        let active = self.callback_.active.clone();
        for (i, &enabled) in active.iter().enumerate() {
            let kind = i as i32;
            if enabled != 0 && kind != kCallbackLogging && kind != kCallbackSimplexInterrupt {
                self.stop_callback(kind);
            }
        }
        self.zero_all_clocks();
        self.set_option_value("time_limit", options.iis_time_limit);
        self.set_option_value("simplex_iteration_limit", kHighsIInf);
        self.set_option_value("objective_bound", kHighsInf);
        self.set_option_value("allow_unbounded_or_infeasible", false);
        if matches!(self.model_status_, kNotset | kIterationLimit | kObjectiveBound | kInterrupt | kTimeLimit | kUnboundedOrInfeasible) {
            let name = self.model_status_to_string(self.model_status_);
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
                &format!("Model status is {name}. Resolving to establish infeasibility before computing IIS\n\n"));
            let time = self.get_run_time();
            let iterations = self.info_.simplex_iteration_count;
            self.optimize_model();
            let elapsed = self.get_run_time() - time;
            self.iis_.info_.update(elapsed, self.info_.simplex_iteration_count - iterations);
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "\n");
        }
        let strategy = options.iis_strategy;
        let status = match self.model_status_ {
            kOptimal | kUnbounded => {
                highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Model became feasible\n");
                self.iis_.valid_ = true;
                self.iis_.status_ = kIisModelStatusFeasible;
                self.iis_.strategy_ = strategy;
                HighsStatus::kOk
            }
            kTimeLimit => {
                highs_log_user(&self.options_.log_options, HighsLogType::kError, "Time limit reached prior to establishing infeasibility\n");
                self.iis_.status_ = kIisModelStatusTimeLimit;
                self.iis_.strategy_ = strategy;
                HighsStatus::kError
            }
            kInfeasible => {
                // The C++ ray option is disabled, even for kIisStrategyFromRay.
                let mut status = HighsStatus::kOk;
                if strategy & kIisStrategyFromLp as HighsInt != 0 {
                    status = self.elasticity_filter(-1.0, -1.0, 1.0, None, None, None, true);
                }
                if strategy & kIisStrategyIrreducible as HighsInt != 0 {
                    if !self.iis_.valid_ || self.iis_.status_ != kIisModelStatusReducible {
                        self.iis_.valid_ = true;
                        self.iis_.status_ = kIisModelStatusReducible;
                        self.iis_.row_index_.extend(0..self.model_.lp_.num_row_);
                    }
                    self.model_.lp_.a_matrix_.ensure_colwise();
                    status = self.iis_.deduce(&self.model_.lp_, &self.options_, &self.callback_, &self.basis_);
                }
                status
            }
            _ => {
                let name = self.model_status_to_string(self.model_status_);
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    &format!("Can not compute IIS for a model with status {name}\n"));
                self.iis_.strategy_ = strategy;
                HighsStatus::kError
            }
        };
        self.options_ = options;
        for (i, &enabled) in active.iter().enumerate() {
            if enabled != 0 { self.start_callback(i as i32); }
        }
        self.get_iis_interface_return(status)
    }

    fn get_iis_interface_return(&mut self, status: HighsStatus) -> HighsStatus {
        let iis = &mut self.iis_;
        if status == HighsStatus::kError {
            iis.report_final(&self.options_);
            return status;
        }
        if iis.status_ >= kIisModelStatusTimeLimit { self.model_status_ = HighsModelStatus::kInfeasible; }
        let lp = &self.model_.lp_;
        if !iis.col_index_.is_empty() || !iis.row_index_.is_empty() {
            let mut opts = self.options_.clone();
            opts.time_limit = kHighsInf;
            opts.simplex_iteration_limit = kHighsIInf;
            opts.objective_bound = kHighsInf;
            iis.set_lp(lp);
            if !iis.lp_data_ok(lp, &opts) {
                iis.report_final(&self.options_);
                return HighsStatus::kError;
            }
            if !iis.lp_ok(&opts) {
                iis.valid_ = false;
                if iis.status_ != kIisModelStatusTimeLimit { iis.status_ = kIisModelStatusUnknown; }
                iis.report_final(&self.options_);
                return HighsStatus::kWarning;
            }
        }
        iis.set_status(lp);
        let ok = iis.index_status_ok(lp);
        iis.report_final(&self.options_);
        if ok { status } else { HighsStatus::kError }
    }

    pub(crate) fn elasticity_filter(
        &mut self, global_lower: f64, global_upper: f64, global_rhs: f64,
        local_lower: Option<&[f64]>, local_upper: Option<&[f64]>, local_rhs: Option<&[f64]>, get_iis: bool,
    ) -> HighsStatus {
        let lp = &self.model_.lp_;
        let name = lp.model_name_.clone();
        let status = self.model_status_;
        let sense = lp.sense_;
        let (n, m) = (lp.num_col_, lp.num_row_);
        let cost = lp.col_cost_.clone();
        let lower = lp.col_lower_.clone();
        let upper = lp.col_upper_.clone();
        let integrality = lp.integrality_.clone();
        let mut iis = self.iis_.clone();
        self.invalidate_solver_data();
        self.pass_model_name(&format!("{name}_elastic"));
        self.change_cols_cost_by_range(0, n - 1, &vec![0.0; n as usize]);
        self.change_objective_sense(ObjSense::kMinimize);
        let relax = self.options_.iis_strategy & kIisStrategyRelaxation as HighsInt != 0;
        if get_iis && self.model_.lp_.is_mip() && relax {
            self.change_cols_integrality_by_range(0, n - 1, &vec![HighsVarType::kContinuous; n as usize]);
        }

        // Replace each relaxed column bound by a row with one or two nonnegative slacks.
        if local_lower.is_some() || global_lower >= 0.0 || local_upper.is_some() || global_upper >= 0.0 {
            let (mut lo, mut up) = (lower.clone(), upper.clone());
            let (mut row_lo, mut row_up) = (Vec::new(), Vec::new());
            let (mut starts, mut indices, mut values) = (vec![0], Vec::new(), Vec::new());
            let (mut costs, mut col_names, mut row_names) = (Vec::new(), Vec::new(), Vec::new());
            let names = &self.model_.lp_.col_names_;
            for i in 0..n as usize {
                if lower[i] <= -kHighsInf && upper[i] >= kHighsInf { continue; }
                let l = local_lower.map_or(global_lower, |p| p[i]);
                if l < 0.0 && upper[i] >= kHighsInf { continue; }
                let u = local_upper.map_or(global_upper, |p| p[i]);
                if lower[i] <= -kHighsInf && u < 0.0 { continue; }
                row_lo.push(lower[i]);
                row_up.push(upper[i]);
                if !names.is_empty() { row_names.push(format!("row_{i}_{}_erow", names[i])); }
                indices.push(i as HighsInt);
                values.push(1.0);
                if lower[i] > -kHighsInf && l >= 0.0 {
                    if !names.is_empty() { col_names.push(format!("col_{i}_{}_lower", names[i])); }
                    lo[i] = -kHighsInf;
                    indices.push(n + costs.len() as HighsInt);
                    values.push(1.0);
                    costs.push(l);
                }
                if upper[i] < kHighsInf && u >= 0.0 {
                    if !names.is_empty() { col_names.push(format!("col_{i}_{}_upper", names[i])); }
                    up[i] = kHighsInf;
                    indices.push(n + costs.len() as HighsInt);
                    values.push(-1.0);
                    costs.push(u);
                }
                starts.push(indices.len() as HighsInt);
            }
            self.change_cols_bounds_by_range(0, n - 1, &lo, &up);
            let count = costs.len();
            self.add_cols(count as HighsInt, &costs, &vec![0.0; count], &vec![kHighsInf; count], 0, &[], &[], &[]);
            self.add_rows(row_lo.len() as HighsInt, &row_lo, &row_up, indices.len() as HighsInt, &starts, &indices, &values);
            for (i, name) in col_names.iter().enumerate() { self.pass_col_name(n + i as HighsInt, name); }
            for (i, name) in row_names.iter().enumerate() { self.pass_row_name(m + i as HighsInt, name); }
        }

        let offset = self.model_.lp_.num_col_;
        let mut rows = Vec::new();
        let mut signs = Vec::new();
        if local_rhs.is_some() || global_rhs >= 0.0 {
            let lp = &self.model_.lp_;
            let (mut costs, mut names) = (Vec::new(), Vec::new());
            for i in 0..m as usize {
                let penalty = local_rhs.map_or(global_rhs, |p| p[i]);
                if penalty < 0.0 { continue; }
                if lp.row_lower_[i] > -kHighsInf {
                    rows.push(i as HighsInt);
                    if !lp.row_names_.is_empty() { names.push(format!("row_{i}_{}_lower", lp.row_names_[i])); }
                    signs.push(1.0);
                    costs.push(penalty);
                }
                if lp.row_upper_[i] < kHighsInf {
                    rows.push(i as HighsInt);
                    if !lp.row_names_.is_empty() { names.push(format!("row_{i}_{}_upper", lp.row_names_[i])); }
                    signs.push(-1.0);
                    costs.push(penalty);
                }
            }
            let count = costs.len();
            let starts: Vec<_> = (0..=count as HighsInt).collect();
            self.add_cols(count as HighsInt, &costs, &vec![0.0; count], &vec![kHighsInf; count], count as HighsInt, &starts, &rows, &signs);
            for (i, name) in names.iter().enumerate() { self.pass_col_name(offset + i as HighsInt, name); }
        }
        if get_iis {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
                "Running elasticity filter to identify an infeasible subset of rows\n");
            iis.report_iteration(&self.options_, 0, 0, true);
        }
        self.iis_.clear();
        let result = self.solve_elastic_lp(&mut iis, get_iis, n, m, offset, &rows, &signs);
        let objective = self.info_.objective_function_value;
        self.delete_rows_by_range(m, self.model_.lp_.num_row_ - 1);
        self.delete_cols_by_range(n, self.model_.lp_.num_col_ - 1);
        self.basis_.valid = false;
        self.change_cols_cost_by_range(0, n - 1, &cost);
        self.change_objective_sense(sense);
        self.change_cols_bounds_by_range(0, n - 1, &lower, &upper);
        if relax && !integrality.is_empty() { self.change_cols_integrality_by_range(0, n - 1, &integrality); }
        self.pass_model_name(&name);
        self.invalidate_solver_data();
        if result == HighsStatus::kOk {
            self.model_.lp_.a_matrix_.product_quad(&mut self.solution_.row_value, &self.solution_.col_value, -1);
            self.solution_.value_valid = true;
            self.info_.objective_function_value = objective;
            crate::lp_data::highs_solution::get_kkt_failures(
                &self.options_, &self.model_, &self.solution_, &self.basis_, &mut self.info_, None, false,
            );
            self.info_.valid = true;
        }
        self.model_status_ = status;
        self.iis_ = iis;
        result
    }

    fn solve_elastic_lp(&mut self, iis: &mut HighsIis, get_iis: bool, n: HighsInt, m: HighsInt,
                        offset: HighsInt, rows: &[HighsInt], signs: &[f64]) -> HighsStatus {
        let mut pass = 0;
        let mut row_set = std::collections::BTreeSet::new();
        loop {
            let output = std::mem::replace(&mut self.options_.output_flag, false);
            let log_output = std::mem::replace(&mut self.options_.log_options.output_flag, false);
            let time = self.get_run_time();
            let iterations = self.info_.simplex_iteration_count;
            let result = self.optimize_model();
            iis.info_.update(self.get_run_time() - time, self.info_.simplex_iteration_count - iterations);
            self.options_.output_flag = output;
            self.options_.log_options.output_flag = log_output;
            if result != HighsStatus::kOk {
                iis.status_ = if self.model_status_ == HighsModelStatus::kTimeLimit { kIisModelStatusTimeLimit } else { kIisModelStatusUnknown };
                iis.valid_ = false;
                if get_iis { highs_log_user(&self.options_.log_options, HighsLogType::kError, "Elasticity filter solve failed\n"); }
                return HighsStatus::kError;
            }
            if pass == 0 {
                iis.valid_ = true;
                iis.status_ = if self.info_.objective_function_value > 0.0 { kIisModelStatusReducible } else { kIisModelStatusFeasible };
                if !get_iis { return HighsStatus::kOk; }
            } else {
                let terminate = self.model_status_ == HighsModelStatus::kInfeasible;
                iis.report_iteration(&self.options_, pass, row_set.len() as HighsInt, terminate);
                if terminate { break; }
            }
            pass += 1;
            let mut fixed = 0;
            for col in n..self.model_.lp_.num_col_ {
                if self.solution_.col_value[col as usize] > self.options_.primal_feasibility_tolerance {
                    self.change_col_bounds(col, 0.0, 0.0);
                    fixed += 1;
                    if col >= offset { row_set.insert(rows[(col - offset) as usize]); }
                }
            }
            if fixed == 0 {
                iis.status_ = kIisModelStatusFeasible;
                iis.report_iteration(&self.options_, pass, row_set.len() as HighsInt, true);
                break;
            }
        }
        let lp = &self.model_.lp_;
        for (i, &row) in rows.iter().enumerate() {
            if lp.col_upper_[offset as usize + i] == 0.0 && iis.row_index_.last() != Some(&row) {
                iis.row_index_.push(row);
            }
        }
        iis.valid_ = true;
        iis.strategy_ = self.options_.iis_strategy;
        if iis.status_ == kIisModelStatusFeasible {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Elasticity filter failed to reproduce infeasibility\n");
            return HighsStatus::kOk;
        }
        highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
            &format!("Elasticity filter after {pass} passes found an infeasible subset of {} rows\n", row_set.len()));
        let mut position = vec![-1; m as usize];
        for (i, &row) in iis.row_index_.iter().enumerate() { position[row as usize] = i as HighsInt; }
        let mut nonzero = vec![false; n as usize];
        let a = &lp.a_matrix_;
        if a.is_colwise() {
            for col in 0..n as usize {
                for p in a.start_[col]..a.start_[col + 1] {
                    if position[a.index_[p as usize] as usize] >= 0 { nonzero[col] = true; }
                }
            }
        } else {
            for &row in &iis.row_index_ {
                for p in a.start_[row as usize]..a.start_[row as usize + 1] {
                    nonzero[a.index_[p as usize] as usize] = true;
                }
            }
        }
        for (col, &used) in nonzero.iter().enumerate() {
            if !used { continue; }
            iis.col_index_.push(col as HighsInt);
            iis.col_bound_.push(match (lp.col_lower_[col] > -kHighsInf, lp.col_upper_[col] < kHighsInf) {
                (true, true) => kIisBoundStatusBoxed as HighsInt,
                (true, false) => kIisBoundStatusLower as HighsInt,
                (false, true) => kIisBoundStatusUpper as HighsInt,
                (false, false) => kIisBoundStatusFree as HighsInt,
            });
        }
        iis.row_bound_ = vec![-1; iis.row_index_.len()];
        for (i, &row) in rows.iter().enumerate() {
            if lp.col_upper_[offset as usize + i] == 0.0 {
                let bound = &mut iis.row_bound_[position[row as usize] as usize];
                *bound = if *bound != -1 { kIisBoundStatusBoxed as HighsInt } else if signs[i] > 0.0 { kIisBoundStatusLower as HighsInt } else { kIisBoundStatusUpper as HighsInt };
            }
        }
        HighsStatus::kOk
    }

    pub fn report_model_stats(&self) {
        let lp = &self.model_.lp_;
        let hessian = &self.model_.hessian_;
        let log_options = &self.options_.log_options;
        if !self.options_.output_flag {
            return;
        }
        let mut num_integer: HighsInt = 0;
        let mut num_binary: HighsInt = 0;
        let mut num_semi_continuous: HighsInt = 0;
        let mut num_semi_integer: HighsInt = 0;
        for i_col in 0..lp.integrality_.len() {
            match lp.integrality_[i_col] {
                HighsVarType::kInteger => {
                    num_integer += 1;
                    if lp.col_lower_[i_col] == 0.0 && lp.col_upper_[i_col] == 1.0 {
                        num_binary += 1;
                    }
                }
                HighsVarType::kSemiContinuous => num_semi_continuous += 1,
                HighsVarType::kSemiInteger => num_semi_integer += 1,
                _ => {}
            }
        }
        let non_continuous = num_integer + num_semi_continuous + num_semi_integer != 0;
        let problem_type = if self.model_.is_qp() {
            if non_continuous { "MIQP" } else { "QP" }
        } else if non_continuous {
            "MIP"
        } else {
            "LP"
        };
        let a_num_nz = lp.a_matrix_.num_nz();
        let q_num_nz = if hessian.dim_ > 0 { hessian.num_nz() } else { 0 };
        if self.options_.log_dev_level != 0 {
            crate::highs_log_dev!(log_options, HighsLogType::kInfo, "{:<4}      : {}\n", problem_type, lp.model_name_);
            crate::highs_log_dev!(log_options, HighsLogType::kInfo, "Rows      : {}\n", lp.num_row_);
            crate::highs_log_dev!(log_options, HighsLogType::kInfo, "Cols      : {}\n", lp.num_col_);
            if q_num_nz != 0 {
                crate::highs_log_dev!(log_options, HighsLogType::kInfo, "Matrix Nz : {}\n", a_num_nz);
                crate::highs_log_dev!(log_options, HighsLogType::kInfo, "Hessian Nz: {}\n", q_num_nz);
            } else {
                crate::highs_log_dev!(log_options, HighsLogType::kInfo, "Nonzeros  : {}\n", a_num_nz);
            }
            if num_integer != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kInfo,
                    "Integer   : {} ({} binary)\n", num_integer, num_binary,
                );
            }
            if num_semi_continuous != 0 {
                crate::highs_log_dev!(log_options, HighsLogType::kInfo, "SemiConts : {}\n", num_semi_continuous);
            }
            if num_semi_integer != 0 {
                crate::highs_log_dev!(log_options, HighsLogType::kInfo, "SemiInt   : {}\n", num_semi_integer);
            }
        } else {
            let mut stats_line = problem_type.to_string();
            if !lp.model_name_.is_empty() {
                stats_line += &format!(" {}", lp.model_name_);
            }
            stats_line += &format!(
                " has {} row{}; {} col{}",
                lp.num_row_,
                highs_int_to_plural(lp.num_row_, false),
                lp.num_col_,
                highs_int_to_plural(lp.num_col_, false)
            );
            if q_num_nz != 0 {
                stats_line += &format!("; {} matrix nonzero{}", a_num_nz, highs_int_to_plural(a_num_nz, false));
                stats_line += &format!("; {} Hessian nonzero{}", q_num_nz, highs_int_to_plural(q_num_nz, false));
            } else {
                stats_line += &format!("; {} nonzero{}", a_num_nz, highs_int_to_plural(a_num_nz, false));
            }
            if hessian.is_oracle() {
                stats_line += "; Hessian as oracle";
            }
            if num_integer != 0 {
                stats_line += &format!(
                    "; {} integer variable{} ({} binary)",
                    num_integer,
                    highs_int_to_plural(num_integer, false),
                    num_binary
                );
            }
            if num_semi_continuous != 0 {
                stats_line += &format!(
                    "; {} semi-continuous variable{}",
                    num_semi_continuous,
                    highs_int_to_plural(num_semi_continuous, false)
                );
            }
            if num_semi_integer != 0 {
                stats_line +=
                    &format!("; {} semi-integer variable{}", num_semi_integer, highs_int_to_plural(num_semi_integer, false));
            }
            highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", stats_line));
        }
    }

    pub fn basis_for_solution(&mut self) -> HighsStatus {
        let lp = &self.model_.lp_;
        debug_assert!(!lp.is_mip() || self.options_.solve_relaxation);
        debug_assert!(self.solution_.value_valid);
        self.invalidate_basis();
        let lp = &self.model_.lp_;
        let tol = self.options_.primal_feasibility_tolerance;
        let mut num_basic: HighsInt = 0;
        let mut basis = HighsBasis::default();
        for i_col in 0..lp.num_col_ as usize {
            if (lp.col_lower_[i_col] - self.solution_.col_value[i_col]).abs() <= tol {
                basis.col_status.push(HighsBasisStatus::kLower);
            } else if (lp.col_upper_[i_col] - self.solution_.col_value[i_col]).abs() <= tol {
                basis.col_status.push(HighsBasisStatus::kUpper);
            } else {
                num_basic += 1;
                basis.col_status.push(HighsBasisStatus::kBasic);
            }
        }
        let num_basic_col = num_basic;
        for i_row in 0..lp.num_row_ as usize {
            if (lp.row_lower_[i_row] - self.solution_.row_value[i_row]).abs() <= tol {
                basis.row_status.push(HighsBasisStatus::kLower);
            } else if (lp.row_upper_[i_row] - self.solution_.row_value[i_row]).abs() <= tol {
                basis.row_status.push(HighsBasisStatus::kUpper);
            } else {
                num_basic += 1;
                basis.row_status.push(HighsBasisStatus::kBasic);
            }
        }
        let num_basic_row = num_basic - num_basic_col;
        crate::highs_log_dev!(
            &self.options_.log_options,
            HighsLogType::kInfo,
            "LP has {} rows and solution yields {} possible basic variables ({} / {}; {} / {})\n",
            lp.num_row_, num_basic, num_basic_col, lp.num_col_, num_basic_row, lp.num_row_,
        );
        self.set_basis(&basis, "")
    }

    pub fn zero_iteration_counts(&mut self) {
        self.info_.simplex_iteration_count = 0;
        self.info_.ipm_iteration_count = 0;
        self.info_.crossover_iteration_count = 0;
        self.info_.pdlp_iteration_count = 0;
        self.info_.qp_iteration_count = 0;
    }

    pub(crate) fn call_lp_kkt_check(&mut self, target: LpTarget, message: &str) {
        let lp = match target {
            LpTarget::Original => &self.model_.lp_,
            LpTarget::Reduced => &self.presolve_.data_.reduced_lp_,
        };
        crate::lp_data::highs_solution::lp_kkt_check(
            &mut self.model_status_,
            &mut self.info_,
            lp,
            &self.solution_,
            &self.basis_,
            &self.options_,
            message,
        );
    }

    pub fn handle_inf_cost(&mut self) -> HighsStatus {
        let log_options = &self.options_.log_options;
        let lp = &mut self.model_.lp_;
        if !lp.has_infinite_cost_ {
            return HighsStatus::kOk;
        }
        let inf_cost = self.options_.infinite_cost;
        for k in 0..2 {
            // Pass twice: first checking that infinite costs can be handled,
            // then handling them, so that model is unmodified if infinite
            // costs cannot be handled
            for i_col in 0..lp.num_col_ as usize {
                let cost = lp.col_cost_[i_col];
                if cost > -inf_cost && cost < inf_cost {
                    continue;
                }
                let mut lower = lp.col_lower_[i_col];
                let mut upper = lp.col_upper_[i_col];
                if lp.is_mip() && lp.integrality_[i_col] == HighsVarType::kInteger {
                    lower = lower.ceil();
                    upper = upper.floor();
                }
                let error = |what: &str, bound_name: &str, bound: f64| {
                    highs_log_user(
                        log_options,
                        HighsLogType::kError,
                        &format!(
                            "Cannot {} with a cost on variable {} of {} and {} bound of {}\n",
                            what,
                            i_col,
                            c_format_g(cost, 6),
                            bound_name,
                            c_format_g(bound, 6)
                        ),
                    );
                };
                if cost <= -inf_cost {
                    if lp.sense_ == ObjSense::kMinimize {
                        // Minimizing with -inf cost so try to fix at upper bound
                        if upper < kHighsInf {
                            if k != 0 {
                                lp.col_lower_[i_col] = upper;
                            }
                        } else {
                            error("minimize", "upper", upper);
                            return HighsStatus::kError;
                        }
                    } else if lower > -kHighsInf {
                        // Maximizing with -inf cost so try to fix at lower bound
                        if k != 0 {
                            lp.col_upper_[i_col] = lower;
                        }
                    } else {
                        error("maximize", "lower", lower);
                        return HighsStatus::kError;
                    }
                } else if lp.sense_ == ObjSense::kMinimize {
                    // Minimizing with inf cost so try to fix at lower bound
                    if lower > -kHighsInf {
                        if k != 0 {
                            lp.col_upper_[i_col] = lower;
                        }
                    } else {
                        error("minimize", "lower", lower);
                        return HighsStatus::kError;
                    }
                } else if upper < kHighsInf {
                    // Maximizing with inf cost so try to fix at upper bound
                    if k != 0 {
                        lp.col_lower_[i_col] = upper;
                    }
                } else {
                    error("maximize", "upper", upper);
                    return HighsStatus::kError;
                }
                if k != 0 {
                    lp.mods_.save_inf_cost_variable_index.push(i_col as HighsInt);
                    lp.mods_.save_inf_cost_variable_cost.push(cost);
                    lp.mods_.save_inf_cost_variable_lower.push(lower);
                    lp.mods_.save_inf_cost_variable_upper.push(upper);
                    lp.col_cost_[i_col] = 0.0;
                }
            }
        }
        // Infinite costs have been removed, but their presence in the
        // original model is known from mods.save_inf_cost_variable_*
        lp.has_infinite_cost_ = false;
        HighsStatus::kOk
    }

    pub fn restore_inf_cost(&mut self, return_status: &mut HighsStatus) {
        let lp = &mut self.model_.lp_;
        let basis = &mut self.basis_;
        let num_inf_cost = lp.mods_.save_inf_cost_variable_index.len();
        if num_inf_cost == 0 {
            return;
        }
        for ix in 0..num_inf_cost {
            let i_col = lp.mods_.save_inf_cost_variable_index[ix] as usize;
            let cost = lp.mods_.save_inf_cost_variable_cost[ix];
            let lower = lp.mods_.save_inf_cost_variable_lower[ix];
            let upper = lp.mods_.save_inf_cost_variable_upper[ix];
            let value = if self.solution_.value_valid { self.solution_.col_value[i_col] } else { 0.0 };
            if basis.valid {
                debug_assert!(basis.col_status[i_col] != HighsBasisStatus::kBasic);
                basis.col_status[i_col] =
                    if lp.col_lower_[i_col] == lower { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
            }
            debug_assert!(lp.col_cost_[i_col] == 0.0);
            if value != 0.0 {
                self.info_.objective_function_value += value * cost;
            }
            lp.col_cost_[i_col] = cost;
            lp.col_lower_[i_col] = lower;
            lp.col_upper_[i_col] = upper;
        }
        // Infinite costs have been reintroduced, so reset to true the flag
        // that was set false in handle_inf_cost
        lp.has_infinite_cost_ = true;
        if self.model_status_ == HighsModelStatus::kInfeasible {
            // Model is infeasible with the infinite cost variables fixed at
            // appropriate values, so model status cannot be determined
            self.model_status_ = HighsModelStatus::kUnknown;
            self.set_highs_model_status_and_clear_solution_and_basis(self.model_status_);
            *return_status = crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(self.model_status_);
        }
    }

    pub fn user_scale(&mut self, data: &mut HighsUserScaleData) -> HighsStatus {
        if self.options_.user_objective_scale == 0 && self.options_.user_bound_scale == 0 {
            return HighsStatus::kOk;
        }
        if self.model_.hessian_.is_oracle() {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kWarning,
                "Hessian is represented via an oracle, so user scaling cannot be applied\n",
            );
            return HighsStatus::kWarning;
        }
        crate::lp_data::highs_lp_utils::initialise_user_scale_data(&self.options_, data);
        if self.model_.is_mip() && !self.model_.is_qp() && !self.options_.solve_relaxation {
            let b = i64::from(data.user_bound_scale);
            let requested = i64::from(data.user_objective_scale);
            // MIP presolve and search use absolute tolerances on costs. Keep
            // both continuous (o) and integer (o + b) costs at least as large
            // as in the original model, without changing the bound scale.
            let o = requested.max(0).max(-b);
            if b.abs() > 1023 || o > 1023 || o + b > 1023 {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    "Cannot represent normalized MIP user scaling and its inverse\n");
                return HighsStatus::kError;
            }
            let scale = 2.0_f64.powi((o + b) as i32);
            if [self.model_.lp_.offset_, self.options_.objective_target, self.options_.mip_abs_gap]
                .into_iter().any(|value| value.is_finite() && !(value * scale).is_finite())
            {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    "Normalized MIP user scaling overflows the objective offset, target, or absolute gap\n");
                return HighsStatus::kError;
            }
            if o != requested {
                highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!(
                    "MIP: user_objective_scale {requested} raised to {o}, since MIP presolve and search use absolute tolerances on costs\n"));
            }
            data.user_objective_scale = o as HighsInt;
            if o == 0 && b == 0 {
                return HighsStatus::kOk;
            }
        }
        if self.user_scale_model(data) == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.user_scale_solution(data, false);
        data.applied = true;
        HighsStatus::kOk
    }

    pub fn user_unscale(&mut self, data: &mut HighsUserScaleData) -> HighsStatus {
        if !data.applied {
            return HighsStatus::kOk;
        }
        let mut status = HighsStatus::kOk;
        // Flip the scaling sign
        data.user_objective_scale *= -1;
        data.user_bound_scale *= -1;
        let mut unscale_status = self.user_scale_model(data);
        if unscale_status == HighsStatus::kError {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                "Unexpected error removing user scaling from the incumbent model\n",
            );
            debug_assert!(unscale_status != HighsStatus::kError);
        }
        let update_kkt = true;
        unscale_status = self.user_scale_solution(data, update_kkt);
        highs_log_user(
            &self.options_.log_options,
            HighsLogType::kInfo,
            &format!(
                "After solving the user-scaled model, the unscaled solution has objective value {}\n",
                c_format_g(self.info_.objective_function_value, 12)
            ),
        );
        if self.model_status_ == HighsModelStatus::kOptimal && unscale_status != HighsStatus::kOk {
            if self.info_.objective_gap_failed() {
                self.model_status_ = HighsModelStatus::kUnknown;
            }
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kWarning,
                "User scaled problem solved to optimality, but unscaled solution does not satisfy feasibility and optimality tolerances\n",
            );
            status = HighsStatus::kWarning;
        }
        status
    }

    pub fn user_scale_model(&mut self, data: &mut HighsUserScaleData) -> HighsStatus {
        use crate::lp_data::highs_lp_utils::{user_scale_lp, user_scale_status};
        use crate::model::highs_hessian_utils::user_scale_hessian;
        user_scale_lp(&mut self.model_.lp_, data, false);
        user_scale_hessian(&mut self.model_.hessian_, data, false);
        let return_status = user_scale_status(&self.options_.log_options, data);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        user_scale_lp(&mut self.model_.lp_, data, true);
        user_scale_hessian(&mut self.model_.hessian_, data, true);
        return_status
    }

    pub fn user_scale_solution(&mut self, data: &mut HighsUserScaleData, update_kkt: bool) -> HighsStatus {
        let return_status = HighsStatus::kOk;
        if data.user_objective_scale == 0 && data.user_bound_scale == 0 {
            return HighsStatus::kOk;
        }
        let objective_scale_value = 2.0f64.powf(data.user_objective_scale as f64);
        let bound_scale_value = 2.0f64.powf(data.user_bound_scale as f64);
        let lp = &self.model_.lp_;
        let has_integrality = !lp.integrality_.is_empty();
        if self.info_.primal_solution_status != kSolutionStatusNone && data.user_bound_scale != 0 {
            for i_col in 0..lp.num_col_ as usize {
                if has_integrality && lp.integrality_[i_col] != HighsVarType::kContinuous {
                    continue;
                }
                self.solution_.col_value[i_col] *= bound_scale_value;
            }
            for i_row in 0..lp.num_row_ as usize {
                self.solution_.row_value[i_row] *= bound_scale_value;
            }
        }
        if self.info_.dual_solution_status != kSolutionStatusNone && data.user_objective_scale != 0 {
            for i_col in 0..lp.num_col_ as usize {
                self.solution_.col_dual[i_col] *= objective_scale_value;
            }
            for i_row in 0..lp.num_row_ as usize {
                self.solution_.row_dual[i_row] *= objective_scale_value;
            }
        }
        if !update_kkt {
            return return_status;
        }
        self.info_.objective_function_value *= bound_scale_value * objective_scale_value;
        if has_integrality {
            self.info_.mip_dual_bound *= bound_scale_value * objective_scale_value;
        }
        // Check primal feasibility using the tolerance used when the
        // model was solved
        let saved_primal_feasibility_tolerance = self.options_.primal_feasibility_tolerance;
        if self.model_.is_mip() && !self.options_.solve_relaxation {
            self.options_.primal_feasibility_tolerance = self.options_.get_mip_primal_feasibility_tolerance();
        }
        crate::lp_data::highs_solution::get_kkt_failures(
            &self.options_,
            &self.model_,
            &self.solution_,
            &self.basis_,
            &mut self.info_,
            None,
            false,
        );
        self.options_.primal_feasibility_tolerance = saved_primal_feasibility_tolerance;
        if crate::lp_data::highs_solution::report_kkt_failures(
            &self.model_.lp_,
            &self.options_,
            &self.info_,
            "After removing user scaling",
        ) {
            HighsStatus::kWarning
        } else {
            return_status
        }
    }

    pub fn processed_bounds_finds_infeasibility(&mut self) -> bool {
        let log_options = self.options_.log_options.clone();
        let primal_feasibility_tolerance = self.options_.primal_feasibility_tolerance;
        let mip_feasibility_tolerance = self.options_.mip_feasibility_tolerance;
        let solve_relaxation = self.options_.solve_relaxation;
        let lp = &mut self.model_.lp_;

        let mut num_true_infeasible_bound: HighsInt = 0;
        let mut num_ok_infeasible_bound: HighsInt = 0;
        let has_integrality = !lp.integrality_.is_empty();
        let mut performed_inward_integer_rounding = false;
        let g = |v: f64| c_format_g(v, 6);
        let mut infeasible_bound_ok = |type_: &str,
                                       i_x: usize,
                                       lower: &mut f64,
                                       upper: &mut f64,
                                       performed_inward_integer_rounding: bool|
         -> bool {
            let range = *upper - *lower;
            debug_assert!(range < 0.0);
            if range >= 0.0 {
                return true;
            }
            if range > -primal_feasibility_tolerance {
                num_ok_infeasible_bound += 1;
                let report = num_ok_infeasible_bound <= 10;
                let integer_lower = *lower == (*lower + 0.5).floor();
                let integer_upper = *upper == (*upper + 0.5).floor();
                debug_assert!(!integer_lower || !integer_upper);
                if integer_lower {
                    if report {
                        highs_log_user(
                            &log_options,
                            HighsLogType::kInfo,
                            &format!(
                                "{} {} bounds [{}, {}] have infeasibility = {} so set upper bound to {}\n",
                                type_,
                                i_x,
                                g(*lower),
                                g(*upper),
                                g(range),
                                g(*lower)
                            ),
                        );
                    }
                    *upper = *lower;
                } else if integer_upper {
                    if report {
                        highs_log_user(
                            &log_options,
                            HighsLogType::kInfo,
                            &format!(
                                "{} {} bounds [{}, {}] have infeasibility = {} so set lower bound to {}\n",
                                type_,
                                i_x,
                                g(*lower),
                                g(*upper),
                                g(range),
                                g(*upper)
                            ),
                        );
                    }
                    *lower = *upper;
                } else {
                    let mid = 0.5 * (*lower + *upper);
                    if report {
                        highs_log_user(
                            &log_options,
                            HighsLogType::kInfo,
                            &format!(
                                "{} {} bounds [{}, {}] have infeasibility = {} so set both bounds to {}\n",
                                type_,
                                i_x,
                                g(*lower),
                                g(*upper),
                                g(range),
                                g(mid)
                            ),
                        );
                    }
                    *lower = mid;
                    *upper = mid;
                }
                return true;
            }
            num_true_infeasible_bound += 1;
            if num_true_infeasible_bound <= 10 {
                highs_log_user(
                    &log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "{} {} bounds [{}, {}] have excessive infeasibility = {}{}\n",
                        type_,
                        i_x,
                        g(*lower),
                        g(*upper),
                        g(range),
                        if performed_inward_integer_rounding { " after inward integer rounding" } else { "" }
                    ),
                );
            }
            false
        };

        let perform_inward_integer_rounding = !solve_relaxation;
        for i_col in 0..lp.num_col_ as usize {
            performed_inward_integer_rounding = false;
            let mut lower = lp.col_lower_[i_col];
            let mut upper = lp.col_upper_[i_col];
            if has_integrality {
                // Semi-variables cannot have inconsistent bounds
                if lp.integrality_[i_col] == HighsVarType::kSemiContinuous
                    || lp.integrality_[i_col] == HighsVarType::kSemiInteger
                {
                    continue;
                }
                if perform_inward_integer_rounding && lp.integrality_[i_col] == HighsVarType::kInteger {
                    let feastol = mip_feasibility_tolerance;
                    let integer_lower = (lower - feastol).ceil();
                    let integer_upper = (upper + feastol).floor();
                    debug_assert!(integer_lower >= lower - feastol);
                    debug_assert!(integer_upper <= upper + feastol);
                    performed_inward_integer_rounding = integer_lower > lower || integer_upper < upper;
                    lower = integer_lower;
                    upper = integer_upper;
                }
            }
            if lower > upper
                && infeasible_bound_ok("Column", i_col, &mut lower, &mut upper, performed_inward_integer_rounding)
            {
                lp.col_lower_[i_col] = lower;
                lp.col_upper_[i_col] = upper;
            }
        }
        performed_inward_integer_rounding = false;
        for i_row in 0..lp.num_row_ as usize {
            if lp.row_lower_[i_row] > lp.row_upper_[i_row] {
                let (mut lower, mut upper) = (lp.row_lower_[i_row], lp.row_upper_[i_row]);
                infeasible_bound_ok("Row", i_row, &mut lower, &mut upper, performed_inward_integer_rounding);
                lp.row_lower_[i_row] = lower;
                lp.row_upper_[i_row] = upper;
            }
        }
        if num_ok_infeasible_bound > 0 {
            highs_log_user(
                &log_options,
                HighsLogType::kInfo,
                &format!("Model has {} small inconsistent bound(s): rectified\n", num_ok_infeasible_bound),
            );
        }
        if num_true_infeasible_bound > 0 {
            highs_log_user(
                &log_options,
                HighsLogType::kInfo,
                &format!("Model has {} significant inconsistent bound(s): infeasible\n", num_true_infeasible_bound),
            );
        }
        num_true_infeasible_bound > 0
    }
}
