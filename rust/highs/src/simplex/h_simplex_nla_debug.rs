//! Port of `highs/simplex/HSimplexNlaDebug.cpp`, and of
//! `HSimplexNla::debugCheckData` from `highs/simplex/HSimplexNla.cpp`.
use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::{
    kHighsDebugLevelCheap, kHighsDebugLevelCostly, kHighsDebugLevelExpensive, HighsDebugStatus, HighsLogType,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::simplex::h_simplex_nla::{g11_4, HSimplexNla};
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;

const kResidualLargeError: f64 = 1e-8;
const kSolveLargeError: f64 = 1e-8;
fn k_residual_excessive_error() -> f64 {
    kResidualLargeError.sqrt()
}
fn k_solve_excessive_error() -> f64 {
    kSolveLargeError.sqrt()
}

impl HSimplexNla {
    pub fn debug_check_data(&self, message: &str) -> HighsDebugStatus {
        // SAFETY: see the struct
        let options = unsafe { &*self.options_ };
        if options.highs_debug_level < kHighsDebugLevelCheap {
            return HighsDebugStatus::kOk;
        }
        let lp = unsafe { &*self.lp_ };
        let scale_status = if self.scale_.is_null() { "NULL" } else { "non-NULL" };
        let mut check_lp: HighsLp = lp.clone();
        let factor_a_start = self.factor_.get_a_start();
        let factor_a_index = self.factor_.get_a_index();
        let factor_a_value = self.factor_.get_a_value();

        if self.scale_.is_null() {
            let error0_found = factor_a_start != lp.a_matrix_.start_.as_ptr();
            let error1_found = factor_a_index != lp.a_matrix_.index_.as_ptr();
            let error2_found = factor_a_value != lp.a_matrix_.value_.as_ptr();
            let error_found = error0_found || error1_found || error2_found;
            if error_found {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::kError,
                    &format!(
                        "CheckNlaData: ({message}) scale_ is {scale_status} lp_ - factor_ matrix pointer errors\n"
                    ),
                );
                if error0_found {
                    println!(
                        "a_matrix_.start_ pointer error: {:?} vs {:?}",
                        factor_a_start,
                        lp.a_matrix_.start_.as_ptr()
                    );
                }
                if error1_found {
                    println!("a_matrix_.index pointer error");
                }
                if error2_found {
                    println!("a_matrix_.value pointer error");
                }
                debug_assert!(!error_found);
                return HighsDebugStatus::kLogicalError;
            }
        } else {
            check_lp.apply_scale();
        }
        // SAFETY: the factor's matrix has num_col_ + 1 starts and numNz entries
        let at_start = |i: HighsInt| unsafe { *factor_a_start.add(i as usize) };
        let at_index = |i: HighsInt| unsafe { *factor_a_index.add(i as usize) };
        let at_value = |i: HighsInt| unsafe { *factor_a_value.add(i as usize) };
        let mut error_col: HighsInt = -1;
        for i_col in 0..check_lp.num_col_ + 1 {
            if check_lp.a_matrix_.start_[i_col as usize] != at_start(i_col) {
                error_col = i_col;
                break;
            }
        }
        let error_found = error_col >= 0;
        if error_found {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "CheckNlaData: ({message}) scale_ is {scale_status} check_lp.a_matrix_.start_ != factor_Astart for col {} ({} != {})\n",
                    error_col,
                    check_lp.a_matrix_.start_[error_col as usize],
                    at_start(error_col)
                ),
            );
            debug_assert!(!error_found);
            return HighsDebugStatus::kLogicalError;
        }
        let nnz = check_lp.num_nz();
        let mut error_el: HighsInt = -1;
        for i_el in 0..nnz {
            if check_lp.a_matrix_.index_[i_el as usize] != at_index(i_el) {
                error_el = i_el;
                break;
            }
        }
        let error_found = error_el >= 0;
        if error_found {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "CheckNlaData: ({message}) scale_ is {scale_status} check_lp.a_matrix_.index_ != factor_Aindex for el {} ({} != {})\n",
                    error_el,
                    check_lp.a_matrix_.index_[error_el as usize],
                    at_index(error_el)
                ),
            );
            debug_assert!(!error_found);
            return HighsDebugStatus::kLogicalError;
        }
        for i_el in 0..nnz {
            if check_lp.a_matrix_.value_[i_el as usize] != at_value(i_el) {
                error_el = i_el;
                break;
            }
        }
        let error_found = error_el >= 0;
        if error_found {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "CheckNlaData: ({message}) scale_ is {scale_status} check_lp.a_matrix_.value_ != factor_Avalue for el {} ({} != {})\n",
                    error_el,
                    c_format_g(check_lp.a_matrix_.value_[error_el as usize], 6),
                    c_format_g(at_value(error_el), 6)
                ),
            );
            debug_assert!(!error_found);
            return HighsDebugStatus::kLogicalError;
        }
        HighsDebugStatus::kOk
    }

    /// alt_debug_level: -1 for the options' level
    pub fn debug_check_invert(&self, message: &str, alt_debug_level: HighsInt) -> HighsDebugStatus {
        // SAFETY: see the struct
        let options = unsafe { &*self.options_ };
        let lp = unsafe { &*self.lp_ };
        let use_debug_level = if alt_debug_level >= 0 { alt_debug_level } else { options.highs_debug_level };
        if use_debug_level < kHighsDebugLevelCostly {
            return HighsDebugStatus::kNotChecked;
        }
        let force = alt_debug_level > options.highs_debug_level;
        if force {
            highs_log_dev(&options.log_options, HighsLogType::kInfo, "CheckNlaINVERT:   Forcing debug\n");
        }

        let mut return_status;
        let num_row = lp.num_row_;
        let num_col = lp.num_col_;
        let a_matrix_start = &lp.a_matrix_.start_;
        let a_matrix_index = &lp.a_matrix_.index_;
        let a_matrix_value = &lp.a_matrix_.value_;
        debug_assert!(num_row == lp.a_matrix_.num_row_);
        debug_assert!(num_col == lp.a_matrix_.num_col_);
        let report = options.log_dev_level != 0;

        highs_log_dev(&options.log_options, HighsLogType::kInfo, &format!("\nCheckINVERT: {message}\n"));

        let mut column = HVector::default();
        let mut rhs = HVector::default();
        column.setup(num_row);
        rhs.setup(num_row);
        let mut residual: HVector;
        let mut expected_density = 1.0;

        let report_basis = options.log_dev_level > 1 && num_row < 20;
        {
            // Solve for a random solution
            let mut random = HighsRandom::new(1);
            // Solve Bx=b
            column.clear();
            rhs.clear();
            column.count = -1;
            if report_basis {
                highs_log_dev(&options.log_options, HighsLogType::kInfo, "Basis:");
            }
            for i_row in 0..num_row {
                rhs.index[rhs.count as usize] = i_row;
                rhs.count += 1;
                let value = random.fraction();
                column.array[i_row as usize] = value;
                let i_col = self.basic_index_at(i_row);
                if report_basis {
                    highs_log_dev(&options.log_options, HighsLogType::kInfo, &format!(" {:1}", i_col));
                }
                if i_col < num_col {
                    for i_el in a_matrix_start[i_col as usize]..a_matrix_start[i_col as usize + 1] {
                        let index = a_matrix_index[i_el as usize];
                        rhs.array[index as usize] += value * a_matrix_value[i_el as usize];
                    }
                } else {
                    let index = i_col - num_col;
                    debug_assert!(index < num_row);
                    rhs.array[index as usize] += value;
                }
            }
            if report_basis {
                highs_log_dev(&options.log_options, HighsLogType::kInfo, "\n");
            }
            residual = rhs.clone();
            self.ftran(&mut rhs, expected_density, None);
            return_status = self.debug_report_invert_solution_error(false, &column, &rhs, &mut residual, force);
        }

        {
            // Solve B^Tx=b
            rhs.clear();
            for i_row in 0..num_row {
                rhs.index[rhs.count as usize] = i_row;
                rhs.count += 1;
                let i_col = self.basic_index_at(i_row);
                if i_col < num_col {
                    for i_el in a_matrix_start[i_col as usize]..a_matrix_start[i_col as usize + 1] {
                        rhs.array[i_row as usize] +=
                            column.array[a_matrix_index[i_el as usize] as usize] * a_matrix_value[i_el as usize];
                    }
                } else {
                    rhs.array[i_row as usize] += column.array[(i_col - num_col) as usize];
                }
            }
            residual = rhs.clone();
            self.btran(&mut rhs, expected_density, None);
            return_status = self.debug_report_invert_solution_error(true, &column, &rhs, &mut residual, force);
        }

        if use_debug_level < kHighsDebugLevelExpensive {
            return return_status;
        }

        expected_density = 0.0;
        let mut inverse_error_norm = 0.0f64;
        let mut residual_error_norm = 0.0f64;
        {
            // Solve BX=B
            let check_col: HighsInt = -1;
            for i_row in 0..num_row {
                let i_col = self.basic_index_at(i_row);
                column.clear();
                column.pack_flag = true;
                if i_col < num_col {
                    for k in a_matrix_start[i_col as usize]..a_matrix_start[i_col as usize + 1] {
                        let index = a_matrix_index[k as usize];
                        column.array[index as usize] = a_matrix_value[k as usize];
                        column.index[column.count as usize] = index;
                        column.count += 1;
                    }
                } else {
                    let index = i_col - num_col;
                    column.array[index as usize] = 1.0;
                    column.index[column.count as usize] = index;
                    column.count += 1;
                }
                let report_col = report && i_row == check_col;
                if report_col {
                    self.report_array("Check col before FTRAN", &column, true);
                }
                let mut residual = column.clone();
                self.ftran(&mut column, expected_density, None);
                if report_col {
                    self.report_array("Check col after  FTRAN", &column, true);
                }
                let mut inverse_col_error_norm = 0.0f64;
                for lc_i_row in 0..num_row {
                    let ck_value = if lc_i_row == i_row { 1.0 } else { 0.0 };
                    let inverse_error = (column.array[lc_i_row as usize] - ck_value).abs();
                    inverse_col_error_norm = inverse_error.max(inverse_col_error_norm);
                }
                if report_col {
                    highs_log_dev(
                        &options.log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "CheckINVERT: Basic column {:2} = {:2} has inverse error {}\n",
                            i_row,
                            i_col,
                            g11_4(inverse_col_error_norm)
                        ),
                    );
                }
                inverse_error_norm = inverse_col_error_norm.max(inverse_error_norm);
                let residual_col_error_norm = self.debug_invert_residual_error(false, &column, &mut residual);
                residual_error_norm = residual_col_error_norm.max(residual_error_norm);
            }
            return_status =
                self.debug_report_invert_solution_error_norms("inverse", false, inverse_error_norm, residual_error_norm, force);
        }

        {
            // Solve B^TX=B^T
            let check_row: HighsInt = -2;
            inverse_error_norm = 0.0;
            residual_error_norm = 0.0;
            for i_row in 0..num_row {
                column.clear();
                column.pack_flag = true;
                for i_col in 0..num_row {
                    let i_var = self.basic_index_at(i_col);
                    if i_var < num_col {
                        for k in a_matrix_start[i_var as usize]..a_matrix_start[i_var as usize + 1] {
                            if a_matrix_index[k as usize] == i_row {
                                column.array[i_col as usize] = a_matrix_value[k as usize];
                                break;
                            }
                        }
                    } else if i_var == num_col + i_row {
                        column.array[i_col as usize] = 1.0;
                    }
                }
                for i_col in 0..num_row {
                    if column.array[i_col as usize] != 0.0 {
                        column.index[column.count as usize] = i_col;
                        column.count += 1;
                    }
                }
                let report_row = report && i_row == check_row;
                if report_row {
                    self.report_array("Check col before BTRAN", &column, true);
                }
                let mut residual = column.clone();
                self.btran(&mut column, expected_density, None);
                if report_row {
                    self.report_array("Check col after  BTRAN", &column, true);
                }
                let mut inverse_col_error_norm = 0.0f64;
                for lc_i_row in 0..num_row {
                    let value = column.array[lc_i_row as usize];
                    let ck_value = if lc_i_row == i_row { 1.0 } else { 0.0 };
                    let inverse_error = (value - ck_value).abs();
                    inverse_col_error_norm = inverse_error.max(inverse_col_error_norm);
                }
                if report_row {
                    highs_log_dev(
                        &options.log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "CheckINVERT: Basis matrix row {:2} has inverse error {}\n",
                            i_row,
                            g11_4(inverse_col_error_norm)
                        ),
                    );
                }
                inverse_error_norm = inverse_col_error_norm.max(inverse_error_norm);
                let residual_col_error_norm = self.debug_invert_residual_error(true, &column, &mut residual);
                residual_error_norm = residual_col_error_norm.max(residual_error_norm);
            }
            return_status =
                self.debug_report_invert_solution_error_norms("inverse", true, inverse_error_norm, residual_error_norm, force);
        }
        return_status
    }

    pub fn debug_invert_residual_error(&self, transposed: bool, solution: &HVector, residual: &mut HVector) -> f64 {
        // SAFETY: see the struct
        let lp = unsafe { &*self.lp_ };
        let num_row = lp.num_row_;
        let num_col = lp.num_col_;
        let a_matrix_start = &lp.a_matrix_.start_;
        let a_matrix_index = &lp.a_matrix_.index_;
        let a_matrix_value = &lp.a_matrix_.value_;
        if transposed {
            for i_row in 0..num_row {
                let i_col = self.basic_index_at(i_row);
                if i_col < num_col {
                    for i_el in a_matrix_start[i_col as usize]..a_matrix_start[i_col as usize + 1] {
                        let index = a_matrix_index[i_el as usize];
                        let value = solution.array[index as usize];
                        residual.array[i_row as usize] -= value * a_matrix_value[i_el as usize];
                    }
                } else {
                    let index = i_col - num_col;
                    let value = solution.array[index as usize];
                    residual.array[i_row as usize] -= value;
                }
            }
        } else {
            for i_row in 0..num_row {
                let value = solution.array[i_row as usize];
                let i_col = self.basic_index_at(i_row);
                if i_col < num_col {
                    for i_el in a_matrix_start[i_col as usize]..a_matrix_start[i_col as usize + 1] {
                        let index = a_matrix_index[i_el as usize];
                        residual.array[index as usize] -= value * a_matrix_value[i_el as usize];
                    }
                } else {
                    let index = i_col - num_col;
                    residual.array[index as usize] -= value;
                }
            }
        }
        let mut residual_error_norm = 0.0f64;
        for i_row in 0..num_row as usize {
            let residual_error = residual.array[i_row].abs();
            residual_error_norm = residual_error.max(residual_error_norm);
        }
        residual_error_norm
    }

    pub fn debug_report_invert_solution_error(
        &self,
        transposed: bool,
        true_solution: &HVector,
        solution: &HVector,
        residual: &mut HVector,
        force: bool,
    ) -> HighsDebugStatus {
        // SAFETY: see the struct
        let num_row = unsafe { (*self.lp_).num_row_ };
        let mut solve_error_norm = 0.0f64;
        for i_row in 0..num_row as usize {
            let solve_error = (solution.array[i_row] - true_solution.array[i_row]).abs();
            solve_error_norm = solve_error.max(solve_error_norm);
        }
        let residual_error_norm = self.debug_invert_residual_error(transposed, solution, residual);
        self.debug_report_invert_solution_error_norms(
            "random solution",
            transposed,
            solve_error_norm,
            residual_error_norm,
            force,
        )
    }

    /// The C++ overload of debugReportInvertSolutionError from norms
    pub fn debug_report_invert_solution_error_norms(
        &self,
        source: &str,
        transposed: bool,
        solve_error_norm: f64,
        residual_error_norm: f64,
        force: bool,
    ) -> HighsDebugStatus {
        // SAFETY: see the struct
        let options = unsafe { &*self.options_ };
        let mut value_adjective;
        let mut report_level;
        let mut return_status = HighsDebugStatus::kOk;
        let type_ = if transposed { "transposed " } else { "" };
        if solve_error_norm != 0.0 {
            if solve_error_norm > k_solve_excessive_error() {
                value_adjective = "Excessive";
                report_level = HighsLogType::kError;
            } else if solve_error_norm > kSolveLargeError {
                value_adjective = "Large";
                report_level = HighsLogType::kWarning;
            } else {
                value_adjective = "Small";
                report_level = HighsLogType::kInfo;
            }
            if force {
                report_level = HighsLogType::kInfo;
            }
            highs_log_dev(
                &options.log_options,
                report_level,
                &format!(
                    "CheckINVERT:   {:<9} ({:>9}) norm for {}{} solve error\n",
                    value_adjective,
                    c_format_g(solve_error_norm, 4),
                    type_,
                    source
                ),
            );
        }
        if residual_error_norm != 0.0 {
            if residual_error_norm > k_residual_excessive_error() {
                value_adjective = "Excessive";
                report_level = HighsLogType::kError;
                return_status = HighsDebugStatus::kError;
            } else if residual_error_norm > kResidualLargeError {
                value_adjective = "Large";
                report_level = HighsLogType::kWarning;
                return_status = HighsDebugStatus::kWarning;
            } else {
                value_adjective = "Small";
                report_level = HighsLogType::kInfo;
            }
            if force {
                report_level = HighsLogType::kInfo;
            }
            highs_log_dev(
                &options.log_options,
                report_level,
                &format!(
                    "CheckINVERT:   {:<9} ({:>9}) norm for {}{} residual error\n",
                    value_adjective,
                    c_format_g(residual_error_norm, 4),
                    type_,
                    source
                ),
            );
        }
        return_status
    }
}
