//! Port of `highs/util/HFactorRefactor.cpp`.
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::RefactorInfo;
use crate::util::h_factor::{FactorMatrix, HFactor};
use crate::util::h_factor_const::kReportLuBoth;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_type::HighsBool;

impl RefactorInfo {
    pub fn clear(&mut self) {
        self.use_ = false;
        self.build_synthetic_tick = 0.0;
        self.pivot_var.clear();
        self.pivot_row.clear();
        self.pivot_type.clear();
    }
}

impl HFactor {
    /// Rebuild using refactor information
    pub(crate) fn rebuild(&mut self, matrix: FactorMatrix<'_>, basic_index: &mut [HighsInt]) -> HighsInt {
        let report_lu = false;
        // Check that the refactorization information should be used
        debug_assert!(self.refactor_info_.use_);
        // 0. Clear L and U factor
        self.lu_clear();

        let num_row = self.num_row;
        self.nwork = 0;
        self.basis_matrix_num_el = 0;
        let mut stage = num_row;
        let mut rank_deficiency: HighsInt;
        let mut has_pivot: Vec<HighsBool> = vec![0; num_row as usize];
        // Take build_synthetic_tick from the refactor info so that this
        // refactorization doesn't look unrealistically cheap.
        self.build_synthetic_tick = self.refactor_info_.build_synthetic_tick;
        // Check that the refactorization info has been set up
        debug_assert!(self.refactor_info_.pivot_row.len() as HighsInt >= num_row);
        debug_assert!(self.refactor_info_.pivot_var.len() as HighsInt >= num_row);
        debug_assert!(self.refactor_info_.pivot_type.len() as HighsInt >= num_row);
        for i_k in 0..num_row {
            let i_row = self.refactor_info_.pivot_row[i_k as usize];
            let i_var = self.refactor_info_.pivot_var[i_k as usize];
            let pivot_type = self.refactor_info_.pivot_type[i_k as usize];
            debug_assert!(has_pivot[i_row as usize] == 0);

            if pivot_type == kPivotLogical || pivot_type == kPivotUnit {
                if pivot_type == kPivotLogical {
                    // 1.1 Logical column
                    debug_assert!(i_var >= self.num_col);
                    self.basis_matrix_num_el += 1;
                } else if pivot_type == kPivotUnit {
                    // 1.2 (Structural) unit column
                    debug_assert!(i_var < self.num_col);
                    let start = matrix.start[i_var as usize];
                    let count = matrix.start[i_var as usize + 1] - start;
                    debug_assert!(matrix.index[start as usize] == i_row);
                    debug_assert!(count == 1 && matrix.value[start as usize] == 1.0);
                    let _ = count;
                    self.basis_matrix_num_el += 1;
                }
                // 1.3 Record unit column
                self.l_start.push(self.l_index.len() as HighsInt);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as HighsInt);
            } else if pivot_type == kPivotRowSingleton || pivot_type == kPivotColSingleton {
                // Row or column singleton
                debug_assert!(i_var < self.num_col);
                let start = matrix.start[i_var as usize];
                let end = matrix.start[i_var as usize + 1];
                // Find where the pivot is
                let mut pivot_k: HighsInt = -1;
                for k in start..end {
                    if matrix.index[k as usize] == i_row {
                        pivot_k = k;
                        break;
                    }
                }
                debug_assert!(pivot_k >= 0);
                // Check that the pivot isn't too small. Shouldn't happen
                // since this is refactorization
                let abs_pivot = matrix.value[pivot_k as usize].abs();
                debug_assert!(abs_pivot >= self.pivot_tolerance);
                if abs_pivot < self.pivot_tolerance {
                    rank_deficiency = self.nwork + 1;
                    return rank_deficiency;
                }
                if pivot_type == kPivotRowSingleton {
                    // 2.2 Deal with row singleton
                    let pivot_multiplier = 1.0 / matrix.value[pivot_k as usize];
                    for section in 0..2 {
                        let p0 = if section == 0 { start } else { pivot_k + 1 };
                        let p1 = if section == 0 { pivot_k } else { end };
                        for k in p0..p1 {
                            let local_i_row = matrix.index[k as usize];
                            if has_pivot[local_i_row as usize] == 0 {
                                self.l_index.push(local_i_row);
                                self.l_value.push(matrix.value[k as usize] * pivot_multiplier);
                            } else {
                                self.u_index.push(local_i_row);
                                self.u_value.push(matrix.value[k as usize]);
                            }
                        }
                    }
                    self.l_start.push(self.l_index.len() as HighsInt);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(matrix.value[pivot_k as usize]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                } else {
                    // 2.3 Deal with column singleton
                    for k in start..pivot_k {
                        self.u_index.push(matrix.index[k as usize]);
                        self.u_value.push(matrix.value[k as usize]);
                    }
                    for k in pivot_k + 1..end {
                        self.u_index.push(matrix.index[k as usize]);
                        self.u_value.push(matrix.value[k as usize]);
                    }
                    self.l_start.push(self.l_index.len() as HighsInt);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(matrix.value[pivot_k as usize]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                }
            } else {
                debug_assert!(pivot_type == kPivotMarkowitz);
                stage = i_k;
                break;
            }
            basic_index[i_row as usize] = i_var;
            has_pivot[i_row as usize] = 1;
        }
        if report_lu {
            println!("\nAfter units and singletons");
            self.report_lu(kReportLuBoth, false);
        }
        if stage < num_row {
            // Handle the remaining Markowitz pivots
            //
            // First of all complete the L factor with identity columns so
            // that FtranL counts the RHS entries in rows that don't yet have
            // pivots by running to completion.
            //
            // There are already l_start entries for the first stage rows,
            // but l_pivot_index is not assigned, as u_pivot_index gets
            // copied into it
            self.l_start.resize((num_row + 1) as usize, 0);
            for i_k in stage..num_row {
                self.l_start[(i_k + 1) as usize] = self.l_start[i_k as usize];
            }
            self.l_pivot_index.resize(num_row as usize, 0);
            for i_k in 0..num_row as usize {
                self.l_pivot_index[i_k] = self.refactor_info_.pivot_row[i_k];
            }
            // To do hyper-sparse FtranL operations, have to set up
            // l_pivot_lookup.
            self.l_pivot_lookup.resize(num_row as usize, 0);
            for i_row in 0..num_row as usize {
                self.l_pivot_lookup[self.l_pivot_index[i_row] as usize] = i_row as HighsInt;
            }
            // Need to know whether to consider matrix entries for FtranL
            // operation. Initially these correspond to all the rows without
            // pivots
            let not_in_bump: Vec<HighsBool> = has_pivot.clone();
            // Monitor density of FtranL result to possibly switch from
            // exploiting hyper-sparsity
            let mut expected_density = 0.0;
            // Initialise a HVector in which the L and U entries of the
            // pivotal column will be formed
            let mut column = HVector::default();
            column.setup(num_row);
            for i_k in stage..num_row {
                let i_row = self.refactor_info_.pivot_row[i_k as usize];
                let i_var = self.refactor_info_.pivot_var[i_k as usize];
                let pivot_type = self.refactor_info_.pivot_type[i_k as usize];
                debug_assert!(has_pivot[i_row as usize] == 0);
                debug_assert!(pivot_type == kPivotMarkowitz);
                let _ = pivot_type;
                // Set up the column for the FtranL. It contains the matrix
                // entries in rows without pivots, and the remaining entries
                // start forming the U column
                column.clear();
                let mut start = matrix.start[i_var as usize];
                let mut end = matrix.start[i_var as usize + 1];
                for i_el in start..end {
                    let local_i_row = matrix.index[i_el as usize];
                    if not_in_bump[local_i_row as usize] != 0 {
                        self.u_index.push(local_i_row);
                        self.u_value.push(matrix.value[i_el as usize]);
                    } else {
                        column.index[column.count as usize] = local_i_row;
                        column.count += 1;
                        column.array[local_i_row as usize] = matrix.value[i_el as usize];
                    }
                }
                // Perform FtranL, but don't time it!
                self.ftran_l(&mut column, expected_density, None);
                // Update the running average density
                let local_density = (1.0 * column.count as f64) / num_row as f64;
                expected_density =
                    kRunningAverageMultiplier * local_density + (1.0 - kRunningAverageMultiplier) * expected_density;
                // Strip out small values
                column.tight();
                // Now form the column of L
                //
                // Find the pivot
                let mut pivot_k: HighsInt = -1;
                start = 0;
                end = column.count;
                for k in start..end {
                    if column.index[k as usize] == i_row {
                        pivot_k = k;
                        break;
                    }
                }
                debug_assert!(pivot_k >= 0);
                // Check that the pivot isn't too small. Shouldn't happen
                // since this is refactorization
                let abs_pivot = column.array[i_row as usize].abs();
                debug_assert!(abs_pivot >= self.pivot_tolerance);
                if abs_pivot < self.pivot_tolerance {
                    rank_deficiency = num_row - i_k;
                    return rank_deficiency;
                }
                let pivot_multiplier = 1.0 / column.array[i_row as usize];
                for section in 0..2 {
                    let p0 = if section == 0 { start } else { pivot_k + 1 };
                    let p1 = if section == 0 { pivot_k } else { end };
                    for k in p0..p1 {
                        let local_i_row = column.index[k as usize];
                        if has_pivot[local_i_row as usize] == 0 {
                            self.l_index.push(local_i_row);
                            self.l_value.push(column.array[local_i_row as usize] * pivot_multiplier);
                        } else {
                            self.u_index.push(local_i_row);
                            self.u_value.push(column.array[local_i_row as usize]);
                        }
                    }
                }
                self.l_start[(i_k + 1) as usize] = self.l_index.len() as HighsInt;
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(column.array[i_row as usize]);
                self.u_start.push(self.u_index.len() as HighsInt);
                basic_index[i_row as usize] = i_var;
                has_pivot[i_row as usize] = 1;
                if report_lu {
                    println!("\nAfter Markowitz {}", i_k - stage);
                    self.report_lu(kReportLuBoth, false);
                }
            }
        }
        if report_lu {
            println!("\nRefactored INVERT");
            self.report_lu(kReportLuBoth, false);
        }
        self.build_finish(basic_index);
        0
    }
}
