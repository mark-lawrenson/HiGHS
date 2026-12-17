//! Port of `highs/util/HFactorExtend.cpp`.
use crate::lp_data::h_const::{kExtendInvertWhenAddingRows, kRunningAverageMultiplier, MatrixFormat};
use crate::util::h_factor::HFactor;
use crate::util::h_factor_const::kUpdateMethodFt;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

impl HFactor {
    /// Updates instance with respect to new columns in the constraint
    /// matrix (assuming columns are nonbasic)
    pub fn add_cols(&mut self, num_new_col: HighsInt) {
        self.invalid_a_matrix_action();
        self.num_col += num_new_col;
    }

    /// Updates instance with respect to nonbasic columns in the constraint
    /// matrix being deleted
    pub fn delete_nonbasic_cols(&mut self, num_deleted_col: HighsInt) {
        self.invalid_a_matrix_action();
        self.num_col -= num_deleted_col;
    }

    /// Updates instance with respect to new rows in the constraint matrix
    /// (assuming slacks are basic)
    pub fn add_rows(&mut self, ar_matrix: &HighsSparseMatrix, basic_index: &[HighsInt]) {
        self.invalid_a_matrix_action();
        debug_assert!(kExtendInvertWhenAddingRows);
        let num_row = self.num_row;
        let num_new_row = ar_matrix.num_row_;
        let new_num_row = num_row + num_new_row;
        println!(
            "Adding {num_new_row} new rows to HFactor instance: increasing dimension from {num_row} to {new_num_row} "
        );

        // Need to know where (if) a column is basic
        let mut in_basis: Vec<HighsInt> = vec![-1; self.num_col as usize];
        for i_row in 0..num_row {
            let i_var = basic_index[i_row as usize];
            if i_var < self.num_col {
                in_basis[i_var as usize] = i_row;
            }
        }
        for i_row in num_row..new_num_row {
            debug_assert!(basic_index[i_row as usize] >= self.num_col);
        }

        // Create a row-wise sparse matrix containing the new rows of the L
        // matrix - so that a column-wise version can be created
        let mut new_lr_rows = HighsSparseMatrix::default();
        new_lr_rows.format_ = MatrixFormat::kRowwise;
        new_lr_rows.num_col_ = num_row;
        let mut expected_density = 0.0;
        let mut rhs = HVector::default();
        rhs.setup(num_row);
        self.lr_start.reserve((new_num_row + 1) as usize);
        for inew_row in 0..num_new_row as usize {
            // Prepare RHS for system U^T.v = r
            rhs.clear();
            rhs.pack_flag = true;
            for i_el in ar_matrix.start_[inew_row] as usize..ar_matrix.start_[inew_row + 1] as usize {
                let i_col = ar_matrix.index_[i_el];
                let basis_index = in_basis[i_col as usize];
                if basis_index >= 0 {
                    rhs.array[basis_index as usize] = ar_matrix.value_[i_el];
                    rhs.index[rhs.count as usize] = basis_index;
                    rhs.count += 1;
                }
            }
            // Solve U^T.v = r
            self.btran_u(&mut rhs, expected_density, None);
            let local_density = (1.0 * rhs.count as f64) / num_row as f64;
            expected_density =
                kRunningAverageMultiplier * local_density + (1.0 - kRunningAverageMultiplier) * expected_density;
            rhs.tight();
            // Append v to the matrix containing the new rows of L
            let rhs_num_nz = rhs.count as usize;
            for i_x in 0..rhs_num_nz {
                let i_col = rhs.index[i_x];
                new_lr_rows.index_.push(i_col);
                new_lr_rows.value_.push(rhs.array[i_col as usize]);
            }
            new_lr_rows.start_.push(new_lr_rows.index_.len() as HighsInt);
            new_lr_rows.num_row_ += 1;

            // Append v to the L matrix
            for i_x in 0..rhs_num_nz {
                let i_col = rhs.index[i_x];
                self.lr_index.push(i_col);
                self.lr_value.push(rhs.array[i_col as usize]);
            }
            self.lr_start.push(self.lr_index.len() as HighsInt);
        }
        // Now create a column-wise copy of the new rows
        let new_lr_cols = new_lr_rows.get_colwise();
        debug_assert!(new_lr_cols.is_colwise());

        // Insert the column-wise copy into the L matrix
        //
        // Add pivot indices for the new columns
        self.l_pivot_index.resize(new_num_row as usize, 0);
        for i_col in num_row..new_num_row {
            self.l_pivot_index[i_col as usize] = i_col;
        }
        // Add starts for the identity columns
        let l_matrix_new_num_nz = self.lr_index.len() as HighsInt;
        debug_assert!(l_matrix_new_num_nz == (self.l_index.len() + new_lr_cols.index_.len()) as HighsInt);
        self.l_start.resize((new_num_row + 1) as usize, 0);
        let mut to_el = l_matrix_new_num_nz;
        for i_col in num_row + 1..new_num_row + 1 {
            self.l_start[i_col as usize] = l_matrix_new_num_nz;
        }
        // Insert the new entries, remembering to offset the index values by
        // num_row, since new_lr_cols only has the new rows
        self.l_index.resize(l_matrix_new_num_nz as usize, 0);
        self.l_value.resize(l_matrix_new_num_nz as usize, 0.0);
        for i_col in (0..num_row).rev() {
            let ic = i_col as usize;
            let from_el = self.l_start[ic + 1];
            self.l_start[ic + 1] = to_el;
            let mut i_el = new_lr_cols.start_[ic + 1] - 1;
            while i_el >= new_lr_cols.start_[ic] {
                to_el -= 1;
                self.l_index[to_el as usize] = num_row + new_lr_cols.index_[i_el as usize];
                self.l_value[to_el as usize] = new_lr_cols.value_[i_el as usize];
                i_el -= 1;
            }
            let mut i_el = from_el - 1;
            while i_el >= self.l_start[ic] {
                to_el -= 1;
                self.l_index[to_el as usize] = self.l_index[i_el as usize];
                self.l_value[to_el as usize] = self.l_value[i_el as usize];
                i_el -= 1;
            }
        }
        debug_assert!(to_el == 0);
        self.l_pivot_lookup.resize(new_num_row as usize, 0);
        for i_row in num_row..new_num_row {
            self.l_pivot_lookup[self.l_pivot_index[i_row as usize] as usize] = i_row;
        }
        // Now add pivots corresponding to identity columns in U
        let u_count_x = self.u_index.len() as HighsInt;
        let u_pivot_lookup_offset = self.u_pivot_index.len() as HighsInt - num_row;
        for i_row in num_row..new_num_row {
            self.u_pivot_lookup.push(u_pivot_lookup_offset + i_row);
            self.u_pivot_index.push(i_row);
            self.u_pivot_value.push(1.0);
            self.u_start.push(u_count_x);
            self.u_last_p.push(u_count_x);
        }

        // Now, to extend UR
        let ur_stuff_size: HighsInt = if self.update_method == kUpdateMethodFt { 5 } else { 0 };
        let ur_size = self.ur_index.len() as HighsInt;
        let ur_count_size = ur_size + ur_stuff_size * num_new_row;
        self.ur_index.resize(ur_count_size as usize, 0);
        self.ur_value.resize(ur_count_size as usize, 0.0);

        // Need to refer to just the new UR vectors
        let ur_cur_num_vec = self.ur_start.len() as HighsInt;
        let ur_new_num_vec = ur_cur_num_vec + num_new_row;
        println!("\nUpdating UR vectors {} - {}", ur_cur_num_vec, ur_new_num_vec - 1);
        // UR pointer, including the start for the fictitious
        // ur_new_num_vec'th row
        self.ur_start.resize((ur_new_num_vec + 1) as usize, 0);
        for i_row in ur_cur_num_vec + 1..ur_new_num_vec + 1 {
            self.ur_start[i_row as usize] = ur_size;
        }
        // NB ur_temp plays the role of ur_lastp when it could be used as
        // temporary storage in buildFinish()
        let mut ur_temp: Vec<HighsInt> = vec![0; ur_new_num_vec as usize];
        self.ur_space.resize(ur_new_num_vec as usize, 0);
        for i_row in ur_cur_num_vec..ur_new_num_vec {
            self.ur_space[i_row as usize] = ur_stuff_size;
        }
        // Compute ur_temp exactly as in buildFinish()
        for k in 0..u_count_x as usize {
            ur_temp[self.u_pivot_lookup[self.u_index[k] as usize] as usize] += 1;
        }
        let mut i_start = ur_size;
        self.ur_start[ur_cur_num_vec as usize] = i_start;
        for i_row in ur_cur_num_vec + 1..ur_new_num_vec + 1 {
            let gap = ur_temp[(i_row - 1) as usize] + ur_stuff_size;
            self.ur_start[i_row as usize] = i_start + gap;
            i_start += gap;
            println!("ur_start[{}] = {}; gap = {}; iStart = {}", i_row, self.ur_start[i_row as usize], gap, i_start);
        }
        println!("ur_count_size = {ur_count_size}; iStart{i_start}");
        // Lose the start for the fictitious ur_new_num_vec'th row
        self.ur_start.truncate(ur_new_num_vec as usize);
        // Resize ur_lastp and initialise its new entries to be the ur_start
        // values since the rows are empty
        self.ur_lastp.resize(ur_new_num_vec as usize, 0);
        for i_row in ur_cur_num_vec..ur_new_num_vec {
            self.ur_lastp[i_row as usize] = self.ur_start[i_row as usize];
        }
        // Increase the number of rows in HFactor
        self.num_row += num_new_row;
    }
}
