//! Port of `highs/model/HighsHessian.h`, `highs/model/HighsHessian.cpp`.
//!
//! HighsHessian.cpp also defines the methods of `HessianOracle` (HStruct.h).

use crate::lp_data::h_const::*;
use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_struct::HessianOracle;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::HighsIndexCollection;

#[derive(Clone, Debug)]
pub struct HighsHessian {
    pub name_: String,
    pub dim_: HighsInt,
    pub format_: HessianFormat,
    pub start_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
    pub oracle_: HessianOracle,
}

impl Default for HighsHessian {
    fn default() -> Self {
        let mut h = HighsHessian {
            name_: String::new(),
            dim_: 0,
            format_: HessianFormat::kTriangular,
            start_: Vec::new(),
            index_: Vec::new(),
            value_: Vec::new(),
            oracle_: HessianOracle::default(),
        };
        h.clear();
        h
    }
}

impl PartialEq for HighsHessian {
    /// `HighsHessian::operator==`
    fn eq(&self, hessian: &HighsHessian) -> bool {
        self.dim_ == hessian.dim_
            && self.start_ == hessian.start_
            && self.index_ == hessian.index_
            && self.value_ == hessian.value_
    }
}

impl HighsHessian {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn is_oracle(&self) -> bool {
        self.oracle_.call_.is_some()
    }
    pub fn form_from_oracle(&mut self) {
        debug_assert!(self.is_oracle());
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
        let mut col_nnz: HighsInt = 0;
        let dim = self.oracle_.dim_;
        let mut index: Vec<HighsInt> = vec![0; dim as usize];
        let mut value: Vec<f64> = vec![0.0; dim as usize];
        let mut hessian_nnz: HighsInt = 0;
        self.dim_ = dim;
        self.format_ = HessianFormat::kTriangular;
        self.start_.push(hessian_nnz);
        for i_col in 0..dim {
            self.oracle_.get_packed_column(i_col, &mut col_nnz, &mut index, &mut value);
            // Set the diagonal value to zero in case it's not set to a
            // nonzero value by passing through the packed values
            let diag_el = hessian_nnz as usize;
            hessian_nnz += 1;
            self.index_.push(i_col);
            self.value_.push(0.0);
            for i_x in 0..col_nnz as usize {
                let i_row = index[i_x];
                let entry = value[i_x];
                value[i_x] = 0.0;
                if i_row == i_col {
                    self.value_[diag_el] = entry;
                } else if i_row > i_col {
                    self.index_.push(i_row);
                    self.value_.push(entry);
                    hessian_nnz += 1;
                }
            }
            self.start_.push(hessian_nnz);
        }
    }
    pub fn product(&self, solution: &[f64], product: &mut Vec<f64>) {
        let dim = self.dim();
        if dim <= 0 {
            return;
        }
        product.clear();
        product.resize(dim as usize, 0.0);
        if self.is_oracle() {
            self.oracle_.product(solution, product);
            return;
        }
        let triangular = self.format_ == HessianFormat::kTriangular;
        for i_col in 0..dim as usize {
            for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                let i_row = self.index_[i_el] as usize;
                product[i_row] += self.value_[i_el] * solution[i_col];
                if triangular && i_row != i_col {
                    product[i_col] += self.value_[i_el] * solution[i_row];
                }
            }
        }
    }
    pub fn alpha_product_plus_y(&self, alpha: f64, x: &[f64], y: &mut Vec<f64>) {
        debug_assert!(!self.is_oracle());
        if self.dim_ <= 0 {
            return;
        }
        let triangular = self.format_ == HessianFormat::kTriangular;
        for i_col in 0..self.dim_ as usize {
            for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                let i_row = self.index_[i_el] as usize;
                y[i_row] += alpha * self.value_[i_el] * x[i_col];
                if triangular && i_row != i_col {
                    y[i_col] += alpha * self.value_[i_el] * x[i_row];
                }
            }
        }
    }
    pub fn objective_value(&self, solution: &[f64]) -> f64 {
        let dim = self.dim();
        let mut q_solution: Vec<f64> = vec![0.0; dim.max(0) as usize];
        self.product(solution, &mut q_solution);
        let mut objective_function_value = 0.0;
        for i_col in 0..dim.max(0) as usize {
            objective_function_value += solution[i_col] * q_solution[i_col];
        }
        objective_function_value *= 0.5;
        objective_function_value
    }
    pub fn objective_c_double_value(&self, solution: &[f64]) -> HighsCDouble {
        if self.is_oracle() {
            debug_assert!(false);
            return HighsCDouble::from(self.objective_value(solution));
        }
        let mut objective_function_value = HighsCDouble::from(0.0);
        for i_col in 0..self.dim_ as usize {
            let i_el = self.start_[i_col] as usize;
            // Assumes Hessian format is triangular
            debug_assert!(self.index_[i_el] as usize == i_col);
            objective_function_value += 0.5 * solution[i_col] * self.value_[i_el] * solution[i_col];
            for i_el in self.start_[i_col] as usize + 1..self.start_[i_col + 1] as usize {
                objective_function_value += solution[i_col] * self.value_[i_el] * solution[self.index_[i_el] as usize];
            }
        }
        objective_function_value
    }
    pub fn exact_resize(&mut self) {
        if self.dim_ != 0 {
            self.start_.resize(self.dim_ as usize + 1, 0);
            let num_nz = self.start_[self.dim_ as usize] as usize;
            self.index_.resize(num_nz, 0);
            self.value_.resize(num_nz, 0.0);
        } else if !self.is_oracle() {
            self.clear();
        }
    }
    /// `deleteCols`: ported by mip-cuts in api's file by agreement.
    pub fn delete_cols(&mut self, index_collection: &HighsIndexCollection) {
        use crate::util::highs_utils::{limits, ok, update_out_in_index};
        if self.dim_ == 0 || self.is_oracle() {
            return;
        }
        // Can't handle non-triangular matrices yet
        debug_assert!(self.format_ == HessianFormat::kTriangular);
        debug_assert!(ok(index_collection));
        let mut from_k: HighsInt = 0;
        let mut to_k: HighsInt = 0;
        limits(index_collection, &mut from_k, &mut to_k);
        if from_k > to_k {
            return;
        }
        let mut delete_from_col: HighsInt = 0;
        let mut delete_to_col: HighsInt = 0;
        let mut keep_from_col: HighsInt = 0;
        let mut keep_to_col: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;

        // Initial pass creates a look-up to for the new index of columns
        // being retained, and -1 for columns being deleted
        let mut new_index: Vec<HighsInt> = vec![-1; self.dim_ as usize];
        let mut new_dim: HighsInt = 0;
        for k in from_k..=to_k {
            update_out_in_index(
                index_collection,
                &mut delete_from_col,
                &mut delete_to_col,
                &mut keep_from_col,
                &mut keep_to_col,
                &mut current_set_entry,
            );
            if k == from_k {
                // Account for the initial columns being kept
                for i_col in 0..delete_from_col {
                    new_index[i_col as usize] = new_dim;
                    new_dim += 1;
                }
            }
            for i_col in keep_from_col..=keep_to_col {
                new_index[i_col as usize] = new_dim;
                new_dim += 1;
            }
            // When using a mask, to_k = this->dim_, but consecutive
            // keep/delete entries are accumulated, so may not need all passes
            if keep_to_col >= self.dim_ - 1 {
                break;
            }
        }
        debug_assert!(new_dim < self.dim_);
        // Now perform the pass that deletes rows/columns
        keep_to_col = -1;
        current_set_entry = 0;
        let check_new_dim = new_dim;
        new_dim = 0;
        let mut new_num_nz: HighsInt = 0;
        let mut new_num_entries: HighsInt = 0;
        let save_start = self.start_.clone();
        for k in from_k..=to_k {
            update_out_in_index(
                index_collection,
                &mut delete_from_col,
                &mut delete_to_col,
                &mut keep_from_col,
                &mut keep_to_col,
                &mut current_set_entry,
            );
            let mut keep_col = |this: &mut HighsHessian, i_col: HighsInt, new_dim: &mut HighsInt| {
                debug_assert!(new_index[i_col as usize] >= 0);
                for i_el in save_start[i_col as usize]..save_start[i_col as usize + 1] {
                    let i_row = new_index[this.index_[i_el as usize] as usize];
                    if i_row < 0 {
                        continue;
                    }
                    let n = new_num_entries as usize;
                    this.index_[n] = i_row;
                    this.value_[n] = this.value_[i_el as usize];
                    if this.value_[n] != 0.0 {
                        new_num_nz += 1;
                    }
                    new_num_entries += 1;
                }
                *new_dim += 1;
                this.start_[*new_dim as usize] = new_num_entries;
            };
            if k == from_k {
                // Account for the initial columns being kept
                for i_col in 0..delete_from_col {
                    keep_col(self, i_col, &mut new_dim);
                }
                debug_assert!(new_dim == delete_from_col);
            }
            for i_col in keep_from_col..=keep_to_col {
                keep_col(self, i_col, &mut new_dim);
            }
            if keep_to_col >= self.dim_ - 1 {
                break;
            }
        }
        debug_assert!(new_dim == check_new_dim);
        let _ = check_new_dim;
        self.dim_ = new_dim;
        if new_num_nz == 0 {
            self.clear();
        } else {
            self.exact_resize();
        }
    }
    pub fn clear(&mut self) {
        self.name_ = "Hessian".to_string();
        self.dim_ = 0;
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
        self.format_ = HessianFormat::kTriangular;
        self.start_ = vec![0];
        self.oracle_.clear();
    }
    pub fn format_ok(&self) -> bool {
        self.format_ == HessianFormat::kTriangular || self.format_ == HessianFormat::kSquare
    }
    pub fn scale_ok(&self, cost_scale: HighsInt, small_matrix_value: f64, large_matrix_value: f64) -> bool {
        if self.dim_ == 0 {
            return true;
        }
        debug_assert!(!self.is_oracle());
        if self.is_oracle() {
            return false;
        }
        let hessian_scale_value = 2.0f64.powf(cost_scale as f64);
        for i_el in 0..self.start_[self.dim_ as usize] as usize {
            let abs_new_value = (self.value_[i_el] * hessian_scale_value).abs();
            if abs_new_value >= large_matrix_value {
                return false;
            }
            if abs_new_value <= small_matrix_value {
                return false;
            }
        }
        true
    }
    pub fn dim(&self) -> HighsInt {
        if self.is_oracle() { self.oracle_.dim_ } else { self.dim_ }
    }
    pub fn num_nz(&self) -> HighsInt {
        if self.is_oracle() {
            return 0;
        }
        debug_assert!(self.format_ok());
        debug_assert!(self.start_.len() as HighsInt >= self.dim_ + 1);
        self.start_[self.dim_ as usize]
    }
    pub fn empty(&self) -> bool {
        self.is_empty()
    }
    pub fn is_empty(&self) -> bool {
        self.dim() <= 0
    }
    pub fn is_diagonal(&self) -> bool {
        if self.is_oracle() {
            debug_assert!(false);
            return false;
        }
        for i_col in 0..self.dim_ as usize {
            for i_el in self.start_[i_col] as usize..self.start_[i_col + 1] as usize {
                if self.index_[i_el] as usize != i_col {
                    return false;
                }
            }
        }
        true
    }
    pub fn diag(&self, i: HighsInt) -> f64 {
        self.diagonal(i)
    }
    pub fn diagonal(&self, i: HighsInt) -> f64 {
        if self.is_oracle() {
            return self.oracle_.diagonal(i);
        }
        // Assumes that the diagonal entry is always first, possibly with
        // explicit zero value
        debug_assert!(i < self.dim_);
        let start = self.start_[i as usize] as usize;
        debug_assert!(self.index_[start] == i);
        self.value_[start]
    }
    pub fn to_square(&self) -> HighsHessian {
        if self.is_oracle() {
            debug_assert!(false);
            return self.clone();
        }
        if self.format_ == HessianFormat::kSquare {
            return self.clone();
        }
        debug_assert!(self.format_ == HessianFormat::kTriangular);
        let dim = self.dim_ as usize;
        let mut iwork: Vec<HighsInt> = vec![0; dim];
        for i_col in 0..dim {
            let i_el = self.start_[i_col] as usize;
            debug_assert!(self.index_[i_el] as usize == i_col);
            for i_el in i_el + 1..self.start_[i_col + 1] as usize {
                let i_row = self.index_[i_el] as usize;
                debug_assert!(i_row > i_col);
                iwork[i_row] += 1;
            }
        }
        let triangular_hessian_off_diagonal = self.num_nz() - self.dim_;
        let mut square_hessian = HighsHessian::default();
        square_hessian.format_ = HessianFormat::kSquare;
        square_hessian.dim_ = self.dim_;
        square_hessian.start_[0] = 0;
        for i_col in 0..dim {
            let col_nnz = iwork[i_col] + self.start_[i_col + 1] - self.start_[i_col];
            let next = square_hessian.start_[i_col] + col_nnz;
            square_hessian.start_.push(next);
            iwork[i_col] = square_hessian.start_[i_col] + 1;
        }
        let square_hessian_nnz = square_hessian.num_nz();
        debug_assert!(square_hessian_nnz == self.dim_ + 2 * triangular_hessian_off_diagonal);
        let _ = triangular_hessian_off_diagonal;
        square_hessian.index_.resize(square_hessian_nnz as usize, 0);
        square_hessian.value_.resize(square_hessian_nnz as usize, 0.0);
        for i_col in 0..dim {
            let i_el = self.start_[i_col] as usize;
            let square_i_el = square_hessian.start_[i_col] as usize;
            square_hessian.index_[square_i_el] = i_col as HighsInt;
            square_hessian.value_[square_i_el] = self.value_[i_el];
            for i_el in i_el + 1..self.start_[i_col + 1] as usize {
                let i_row = self.index_[i_el] as usize;
                let value = self.value_[i_el];
                let mut square_i_el = iwork[i_col] as usize;
                square_hessian.index_[square_i_el] = i_row as HighsInt;
                square_hessian.value_[square_i_el] = value;
                iwork[i_col] += 1;
                square_i_el = iwork[i_row] as usize;
                square_hessian.index_[square_i_el] = i_col as HighsInt;
                square_hessian.value_[square_i_el] = value;
                iwork[i_row] += 1;
            }
        }
        square_hessian
    }
    pub fn check_oracle(&self, log_options: &HighsLogOptions, exit_on_first_error: bool) -> HighsStatus {
        use crate::io::highs_io::{c_format_g, highs_log_user};
        let oracle = &self.oracle_;
        if !self.is_oracle() {
            highs_log_user(log_options, HighsLogType::kError, "Hessian oracle is not defined\n");
            return HighsStatus::kError;
        }
        if !oracle.has_product_call() {
            highs_log_user(log_options, HighsLogType::kError, "Hessian oracle has no product call\n");
            return HighsStatus::kError;
        }
        let n = oracle.dim_ as usize;
        let mut h = HighsHessian::new();
        h.dim_ = oracle.dim_;
        h.format_ = HessianFormat::kSquare;
        for col in 0..oracle.dim_ {
            for row in 0..oracle.dim_ {
                let v = oracle.entry(col, row);
                if v != 0.0 {
                    h.index_.push(row);
                    h.value_.push(v);
                }
            }
            h.start_.push(h.index_.len() as HighsInt);
        }
        let entries = |col: usize| h.start_[col] as usize..h.start_[col + 1] as usize;
        let mut column = vec![0.0; n];
        let mut asymmetry = [(0, kHighsInf, 0.0_f64); 2];
        let mut record = |delta: f64| {
            if delta == 0.0 { return; }
            let (count, min, max) = &mut asymmetry[(delta > kSquareHessianAsymmetryTolerance) as usize];
            *count += 1;
            *min = min.min(delta);
            *max = max.max(delta);
        };
        for col in 0..n {
            for p in entries(col) {
                let row = h.index_[p] as usize;
                if row > col { column[row] = h.value_[p]; }
            }
            for j in col + 1..n {
                for p in entries(j) {
                    if h.index_[p] as usize == col {
                        record((column[j] - h.value_[p]).abs());
                        column[j] = 0.0;
                        break;
                    }
                }
            }
            for p in entries(col) {
                let row = h.index_[p] as usize;
                if row > col { record(column[row].abs()); }
            }
        }
        let mut status = HighsStatus::kOk;
        for (i, (count, min, max)) in asymmetry.into_iter().enumerate() {
            if count == 0 { continue; }
            let (level, relation) = if i == 0 {
                status = HighsStatus::kWarning;
                (HighsLogType::kWarning, "within")
            } else {
                status = HighsStatus::kError;
                (HighsLogType::kError, "exceeding")
            };
            let suffix = if count == 1 { "y" } else { "ies" };
            highs_log_user(log_options, level, &format!("Hessian oracle contains {count} non-symmetr{suffix} in [{}, {}] {relation} tolerance of {}\n",
                c_format_g(min, 2), c_format_g(max, 2), c_format_g(kSquareHessianAsymmetryTolerance, 1)));
            if exit_on_first_error && i != 0 { return status; }
        }
        let product_ok = |col: HighsInt, row: usize, actual: f64, expected: f64, tol: f64| {
            let delta = (actual - expected).abs() / (1.0 + expected.abs());
            if delta <= tol { return true; }
            highs_log_user(log_options, HighsLogType::kError, &format!("Hessian oracle product {col} yields value {row} of {actual}, not {expected}, a relative difference of {delta}\n"));
            false
        };
        let mut random = crate::util::highs_random::HighsRandom::default();
        let mut value = vec![0.0; n];
        let mut actual = vec![0.0; n];
        let mut check = vec![0.0; n];
        for col in 0..n {
            value[col] = random.fraction();
            for p in entries(col) { check[h.index_[p] as usize] += h.value_[p] * value[col]; }
        }
        for sparse in [true, false] {
            if sparse { oracle.product_sparse(oracle.dim_, None, &value, &mut actual); }
            else { oracle.product_full(&value, &mut actual); }
            for i in 0..n {
                if !product_ok(-1, i, actual[i], check[i], 0.0) {
                    if exit_on_first_error { return HighsStatus::kError; }
                    status = HighsStatus::kError;
                }
                actual[i] = 0.0;
            }
        }
        value.fill(0.0);
        check.fill(0.0);
        let mut index = vec![0; n];
        for col in 0..n {
            let mut bad_column = false;
            let rows = &h.index_[entries(col)];
            for p in entries(col) { value[h.index_[p] as usize] = h.value_[p]; }
            let mut count = 0;
            oracle.get_scattered_column(col as HighsInt, &mut count, &mut index, &mut actual);
            for (pass, indices) in [&index[..count as usize], rows].into_iter().enumerate() {
                for &row in indices {
                    let i = row as usize;
                    if actual[i] != value[i] {
                        highs_log_user(log_options, HighsLogType::kError, &format!("Hessian oracle yields column {col} value {i} of {}, not {}\n", actual[i], value[i]));
                        if exit_on_first_error { return HighsStatus::kError; }
                        bad_column = true;
                    }
                    if pass == 1 { actual[i] = 0.0; }
                }
            }
            for i in 0..n {
                if actual[i] != 0.0 {
                    highs_log_user(log_options, HighsLogType::kError, &format!("Hessian oracle yields column {col} value {i} of {}, not 0\n", actual[i]));
                    if exit_on_first_error { return HighsStatus::kError; }
                    bad_column = true;
                }
            }
            for &row in rows {
                let i = row as usize;
                actual[i] = value[i] * random.fraction();
                value[i] = 0.0;
            }
            if bad_column {
                status = HighsStatus::kError;
            } else {
                for &j in rows {
                    for p in entries(j as usize) { check[h.index_[p] as usize] += h.value_[p] * actual[j as usize]; }
                }
                oracle.product_sparse(count, Some(&index), &actual, &mut value);
                for i in 0..n {
                    if !product_ok(col as HighsInt, i, value[i], check[i], 1e-12) {
                        if exit_on_first_error { return HighsStatus::kError; }
                        status = HighsStatus::kError;
                    }
                }
                value.fill(0.0);
                check.fill(0.0);
            }
            for &row in rows { actual[row as usize] = 0.0; }
        }
        status
    }
    pub fn print(&self, message: &str) {
        if self.is_oracle() {
            println!("Hessian is represented via an oracle");
            return;
        }
        let shape = if self.format_ == HessianFormat::kTriangular { "Triangular" } else { "Square" };
        println!("{shape} Hessian of dimension {} and {} entries: {message}", self.dim_, self.num_nz());
        println!("Start; Index; Value of sizes {}; {}; {}", self.start_.len(), self.index_.len(), self.value_.len());
        if self.dim_ <= 0 { return; }
        print!(" Row|");
        for col in 0..self.dim_ { print!(" {col:4}"); }
        println!("\n{}", "-----".repeat(self.dim_ as usize + 1));
        let mut column = vec![String::new(); self.dim_ as usize];
        for col in 0..self.dim_ as usize {
            let entries = self.start_[col] as usize..self.start_[col + 1] as usize;
            for p in entries.clone() { column[self.index_[p] as usize] = crate::io::highs_io::c_format_g(self.value_[p], 6); }
            print!("{col:4}|");
            for x in &column { print!(" {x:>4}"); }
            println!();
            for p in entries { column[self.index_[p] as usize].clear(); }
        }
    }
    pub fn legal_dimensions(&self, log_options: &HighsLogOptions) -> bool {
        debug_assert!(!self.is_oracle());
        let hessian_p_end: Vec<HighsInt> = Vec::new();
        crate::util::highs_matrix_utils::legal_matrix_dimensions(
            log_options,
            "HighsHessian",
            &self.name_,
            self.dim_,
            false,
            &self.start_,
            &hessian_p_end,
            &self.index_,
            &self.value_,
        )
    }
    pub fn trim_dimensions(&mut self, log_options: &HighsLogOptions) -> HighsStatus {
        debug_assert!(!self.is_oracle());
        let mut hessian_p_end: Vec<HighsInt> = Vec::new();
        crate::util::highs_matrix_utils::trim_matrix_dimensions(
            log_options,
            "HighsHessian",
            &self.name_,
            self.dim_,
            false,
            &mut self.start_,
            &mut hessian_p_end,
            &mut self.index_,
            &mut self.value_,
        )
    }
    pub fn assess(&mut self, options: &HighsOptions, col_names: Option<&[String]>) -> HighsStatus {
        crate::model::highs_hessian_utils::assess_hessian(self, options, col_names)
    }
    pub fn negate(&mut self) {
        if self.is_oracle() {
            self.oracle_.multiplier_ *= -1.0;
        }
        let n = self.num_nz() as usize;
        for value in &mut self.value_[..n] {
            *value *= -1.0;
        }
    }
}

impl HessianOracle {
    pub fn clear(&mut self) {
        self.dim_ = 0;
        self.multiplier_ = 1.0;
        self.shift_ = 0.0;
        self.call_ = None;
        self.data_ = std::ptr::null_mut();
    }
    pub fn has_product_call(&self) -> bool {
        debug_assert!(self.call_.is_some());
        let Some(call) = &self.call_ else { return false };
        // A Hessian oracle is valid if it has product call
        let mut num_nz: HighsInt = 0;
        let mut index: HighsInt = 0;
        let mut value: f64 = 0.0;
        let pv = &mut value as *mut f64;
        call(kHessianOracleCallTypeProduct, &mut num_nz, &mut index, pv, std::ptr::null_mut(), std::ptr::null_mut(), pv, self.data_) == 0
    }
    pub fn diagonal(&self, i: HighsInt) -> f64 {
        self.entry(i, i)
    }
    pub fn entry(&self, i: HighsInt, j: HighsInt) -> f64 {
        let call = self.call_.as_ref().expect("Hessian oracle call");
        let mut entry: f64 = 0.0;
        let mut hessian_x_index: HighsInt = j;
        let status = call(
            kHessianOracleCallTypeEntry,
            std::ptr::null(),
            &i,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut hessian_x_index,
            &mut entry,
            self.data_,
        );
        if status != 0 {
            let mut num_entries: HighsInt = 0;
            let mut index: Vec<HighsInt> = vec![0; self.dim_ as usize];
            let mut value: Vec<f64> = vec![0.0; self.dim_ as usize];
            self.get_scattered_column(i, &mut num_entries, &mut index, &mut value);
            entry = value[j as usize];
        }
        entry *= self.multiplier_;
        if i == j {
            entry += self.shift_;
        }
        entry
    }
    pub fn get_packed_column(&self, col: HighsInt, col_num_entries: &mut HighsInt, col_index: &mut [HighsInt], col_value: &mut [f64]) {
        debug_assert!(col >= 0 && col < self.dim_);
        let call = self.call_.as_ref().expect("Hessian oracle call");
        let status = call(
            kHessianOracleCallTypeColumn,
            std::ptr::null(),
            &col,
            std::ptr::null(),
            col_num_entries,
            col_index.as_mut_ptr(),
            col_value.as_mut_ptr(),
            self.data_,
        );
        if status != 0 {
            let mut x_value: Vec<f64> = vec![0.0; self.dim_ as usize];
            x_value[col as usize] = 1.0;
            self.product_sparse(1, Some(std::slice::from_ref(&col)), &x_value, col_value);
            *col_num_entries = 0;
            for i_row in 0..self.dim_ {
                if col_value[i_row as usize] == 0.0 {
                    continue;
                }
                col_value[*col_num_entries as usize] = col_value[i_row as usize];
                col_index[*col_num_entries as usize] = i_row;
                *col_num_entries += 1;
            }
        }
        if self.multiplier_ != 1.0 {
            for i_x in 0..*col_num_entries as usize {
                col_value[i_x] *= self.multiplier_;
            }
        }
        if self.shift_ != 0.0 {
            let mut found = false;
            for i_x in 0..*col_num_entries as usize {
                if col_index[i_x] == col {
                    col_value[i_x] += self.shift_;
                    found = true;
                    break;
                }
            }
            if !found {
                col_index[*col_num_entries as usize] = col;
                col_value[*col_num_entries as usize] = self.shift_;
                *col_num_entries += 1;
            }
        }
    }
    pub fn get_scattered_column(&self, col: HighsInt, col_num_entries: &mut HighsInt, col_index: &mut [HighsInt], col_value: &mut [f64]) {
        self.get_packed_column(col, col_num_entries, col_index, col_value);
        let n = *col_num_entries as usize;
        let mut col_packed: Vec<f64> = vec![0.0; n];
        for i_el in 0..n {
            col_packed[i_el] = col_value[i_el];
            col_value[i_el] = 0.0;
        }
        for i_el in 0..n {
            col_value[col_index[i_el] as usize] = col_packed[i_el];
        }
    }
    /// `product(const std::vector<double>&, std::vector<double>&)`
    pub fn product(&self, x_value: &[f64], hessian_x_value: &mut Vec<f64>) {
        debug_assert!(self.dim_ as usize == x_value.len());
        debug_assert!(self.dim_ as usize == hessian_x_value.len());
        self.product_full(x_value, hessian_x_value);
    }
    /// `product(const double* x_value, double* hessian_x_value)`: x is full.
    pub fn product_full(&self, x_value: &[f64], hessian_x_value: &mut [f64]) {
        let call = self.call_.as_ref().expect("Hessian oracle call");
        call(
            kHessianOracleCallTypeProduct,
            std::ptr::null(),
            std::ptr::null(),
            x_value.as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hessian_x_value.as_mut_ptr(),
            self.data_,
        );
        self.scale_and_shift(None, None, x_value, hessian_x_value);
    }
    /// `product(x_num_entries, x_index, x_value, hessian_x_value)`: x_index None
    /// is the C++ nullptr (x full).
    pub fn product_sparse(&self, x_num_entries: HighsInt, x_index: Option<&[HighsInt]>, x_value: &[f64], hessian_x_value: &mut [f64]) {
        let call = self.call_.as_ref().expect("Hessian oracle call");
        if x_num_entries == 0 {
            return;
        }
        if let Some(x_index) = x_index {
            debug_assert!(x_num_entries > 0);
            call(
                kHessianOracleCallTypeProduct,
                &x_num_entries,
                x_index.as_ptr(),
                x_value.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hessian_x_value.as_mut_ptr(),
                self.data_,
            );
            self.scale_and_shift(Some(&x_num_entries), Some(x_index), x_value, hessian_x_value);
        } else {
            self.product_full(x_value, hessian_x_value);
        }
    }
    pub fn scale_and_shift(&self, x_num_entries: Option<&HighsInt>, x_index: Option<&[HighsInt]>, x_value: &[f64], hessian_x_value: &mut [f64]) {
        // Compute multiplier_*Qx + shift_*x
        if self.multiplier_ != 1.0 {
            for i_row in 0..self.dim_ as usize {
                hessian_x_value[i_row] *= self.multiplier_;
            }
        }
        if self.shift_ != 0.0 {
            if let Some(x_index) = x_index {
                let n = *x_num_entries.expect("x_num_entries");
                debug_assert!(n > 0);
                for i_x in 0..n as usize {
                    let i_row = x_index[i_x] as usize;
                    hessian_x_value[i_row] += self.shift_ * x_value[i_row];
                }
            } else {
                for i_row in 0..self.dim_ as usize {
                    hessian_x_value[i_row] += self.shift_ * x_value[i_row];
                }
            }
        }
    }
}
