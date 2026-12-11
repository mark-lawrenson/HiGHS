//! Port of `highs/qpsolver/matrix.hpp`.
//!
//! Overloads that differ in more than a value type get their own names:
//! `mat_vec(other, target)` / `mat_vec_new(other)`, `vec_mat(other, target)` /
//! `vec_mat_new(other)` / `vec_mat_arrays(idx, val, nnz)`, `extractcol(col,
//! target)` / `extractcol_new(col)`, `append(vec)` / `append_arrays(...)`.
//! The C++ `assert`s are `debug_assert!`, as a Release build drops them.
use super::qpvector::QpVector;
use crate::lp_data::h_struct::HessianOracle;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug, Default)]
pub struct MatrixBase {
    pub num_row: HighsInt,
    pub num_col: HighsInt,
    pub start: Vec<HighsInt>,
    pub index: Vec<HighsInt>,
    pub value: Vec<f64>,
    pub oracle_: HessianOracle,
}

impl MatrixBase {
    pub fn clear(&mut self) {
        self.num_row = 0;
        self.num_col = 0;
        self.start.clear();
        self.index.clear();
        self.value.clear();
        self.oracle_.clear();
    }

    pub fn is_oracle(&self) -> bool {
        self.oracle_.call_.is_some()
    }

    pub fn test_oracle(&self) -> bool {
        self.num_col > 0 && self.is_oracle()
    }

    pub fn double_rel_equal(&self, v_check: f64, v_true: f64) -> bool {
        let rel_v = (v_check - v_true).abs() / (1.0 + v_true.abs());
        rel_v < 1e-5
    }

    pub fn double_vector_rel_equal(&self, v_check: &[f64], v_true: &[f64]) -> bool {
        for i_row in 0..self.num_col as usize {
            if !self.double_rel_equal(v_check[i_row], v_true[i_row]) {
                return false;
            }
        }
        true
    }

    pub fn int_vector_equal(&self, v_check: &[HighsInt], v_true: &[HighsInt]) -> bool {
        for i_row in 0..self.num_col as usize {
            if v_check[i_row] != v_true[i_row] {
                return false;
            }
        }
        true
    }

    pub fn packed_vector_rel_equal(
        &self,
        v_check_num_entries: HighsInt,
        v_check_index: &[HighsInt],
        v_check_value: &[f64],
        v_true_num_entries: HighsInt,
        v_true_index: &[HighsInt],
        v_true_value: &[f64],
    ) -> bool {
        if v_check_num_entries != v_true_num_entries {
            return false;
        }
        let mut v_check = vec![0.0; self.num_col as usize];
        let mut v_true = vec![0.0; self.num_col as usize];
        for i_x in 0..v_true_num_entries as usize {
            v_check[v_check_index[i_x] as usize] = v_check_value[i_x];
            v_true[v_true_index[i_x] as usize] = v_true_value[i_x];
        }
        self.scattered_vector_rel_equal(
            v_check_num_entries,
            v_check_index,
            &v_check,
            v_true_num_entries,
            v_true_index,
            &v_true,
        )
    }

    pub fn scattered_vector_rel_equal(
        &self,
        v_check_num_entries: HighsInt,
        v_check_index: &[HighsInt],
        v_check_value: &[f64],
        v_true_num_entries: HighsInt,
        v_true_index: &[HighsInt],
        v_true_value: &[f64],
    ) -> bool {
        if v_check_num_entries != v_true_num_entries {
            return false;
        }
        let mut v_check = vec![-1 as HighsInt; self.num_col as usize];
        let mut v_true = vec![-1 as HighsInt; self.num_col as usize];
        for i_x in 0..v_true_num_entries as usize {
            let check_row = v_check_index[i_x] as usize;
            if v_check[check_row] != -1 {
                return false;
            }
            v_true[v_true_index[i_x] as usize] = v_true_index[i_x];
            v_check[check_row] = v_check_index[i_x];
        }
        self.int_vector_equal(&v_check, &v_true) && self.double_vector_rel_equal(v_check_value, v_true_value)
    }

    pub fn call_log(&self, _message: &str, _id: HighsInt) {}

    pub fn diagonal(&self, i_col: HighsInt) -> f64 {
        let mut diagonal_value = 0.0;
        if self.num_col > 0 {
            for i_el in self.start[i_col as usize]..self.start[i_col as usize + 1] {
                if self.index[i_el as usize] == i_col {
                    diagonal_value = self.value[i_el as usize];
                    break;
                }
            }
        }
        if self.is_oracle() {
            self.call_log("MatrixBase::diagonal", i_col);
            let oracle_diagonal_value = self.oracle_.diagonal(i_col);
            if self.test_oracle() {
                debug_assert!(self.double_rel_equal(oracle_diagonal_value, diagonal_value));
            }
            return oracle_diagonal_value;
        }
        diagonal_value
    }

    pub fn get_column(&self, i_col: HighsInt, num_entries: &mut HighsInt, index: &mut [HighsInt], value: &mut [f64]) {
        if self.num_col > 0 {
            *num_entries = 0;
            for i_el in self.start[i_col as usize]..self.start[i_col as usize + 1] {
                index[*num_entries as usize] = self.index[i_el as usize];
                value[*num_entries as usize] = self.value[i_el as usize];
                *num_entries += 1;
            }
        }
        if self.is_oracle() {
            self.call_log("MatrixBase::getColumn", i_col);
            if self.test_oracle() {
                let mut oracle_num_entries = 0;
                let mut oracle_index = vec![0 as HighsInt; self.oracle_.dim_ as usize];
                let mut oracle_value = vec![0.0; self.oracle_.dim_ as usize];
                self.oracle_.get_packed_column(i_col, &mut oracle_num_entries, &mut oracle_index, &mut oracle_value);
                debug_assert!(self.packed_vector_rel_equal(
                    oracle_num_entries,
                    &oracle_index,
                    &oracle_value,
                    *num_entries,
                    index,
                    value
                ));
            } else {
                self.oracle_.get_packed_column(i_col, num_entries, index, value);
            }
        }
    }

    pub fn mat_vec<'a>(&self, other: &QpVector, target: &'a mut QpVector) -> &'a mut QpVector {
        self.mat_vec_seq(other, target)
    }

    pub fn mat_vec_seq<'a>(&self, other: &QpVector, target: &'a mut QpVector) -> &'a mut QpVector {
        target.reset();
        if self.num_col > 0 {
            for i in 0..other.num_nz as usize {
                let col = other.index[i] as usize;
                for idx in self.start[col]..self.start[col + 1] {
                    let row = self.index[idx as usize] as usize;
                    target.value[row] += self.value[idx as usize] * other.value[col];
                }
            }
        }
        if self.is_oracle() {
            self.call_log("MatrixBase::mat_vec_seq", 0);
            // product packs values in other, which yields nullptr
            // if other.num_nz = 0, and then assert in the oracle, so just
            // return target - which is correct since it's zero
            if other.num_nz == 0 {
                return target;
            }
            let dim = self.oracle_.dim_;
            if self.test_oracle() {
                let mut oracle_value = vec![0.0; dim as usize];
                self.oracle_.product_sparse(other.num_nz, Some(&other.index), &other.value, &mut oracle_value);
                debug_assert!(self.double_vector_rel_equal(&oracle_value, &target.value));
            } else {
                self.oracle_.product_sparse(other.num_nz, Some(&other.index), &other.value, &mut target.value);
            }
        }
        target.resparsify();
        target
    }

    /// `mat_vec(other)`
    pub fn mat_vec_new(&self, other: &QpVector) -> QpVector {
        debug_assert!(!self.is_oracle());
        let dim = if self.is_oracle() { self.oracle_.dim_ } else { self.num_row };
        let mut result = QpVector::new(dim);
        self.mat_vec(other, &mut result);
        result
    }

    /// `vec_mat(HighsInt* idx, double* val, HighsInt nnz)`
    pub fn vec_mat_arrays(&self, idx: &[HighsInt], val: &[f64], nnz: HighsInt) -> QpVector {
        debug_assert!(!self.is_oracle());
        let dim = if self.is_oracle() { self.oracle_.dim_ } else { self.num_col };
        let mut result = QpVector::new(dim);
        for i in 0..self.num_col as usize {
            let mut dot = 0.0;
            for j in self.start[i]..self.start[i + 1] {
                // does the vector have an entry for index index[j]?
                let mut other_value = 0.0;
                for k in 0..nnz as usize {
                    if idx[k] == self.index[j as usize] {
                        other_value = val[k];
                        break;
                    }
                }
                dot += other_value * self.value[j as usize];
            }
            if dot != 0.0 {
                result.value[i] = dot;
                result.index[result.num_nz as usize] = i as HighsInt;
                result.num_nz += 1;
            }
        }
        result
    }

    pub fn vec_mat<'a>(&self, other: &QpVector, target: &'a mut QpVector) -> &'a mut QpVector {
        self.vec_mat_1(other, target)
    }

    pub fn vec_mat_1<'a>(&self, other: &QpVector, target: &'a mut QpVector) -> &'a mut QpVector {
        target.reset();
        if other.num_nz == 0 {
            return target;
        }
        if self.num_col > 0 {
            for col in 0..self.num_col as usize {
                let mut dot = 0.0;
                for j in self.start[col]..self.start[col + 1] {
                    dot += other.value[self.index[j as usize] as usize] * self.value[j as usize];
                }
                target.value[col] = dot;
            }
        }
        if self.is_oracle() {
            self.call_log("MatrixBase::vec_mat_1", 0);
            if self.test_oracle() {
                let dim = self.oracle_.dim_;
                let mut oracle_value = vec![0.0; dim as usize];
                self.oracle_.product_sparse(other.num_nz, Some(&other.index), &other.value, &mut oracle_value);
                debug_assert!(self.double_vector_rel_equal(&oracle_value, &target.value));
            } else {
                self.oracle_.product_sparse(other.num_nz, Some(&other.index), &other.value, &mut target.value);
            }
        }
        target.resparsify();
        target
    }

    /// `vec_mat(other)`
    pub fn vec_mat_new(&self, other: &QpVector) -> QpVector {
        let dim = if self.is_oracle() { self.oracle_.dim_ } else { self.num_col };
        let mut result = QpVector::new(dim);
        self.vec_mat(other, &mut result);
        result
    }

    /// computes this * mat, where "this" is a transposed matrix
    pub fn tran_mat_(&self, other: &MatrixBase) -> MatrixBase {
        debug_assert!(!self.is_oracle());
        let mut res = MatrixBase::default();
        res.num_row = self.num_col;
        res.num_col = other.num_col;

        res.start.push(0);
        let mut buffer_col = QpVector::new(other.num_row);
        let mut buffer_col_res = QpVector::new(self.num_col);
        for r in 0..other.num_col {
            other.extractcol(r, &mut buffer_col);
            self.vec_mat(&buffer_col, &mut buffer_col_res);
            for i in 0..buffer_col_res.num_nz as usize {
                res.index.push(buffer_col_res.index[i]);
                res.value.push(buffer_col_res.value[buffer_col_res.index[i] as usize]);
            }
            let s = res.start[r as usize] + buffer_col_res.num_nz;
            res.start.push(s);
        }
        res
    }

    pub fn extractcol<'a>(&self, col: HighsInt, target: &'a mut QpVector) -> &'a mut QpVector {
        let row_dim = if self.is_oracle() { self.oracle_.dim_ } else { self.num_row };
        let col_dim = if self.is_oracle() { self.oracle_.dim_ } else { self.num_col };
        debug_assert_eq!(target.dim, row_dim);
        target.reset();

        if col >= col_dim {
            debug_assert!(!self.is_oracle());
            target.index[0] = col - self.num_col;
            target.value[(col - self.num_col) as usize] = 1.0;
            target.num_nz = 1;
        } else {
            if self.num_col > 0 {
                let c = col as usize;
                for i in 0..(self.start[c + 1] - self.start[c]) as usize {
                    let el = self.start[c] as usize + i;
                    target.index[i] = self.index[el];
                    target.value[target.index[i] as usize] = self.value[el];
                }
                target.num_nz = self.start[c + 1] - self.start[c];
            }
            if self.is_oracle() {
                self.call_log("MatrixBase::extractcol", 0);
                if self.test_oracle() {
                    let mut oracle_num_entries = 0;
                    let mut oracle_index = vec![0 as HighsInt; self.oracle_.dim_ as usize];
                    let mut oracle_value = vec![0.0; self.oracle_.dim_ as usize];
                    self.oracle_.get_scattered_column(col, &mut oracle_num_entries, &mut oracle_index, &mut oracle_value);
                    debug_assert!(self.scattered_vector_rel_equal(
                        oracle_num_entries,
                        &oracle_index,
                        &oracle_value,
                        target.num_nz,
                        &target.index,
                        &target.value
                    ));
                }
                self.oracle_.get_scattered_column(col, &mut target.num_nz, &mut target.index, &mut target.value);
            }
        }
        target
    }

    /// `extractcol(col)`
    pub fn extractcol_new(&self, col: HighsInt) -> QpVector {
        debug_assert!(!self.is_oracle());
        let dim = if self.is_oracle() { self.oracle_.dim_ } else { self.num_row };
        let mut res = QpVector::new(dim);
        self.extractcol(col, &mut res);
        res
    }

    pub fn num_nz(&self) -> HighsInt {
        if self.is_oracle() {
            let mut nnz = 0;
            for i_col in 0..self.oracle_.dim_ {
                for i_row in 0..i_col {
                    if self.oracle_.entry(i_row, i_col) != 0.0 {
                        nnz += 2;
                    }
                }
                if self.oracle_.entry(i_col, i_col) != 0.0 {
                    nnz += 1;
                }
            }
            nnz
        } else {
            debug_assert!(self.start.len() >= self.num_col as usize);
            self.start[self.num_col as usize]
        }
    }

    pub fn is_diagonal(&self) -> bool {
        if self.is_oracle() {
            for i_col in 0..self.oracle_.dim_ {
                for i_row in 0..i_col {
                    if self.oracle_.entry(i_row, i_col) != 0.0 {
                        return false;
                    }
                }
            }
            return true;
        }
        // Only relevant if matrix is square
        debug_assert_eq!(self.num_col, self.num_row);
        self.num_nz() == self.num_col
    }
}

#[derive(Clone, Debug, Default)]
pub struct Matrix {
    pub tran: MatrixBase,
    pub has_transpose: bool,
    pub mat: MatrixBase,
}

impl Matrix {
    fn transpose(&mut self) {
        debug_assert!(!self.mat.is_oracle());
        if !self.has_transpose {
            let mat = &self.mat;
            let mut row_indices: Vec<Vec<HighsInt>> = vec![Vec::new(); mat.num_row as usize];
            let mut row_values: Vec<Vec<f64>> = vec![Vec::new(); mat.num_row as usize];

            for col in 0..mat.num_col as usize {
                for entry in mat.start[col]..mat.start[col + 1] {
                    let row = mat.index[entry as usize] as usize;
                    let val = mat.value[entry as usize];
                    row_indices[row].push(col as HighsInt);
                    row_values[row].push(val);
                }
            }
            let tran = &mut self.tran;
            tran.start.clear();
            tran.index.clear();
            tran.value.clear();
            tran.start.reserve(mat.num_row as usize + 1);
            tran.index.reserve(mat.index.len());
            tran.value.reserve(mat.value.len());

            tran.start.push(0);
            for row in 0..mat.num_row as usize {
                tran.index.extend_from_slice(&row_indices[row]);
                tran.value.extend_from_slice(&row_values[row]);
                let s = tran.start[row] + row_indices[row].len() as HighsInt;
                tran.start.push(s);
            }

            tran.num_col = mat.num_row;
            tran.num_row = mat.num_col;
        }
    }

    pub fn new(nr: HighsInt, nc: HighsInt) -> Self {
        let mut m = Matrix::default();
        m.mat.num_row = nr;
        m.mat.num_col = nc;
        m
    }

    /// `Matrix(const MatrixBase& m, bool needstran)`
    pub fn from_base(m: &MatrixBase, _needstran: bool) -> Self {
        Matrix { tran: MatrixBase::default(), has_transpose: false, mat: m.clone() }
    }

    pub fn append(&mut self, vec: &QpVector) {
        debug_assert!(!self.mat.is_oracle());
        if self.mat.num_col == 0 && self.mat.start.is_empty() {
            self.mat.start.push(0);
        }
        for i in 0..vec.num_nz as usize {
            self.mat.index.push(vec.index[i]);
            self.mat.value.push(vec.value[vec.index[i] as usize]);
        }
        let s = self.mat.start[self.mat.num_col as usize] + vec.num_nz;
        self.mat.start.push(s);
        self.mat.num_col += 1;
        self.has_transpose = false;
    }

    /// `append(idx, val, nnz)` and `append(num_nz, index, value)`
    pub fn append_arrays(&mut self, idx: &[HighsInt], val: &[f64], nnz: HighsInt) {
        debug_assert!(!self.mat.is_oracle());
        if self.mat.num_col == 0 && self.mat.start.is_empty() {
            self.mat.start.push(0);
        }
        for i in 0..nnz as usize {
            self.mat.index.push(idx[i]);
            self.mat.value.push(val[i]);
        }
        let s = self.mat.start[self.mat.num_col as usize] + nnz;
        self.mat.start.push(s);
        self.mat.num_col += 1;
        self.has_transpose = false;
    }

    pub fn dropcol(&mut self, mut col: HighsInt) {
        debug_assert!(!self.mat.is_oracle());
        debug_assert!(col < self.mat.num_col);
        self.has_transpose = false;
        let mat = &mut self.mat;
        let (b, e) = (mat.start[col as usize] as usize, mat.start[col as usize + 1] as usize);
        mat.index.drain(b..e);
        mat.value.drain(b..e);

        let num_elements_in_col = (e - b) as HighsInt;
        while col < mat.num_col {
            mat.start[col as usize] = mat.start[col as usize + 1] - num_elements_in_col;
            col += 1;
        }
        mat.start.pop();
        mat.num_col -= 1;
    }

    pub fn t(&mut self) -> &mut MatrixBase {
        if !self.has_transpose {
            self.transpose();
            self.has_transpose = true;
        }
        &mut self.tran
    }

    pub fn mat_mat(&self, other: &Matrix) -> Matrix {
        let mut res = Matrix::new(self.mat.num_row, 0);
        let mut buffer = QpVector::new(other.mat.num_row);
        let mut buffer2 = QpVector::new(self.mat.num_col);
        for col in 0..other.mat.num_col {
            other.mat.extractcol(col, &mut buffer);
            self.vec_mat(&buffer, &mut buffer2);
            res.append(&buffer2);
        }
        res
    }

    pub fn tran_mat(&self, other: &Matrix) -> Matrix {
        debug_assert!(!self.mat.is_oracle());
        let mut res = Matrix::new(self.mat.num_col, 0);
        let mut buffer = QpVector::new(other.mat.num_row);
        let mut buffer2 = QpVector::new(self.mat.num_row);
        for col in 0..other.mat.num_col {
            other.mat.extractcol(col, &mut buffer);
            self.mat.mat_vec(&buffer, &mut buffer2);
            res.append(&buffer2);
        }
        res
    }

    pub fn mat_vec<'a>(&self, other: &QpVector, target: &'a mut QpVector) -> &'a mut QpVector {
        self.mat.mat_vec(other, target)
    }

    pub fn mat_vec_new(&self, other: &QpVector) -> QpVector {
        self.mat.mat_vec_new(other)
    }

    pub fn vec_mat_new(&self, other: &QpVector) -> QpVector {
        self.mat.vec_mat_new(other)
    }

    pub fn vec_mat<'a>(&self, other: &QpVector, target: &'a mut QpVector) -> &'a mut QpVector {
        self.mat.vec_mat(other, target)
    }

    pub fn vec_mat_arrays(&self, index: &[HighsInt], value: &[f64], num_nz: HighsInt) -> QpVector {
        self.mat.vec_mat_arrays(index, value, num_nz)
    }

    pub fn report(&self, name: &str) {
        debug_assert!(!self.mat.is_oracle());
        if !name.is_empty() {
            print!("{}:", name);
        }
        println!("[{} x {}]", self.mat.num_row, self.mat.num_col);
        print!("start: ");
        for i in &self.mat.start {
            print!("{} ", i);
        }
        println!();
        print!("index: ");
        for i in &self.mat.index {
            print!("{} ", i);
        }
        println!();
        print!("value: ");
        for d in &self.mat.value {
            print!("{:.6} ", d);
        }
        println!();
    }
}
