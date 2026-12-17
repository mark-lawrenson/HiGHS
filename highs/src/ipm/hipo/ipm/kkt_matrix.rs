//! Port of `highs/ipm/hipo/ipm/KktMatrix.cpp`, `highs/ipm/hipo/ipm/KktMatrix.h`.
use super::super::{
    auxiliary::{
        auxiliary::{Clock, counts2_ptr},
        int_config::*,
    },
    factorhighs::symbolic::Symbolic,
};
use super::{info::*, model::Model, parameters::Regularisation, status::*};
use crate::lp_data::{
    h_const::kHighsIInf,
    highs_options::{kHipoAugmentedString, kHipoNormalEqString},
};

#[derive(Default)]
pub struct KktMatrix {
    pub ptr_ne: Vec<Int>,
    pub rows_ne: Vec<Int>,
    pub val_ne: Vec<f64>,
    pub ptr_a_rw: Vec<Int>,
    pub idx_a_rw: Vec<Int>,
    pub corr_a: Vec<Int>,
    pub ne_nz_limit: Int64,
    pub ne_ready: bool,
    pub as_ready: bool,
    pub ptr_as: Vec<Int>,
    pub rows_as: Vec<Int>,
    pub val_as: Vec<f64>,
    pub s: std::sync::Arc<Symbolic>,
}
impl KktMatrix {
    pub fn new() -> Self {
        Self {
            ne_nz_limit: kHighsIInf as Int64,
            ..Default::default()
        }
    }
    pub fn build_as_structure(&mut self, model: &Model, info: &mut Info) -> Int {
        let clock = Clock::new();
        let a = &model.a_;
        let q = &model.q_;
        let (n, m) = (a.num_col_, a.num_row_);
        let first = if model.qp() { q.num_nz() } else { n };
        let nz = first as i64 + m as i64 + a.num_nz() as i64;
        if nz >= kHighsIInf as i64 {
            return kErrorOverflow;
        }
        self.ptr_as.resize((n + m + 1) as usize, 0);
        self.rows_as.resize(nz as usize, 0);
        self.val_as.resize(nz as usize, 0.);
        let mut next = 0;
        for i in 0..n as usize {
            self.rows_as[next] = i as Int;
            next += 1;
            if model.qp() {
                debug_assert_eq!(q.index_[q.start_[i] as usize], i as Int);
                for el in q.start_[i] as usize + 1..q.start_[i + 1] as usize {
                    self.rows_as[next] = q.index_[el];
                    self.val_as[next] = -q.value_[el];
                    next += 1;
                }
            }
            for el in a.start_[i] as usize..a.start_[i + 1] as usize {
                self.rows_as[next] = n + a.index_[el];
                self.val_as[next] = a.value_[el];
                next += 1;
            }
            self.ptr_as[i + 1] = next as Int;
        }
        for i in n..n + m {
            self.rows_as[next] = i;
            next += 1;
            self.ptr_as[i as usize + 1] = self.ptr_as[i as usize] + 1;
        }
        info.times[kMatrixStructureTime_AS] = clock.stop();
        self.as_ready = true;
        kOk
    }
    pub fn build_as_values(&mut self, model: &Model, info: &mut Info, scaling: &[f64]) -> Int {
        debug_assert!(self.as_ready);
        let clock = Clock::new();
        for i in 0..model.a_.num_col_ as usize {
            let v = &mut self.val_as[self.ptr_as[i] as usize];
            *v = if scaling.is_empty() { -1. } else { -scaling[i] };
            if model.qp() {
                *v -= model.q_.diag(i as Int);
            }
        }
        info.times[kMatrixValuesTime] += clock.stop();
        kOk
    }
    pub fn build_ne_structure(&mut self, model: &Model, info: &mut Info) -> Int {
        let clock = Clock::new();
        let a = &model.a_;
        let (n, m, nz) = (
            a.num_col_ as usize,
            a.num_row_ as usize,
            a.num_nz() as usize,
        );
        self.ptr_a_rw = vec![0; m + 1];
        self.idx_a_rw = vec![0; nz];
        for &row in &a.index_[..nz] {
            self.ptr_a_rw[row as usize + 1] += 1;
        }
        for i in 0..m {
            self.ptr_a_rw[i + 1] += self.ptr_a_rw[i];
        }
        let mut temp = self.ptr_a_rw.clone();
        self.corr_a = vec![0; nz];
        for col in 0..n {
            for el in a.start_[col]..a.start_[col + 1] {
                let row = a.index_[el as usize] as usize;
                let pos = temp[row] as usize;
                self.corr_a[pos] = el;
                self.idx_a_rw[pos] = col as Int;
                temp[row] += 1;
            }
        }
        self.ptr_ne.clear();
        self.rows_ne.clear();
        self.rows_ne.reserve(model.ne_nz_lb_ as usize);
        let mut work = vec![0; m];
        let mut is_nz = vec![false; m];
        let mut temp_index = Vec::with_capacity(m);
        // Each row scans only the suffix of each intersecting column, starting at
        // its own entry. Preserve first occurrence order in the lower triangle.
        for row in 0..m {
            for el in self.ptr_a_rw[row] as usize..self.ptr_a_rw[row + 1] as usize {
                let col = self.idx_a_rw[el] as usize;
                for k in self.corr_a[el]..a.start_[col + 1] {
                    let r = a.index_[k as usize];
                    if !is_nz[r as usize] {
                        is_nz[r as usize] = true;
                        temp_index.push(r);
                    }
                }
            }
            if (self.rows_ne.len() + temp_index.len()) as i64 >= self.ne_nz_limit {
                info.times[kMatrixStructureTime_NE] = clock.stop();
                return kErrorOverflow;
            }
            work[row] = temp_index.len() as Int;
            for r in temp_index.drain(..) {
                self.rows_ne.push(r);
                is_nz[r as usize] = false;
            }
        }
        self.ptr_ne.resize(m + 1, 0);
        counts2_ptr(m as Int, &mut self.ptr_ne, &mut work);
        info.times[kMatrixStructureTime_NE] = clock.stop();
        self.ne_ready = true;
        kOk
    }
    pub fn build_ne_values(
        &mut self,
        model: &Model,
        info: &mut Info,
        regul: &Regularisation,
        scaling: &[f64],
    ) -> Int {
        debug_assert!(self.ne_ready);
        let clock = Clock::new();
        let a = &model.a_;
        let m = a.num_row_ as usize;
        self.val_ne.resize(self.rows_ne.len(), 0.);
        let mut work = vec![0.; m];
        for row in 0..m {
            for el in self.ptr_a_rw[row] as usize..self.ptr_a_rw[row + 1] as usize {
                let col = self.idx_a_rw[el] as usize;
                let corr = self.corr_a[el] as usize;
                let mut denom = if scaling.is_empty() { 1. } else { scaling[col] };
                denom += regul.primal;
                if model.qp() {
                    denom += model.q_.diag(col as Int);
                }
                let row_value = (1. / denom) * a.value_[corr];
                for k in corr..a.start_[col + 1] as usize {
                    work[a.index_[k] as usize] += row_value * a.value_[k];
                }
            }
            for el in self.ptr_ne[row] as usize..self.ptr_ne[row + 1] as usize {
                let i = self.rows_ne[el] as usize;
                self.val_ne[el] = work[i];
                work[i] = 0.;
            }
        }
        info.times[kMatrixValuesTime] += clock.stop();
        kOk
    }
    pub fn free_as_memory(&mut self) {
        self.ptr_as = vec![];
        self.rows_as = vec![];
        self.val_as = vec![];
        self.as_ready = false;
    }
    pub fn free_ne_memory(&mut self) {
        self.ptr_ne = vec![];
        self.rows_ne = vec![];
        self.val_ne = vec![];
        self.ptr_a_rw = vec![];
        self.idx_a_rw = vec![];
        self.corr_a = vec![];
        self.ne_ready = false;
    }
    pub fn is_as(&self) -> bool {
        self.as_ready && !self.ne_ready
    }
    pub fn is_ne(&self) -> bool {
        self.ne_ready && !self.as_ready
    }
    pub fn n(&self) -> Int {
        if self.is_ne() {
            self.ptr_ne.len() as Int - 1
        } else if self.is_as() {
            self.ptr_as.len() as Int - 1
        } else {
            -1
        }
    }
    pub fn nz(&self) -> Int {
        if self.is_ne() {
            self.rows_ne.len() as Int
        } else if self.is_as() {
            self.rows_as.len() as Int
        } else {
            -1
        }
    }
    pub fn nla(&self) -> &'static str {
        if self.is_ne() {
            kHipoNormalEqString
        } else if self.is_as() {
            kHipoAugmentedString
        } else {
            "empty"
        }
    }
    pub fn matrix(&self) -> (&[Int], &[Int], &[f64]) {
        if self.is_ne() {
            (&self.ptr_ne, &self.rows_ne, &self.val_ne)
        } else {
            debug_assert!(self.is_as());
            (&self.ptr_as, &self.rows_as, &self.val_as)
        }
    }
}
