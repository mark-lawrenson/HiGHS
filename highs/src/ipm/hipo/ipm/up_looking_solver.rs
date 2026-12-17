//! Port of `highs/ipm/hipo/ipm/UpLookingSolver.cpp`, `highs/ipm/hipo/ipm/UpLookingSolver.h`.
use super::super::auxiliary::{auxiliary::*, int_config::*};
use super::{control::Control, kkt_matrix::KktMatrix, model::Model, parameters::*, status::*};
use crate::ext::qdldl::qdldl::{Highs_qdldl_etree, Highs_qdldl_factor_row};

#[derive(Default)]
pub struct UpLookingSolver {
    pub ptr_l_: Vec<Int64>,
    pub rows_l_: Vec<Int>,
    pub val_l_: Vec<f64>,
    pub regularisation_: Vec<f64>,
    pub signs_: Vec<Int>,
    pub parent_: Vec<Int>,
    pub flops_: f64,
}
impl UpLookingSolver {
    pub fn setup(&mut self, kkt: &KktMatrix, model: &Model) {
        let (ptr, rows, _) = kkt.matrix();
        let n = ptr.len() - 1;
        let mut pt = vec![0; n + 1];
        let mut rt = vec![0; rows.len()];
        transpose_vec(ptr, rows, &mut pt, &mut rt);
        permute_sym(kkt.s.iperm(), &mut pt, &mut rt, &mut vec![], false);
        self.parent_.resize(n, 0);
        let mut count = vec![0; n];
        Highs_qdldl_etree(
            n as Int,
            &pt,
            &rt,
            &mut self.parent_,
            &mut count,
            &mut vec![0; n],
        );
        let mut nz = 0;
        self.flops_ = 0.;
        for &i in &count {
            nz += i;
            self.flops_ += ((i - 1) * (i - 1)) as f64;
        }
        self.ptr_l_.resize(n + 1, 0);
        self.rows_l_.resize(nz as usize, 0);
        self.val_l_.resize(nz as usize, 0.);
        counts2_ptr(n as Int, &mut self.ptr_l_, &mut count);
        self.regularisation_ = vec![0.; n];
        self.signs_ = vec![1; n];
        if kkt.is_as() {
            self.signs_[..model.a_.num_col_ as usize].fill(-1);
        }
        permute_vector_inverse(&mut self.signs_, kkt.s.iperm());
    }
    pub fn factor(&mut self, kkt: &KktMatrix, regul: &Regularisation, control: &Control) -> Int {
        let (ptr, rows, val) = kkt.matrix();
        let n = ptr.len() - 1;
        let mut pt = vec![0; n + 1];
        let mut rt = vec![0; rows.len()];
        let mut vt = vec![0.; val.len()];
        transpose_val_vec(ptr, rows, val, &mut pt, &mut rt, &mut vt);
        permute_sym(kkt.s.iperm(), &mut pt, &mut rt, &mut vt, false);
        let mut mark = vec![0; n];
        let mut stack = vec![0; n];
        let mut revpattern = vec![0; n];
        let mut x = vec![0.; n];
        let mut next = self.ptr_l_.clone();
        let mut work = 0;
        for row in 0..n {
            if work >= kUplookTimeCheckWork {
                work = 0;
                if control.time_limit_reached() {
                    return kErrorFactorise;
                }
            }
            let mut d = Highs_qdldl_factor_row(
                row as Int,
                &pt,
                &rt,
                &vt,
                &self.parent_,
                &self.ptr_l_,
                &mut self.rows_l_,
                &mut self.val_l_,
                &mut next,
                &mut mark,
                &mut stack,
                &mut revpattern,
                &mut x,
                &mut work,
            );
            let old_pivot = d;
            let sign = self.signs_[row] as f64;
            if sign > 0. {
                d += regul.dual;
            } else {
                d -= regul.primal;
            }
            if d * sign < 1e-13 {
                d = 2e-7 * sign;
            }
            self.regularisation_[row] = d - old_pivot;
            self.val_l_[self.ptr_l_[row] as usize] = 1. / d;
            self.rows_l_[next[row] as usize] = row as Int;
            next[row] += 1;
        }
        kOk
    }
    pub fn solve(&self, x: &mut [f64], iperm: &[Int]) {
        permute_vector_inverse(x, iperm);
        for i in 0..x.len() {
            for el in self.ptr_l_[i] as usize + 1..self.ptr_l_[i + 1] as usize {
                x[self.rows_l_[el] as usize] -= self.val_l_[el] * x[i];
            }
        }
        for i in 0..x.len() {
            x[i] *= self.val_l_[self.ptr_l_[i] as usize];
        }
        for i in (0..x.len()).rev() {
            for el in self.ptr_l_[i] as usize + 1..self.ptr_l_[i + 1] as usize {
                x[i] -= self.val_l_[el] * x[self.rows_l_[el] as usize];
            }
        }
        permute_vector(x, iperm);
    }
}
