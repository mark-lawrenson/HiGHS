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
    // Permuted upper triangle, built once by setup, and for each of its
    // entries the position in the KKT values of the value it holds.
    pub ptr_t_: Vec<Int>,
    pub rows_t_: Vec<Int>,
    pub source_t_: Vec<Int>,
    pub val_t_: Vec<f64>,
}
impl UpLookingSolver {
    pub fn setup(&mut self, kkt: &KktMatrix, model: &Model) {
        let (ptr, rows, _) = kkt.matrix();
        let n = ptr.len() - 1;
        // Move the positions of the values with the pattern, so that each
        // factorisation only gathers values. Positions are below 2^53, so they
        // are exact as doubles.
        let position: Vec<f64> = (0..rows.len()).map(|el| el as f64).collect();
        let mut pt = vec![0; n + 1];
        let mut rt = vec![0; rows.len()];
        let mut position_t = vec![0.; rows.len()];
        transpose_val_vec(ptr, rows, &position, &mut pt, &mut rt, &mut position_t);
        permute_sym(kkt.s.iperm(), &mut pt, &mut rt, &mut position_t, false);
        self.source_t_ = position_t.iter().map(|&p| p as Int).collect();
        self.val_t_ = vec![0.; self.source_t_.len()];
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
        self.ptr_t_ = pt;
        self.rows_t_ = rt;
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
        let (ptr, _, val) = kkt.matrix();
        let n = ptr.len() - 1;
        // gather values into the permuted upper triangle
        for (v, &el) in self.val_t_.iter_mut().zip(&self.source_t_) {
            *v = val[el as usize];
        }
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
                &self.ptr_t_,
                &self.rows_t_,
                &self.val_t_,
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
        // Column i of L holds the diagonal first and then rows below i only,
        // so x[i] can be held in a local without changing any operation or
        // its order.
        let (ptr_l, rows_l, val_l) = (&self.ptr_l_, &self.rows_l_, &self.val_l_);
        for i in 0..x.len() {
            let xi = x[i];
            for el in ptr_l[i] as usize + 1..ptr_l[i + 1] as usize {
                x[rows_l[el] as usize] -= val_l[el] * xi;
            }
        }
        for i in 0..x.len() {
            x[i] *= val_l[ptr_l[i] as usize];
        }
        for i in (0..x.len()).rev() {
            let mut t = x[i];
            for el in ptr_l[i] as usize + 1..ptr_l[i + 1] as usize {
                t -= val_l[el] * x[rows_l[el] as usize];
            }
            x[i] = t;
        }
        permute_vector(x, iperm);
    }
}
