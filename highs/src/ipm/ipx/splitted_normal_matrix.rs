//! Port of `highs/ipm/ipx/splitted_normal_matrix.cc`, `highs/ipm/ipx/splitted_normal_matrix.h`.

use super::{
    basis::*,
    ipx_internal::*,
    linear_operator::LinearOperator,
    sparse_matrix::*,
    timer::Timer,
    utils::{dot, inverse_perm},
};
use crate::util::highs_c_double::HighsCDouble as DD;

fn precise_solve(a: &SparseMatrix, x: &mut [DD], transpose: bool, lower: bool, unit: bool) {
    for step in 0..a.cols() {
        let j = if transpose != lower {
            step
        } else {
            a.cols() - 1 - step
        };
        let begin = a.begin(j) + (lower && !unit) as Int;
        let end = a.end(j) - (!lower && !unit) as Int;
        let j = j as usize;
        if transpose {
            let mut sum = DD::default();
            for k in begin..end {
                sum += x[a.index(k) as usize] * a.value(k);
            }
            x[j] -= sum;
        }
        if !unit {
            x[j] /= a.value(if lower { begin - 1 } else { end });
        }
        if !transpose {
            for k in begin..end {
                let v = x[j] * a.value(k);
                x[a.index(k) as usize] -= v;
            }
        }
    }
}

#[derive(Default)]
pub struct SplittedNormalMatrix {
    l: SparseMatrix,
    u: SparseMatrix,
    n: SparseMatrix,
    pub colperm: Vec<Int>,
    free: Vec<usize>,
    work: Vector,
    pub precise: bool,
    pub time_b: f64,
    pub time_bt: f64,
    pub time_nnt: f64,
}
impl SplittedNormalMatrix {
    pub fn prepare(&mut self, basis: &Basis, scale: &[f64]) {
        let m = basis.model().rows() as usize;
        self.colperm.resize(m, 0);
        self.work.resize(m, 0.);
        self.free.clear();
        self.n.clear();
        let mut rows = vec![0; m];
        basis.get_lu_factors(
            Some(&mut self.l),
            Some(&mut self.u),
            Some(&mut rows),
            Some(&mut self.colperm),
        );
        for (k, &p) in self.colperm.iter().enumerate() {
            let j = basis.at(p);
            if basis.status_of(j) == BASIC {
                scale_column(&mut self.u, k as Int, scale[j as usize]);
            } else {
                self.free.push(k);
            }
        }
        let nonbasic: Vec<_> = (0..scale.len() as Int)
            .filter(|&j| basis.status_of(j) == NONBASIC)
            .collect();
        self.n = copy_columns(basis.model().ai(), &nonbasic);
        permute_rows(&mut self.n, &inverse_perm(&rows));
        for (k, &j) in nonbasic.iter().enumerate() {
            scale_column(&mut self.n, k as Int, scale[j as usize]);
        }
    }
    pub fn reset_time(&mut self) {
        self.time_b = 0.;
        self.time_bt = 0.;
        self.time_nnt = 0.;
    }
    fn apply_precise(&mut self, rhs: &[f64], lhs: &mut [f64]) -> f64 {
        let mut w: Vec<_> = rhs.iter().copied().map(DD::from).collect();
        let mut z = vec![DD::default(); rhs.len()];
        let mut t = Timer::default();
        precise_solve(&self.u, &mut w, true, false, false);
        precise_solve(&self.l, &mut w, true, true, true);
        self.time_bt += t.elapsed();
        t.reset(false);
        let mut energy = DD::default();
        let n = &self.n;
        for j in 0..n.cols() {
            let mut d = DD::default();
            for k in n.begin(j)..n.end(j) {
                d += w[n.index(k) as usize] * n.value(k);
            }
            d.renormalize();
            energy += d * d;
            for k in n.begin(j)..n.end(j) {
                z[n.index(k) as usize] += d * n.value(k);
            }
        }
        self.time_nnt += t.elapsed();
        t.reset(false);
        precise_solve(&self.l, &mut z, false, true, true);
        precise_solve(&self.u, &mut z, false, false, false);
        self.time_b += t.elapsed();
        for i in 0..rhs.len() {
            lhs[i] = (z[i] + rhs[i]).to_f64();
            energy += DD::from(rhs[i]) * rhs[i];
        }
        energy.to_f64()
    }
}
impl LinearOperator for SplittedNormalMatrix {
    fn _apply(&mut self, rhs: &[f64], lhs: &mut [f64], product: Option<&mut f64>) {
        let energy = if self.precise {
            Some(self.apply_precise(rhs, lhs))
        } else {
            self.work.copy_from_slice(rhs);
            let mut t = Timer::default();
            backward_solve(&self.l, &self.u, &mut self.work);
            self.time_bt += t.elapsed();
            lhs.fill(0.);
            t.reset(false);
            add_normal_product(&self.n, None, &self.work, lhs);
            self.time_nnt += t.elapsed();
            t.reset(false);
            forward_solve(&self.l, &self.u, lhs);
            self.time_b += t.elapsed();
            for i in 0..rhs.len() {
                lhs[i] += rhs[i];
            }
            None
        };
        for &i in &self.free {
            lhs[i] = 0.;
        }
        if let Some(p) = product {
            *p = energy.unwrap_or_else(|| dot(rhs, lhs));
        }
    }
}
