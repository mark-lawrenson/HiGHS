//! Port of `highs/qpsolver/factor.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    basis::Basis,
    instance::Instance,
    matrix::Matrix,
    qpconst::QpModelStatus::{self, *},
    qpvector::QpVector,
};

#[derive(Default)]
pub struct CholeskyFactor {
    pub uptodate: bool,
    reduces: HighsInt,
    k: usize,
    stride: usize,
    l: Vec<f64>,
}
impl CholeskyFactor {
    fn resize(&mut self, n: usize) {
        let n = n.max(1);
        let mut new = vec![0.; n * n];
        let count = n.min(self.stride);
        for i in 0..count {
            new[i * n..i * n + count]
                .copy_from_slice(&self.l[i * self.stride..i * self.stride + count]);
        }
        self.l = new;
        self.stride = n;
    }
    pub fn recompute(&mut self, inst: &Instance, b: &Basis) -> Result<(), QpModelStatus> {
        let dim = b.inactive.len();
        self.reduces = 0;
        self.resize(dim);
        let mut temp = Matrix::new(dim as HighsInt, 0);
        let mut col = QpVector::new(inst.lp.num_col_);
        for j in 0..inst.lp.num_col_ {
            inst.q.mat.extractcol(j, &mut col);
            temp.append(&b.ztprod(&col));
        }
        let t = temp.t();
        let n = self.stride;
        for j in 0..dim {
            t.extractcol(j as HighsInt, &mut col);
            let orig = b.ztprod(&col);
            for i in 0..=j {
                let mut sum = 0.;
                for k in 0..i {
                    sum += self.l[k * n + j] * self.l[k * n + i];
                }
                let d = orig.value[i] - sum;
                if i == j {
                    if d <= 0. {
                        return Err(kNonConvex);
                    }
                    self.l[i * n + i] = d.sqrt();
                } else {
                    self.l[i * n + j] = d / self.l[i * n + i];
                }
            }
        }
        self.k = dim;
        self.uptodate = true;
        Ok(())
    }
    pub fn expand(
        &mut self,
        yp: &QpVector,
        gyp: &QpVector,
        l: &QpVector,
        curvature: f64,
    ) -> Result<(), QpModelStatus> {
        if !self.uptodate {
            return Ok(());
        }
        let lambda = if l.dim > 0 { curvature } else { gyp.dot(yp) };
        if !(lambda > 0.) {
            return Err(kNonConvex);
        }
        if self.stride <= self.k + 1 {
            self.resize(self.stride * 2);
        }
        for i in 0..self.k {
            self.l[i * self.stride + self.k] = l.value[i];
        }
        self.l[self.k * self.stride + self.k] = lambda.sqrt();
        self.k += 1;
        Ok(())
    }
    pub fn solve_l(
        &mut self,
        inst: &Instance,
        b: &Basis,
        rhs: &mut QpVector,
    ) -> Result<(), QpModelStatus> {
        if !self.uptodate {
            self.recompute(inst, b)?;
        }
        if self.k != rhs.dim as usize {
            return Err(kError);
        }
        let n = self.stride;
        for i in 0..self.k {
            for j in 0..i {
                rhs.value[i] -= rhs.value[j] * self.l[j * n + i];
            }
            rhs.value[i] /= self.l[i * n + i];
        }
        Ok(())
    }
    pub fn solve_lt(&self, rhs: &mut QpVector) {
        let n = self.stride;
        for i in (0..self.k).rev() {
            let mut sum = 0.;
            for j in (i + 1..self.k).rev() {
                sum += rhs.value[j] * self.l[i * n + j];
            }
            rhs.value[i] = (rhs.value[i] - sum) / self.l[i * n + i];
        }
    }
    pub fn solve(
        &mut self,
        inst: &Instance,
        b: &Basis,
        rhs: &mut QpVector,
    ) -> Result<(), QpModelStatus> {
        if !self.uptodate || self.reduces >= inst.lp.num_col_ / 2 {
            self.recompute(inst, b)?;
        }
        self.solve_l(inst, b, rhs)?;
        self.solve_lt(rhs);
        rhs.resparsify();
        Ok(())
    }
    fn eliminate(&mut self, i: usize, j: usize) {
        let n = self.stride;
        let a = self.l[i * n + i];
        let b = self.l[j * n + i];
        if b == 0. {
            return;
        }
        let z = (a * a + b * b).sqrt();
        let (c, s) = if z == 0. { (1., 0.) } else { (a / z, -b / z) };
        for k in 0..self.k {
            let x = self.l[i * n + k];
            let y = self.l[j * n + k];
            let pair = if s == 0. {
                if c > 0. { (x, y) } else { (-x, -y) }
            } else if c == 0. {
                if s > 0. { (-y, x) } else { (y, -x) }
            } else {
                (c * x - s * y, s * x + c * y)
            };
            self.l[i * n + k] = pair.0;
            self.l[j * n + k] = pair.1;
        }
        self.l[j * n + i] = 0.;
    }
    pub fn reduce(&mut self, d: &QpVector, p: usize, p_in_v: bool) {
        if !self.uptodate || self.k == 0 {
            return;
        }
        self.reduces += 1;
        let n = self.stride;
        let last = self.k - 1;
        for i in p..last {
            for j in 0..self.k {
                self.l.swap(i * n + j, (i + 1) * n + j);
            }
        }
        for i in 0..self.k {
            self.l[i * n + p..i * n + self.k].rotate_left(1);
        }
        if !p_in_v && self.k > 1 {
            for r in (0..p).rev() {
                self.eliminate(last, r);
            }
            for &idx in &d.index[..d.num_nz as usize] {
                let j = idx as usize;
                if j == p {
                    continue;
                }
                let offset = if j < p { j } else { j - 1 };
                self.l[last * n + offset] += -d.value[j] / d.value[p] * self.l[last * n + last];
            }
        }
        for i in 0..last {
            self.eliminate(i, last);
        }
        self.k -= 1;
    }
}
