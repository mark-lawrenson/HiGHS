//! Port of `highs/qpsolver/qpvector.hpp`.
use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug)]
pub struct QpVector {
    pub num_nz: HighsInt,
    pub dim: HighsInt,
    pub index: Vec<HighsInt>,
    pub value: Vec<f64>,
}

impl QpVector {
    pub fn new(d: HighsInt) -> Self {
        QpVector { num_nz: 0, dim: d, index: vec![0; d as usize], value: vec![0.0; d as usize] }
    }

    pub fn reset(&mut self) {
        for i in 0..self.num_nz as usize {
            let ix = self.index[i] as usize;
            self.value[ix] = 0.0;
            self.index[i] = 0;
        }
        self.num_nz = 0;
    }

    pub fn repopulate(&mut self, other: &QpVector) -> &mut Self {
        self.reset();
        for i in 0..other.num_nz as usize {
            self.index[i] = other.index[i];
            let ix = self.index[i] as usize;
            self.value[ix] = other.value[ix];
        }
        self.num_nz = other.num_nz;
        self
    }

    /// `operator=`
    pub fn assign(&mut self, other: &QpVector) -> &mut Self {
        self.num_nz = other.num_nz;
        self.dim = other.dim;
        self.index.clone_from(&other.index);
        self.value.clone_from(&other.value);
        self
    }

    /// `unit(dim, u, target)`
    pub fn unit_into(_dim: HighsInt, u: HighsInt, target: &mut QpVector) -> &mut QpVector {
        target.reset();
        target.index[0] = u;
        target.value[u as usize] = 1.0;
        target.num_nz = 1;
        target
    }

    pub fn unit(dim: HighsInt, u: HighsInt) -> QpVector {
        let mut vec = QpVector::new(dim);
        vec.index[0] = u;
        vec.value[u as usize] = 1.0;
        vec.num_nz = 1;
        vec
    }

    pub fn report(&self, name: &str) {
        if !name.is_empty() {
            print!("{}: ", name);
        }
        for i in 0..self.num_nz as usize {
            print!("[{}] {:.6} ", self.index[i], self.value[self.index[i] as usize]);
        }
        println!();
    }

    pub fn norm2(&self) -> f64 {
        let mut val = 0.0;
        for i in 0..self.num_nz as usize {
            let v = self.value[self.index[i] as usize];
            val += v * v;
        }
        val
    }

    pub fn sanitize(&mut self, threshold: f64) {
        let mut new_idx = 0usize;
        for i in 0..self.num_nz as usize {
            let ix = self.index[i] as usize;
            if self.value[ix].abs() > threshold {
                self.index[new_idx] = self.index[i];
                new_idx += 1;
            } else {
                self.value[ix] = 0.0;
                self.index[i] = 0;
            }
        }
        self.num_nz = new_idx as HighsInt;
    }

    pub fn resparsify(&mut self) {
        self.num_nz = 0;
        for i in 0..self.dim as usize {
            if self.value[i] != 0.0 {
                self.index[self.num_nz as usize] = i as HighsInt;
                self.num_nz += 1;
            }
        }
    }

    pub fn scale(&mut self, a: f64) -> &mut Self {
        for i in 0..self.num_nz as usize {
            let ix = self.index[i] as usize;
            self.value[ix] *= a;
        }
        self
    }

    /// `saxpy(a, b, x)`: this = a*this + b*x
    pub fn saxpy2(&mut self, a: f64, b: f64, x: &QpVector) -> &mut Self {
        self.scale(a);
        self.saxpy(b, x);
        self
    }

    pub fn saxpy(&mut self, a: f64, x: &QpVector) -> &mut Self {
        self.sanitize(0.0);
        for i in 0..x.num_nz as usize {
            let xi = x.index[i] as usize;
            if self.value[xi] == 0.0 {
                self.index[self.num_nz as usize] = x.index[i];
                self.num_nz += 1;
            }
            self.value[xi] += a * x.value[xi];
        }
        self.resparsify();
        self
    }

    /// `operator+`
    pub fn add(&self, other: &QpVector) -> QpVector {
        let mut result = QpVector::new(self.dim);
        for i in 0..self.dim as usize {
            result.value[i] = self.value[i] + other.value[i];
            if result.value[i] != 0.0 {
                result.index[result.num_nz as usize] = i as HighsInt;
                result.num_nz += 1;
            }
        }
        result
    }

    /// `operator-`
    pub fn sub(&self, other: &QpVector) -> QpVector {
        let mut result = QpVector::new(self.dim);
        for i in 0..self.dim as usize {
            result.value[i] = self.value[i] - other.value[i];
            if result.value[i] != 0.0 {
                result.index[result.num_nz as usize] = i as HighsInt;
                result.num_nz += 1;
            }
        }
        result
    }

    /// unary `operator-`
    pub fn neg(&self) -> QpVector {
        let mut result = QpVector::new(self.dim);
        for i in 0..self.num_nz as usize {
            result.index[i] = self.index[i];
            let ix = self.index[i] as usize;
            result.value[ix] = -self.value[ix];
        }
        result.num_nz = self.num_nz;
        result
    }

    /// `operator*(double)`
    pub fn mul(&self, d: f64) -> QpVector {
        let mut result = QpVector::new(self.dim);
        for i in 0..self.num_nz as usize {
            result.index[i] = self.index[i];
            let ix = self.index[i] as usize;
            result.value[ix] = d * self.value[ix];
        }
        result.num_nz = self.num_nz;
        result
    }

    pub fn dot(&self, other: &QpVector) -> f64 {
        let mut dot = 0.0;
        for i in 0..self.num_nz as usize {
            let ix = self.index[i] as usize;
            dot += self.value[ix] * other.value[ix];
        }
        dot
    }

    /// `dot(idx, val, nnz)`
    pub fn dot_arrays(&self, idx: &[HighsInt], val: &[f64], nnz: HighsInt) -> f64 {
        let mut dot = 0.0;
        for i in 0..nnz as usize {
            dot += self.value[idx[i] as usize] * val[i];
        }
        dot
    }

    /// `operator+=`
    pub fn add_assign(&mut self, other: &QpVector) -> &mut Self {
        for i in 0..other.num_nz as usize {
            let ix = other.index[i] as usize;
            self.value[ix] += other.value[ix];
        }
        self.resparsify();
        self
    }

    /// `operator*=`
    pub fn mul_assign(&mut self, d: f64) -> &mut Self {
        for i in 0..self.num_nz as usize {
            let ix = self.index[i] as usize;
            self.value[ix] *= d;
        }
        self
    }
}
