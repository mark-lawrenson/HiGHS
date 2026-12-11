//! Port of `highs/ipm/ipx/indexed_vector.cc`, `indexed_vector.h`.

use super::ipx_internal::*;

/// A dense vector with an optional pattern of its nonzeros. nnz_ < 0 means
/// the pattern is unknown.
#[derive(Debug, Clone, Default)]
pub struct IndexedVector {
    pub elements_: Vector,
    pub pattern_: Vec<Int>,
    pub nnz_: Int,
}

impl IndexedVector {
    pub fn new(dim: Int) -> Self {
        IndexedVector { elements_: vec![0.0; dim as usize], pattern_: vec![0; dim as usize], nnz_: 0 }
    }
    pub fn dim(&self) -> Int {
        self.elements_.len() as Int
    }
    pub fn sparse(&self) -> bool {
        self.nnz() >= 0 && (self.nnz() as f64) <= kHypersparseThreshold * self.dim() as f64
    }
    pub fn nnz(&self) -> Int {
        self.nnz_
    }
    pub fn invalidate_pattern(&mut self) {
        self.nnz_ = -1;
    }
    pub fn set_nnz(&mut self, new_nnz: Int) {
        self.nnz_ = new_nnz;
    }
    pub fn elements(&self) -> &[f64] {
        &self.elements_
    }
    pub fn elements_mut(&mut self) -> &mut [f64] {
        &mut self.elements_
    }
    pub fn pattern(&self) -> &[Int] {
        &self.pattern_
    }
    pub fn pattern_mut(&mut self) -> &mut [Int] {
        &mut self.pattern_
    }
    pub fn set_to_zero(&mut self) {
        if self.sparse() {
            for p in 0..self.nnz_ as usize {
                self.elements_[self.pattern_[p] as usize] = 0.0;
            }
        } else {
            self.elements_.fill(0.0);
        }
        self.nnz_ = 0;
    }
}

impl std::ops::Index<Int> for IndexedVector {
    type Output = f64;
    fn index(&self, i: Int) -> &f64 {
        &self.elements_[i as usize]
    }
}
impl std::ops::IndexMut<Int> for IndexedVector {
    fn index_mut(&mut self, i: Int) -> &mut f64 {
        &mut self.elements_[i as usize]
    }
}

/// Call c(i, v[i]) for each i in the pattern, or for every i if v is not
/// sparse.
pub fn for_each_nonzero(v: &IndexedVector, mut c: impl FnMut(Int, f64)) {
    if v.sparse() {
        for p in 0..v.nnz() as usize {
            let i = v.pattern_[p];
            c(i, v.elements_[i as usize]);
        }
    } else {
        for i in 0..v.dim() {
            c(i, v.elements_[i as usize]);
        }
    }
}

/// The non-const overload: c may change v[i].
pub fn for_each_nonzero_mut(v: &mut IndexedVector, mut c: impl FnMut(Int, &mut f64)) {
    if v.sparse() {
        for p in 0..v.nnz() as usize {
            let i = v.pattern_[p];
            c(i, &mut v.elements_[i as usize]);
        }
    } else {
        for i in 0..v.dim() {
            c(i, &mut v.elements_[i as usize]);
        }
    }
}

/// `Dot(const IndexedVector&, const Vector&)`.
pub fn dot_indexed(x: &IndexedVector, y: &[f64]) -> f64 {
    let mut d = 0.0;
    for_each_nonzero(x, |p, f| d += y[p as usize] * f);
    d
}
