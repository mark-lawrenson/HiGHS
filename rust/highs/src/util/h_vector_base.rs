//! Port of `highs/util/HVectorBase.cpp`, `highs/util/HVectorBase.h`.
use crate::lp_data::h_const::{kHighsTiny, kHighsZero};
use crate::util::highs_int::HighsInt;
use crate::util::highs_type::HighsBool;

/// The real types an `HVectorBase` holds: `f64` (`HVector`) and, in C++,
/// `HighsCDouble` (`HVectorQuad`, which nothing outside HVector uses).
pub trait HVectorReal: Copy + Default + PartialEq + core::fmt::Debug {
    fn zero() -> Self;
    /// `abs(value) < kHighsTiny`, in the type's own arithmetic
    fn abs_lt(self, tolerance: f64) -> bool;
    /// `(double)value`
    fn to_f64(self) -> f64;
    /// `value * value` added to `self`
    fn add_square(self, value: Self) -> Self;
}

impl HVectorReal for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn abs_lt(self, tolerance: f64) -> bool {
        self.abs() < tolerance
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn add_square(self, value: Self) -> Self {
        self + value * value
    }
}

#[derive(Debug, Clone)]
pub struct HVectorBase<Real: HVectorReal> {
    /// Dimension of the vector
    pub size: HighsInt,
    /// Number of nonzeros
    pub count: HighsInt,
    /// Packed indices of nonzeros
    pub index: Vec<HighsInt>,
    /// Full-length array of values
    pub array: Vec<Real>,
    /// Synthetic clock for operations with this vector
    pub synthetic_tick: f64,
    /// Working buffer for UPDATE
    pub cwork: Vec<HighsBool>,
    /// integer working buffer for UPDATE
    pub iwork: Vec<HighsInt>,
    /// Allows vectors to be linked for PAMI
    // SAFETY: set only by HEkkDualMulti to vectors it owns, which outlive the
    // update that follows the links; null otherwise.
    pub next: *mut HVectorBase<Real>,
    /// Flag to indicate whether to pack or not
    pub pack_flag: bool,
    /// Number of nonzeros packed
    pub pack_count: HighsInt,
    /// Packed indices
    pub pack_index: Vec<HighsInt>,
    /// Packed values
    pub pack_value: Vec<Real>,
}

// SAFETY: `next` is only followed by the thread that set it, during an
// update; the vectors themselves are plain data.
unsafe impl<Real: HVectorReal + Send> Send for HVectorBase<Real> {}
unsafe impl<Real: HVectorReal + Sync> Sync for HVectorBase<Real> {}

impl<Real: HVectorReal> Default for HVectorBase<Real> {
    fn default() -> Self {
        // The C++ leaves the scalars uninitialised until setup()
        HVectorBase {
            size: 0,
            count: 0,
            index: Vec::new(),
            array: Vec::new(),
            synthetic_tick: 0.0,
            cwork: Vec::new(),
            iwork: Vec::new(),
            next: core::ptr::null_mut(),
            pack_flag: false,
            pack_count: 0,
            pack_index: Vec::new(),
            pack_value: Vec::new(),
        }
    }
}

impl<Real: HVectorReal> HVectorBase<Real> {
    /// Initialise a vector
    pub fn setup(&mut self, size_: HighsInt) {
        self.size = size_;
        self.count = 0;
        self.index.resize(self.size as usize, 0);
        self.array.clear();
        self.array.resize(self.size as usize, Real::zero());
        self.cwork.clear();
        self.cwork.resize((self.size + 6400) as usize, 0); // MAX invert
        self.iwork.clear();
        self.iwork.resize((self.size * 4) as usize, 0);

        self.pack_count = 0;
        self.pack_index.resize(self.size as usize, 0);
        self.pack_value.resize(self.size as usize, Real::zero());

        self.pack_flag = false;
        self.synthetic_tick = 0.0;
        self.next = core::ptr::null_mut();
    }

    /// Clear the vector
    pub fn clear(&mut self) {
        let dense_clear = self.count < 0 || self.count as f64 > self.size as f64 * 0.3;
        if dense_clear {
            self.array.clear();
            self.array.resize(self.size as usize, Real::zero());
        } else {
            for i in 0..self.count as usize {
                let ix = self.index[i] as usize;
                self.array[ix] = Real::zero();
            }
        }
        self.clear_scalars();
    }

    /// Clear just the scalars
    pub fn clear_scalars(&mut self) {
        self.pack_flag = false;
        self.count = 0;
        self.synthetic_tick = 0.0;
        self.next = core::ptr::null_mut();
    }

    /// Zero values in Vector.array that do not exceed kHighsTiny in
    /// magnitude, maintaining index if it is well defined
    pub fn tight(&mut self) {
        let mut total_count: HighsInt = 0;
        if self.count < 0 {
            for val in self.array.iter_mut() {
                if val.abs_lt(kHighsTiny) {
                    *val = Real::zero();
                }
            }
        } else {
            for i in 0..self.count as usize {
                let my_index = self.index[i];
                let value = self.array[my_index as usize];
                if !value.abs_lt(kHighsTiny) {
                    self.index[total_count as usize] = my_index;
                    total_count += 1;
                } else {
                    self.array[my_index as usize] = Real::zero();
                }
            }
            self.count = total_count;
        }
    }

    /// Packing (if packFlag set): Pack values/indices in Vector.array into
    /// packValue/Index
    pub fn pack(&mut self) {
        if !self.pack_flag {
            return;
        }
        self.pack_flag = false;
        self.pack_count = 0;
        for i in 0..self.count as usize {
            let ipack = self.index[i];
            self.pack_index[self.pack_count as usize] = ipack;
            self.pack_value[self.pack_count as usize] = self.array[ipack as usize];
            self.pack_count += 1;
        }
    }

    /// Possibly determine the indices from scratch by passing through the
    /// array
    pub fn re_index(&mut self) {
        if self.count >= 0 && self.count as f64 <= self.size as f64 * 0.1 {
            return;
        }
        let dim = self.size as usize;
        let mut num_nz: usize = 0;
        for i in 0..dim {
            self.index[num_nz] = i as HighsInt;
            num_nz += (self.array[i].to_f64() != 0.0) as usize;
        }
        self.count = num_nz as HighsInt;
    }

    /// Compute the squared 2-norm of the vector
    pub fn norm2(&self) -> Real {
        let mut result = Real::zero();
        for i in 0..self.count as usize {
            let value = self.array[self.index[i] as usize];
            result = result.add_square(value);
        }
        result
    }

    pub fn is_equal(&self, v0: &HVectorBase<Real>) -> bool {
        if self.size != v0.size {
            return false;
        }
        if self.count != v0.count {
            return false;
        }
        if self.index != v0.index {
            return false;
        }
        if self.array != v0.array {
            return false;
        }
        if self.synthetic_tick != v0.synthetic_tick {
            return false;
        }
        true
    }
}

impl HVectorBase<f64> {
    /// Copy from another HVector structure to this instance
    pub fn copy(&mut self, from: &HVectorBase<f64>) {
        self.clear();
        self.synthetic_tick = from.synthetic_tick;
        let from_count = from.count;
        self.count = from_count;
        for i in 0..from_count as usize {
            let i_from = from.index[i];
            let x_from = from.array[i_from as usize];
            self.index[i] = i_from;
            self.array[i_from as usize] = x_from;
        }
    }

    /// Add a multiple pivot_x of *pivot into this vector, maintaining
    /// indices of nonzeros but not tracking cancellation
    pub fn saxpy(&mut self, pivot_x: f64, pivot: &HVectorBase<f64>) {
        let mut work_count = self.count;
        for k in 0..pivot.count as usize {
            let i_row = pivot.index[k];
            let x0 = self.array[i_row as usize];
            let x1 = x0 + pivot_x * pivot.array[i_row as usize];
            if x0 == 0.0 {
                self.index[work_count as usize] = i_row;
                work_count += 1;
            }
            self.array[i_row as usize] = if x1.abs() < kHighsTiny { kHighsZero } else { x1 };
        }
        self.count = work_count;
    }
}
