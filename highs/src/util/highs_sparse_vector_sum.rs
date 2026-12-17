//! Port of `highs/util/HighsSparseVectorSum.h`.

use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::std_algo;

#[derive(Clone, Debug, Default)]
pub struct HighsSparseVectorSum {
    pub values: Vec<HighsCDouble>,
    pub nonzeroinds: Vec<HighsInt>,
}

impl HighsSparseVectorSum {
    pub fn new(dimension: HighsInt) -> Self {
        let mut s = HighsSparseVectorSum::default();
        s.set_dimension(dimension);
        s
    }

    pub fn set_dimension(&mut self, dimension: HighsInt) {
        self.values.resize(dimension as usize, HighsCDouble::new(0.0));
        self.nonzeroinds.reserve(dimension as usize);
    }

    /// Both C++ overloads: `add(index, double)` and `add(index, HighsCDouble)`.
    #[inline]
    pub fn add(&mut self, index: HighsInt, value: impl Into<HighsCDouble>) {
        let value = value.into();
        let i = index as usize;
        debug_assert!(index >= 0 && i < self.values.len());
        if self.values[i] != 0.0 {
            self.values[i] += value;
        } else {
            self.values[i] = value;
            self.nonzeroinds.push(index);
        }

        if self.values[i] == 0.0 {
            self.values[i] = HighsCDouble::new(f64::MIN_POSITIVE);
        }
    }

    #[inline]
    pub fn get_nonzeros(&self) -> &[HighsInt] {
        &self.nonzeroinds
    }

    /// `getValue<double>(index)`
    #[inline]
    pub fn get_value(&self, index: HighsInt) -> f64 {
        self.values[index as usize].to_f64()
    }

    /// `getValue<HighsCDouble>(index)`
    #[inline]
    pub fn get_value_cdouble(&self, index: HighsInt) -> HighsCDouble {
        self.values[index as usize]
    }

    pub fn clear(&mut self) {
        if 10 * self.nonzeroinds.len() < 3 * self.values.len() {
            for &i in &self.nonzeroinds {
                self.values[i as usize] = HighsCDouble::new(0.0);
            }
        } else {
            let n = self.values.len();
            self.values.clear();
            self.values.resize(n, HighsCDouble::new(0.0));
        }
        self.nonzeroinds.clear();
    }

    /// `std::partition` of the nonzero indices; returns the size of the part
    /// for which `pred` holds.
    pub fn partition(&mut self, pred: impl FnMut(&HighsInt) -> bool) -> HighsInt {
        std_algo::partition(&mut self.nonzeroinds, pred) as HighsInt
    }

    pub fn cleanup(&mut self, mut is_zero: impl FnMut(HighsInt, f64) -> bool) {
        let mut num_nz = self.nonzeroinds.len() as HighsInt;

        let mut i = num_nz - 1;
        while i >= 0 {
            let pos = self.nonzeroinds[i as usize];
            let val = self.values[pos as usize].to_f64();

            if is_zero(pos, val) {
                self.values[pos as usize] = HighsCDouble::new(0.0);
                num_nz -= 1;
                self.nonzeroinds.swap(num_nz as usize, i as usize);
            }
            i -= 1;
        }

        self.nonzeroinds.truncate(num_nz as usize);
    }
}
