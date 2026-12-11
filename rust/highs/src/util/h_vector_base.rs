//! Port of `highs/util/HVectorBase.cpp`, `highs/util/HVectorBase.h`.

use crate::util::highs_int::HighsInt;
use crate::util::highs_type::HighsBool;

// The fields of HVectorBase, declared by util so that HighsSparseMatrix
// compiles; factor owns this file and its methods.
#[derive(Clone, Debug)]
pub struct HVectorBase<Real> {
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
    pub next: *mut HVectorBase<Real>,
    /// Flag to indicate whether to pack or not
    pub packFlag: bool,
    /// Number of nonzeros packed
    pub packCount: HighsInt,
    /// Packed indices
    pub packIndex: Vec<HighsInt>,
    /// Packed values
    pub packValue: Vec<Real>,
}

impl<Real> Default for HVectorBase<Real> {
    fn default() -> Self {
        HVectorBase {
            size: 0,
            count: 0,
            index: Vec::new(),
            array: Vec::new(),
            synthetic_tick: 0.0,
            cwork: Vec::new(),
            iwork: Vec::new(),
            next: std::ptr::null_mut(),
            packFlag: false,
            packCount: 0,
            packIndex: Vec::new(),
            packValue: Vec::new(),
        }
    }
}

impl<Real: Clone + Default> HVectorBase<Real> {
    pub fn setup(&mut self, size_: HighsInt) {
        todo!()
    }
}
