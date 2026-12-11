//! Port of `highs/util/HVector.h`.

pub use crate::util::h_vector_base::HVectorBase;

pub type HVector = HVectorBase<f64>;
pub type HVector_ptr = *mut HVector;
