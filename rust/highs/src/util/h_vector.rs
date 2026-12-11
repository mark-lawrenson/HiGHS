//! Port of `highs/util/HVector.h`.
pub use crate::util::h_vector_base::HVectorBase;

pub type HVector = HVectorBase<f64>;
// HVectorQuad = HVectorBase<HighsCDouble> is unused outside HVector in the C++;
// it gets an alias once something needs it.
pub type HVectorPtr = *mut HVector;
