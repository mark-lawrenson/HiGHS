//! Port of `highs/simplex/HSimplexNlaProductForm.cpp`.
use crate::simplex::h_simplex_nla::ProductFormUpdate;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;

impl ProductFormUpdate {
    pub fn clear(&mut self) {
        todo!()
    }
    pub fn setup(&mut self, num_row: HighsInt, expected_density: f64) {
        todo!()
    }
    pub fn update(&mut self, aq: &HVector, i_row: &mut HighsInt) -> HighsInt {
        todo!()
    }
    pub fn btran(&self, rhs: &mut HVector) {
        todo!()
    }
    pub fn ftran(&self, rhs: &mut HVector) {
        todo!()
    }
}
