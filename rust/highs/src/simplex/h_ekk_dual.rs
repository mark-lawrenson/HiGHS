//! Port of `highs/simplex/HEkkDual.cpp`, `highs/simplex/HEkkDual.h`.
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::h_ekk::HEkk;

pub struct HEkkDual {
    // SAFETY: the HEkk that builds this HEkkDual on its stack outlives it.
    pub ekk_instance_: *mut HEkk,
}

impl HEkkDual {
    pub fn new(simplex: &mut HEkk) -> Self {
        HEkkDual { ekk_instance_: simplex }
    }

    pub fn solve(&mut self, force_phase2: bool) -> HighsStatus {
        todo!()
    }
}
