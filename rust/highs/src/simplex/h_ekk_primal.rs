//! Port of `highs/simplex/HEkkPrimal.cpp`, `highs/simplex/HEkkPrimal.h`.
use crate::lp_data::highs_status::HighsStatus;
use crate::simplex::h_ekk::HEkk;

pub struct HEkkPrimal {
    // SAFETY: the HEkk that builds this HEkkPrimal on its stack outlives it.
    pub ekk_instance_: *mut HEkk,
}

impl HEkkPrimal {
    pub fn new(simplex: &mut HEkk) -> Self {
        HEkkPrimal { ekk_instance_: simplex }
    }

    pub fn solve(&mut self, force_phase2: bool) -> HighsStatus {
        todo!()
    }
}
