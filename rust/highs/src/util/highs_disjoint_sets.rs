//! Port of `highs/util/HighsDisjointSets.h`.

use crate::util::highs_int::HighsInt;

// Fields and signatures added by presolve (HighsSymmetry); util ports the bodies.
/// `HighsDisjointSets<kMinimalRepresentative>`.
#[derive(Clone, Debug, Default)]
pub struct HighsDisjointSets<const K_MINIMAL_REPRESENTATIVE: bool = false> {
    pub sizes: Vec<HighsInt>,
    pub sets: Vec<HighsInt>,
    pub link_compression_stack: Vec<HighsInt>,
}

impl<const K_MINIMAL_REPRESENTATIVE: bool> HighsDisjointSets<K_MINIMAL_REPRESENTATIVE> {
    pub fn new(num_items: HighsInt) -> Self {
        todo!("HighsDisjointSets::HighsDisjointSets")
    }
    pub fn reset(&mut self, num_items: HighsInt) {
        todo!("HighsDisjointSets::reset")
    }
    pub fn get_set(&mut self, item: HighsInt) -> HighsInt {
        todo!("HighsDisjointSets::getSet")
    }
    pub fn get_set_size(&self, set: HighsInt) -> HighsInt {
        todo!("HighsDisjointSets::getSetSize")
    }
    pub fn merge(&mut self, item1: HighsInt, item2: HighsInt) {
        todo!("HighsDisjointSets::merge")
    }
}
