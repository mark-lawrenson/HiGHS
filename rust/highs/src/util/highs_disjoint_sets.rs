//! Port of `highs/util/HighsDisjointSets.h`.

use crate::util::highs_int::HighsInt;

/// `HighsDisjointSets<kMinimalRepresentative>`.
#[derive(Clone, Debug, Default)]
pub struct HighsDisjointSets<const K_MINIMAL_REPRESENTATIVE: bool = false> {
    pub sizes: Vec<HighsInt>,
    pub sets: Vec<HighsInt>,
    pub link_compression_stack: Vec<HighsInt>,
}

impl<const K_MINIMAL_REPRESENTATIVE: bool> HighsDisjointSets<K_MINIMAL_REPRESENTATIVE> {
    pub fn new(num_items: HighsInt) -> Self {
        let mut d = HighsDisjointSets { sizes: Vec::new(), sets: Vec::new(), link_compression_stack: Vec::new() };
        d.reset(num_items);
        d
    }

    pub fn reset(&mut self, num_items: HighsInt) {
        self.sizes.clear();
        self.sizes.resize(num_items as usize, 1);
        self.sets.resize(num_items as usize, 0);
        for (i, s) in self.sets.iter_mut().enumerate() {
            *s = i as HighsInt;
        }
    }

    pub fn get_set(&mut self, mut item: HighsInt) -> HighsInt {
        debug_assert!(item >= 0 && (item as usize) < self.sets.len());
        let mut repr = self.sets[item as usize];

        if repr != self.sets[repr as usize] {
            loop {
                self.link_compression_stack.push(item);
                item = repr;
                repr = self.sets[repr as usize];
                if repr == self.sets[repr as usize] {
                    break;
                }
            }

            while let Some(i) = self.link_compression_stack.pop() {
                self.sets[i as usize] = repr;
            }

            self.sets[item as usize] = repr;
        }

        repr
    }

    pub fn get_set_size(&self, set: HighsInt) -> HighsInt {
        debug_assert!(self.sets[set as usize] == set);
        self.sizes[set as usize]
    }

    pub fn merge(&mut self, item1: HighsInt, item2: HighsInt) {
        let repr1 = self.get_set(item1);
        let repr2 = self.get_set(item2);
        debug_assert!(self.sizes.len() == self.sets.len());

        if repr1 == repr2 {
            return;
        }

        let (r1, r2) = (repr1 as usize, repr2 as usize);
        let keep_repr1 = if K_MINIMAL_REPRESENTATIVE { repr2 > repr1 } else { self.sizes[r1] > self.sizes[r2] };
        if keep_repr1 {
            self.sets[r2] = repr1;
            self.sizes[r1] += self.sizes[r2];
        } else {
            self.sets[r1] = repr2;
            self.sizes[r2] += self.sizes[r1];
        }
    }
}
