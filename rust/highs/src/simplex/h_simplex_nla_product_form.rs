//! Port of `highs/simplex/HSimplexNlaProductForm.cpp`.
use crate::lp_data::h_const::kHighsTiny;
use crate::simplex::h_simplex_nla::ProductFormUpdate;
use crate::simplex::simplex_const::{kRebuildReasonNo, kRebuildReasonPossiblySingularBasis, kRebuildReasonUpdateLimitReached};
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;

const kProductFormExtraEntries: HighsInt = 1000;
const kProductFormMaxUpdates: HighsInt = 50;
const kProductFormPivotTolerance: f64 = 1e-8;

impl ProductFormUpdate {
    pub fn clear(&mut self) {
        self.valid_ = false;
        self.num_row_ = 0;
        self.update_count_ = 0;
        self.pivot_index_.clear();
        self.pivot_value_.clear();
        self.start_.clear();
        self.index_.clear();
        self.value_.clear();
    }
    pub fn setup(&mut self, num_row: HighsInt, expected_density: f64) {
        self.valid_ = true;
        self.num_row_ = num_row;
        self.update_count_ = 0;
        self.start_.push(0);
        // C++: HighsInt = int + int * HighsInt * double, truncated
        let reserve_entry_space = (kProductFormExtraEntries as f64
            + (kProductFormMaxUpdates * num_row) as f64 * expected_density) as HighsInt;
        self.index_.reserve(reserve_entry_space.max(0) as usize);
        self.value_.reserve(reserve_entry_space.max(0) as usize);
    }
    pub fn update(&mut self, aq: &HVector, i_row: &mut HighsInt) -> HighsInt {
        let pivot_row = *i_row;
        debug_assert!(0 <= pivot_row && pivot_row < self.num_row_);
        if self.update_count_ >= kProductFormMaxUpdates {
            return kRebuildReasonUpdateLimitReached;
        }
        let pivot = aq.array[pivot_row as usize];
        if pivot.abs() < kProductFormPivotTolerance {
            return kRebuildReasonPossiblySingularBasis;
        }
        self.pivot_index_.push(pivot_row);
        self.pivot_value_.push(pivot);
        for i_x in 0..aq.count as usize {
            let i_row = aq.index[i_x];
            if i_row == pivot_row {
                continue;
            }
            self.index_.push(i_row);
            self.value_.push(aq.array[i_row as usize]);
        }
        self.start_.push(self.index_.len() as HighsInt);
        self.update_count_ += 1;
        kRebuildReasonNo
    }
    pub fn btran(&self, rhs: &mut HVector) {
        if !self.valid_ {
            return;
        }
        debug_assert!(rhs.size == self.num_row_);
        debug_assert!(self.start_.len() as HighsInt == self.update_count_ + 1);
        for i_x in (0..self.update_count_ as usize).rev() {
            let pivot_index = self.pivot_index_[i_x] as usize;
            let mut pivot_value = rhs.array[pivot_index];
            for i_el in self.start_[i_x] as usize..self.start_[i_x + 1] as usize {
                pivot_value -= self.value_[i_el] * rhs.array[self.index_[i_el] as usize];
            }
            pivot_value /= self.pivot_value_[i_x];
            if rhs.array[pivot_index] == 0.0 {
                rhs.index[rhs.count as usize] = pivot_index as HighsInt;
                rhs.count += 1;
            }
            rhs.array[pivot_index] = if pivot_value.abs() < kHighsTiny { 1e-100 } else { pivot_value };
        }
    }
    pub fn ftran(&self, rhs: &mut HVector) {
        if !self.valid_ {
            return;
        }
        debug_assert!(rhs.size == self.num_row_);
        debug_assert!(self.start_.len() as HighsInt == self.update_count_ + 1);
        // Use the zeroed rhs.cwork to record whether a row is in the index
        // list. If RHS fill-in occurs in a row, then we have to add it to
        // the list. We're not tracking cancellation, so we don't need to
        // know where a row appears in the list
        let mut in_index = std::mem::take(&mut rhs.cwork);
        for i_x in 0..rhs.count as usize {
            in_index[rhs.index[i_x] as usize] = 1;
        }
        for i_x in 0..self.update_count_ as usize {
            let pivot_index = self.pivot_index_[i_x] as usize;
            let mut pivot_value = rhs.array[pivot_index];
            if pivot_value.abs() > kHighsTiny {
                debug_assert!(in_index[pivot_index] != 0);
                pivot_value /= self.pivot_value_[i_x];
                rhs.array[pivot_index] = pivot_value;
                for i_el in self.start_[i_x] as usize..self.start_[i_x + 1] as usize {
                    let i_row = self.index_[i_el] as usize;
                    rhs.array[i_row] -= pivot_value * self.value_[i_el];
                    if in_index[i_row] != 0 {
                        continue;
                    }
                    in_index[i_row] = 1;
                    rhs.index[rhs.count as usize] = i_row as HighsInt;
                    rhs.count += 1;
                }
            } else {
                rhs.array[pivot_index] = 0.0;
            }
        }
        // Reset the in_index entries used to point into the index list
        for i_x in 0..rhs.count as usize {
            in_index[rhs.index[i_x] as usize] = 0;
        }
        rhs.cwork = in_index;
    }
}
