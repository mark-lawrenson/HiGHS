//! Port of `highs/util/HighsUtils.cpp`, `highs/util/HighsUtils.h`.

use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug)]
pub struct HighsIndexCollection {
    pub dimension_: HighsInt,
    pub is_interval_: bool,
    pub from_: HighsInt,
    pub to_: HighsInt,
    pub is_set_: bool,
    pub set_num_entries_: HighsInt,
    pub set_: Vec<HighsInt>,
    pub is_mask_: bool,
    pub mask_: Vec<HighsInt>,
}

impl Default for HighsIndexCollection {
    fn default() -> Self {
        HighsIndexCollection {
            dimension_: -1,
            is_interval_: false,
            from_: -1,
            to_: -2,
            is_set_: false,
            set_num_entries_: -1,
            set_: Vec::new(),
            is_mask_: false,
            mask_: Vec::new(),
        }
    }
}
