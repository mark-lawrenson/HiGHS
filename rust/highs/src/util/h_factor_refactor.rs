//! Port of `highs/util/HFactorRefactor.cpp`.
use crate::lp_data::h_struct::RefactorInfo;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::util::h_factor::HFactor;
use crate::util::highs_int::HighsInt;

impl RefactorInfo {
    pub fn clear(&mut self) {
        self.use_ = false;
        self.build_synthetic_tick = 0.0;
        self.pivot_var.clear();
        self.pivot_row.clear();
        self.pivot_type.clear();
    }
}

impl HFactor {
    /// Rebuild using refactor information
    pub(crate) fn rebuild(&mut self, factor_timer_clock_pointer: Option<&HighsTimerClock>) -> HighsInt {
        todo!()
    }
}
