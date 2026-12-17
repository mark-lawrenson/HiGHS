//! Port of `highs/lp_data/HighsAnalysis.h`.

use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;
use std::cell::RefCell;

// Each thread owns its clocks. Factor solves time through a shared reference
// to the factor data, borrowing the timer only during start and stop.
pub struct HighsTimerClock {
    pub timer: RefCell<HighsTimer>,
    pub clock_: Vec<HighsInt>,
}

impl HighsTimerClock {
    pub fn new(timer: &HighsTimer) -> Self {
        Self { timer: RefCell::new(timer.clone()), clock_: Vec::new() }
    }
}
