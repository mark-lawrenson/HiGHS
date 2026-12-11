//! Port of `highs/lp_data/HighsAnalysis.h`.

// Stub added by the factor thread so HFactor compiles; api replaces this file.
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;
pub struct HighsTimerClock {
    // SAFETY: points at the HighsTimer of the solver that owns this clock set.
    pub timer_pointer_: *mut HighsTimer,
    pub clock_: Vec<HighsInt>,
}
