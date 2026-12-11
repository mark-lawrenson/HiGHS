//! Port of `highs/util/FactorTimer.h`.
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::util::highs_int::HighsInt;

// Clocks for profiling the dual simplex solver (enum iClockFactor)
pub const FactorInvert: HighsInt = 0;
pub const FactorInvertSimple: HighsInt = 1;
pub const FactorInvertKernel: HighsInt = 2;
pub const FactorInvertDeficient: HighsInt = 3;
pub const FactorInvertFinish: HighsInt = 4;
pub const FactorFtran: HighsInt = 5;
pub const FactorFtranLower: HighsInt = 6;
pub const FactorFtranLowerAPF: HighsInt = 7;
pub const FactorFtranLowerDse: HighsInt = 8;
pub const FactorFtranLowerSps: HighsInt = 9;
pub const FactorFtranLowerHyper: HighsInt = 10;
pub const FactorFtranUpper: HighsInt = 11;
pub const FactorFtranUpperFT: HighsInt = 12;
pub const FactorFtranUpperMPF: HighsInt = 13;
pub const FactorFtranUpperDse: HighsInt = 14;
pub const FactorFtranUpperSps0: HighsInt = 15;
pub const FactorFtranUpperSps1: HighsInt = 16;
pub const FactorFtranUpperSps2: HighsInt = 17;
pub const FactorFtranUpperHyper0: HighsInt = 18;
pub const FactorFtranUpperHyper1: HighsInt = 19;
pub const FactorFtranUpperHyper2: HighsInt = 20;
pub const FactorFtranUpperHyper3: HighsInt = 21;
pub const FactorFtranUpperHyper4: HighsInt = 22;
pub const FactorFtranUpperHyper5: HighsInt = 23;
pub const FactorFtranUpperPF: HighsInt = 24;
pub const FactorBtran: HighsInt = 25;
pub const FactorBtranLower: HighsInt = 26;
pub const FactorBtranLowerDse: HighsInt = 27;
pub const FactorBtranLowerSps: HighsInt = 28;
pub const FactorBtranLowerHyper: HighsInt = 29;
pub const FactorBtranLowerAPF: HighsInt = 30;
pub const FactorBtranUpper: HighsInt = 31;
pub const FactorBtranUpperPF: HighsInt = 32;
pub const FactorBtranUpperDse: HighsInt = 33;
pub const FactorBtranUpperSps: HighsInt = 34;
pub const FactorBtranUpperHyper: HighsInt = 35;
pub const FactorBtranUpperFT: HighsInt = 36;
pub const FactorBtranUpperMPF: HighsInt = 37;
pub const FactorReinvert: HighsInt = 38;
pub const FactorNumClock: HighsInt = 39;

#[derive(Debug, Default, Clone, Copy)]
pub struct FactorTimer;

impl FactorTimer {
    /// `initialiseFactorClocks`. Signature added by simplex
    /// (HighsSimplexAnalysis::setupFactorTime); factor ports the body.
    pub fn initialise_factor_clocks(&self, factor_timer_clock: &mut HighsTimerClock) {
        // SAFETY: timer_pointer_ points at the timer of the solver that owns
        // factor_timer_clock
        let timer_pointer = unsafe { &mut *factor_timer_clock.timer_pointer_ };
        let clock = &mut factor_timer_clock.clock_;
        clock.resize(FactorNumClock as usize, 0);
        let names: [(HighsInt, &str); FactorNumClock as usize] = [
            (FactorInvert, "INVERT"),
            (FactorInvertSimple, "INVERT Simple"),
            (FactorInvertKernel, "INVERT Kernel"),
            (FactorInvertDeficient, "INVERT Deficient"),
            (FactorInvertFinish, "INVERT Finish"),
            (FactorFtran, "FTRAN"),
            (FactorFtranLower, "FTRAN Lower"),
            (FactorFtranLowerAPF, "FTRAN Lower APF"),
            (FactorFtranLowerDse, "FTRAN Lower Dse"),
            (FactorFtranLowerSps, "FTRAN Lower Sps"),
            (FactorFtranLowerHyper, "FTRAN Lower Hyper"),
            (FactorFtranUpper, "FTRAN Upper"),
            (FactorFtranUpperFT, "FTRAN Upper FT"),
            (FactorFtranUpperMPF, "FTRAN Upper MPF"),
            (FactorFtranUpperDse, "FTRAN Upper Dse"),
            (FactorFtranUpperSps0, "FTRAN Upper Sps0"),
            (FactorFtranUpperSps1, "FTRAN Upper Sps1"),
            (FactorFtranUpperSps2, "FTRAN Upper Sps2"),
            (FactorFtranUpperHyper0, "FTRAN Upper Hyper0"),
            (FactorFtranUpperHyper1, "FTRAN Upper Hyper1"),
            (FactorFtranUpperHyper2, "FTRAN Upper Hyper2"),
            (FactorFtranUpperHyper3, "FTRAN Upper Hyper3"),
            (FactorFtranUpperHyper4, "FTRAN Upper Hyper4"),
            (FactorFtranUpperHyper5, "FTRAN Upper Hyper5"),
            (FactorFtranUpperPF, "FTRAN Upper PF"),
            (FactorBtran, "BTRAN"),
            (FactorBtranLower, "BTRAN Lower"),
            (FactorBtranLowerDse, "BTRAN Lower Dse"),
            (FactorBtranLowerSps, "BTRAN Lower Sps"),
            (FactorBtranLowerHyper, "BTRAN Lower Hyper"),
            (FactorBtranLowerAPF, "BTRAN Lower APF"),
            (FactorBtranUpper, "BTRAN Upper"),
            (FactorBtranUpperPF, "BTRAN Upper PF"),
            (FactorBtranUpperDse, "BTRAN Upper Dse"),
            (FactorBtranUpperSps, "BTRAN Upper Sps"),
            (FactorBtranUpperHyper, "BTRAN Upper Hyper"),
            (FactorBtranUpperFT, "BTRAN Upper FT"),
            // Sic: the C++ names this clock "BTRAN Upper MPS"
            (FactorBtranUpperMPF, "BTRAN Upper MPS"),
            (FactorReinvert, "ReINVERT"),
        ];
        // The clocks are defined in this order in the C++, which fixes the
        // index each gets
        for (i_clock, name) in names {
            clock[i_clock as usize] = timer_pointer.clock_def(name);
        }
    }

    pub fn start(&self, factor_clock: HighsInt, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        if let Some(c) = factor_timer_clock_pointer {
            // SAFETY: timer_pointer_ points at the timer of the solver that owns c
            unsafe { (*c.timer_pointer_).start(c.clock_[factor_clock as usize]) };
        }
    }

    pub fn stop(&self, factor_clock: HighsInt, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        if let Some(c) = factor_timer_clock_pointer {
            // SAFETY: as in start
            unsafe { (*c.timer_pointer_).stop(c.clock_[factor_clock as usize]) };
        }
    }

    pub fn read(&self, factor_clock: HighsInt, factor_timer_clock_pointer: Option<&HighsTimerClock>) -> f64 {
        let mut argument = 0.0;
        if let Some(c) = factor_timer_clock_pointer {
            // SAFETY: as in start
            argument = unsafe { (*c.timer_pointer_).read(c.clock_[factor_clock as usize]) };
        }
        argument
    }
    // initialiseFactorClocks and the report functions only print: ported
    // when the analysis code that calls them is.
}
