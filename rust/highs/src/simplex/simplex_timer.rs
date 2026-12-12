//! Port of `highs/simplex/SimplexTimer.h`.
//!
//! The clock indices of enum iClockSimplex and their definitions.
use crate::util::highs_int::HighsInt;
use crate::lp_data::highs_analysis::HighsTimerClock;

// enum iClockSimplex
pub const SimplexTotalClock: HighsInt = 0;
pub const SimplexIzDseWtClock: HighsInt = 1;
pub const SimplexDualPhase1Clock: HighsInt = 2;
pub const SimplexDualPhase2Clock: HighsInt = 3;
pub const SimplexPrimalPhase1Clock: HighsInt = 4;
pub const SimplexPrimalPhase2Clock: HighsInt = 5;
pub const Group1Clock: HighsInt = 6;
pub const IterateClock: HighsInt = 7;
pub const IterateDualRebuildClock: HighsInt = 8;
pub const IteratePrimalRebuildClock: HighsInt = 9;
pub const IterateChuzrClock: HighsInt = 10;
pub const IterateChuzcClock: HighsInt = 11;
pub const IterateFtranClock: HighsInt = 12;
pub const IterateVerifyClock: HighsInt = 13;
pub const IterateDualClock: HighsInt = 14;
pub const IteratePrimalClock: HighsInt = 15;
pub const IterateDevexIzClock: HighsInt = 16;
pub const IteratePivotsClock: HighsInt = 17;
pub const initialiseSimplexLpBasisAndFactorClock: HighsInt = 18;
pub const ScaleClock: HighsInt = 19;
pub const CrashClock: HighsInt = 20;
pub const BasisConditionClock: HighsInt = 21;
pub const matrixSetupClock: HighsInt = 22;
pub const setNonbasicMoveClock: HighsInt = 23;
pub const allocateSimplexArraysClock: HighsInt = 24;
pub const initialiseSimplexCostBoundsClock: HighsInt = 25;
pub const DseIzClock: HighsInt = 26;
pub const InvertClock: HighsInt = 27;
pub const PermWtClock: HighsInt = 28;
pub const ComputeDualClock: HighsInt = 29;
pub const CorrectDualClock: HighsInt = 30;
pub const CollectPrIfsClock: HighsInt = 31;
pub const ComputePrIfsClock: HighsInt = 32;
pub const ComputeDuIfsClock: HighsInt = 33;
pub const ComputePrimalClock: HighsInt = 34;
pub const ComputeDuObjClock: HighsInt = 35;
pub const ComputePrObjClock: HighsInt = 36;
pub const ReportRebuildClock: HighsInt = 37;
pub const ChuzrDualClock: HighsInt = 38;
pub const Chuzr1Clock: HighsInt = 39;
pub const Chuzr2Clock: HighsInt = 40;
pub const ChuzcPrimalClock: HighsInt = 41;
pub const ChuzcHyperInitialiselClock: HighsInt = 42;
pub const ChuzcHyperBasicFeasibilityChangeClock: HighsInt = 43;
pub const ChuzcHyperDualClock: HighsInt = 44;
pub const ChuzcHyperClock: HighsInt = 45;
pub const Chuzc0Clock: HighsInt = 46;
pub const PriceChuzc1Clock: HighsInt = 47;
pub const Chuzc1Clock: HighsInt = 48;
pub const Chuzc2Clock: HighsInt = 49;
pub const Chuzc3Clock: HighsInt = 50;
pub const Chuzc4Clock: HighsInt = 51;
pub const Chuzc4a0Clock: HighsInt = 52;
pub const Chuzc4a1Clock: HighsInt = 53;
pub const Chuzc4bClock: HighsInt = 54;
pub const Chuzc4cClock: HighsInt = 55;
pub const Chuzc4dClock: HighsInt = 56;
pub const Chuzc4eClock: HighsInt = 57;
pub const Chuzc5Clock: HighsInt = 58;
pub const DevexWtClock: HighsInt = 59;
pub const BtranClock: HighsInt = 60;
pub const BtranBasicFeasibilityChangeClock: HighsInt = 61;
pub const BtranFullClock: HighsInt = 62;
pub const PriceClock: HighsInt = 63;
pub const PriceBasicFeasibilityChangeClock: HighsInt = 64;
pub const PriceFullClock: HighsInt = 65;
pub const FtranClock: HighsInt = 66;
pub const FtranDseClock: HighsInt = 67;
pub const BtranPseClock: HighsInt = 68;
pub const FtranMixParClock: HighsInt = 69;
pub const FtranMixFinalClock: HighsInt = 70;
pub const FtranBfrtClock: HighsInt = 71;
pub const UpdateRowClock: HighsInt = 72;
pub const UpdateDualClock: HighsInt = 73;
pub const UpdateDualBasicFeasibilityChangeClock: HighsInt = 74;
pub const UpdatePrimalClock: HighsInt = 75;
pub const DevexIzClock: HighsInt = 76;
pub const DevexUpdateWeightClock: HighsInt = 77;
pub const DseUpdateWeightClock: HighsInt = 78;
pub const UpdatePivotsClock: HighsInt = 79;
pub const UpdateFactorClock: HighsInt = 80;
pub const UpdateMatrixClock: HighsInt = 81;
pub const UpdateRowEpClock: HighsInt = 82;
pub const SimplexNumClock: HighsInt = 83;

#[derive(Clone, Debug, Default)]
pub struct SimplexTimer;

impl SimplexTimer {
    pub fn report_simplex_inner_clock(&self, clocks: &HighsTimerClock, tolerance: f64) -> bool {
        let list = [
            initialiseSimplexLpBasisAndFactorClock, allocateSimplexArraysClock, initialiseSimplexCostBoundsClock,
            setNonbasicMoveClock, DevexIzClock, DseIzClock, ComputeDualClock, CorrectDualClock, ComputePrimalClock,
            CollectPrIfsClock, ComputePrIfsClock, ComputeDuIfsClock, ComputeDuObjClock, ComputePrObjClock, InvertClock,
            ReportRebuildClock, PermWtClock, ChuzcPrimalClock, ChuzcHyperInitialiselClock, ChuzcHyperBasicFeasibilityChangeClock,
            ChuzcHyperDualClock, ChuzcHyperClock, Chuzc0Clock, Chuzc1Clock, Chuzc2Clock, Chuzc3Clock, Chuzc4Clock, Chuzc5Clock,
            FtranClock, ChuzrDualClock, Chuzr1Clock, Chuzr2Clock, BtranClock, PriceClock, BtranBasicFeasibilityChangeClock,
            PriceBasicFeasibilityChangeClock, UpdateDualBasicFeasibilityChangeClock, FtranBfrtClock, FtranDseClock, BtranPseClock,
            BtranFullClock, PriceFullClock, DevexWtClock, DevexUpdateWeightClock, DseUpdateWeightClock, UpdatePrimalClock,
            UpdateDualClock, UpdatePivotsClock, UpdateFactorClock, UpdateMatrixClock,
        ].map(|i| clocks.clock_[i as usize]);
        // SAFETY: Highs owns the timer for the lifetime of these clocks.
        let timer = unsafe { &*clocks.timer_pointer_ };
        let total = timer.clock_time[clocks.clock_[SimplexTotalClock as usize] as usize];
        timer.report_on_tolerance("SimplexInner", &list, total, if tolerance >= 0.0 { tolerance } else { 1e-8 })
    }

    pub fn initialise_simplex_clocks(&self, simplex_timer_clock: &mut HighsTimerClock) {
        // SAFETY: timer_pointer_ points at the solver's HighsTimer, which outlives its clocks.
        let timer_pointer = unsafe { &mut *simplex_timer_clock.timer_pointer_ };
        let clock = &mut simplex_timer_clock.clock_;
        clock.resize(SimplexNumClock as usize, 0);
        clock[SimplexTotalClock as usize] = timer_pointer.clock_def("Simplex total");
        clock[SimplexIzDseWtClock as usize] = timer_pointer.clock_def("Iz DSE Wt");
        clock[SimplexDualPhase1Clock as usize] = timer_pointer.clock_def("Dual Phase 1");
        clock[SimplexDualPhase2Clock as usize] = timer_pointer.clock_def("Dual Phase 2");
        clock[SimplexPrimalPhase1Clock as usize] = timer_pointer.clock_def("Primal Phase 1");
        clock[SimplexPrimalPhase2Clock as usize] = timer_pointer.clock_def("Primal Phase 2");
        clock[Group1Clock as usize] = timer_pointer.clock_def("GROUP1");
        clock[IterateClock as usize] = timer_pointer.clock_def("ITERATE");
        clock[IterateDualRebuildClock as usize] = timer_pointer.clock_def("DUAL REBUILD");
        clock[IteratePrimalRebuildClock as usize] = timer_pointer.clock_def("PRIMAL REBUILD");
        clock[IterateChuzrClock as usize] = timer_pointer.clock_def("CHUZR");
        clock[IterateChuzcClock as usize] = timer_pointer.clock_def("CHUZC");
        clock[IterateFtranClock as usize] = timer_pointer.clock_def("FTRAN");
        clock[IterateVerifyClock as usize] = timer_pointer.clock_def("VERIFY");
        clock[IterateDualClock as usize] = timer_pointer.clock_def("DUAL");
        clock[IteratePrimalClock as usize] = timer_pointer.clock_def("PRIMAL");
        clock[IterateDevexIzClock as usize] = timer_pointer.clock_def("DEVEX_IZ");
        clock[IteratePivotsClock as usize] = timer_pointer.clock_def("PIVOTS");
        clock[initialiseSimplexLpBasisAndFactorClock as usize] = timer_pointer.clock_def("IZ_SIMPLEX_LP_DEF");
        clock[allocateSimplexArraysClock as usize] = timer_pointer.clock_def("ALLOC_SIMPLEX_ARRS");
        clock[initialiseSimplexCostBoundsClock as usize] = timer_pointer.clock_def("IZ_SIMPLEX_CO_BD");
        clock[ScaleClock as usize] = timer_pointer.clock_def("SCALE");
        clock[CrashClock as usize] = timer_pointer.clock_def("CRASH");
        clock[BasisConditionClock as usize] = timer_pointer.clock_def("BASIS_CONDITION");
        clock[matrixSetupClock as usize] = timer_pointer.clock_def("MATRIX_SETUP");
        clock[setNonbasicMoveClock as usize] = timer_pointer.clock_def("SET_NONBASICMOVE");
        clock[DseIzClock as usize] = timer_pointer.clock_def("DSE_IZ");
        clock[InvertClock as usize] = timer_pointer.clock_def("INVERT");
        clock[PermWtClock as usize] = timer_pointer.clock_def("PERM_WT");
        clock[ComputeDualClock as usize] = timer_pointer.clock_def("COMPUTE_DUAL");
        clock[CorrectDualClock as usize] = timer_pointer.clock_def("CORRECT_DUAL");
        clock[ComputePrimalClock as usize] = timer_pointer.clock_def("COMPUTE_PRIMAL");
        clock[CollectPrIfsClock as usize] = timer_pointer.clock_def("COLLECT_PR_IFS");
        clock[ComputePrIfsClock as usize] = timer_pointer.clock_def("COMPUTE_PR_IFS");
        clock[ComputeDuIfsClock as usize] = timer_pointer.clock_def("COMPUTE_DU_IFS");
        clock[ComputeDuObjClock as usize] = timer_pointer.clock_def("COMPUTE_DU_OBJ");
        clock[ComputePrObjClock as usize] = timer_pointer.clock_def("COMPUTE_PR_OBJ");
        clock[ReportRebuildClock as usize] = timer_pointer.clock_def("REPORT_REBUILD");
        clock[ChuzrDualClock as usize] = timer_pointer.clock_def("CHUZR_DUAL");
        clock[Chuzr1Clock as usize] = timer_pointer.clock_def("CHUZR1");
        clock[Chuzr2Clock as usize] = timer_pointer.clock_def("CHUZR2");
        clock[ChuzcPrimalClock as usize] = timer_pointer.clock_def("CHUZC_PRIMAL");
        clock[ChuzcHyperInitialiselClock as usize] = timer_pointer.clock_def("CHUZC_HYPER_IZ");
        clock[ChuzcHyperBasicFeasibilityChangeClock as usize] = timer_pointer.clock_def("CHUZC_HYPER_FEAS");
        clock[ChuzcHyperDualClock as usize] = timer_pointer.clock_def("CHUZC_HYPER_DUAL");
        clock[ChuzcHyperClock as usize] = timer_pointer.clock_def("CHUZC_HYPER");
        clock[Chuzc0Clock as usize] = timer_pointer.clock_def("CHUZC0");
        clock[PriceChuzc1Clock as usize] = timer_pointer.clock_def("PRICE_CHUZC1");
        clock[Chuzc1Clock as usize] = timer_pointer.clock_def("CHUZC1");
        clock[Chuzc2Clock as usize] = timer_pointer.clock_def("CHUZC2");
        clock[Chuzc3Clock as usize] = timer_pointer.clock_def("CHUZC3");
        clock[Chuzc4Clock as usize] = timer_pointer.clock_def("CHUZC4");
        clock[Chuzc4a0Clock as usize] = timer_pointer.clock_def("CHUZC4a0");
        clock[Chuzc4a1Clock as usize] = timer_pointer.clock_def("CHUZC4a1");
        clock[Chuzc4bClock as usize] = timer_pointer.clock_def("CHUZC4b");
        clock[Chuzc4cClock as usize] = timer_pointer.clock_def("CHUZC4c");
        clock[Chuzc4dClock as usize] = timer_pointer.clock_def("CHUZC4d");
        clock[Chuzc4eClock as usize] = timer_pointer.clock_def("CHUZC4e");
        clock[Chuzc5Clock as usize] = timer_pointer.clock_def("CHUZC5");
        clock[DevexWtClock as usize] = timer_pointer.clock_def("DEVEX_WT");
        clock[BtranClock as usize] = timer_pointer.clock_def("BTRAN");
        clock[BtranBasicFeasibilityChangeClock as usize] = timer_pointer.clock_def("BTRAN_FEAS");
        clock[BtranFullClock as usize] = timer_pointer.clock_def("BTRAN_FULL");
        clock[PriceClock as usize] = timer_pointer.clock_def("PRICE");
        clock[PriceBasicFeasibilityChangeClock as usize] = timer_pointer.clock_def("PRICE_FEAS");
        clock[PriceFullClock as usize] = timer_pointer.clock_def("PRICE_FULL");
        clock[FtranClock as usize] = timer_pointer.clock_def("FTRAN");
        clock[FtranDseClock as usize] = timer_pointer.clock_def("FTRAN_DSE");
        clock[BtranPseClock as usize] = timer_pointer.clock_def("BTRAN_PSE");
        clock[FtranMixParClock as usize] = timer_pointer.clock_def("FTRAN_MIX_PAR");
        clock[FtranMixFinalClock as usize] = timer_pointer.clock_def("FTRAN_MIX_FINAL");
        clock[FtranBfrtClock as usize] = timer_pointer.clock_def("FTRAN_BFRT");
        clock[UpdateRowClock as usize] = timer_pointer.clock_def("UPDATE_ROW");
        clock[UpdateDualClock as usize] = timer_pointer.clock_def("UPDATE_DUAL");
        clock[UpdateDualBasicFeasibilityChangeClock as usize] = timer_pointer.clock_def("UPDATE_DUAL_FEAS");
        clock[UpdatePrimalClock as usize] = timer_pointer.clock_def("UPDATE_PRIMAL");
        clock[DevexIzClock as usize] = timer_pointer.clock_def("DEVEX_IZ");
        clock[DevexUpdateWeightClock as usize] = timer_pointer.clock_def("UPDATE_DVX_WEIGHT");
        clock[DseUpdateWeightClock as usize] = timer_pointer.clock_def("UPDATE_DSE_WEIGHT");
        clock[UpdatePivotsClock as usize] = timer_pointer.clock_def("UPDATE_PIVOTS");
        clock[UpdateFactorClock as usize] = timer_pointer.clock_def("UPDATE_FACTOR");
        clock[UpdateMatrixClock as usize] = timer_pointer.clock_def("UPDATE_MATRIX");
        clock[UpdateRowEpClock as usize] = timer_pointer.clock_def("UPDATE_ROW_EP");
    }
}
