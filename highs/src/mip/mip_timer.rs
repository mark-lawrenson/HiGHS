//! Port of `highs/mip/MipTimer.h`.

use crate::io::highs_io::c_format_g;
use crate::lp_data::h_const::kToSubSolver;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::util::highs_int::HighsInt;

// enum iClockMip
pub const kMipClockTotal: i32 = 0;
pub const kMipClockPresolve: i32 = kToSubSolver;
pub const kMipClockSolve: i32 = kMipClockPresolve + 1;
pub const kMipClockPostsolve: i32 = kMipClockSolve + 1;
pub const kFromMipClock: i32 = kMipClockPostsolve + 1;
pub const kMipClockInit: i32 = kFromMipClock;
pub const kMipClockRunPresolve: i32 = kMipClockInit + 1;
pub const kMipClockRunSetup: i32 = kMipClockRunPresolve + 1;
pub const kMipClockFeasibilityJump: i32 = kMipClockRunSetup + 1;
pub const kMipClockTrivialHeuristics: i32 = kMipClockFeasibilityJump + 1;
pub const kMipClockEvaluateRootNode: i32 = kMipClockTrivialHeuristics + 1;
pub const kMipClockPerformAging0: i32 = kMipClockEvaluateRootNode + 1;
pub const kMipClockSearch: i32 = kMipClockPerformAging0 + 1;
pub const kMipClockProbingPresolve: i32 = kMipClockSearch + 1;
pub const kMipClockEnumerationPresolve: i32 = kMipClockProbingPresolve + 1;
pub const kMipClockPerformAging1: i32 = kMipClockEnumerationPresolve + 1;
pub const kMipClockDive: i32 = kMipClockPerformAging1 + 1;
pub const kMipClockOpenNodesToQueue0: i32 = kMipClockDive + 1;
pub const kMipClockDomainPropagate: i32 = kMipClockOpenNodesToQueue0 + 1;
pub const kMipClockPruneInfeasibleNodes: i32 = kMipClockDomainPropagate + 1;
pub const kMipClockUpdateLocalDomain: i32 = kMipClockPruneInfeasibleNodes + 1;
pub const kMipClockNodeSearch: i32 = kMipClockUpdateLocalDomain + 1;
pub const kMipClockStartSymmetryDetection: i32 = kMipClockNodeSearch + 1;
pub const kMipClockStartAnalyticCentreComputation: i32 = kMipClockStartSymmetryDetection + 1;
pub const kMipClockEvaluateRootLp: i32 = kMipClockStartAnalyticCentreComputation + 1;
pub const kMipClockSeparateLpCuts: i32 = kMipClockEvaluateRootLp + 1;
pub const kMipClockRandomizedRounding: i32 = kMipClockSeparateLpCuts + 1;
pub const kMipClockPerformRestart: i32 = kMipClockRandomizedRounding + 1;
pub const kMipClockRootSeparation: i32 = kMipClockPerformRestart + 1;
pub const kMipClockFinishAnalyticCentreComputation: i32 = kMipClockRootSeparation + 1;
pub const kMipClockRootCentralRounding: i32 = kMipClockFinishAnalyticCentreComputation + 1;
pub const kMipClockRootSeparationRound0: i32 = kMipClockRootCentralRounding + 1;
pub const kMipClockRootHeuristicsReducedCost: i32 = kMipClockRootSeparationRound0 + 1;
pub const kMipClockRootSeparationRound1: i32 = kMipClockRootHeuristicsReducedCost + 1;
pub const kMipClockRootHeuristicsRens: i32 = kMipClockRootSeparationRound1 + 1;
pub const kMipClockRootSeparationRound2: i32 = kMipClockRootHeuristicsRens + 1;
pub const kMipClockRootFeasibilityPump: i32 = kMipClockRootSeparationRound2 + 1;
pub const kMipClockRootSeparationRound3: i32 = kMipClockRootFeasibilityPump + 1;
pub const kMipClockEvaluateRootNode0: i32 = kMipClockRootSeparationRound3 + 1;
pub const kMipClockEvaluateRootNode1: i32 = kMipClockEvaluateRootNode0 + 1;
pub const kMipClockEvaluateRootNode2: i32 = kMipClockEvaluateRootNode1 + 1;
pub const kMipClockDiveEvaluateNode: i32 = kMipClockEvaluateRootNode2 + 1;
pub const kMipClockDivePrimalHeuristics: i32 = kMipClockDiveEvaluateNode + 1;
pub const kMipClockTheDive: i32 = kMipClockDivePrimalHeuristics + 1;
pub const kMipClockBacktrackPlunge: i32 = kMipClockTheDive + 1;
pub const kMipClockPerformAging2: i32 = kMipClockBacktrackPlunge + 1;
pub const kMipClockDiveRandomizedRounding: i32 = kMipClockPerformAging2 + 1;
pub const kMipClockDiveRens: i32 = kMipClockDiveRandomizedRounding + 1;
pub const kMipClockDiveRins: i32 = kMipClockDiveRens + 1;
pub const kMipClockCurrentNodeToQueue: i32 = kMipClockDiveRins + 1;
pub const kMipClockSearchBacktrack: i32 = kMipClockCurrentNodeToQueue + 1;
pub const kMipClockNodePrunedLoop: i32 = kMipClockSearchBacktrack + 1;
pub const kMipClockOpenNodesToQueue1: i32 = kMipClockNodePrunedLoop + 1;
pub const kMipClockEvaluateNode1: i32 = kMipClockOpenNodesToQueue1 + 1;
pub const kMipClockNodeSearchSeparation: i32 = kMipClockEvaluateNode1 + 1;
pub const kMipClockStoreBasis: i32 = kMipClockNodeSearchSeparation + 1;
pub const kMipClockRootSeparationRound: i32 = kMipClockStoreBasis + 1;
pub const kMipClockRootSeparationFinishAnalyticCentreComputation: i32 = kMipClockRootSeparationRound + 1;
pub const kMipClockRootSeparationCentralRounding: i32 = kMipClockRootSeparationFinishAnalyticCentreComputation + 1;
pub const kMipClockRootSeparationEvaluateRootLp: i32 = kMipClockRootSeparationCentralRounding + 1;
pub const kMipClockImplboundSepa: i32 = kMipClockRootSeparationEvaluateRootLp + 1;
pub const kMipClockCliqueSepa: i32 = kMipClockImplboundSepa + 1;
pub const kMipClockTableauSepa: i32 = kMipClockCliqueSepa + 1;
pub const kMipClockPathAggrSepa: i32 = kMipClockTableauSepa + 1;
pub const kMipClockModKSepa: i32 = kMipClockPathAggrSepa + 1;
pub const kMipClockMachineSchedSepa: i32 = kMipClockModKSepa + 1;
pub const kMipClockDuSimplexBasisSolveLp: i32 = kMipClockMachineSchedSepa + 1;
pub const kMipClockDuSimplexNoBasisSolveLp: i32 = kMipClockDuSimplexBasisSolveLp + 1;
pub const kMipClockHipoSolveAnalyticCentreLp: i32 = kMipClockDuSimplexNoBasisSolveLp + 1;
pub const kMipClockIpxSolveAnalyticCentreLp: i32 = kMipClockHipoSolveAnalyticCentreLp + 1;
pub const kMipClockHipoSolveLp: i32 = kMipClockIpxSolveAnalyticCentreLp + 1;
pub const kMipClockIpxSolveLp: i32 = kMipClockHipoSolveLp + 1;
pub const kMipClockPrSimplexBasisSolveLp: i32 = kMipClockIpxSolveLp + 1;
pub const kMipClockPrSimplexNoBasisSolveLp: i32 = kMipClockPrSimplexBasisSolveLp + 1;
pub const kMipClockSubMipSolve: i32 = kMipClockPrSimplexNoBasisSolveLp + 1;
pub const kMipClockProbingImplications: i32 = kMipClockSubMipSolve + 1;
pub const kLastMipClock: i32 = kMipClockProbingImplications;
pub const kToMipClock: i32 = kLastMipClock + 1;

pub const kNumThreadMipClock: HighsInt = kLastMipClock as HighsInt;

pub const kMipClockTolerancePercentReport: f64 = 0.1;

/// `initialiseMipProfilingNames(name)`.
pub fn initialise_mip_profiling_names(name: &mut [String]) {
    debug_assert!(name.len() == kToMipClock as usize);
    name[kMipClockInit as usize] = "Initialise".to_string();
    name[kMipClockRunPresolve as usize] = "Run presolve".to_string();
    name[kMipClockRunSetup as usize] = "Run setup".to_string();
    name[kMipClockFeasibilityJump as usize] = "Feasibility jump".to_string();
    name[kMipClockTrivialHeuristics as usize] = "Trivial heuristics".to_string();
    name[kMipClockEvaluateRootNode as usize] = "Evaluate root node".to_string();
    name[kMipClockPerformAging0 as usize] = "Perform aging 0".to_string();
    name[kMipClockSearch as usize] = "Search".to_string();
    name[kMipClockStartSymmetryDetection as usize] = "Start symmetry detection".to_string();
    name[kMipClockStartAnalyticCentreComputation as usize] = "A-centre - start".to_string();
    name[kMipClockEvaluateRootLp as usize] = "Evaluate root LP".to_string();
    name[kMipClockSeparateLpCuts as usize] = "Separate LP cuts".to_string();
    name[kMipClockRandomizedRounding as usize] = "Randomized rounding".to_string();
    name[kMipClockPerformRestart as usize] = "Perform restart".to_string();
    name[kMipClockRootSeparation as usize] = "Root separation".to_string();
    name[kMipClockFinishAnalyticCentreComputation as usize] = "A-centre - finish".to_string();
    name[kMipClockRootCentralRounding as usize] = "Root central rounding".to_string();
    name[kMipClockRootSeparationRound0 as usize] = "Root separation round 0".to_string();
    name[kMipClockRootHeuristicsReducedCost as usize] = "Root heuristics reduced cost".to_string();
    name[kMipClockRootSeparationRound1 as usize] = "Root separation round 1".to_string();
    name[kMipClockRootHeuristicsRens as usize] = "Root heuristics RENS".to_string();
    name[kMipClockRootSeparationRound2 as usize] = "Root separation round 2".to_string();
    name[kMipClockRootFeasibilityPump as usize] = "Root feasibility pump".to_string();
    name[kMipClockRootSeparationRound3 as usize] = "Root separation round 3".to_string();
    name[kMipClockEvaluateRootNode0 as usize] = "kMipClockEvaluateRootNode0".to_string();
    name[kMipClockEvaluateRootNode1 as usize] = "kMipClockEvaluateRootNode1".to_string();
    name[kMipClockEvaluateRootNode2 as usize] = "kMipClockEvaluateRootNode2".to_string();
    name[kMipClockRootSeparationRound as usize] = "Separation".to_string();
    name[kMipClockRootSeparationFinishAnalyticCentreComputation as usize] = "A-centre - finish".to_string();
    name[kMipClockRootSeparationCentralRounding as usize] = "Central rounding".to_string();
    name[kMipClockRootSeparationEvaluateRootLp as usize] = "Evaluate root LP".to_string();
    name[kMipClockProbingPresolve as usize] = "Probing - presolve".to_string();
    name[kMipClockEnumerationPresolve as usize] = "Enumeration - presolve".to_string();
    name[kMipClockPerformAging1 as usize] = "Perform aging 1".to_string();
    name[kMipClockDive as usize] = "Dive".to_string();
    name[kMipClockOpenNodesToQueue0 as usize] = "Open nodes to queue 0".to_string();
    name[kMipClockDomainPropagate as usize] = "Domain propagate".to_string();
    name[kMipClockPruneInfeasibleNodes as usize] = "Prune infeasible nodes".to_string();
    name[kMipClockUpdateLocalDomain as usize] = "Update local domain".to_string();
    name[kMipClockNodeSearch as usize] = "Node search".to_string();
    name[kMipClockDiveEvaluateNode as usize] = "Evaluate node".to_string();
    name[kMipClockDivePrimalHeuristics as usize] = "Dive primal heuristics".to_string();
    name[kMipClockTheDive as usize] = "The dive".to_string();
    name[kMipClockBacktrackPlunge as usize] = "Backtrack plunge".to_string();
    name[kMipClockPerformAging2 as usize] = "Perform aging 2".to_string();
    name[kMipClockDiveRandomizedRounding as usize] = "Dive Randomized rounding".to_string();
    name[kMipClockDiveRens as usize] = "Dive RENS".to_string();
    name[kMipClockDiveRins as usize] = "Dive RINS".to_string();
    name[kMipClockCurrentNodeToQueue as usize] = "Current node to queue".to_string();
    name[kMipClockSearchBacktrack as usize] = "Search backtrack".to_string();
    name[kMipClockNodePrunedLoop as usize] = "Pruned loop search".to_string();
    name[kMipClockOpenNodesToQueue1 as usize] = "Open nodes to queue 1".to_string();
    name[kMipClockEvaluateNode1 as usize] = "Evaluate node 1".to_string();
    name[kMipClockNodeSearchSeparation as usize] = "Node search separation".to_string();
    name[kMipClockStoreBasis as usize] = "Store basis".to_string();
    name[kMipClockProbingImplications as usize] = "Probing - implications".to_string();
}

/// `MipTimer` (no state).
#[derive(Clone, Copy, Debug, Default)]
pub struct MipTimer;

impl MipTimer {
    pub fn initialise_mip_clocks(&self, mip_timer_clock: &mut HighsTimerClock, thread_mip_clock_offset: HighsInt) {
        let timer_pointer = mip_timer_clock.timer.get_mut();
        let clock = &mut mip_timer_clock.clock_;

        clock.resize(kLastMipClock as usize, 0);
        clock[kMipClockTotal as usize] = 0;
        clock[kMipClockPresolve as usize] = timer_pointer.clock_def("MIP presolve");
        clock[kMipClockSolve as usize] = timer_pointer.clock_def("MIP solve");
        clock[kMipClockPostsolve as usize] = timer_pointer.clock_def("MIP postsolve");
        clock[kMipClockDuSimplexBasisSolveLp as usize] = timer_pointer.clock_def("Solve LP - du simplex basis");
        debug_assert!(clock[kMipClockDuSimplexBasisSolveLp as usize] == thread_mip_clock_offset + 7);
        clock[kMipClockDuSimplexNoBasisSolveLp as usize] = timer_pointer.clock_def("Solve LP - du simplex no basis");
        clock[kMipClockHipoSolveAnalyticCentreLp as usize] = timer_pointer.clock_def("Solve LP: HiPO analytic centre");
        clock[kMipClockIpxSolveAnalyticCentreLp as usize] = timer_pointer.clock_def("Solve LP: IPX analytic centre");
        clock[kMipClockHipoSolveLp as usize] = timer_pointer.clock_def("Solve LP: HiPO");
        clock[kMipClockIpxSolveLp as usize] = timer_pointer.clock_def("Solve LP: IPX");
        clock[kMipClockPrSimplexBasisSolveLp as usize] = timer_pointer.clock_def("Solve LP - pr simplex basis");
        clock[kMipClockPrSimplexNoBasisSolveLp as usize] = timer_pointer.clock_def("Solve LP - pr simplex no basis");
        clock[kMipClockInit as usize] = timer_pointer.clock_def("Initialise");
        clock[kMipClockRunPresolve as usize] = timer_pointer.clock_def("Run presolve");
        clock[kMipClockRunSetup as usize] = timer_pointer.clock_def("Run setup");
        clock[kMipClockFeasibilityJump as usize] = timer_pointer.clock_def("Feasibility jump");
        clock[kMipClockTrivialHeuristics as usize] = timer_pointer.clock_def("Trivial heuristics");
        clock[kMipClockEvaluateRootNode as usize] = timer_pointer.clock_def("Evaluate root node");
        clock[kMipClockPerformAging0 as usize] = timer_pointer.clock_def("Perform aging 0");
        clock[kMipClockSearch as usize] = timer_pointer.clock_def("Search");
        clock[kMipClockStartSymmetryDetection as usize] = timer_pointer.clock_def("Start symmetry detection");
        clock[kMipClockStartAnalyticCentreComputation as usize] = timer_pointer.clock_def("A-centre - start");
        clock[kMipClockEvaluateRootLp as usize] = timer_pointer.clock_def("Evaluate root LP");
        clock[kMipClockSeparateLpCuts as usize] = timer_pointer.clock_def("Separate LP cuts");
        clock[kMipClockRandomizedRounding as usize] = timer_pointer.clock_def("Randomized rounding");
        clock[kMipClockPerformRestart as usize] = timer_pointer.clock_def("Perform restart");
        clock[kMipClockRootSeparation as usize] = timer_pointer.clock_def("Root separation");
        clock[kMipClockFinishAnalyticCentreComputation as usize] = timer_pointer.clock_def("A-centre - finish");
        clock[kMipClockRootCentralRounding as usize] = timer_pointer.clock_def("Root central rounding");
        clock[kMipClockRootSeparationRound0 as usize] = timer_pointer.clock_def("Root separation round 0");
        clock[kMipClockRootHeuristicsReducedCost as usize] = timer_pointer.clock_def("Root heuristics reduced cost");
        clock[kMipClockRootSeparationRound1 as usize] = timer_pointer.clock_def("Root separation round 1");
        clock[kMipClockRootHeuristicsRens as usize] = timer_pointer.clock_def("Root heuristics RENS");
        clock[kMipClockRootSeparationRound2 as usize] = timer_pointer.clock_def("Root separation round 2");
        clock[kMipClockRootFeasibilityPump as usize] = timer_pointer.clock_def("Root feasibility pump");
        clock[kMipClockRootSeparationRound3 as usize] = timer_pointer.clock_def("Root separation round 3");
        clock[kMipClockEvaluateRootNode0 as usize] = timer_pointer.clock_def("kMipClockEvaluateRootNode0");
        clock[kMipClockEvaluateRootNode1 as usize] = timer_pointer.clock_def("kMipClockEvaluateRootNode1");
        clock[kMipClockEvaluateRootNode2 as usize] = timer_pointer.clock_def("kMipClockEvaluateRootNode2");
        clock[kMipClockRootSeparationRound as usize] = timer_pointer.clock_def("Separation");
        clock[kMipClockRootSeparationFinishAnalyticCentreComputation as usize] = timer_pointer.clock_def("A-centre - finish");
        clock[kMipClockRootSeparationCentralRounding as usize] = timer_pointer.clock_def("Central rounding");
        clock[kMipClockRootSeparationEvaluateRootLp as usize] = timer_pointer.clock_def("Evaluate root LP");
        clock[kMipClockProbingPresolve as usize] = timer_pointer.clock_def("Probing - presolve");
        clock[kMipClockEnumerationPresolve as usize] = timer_pointer.clock_def("Enumeration - presolve");
        clock[kMipClockPerformAging1 as usize] = timer_pointer.clock_def("Perform aging 1");
        clock[kMipClockDive as usize] = timer_pointer.clock_def("Dive");
        clock[kMipClockOpenNodesToQueue0 as usize] = timer_pointer.clock_def("Open nodes to queue 0");
        clock[kMipClockDomainPropagate as usize] = timer_pointer.clock_def("Domain propagate");
        clock[kMipClockPruneInfeasibleNodes as usize] = timer_pointer.clock_def("Prune infeasible nodes");
        clock[kMipClockUpdateLocalDomain as usize] = timer_pointer.clock_def("Update local domain");
        clock[kMipClockNodeSearch as usize] = timer_pointer.clock_def("Node search");
        clock[kMipClockDiveEvaluateNode as usize] = timer_pointer.clock_def("Evaluate node");
        clock[kMipClockDivePrimalHeuristics as usize] = timer_pointer.clock_def("Dive primal heuristics");
        clock[kMipClockTheDive as usize] = timer_pointer.clock_def("The dive");
        clock[kMipClockBacktrackPlunge as usize] = timer_pointer.clock_def("Backtrack plunge");
        clock[kMipClockPerformAging2 as usize] = timer_pointer.clock_def("Perform aging 2");
        clock[kMipClockDiveRandomizedRounding as usize] = timer_pointer.clock_def("Dive Randomized rounding");
        clock[kMipClockDiveRens as usize] = timer_pointer.clock_def("Dive RENS");
        clock[kMipClockDiveRins as usize] = timer_pointer.clock_def("Dive RINS");
        clock[kMipClockCurrentNodeToQueue as usize] = timer_pointer.clock_def("Current node to queue");
        clock[kMipClockSearchBacktrack as usize] = timer_pointer.clock_def("Search backtrack");
        clock[kMipClockNodePrunedLoop as usize] = timer_pointer.clock_def("Pruned loop search");
        clock[kMipClockOpenNodesToQueue1 as usize] = timer_pointer.clock_def("Open nodes to queue 1");
        clock[kMipClockEvaluateNode1 as usize] = timer_pointer.clock_def("Evaluate node 1");
        clock[kMipClockNodeSearchSeparation as usize] = timer_pointer.clock_def("Node search separation");
        clock[kMipClockStoreBasis as usize] = timer_pointer.clock_def("Store basis");
        clock[kMipClockSubMipSolve as usize] = timer_pointer.clock_def("Sub-MIP solves");
        clock[kMipClockProbingImplications as usize] = timer_pointer.clock_def("Probing - implications");
        let _ = thread_mip_clock_offset;
    }

    /// `reportMipClockList(grepStamp, mip_clock_list, mip_timer_clock,
    /// kMipClockIdeal = kMipClockTotal, tolerance_percent_report_ = -1)`.
    pub fn report_mip_clock_list(
        &self,
        grep_stamp: &str,
        mip_clock_list: &[HighsInt],
        mip_timer_clock: &HighsTimerClock,
        k_mip_clock_ideal: HighsInt,
        tolerance_percent_report_: f64,
    ) -> bool {
        let timer_pointer = mip_timer_clock.timer.borrow();
        if !timer_pointer.printf_flag {
            return false;
        }
        let clock = &mip_timer_clock.clock_;
        let clock_list: Vec<HighsInt> = mip_clock_list.iter().map(|&c| clock[c as usize]).collect();
        let ideal_sum_time = timer_pointer.clock_time[clock[k_mip_clock_ideal as usize] as usize];
        let tolerance_percent_report = if tolerance_percent_report_ >= 0.0 { tolerance_percent_report_ } else { 1e-8 };
        timer_pointer.report_on_tolerance(grep_stamp, &clock_list, ideal_sum_time, tolerance_percent_report)
    }

    pub fn csv_mip_clock_list(
        &self,
        grep_query: &str,
        model_name: &str,
        mip_clock_list: &[HighsInt],
        mip_timer_clock: &HighsTimerClock,
        k_mip_clock_ideal: HighsInt,
        header: bool,
        end_line: bool,
    ) {
        let timer_pointer = mip_timer_clock.timer.borrow();
        if !timer_pointer.printf_flag {
            return;
        }
        let clock = &mip_timer_clock.clock_;
        let ideal_sum_time = timer_pointer.clock_time[clock[k_mip_clock_ideal as usize] as usize];
        if ideal_sum_time < 1e-2 {
            return;
        }
        if header {
            print!("grep_{},model,ideal", grep_query);
            for &c in mip_clock_list {
                let iclock = clock[c as usize];
                print!(",{}", timer_pointer.clock_names[iclock as usize]);
            }
            print!(",Unaccounted");
            if end_line {
                print!("\n");
            }
            return;
        }
        let mut sum_time = 0.0;
        print!("grep_{},{},{:>11}", grep_query, model_name, c_format_g(ideal_sum_time, 4));
        for &c in mip_clock_list {
            let iclock = clock[c as usize];
            let time = timer_pointer.read(iclock);
            sum_time += time;
            print!(",{:>11}", c_format_g(time, 4));
        }
        print!(",{:>11}", c_format_g(ideal_sum_time - sum_time, 4));
        if end_line {
            print!("\n");
        }
    }

    pub fn report_mip_core_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 3] = [kMipClockPresolve as HighsInt, kMipClockSolve as HighsInt, kMipClockPostsolve as HighsInt];
        self.report_mip_clock_list("MipCore_", &mip_clock_list, mip_timer_clock, kMipClockTotal as HighsInt, -1.0);
    }

    pub fn report_mip_level1_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 9] = [kMipClockInit as HighsInt, kMipClockRunPresolve as HighsInt, kMipClockRunSetup as HighsInt, kMipClockFeasibilityJump as HighsInt, kMipClockTrivialHeuristics as HighsInt, kMipClockEvaluateRootNode as HighsInt, kMipClockPerformAging0 as HighsInt, kMipClockSearch as HighsInt, kMipClockPostsolve as HighsInt];
        self.report_mip_clock_list("MipLevl1", &mip_clock_list, mip_timer_clock, kMipClockTotal as HighsInt, kMipClockTolerancePercentReport);
    }

    pub fn report_mip_solve_lp_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 8] = [kMipClockDuSimplexBasisSolveLp as HighsInt, kMipClockDuSimplexNoBasisSolveLp as HighsInt, kMipClockPrSimplexBasisSolveLp as HighsInt, kMipClockPrSimplexNoBasisSolveLp as HighsInt, kMipClockHipoSolveAnalyticCentreLp as HighsInt, kMipClockIpxSolveAnalyticCentreLp as HighsInt, kMipClockHipoSolveLp as HighsInt, kMipClockIpxSolveLp as HighsInt];
        self.report_mip_clock_list("MipSlvLp", &mip_clock_list, mip_timer_clock, kMipClockTotal as HighsInt, -1.0);
    }

    pub fn report_mip_sub_mip_solve_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 1] = [kMipClockSubMipSolve as HighsInt];
        self.report_mip_clock_list("MipSlvLp", &mip_clock_list, mip_timer_clock, kMipClockTotal as HighsInt, -1.0);
    }

    pub fn report_mip_presolve_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 2] = [kMipClockProbingPresolve as HighsInt, kMipClockEnumerationPresolve as HighsInt];
        self.report_mip_clock_list("MipPrslv", &mip_clock_list, mip_timer_clock, kMipClockRunPresolve as HighsInt, kMipClockTolerancePercentReport);
    }

    pub fn report_alt_evaluate_root_node_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 3] = [kMipClockEvaluateRootNode0 as HighsInt, kMipClockEvaluateRootNode1 as HighsInt, kMipClockEvaluateRootNode2 as HighsInt];
        self.report_mip_clock_list("AltEvaluateRootNode", &mip_clock_list, mip_timer_clock, kMipClockEvaluateRootNode as HighsInt, -1.0);
    }

    pub fn report_mip_evaluate_root_node_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 16] = [kMipClockStartSymmetryDetection as HighsInt, kMipClockStartAnalyticCentreComputation as HighsInt, kMipClockEvaluateRootLp as HighsInt, kMipClockSeparateLpCuts as HighsInt, kMipClockRandomizedRounding as HighsInt, kMipClockPerformRestart as HighsInt, kMipClockRootSeparation as HighsInt, kMipClockFinishAnalyticCentreComputation as HighsInt, kMipClockRootCentralRounding as HighsInt, kMipClockRootSeparationRound0 as HighsInt, kMipClockRootHeuristicsReducedCost as HighsInt, kMipClockRootSeparationRound1 as HighsInt, kMipClockRootHeuristicsRens as HighsInt, kMipClockRootSeparationRound2 as HighsInt, kMipClockRootFeasibilityPump as HighsInt, kMipClockRootSeparationRound3 as HighsInt];
        self.report_mip_clock_list("MipEvaluateRootNode", &mip_clock_list, mip_timer_clock, kMipClockEvaluateRootNode as HighsInt, -1.0);
    }

    pub fn report_mip_root_separation_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 4] = [kMipClockRootSeparationRound as HighsInt, kMipClockRootSeparationFinishAnalyticCentreComputation as HighsInt, kMipClockRootSeparationCentralRounding as HighsInt, kMipClockRootSeparationEvaluateRootLp as HighsInt];
        self.report_mip_clock_list("MipRootSeparation", &mip_clock_list, mip_timer_clock, kMipClockRootSeparation as HighsInt, -1.0);
    }

    pub fn report_mip_search_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 7] = [kMipClockPerformAging1 as HighsInt, kMipClockDive as HighsInt, kMipClockOpenNodesToQueue0 as HighsInt, kMipClockDomainPropagate as HighsInt, kMipClockPruneInfeasibleNodes as HighsInt, kMipClockUpdateLocalDomain as HighsInt, kMipClockNodeSearch as HighsInt];
        self.report_mip_clock_list("MipSerch", &mip_clock_list, mip_timer_clock, kMipClockSearch as HighsInt, kMipClockTolerancePercentReport);
    }

    pub fn report_mip_dive_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 5] = [kMipClockDiveEvaluateNode as HighsInt, kMipClockDivePrimalHeuristics as HighsInt, kMipClockTheDive as HighsInt, kMipClockBacktrackPlunge as HighsInt, kMipClockPerformAging2 as HighsInt];
        self.report_mip_clock_list("MipDive_", &mip_clock_list, mip_timer_clock, kMipClockDive as HighsInt, kMipClockTolerancePercentReport);
    }

    pub fn report_mip_dive_primal_heuristics_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 3] = [kMipClockDiveRandomizedRounding as HighsInt, kMipClockDiveRens as HighsInt, kMipClockDiveRins as HighsInt];
        self.report_mip_clock_list("MipDivePrimalHeuristics", &mip_clock_list, mip_timer_clock, kMipClockDivePrimalHeuristics as HighsInt, kMipClockTolerancePercentReport);
    }

    pub fn report_mip_node_search_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 5] = [kMipClockCurrentNodeToQueue as HighsInt, kMipClockNodePrunedLoop as HighsInt, kMipClockOpenNodesToQueue1 as HighsInt, kMipClockEvaluateNode1 as HighsInt, kMipClockNodeSearchSeparation as HighsInt];
        self.report_mip_clock_list("MipNodeSearch", &mip_clock_list, mip_timer_clock, kMipClockNodeSearch as HighsInt, -1.0);
    }

    pub fn report_mip_separation_clock(&self, mip_timer_clock: &HighsTimerClock) {
        let mip_clock_list: [HighsInt; 6] = [kMipClockImplboundSepa as HighsInt, kMipClockCliqueSepa as HighsInt, kMipClockTableauSepa as HighsInt, kMipClockPathAggrSepa as HighsInt, kMipClockModKSepa as HighsInt, kMipClockMachineSchedSepa as HighsInt];
        self.report_mip_clock_list("MipSeparation", &mip_clock_list, mip_timer_clock, kMipClockTotal as HighsInt, -1.0);
    }

    pub fn csv_mip_clock(&self, model_name: &str, mip_timer_clock: &HighsTimerClock, header: bool, end_line: bool) {
        let mip_clock_list: [HighsInt; 5] = [kMipClockRunPresolve as HighsInt, kMipClockEvaluateRootNode as HighsInt, kMipClockDivePrimalHeuristics as HighsInt, kMipClockTheDive as HighsInt, kMipClockNodeSearch as HighsInt];
        self.csv_mip_clock_list("csvMIP", model_name, &mip_clock_list, mip_timer_clock, kMipClockTotal as HighsInt, header, end_line);
    }

    pub fn csv_evaluate_root_node_clock(&self, model_name: &str, mip_timer_clock: &HighsTimerClock, header: bool, end_line: bool) {
        let mip_clock_list: [HighsInt; 16] = [kMipClockStartSymmetryDetection as HighsInt, kMipClockStartAnalyticCentreComputation as HighsInt, kMipClockEvaluateRootLp as HighsInt, kMipClockSeparateLpCuts as HighsInt, kMipClockRandomizedRounding as HighsInt, kMipClockPerformRestart as HighsInt, kMipClockRootSeparation as HighsInt, kMipClockFinishAnalyticCentreComputation as HighsInt, kMipClockRootCentralRounding as HighsInt, kMipClockRootSeparationRound0 as HighsInt, kMipClockRootHeuristicsReducedCost as HighsInt, kMipClockRootSeparationRound1 as HighsInt, kMipClockRootHeuristicsRens as HighsInt, kMipClockRootSeparationRound2 as HighsInt, kMipClockRootFeasibilityPump as HighsInt, kMipClockRootSeparationRound3 as HighsInt];
        self.csv_mip_clock_list("csvRootNode", model_name, &mip_clock_list, mip_timer_clock, kMipClockEvaluateRootNode as HighsInt, header, end_line);
    }

    pub fn report_fj_clock(&self, model: &str, mip_timer_clock: &HighsTimerClock) {
        let timer_pointer = mip_timer_clock.timer.borrow();
        if !timer_pointer.printf_flag {
            return;
        }
        let i_clock = mip_timer_clock.clock_[kMipClockFeasibilityJump as usize];
        let fj_time = timer_pointer.read(i_clock);
        let total_time = timer_pointer.read(0);
        let pct = if total_time > 0.0 { 1e2 * fj_time / total_time } else { 0.0 };
        print!(
            "grepFK,{},{},{},{},{}\n",
            model,
            timer_pointer.clock_names[i_clock as usize],
            timer_pointer.clock_num_call[i_clock as usize] as i32,
            c_format_g(fj_time, 6),
            c_format_g(pct, 6)
        );
    }
}
