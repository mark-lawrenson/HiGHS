//! Port of `highs/simplex/HEkkDualRHS.cpp`, `highs/simplex/HEkkDualRHS.h`.
//!
//! Dual simplex optimality test (CHUZR) and the primal/infeasibility updates.
use crate::ext::pdqsort::pdqsort::pdqsort;
use crate::lp_data::h_const::*;
use crate::simplex::h_ekk::HEkk;
use crate::simplex::highs_simplex_analysis::HighsSimplexAnalysis;
use crate::simplex::simplex_timer::*;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_type::HighsBool;
use crate::util::std_algo;

pub struct HEkkDualRHS {
    // SAFETY: HEkk owns the HEkkDual that owns this, and outlives both.
    pub ekk_instance_: *mut HEkk,

    /// Limit for row to be in list with greatest primal infeasibilities
    pub workCutoff: f64,
    /// Number of rows in list with greatest primal infeasibilities
    pub workCount: HighsInt,
    /// Flag set if row is in list of those with greatest primal infeasibilities
    pub workMark: Vec<HighsBool>,
    /// List of rows with greatest primal infeasibilities
    pub workIndex: Vec<HighsInt>,
    pub work_infeasibility: Vec<f64>,

    pub partNum: HighsInt,
    pub partNumRow: HighsInt,
    pub partNumCol: HighsInt,
    pub partNumCut: HighsInt,
    pub partSwitch: HighsInt,
    pub workPartition: Vec<HighsInt>,
    // SAFETY: points at ekk_instance_.analysis_, set in setup().
    pub analysis: *mut HighsSimplexAnalysis,
}

/// The primal infeasibility of a basic value, as the C++ computes it in five
/// places (`// @primal_infeasibility calculation`).
#[inline]
fn primal_infeasibility_of(value: f64, lower: f64, upper: f64, Tp: f64, squared: bool) -> f64 {
    let mut primal_infeasibility = 0.0;
    if value < lower - Tp {
        primal_infeasibility = lower - value;
    } else if value > upper + Tp {
        primal_infeasibility = value - upper;
    }
    if squared { primal_infeasibility * primal_infeasibility } else { primal_infeasibility.abs() }
}

impl HEkkDualRHS {
    pub fn new(simplex: *mut HEkk) -> Self {
        HEkkDualRHS {
            ekk_instance_: simplex,
            workCutoff: 0.0,
            workCount: 0,
            workMark: Vec::new(),
            workIndex: Vec::new(),
            work_infeasibility: Vec::new(),
            partNum: 0,
            partNumRow: 0,
            partNumCol: 0,
            partNumCut: 0,
            partSwitch: 0,
            workPartition: Vec::new(),
            analysis: std::ptr::null_mut(),
        }
    }

    #[inline]
    fn ekk<'a>(&self) -> &'a mut HEkk {
        // SAFETY: see ekk_instance_.
        unsafe { &mut *self.ekk_instance_ }
    }

    #[inline]
    fn analysis<'a>(&self) -> &'a mut HighsSimplexAnalysis {
        // SAFETY: see analysis.
        unsafe { &mut *self.analysis }
    }

    pub fn setup(&mut self) {
        let numRow = self.ekk().lp_.num_row_ as usize;
        self.workMark.resize(numRow, Default::default());
        self.workIndex.resize(numRow, 0);
        self.work_infeasibility.resize(numRow, 0.0);
        self.partNum = 0;
        self.partSwitch = 0;
        self.analysis = &mut self.ekk().analysis_;
    }

    pub fn choose_normal(&mut self, chIndex: &mut HighsInt) {
        // NB The C++ notes that a random number must still be drawn for
        // reproducibility, but the draw is commented out there too.
        if self.workCount == 0 {
            *chIndex = -1;
            return;
        }

        // Since chooseNormal calls itself, only start the clock if it's not
        // currently running
        let keep_timer_running = self.analysis().simplex_timer_running(ChuzrDualClock);
        if !keep_timer_running {
            self.analysis().simplex_timer_start(ChuzrDualClock);
        }

        let ekk = self.ekk();
        if self.workCount < 0 {
            // DENSE mode
            let numRow = -self.workCount;
            let randomStart = ekk.random_.integer_sup(numRow);
            let edge_weight = &ekk.dual_edge_weight_;
            let mut bestMerit = 0.0;
            let mut bestIndex: HighsInt = -1;
            for section in 0..2 {
                let start = if section == 0 { randomStart } else { 0 };
                let end = if section == 0 { numRow } else { randomStart };
                for iRow in start as usize..end.max(start) as usize {
                    if self.work_infeasibility[iRow] > kHighsZero {
                        let myInfeas = self.work_infeasibility[iRow];
                        let myWeight = edge_weight[iRow];
                        if bestMerit * myWeight < myInfeas {
                            bestMerit = myInfeas / myWeight;
                            bestIndex = iRow as HighsInt;
                        }
                    }
                }
            }
            *chIndex = bestIndex;
        } else {
            // SPARSE mode
            let randomStart = ekk.random_.integer_sup(self.workCount);
            let mut bestMerit = 0.0;
            let mut bestIndex: HighsInt = -1;
            {
                let edge_weight = &ekk.dual_edge_weight_;
                for section in 0..2 {
                    let start = if section == 0 { randomStart } else { 0 };
                    let end = if section == 0 { self.workCount } else { randomStart };
                    for i in start as usize..end.max(start) as usize {
                        let iRow = self.workIndex[i] as usize;
                        if self.work_infeasibility[iRow] > kHighsZero {
                            let myInfeas = self.work_infeasibility[iRow];
                            let myWeight = edge_weight[iRow];
                            if bestMerit * myWeight < myInfeas {
                                bestMerit = myInfeas / myWeight;
                                bestIndex = iRow as HighsInt;
                            }
                        }
                    }
                }
            }

            let mut createListAgain = false;
            if bestIndex == -1 {
                createListAgain = self.workCutoff > 0.0;
            } else if bestMerit <= self.workCutoff * 0.99 {
                createListAgain = true;
            }
            if createListAgain {
                self.create_infeas_list(0.0);
                self.choose_normal(&mut bestIndex);
            }
            *chIndex = bestIndex;
        }
        // Since chooseNormal calls itself, only stop the clock if it's not
        // currently running
        if !keep_timer_running {
            self.analysis().simplex_timer_stop(ChuzrDualClock);
        }
    }

    /// Scans rows from a random start, saving the best (-merit, row) pairs and
    /// shrinking the set as the C++ does. `rows` gives the row of position i.
    fn choose_multi_global_scan(
        &self,
        num: HighsInt,
        randomStart: HighsInt,
        dense: bool,
        chooseCHECK: usize,
        chLimit: HighsInt,
        setP: &mut Vec<(f64, HighsInt)>,
    ) {
        let edge_weight = &self.ekk().dual_edge_weight_;
        let mut cutoffMerit = 0.0;
        for section in 0..2 {
            let start = if section == 0 { randomStart } else { 0 };
            let end = if section == 0 { num } else { randomStart };
            for i in start as usize..end.max(start) as usize {
                let iRow = if dense { i } else { self.workIndex[i] as usize };
                if self.work_infeasibility[iRow] > kHighsZero {
                    let myInfeas = self.work_infeasibility[iRow];
                    let myWeight = edge_weight[iRow];
                    if cutoffMerit * myWeight < myInfeas {
                        // Save
                        setP.push((-myInfeas / myWeight, iRow as HighsInt));
                        // Shrink
                        if setP.len() >= chooseCHECK {
                            pdqsort(&mut setP[..]);
                            setP.truncate(chLimit as usize);
                            cutoffMerit = -setP.last().unwrap().0;
                        }
                    }
                }
            }
        }
    }

    pub fn choose_multi_global(&mut self, chIndex: &mut [HighsInt], chCount: &mut HighsInt, chLimit: HighsInt) {
        self.analysis().simplex_timer_start(ChuzrDualClock);

        for i in 0..chLimit as usize {
            chIndex[i] = -1;
        }

        // const HighsUInt chooseCHECK = chLimit * 2;
        let chooseCHECK = (chLimit as u32).wrapping_mul(2) as usize;
        let mut setP: Vec<(f64, HighsInt)> = Vec::with_capacity(chooseCHECK);

        if self.workCount < 0 {
            // DENSE mode
            let numRow = -self.workCount;
            let randomStart = self.ekk().random_.integer_sup(numRow);
            self.choose_multi_global_scan(numRow, randomStart, true, chooseCHECK, chLimit, &mut setP);
        } else {
            // SPARSE Mode
            let randomStart =
                if self.workCount != 0 { self.ekk().random_.integer_sup(self.workCount) } else { 0 };
            self.choose_multi_global_scan(self.workCount, randomStart, false, chooseCHECK, chLimit, &mut setP);
        }

        // Store the setP
        pdqsort(&mut setP[..]);
        if setP.len() as HighsInt > chLimit {
            setP.truncate(chLimit as usize);
        }
        *chCount = setP.len() as HighsInt;
        for i in 0..setP.len() {
            chIndex[i] = setP[i].1;
        }
        self.analysis().simplex_timer_stop(ChuzrDualClock);
    }

    pub fn choose_multi_hyper_graph_auto(
        &mut self,
        chIndex: &mut [HighsInt],
        chCount: &mut HighsInt,
        chLimit: HighsInt,
    ) {
        // Automatically decide to use partition or not
        if self.partSwitch != 0 {
            self.choose_multi_hyper_graph_part(chIndex, chCount, chLimit);
        } else {
            self.choose_multi_global(chIndex, chCount, chLimit);
        }
    }

    pub fn choose_multi_hyper_graph_part(
        &mut self,
        chIndex: &mut [HighsInt],
        chCount: &mut HighsInt,
        chLimit: HighsInt,
    ) {
        self.analysis().simplex_timer_start(ChuzrDualClock);

        // Force to use partition method, unless doesn't exist
        if self.partNum != chLimit {
            self.choose_multi_global(chIndex, chCount, chLimit);
            self.partSwitch = 0;
            self.analysis().simplex_timer_stop(ChuzrDualClock);
            return;
        }

        // Initialise
        for i in 0..chLimit as usize {
            chIndex[i] = -1;
        }
        *chCount = 0;

        let dense = self.workCount < 0;
        let num = if dense { -self.workCount } else { self.workCount };
        if !dense && self.workCount == 0 {
            self.analysis().simplex_timer_stop(ChuzrDualClock);
            return;
        }
        let randomStart = self.ekk().random_.integer_sup(num);
        let mut bestMerit = vec![0.0; chLimit as usize];
        let mut bestIndex: Vec<HighsInt> = vec![-1; chLimit as usize];
        {
            let edge_weight = &self.ekk().dual_edge_weight_;
            for section in 0..2 {
                let start = if section == 0 { randomStart } else { 0 };
                let end = if section == 0 { num } else { randomStart };
                for i in start as usize..end.max(start) as usize {
                    let iRow = if dense { i } else { self.workIndex[i] as usize };
                    if self.work_infeasibility[iRow] > kHighsZero {
                        let iPart = self.workPartition[iRow] as usize;
                        let myInfeas = self.work_infeasibility[iRow];
                        let myWeight = edge_weight[iRow];
                        if bestMerit[iPart] * myWeight < myInfeas {
                            bestMerit[iPart] = myInfeas / myWeight;
                            bestIndex[iPart] = iRow as HighsInt;
                        }
                    }
                }
            }
        }
        let mut count = 0usize;
        for i in 0..chLimit as usize {
            if bestIndex[i] != -1 {
                chIndex[count] = bestIndex[i];
                count += 1;
            }
        }
        *chCount = count as HighsInt;

        self.analysis().simplex_timer_stop(ChuzrDualClock);
    }

    /// Returns false if excessive primal values are created.
    pub fn update_primal(&mut self, column: &HVector, theta: f64) -> bool {
        self.analysis().simplex_timer_start(UpdatePrimalClock);

        let ekk = self.ekk();
        let numRow = ekk.lp_.num_row_;
        let columnCount = column.count;
        let variable_index = &column.index;
        let columnArray = &column.array;

        let Tp = ekk.options().primal_feasibility_tolerance;
        let squared = ekk.info_.store_squared_primal_infeasibility;
        let info = &mut ekk.info_;

        let mut num_excessive_primal: HighsInt = 0;
        let updatePrimal_inDense = columnCount < 0 || columnCount as f64 > 0.4 * numRow as f64;

        let to_entry = if updatePrimal_inDense { numRow } else { columnCount };
        for iEntry in 0..to_entry.max(0) as usize {
            let iRow = if updatePrimal_inDense { iEntry } else { variable_index[iEntry] as usize };
            info.baseValue_[iRow] -= theta * columnArray[iRow];
            // @primal_infeasibility calculation
            let value = info.baseValue_[iRow];
            self.work_infeasibility[iRow] =
                primal_infeasibility_of(value, info.baseLower_[iRow], info.baseUpper_[iRow], Tp, squared);
            if value <= -kExcessivePrimalValue || value >= kExcessivePrimalValue {
                num_excessive_primal += 1;
            }
        }
        self.analysis().simplex_timer_stop(UpdatePrimalClock);
        // Flag detection of excessive values in return
        num_excessive_primal == 0
    }

    /// Updates the primal value for the row where the basis change has
    /// occurred, and sets its primal infeasibility in work_infeasibility.
    pub fn update_pivots(&mut self, iRow: HighsInt, value: f64) {
        let ekk = self.ekk();
        let Tp = ekk.options().primal_feasibility_tolerance;
        let iRow = iRow as usize;
        ekk.info_.baseValue_[iRow] = value;
        // @primal_infeasibility calculation
        self.work_infeasibility[iRow] = primal_infeasibility_of(
            value,
            ekk.info_.baseLower_[iRow],
            ekk.info_.baseUpper_[iRow],
            Tp,
            ekk.info_.store_squared_primal_infeasibility,
        );
    }

    pub fn update_infeas_list(&mut self, column: &HVector) {
        let columnCount = column.count;
        let variable_index = &column.index;

        // DENSE mode: disabled
        if self.workCount < 0 {
            return;
        }

        self.analysis().simplex_timer_start(UpdatePrimalClock);

        let edge_weight = &self.ekk().dual_edge_weight_;
        if self.workCutoff <= 0.0 {
            // The regular sparse way
            for i in 0..columnCount as usize {
                let iRow = variable_index[i] as usize;
                if self.workMark[iRow] == Default::default() && self.work_infeasibility[iRow] != 0.0 {
                    self.workIndex[self.workCount as usize] = iRow as HighsInt;
                    self.workCount += 1;
                    self.workMark[iRow] = true.into();
                }
            }
        } else {
            // The hyper sparse way
            for i in 0..columnCount as usize {
                let iRow = variable_index[i] as usize;
                if self.workMark[iRow] == Default::default()
                    && self.work_infeasibility[iRow] > edge_weight[iRow] * self.workCutoff
                {
                    self.workIndex[self.workCount as usize] = iRow as HighsInt;
                    self.workCount += 1;
                    self.workMark[iRow] = true.into();
                }
            }
        }

        self.analysis().simplex_timer_stop(UpdatePrimalClock);
    }

    pub fn create_array_of_primal_infeasibilities(&mut self) {
        let ekk = self.ekk();
        let numRow = ekk.lp_.num_row_ as usize;
        let Tp = ekk.options().primal_feasibility_tolerance;
        let info = &ekk.info_;
        for i in 0..numRow {
            // @primal_infeasibility calculation
            self.work_infeasibility[i] = primal_infeasibility_of(
                info.baseValue_[i],
                info.baseLower_[i],
                info.baseUpper_[i],
                Tp,
                info.store_squared_primal_infeasibility,
            );
        }
    }

    pub fn create_infeas_list(&mut self, columnDensity: f64) {
        let ekk = self.ekk();
        let numRow = ekk.lp_.num_row_;
        let nr = numRow as usize;

        // 1. Build the full list
        self.workMark[..nr].fill(false.into());
        self.workCount = 0;
        self.workCutoff = 0.0;
        for iRow in 0..nr {
            if self.work_infeasibility[iRow] != 0.0 {
                self.workMark[iRow] = true.into();
                self.workIndex[self.workCount as usize] = iRow as HighsInt;
                self.workCount += 1;
            }
        }

        // 2. See if it worth to try to go sparse
        //    (Many candidates, really sparse RHS)
        let edge_weight = &ekk.dual_edge_weight_;
        let dwork = &mut ekk.scattered_dual_edge_weight_;
        if self.workCount as f64 > f64::max(numRow as f64 * 0.01, 500.0) && columnDensity < 0.05 {
            // HighsInt icutoff = max(workCount * 0.001, 500.0): truncated
            let icutoff = f64::max(self.workCount as f64 * 0.001, 500.0) as HighsInt;
            let mut maxMerit = 0.0;
            let mut iPut = 0usize;
            for iRow in 0..nr {
                if self.workMark[iRow] != Default::default() {
                    let myMerit = self.work_infeasibility[iRow] / edge_weight[iRow];
                    if maxMerit < myMerit {
                        maxMerit = myMerit;
                    }
                    dwork[iPut] = -myMerit;
                    iPut += 1;
                }
            }
            std_algo::nth_element(&mut dwork[..self.workCount as usize], icutoff as usize);
            let cutMerit = -dwork[icutoff as usize];
            self.workCutoff = f64::min(maxMerit * 0.99999, cutMerit * 1.00001);

            // Create again
            self.workMark[..nr].fill(false.into());
            self.workCount = 0;
            for iRow in 0..nr {
                if self.work_infeasibility[iRow] >= edge_weight[iRow] * self.workCutoff {
                    self.workIndex[self.workCount as usize] = iRow as HighsInt;
                    self.workCount += 1;
                    self.workMark[iRow] = true.into();
                }
            }

            // Reduce by drop smaller
            if self.workCount as f64 > icutoff as f64 * 1.5 {
                // Firstly take up "icutoff" number of elements
                let fullCount = self.workCount;
                self.workCount = icutoff;
                for i in icutoff as usize..fullCount as usize {
                    let iRow = self.workIndex[i] as usize;
                    if self.work_infeasibility[iRow] > edge_weight[iRow] * cutMerit {
                        self.workIndex[self.workCount as usize] = iRow as HighsInt;
                        self.workCount += 1;
                    } else {
                        self.workMark[iRow] = false.into();
                    }
                }
            }
        }

        // 3. If there are still too many candidates: disable them
        if self.workCount as f64 > 0.2 * numRow as f64 {
            self.workCount = -numRow;
            self.workCutoff = 0.0;
        }
    }

    pub fn assess_optimality(&mut self) {
        let mut num_work_infeasibilities: HighsInt = 0;
        let mut max_work_infeasibility: f64 = 0.0;
        let ekk = self.ekk();
        let num_row = ekk.lp_.num_row_;
        for iRow in 0..num_row as usize {
            if self.work_infeasibility[iRow] > kHighsZero {
                num_work_infeasibilities += 1;
                max_work_infeasibility = f64::max(self.work_infeasibility[iRow], max_work_infeasibility);
            }
        }
        ekk.compute_simplex_primal_infeasible();
        let num_primal_infeasibilities = ekk.info_.num_primal_infeasibilities;
        let max_primal_infeasibility = ekk.info_.max_primal_infeasibility;
        let regular_report = false;
        if regular_report || (num_work_infeasibilities != 0 && num_primal_infeasibilities == 0) {
            println!(
                "assessOptimality: {:6} rows; workCount = {:4} ({:6.4}) num / max infeasibilities: work = {:4} / {:11.4e}; simplex = {:4} / {:11.4e}: {}",
                num_row,
                self.workCount,
                if self.workCount > 0 { self.workCount as f64 / num_row as f64 } else { 0.0 },
                num_work_infeasibilities,
                max_work_infeasibility,
                num_primal_infeasibilities,
                max_primal_infeasibility,
                if num_primal_infeasibilities == 0 { "Optimal" } else { "" }
            );
            if num_work_infeasibilities != 0 && num_primal_infeasibilities == 0 {
                println!(
                    "assessOptimality: call {}; tick {}; iter {}",
                    ekk.debug_solve_call_num_, ekk.debug_initial_build_synthetic_tick_, ekk.iteration_count_
                );
            }
        }
    }
}
