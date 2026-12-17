//! Port of `mip/HighsPseudocost.h` and `mip/HighsPseudocost.cpp`.
use crate::util::highs_int::HighsInt;

pub const minThreshold: f64 = 1e-6;

/// `std::max` for doubles: the first argument unless it is less than the second.
#[inline]
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[derive(Clone, Debug, Default)]
pub struct HighsPseudocostInitialization {
    pub pseudocostup: Vec<f64>,
    pub pseudocostdown: Vec<f64>,
    pub nsamplesup: Vec<HighsInt>,
    pub nsamplesdown: Vec<HighsInt>,
    pub inferencesup: Vec<f64>,
    pub inferencesdown: Vec<f64>,
    pub ninferencesup: Vec<HighsInt>,
    pub ninferencesdown: Vec<HighsInt>,
    pub conflictscoreup: Vec<f64>,
    pub conflictscoredown: Vec<f64>,
    pub cost_total: f64,
    pub inferences_total: f64,
    pub conflict_avg_score: f64,
    pub nsamplestotal: i64,
    pub ninferencestotal: i64,
}

impl HighsPseudocostInitialization {
    pub fn new(pscost: &HighsPseudocost, maxCount: HighsInt) -> Self {
        let mut s = HighsPseudocostInitialization {
            pseudocostup: pscost.pseudocostup.clone(),
            pseudocostdown: pscost.pseudocostdown.clone(),
            nsamplesup: pscost.nsamplesup.clone(),
            nsamplesdown: pscost.nsamplesdown.clone(),
            inferencesup: pscost.inferencesup.clone(),
            inferencesdown: pscost.inferencesdown.clone(),
            ninferencesup: pscost.ninferencesup.clone(),
            ninferencesdown: pscost.ninferencesdown.clone(),
            conflictscoreup: vec![0.0; pscost.conflictscoreup.len()],
            conflictscoredown: vec![0.0; pscost.conflictscoreup.len()],
            cost_total: pscost.cost_total,
            inferences_total: pscost.inferences_total,
            conflict_avg_score: pscost.conflict_avg_score,
            nsamplestotal: 1i64.min(pscost.nsamplestotal),
            ninferencestotal: 1i64.min(pscost.ninferencestotal),
        };
        let ncol = s.pseudocostup.len() as HighsInt;
        s.conflict_avg_score /= ncol as f64 * pscost.conflict_weight;
        for i in 0..ncol as usize {
            s.nsamplesup[i] = s.nsamplesup[i].min(maxCount);
            s.nsamplesdown[i] = s.nsamplesdown[i].min(maxCount);
            s.ninferencesup[i] = s.ninferencesup[i].min(1);
            s.ninferencesdown[i] = s.ninferencesdown[i].min(1);
            s.conflictscoreup[i] = pscost.conflictscoreup[i] / pscost.conflict_weight;
            s.conflictscoredown[i] = pscost.conflictscoredown[i] / pscost.conflict_weight;
        }
        s
    }

    /// `HighsPseudocostInitialization(pscost, maxCount, postsolveStack)`:
    /// the statistics of `pscost` in the columns of the original model.
    pub fn new_postsolve(
        pscost: &HighsPseudocost,
        maxCount: HighsInt,
        postsolve_stack: &crate::presolve::highs_postsolve_stack::HighsPostsolveStack,
    ) -> Self {
        let n = postsolve_stack.get_orig_num_col() as usize;
        let mut s = HighsPseudocostInitialization {
            pseudocostup: vec![0.0; n],
            pseudocostdown: vec![0.0; n],
            nsamplesup: vec![0; n],
            nsamplesdown: vec![0; n],
            inferencesup: vec![0.0; n],
            inferencesdown: vec![0.0; n],
            ninferencesup: vec![0; n],
            ninferencesdown: vec![0; n],
            conflictscoreup: vec![0.0; n],
            conflictscoredown: vec![0.0; n],
            cost_total: pscost.cost_total,
            inferences_total: pscost.inferences_total,
            conflict_avg_score: pscost.conflict_avg_score,
            nsamplestotal: 1i64.min(pscost.nsamplestotal),
            ninferencestotal: 1i64.min(pscost.ninferencestotal),
        };

        let ncols = pscost.pseudocostup.len() as HighsInt;
        s.conflict_avg_score /= ncols as f64 * pscost.conflict_weight;

        for i in postsolve_stack.get_orig_cols() {
            let o = postsolve_stack.get_orig_col_index(i) as usize;
            let i = i as usize;
            s.pseudocostup[o] = pscost.pseudocostup[i];
            s.pseudocostdown[o] = pscost.pseudocostdown[i];
            s.nsamplesup[o] = maxCount.min(pscost.nsamplesup[i]);
            s.nsamplesdown[o] = maxCount.min(pscost.nsamplesdown[i]);
            s.inferencesup[o] = pscost.inferencesup[i];
            s.inferencesdown[o] = pscost.inferencesdown[i];
            s.ninferencesup[o] = 1;
            s.ninferencesdown[o] = 1;
            s.conflictscoreup[o] = pscost.conflictscoreup[i] / pscost.conflict_weight;
            s.conflictscoredown[o] = pscost.conflictscoredown[i] / pscost.conflict_weight;
        }
        s
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighsPseudocostDelta {
    pub col: HighsInt,
    pub nsamplesup: HighsInt,
    pub nsamplesdown: HighsInt,
    pub ninferencesup: HighsInt,
    pub ninferencesdown: HighsInt,
    pub ncutoffsup: HighsInt,
    pub ncutoffsdown: HighsInt,
    pub pseudocostup_sum: f64,
    pub pseudocostdown_sum: f64,
    pub inferencesup_sum: f64,
    pub inferencesdown_sum: f64,
    pub conflictscoreup_sum: f64,
    pub conflictscoredown_sum: f64,
}

impl Default for HighsPseudocostDelta {
    fn default() -> Self {
        HighsPseudocostDelta {
            col: -1,
            nsamplesup: 0,
            nsamplesdown: 0,
            ninferencesup: 0,
            ninferencesdown: 0,
            ncutoffsup: 0,
            ncutoffsdown: 0,
            pseudocostup_sum: 0.0,
            pseudocostdown_sum: 0.0,
            inferencesup_sum: 0.0,
            inferencesdown_sum: 0.0,
            conflictscoreup_sum: 0.0,
            conflictscoredown_sum: 0.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsPseudocost {
    pub pseudocostup: Vec<f64>,
    pub pseudocostdown: Vec<f64>,
    pub nsamplesup: Vec<HighsInt>,
    pub nsamplesdown: Vec<HighsInt>,
    pub inferencesup: Vec<f64>,
    pub inferencesdown: Vec<f64>,
    pub ninferencesup: Vec<HighsInt>,
    pub ninferencesdown: Vec<HighsInt>,
    pub ncutoffsup: Vec<HighsInt>,
    pub ncutoffsdown: Vec<HighsInt>,
    pub conflictscoreup: Vec<f64>,
    pub conflictscoredown: Vec<f64>,
    pub changedpos: Vec<HighsInt>,
    pub deltas: Vec<HighsPseudocostDelta>,

    pub conflict_weight: f64,
    pub conflict_avg_score: f64,
    pub cost_total: f64,
    pub inferences_total: f64,
    pub delta_cost_sum: f64,
    pub delta_inferences_sum: f64,
    pub nsamplestotal: i64,
    pub ninferencestotal: i64,
    pub ncutoffstotal: i64,
    pub delta_nsamplestotal: i64,
    pub delta_ninferencestotal: i64,
    pub minreliable: HighsInt,
    pub degeneracy_factor: f64,
}

/// `addDeltaAverage<CountType>` for HighsInt counts.
#[inline]
fn add_delta_average_int(avg: &mut f64, count: &mut HighsInt, delta_sum: f64, delta_count: HighsInt) {
    if delta_count <= 0 {
        return;
    }
    *avg = (*avg * *count as f64 + delta_sum) / (*count + delta_count) as f64;
    *count += delta_count;
}

/// `addDeltaAverage<CountType>` for int64_t counts.
#[inline]
fn add_delta_average_i64(avg: &mut f64, count: &mut i64, delta_sum: f64, delta_count: i64) {
    if delta_count <= 0 {
        return;
    }
    *avg = (*avg * *count as f64 + delta_sum) / (*count + delta_count) as f64;
    *count += delta_count;
}

#[inline]
fn map_score(score: f64) -> f64 {
    1.0 - 1.0 / (1.0 + score)
}

impl HighsPseudocost {
    /// The body of `HighsPseudocost(const HighsMipSolver&)` that does not read
    /// `pscostinit`: zeroed vectors of `ncol` entries.
    pub fn with_num_col(ncol: HighsInt, minreliable: HighsInt) -> Self {
        let n = ncol as usize;
        HighsPseudocost {
            pseudocostup: vec![0.0; n],
            pseudocostdown: vec![0.0; n],
            nsamplesup: vec![0; n],
            nsamplesdown: vec![0; n],
            inferencesup: vec![0.0; n],
            inferencesdown: vec![0.0; n],
            ninferencesup: vec![0; n],
            ninferencesdown: vec![0; n],
            ncutoffsup: vec![0; n],
            ncutoffsdown: vec![0; n],
            conflictscoreup: vec![0.0; n],
            conflictscoredown: vec![0.0; n],
            changedpos: vec![-1; n],
            deltas: Vec::with_capacity(256.min(ncol) as usize),
            conflict_weight: 1.0,
            conflict_avg_score: 0.0,
            cost_total: 0.0,
            inferences_total: 0.0,
            delta_cost_sum: 0.0,
            delta_inferences_sum: 0.0,
            nsamplestotal: 0,
            ninferencestotal: 0,
            ncutoffstotal: 0,
            delta_nsamplestotal: 0,
            delta_ninferencestotal: 0,
            minreliable,
            degeneracy_factor: 1.0,
        }
    }

    /// Copies the statistics of `init` (in original column indices) to this
    /// pseudocost, for the columns of the presolved model. `orig_cols[i]` is
    /// the original index of column `i`. This is the part of the constructor
    /// that reads `mipsolver.pscostinit`.
    pub fn apply_initialization(&mut self, init: &HighsPseudocostInitialization, orig_col_index: impl Fn(HighsInt) -> HighsInt, orig_cols: &[HighsInt]) {
        let ncol = self.pseudocostup.len() as HighsInt;
        self.cost_total = init.cost_total;
        self.inferences_total = init.inferences_total;
        self.nsamplestotal = init.nsamplestotal;
        self.ninferencestotal = init.ninferencestotal;

        self.conflict_avg_score = init.conflict_avg_score * ncol as f64;

        for &i in orig_cols {
            let origCol = orig_col_index(i) as usize;
            let i = i as usize;
            self.pseudocostup[i] = init.pseudocostup[origCol];
            self.nsamplesup[i] = init.nsamplesup[origCol];
            self.pseudocostdown[i] = init.pseudocostdown[origCol];
            self.nsamplesdown[i] = init.nsamplesdown[origCol];
            self.inferencesup[i] = init.inferencesup[origCol];
            self.ninferencesup[i] = init.ninferencesup[origCol];
            self.inferencesdown[i] = init.inferencesdown[origCol];
            self.ninferencesdown[i] = init.ninferencesdown[origCol];
            self.conflictscoreup[i] = init.conflictscoreup[origCol];
            self.conflictscoredown[i] = init.conflictscoredown[origCol];
        }
    }

    fn mark_changed(&mut self, col: HighsInt) -> usize {
        debug_assert!(col >= 0 && (col as usize) < self.changedpos.len());
        let c = col as usize;
        if self.changedpos[c] == -1 {
            self.changedpos[c] = self.deltas.len() as HighsInt;
            let mut d = HighsPseudocostDelta::default();
            d.col = col;
            self.deltas.push(d);
        }
        self.changedpos[c] as usize
    }

    pub fn increase_conflict_weight(&mut self) {
        self.conflict_weight *= 1.02;

        if self.conflict_weight > 1000.0 {
            let scale = 1.0 / self.conflict_weight;
            self.conflict_weight = 1.0;
            self.conflict_avg_score *= scale;

            for i in 0..self.conflictscoreup.len() {
                self.conflictscoreup[i] *= scale;
                self.conflictscoredown[i] *= scale;
            }
            for delta in self.deltas.iter_mut() {
                delta.conflictscoreup_sum *= scale;
                delta.conflictscoredown_sum *= scale;
            }
        }
    }

    pub fn set_degeneracy_factor(&mut self, degeneracy_factor: f64) {
        debug_assert!(degeneracy_factor >= 1.0);
        self.degeneracy_factor = degeneracy_factor;
    }

    pub fn increase_conflict_score_up(&mut self, col: HighsInt) {
        let d = self.mark_changed(col);
        self.conflictscoreup[col as usize] += self.conflict_weight;
        self.conflict_avg_score += self.conflict_weight;
        self.deltas[d].conflictscoreup_sum += self.conflict_weight;
    }

    pub fn increase_conflict_score_down(&mut self, col: HighsInt) {
        let d = self.mark_changed(col);
        self.conflictscoredown[col as usize] += self.conflict_weight;
        self.conflict_avg_score += self.conflict_weight;
        self.deltas[d].conflictscoredown_sum += self.conflict_weight;
    }

    pub fn set_min_reliable(&mut self, minreliable: HighsInt) {
        self.minreliable = minreliable;
    }

    pub fn get_min_reliable(&self) -> HighsInt {
        self.minreliable
    }

    pub fn get_num_observations(&self, col: HighsInt) -> HighsInt {
        self.nsamplesup[col as usize] + self.nsamplesdown[col as usize]
    }

    pub fn get_num_observations_up(&self, col: HighsInt) -> HighsInt {
        self.nsamplesup[col as usize]
    }

    pub fn get_num_observations_down(&self, col: HighsInt) -> HighsInt {
        self.nsamplesdown[col as usize]
    }

    pub fn add_cutoff_observation(&mut self, col: HighsInt, upbranch: bool) {
        let d = self.mark_changed(col);
        self.ncutoffstotal += 1;
        if upbranch {
            self.ncutoffsup[col as usize] += 1;
            self.deltas[d].ncutoffsup += 1;
        } else {
            self.ncutoffsdown[col as usize] += 1;
            self.deltas[d].ncutoffsdown += 1;
        }
    }

    pub fn add_observation(&mut self, col: HighsInt, delta: f64, objdelta: f64) {
        debug_assert!(delta != 0.0);
        debug_assert!(objdelta >= 0.0);
        let pd = self.mark_changed(col);
        let c = col as usize;
        if delta > 0.0 {
            let unit_gain = objdelta / delta;
            let mut d = unit_gain - self.pseudocostup[c];
            self.nsamplesup[c] += 1;
            self.pseudocostup[c] += d / self.nsamplesup[c] as f64;
            self.deltas[pd].nsamplesup += 1;
            self.deltas[pd].pseudocostup_sum += unit_gain;

            d = unit_gain - self.cost_total;
            self.nsamplestotal += 1;
            self.cost_total += d / self.nsamplestotal as f64;
            self.delta_nsamplestotal += 1;
            self.delta_cost_sum += unit_gain;
        } else {
            let unit_gain = -objdelta / delta;
            let mut d = unit_gain - self.pseudocostdown[c];
            self.nsamplesdown[c] += 1;
            self.pseudocostdown[c] += d / self.nsamplesdown[c] as f64;
            self.deltas[pd].nsamplesdown += 1;
            self.deltas[pd].pseudocostdown_sum += unit_gain;

            d = unit_gain - self.cost_total;
            self.nsamplestotal += 1;
            self.cost_total += d / self.nsamplestotal as f64;
            self.delta_nsamplestotal += 1;
            self.delta_cost_sum += unit_gain;
        }
    }

    pub fn add_inference_observation(&mut self, col: HighsInt, ninferences: HighsInt, upbranch: bool) {
        let pd = self.mark_changed(col);
        let c = col as usize;
        let ninf = ninferences as f64;
        let mut d = ninf - self.inferences_total;
        self.ninferencestotal += 1;
        self.inferences_total += d / self.ninferencestotal as f64;
        self.delta_ninferencestotal += 1;
        self.delta_inferences_sum += ninf;
        if upbranch {
            d = ninf - self.inferencesup[c];
            self.ninferencesup[c] += 1;
            self.inferencesup[c] += d / self.ninferencesup[c] as f64;
            self.deltas[pd].ninferencesup += 1;
            self.deltas[pd].inferencesup_sum += ninf;
        } else {
            d = ninf - self.inferencesdown[c];
            self.ninferencesdown[c] += 1;
            self.inferencesdown[c] += d / self.ninferencesdown[c] as f64;
            self.deltas[pd].ninferencesdown += 1;
            self.deltas[pd].inferencesdown_sum += ninf;
        }
    }

    pub fn is_reliable(&self, col: HighsInt) -> bool {
        self.nsamplesup[col as usize].min(self.nsamplesdown[col as usize]) >= self.minreliable
    }

    pub fn is_reliable_up(&self, col: HighsInt) -> bool {
        self.nsamplesup[col as usize] >= self.minreliable
    }

    pub fn is_reliable_down(&self, col: HighsInt) -> bool {
        self.nsamplesdown[col as usize] >= self.minreliable
    }

    pub fn get_avg_pseudocost(&self) -> f64 {
        self.cost_total
    }

    /// `getPseudocostUp(col, frac, offset)`.
    pub fn get_pseudocost_up_offset(&self, col: HighsInt, frac: f64, offset: f64) -> f64 {
        let c = col as usize;
        let up = frac.ceil() - frac;
        let mut cost;
        if self.nsamplesup[c] == 0 || self.nsamplesup[c] < self.minreliable {
            let weightPs = if self.nsamplesup[c] == 0 {
                0.0
            } else {
                0.9 + 0.1 * self.nsamplesup[c] as f64 / self.minreliable as f64
            };
            cost = weightPs * self.pseudocostup[c];
            cost += (1.0 - weightPs) * self.get_avg_pseudocost();
        } else {
            cost = self.pseudocostup[c];
        }
        up * (offset + cost)
    }

    /// `getPseudocostDown(col, frac, offset)`.
    pub fn get_pseudocost_down_offset(&self, col: HighsInt, frac: f64, offset: f64) -> f64 {
        let c = col as usize;
        let down = frac - frac.floor();
        let mut cost;
        if self.nsamplesdown[c] == 0 || self.nsamplesdown[c] < self.minreliable {
            let weightPs = if self.nsamplesdown[c] == 0 {
                0.0
            } else {
                0.9 + 0.1 * self.nsamplesdown[c] as f64 / self.minreliable as f64
            };
            cost = weightPs * self.pseudocostdown[c];
            cost += (1.0 - weightPs) * self.get_avg_pseudocost();
        } else {
            cost = self.pseudocostdown[c];
        }
        down * (offset + cost)
    }

    pub fn get_pseudocost_up(&self, col: HighsInt, frac: f64) -> f64 {
        let up = frac.ceil() - frac;
        if self.nsamplesup[col as usize] == 0 {
            return up * self.cost_total;
        }
        up * self.pseudocostup[col as usize]
    }

    pub fn get_pseudocost_down(&self, col: HighsInt, frac: f64) -> f64 {
        let down = frac - frac.floor();
        if self.nsamplesdown[col as usize] == 0 {
            return down * self.cost_total;
        }
        down * self.pseudocostdown[col as usize]
    }

    pub fn get_conflict_score_up(&self, col: HighsInt) -> f64 {
        self.conflictscoreup[col as usize] / self.conflict_weight
    }

    pub fn get_conflict_score_down(&self, col: HighsInt) -> f64 {
        self.conflictscoredown[col as usize] / self.conflict_weight
    }

    /// `getScore(col, upcost, downcost)`.
    pub fn get_score_costs(&self, col: HighsInt, upcost: f64, downcost: f64) -> f64 {
        let c = col as usize;
        let costScore = max(upcost, minThreshold) * max(downcost, minThreshold) / max(minThreshold, self.cost_total * self.cost_total);
        let inferenceScore = max(self.inferencesup[c], minThreshold) * max(self.inferencesdown[c], minThreshold)
            / max(minThreshold, self.inferences_total * self.inferences_total);

        let cutOffScoreUp = self.ncutoffsup[c] as f64 / max(1.0, self.ncutoffsup[c] as f64 + self.nsamplesup[c] as f64);
        let cutOffScoreDown = self.ncutoffsdown[c] as f64 / max(1.0, self.ncutoffsdown[c] as f64 + self.nsamplesdown[c] as f64);
        let avgCutoffs = self.ncutoffstotal as f64 / max(1.0, self.ncutoffstotal as f64 + self.nsamplestotal as f64);

        let cutoffScore = max(cutOffScoreUp, minThreshold) * max(cutOffScoreDown, minThreshold) / max(minThreshold, avgCutoffs * avgCutoffs);

        let conflictScoreUp = self.conflictscoreup[c] / self.conflict_weight;
        let conflictScoreDown = self.conflictscoredown[c] / self.conflict_weight;
        let conflictScoreAvg = self.conflict_avg_score / (self.conflict_weight * self.conflictscoreup.len() as f64);
        let conflictScore =
            max(conflictScoreUp, minThreshold) * max(conflictScoreDown, minThreshold) / max(minThreshold, conflictScoreAvg * conflictScoreAvg);

        map_score(costScore) / self.degeneracy_factor
            + self.degeneracy_factor * (1e-2 * map_score(conflictScore) + 1e-4 * (map_score(cutoffScore) + map_score(inferenceScore)))
    }

    /// `getScore(col, frac)`.
    pub fn get_score(&self, col: HighsInt, frac: f64) -> f64 {
        let upcost = self.get_pseudocost_up(col, frac);
        let downcost = self.get_pseudocost_down(col, frac);
        self.get_score_costs(col, upcost, downcost)
    }

    pub fn get_score_up(&self, col: HighsInt, frac: f64) -> f64 {
        let c = col as usize;
        let costScore = self.get_pseudocost_up(col, frac) / max(minThreshold, self.cost_total);
        let inferenceScore = self.inferencesup[c] / max(minThreshold, self.inferences_total);

        let cutOffScoreUp = self.ncutoffsup[c] as f64 / max(1.0, self.ncutoffsup[c] as f64 + self.nsamplesup[c] as f64);
        let avgCutoffs = self.ncutoffstotal as f64 / max(1.0, self.ncutoffstotal as f64 + self.nsamplestotal as f64);

        let cutoffScore = cutOffScoreUp / max(minThreshold, avgCutoffs);

        let conflictScoreUp = self.conflictscoreup[c] / self.conflict_weight;
        let conflictScoreAvg = self.conflict_avg_score / (self.conflict_weight * self.conflictscoreup.len() as f64);
        let conflictScore = conflictScoreUp / max(minThreshold, conflictScoreAvg);

        map_score(costScore) + (1e-2 * map_score(conflictScore) + 1e-4 * (map_score(cutoffScore) + map_score(inferenceScore)))
    }

    pub fn get_score_down(&self, col: HighsInt, frac: f64) -> f64 {
        let c = col as usize;
        let costScore = self.get_pseudocost_down(col, frac) / max(minThreshold, self.cost_total);
        let inferenceScore = self.inferencesdown[c] / max(minThreshold, self.inferences_total);

        let cutOffScoreDown = self.ncutoffsdown[c] as f64 / max(1.0, self.ncutoffsdown[c] as f64 + self.nsamplesdown[c] as f64);
        let avgCutoffs = self.ncutoffstotal as f64 / max(1.0, self.ncutoffstotal as f64 + self.nsamplestotal as f64);

        let cutoffScore = cutOffScoreDown / max(minThreshold, avgCutoffs);

        let conflictScoreDown = self.conflictscoredown[c] / self.conflict_weight;
        let conflictScoreAvg = self.conflict_avg_score / (self.conflict_weight * self.conflictscoredown.len() as f64);
        let conflictScore = conflictScoreDown / max(minThreshold, conflictScoreAvg);

        map_score(costScore) + (1e-2 * map_score(conflictScore) + 1e-4 * (map_score(cutoffScore) + map_score(inferenceScore)))
    }

    pub fn get_avg_inferences_up(&self, col: HighsInt) -> f64 {
        self.inferencesup[col as usize]
    }

    pub fn get_avg_inferences_down(&self, col: HighsInt) -> f64 {
        self.inferencesdown[col as usize]
    }

    pub fn flush_pseudo_cost(&mut self, pseudocost: &mut HighsPseudocost) {
        debug_assert!(pseudocost.ncutoffsup.len() == self.ncutoffsup.len());
        for delta in pseudocost.deltas.iter() {
            let col = delta.col as usize;
            add_delta_average_int(&mut self.pseudocostup[col], &mut self.nsamplesup[col], delta.pseudocostup_sum, delta.nsamplesup);
            add_delta_average_int(&mut self.pseudocostdown[col], &mut self.nsamplesdown[col], delta.pseudocostdown_sum, delta.nsamplesdown);
            add_delta_average_int(&mut self.inferencesup[col], &mut self.ninferencesup[col], delta.inferencesup_sum, delta.ninferencesup);
            add_delta_average_int(&mut self.inferencesdown[col], &mut self.ninferencesdown[col], delta.inferencesdown_sum, delta.ninferencesdown);
            let conflict_scale = self.conflict_weight / pseudocost.conflict_weight;
            let conflict_delta_up = conflict_scale * delta.conflictscoreup_sum;
            let conflict_delta_down = conflict_scale * delta.conflictscoredown_sum;
            self.conflictscoreup[col] += conflict_delta_up;
            self.conflictscoredown[col] += conflict_delta_down;
            self.conflict_avg_score += conflict_delta_up + conflict_delta_down;
            self.ncutoffsup[col] += delta.ncutoffsup;
            self.ncutoffsdown[col] += delta.ncutoffsdown;
            // the sum is HighsInt in C++, promoted to int64_t
            self.ncutoffstotal += (delta.ncutoffsup + delta.ncutoffsdown) as i64;
        }
        add_delta_average_i64(&mut self.cost_total, &mut self.nsamplestotal, pseudocost.delta_cost_sum, pseudocost.delta_nsamplestotal);
        add_delta_average_i64(
            &mut self.inferences_total,
            &mut self.ninferencestotal,
            pseudocost.delta_inferences_sum,
            pseudocost.delta_ninferencestotal,
        );
        pseudocost.remove_changed();
    }

    pub fn sync_pseudo_cost(&self, pseudocost: &mut HighsPseudocost) {
        let n = self.pseudocostup.len();
        pseudocost.pseudocostup[..n].copy_from_slice(&self.pseudocostup);
        pseudocost.pseudocostdown[..n].copy_from_slice(&self.pseudocostdown);
        pseudocost.nsamplesup[..n].copy_from_slice(&self.nsamplesup);
        pseudocost.nsamplesdown[..n].copy_from_slice(&self.nsamplesdown);
        pseudocost.inferencesup[..n].copy_from_slice(&self.inferencesup);
        pseudocost.inferencesdown[..n].copy_from_slice(&self.inferencesdown);
        pseudocost.ninferencesup[..n].copy_from_slice(&self.ninferencesup);
        pseudocost.ninferencesdown[..n].copy_from_slice(&self.ninferencesdown);
        pseudocost.ncutoffsup[..n].copy_from_slice(&self.ncutoffsup);
        pseudocost.ncutoffsdown[..n].copy_from_slice(&self.ncutoffsdown);
        pseudocost.conflictscoreup[..n].copy_from_slice(&self.conflictscoreup);
        pseudocost.conflictscoredown[..n].copy_from_slice(&self.conflictscoredown);
        pseudocost.conflict_weight = self.conflict_weight;
        pseudocost.conflict_avg_score = self.conflict_avg_score;
        pseudocost.cost_total = self.cost_total;
        pseudocost.inferences_total = self.inferences_total;
        pseudocost.nsamplestotal = self.nsamplestotal;
        pseudocost.ninferencestotal = self.ninferencestotal;
        pseudocost.ncutoffstotal = self.ncutoffstotal;
        pseudocost.remove_changed();
    }

    pub fn remove_changed(&mut self) {
        for delta in self.deltas.iter() {
            self.changedpos[delta.col as usize] = -1;
        }
        self.deltas.clear();
        self.delta_cost_sum = 0.0;
        self.delta_inferences_sum = 0.0;
        self.delta_nsamplestotal = 0;
        self.delta_ninferencestotal = 0;
    }
}
