//! Port of `highs/lp_data/HighsRanging.cpp`, `highs/lp_data/HighsRanging.h`.
use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug, Default)]
pub struct HighsRangingRecord {
    pub value_: Vec<f64>,
    pub objective_: Vec<f64>,
    pub in_var_: Vec<HighsInt>,
    pub ou_var_: Vec<HighsInt>,
}

impl HighsRangingRecord {
    fn clear(&mut self) {
        self.value_.clear();
        self.objective_.clear();
        self.in_var_.clear();
        self.ou_var_.clear();
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsRanging {
    pub valid: bool,
    pub col_cost_up: HighsRangingRecord,
    pub col_cost_dn: HighsRangingRecord,
    pub col_bound_up: HighsRangingRecord,
    pub col_bound_dn: HighsRangingRecord,
    pub row_bound_up: HighsRangingRecord,
    pub row_bound_dn: HighsRangingRecord,
}

impl HighsRanging {
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    pub fn clear(&mut self) {
        self.invalidate();
        self.col_cost_up.clear();
        self.col_cost_dn.clear();
        self.col_bound_up.clear();
        self.col_bound_dn.clear();
        self.row_bound_up.clear();
        self.row_bound_dn.clear();
    }
}

/// `kHighsInf` from `lp_data/HConst.h`; replaced by the api thread's once pushed.
const kHighsInf: f64 = f64::INFINITY;

fn inf_product(value: f64) -> f64 {
    // Multiplying value and kHighsInf
    if value == 0.0 { 0.0 } else { value * kHighsInf }
}

fn poss_inf_product(poss_inf: f64, value: f64) -> f64 {
    // Multiplying something that could be infinite and value
    if value == 0.0 { 0.0 } else { poss_inf * value }
}

// getRangingData and writeRangingFile take HighsLpSolverObject, HighsLp, HighsBasis
// and HighsSolution, so they follow once the api thread has pushed those types.
