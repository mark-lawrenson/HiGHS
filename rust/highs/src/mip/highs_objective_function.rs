//! Port of `mip/HighsObjectiveFunction.h` and `mip/HighsObjectiveFunction.cpp`.
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::util::highs_int::HighsInt;

pub struct HighsObjectiveFunction {
    // SAFETY: the model of the MIP solver, which outlives `mipdata_`.
    pub model: *const HighsLp,
    pub obj_int_scale: f64,
    pub num_integral: HighsInt,
    pub num_binary: HighsInt,
    pub objective_nonzeros: Vec<HighsInt>,
    pub objective_vals: Vec<f64>,
    pub clique_partition_start: Vec<HighsInt>,
    pub col_to_partition: Vec<HighsInt>,
}

impl HighsObjectiveFunction {
    pub fn new(mipsolver: &HighsMipSolver) -> Self {
        todo!("HighsObjectiveFunction::HighsObjectiveFunction")
    }

    pub fn setup_clique_partition(&mut self, globaldom: &HighsDomain, clique_table: &mut HighsCliqueTable) {
        todo!("HighsObjectiveFunction::setupCliquePartition")
    }

    pub fn check_integrality(&mut self, epsilon: f64) {
        todo!("HighsObjectiveFunction::checkIntegrality")
    }

    /// returns the vector of column indices with nonzero objective value.
    /// They will be ordered so that binary columns come first
    pub fn get_objective_nonzeros(&self) -> &Vec<HighsInt> {
        &self.objective_nonzeros
    }

    pub fn get_objective_values_packed(&self) -> &Vec<f64> {
        &self.objective_vals
    }

    pub fn get_num_binaries_in_objective(&self) -> HighsInt {
        self.num_binary
    }

    pub fn get_clique_partition_starts(&self) -> &Vec<HighsInt> {
        &self.clique_partition_start
    }

    pub fn get_num_clique_partitions(&self) -> HighsInt {
        self.clique_partition_start.len() as HighsInt - 1
    }

    pub fn get_col_clique_partition(&self, col: HighsInt) -> HighsInt {
        self.col_to_partition[col as usize]
    }

    pub fn integral_scale(&self) -> f64 {
        self.obj_int_scale
    }

    pub fn is_integral(&self) -> bool {
        self.obj_int_scale != 0.0
    }

    pub fn is_zero(&self) -> bool {
        self.objective_nonzeros.is_empty()
    }
}
