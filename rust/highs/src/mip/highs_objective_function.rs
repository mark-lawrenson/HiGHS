//! Port of `mip/HighsObjectiveFunction.h` and `mip/HighsObjectiveFunction.cpp`.
use crate::lp_data::highs_lp::HighsLp;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::kHighsTiny;
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_integers::HighsIntegers;
use crate::util::std_algo::partition;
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
        let model_ptr = mipsolver.model_;
        let model = mipsolver.model();
        let ncol = model.num_col_ as usize;
        let mut s = HighsObjectiveFunction {
            model: model_ptr,
            obj_int_scale: 0.0,
            num_integral: 0,
            num_binary: 0,
            objective_nonzeros: Vec::with_capacity(ncol),
            objective_vals: Vec::new(),
            clique_partition_start: Vec::new(),
            col_to_partition: Vec::new(),
        };

        for i in 0..ncol {
            if model.col_cost_[i] != 0.0 {
                s.objective_nonzeros.push(i as HighsInt);
            }
        }

        s.col_to_partition.resize(ncol, -1);
        s.clique_partition_start.resize(1, 0);

        if s.objective_nonzeros.is_empty() {
            s.num_binary = 0;
            s.num_integral = 0;
            s.obj_int_scale = 1.0;
            return s;
        }

        s.num_integral = partition(&mut s.objective_nonzeros, |&i| !mipsolver.is_col_continuous(i)) as HighsInt;

        if s.num_integral == 0 {
            s.num_binary = 0;
        } else {
            s.num_binary = partition(&mut s.objective_nonzeros[..s.num_integral as usize], |&i| {
                model.col_lower_[i as usize] == 0.0 && model.col_upper_[i as usize] == 1.0
            }) as HighsInt;
        }

        s.objective_vals.reserve(s.objective_nonzeros.len());
        for &i in &s.objective_nonzeros {
            s.objective_vals.push(model.col_cost_[i as usize]);
        }

        s.obj_int_scale = 0.0;
        s
    }

    pub fn setup_clique_partition(&mut self, _globaldom: &HighsDomain, clique_table: &mut HighsCliqueTable) {
        // skip if not more than 1 binary column is present
        if self.num_binary <= 1 {
            return;
        }
        // SAFETY: see the field.
        let model = unsafe { &*self.model };
        let nb = self.num_binary as usize;

        let mut clqvars: Vec<CliqueVar> = Vec::new();
        for &col in &self.objective_nonzeros[..nb] {
            clqvars.push(CliqueVar::new(col, (model.col_cost_[col as usize] < 0.0) as HighsInt));
        }

        clique_table.clique_partition_objective(&model.col_cost_, &mut clqvars, &mut self.clique_partition_start);
        let num_partitions = self.clique_partition_start.len() as HighsInt - 1;
        if num_partitions == self.num_binary {
            self.clique_partition_start.truncate(1);
        } else {
            let mut p = 0usize;
            let mut k: HighsInt = 0;
            for i in 0..num_partitions as usize {
                if self.clique_partition_start[i + 1] - self.clique_partition_start[i] == 1 {
                    continue;
                }
                self.clique_partition_start[p] = k;
                for j in self.clique_partition_start[i]..self.clique_partition_start[i + 1] {
                    self.col_to_partition[clqvars[j as usize].col() as usize] = k;
                    k += 1;
                }
                p += 1;
            }

            self.clique_partition_start[p] = k;
            self.clique_partition_start.truncate(p + 1);

            let ctp = &self.col_to_partition;
            pdqsort_by(&mut self.objective_nonzeros[..nb], |&i, &j| {
                (ctp[i as usize] as u32, HighsHashHelpers::hash(&i)) < (ctp[j as usize] as u32, HighsHashHelpers::hash(&j))
            });

            for i in 0..nb {
                self.objective_vals[i] = model.col_cost_[self.objective_nonzeros[i] as usize];
            }
        }
    }

    pub fn check_integrality(&mut self, epsilon: f64) {
        if self.num_integral == self.objective_nonzeros.len() as HighsInt {
            if self.num_integral != 0 {
                self.obj_int_scale = HighsIntegers::integral_scale(&self.objective_vals, epsilon, epsilon);
                if self.obj_int_scale * kHighsTiny > epsilon {
                    self.obj_int_scale = 0.0;
                }
            } else {
                self.obj_int_scale = 1.0;
            }
        }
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
