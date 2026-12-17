//! Port of `highs/ipm/hipo/factorhighs/DataCollector.cpp`, `DataCollector.h`.
//!
//! DataCollector collects debug data during the factorisations. The C++
//! collects it only when HIPO_COLLECT_EXPENSIVE_DATA is defined and times only
//! when HIPO_TIMING_LEVEL > 0, both at compile time; the default build has
//! neither, so every collecting and printing function here is empty, as in
//! that build.
use super::timing::{TimeItems, kTimeBlasEnd, kTimeBlasStart, kTimeSize};
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::ipm::hipo::auxiliary::logger::Logger;

/// data of one factorisation (empty without HIPO_COLLECT_EXPENSIVE_DATA)
#[derive(Default, Clone, Copy)]
pub struct IterData {}

pub struct DataCollector {
    // Record of times and BLAS calls
    pub times_: Vec<f64>,
    pub blas_calls_: Vec<Int>,
    // record of data of ipm iterations
    pub iter_data_record_: Vec<IterData>,
}

impl Default for DataCollector {
    fn default() -> Self {
        DataCollector {
            times_: vec![0.0; kTimeSize as usize],
            blas_calls_: vec![0; (kTimeBlasEnd - kTimeBlasStart + 1) as usize],
            iter_data_record_: Vec::new(),
        }
    }
}

impl DataCollector {
    /// add an empty IterData object to the record
    pub fn append(&mut self) {
        self.iter_data_record_.push(IterData::default());
    }

    /// access most recent record of data
    pub fn back(&mut self) -> &mut IterData {
        if self.iter_data_record_.is_empty() {
            self.append();
        }
        self.iter_data_record_.last_mut().unwrap()
    }

    pub fn sum_time(&self, _i: TimeItems, _t: f64) {}
    pub fn count_reg_piv(&self) {}
    pub fn count_swap(&self) {}
    pub fn count_2x2(&self) {}
    pub fn set_wrong_sign(&self, _p: f64) {}
    pub fn set_max_reg(&self, _new_reg: f64) {}
    pub fn set_extreme_entries(&self, _min_d: f64, _max_d: f64, _minoff_d: f64, _maxoff_d: f64) {}
    pub fn set_norms(&self, _norm1: f64, _maxdiag: f64) {}
    pub fn print_times(&self, _logger: &Logger) {}
    pub fn print_iter(&self, _logger: &Logger) {}
}
