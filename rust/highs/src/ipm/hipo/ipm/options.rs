//! Port of `highs/ipm/hipo/ipm/Options.h`.
use super::parameters::{kIpmTolDefault, kMaxIterDefault};
use crate::io::highs_io::HighsLogOptions;
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::lp_data::h_const::hipo::ParallelTechnique;
use crate::lp_data::h_const::{kHighsChooseString, kHighsOffString};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ParallelType {
    // value-initialised in the C++ (array member of an aggregate): kOff
    #[default]
    kOff,
    kChoose,
    kOn,
}

const N_PAR: usize = ParallelTechnique::kCount as usize;

#[derive(Clone)]
pub struct Options {
    // Solver options
    pub nla: String,
    pub crossover: String,
    pub ordering: String,
    pub factor: String,

    // Ipm parameters
    pub max_iter: Int,
    pub feasibility_tol: f64,
    pub optimality_tol: f64,
    pub crossover_tol: f64,
    pub refine_with_ipx: bool,
    pub stop_if_no_memory: bool,
    pub time_limit: f64,
    pub block_size: Int,
    pub random_seed: Int,
    pub parallel: [ParallelType; N_PAR],

    // Logging
    pub display: bool,
    pub timeless_log: bool,
    // SAFETY: the log options of the Highs object that runs HiPO, which
    // outlive the solver, as the C++ pointer does.
    pub log_options: Option<*const HighsLogOptions>,
}

unsafe impl Send for Options {}
unsafe impl Sync for Options {}

impl Default for Options {
    fn default() -> Self {
        Options {
            nla: kHighsChooseString.to_string(),
            crossover: kHighsOffString.to_string(),
            ordering: kHighsChooseString.to_string(),
            factor: kHighsChooseString.to_string(),
            max_iter: kMaxIterDefault,
            feasibility_tol: kIpmTolDefault,
            optimality_tol: kIpmTolDefault,
            crossover_tol: kIpmTolDefault,
            refine_with_ipx: true,
            stop_if_no_memory: false,
            time_limit: -1.0,
            block_size: 0,
            random_seed: 0,
            parallel: [ParallelType::kOff; N_PAR],
            display: true,
            timeless_log: false,
            log_options: None,
        }
    }
}

impl Options {
    /// static_cast<bool> of the enum: kOff is false, kChoose and kOn true
    pub fn get_parallel(&self, bit: ParallelTechnique) -> bool {
        self.parallel[bit as usize] as i32 != 0
    }
    pub fn set_parallel(&mut self, bit: ParallelTechnique, t: ParallelType) {
        self.parallel[bit as usize] = t;
    }
    pub fn choose_parallel(&mut self, bit: ParallelTechnique, default_behaviour: bool) {
        let type_default = if default_behaviour { ParallelType::kOn } else { ParallelType::kOff };
        if self.parallel[bit as usize] == ParallelType::kChoose {
            self.set_parallel(bit, type_default);
        }
    }
}

pub fn test_parallel_bit(option: Int, bit: Int) -> bool {
    option & (1 << bit) != 0
}
