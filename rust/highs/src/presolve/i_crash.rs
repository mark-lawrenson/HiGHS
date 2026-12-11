//! Port of `highs/presolve/ICrash.cpp`, `highs/presolve/ICrash.h`.
use crate::io::highs_io::HighsLogOptions;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ICrashStrategy {
    #[default]
    kPenalty,
    kAdmm,
    kICA,
    kUpdatePenalty,
    kUpdateAdmm,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ICrashIterationDetails {
    pub num: i32,
    pub weight: f64,
    pub lambda_norm_2: f64,

    pub lp_objective: f64,
    pub quadratic_objective: f64,
    pub residual_norm_2: f64,

    pub time: f64,
}

/// The C++ default-initialises this struct, leaving its numbers unset; here
/// they start at zero.
#[derive(Clone, Debug, Default)]
pub struct ICrashInfo {
    pub num_iterations: i32,

    pub final_lp_objective: f64,
    pub final_quadratic_objective: f64,
    pub final_residual_norm_2: f64,

    pub starting_weight: f64,
    pub final_weight: f64,

    pub details: Vec<ICrashIterationDetails>,
    pub x_values: Vec<f64>,

    pub total_time: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ICrashOptions {
    pub dualize: bool,
    pub strategy: ICrashStrategy,
    pub starting_weight: f64,
    pub iterations: crate::util::highs_int::HighsInt,
    pub approximate_minimization_iterations: crate::util::highs_int::HighsInt,
    pub exact: bool,
    /// gets ignored if exact is set to true
    pub breakpoints: bool,
    pub log_options: HighsLogOptions,
}
