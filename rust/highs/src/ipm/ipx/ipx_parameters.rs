//! Port of `highs/ipm/ipx/ipx_parameters.h`. The defaults are those of
//! `ipx::Parameters` in `ipx_internal.h`.

use super::ipx_config::ipxint;
use crate::io::highs_io::HighsLogOptions;

#[derive(Debug, Clone)]
pub struct ipx_parameters {
    // Solver control
    pub display: ipxint,
    pub logfile: Option<String>,
    pub print_interval: f64,
    pub time_limit: f64,
    pub analyse_basis_data: bool,

    // Preprocessing
    pub dualize: ipxint,
    pub scale: ipxint,

    // Interior point method
    pub ipm_maxiter: ipxint,
    pub ipm_feasibility_tol: f64,
    pub ipm_optimality_tol: f64,
    pub ipm_drop_primal: f64,
    pub ipm_drop_dual: f64,

    // Linear solver
    pub kkt_tol: f64,

    // Basis construction in IPM
    pub crash_basis: ipxint,
    pub dependency_tol: f64,
    pub volume_tol: f64,
    pub rows_per_slice: ipxint,
    pub maxskip_updates: ipxint,

    // LU factorization
    pub lu_kernel: ipxint,
    pub lu_pivottol: f64,

    // Crossover
    pub run_crossover: ipxint,
    pub start_crossover_tol: f64,
    pub pfeasibility_tol: f64,
    pub dfeasibility_tol: f64,

    // Debugging
    pub debug: ipxint,
    pub switchiter: ipxint,
    pub stop_at_switch: ipxint,
    pub update_heuristic: ipxint,
    pub maxpasses: ipxint,

    // Centring
    pub run_centring: ipxint,
    pub max_centring_steps: ipxint,
    pub centring_ratio_tolerance: f64,
    pub centring_ratio_reduction: f64,
    pub centring_alpha_scaling: f64,
    pub bad_products_tolerance: ipxint,

    // HiGHS logging parameters
    pub highs_logging: bool,
    pub timeless_log: bool,
    pub log_options: *const HighsLogOptions,
}
