//! Port of `highs/ipm/ipx/ipx_internal.h`.

pub use super::ipx_config::ipxint;
use super::ipx_info::ipx_info;
use super::ipx_parameters::ipx_parameters;

pub type Int = ipxint;

/// `ipx::Info`: an `ipx_info` that starts zeroed.
pub type Info = ipx_info;

/// `ipx::Parameters`: an `ipx_parameters` with IPX's defaults.
pub type Parameters = ipx_parameters;

impl Default for ipx_parameters {
    fn default() -> Self {
        ipx_parameters {
            display: 1,
            logfile: None,
            print_interval: 60.0,
            analyse_basis_data: false,
            time_limit: -1.0,
            dualize: -1,
            scale: 1,
            ipm_maxiter: 300,
            ipm_feasibility_tol: 1e-6,
            ipm_optimality_tol: 1e-8,
            ipm_drop_primal: 1e-9,
            ipm_drop_dual: 1e-9,
            kkt_tol: 0.3,
            crash_basis: 1,
            dependency_tol: 1e-6,
            volume_tol: 2.0,
            rows_per_slice: 10000,
            maxskip_updates: 10,
            lu_kernel: 0,
            lu_pivottol: 0.0625,
            run_crossover: 1,
            start_crossover_tol: 1e-8,
            pfeasibility_tol: 1e-7,
            dfeasibility_tol: 1e-7,
            debug: 0,
            switchiter: -1,
            stop_at_switch: 0,
            update_heuristic: 1,
            maxpasses: -1,
            run_centring: 0,
            max_centring_steps: 5,
            centring_ratio_tolerance: 100.0,
            centring_ratio_reduction: 1.5,
            centring_alpha_scaling: 0.5,
            bad_products_tolerance: 3,
            highs_logging: false,
            timeless_log: false,
            log_options: Default::default(),
        }
    }
}

/// `std::valarray<double>`.
pub type Vector = Vec<f64>;

/// When the density of a vector is below this threshold, sparse operations
/// are used.
pub const kHypersparseThreshold: f64 = 0.1;

/// Pivot tolerance for LU factorizations that detect dependent columns.
pub const kLuDependencyTol: f64 = 1e-3;

/// A factorization whose residual test exceeds this is reported unstable.
pub const kLuStabilityThreshold: f64 = 1e-12;

/// Relative error in the new diagonal entry of U above which an update is
/// reported unstable.
pub const kFtDiagErrorTol: f64 = 1e-8;
