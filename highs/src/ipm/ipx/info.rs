//! Port of `highs/ipm/ipx/info.cc`, `highs/ipm/ipx/info.h`.

use super::{ipx_internal::Int, ipx_status::*};

pub fn status_string(status: Int) -> &'static str {
    match status {
        IPX_STATUS_not_run => "not run",
        IPX_STATUS_solved => "solved",
        IPX_STATUS_stopped => "stopped",
        IPX_STATUS_no_model => "no model",
        IPX_STATUS_out_of_memory => "out of memory",
        IPX_STATUS_internal_error => "internal error",
        IPX_STATUS_optimal => "optimal",
        IPX_STATUS_imprecise => "imprecise",
        IPX_STATUS_primal_infeas => "primal infeas",
        IPX_STATUS_dual_infeas => "dual infeas",
        IPX_STATUS_time_limit => "time limit",
        IPX_STATUS_iter_limit => "iter limit",
        IPX_STATUS_no_progress => "no progress",
        IPX_STATUS_failed => "failed",
        IPX_STATUS_debug => "debug",
        _ => "unknown",
    }
}
