//! Port of `highs/ipm/hipo/ipm/Status.h`. Error and Status are unscoped C++
//! enums, so they are sets of Int consts.
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::ipm::ipx::ipx_status::*;

pub type Error = Int;
pub const kOk: Error = 0;
pub const kErrorModel: Error = 1;
pub const kErrorOverflow: Error = 2;
pub const kErrorAnalyse: Error = 3;
pub const kErrorFactorise: Error = 4;
pub const kErrorSolve: Error = 5;
pub const kErrorIpx: Error = 6;
pub const kErrorNan: Error = 7;
pub const kErrorNegativeComponent: Error = 8;
pub const kErrorInvalidPointer: Error = 9;
pub const kErrorFailedAllocation: Error = 10;
pub const kErrorScheduler: Error = 11;
// Carries the C++ HighsPredictedOutOfMemory exception to the solve wrapper.
pub(crate) const kErrorPredictedOutOfMemory: Error = 12;

pub type Status = Int;
pub const kStatusTypeStopped: Status = 100;
pub const kStatusNotSet: Status = 101;
pub const kStatusNoProgress: Status = 102;
pub const kStatusMaxIter: Status = 103;
pub const kStatusTimeLimit: Status = 104;
pub const kStatusUserInterrupt: Status = 105;
pub const kStatusTypeFailed: Status = 106;
pub const kStatusError: Status = 107;
pub const kStatusUnknown: Status = 108;
pub const kStatusTypeSolved: Status = 109;
pub const kStatusImprecise: Status = 110;
pub const kStatusPrimalInfeasible: Status = 111;
pub const kStatusDualInfeasible: Status = 112;
pub const kStatusOptimal: Status = 113;

#[allow(non_snake_case)]
pub fn IpxToHipoStatus(ipx_status: Int) -> Status {
    match ipx_status {
        IPX_STATUS_not_run => kStatusNotSet,
        IPX_STATUS_no_progress => kStatusNoProgress,
        IPX_STATUS_iter_limit => kStatusMaxIter,
        IPX_STATUS_time_limit => kStatusTimeLimit,
        IPX_STATUS_user_interrupt => kStatusUserInterrupt,
        IPX_STATUS_failed => kStatusError,
        IPX_STATUS_imprecise => kStatusImprecise,
        IPX_STATUS_primal_infeas => kStatusPrimalInfeasible,
        IPX_STATUS_dual_infeas => kStatusDualInfeasible,
        IPX_STATUS_optimal => kStatusOptimal,
        _ => kStatusUnknown,
    }
}

pub fn error_string(error: Error) -> String {
    match error {
        kErrorModel => "Error with model",
        kErrorOverflow => "Integer overflow",
        kErrorAnalyse => "Error in analyse phase",
        kErrorFactorise => "Error in factorise phase",
        kErrorSolve => "Error in solve phase",
        kErrorIpx => "Error in IPX",
        kErrorNan => "NaN detected",
        kErrorNegativeComponent => "Negative component detected",
        kErrorInvalidPointer => "Invalid pointer",
        kErrorFailedAllocation => "Failed allocation",
        kErrorScheduler => "Task scheduler not initialised",
        kErrorPredictedOutOfMemory => "predicted to run out of memory",
        _ => "Unknown error",
    }
    .to_string()
}

pub fn status_string(status: Status) -> String {
    match status {
        kStatusNotSet => "Not run",
        kStatusNoProgress => "No progress",
        kStatusMaxIter => "Reached maximum iterations",
        kStatusTimeLimit => "Time limit",
        kStatusUserInterrupt => "User interrupt",
        kStatusError => "Internal error",
        kStatusImprecise => "Imprecise solution",
        kStatusPrimalInfeasible => "Primal infeasible",
        kStatusDualInfeasible => "Dual infeasible",
        kStatusOptimal => "Optimal",
        _ => "Unknown status",
    }
    .to_string()
}
