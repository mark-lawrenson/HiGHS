//! Port of `highs/ipm/hipo/ipm/Info.h`. The C++ leaves several scalars
//! uninitialised; here they start at zero.
use super::status::{Status, kOk, kStatusNotSet};
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::ipm::ipx::ipx_internal::Info as IpxInfo;

pub type TimeProfileItem = usize;
pub const kMatrixStructureTime_NE: TimeProfileItem = 0;
pub const kMatrixStructureTime_AS: TimeProfileItem = 1;
pub const kMatrixValuesTime: TimeProfileItem = 2;
pub const kAnalyseTime: TimeProfileItem = 3;
pub const kAnalyseTime_NE: TimeProfileItem = 4;
pub const kAnalyseTime_AS: TimeProfileItem = 5;
pub const kFactoriseTime: TimeProfileItem = 6;
pub const kSolveTime: TimeProfileItem = 7;
pub const kInsertSplitTime: TimeProfileItem = 8;
pub const kRefinementResTime: TimeProfileItem = 9;
pub const kRefinementOmegaTime: TimeProfileItem = 10;
pub const kInitialiseTime: TimeProfileItem = 11;
pub const kPrepareTime: TimeProfileItem = 12;
pub const kPredictorTime: TimeProfileItem = 13;
pub const kCorrectorsTime: TimeProfileItem = 14;
pub const kStepTime: TimeProfileItem = 15;
pub const kSolve2x2Time: TimeProfileItem = 16;
pub const kRecoverTime: TimeProfileItem = 17;
pub const kRefineTime: TimeProfileItem = 18;
pub const kResidualsTime: TimeProfileItem = 19;
pub const KTimeProfileItemCount: TimeProfileItem = 20;

#[derive(Clone, Debug)]
pub struct Info {
    // Size of problem, as seen by the solver
    pub m_solver: Int,
    pub n_solver: Int,
    // Size of original problem
    pub m_original: Int,
    pub n_original: Int,
    pub status: Status,
    pub error: Int,
    // residuals and objectives of final solution
    pub p_res_rel: f64,
    pub p_res_abs: f64,
    pub d_res_rel: f64,
    pub d_res_abs: f64,
    pub p_obj: f64,
    pub d_obj: f64,
    pub pd_gap: f64,
    pub ipm_iter: Int,
    pub ipx_used: bool,
    pub ipx_info: IpxInfo,
    pub correctors: Int,
    pub factor_number: Int,
    pub solve_number: Int,
    pub times: [f64; KTimeProfileItemCount],
}

impl Default for Info {
    fn default() -> Self {
        Info {
            m_solver: 0,
            n_solver: 0,
            m_original: 0,
            n_original: 0,
            status: kStatusNotSet,
            error: kOk,
            p_res_rel: 0.0,
            p_res_abs: 0.0,
            d_res_rel: 0.0,
            d_res_abs: 0.0,
            p_obj: 0.0,
            d_obj: 0.0,
            pd_gap: 0.0,
            ipm_iter: 0,
            ipx_used: false,
            ipx_info: IpxInfo::default(),
            correctors: 0,
            factor_number: 0,
            solve_number: 0,
            times: [0.0; KTimeProfileItemCount],
        }
    }
}
