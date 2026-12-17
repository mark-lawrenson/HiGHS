//! Port of `highs/ipm/IpxSolution.h`.

use super::ipx::ipx_internal::Int;

#[derive(Default)]
pub struct IpxSolution {
    pub num_col: Int,
    pub num_row: Int,
    pub ipx_col_value: Vec<f64>,
    pub ipx_row_value: Vec<f64>,
    pub ipx_col_dual: Vec<f64>,
    pub ipx_row_dual: Vec<f64>,
    pub ipx_col_status: Vec<Int>,
    pub ipx_row_status: Vec<Int>,
}
