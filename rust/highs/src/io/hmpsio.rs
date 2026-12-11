//! Port of `highs/io/HMPSIO.cpp`, `highs/io/HMPSIO.h`: the fixed format MPS
//! reader and the MPS writer.

use crate::io::filereader::FilereaderRetcode;
use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_const::{HighsVarType, ObjSense};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;

pub const MPS_ROW_TY_N: HighsInt = 0;
pub const MPS_ROW_TY_E: HighsInt = 1;
pub const MPS_ROW_TY_L: HighsInt = 2;
pub const MPS_ROW_TY_G: HighsInt = 3;
pub const field_1_start: HighsInt = 1;
pub const field_1_width: HighsInt = 2;
pub const field_2_start: HighsInt = 4;
pub const field_2_width: HighsInt = 8;
pub const field_3_start: HighsInt = 14;
pub const field_3_width: HighsInt = 8;
pub const field_4_start: HighsInt = 24;
pub const field_4_width: HighsInt = 12;
pub const field_5_start: HighsInt = 39;
pub const field_5_width: HighsInt = 8;
pub const field_6_start: HighsInt = 49;
pub const field_6_width: HighsInt = 12;

#[allow(clippy::too_many_arguments)]
pub fn read_mps(
    log_options: &HighsLogOptions,
    filename: &str,
    mx_num_row: HighsInt,
    mx_num_col: HighsInt,
    num_row: &mut HighsInt,
    num_col: &mut HighsInt,
    obj_sense: &mut ObjSense,
    obj_offset: &mut f64,
    a_start: &mut Vec<HighsInt>,
    a_index: &mut Vec<HighsInt>,
    a_value: &mut Vec<f64>,
    col_cost: &mut Vec<f64>,
    col_lower: &mut Vec<f64>,
    col_upper: &mut Vec<f64>,
    row_lower: &mut Vec<f64>,
    row_upper: &mut Vec<f64>,
    integer_column: &mut Vec<HighsVarType>,
    objective_name: &mut String,
    col_names: &mut Vec<String>,
    row_names: &mut Vec<String>,
    q_dim: &mut HighsInt,
    q_start: &mut Vec<HighsInt>,
    q_index: &mut Vec<HighsInt>,
    q_value: &mut Vec<f64>,
    cost_row_location: &mut HighsInt,
    warning_issued: &mut bool,
    keep_n_rows: HighsInt,
) -> FilereaderRetcode {
    todo!()
}

#[allow(clippy::too_many_arguments)]
pub fn write_mps(
    log_options: &HighsLogOptions,
    filename: &str,
    model_name: &str,
    num_row: HighsInt,
    num_col: HighsInt,
    q_dim: HighsInt,
    sense: ObjSense,
    offset: f64,
    col_cost: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
    row_lower: &[f64],
    row_upper: &[f64],
    a_start: &[HighsInt],
    a_index: &[HighsInt],
    a_value: &[f64],
    q_start: &[HighsInt],
    q_index: &[HighsInt],
    q_value: &[f64],
    integrality: &[HighsVarType],
    objective_name: &str,
    col_names: &[String],
    row_names: &[String],
    use_free_format: bool,
) -> HighsStatus {
    todo!()
}

pub fn failure_in_section(log_options: &HighsLogOptions, section: &str) -> FilereaderRetcode {
    todo!()
}

pub fn write_model_as_mps(options: &HighsOptions, filename: &str, model: &HighsModel, free: bool) -> HighsStatus {
    todo!()
}
