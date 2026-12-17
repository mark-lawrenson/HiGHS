//! Port of `highs/lp_data/HighsRunData.cpp`, `highs/lp_data/HighsRunData.h`.
//!
//! The C++ records point at the fields of the `HighsRunData` that owns them.
//! Here each record holds a getter of its field instead, so that the struct
//! can be cloned without its records pointing into the original; the
//! functions that take `run_data_records` in C++ take the `HighsRunData`.

use std::io::Write;

use crate::io::highs_io::{highs_insert_md_escapes, highs_log_user, HighsFileType, HighsLogOptions};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum RunDataStatus {
    kOk = 0,
    kUnknownRunData,
    kIllegalValue,
    kUnavailable,
}

/// The value of a record: a getter of its field in `HighsRunData`
#[derive(Clone, Copy)]
pub enum RunDataRecordValue {
    Int64(fn(&HighsRunData) -> i64),
    Int(fn(&HighsRunData) -> HighsInt),
    Double(fn(&HighsRunData) -> f64),
}

#[derive(Clone)]
pub struct RunDataRecord {
    pub type_: HighsRunDataType,
    pub name: String,
    pub description: String,
    pub advanced: bool,
    pub value: RunDataRecordValue,
}

impl std::fmt::Debug for RunDataRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunDataRecord").field("type_", &self.type_).field("name", &self.name).finish()
    }
}

#[derive(Clone, Debug)]
pub struct HighsRunData {
    pub valid: bool,
    pub presolved_model_num_col: HighsInt,
    pub presolved_model_num_row: HighsInt,
    pub presolved_model_num_nz: HighsInt,
    pub num_simplex_iterations_after_postsolve: HighsInt,
    pub presolve_time: f64,
    pub solve_time: f64,
    pub postsolve_time: f64,
    pub records: Vec<RunDataRecord>,
}

impl Default for HighsRunData {
    /// The C++ constructor sets each value to its record's default, 0, and
    /// leaves `valid` uninitialised: it is false here
    fn default() -> Self {
        let mut run_data = HighsRunData {
            valid: false,
            presolved_model_num_col: 0,
            presolved_model_num_row: 0,
            presolved_model_num_nz: 0,
            num_simplex_iterations_after_postsolve: 0,
            presolve_time: 0.0,
            solve_time: 0.0,
            postsolve_time: 0.0,
            records: Vec::new(),
        };
        run_data.init_records();
        run_data
    }
}

impl HighsRunData {
    fn init_records(&mut self) {
        // Not used
        let advanced = false;
        let int = |name: &str, description: &str, get: fn(&HighsRunData) -> HighsInt| RunDataRecord {
            type_: HighsRunDataType::kInt,
            name: name.to_string(),
            description: description.to_string(),
            advanced,
            value: RunDataRecordValue::Int(get),
        };
        let double = |name: &str, description: &str, get: fn(&HighsRunData) -> f64| RunDataRecord {
            type_: HighsRunDataType::kDouble,
            name: name.to_string(),
            description: description.to_string(),
            advanced,
            value: RunDataRecordValue::Double(get),
        };
        self.records = vec![
            int("presolved_model_num_col", "Number of columns in presolved model", |r| r.presolved_model_num_col),
            int("presolved_model_num_row", "Number of rows in presolved model", |r| r.presolved_model_num_row),
            int("presolved_model_num_nz", "Number of nonzeros in presolved model", |r| r.presolved_model_num_nz),
            int(
                "num_simplex_iterations_after_postsolve",
                "Number of simplex iterations after postsolve",
                |r| r.num_simplex_iterations_after_postsolve,
            ),
            double("presolve_time", "Presolve time", |r| r.presolve_time),
            double("solve_time", "Solve time", |r| r.solve_time),
            double("postsolve_time", "Postsolve time", |r| r.postsolve_time),
        ];
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
        self.presolved_model_num_col = kHighsIllegalIntMeasure;
        self.presolved_model_num_row = kHighsIllegalIntMeasure;
        self.presolved_model_num_nz = kHighsIllegalIntMeasure;
        self.num_simplex_iterations_after_postsolve = kHighsIllegalIntMeasure;
        self.presolve_time = kHighsIllegalDoubleMeasure;
        self.solve_time = kHighsIllegalDoubleMeasure;
        self.postsolve_time = kHighsIllegalDoubleMeasure;
    }

    pub fn equal(&self, run_data_: &HighsRunData) -> bool {
        run_data_.valid == self.valid
            && run_data_.presolved_model_num_col == self.presolved_model_num_col
            && run_data_.presolved_model_num_row == self.presolved_model_num_row
            && run_data_.presolved_model_num_nz == self.presolved_model_num_nz
            && run_data_.num_simplex_iterations_after_postsolve == self.num_simplex_iterations_after_postsolve
            && run_data_.presolve_time == self.presolve_time
            && run_data_.solve_time == self.solve_time
            && run_data_.postsolve_time == self.postsolve_time
    }
}

fn run_data_entry_type_to_string(type_: HighsRunDataType) -> &'static str {
    match type_ {
        HighsRunDataType::kInt64 => "int64_t",
        HighsRunDataType::kInt => "HighsInt",
        _ => "double",
    }
}

pub fn get_run_data_index(
    report_log_options: &HighsLogOptions,
    name: &str,
    run_data: &HighsRunData,
    index: &mut HighsInt,
) -> RunDataStatus {
    let num_run_data = run_data.records.len() as HighsInt;
    *index = 0;
    while *index < num_run_data {
        if run_data.records[*index as usize].name == name {
            return RunDataStatus::kOk;
        }
        *index += 1;
    }
    highs_log_user(
        report_log_options,
        HighsLogType::kError,
        &format!("getRunDataIndex: Run data \"{}\" is unknown\n", name),
    );
    RunDataStatus::kUnknownRunData
}

/// The C++ overloads of `getLocalRunDataValue` for int64_t, HighsInt and
/// double, which `Highs::getRunDataValue` calls
pub trait RunDataValueOut: Sized {
    fn get_local_run_data_value(
        report_log_options: &HighsLogOptions,
        name: &str,
        valid: bool,
        run_data: &HighsRunData,
        value: &mut Self,
    ) -> RunDataStatus;
}

fn illegal_value_type(report_log_options: &HighsLogOptions, name: &str, type_: HighsRunDataType, not: &str) -> RunDataStatus {
    highs_log_user(
        report_log_options,
        HighsLogType::kError,
        &format!(
            "getRunDataValue: RunData \"{}\" requires value of type {}, not {}\n",
            name,
            run_data_entry_type_to_string(type_),
            not
        ),
    );
    RunDataStatus::kIllegalValue
}

#[cfg(not(feature = "highsint64"))]
impl RunDataValueOut for i64 {
    fn get_local_run_data_value(lo: &HighsLogOptions, name: &str, valid: bool, run_data: &HighsRunData, value: &mut i64) -> RunDataStatus {
        let mut index: HighsInt = 0;
        let status = get_run_data_index(lo, name, run_data, &mut index);
        if status != RunDataStatus::kOk {
            return status;
        }
        if !valid {
            return RunDataStatus::kUnavailable;
        }
        let record = &run_data.records[index as usize];
        match record.value {
            RunDataRecordValue::Int64(get) => {
                *value = get(run_data);
                RunDataStatus::kOk
            }
            _ => illegal_value_type(lo, name, record.type_, "int64_t"),
        }
    }
}

impl RunDataValueOut for HighsInt {
    fn get_local_run_data_value(
        lo: &HighsLogOptions,
        name: &str,
        valid: bool,
        run_data: &HighsRunData,
        value: &mut HighsInt,
    ) -> RunDataStatus {
        let mut index: HighsInt = 0;
        let status = get_run_data_index(lo, name, run_data, &mut index);
        if status != RunDataStatus::kOk {
            return status;
        }
        if !valid {
            return RunDataStatus::kUnavailable;
        }
        let record = &run_data.records[index as usize];
        match record.value {
            RunDataRecordValue::Int(get) => {
                *value = get(run_data);
                RunDataStatus::kOk
            }
            // With HIGHSINT64 this overload also reads int64_t run data.
            #[cfg(feature = "highsint64")]
            RunDataRecordValue::Int64(get) => {
                *value = get(run_data);
                RunDataStatus::kOk
            }
            #[cfg(not(feature = "highsint64"))]
            _ => illegal_value_type(lo, name, record.type_, "HighsInt"),
            #[cfg(feature = "highsint64")]
            _ => illegal_value_type(lo, name, record.type_, "HighsInt or int64_t"),
        }
    }
}

impl RunDataValueOut for f64 {
    fn get_local_run_data_value(lo: &HighsLogOptions, name: &str, valid: bool, run_data: &HighsRunData, value: &mut f64) -> RunDataStatus {
        let mut index: HighsInt = 0;
        let status = get_run_data_index(lo, name, run_data, &mut index);
        if status != RunDataStatus::kOk {
            return status;
        }
        if !valid {
            return RunDataStatus::kUnavailable;
        }
        let record = &run_data.records[index as usize];
        match record.value {
            RunDataRecordValue::Double(get) => {
                *value = get(run_data);
                RunDataStatus::kOk
            }
            _ => illegal_value_type(lo, name, record.type_, "double"),
        }
    }
}

pub fn get_local_run_data_value<T: RunDataValueOut>(
    report_log_options: &HighsLogOptions,
    name: &str,
    valid: bool,
    run_data: &HighsRunData,
    value: &mut T,
) -> RunDataStatus {
    T::get_local_run_data_value(report_log_options, name, valid, run_data, value)
}

pub fn get_local_run_data_type(
    report_log_options: &HighsLogOptions,
    name: &str,
    run_data: &HighsRunData,
    type_: &mut HighsRunDataType,
) -> RunDataStatus {
    let mut index: HighsInt = 0;
    let status = get_run_data_index(report_log_options, name, run_data, &mut index);
    if status != RunDataStatus::kOk {
        return status;
    }
    *type_ = run_data.records[index as usize].type_;
    RunDataStatus::kOk
}

pub fn write_run_data_to_file(file: &mut dyn Write, valid: bool, run_data: &HighsRunData, file_type: HighsFileType) -> HighsStatus {
    let documentation_file = file_type == HighsFileType::kMd;
    if !documentation_file && !valid {
        return HighsStatus::kWarning;
    }
    report_run_data(file, run_data, file_type);
    HighsStatus::kOk
}

/// The C++ `reportRunData` overloads: all the records, or one record
pub fn report_run_data(file: &mut dyn Write, run_data: &HighsRunData, file_type: HighsFileType) {
    for record in &run_data.records {
        report_run_data_record(file, record, run_data, file_type);
    }
}

pub fn report_run_data_record(file: &mut dyn Write, record: &RunDataRecord, run_data: &HighsRunData, file_type: HighsFileType) {
    let (type_md, type_full, value) = match record.value {
        RunDataRecordValue::Int64(get) => ("long integer", "int64_t", get(run_data).to_string()),
        RunDataRecordValue::Int(get) => ("integer", "HighsInt", get(run_data).to_string()),
        RunDataRecordValue::Double(get) => ("double", "double", crate::io::highs_io::c_format_g(get(run_data), 6)),
    };
    // Writes to the report file are not checked in the C++ either
    let _ = if file_type == HighsFileType::kMd {
        write!(
            file,
            "## {}\n- {}\n- Type: {}\n\n",
            highs_insert_md_escapes(&record.name),
            highs_insert_md_escapes(&record.description),
            type_md
        )
    } else if file_type == HighsFileType::kFull {
        write!(file, "\n# {}\n# [type: {}]\n{} = {}\n", record.description, type_full, record.name, value)
    } else {
        write!(file, "{:<30} = {}\n", record.name, value)
    };
}
