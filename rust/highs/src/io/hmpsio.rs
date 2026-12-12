//! Port of `highs/io/HMPSIO.cpp`, `highs/io/HMPSIO.h`: the fixed format MPS
//! reader and the MPS writer.

use crate::io::filereader::FilereaderRetcode;
use crate::io::highs_io::{HighsLogOptions, c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::{HighsLogType, HighsVarType, ObjSense, kHighsInf};
use crate::lp_data::highs_model_utils::{find_model_objective_name, max_name_length};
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
    use crate::lp_data::highs_options::{kKeepNRowsDeleteEntries, kKeepNRowsDeleteRows};
    use std::collections::BTreeMap;
    use std::io::{BufRead, BufReader};
    *warning_issued = false;
    *num_row = 0;
    *num_col = 0;
    *q_dim = 0;
    *cost_row_location = -1;
    *obj_offset = 0.0;
    *obj_sense = ObjSense::kMinimize;
    objective_name.clear();
    a_start.clear();
    let Ok(file) = crate::io::filereader::open_input(filename) else {
        return FilereaderRetcode::kFileNotFound;
    };
    // Fixed-format identifiers are eight bytes, including embedded and padding spaces.
    let mut rows = BTreeMap::<[u8; 8], usize>::new();
    let mut cols = BTreeMap::<[u8; 8], usize>::new();
    let mut row_type = Vec::new();
    let mut rhs = Vec::new();
    let mut ranges = Vec::new();
    let mut objective = None;
    let mut last = None;
    let mut integer = HighsVarType::kContinuous;
    let mut previous_col = None;
    let mut diagonal = false;
    let mut section = "";
    let mut endata = false;
    row_names.clear();
    col_names.clear();
    for line in BufReader::new(file).split(b'\n') {
        let Ok(line) = line else {
            return failure_in_section(log_options, section);
        };
        for chunk in line.chunks(127) {
            let text = chunk.trim_ascii_end();
            if text.len() <= 1 || text[0] == b'*' {
                continue;
            }
            if text[0] != b' ' {
                if section == "OBJSENSE" {
                    return failure_in_section(log_options, section);
                }
                section = match text[0] {
                    b'N' if section.is_empty() => "NAME",
                    b'O' if section == "NAME" => "OBJSENSE",
                    b'R' if section == "NAME" => "ROWS",
                    b'C' if section == "ROWS" => "COLUMNS",
                    b'R' if text.starts_with(b"RHS") => "RHS",
                    b'R' => "RANGES",
                    b'B' => "BOUNDS",
                    b'Q' => {
                        *warning_issued = true;
                        highs_log_user(
                            log_options,
                            HighsLogType::kWarning,
                            "Quadratic section: under development. Assumes QUADOBJ/QSECTION section\n",
                        );
                        *q_dim = *num_col;
                        q_start.clear();
                        "QUADOBJ/QSECTION"
                    }
                    b'E' => {
                        endata = true;
                        break;
                    }
                    _ => return failure_in_section(log_options, section),
                };
                continue;
            }
            let mut padded = [b' '; 128];
            padded[..text.len()].copy_from_slice(text);
            if section == "OBJSENSE" {
                *obj_sense = match &padded[2..5] {
                    b"MAX" => ObjSense::kMaximize,
                    b"MIN" => ObjSense::kMinimize,
                    _ => return failure_in_section(log_options, section),
                };
                section = "NAME";
                continue;
            }
            if &padded[14..21] == b"'MARKER" {
                match padded[22..].trim_ascii() {
                    b"'INTORG'" => integer = HighsVarType::kInteger,
                    b"'INTEND'" => integer = HighsVarType::kContinuous,
                    _ => {}
                }
                continue;
            }
            let flag = if padded[2] == b' ' { padded[1] } else { padded[2] };
            let name: [u8; 8] = padded[4..12].try_into().unwrap();
            for (field, number) in [(14, 24), (39, 49)] {
                if field == 39 && text.len() <= 39 {
                    break;
                }
                let key: [u8; 8] = padded[field..field + 8].try_into().unwrap();
                let value = crate::util::highs_utils::atof(&String::from_utf8_lossy(&padded[number..]));
                match section {
                    "ROWS" => {
                        if flag == b'N' && (objective.is_none() || keep_n_rows == kKeepNRowsDeleteRows) {
                            if objective.is_none() {
                                objective = Some(name);
                                *objective_name = String::from_utf8_lossy(name.trim_ascii()).into_owned();
                                *cost_row_location = *num_row;
                            }
                        } else {
                            if mx_num_row > 0 && *num_row >= mx_num_row {
                                return failure_in_section(log_options, section);
                            }
                            rows.insert(name, *num_row as usize);
                            *num_row += 1;
                            row_type.push(flag);
                            row_names.push(String::from_utf8_lossy(name.trim_ascii()).into_owned());
                            rhs.push(0.0);
                            ranges.push(None);
                        }
                    }
                    "COLUMNS" => {
                        if last != Some(name) {
                            if mx_num_col > 0 && *num_col >= mx_num_col {
                                return failure_in_section(log_options, section);
                            }
                            last = Some(name);
                            cols.insert(name, *num_col as usize);
                            *num_col += 1;
                            col_cost.push(0.0);
                            a_start.push(a_index.len() as HighsInt);
                            integer_column.push(integer);
                            col_names.push(String::from_utf8_lossy(name.trim_ascii()).into_owned());
                            col_lower.push(0.0);
                            col_upper.push(kHighsInf);
                        }
                        if Some(key) == objective {
                            *col_cost.last_mut().unwrap() = value;
                        } else if value == 0.0 {
                            return failure_in_section(log_options, section);
                        } else if let Some(&row) = rows.get(&key) {
                            if row_type[row] != b'N' || keep_n_rows != kKeepNRowsDeleteEntries {
                                a_index.push(row as HighsInt);
                                a_value.push(value);
                            }
                        } else {
                            *warning_issued = true;
                        }
                    }
                    "RHS" => {
                        if Some(key) == objective {
                            *obj_offset = -value;
                        } else if let Some(&row) = rows.get(&key) {
                            rhs[row] = value;
                        } else {
                            *warning_issued = true;
                        }
                    }
                    "RANGES" => {
                        if let Some(&row) = rows.get(&key) {
                            let upper = row_type[row] == b'L' || (row_type[row] == b'E' && value < 0.0);
                            ranges[row] = Some(if upper {
                                (rhs[row] - value.abs(), rhs[row])
                            } else {
                                (rhs[row], rhs[row] + value.abs())
                            });
                            row_type[row] = b'X';
                        } else {
                            *warning_issued = true;
                        }
                    }
                    "BOUNDS" => {
                        let Some(&col) = cols.get(&key) else {
                            *warning_issued = true;
                            continue;
                        };
                        match flag {
                            b'O' => col_lower[col] = value,
                            b'I' => col_lower[col] = -kHighsInf,
                            b'L' => col_upper[col] = kHighsInf,
                            b'X' => {
                                col_lower[col] = value;
                                col_upper[col] = value;
                            }
                            b'R' => {
                                col_lower[col] = -kHighsInf;
                                col_upper[col] = kHighsInf;
                            }
                            b'P' => {
                                col_upper[col] = value;
                                if col_lower[col] == 0.0 && value < 0.0 {
                                    col_lower[col] = -kHighsInf;
                                }
                            }
                            _ => {}
                        }
                    }
                    "QUADOBJ/QSECTION" => {
                        let (Some(&col), Some(&row)) = (cols.get(&name), cols.get(&key)) else {
                            return failure_in_section(log_options, section);
                        };
                        if previous_col != Some(col) {
                            if previous_col.is_some_and(|prev| col < prev || !diagonal) {
                                return failure_in_section(log_options, section);
                            }
                            q_start.resize(col + 1, q_index.len() as HighsInt);
                            previous_col = Some(col);
                            diagonal = false;
                        }
                        if row < col {
                            return failure_in_section(log_options, section);
                        }
                        if row == col {
                            diagonal = true;
                        }
                        if value != 0.0 {
                            q_index.push(row as HighsInt);
                            q_value.push(value);
                        }
                    }
                    _ => return failure_in_section(log_options, section),
                }
            }
        }
        if endata {
            break;
        }
    }
    a_start.push(a_index.len() as HighsInt);
    for (i, &kind) in row_type.iter().enumerate() {
        let (lo, up) = ranges[i].unwrap_or_else(|| match kind {
            b'L' => (-kHighsInf, rhs[i]),
            b'G' => (rhs[i], kHighsInf),
            b'E' => (rhs[i], rhs[i]),
            b'N' => (-kHighsInf, kHighsInf),
            _ => (0.0, 0.0),
        });
        row_lower.push(lo);
        row_upper.push(up);
    }
    if *q_dim > 0 {
        q_start.resize(*q_dim as usize + 1, q_index.len() as HighsInt);
    }
    let mut has_integer = false;
    for (i, &kind) in integer_column.iter().enumerate() {
        if kind == HighsVarType::kInteger {
            has_integer = true;
            if col_upper[i] >= kHighsInf {
                col_upper[i] = 1.0;
            }
        }
    }
    if !has_integer {
        integer_column.clear();
    }
    if !endata {
        return failure_in_section(log_options, section);
    }
    FilereaderRetcode::kOk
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
    use HighsVarType::*;
    use std::io::{BufWriter, Write};
    highs_log_dev(
        log_options,
        HighsLogType::kInfo,
        &format!("writeMPS: Trying to open file {filename}\n"),
    );
    let Ok(file) = std::fs::File::create(filename) else {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("Cannot open file {filename}\n"),
        );
        return HighsStatus::kError;
    };
    let mut file = BufWriter::new(file);
    let longest = max_name_length(col_names).max(max_name_length(row_names));
    if !use_free_format && longest > 8 {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("Cannot write fixed MPS with names of length (up to) {longest}\n"),
        );
        return HighsStatus::kError;
    }
    let (m, n) = (num_row as usize, num_col as usize);
    let mut types = vec!['N'; m];
    let mut rhs = vec![0.0; m];
    let mut ranges = vec![0.0; m];
    for row in 0..m {
        let (lo, up) = (row_lower[row], row_upper[row]);
        if lo == up {
            types[row] = 'E';
            rhs[row] = lo;
        } else if up < kHighsInf {
            types[row] = 'L';
            rhs[row] = up;
            if lo > -kHighsInf {
                ranges[row] = up - lo;
            }
        } else if lo > -kHighsInf {
            types[row] = 'G';
            rhs[row] = lo;
        }
    }
    let kind = |i| integrality.get(i).copied().unwrap_or(kContinuous);
    let bounds = (0..n).any(|i| {
        col_lower[i] != 0.0 || col_upper[i] < kHighsInf || matches!(kind(i), kInteger | kSemiContinuous | kSemiInteger)
    });
    let mut zero = 0;
    let mut bounded_zero = 0;
    let number = |x| c_format_g(x, 17);
    let mut write = || -> std::io::Result<()> {
        writeln!(file, "NAME        {model_name}")?;
        if sense == ObjSense::kMaximize {
            writeln!(file, "OBJSENSE\n  MAX")?;
        }
        writeln!(file, "ROWS\n N  {objective_name:<8}")?;
        for row in 0..m {
            writeln!(file, " {}  {:<8}", types[row], row_names[row])?;
        }
        writeln!(file, "COLUMNS")?;
        let mut integer = false;
        let mut marker = 0;
        for i in 0..n {
            let name = &col_names[i];
            if (kind(i) == kInteger) != integer {
                integer = !integer;
                let tag = if integer { "INTORG" } else { "INTEND" };
                writeln!(file, "    MARK{marker:04}  'MARKER'                 '{tag}'")?;
                marker += 1;
            }
            if col_cost[i] == 0.0
                && a_start[i] == a_start[i + 1]
                && (q_dim == 0 || q_value.get(q_start[i] as usize).copied().unwrap_or(0.0) == 0.0)
            {
                zero += 1;
                if col_upper[i] < kHighsInf || col_lower[i] != 0.0 {
                    bounded_zero += 1;
                }
                writeln!(file, "    {name:<8}  {objective_name:<8}  0")?;
                continue;
            }
            if col_cost[i] != 0.0 {
                writeln!(file, "    {name:<8}  {objective_name:<8}  {}", number(col_cost[i]))?;
            }
            for j in a_start[i] as usize..a_start[i + 1] as usize {
                writeln!(
                    file,
                    "    {name:<8}  {:<8}  {}",
                    row_names[a_index[j] as usize],
                    number(a_value[j])
                )?;
            }
        }
        if integer {
            writeln!(file, "    MARK{marker:04}  'MARKER'                 'INTEND'")?;
        }
        writeln!(file, "RHS")?;
        if offset != 0.0 {
            writeln!(file, "    RHS_V     {objective_name:<8}  {}", number(-offset))?;
        }
        for i in 0..m {
            if rhs[i] != 0.0 {
                writeln!(file, "    RHS_V     {:<8}  {}", row_names[i], number(rhs[i]))?;
            }
        }
        if ranges.iter().any(|&v| v != 0.0) {
            writeln!(file, "RANGES")?;
            for i in 0..m {
                if ranges[i] != 0.0 {
                    writeln!(file, "    RANGE     {:<8}  {}", row_names[i], number(ranges[i]))?;
                }
            }
        }
        if bounds {
            writeln!(file, "BOUNDS")?;
            for i in 0..n {
                let name = &col_names[i];
                let (lo, up) = (col_lower[i], col_upper[i]);
                let semi = matches!(kind(i), kSemiInteger | kSemiContinuous);
                if lo == up && !semi {
                    writeln!(file, " FX BOUND     {name:<8}  {}", number(lo))?;
                    continue;
                }
                if lo <= -kHighsInf && up >= kHighsInf && !semi {
                    writeln!(file, " FR BOUND     {name:<8}")?;
                    continue;
                }
                if matches!(kind(i), kInteger | kSemiInteger) {
                    for (side, value) in [("Lower", lo), ("Upper", up)] {
                        if value.is_finite() && value != (value as HighsInt) as f64 {
                            highs_log_user(
                                log_options,
                                HighsLogType::kWarning,
                                &format!(
                                    "{side} bound for integer or semi-integer column \"{name}\" is {}: not integer\n",
                                    c_format_g(value, 6)
                                ),
                            );
                        }
                    }
                }
                if semi {
                    let mut bound = |side: &str, code: &str, value: f64, substitute: f64| {
                        let v = if value.is_infinite() {
                            highs_log_user(
                                log_options,
                                HighsLogType::kWarning,
                                &format!(
                                    "{side} bound for semi-variable \"{name}\" is {value} but writing {}\n",
                                    c_format_g(substitute, 6)
                                ),
                            );
                            substitute
                        } else {
                            value
                        };
                        writeln!(file, " {code} BOUND     {name:<8}  {}", number(v))
                    };
                    bound("Lower", "LO", lo, -1e30)?;
                    bound("Upper", if kind(i) == kSemiInteger { "SI" } else { "SC" }, up, 1e30)?;
                } else if kind(i) == kInteger && lo == 0.0 && up == 1.0 {
                    writeln!(file, " BV BOUND     {name:<8}")?;
                } else {
                    let integer = kind(i) == kInteger;
                    if lo <= -kHighsInf {
                        writeln!(file, " MI BOUND     {name:<8}")?;
                    } else if lo != 0.0 || (integer && up >= kHighsInf) {
                        writeln!(
                            file,
                            " {} BOUND     {name:<8}  {}",
                            if integer { "LI" } else { "LO" },
                            number(lo)
                        )?;
                    }
                    if up < kHighsInf {
                        writeln!(
                            file,
                            " {} BOUND     {name:<8}  {}",
                            if integer { "UI" } else { "UP" },
                            number(up)
                        )?;
                    }
                }
            }
        }
        if q_dim > 0 {
            writeln!(file, "QUADOBJ")?;
            for i in 0..q_dim as usize {
                for j in q_start[i] as usize..q_start[i + 1] as usize {
                    if q_value[j] != 0.0 {
                        writeln!(
                            file,
                            "    {:<8}  {:<8}  {}",
                            col_names[i],
                            col_names[q_index[j] as usize],
                            number(q_value[j])
                        )?;
                    }
                }
            }
        }
        writeln!(file, "ENDATA")?;
        file.flush()
    };
    if let Err(err) = write() {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("Cannot write file {filename}: {err}\n"),
        );
        return HighsStatus::kError;
    }
    if zero != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "Model has {zero} zero columns with no costs: {bounded_zero} have finite upper bounds or nonzero lower bounds and are written in MPS file\n"
            ),
        );
    }
    HighsStatus::kOk
}

pub fn failure_in_section(log_options: &HighsLogOptions, section: &str) -> FilereaderRetcode {
    highs_log_user(
        log_options,
        HighsLogType::kError,
        &format!("Anomalous exit when parsing {section} section of fixed format MPS file\n"),
    );
    FilereaderRetcode::kParserError
}

pub fn write_model_as_mps(options: &HighsOptions, filename: &str, model: &HighsModel, free: bool) -> HighsStatus {
    let lp = &model.lp_;
    if !lp.ok_names() {
        return HighsStatus::kError;
    }
    let q = &model.hessian_;
    let longest = max_name_length(&lp.col_names_).max(max_name_length(&lp.row_names_));
    let warning = !free && longest > 8;
    if warning {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            &format!("Maximum name length is {longest} so using free format rather than fixed format\n"),
        );
    }
    let objective = find_model_objective_name(lp, Some(q));
    let a = &lp.a_matrix_;
    let status = write_mps(
        &options.log_options,
        filename,
        &lp.model_name_,
        lp.num_row_,
        lp.num_col_,
        q.dim_,
        lp.sense_,
        lp.offset_,
        &lp.col_cost_,
        &lp.col_lower_,
        &lp.col_upper_,
        &lp.row_lower_,
        &lp.row_upper_,
        &a.start_,
        &a.index_,
        &a.value_,
        &q.start_,
        &q.index_,
        &q.value_,
        &lp.integrality_,
        &objective,
        &lp.col_names_,
        &lp.row_names_,
        free || warning,
    );
    if status == HighsStatus::kOk && warning {
        HighsStatus::kWarning
    } else {
        status
    }
}
