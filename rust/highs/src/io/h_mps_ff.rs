//! Port of `highs/io/HMpsFF.cpp`, `highs/io/HMpsFF.h`: the free format MPS reader.

use std::collections::HashMap;
use std::io::Read;

use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::{
    kHighsInf, HessianFormat, HighsLogType, HighsVarType, MatrixFormat, ObjSense,
};
use crate::lp_data::highs_model_utils::find_model_objective_name;
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::{
    atof, kDoubleStatusIllegal, kDoubleStatusNan, word_is_finite_double,
};
use crate::util::stringutil::{
    first_word, first_word_end, is_empty, is_empty_char, is_end, kDefaultNonChars, toupper, trim,
};

/// `Triplet`
pub type Triplet = (HighsInt, HighsInt, f64);

pub const mps_comment_chars: &str = "*$";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeFormatParserReturnCode {
    kSuccess,
    kParserError,
    kFileNotFound,
    kFixedFormat,
    kTimeout,
}

const kNoClockCalls: bool = false;

/// `getWallTime()`: seconds of the steady clock
pub fn get_wall_time() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static BASE: OnceLock<Instant> = OnceLock::new();
    if kNoClockCalls {
        return 0.0;
    }
    let base = *BASE.get_or_init(Instant::now);
    Instant::now().duration_since(base).as_secs_f64()
}

/// The lines of a file as `std::getline` gives them: split at '\n', with
/// no empty line after a final '\n'.
pub struct MpsLines {
    lines: std::vec::IntoIter<String>,
}

impl MpsLines {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut lines: Vec<String> =
            bytes.split(|&c| c == b'\n').map(|l| String::from_utf8_lossy(l).into_owned()).collect();
        if lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }
        MpsLines { lines: lines.into_iter() }
    }
    pub fn getline(&mut self) -> Option<String> {
        self.lines.next()
    }
}

/// `std::string::substr(pos, n)` on bytes
fn substr(s: &str, pos: usize, n: usize) -> String {
    let b = s.as_bytes();
    let pos = pos.min(b.len());
    let end = pos.saturating_add(n).min(b.len());
    String::from_utf8_lossy(&b[pos..end]).into_owned()
}

fn substr_from(s: &str, pos: usize) -> String {
    substr(s, pos, usize::MAX)
}

fn trimmed(mut s: String) -> String {
    trim(&mut s, kDefaultNonChars);
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parsekey {
    kName,
    kObjsense,
    kMax,
    kMin,
    kRows,
    kCols,
    kRhs,
    kBounds,
    kRanges,
    kQsection,
    kQmatrix,
    kQuadobj,
    kQcmatrix,
    kCsection,
    kDelayedrows,
    kModelcuts,
    kUsercuts,
    kIndicators,
    kSets,
    kSos,
    kGencons,
    kPwlobj,
    kPwlnam,
    kPwlcon,
    kNone,
    kEnd,
    kFail,
    kComment,
    kFixedFormat,
    kTimeout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundtype {
    kLe,
    kEq,
    kGe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConeType {
    kZero,
    kQuad,
    kRQuad,
    kPExp,
    kPPow,
    kDExp,
    kDPow,
}

/// Which list of quadratic entries `parseQuadMatrix` fills
#[derive(Clone, Copy)]
enum QTarget {
    Objective,
    Row(usize),
}

pub struct HMpsFF {
    pub time_limit_: f64,
    pub warning_issued_: bool,

    log_options_: HighsLogOptions,
    start_time: f64,

    num_row: HighsInt,
    num_col: HighsInt,
    num_nz: HighsInt,
    mps_name: String,

    obj_sense: ObjSense,
    obj_offset: f64,

    a_start: Vec<HighsInt>,
    a_index: Vec<HighsInt>,
    a_value: Vec<f64>,
    col_cost: Vec<f64>,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,

    row_names: Vec<String>,
    col_names: Vec<String>,

    col_integrality: Vec<HighsVarType>,

    q_dim: HighsInt,
    q_start: Vec<HighsInt>,
    q_index: Vec<HighsInt>,
    q_value: Vec<f64>,

    col_binary: Vec<bool>,

    cost_row_location: HighsInt,
    has_duplicate_row_name_: bool,
    has_duplicate_col_name_: bool,
    duplicate_row_name_: String,
    duplicate_row_name_index0_: HighsInt,
    duplicate_row_name_index1_: HighsInt,
    duplicate_col_name_: String,
    duplicate_col_name_index0_: HighsInt,
    duplicate_col_name_index1_: HighsInt,

    has_obj_entry_: bool,
    has_row_entry_: Vec<bool>,

    kintegerVarsInColumnsAreBinary: bool,

    objective_name: String,
    row_type: Vec<Boundtype>,
    integer_column: Vec<HighsInt>,
    entries: Vec<Triplet>,
    q_format: HessianFormat,
    q_entries: Vec<Triplet>,
    qrows_entries: Vec<Vec<Triplet>>,
    coeffobj: Vec<(HighsInt, f64)>,

    sos_name: Vec<String>,
    sos_type: Vec<i16>,
    sos_entries: Vec<Vec<(HighsInt, f64)>>,

    cone_name: Vec<String>,
    cone_type: Vec<ConeType>,
    cone_param: Vec<f64>,
    cone_entries: Vec<Vec<HighsInt>>,

    rowname2idx: HashMap<String, HighsInt>,
    colname2idx: HashMap<String, HighsInt>,

    section_args: String,
}

impl HMpsFF {
    pub fn new(log_options: &HighsLogOptions) -> Self {
        HMpsFF {
            time_limit_: kHighsInf,
            warning_issued_: false,
            log_options_: log_options.clone(),
            start_time: 0.0,
            num_row: 0,
            num_col: 0,
            num_nz: 0,
            mps_name: String::new(),
            obj_sense: ObjSense::kMinimize,
            obj_offset: 0.0,
            a_start: Vec::new(),
            a_index: Vec::new(),
            a_value: Vec::new(),
            col_cost: Vec::new(),
            col_lower: Vec::new(),
            col_upper: Vec::new(),
            row_lower: Vec::new(),
            row_upper: Vec::new(),
            row_names: Vec::new(),
            col_names: Vec::new(),
            col_integrality: Vec::new(),
            q_dim: 0,
            q_start: Vec::new(),
            q_index: Vec::new(),
            q_value: Vec::new(),
            col_binary: Vec::new(),
            cost_row_location: 0,
            has_duplicate_row_name_: false,
            has_duplicate_col_name_: false,
            duplicate_row_name_: String::new(),
            duplicate_row_name_index0_: 0,
            duplicate_row_name_index1_: 0,
            duplicate_col_name_: String::new(),
            duplicate_col_name_index0_: 0,
            duplicate_col_name_index1_: 0,
            has_obj_entry_: false,
            has_row_entry_: Vec::new(),
            kintegerVarsInColumnsAreBinary: true,
            objective_name: String::new(),
            row_type: Vec::new(),
            integer_column: Vec::new(),
            entries: Vec::new(),
            q_format: HessianFormat::kTriangular,
            q_entries: Vec::new(),
            qrows_entries: Vec::new(),
            coeffobj: Vec::new(),
            sos_name: Vec::new(),
            sos_type: Vec::new(),
            sos_entries: Vec::new(),
            cone_name: Vec::new(),
            cone_type: Vec::new(),
            cone_param: Vec::new(),
            cone_entries: Vec::new(),
            rowname2idx: HashMap::new(),
            colname2idx: HashMap::new(),
            section_args: String::new(),
        }
    }

    fn log_user(&self, type_: HighsLogType, message: &str) {
        highs_log_user(&self.log_options_, type_, message);
    }

    fn log_dev(&self, type_: HighsLogType, message: &str) {
        highs_log_dev(&self.log_options_, type_, message);
    }

    pub fn load_problem(&mut self, filename: &str, model: &mut HighsModel) -> FreeFormatParserReturnCode {
        self.warning_issued_ = false;
        let result = self.parse(filename);
        if result != FreeFormatParserReturnCode::kSuccess {
            return result;
        }

        if !self.qrows_entries.is_empty() {
            self.log_user(HighsLogType::kError, "Quadratic rows not supported by HiGHS\n");
            return FreeFormatParserReturnCode::kParserError;
        }
        if !self.sos_entries.is_empty() {
            self.log_user(HighsLogType::kError, "SOS not supported by HiGHS\n");
            return FreeFormatParserReturnCode::kParserError;
        }
        if !self.cone_entries.is_empty() {
            self.log_user(HighsLogType::kError, "Cones not supported by HiGHS\n");
            return FreeFormatParserReturnCode::kParserError;
        }
        // Duplicate row and column names in MPS files occur if the same
        // name appears twice in the ROWS or COLUMNS section. If names
        // are duplicated then they cannot be used
        if self.has_duplicate_row_name_ {
            self.warning_issued_ = true;
            self.log_user(
                HighsLogType::kWarning,
                &format!(
                    "Linear constraints {} and {} have the same name \"{}\"\n",
                    self.duplicate_row_name_index0_, self.duplicate_row_name_index1_, self.duplicate_row_name_
                ),
            );
            self.row_names.clear();
        }
        if self.has_duplicate_col_name_ {
            self.warning_issued_ = true;
            self.log_user(
                HighsLogType::kWarning,
                &format!(
                    "Variables {} and {} have the same name \"{}\"\n",
                    self.duplicate_col_name_index0_, self.duplicate_col_name_index1_, self.duplicate_col_name_
                ),
            );
            self.col_names.clear();
        }
        self.col_cost = vec![0.0; self.num_col as usize];
        for &(i, v) in &self.coeffobj {
            self.col_cost[i as usize] = v;
        }
        let status = self.fill_matrix();
        if status != 0 {
            return FreeFormatParserReturnCode::kParserError;
        }
        let status = self.fill_hessian();
        if status != 0 {
            return FreeFormatParserReturnCode::kParserError;
        }

        let lp = &mut model.lp_;
        lp.num_row_ = self.num_row;
        lp.num_col_ = self.num_col;

        lp.sense_ = self.obj_sense;
        lp.offset_ = self.obj_offset;

        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = std::mem::take(&mut self.a_start);
        lp.a_matrix_.index_ = std::mem::take(&mut self.a_index);
        lp.a_matrix_.value_ = std::mem::take(&mut self.a_value);
        // a_matrix_.start_ is the only vector that is always non-empty
        if lp.a_matrix_.start_.is_empty() {
            lp.a_matrix_.clear();
        }
        lp.col_cost_ = std::mem::take(&mut self.col_cost);
        lp.col_lower_ = std::mem::take(&mut self.col_lower);
        lp.col_upper_ = std::mem::take(&mut self.col_upper);
        lp.row_lower_ = std::mem::take(&mut self.row_lower);
        lp.row_upper_ = std::mem::take(&mut self.row_upper);

        lp.objective_name_ = self.objective_name.clone();
        lp.row_names_ = std::mem::take(&mut self.row_names);
        lp.col_names_ = std::mem::take(&mut self.col_names);

        // Only set up lp.integrality_ if non-continuous
        let is_mip = self.col_integrality.iter().any(|&t| t != HighsVarType::kContinuous);
        if is_mip {
            lp.integrality_ = std::mem::take(&mut self.col_integrality);
        }

        // Set the Hessian
        let hessian = &mut model.hessian_;
        hessian.dim_ = self.q_dim;
        hessian.format_ = self.q_format;
        hessian.start_ = std::mem::take(&mut self.q_start);
        hessian.index_ = std::mem::take(&mut self.q_index);
        hessian.value_ = std::mem::take(&mut self.q_value);
        // hessian.start_ is the only vector that is always non-empty
        if hessian.start_.is_empty() {
            hessian.clear();
        }

        // Set the objective name, creating one if necessary
        model.lp_.objective_name_ = find_model_objective_name(&model.lp_, Some(&model.hessian_));
        model.lp_.cost_row_location_ = self.cost_row_location;

        FreeFormatParserReturnCode::kSuccess
    }

    fn fill_matrix(&mut self) -> HighsInt {
        let num_entries = self.entries.len();
        if num_entries != self.num_nz as usize {
            return 1;
        }
        let num_nz = self.num_nz as usize;
        let num_col = self.num_col;

        self.a_value.resize(num_nz, 0.0);
        self.a_index.resize(num_nz, 0);
        self.a_start = vec![0; num_col as usize + 1];
        // Nothing to do if there are no entries in the matrix
        if num_entries == 0 {
            return 0;
        }

        let mut new_col_index = self.entries[0].0;

        for k in 0..num_nz {
            self.a_value[k] = self.entries[k].2;
            self.a_index[k] = self.entries[k].1;

            if self.entries[k].0 != new_col_index {
                let n_empty_cols = self.entries[k].0 - new_col_index;
                new_col_index = self.entries[k].0;
                if new_col_index >= num_col {
                    return 1;
                }

                self.a_start[new_col_index as usize] = k as HighsInt;
                for i in 1..n_empty_cols {
                    self.a_start[(new_col_index - i) as usize] = k as HighsInt;
                }
            }
        }

        for col in (new_col_index + 1)..=num_col {
            self.a_start[col as usize] = num_nz as HighsInt;
        }

        for i in 0..num_col as usize {
            if self.a_start[i] > self.a_start[i + 1] {
                self.log_user(HighsLogType::kError, "Non-monotonic starts in MPS file reader\n");
                return 1;
            }
        }

        0
    }

    fn fill_hessian(&mut self) -> HighsInt {
        let num_entries = self.q_entries.len();
        if num_entries == 0 {
            self.q_dim = 0;
            return 0;
        } else {
            self.q_dim = self.num_col;
        }

        let q_dim = self.q_dim as usize;
        self.q_start.resize(q_dim + 1, 0);
        self.q_index.resize(num_entries, 0);
        self.q_value.resize(num_entries, 0.0);

        // Use q_length to determine the number of entries in each column
        let mut q_length: Vec<HighsInt> = vec![0; q_dim];
        for i_el in 0..num_entries {
            let i_col = self.q_entries[i_el].1;
            q_length[i_col as usize] += 1;
        }
        self.q_start[0] = 0;
        for i_col in 0..self.num_col as usize {
            self.q_start[i_col + 1] = self.q_start[i_col] + q_length[i_col];
            q_length[i_col] = self.q_start[i_col];
        }

        for i_el in 0..num_entries {
            let (i_row, i_col, value) = self.q_entries[i_el];
            let p = q_length[i_col as usize] as usize;
            self.q_index[p] = i_row;
            self.q_value[p] = value;
            q_length[i_col as usize] += 1;
        }
        self.q_format = HessianFormat::kSquare;
        0
    }

    fn timeout(&self) -> bool {
        self.time_limit_ > 0.0 && get_wall_time() - self.start_time > self.time_limit_
    }

    fn get_mps_line(&self, file: &mut MpsLines, strline: &mut String, skip: &mut bool) -> bool {
        const remove_trailing_comments: bool = false;
        *skip = false;
        match file.getline() {
            None => return false,
            Some(l) => *strline = l,
        }
        if is_empty(strline, kDefaultNonChars) || strline.as_bytes()[0] == b'*' {
            *skip = true;
        } else {
            if remove_trailing_comments {
                if let Some(p) = strline.find(|c| mps_comment_chars.contains(c)) {
                    strline.truncate(p);
                    *skip = is_empty(strline, kDefaultNonChars);
                    if *skip {
                        return true;
                    }
                }
            }
            trim(strline, kDefaultNonChars);
            *skip = is_empty(strline, kDefaultNonChars);
        }
        true
    }

    fn parse(&mut self, filename: &str) -> FreeFormatParserReturnCode {
        let mut keyword = Parsekey::kNone;

        self.log_dev(HighsLogType::kInfo, &format!("readMPS: Trying to open file {}\n", filename));
        match crate::io::filereader::open_input(filename) {
            Ok(mut input) => {
                let mut bytes = Vec::new();
                if input.read_to_end(&mut bytes).is_err() {
                    return FreeFormatParserReturnCode::kParserError;
                }
                let mut f = MpsLines::from_bytes(&bytes);
                self.start_time = get_wall_time();
                self.num_row = 0;
                self.num_col = 0;
                self.num_nz = 0;
                self.cost_row_location = -1;
                self.has_duplicate_row_name_ = false;
                self.has_duplicate_col_name_ = false;
                // parsing loop
                while keyword != Parsekey::kFail && keyword != Parsekey::kEnd && keyword != Parsekey::kTimeout {
                    if self.cannot_parse_section(keyword) {
                        return FreeFormatParserReturnCode::kParserError;
                    }
                    keyword = match keyword {
                        Parsekey::kObjsense => self.parse_objsense(&mut f),
                        Parsekey::kRows => self.parse_rows(&mut f),
                        Parsekey::kCols => self.parse_cols(&mut f),
                        Parsekey::kRhs => self.parse_rhs(&mut f),
                        Parsekey::kBounds => self.parse_bounds(&mut f),
                        Parsekey::kRanges => self.parse_ranges(&mut f),
                        Parsekey::kQmatrix | Parsekey::kQuadobj => self.parse_hessian(&mut f, keyword),
                        Parsekey::kQsection | Parsekey::kQcmatrix => self.parse_quad_rows(&mut f, keyword),
                        Parsekey::kCsection => self.parse_cones(&mut f),
                        Parsekey::kSets | Parsekey::kSos => self.parse_sos(&mut f, keyword),
                        Parsekey::kFail => return FreeFormatParserReturnCode::kParserError,
                        Parsekey::kFixedFormat => return FreeFormatParserReturnCode::kFixedFormat,
                        _ => self.parse_default(&mut f),
                    };
                }

                // Assign bounds to columns that remain binary by default
                for colidx in 0..self.num_col as usize {
                    if self.col_binary[colidx] {
                        self.col_lower[colidx] = 0.0;
                        self.col_upper[colidx] = 1.0;
                    }
                }

                if keyword == Parsekey::kFail {
                    return FreeFormatParserReturnCode::kParserError;
                }
            }
            Err(_) => {
                self.log_dev(HighsLogType::kInfo, "readMPS: Not opened file OK\n");
                return FreeFormatParserReturnCode::kFileNotFound;
            }
        }

        if keyword == Parsekey::kTimeout {
            return FreeFormatParserReturnCode::kTimeout;
        }

        debug_assert!(self.col_lower.len() == self.num_col as usize);
        debug_assert!(self.row_lower.len() == self.num_row as usize);
        FreeFormatParserReturnCode::kSuccess
    }

    fn cannot_parse_section(&self, keyword: Parsekey) -> bool {
        let section = match keyword {
            Parsekey::kDelayedrows => "DELAYEDROWS",
            Parsekey::kModelcuts => "MODELCUTS",
            Parsekey::kUsercuts => "USERCUTS",
            Parsekey::kIndicators => "INDICATORS",
            Parsekey::kGencons => "GENCONS",
            Parsekey::kPwlobj => "PWLOBJ",
            Parsekey::kPwlnam => "PWLNAM",
            Parsekey::kPwlcon => "PWLCON",
            _ => return false,
        };
        self.log_user(HighsLogType::kError, &format!("MPS file reader cannot parse {} section\n", section));
        true
    }

    fn failure_in_section(&self, section: &str) -> Parsekey {
        self.log_user(
            HighsLogType::kError,
            &format!("Anomalous exit when parsing {} section of MPS file\n", section),
        );
        Parsekey::kFail
    }

    fn check_first_word(&mut self, strline: &str, start: &mut usize, end: &mut usize, word: &mut String) -> Parsekey {
        let b = strline.as_bytes();
        *start = b.iter().position(|&c| c != b' ').unwrap_or(b.len());
        if *start + 1 == b.len() || is_empty_char(b[*start + 1], kDefaultNonChars) {
            *end = *start + 1;
            *word = substr(strline, *start, 1);
            return Parsekey::kNone;
        }

        *end = first_word_end(strline, *start + 1);

        *word = substr(strline, *start, *end - *start);

        // Copy word to a temporary string so that it can be converted to upper case
        let mut upper_word = word.clone();
        toupper(&mut upper_word);

        // set rest of line as section argument for some sections
        if upper_word == "QCMATRIX" || upper_word == "QSECTION" || upper_word == "CSECTION" {
            self.section_args = substr_from(strline, *end);
        }

        let key = if upper_word == "NAME" {
            Parsekey::kName
        } else if upper_word == "OBJSENSE" {
            Parsekey::kObjsense
        } else if upper_word.as_bytes().starts_with(b"MAX") {
            Parsekey::kMax
        } else if upper_word.as_bytes().starts_with(b"MIN") {
            Parsekey::kMin
        } else if upper_word == "ROWS" {
            Parsekey::kRows
        } else if upper_word == "COLUMNS" {
            Parsekey::kCols
        } else if upper_word == "RHS" {
            Parsekey::kRhs
        } else if upper_word == "BOUNDS" {
            Parsekey::kBounds
        } else if upper_word == "RANGES" {
            Parsekey::kRanges
        } else if upper_word == "QSECTION" {
            Parsekey::kQsection
        } else if upper_word == "QMATRIX" {
            Parsekey::kQmatrix
        } else if upper_word == "QUADOBJ" {
            Parsekey::kQuadobj
        } else if upper_word == "QCMATRIX" {
            Parsekey::kQcmatrix
        } else if upper_word == "CSECTION" {
            Parsekey::kCsection
        } else if upper_word == "DELAYEDROWS" {
            Parsekey::kDelayedrows
        } else if upper_word == "MODELCUTS" {
            Parsekey::kModelcuts
        } else if upper_word == "USERCUTS" {
            Parsekey::kUsercuts
        } else if upper_word == "INDICATORS" {
            Parsekey::kIndicators
        } else if upper_word == "SETS" {
            Parsekey::kSets
        } else if upper_word == "SOS" {
            Parsekey::kSos
        } else if upper_word == "GENCONS" {
            Parsekey::kGencons
        } else if upper_word == "PWLOBJ" {
            Parsekey::kPwlobj
        } else if upper_word == "PWLNAM" {
            Parsekey::kPwlnam
        } else if upper_word == "PWLCON" {
            Parsekey::kPwlcon
        } else if upper_word == "ENDATA" {
            Parsekey::kEnd
        } else {
            return Parsekey::kNone;
        };

        // Some sections can have more on the line than the keyword
        if key == Parsekey::kName
            || key == Parsekey::kObjsense
            || key == Parsekey::kQcmatrix
            || key == Parsekey::kQsection
            || key == Parsekey::kCsection
        {
            return key;
        }

        // Other sections must have just the keyword on the line
        if is_end(strline, *end, kDefaultNonChars) {
            return key;
        }

        Parsekey::kNone
    }

    fn get_col_idx(&mut self, colname: &str, add_if_new: bool) -> HighsInt {
        // look up column name
        if let Some(&idx) = self.colname2idx.get(colname) {
            return idx;
        }
        if !add_if_new {
            return -1;
        }
        // add new continuous column with default bounds
        self.colname2idx.insert(colname.to_string(), self.num_col);
        self.num_col += 1;
        self.col_names.push(colname.to_string());
        self.col_integrality.push(HighsVarType::kContinuous);
        self.col_binary.push(false);
        self.col_lower.push(0.0);
        self.col_upper.push(kHighsInf);
        self.num_col - 1
    }

    fn parse_default(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut strline = String::new();
        let mut word = String::new();
        let mut skip = false;
        if self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                return Parsekey::kComment;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let (mut s, mut e) = (0, 0);
            let key = self.check_first_word(&strline, &mut s, &mut e, &mut word);
            if key == Parsekey::kName {
                // Save name of the MPS file
                if e < strline.len() {
                    self.mps_name = first_word(&strline, e);
                }
                self.log_dev(HighsLogType::kInfo, "readMPS: Read NAME    OK\n");
                return Parsekey::kNone;
            }

            if key == Parsekey::kObjsense {
                // Look for Gurobi-style definition of MAX/MIN on OBJSENSE line
                if e < strline.len() {
                    let mut sense = first_word(&strline, e);
                    toupper(&mut sense);
                    if sense == "MAX" {
                        self.obj_sense = ObjSense::kMaximize;
                    } else if sense == "MIN" {
                        self.obj_sense = ObjSense::kMinimize;
                    }
                }
            }
            return key;
        }
        self.failure_in_section("NAME/OBJSENSE")
    }

    fn parse_objsense(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut strline = String::new();
        let mut word = String::new();
        let mut skip = false;

        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let (mut start, mut end) = (0, 0);
            let key = self.check_first_word(&strline, &mut start, &mut end, &mut word);

            // Interpret key being MAX or MIN
            if key == Parsekey::kMax {
                self.obj_sense = ObjSense::kMaximize;
                continue;
            }
            if key == Parsekey::kMin {
                self.obj_sense = ObjSense::kMinimize;
                continue;
            }
            self.log_dev(HighsLogType::kInfo, "readMPS: Read OBJSENSE OK\n");
            // start of new section?
            if key != Parsekey::kNone {
                return key;
            }
        }
        self.failure_in_section("OBJSENSE")
    }

    fn parse_rows(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut strline = String::new();
        let mut word = String::new();
        let mut hasobj = false;
        // Assign a default name to the objective row.
        debug_assert!(self.num_row == 0);
        debug_assert!(self.row_lower.is_empty());
        debug_assert!(self.row_upper.is_empty());
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut isobj = false;
            let mut is_free_row = false;
            let (mut start, mut end) = (0, 0);
            let key = self.check_first_word(&strline, &mut start, &mut end, &mut word);

            // start of new section?
            if key != Parsekey::kNone {
                self.log_dev(HighsLogType::kInfo, "readMPS: Read ROWS    OK\n");
                if !hasobj {
                    self.log_user(HighsLogType::kInfo, "No objective row found\n");
                    self.rowname2idx.entry("artificial_empty_objective".to_string()).or_insert(-1);
                }
                return key;
            }

            let c = strline.as_bytes()[start];
            if c == b'G' {
                self.row_lower.push(0.0);
                self.row_upper.push(kHighsInf);
                self.row_type.push(Boundtype::kGe);
            } else if c == b'E' {
                self.row_lower.push(0.0);
                self.row_upper.push(0.0);
                self.row_type.push(Boundtype::kEq);
            } else if c == b'L' {
                self.row_lower.push(-kHighsInf);
                self.row_upper.push(0.0);
                self.row_type.push(Boundtype::kLe);
            } else if c == b'N' {
                if !hasobj {
                    isobj = true;
                    hasobj = true;
                    self.cost_row_location = self.num_row;
                } else {
                    is_free_row = true;
                }
            } else {
                let unidentified = trimmed(substr_from(&strline, start));
                self.log_user(
                    HighsLogType::kError,
                    &format!("Entry \"{}\" in ROWS section of MPS file is unidentified\n", unidentified),
                );
                return Parsekey::kFail;
            }

            let rowname = first_word(&strline, start + 1);
            let rowname_end = first_word_end(&strline, start + 1);

            // Detect if file is in fixed format.
            if !is_end(&strline, rowname_end, kDefaultNonChars) {
                let name = trimmed(substr_from(&strline, start + 1));
                if name.len() > 8 {
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "Line \"{}\" of ROWS section contains name \"{}\" with spaces that exceeds fixed format name length of 8\n",
                            strline, name
                        ),
                    );
                    return Parsekey::kFail;
                }
                self.log_user(
                    HighsLogType::kWarning,
                    &format!("Line \"{}\" of ROWS section interpreted as name \"{}\" with spaces\n", strline, name),
                );
                self.warning_issued_ = true;
                return Parsekey::kFixedFormat;
            }

            if is_free_row {
                // Free row: ignore it
                self.rowname2idx.entry(rowname).or_insert(-2);
                continue;
            }

            // Detect if file has duplicate row names
            let idx = if isobj {
                -1
            } else {
                self.num_row += 1;
                self.num_row - 1
            };
            let inserted = match self.rowname2idx.entry(rowname.clone()) {
                std::collections::hash_map::Entry::Occupied(_) => false,
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(idx);
                    true
                }
            };
            if !isobj {
                self.row_names.push(rowname.clone());
            } else {
                self.objective_name = rowname.clone();
            }

            if !inserted && !self.has_duplicate_row_name_ {
                self.has_duplicate_row_name_ = true;
                self.duplicate_row_name_ = rowname.clone();
                self.duplicate_row_name_index0_ = self.rowname2idx[&rowname];
                self.duplicate_row_name_index1_ = self.num_row - 1;
            }

            // Check for anything after the row name
            if !is_end(&strline, rowname_end, kDefaultNonChars) {
                self.log_user(
                    HighsLogType::kError,
                    &format!(
                        "Spurious data \"{}\" at the end of line \"{}\" in the ROWS section\n",
                        substr_from(&strline, rowname_end),
                        strline
                    ),
                );
                return Parsekey::kFail;
            }
        }

        // Update num_row in case there is free rows. They won't be added to the constraint matrix.
        self.num_row = self.row_lower.len() as HighsInt;

        self.failure_in_section("ROWS")
    }

    /// Push the entries of the column just finished. Shared by the two
    /// places `parseCols` does it.
    fn finish_column(
        &mut self,
        col_cost: &mut f64,
        col_value: &mut [f64],
        col_index: &[HighsInt],
        col_count: &mut HighsInt,
    ) {
        if *col_cost != 0.0 {
            self.coeffobj.push((self.num_col - 1, *col_cost));
            *col_cost = 0.0;
        }
        for i_el in 0..*col_count as usize {
            let i_row = col_index[i_el];
            debug_assert!(col_value[i_row as usize] != 0.0);
            self.entries.push((self.num_col - 1, i_row, col_value[i_row as usize]));
            col_value[i_row as usize] = 0.0;
        }
        *col_count = 0;
    }

    fn parse_cols(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut colname = String::new();
        let mut strline = String::new();
        let mut word = String::new();
        let mut start = 0usize;
        let mut end = 0usize;
        let mut integral_cols = false;
        debug_assert!(self.num_col == 0);
        let mut col_count: HighsInt = 0;
        let mut col_cost: f64 = 0.0;
        let mut col_value: Vec<f64> = vec![0.0; self.num_row as usize];
        let mut col_index: Vec<HighsInt> = vec![0; self.num_row as usize];

        let mut skip = false;
        let mut num_ignored_row_name: usize = 0;
        let mut report_ignored_row_name_frequency: usize = 1;
        let mut num_ignored_duplicate_cost_nz: usize = 0;
        let mut report_ignored_duplicate_cost_nz_frequency: usize = 1;
        let mut num_ignored_duplicate_matrix_nz: usize = 0;
        let mut report_ignored_duplicate_matrix_nz_frequency: usize = 1;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let key = self.check_first_word(&strline, &mut start, &mut end, &mut word);

            // start of new section?
            if key != Parsekey::kNone {
                if self.num_col != 0 {
                    self.finish_column(&mut col_cost, &mut col_value, &col_index, &mut col_count);
                }
                let unlogged_warning = num_ignored_row_name > 0
                    || num_ignored_duplicate_cost_nz > 0
                    || num_ignored_duplicate_matrix_nz > 0;
                if unlogged_warning {
                    self.log_user(
                        HighsLogType::kWarning,
                        &format!(
                            "COLUMNS section: ignored {} undefined rows {} duplicate cost values and {} duplicate matrix values\n",
                            num_ignored_row_name as i32,
                            num_ignored_duplicate_cost_nz as i32,
                            num_ignored_duplicate_matrix_nz as i32
                        ),
                    );
                }
                self.log_dev(HighsLogType::kInfo, "readMPS: Read COLUMNS OK\n");
                self.warning_issued_ = self.warning_issued_ || unlogged_warning;
                return key;
            }

            // check for integrality marker
            let mut marker = first_word(&strline, end);
            let mut end_marker = first_word_end(&strline, end);

            if marker == "'MARKER'" {
                marker = first_word(&strline, end_marker);

                if (integral_cols && marker != "'INTEND'") || (!integral_cols && marker != "'INTORG'") {
                    self.log_user(HighsLogType::kError, "Integrality marker error in COLUMNS section of MPS file\n");
                    return Parsekey::kFail;
                }
                integral_cols = !integral_cols;

                continue;
            }
            // Detect whether the file is in fixed format with spaces in
            // names, even if there are no known row names.
            if end_marker < 9 && !self.rowname2idx.contains_key(&marker) {
                let name = trimmed(substr(&strline, 0, 10));
                if name.len() > 8 {
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "Line \"{}\" of COLUMNS section contains name \"{}\" with spaces that exceeds fixed format name length of 8\n",
                            strline, name
                        ),
                    );
                    return Parsekey::kFail;
                } else {
                    self.log_user(
                        HighsLogType::kWarning,
                        &format!(
                            "Line \"{}\" of COLUMNS section interprets \"{}\" as row with spaces\n",
                            strline, name
                        ),
                    );
                    self.warning_issued_ = true;
                    return Parsekey::kFixedFormat;
                }
            }

            // new column?
            if word != colname {
                // Record the nonzeros of the previous column
                if self.num_col != 0 {
                    self.finish_column(&mut col_cost, &mut col_value, &col_index, &mut col_count);
                }
                debug_assert!(col_cost == 0.0);
                colname = word.clone();
                let idx = self.num_col;
                self.num_col += 1;
                let inserted = match self.colname2idx.entry(colname.clone()) {
                    std::collections::hash_map::Entry::Occupied(_) => false,
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(idx);
                        true
                    }
                };
                self.col_names.push(colname.clone());

                // Detect if file has duplicate col names
                if !inserted && !self.has_duplicate_col_name_ {
                    self.has_duplicate_col_name_ = true;
                    self.duplicate_col_name_ = colname.clone();
                    self.duplicate_col_name_index0_ = self.colname2idx[&colname];
                    self.duplicate_col_name_index1_ = self.num_col - 1;
                }

                self.col_integrality.push(if integral_cols {
                    HighsVarType::kInteger
                } else {
                    HighsVarType::kContinuous
                });
                // Mark the column as binary if it is integral
                self.col_binary.push(integral_cols && self.kintegerVarsInColumnsAreBinary);
                // Set up default bounds (lower and upper)
                self.col_lower.push(0.0);
                self.col_upper.push(kHighsInf);
            }

            debug_assert!(self.num_col > 0);

            // here marker is the row name and end marks its end
            word = first_word(&strline, end_marker);
            end = first_word_end(&strline, end_marker);

            if word.is_empty() {
                let m = trimmed(marker.clone());
                self.log_user(HighsLogType::kError, &format!("No coefficient given for column \"{}\"\n", m));
                return Parsekey::kFail;
            }

            for pair in 0..2 {
                if pair == 1 {
                    if is_end(&strline, end, kDefaultNonChars) {
                        break;
                    }
                    // parse second coefficient
                    marker = first_word(&strline, end);
                    if word.is_empty() {
                        let m = trimmed(marker.clone());
                        self.log_user(HighsLogType::kError, &format!("No coefficient given for column \"{}\"\n", m));
                        return Parsekey::kFail;
                    }
                    end_marker = first_word_end(&strline, end);

                    word = String::new();
                    end_marker += 1;
                    word = first_word(&strline, end_marker);
                    end = first_word_end(&strline, end_marker);

                    if !is_end(&strline, end, kDefaultNonChars) {
                        self.log_user(
                            HighsLogType::kError,
                            &format!(
                                "Spurious data \"{}\" at the end of line \"{}\" in the COLUMNS section\n",
                                substr_from(&strline, end),
                                strline
                            ),
                        );
                        return Parsekey::kFail;
                    }
                }
                if !self.rowname2idx.contains_key(&marker) {
                    num_ignored_row_name += 1;
                    if num_ignored_row_name % report_ignored_row_name_frequency == 0 {
                        self.log_user(
                            HighsLogType::kWarning,
                            &format!("Row name \"{}\" in COLUMNS section is not defined: ignored\n", marker),
                        );
                        report_ignored_row_name_frequency *= 2;
                    }
                    if pair == 1 {
                        break;
                    }
                    continue;
                }
                let mut value = 0.0;
                let value_status = word_is_finite_double(&word, &mut value);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "Illegal coefficient ({}) for row \"{}\" in column \"{}\"\n",
                            word, marker, colname
                        ),
                    );
                    return Parsekey::kFail;
                }
                if value != 0.0 {
                    // parseName: rowidx set and num_nz incremented
                    let rowidx = self.rowname2idx[&marker];
                    if rowidx >= 0 {
                        self.num_nz += 1;
                    } else {
                        debug_assert!(rowidx == -1 || rowidx == -2);
                    }
                    if rowidx >= 0 {
                        if col_value[rowidx as usize] != 0.0 {
                            // Ignore duplicate entry
                            self.num_nz -= 1;
                            num_ignored_duplicate_matrix_nz += 1;
                            if num_ignored_duplicate_matrix_nz % report_ignored_duplicate_matrix_nz_frequency == 0 {
                                self.log_user(
                                    HighsLogType::kWarning,
                                    &format!(
                                        "Column \"{}\" has duplicate nonzero {} in row \"{}\": ignored\n",
                                        colname,
                                        c_format_g(value, 6),
                                        marker
                                    ),
                                );
                                report_ignored_duplicate_matrix_nz_frequency *= 2;
                            }
                        } else {
                            col_value[rowidx as usize] = value;
                            col_index[col_count as usize] = rowidx;
                            col_count += 1;
                        }
                    } else if rowidx == -1 {
                        // Cost coefficient
                        if col_cost != 0.0 {
                            // Ignore duplicate entry
                            num_ignored_duplicate_cost_nz += 1;
                            if num_ignored_duplicate_cost_nz % report_ignored_duplicate_cost_nz_frequency == 0 {
                                // The first pair names the row by marker,
                                // the second by objective_name
                                let row = if pair == 0 { &marker } else { &self.objective_name };
                                self.log_user(
                                    HighsLogType::kWarning,
                                    &format!(
                                        "Column \"{}\" has duplicate nonzero {} in objective row \"{}\": ignored\n",
                                        colname,
                                        c_format_g(value, 6),
                                        row
                                    ),
                                );
                                report_ignored_duplicate_cost_nz_frequency *= 2;
                            }
                        } else {
                            col_cost = value;
                        }
                    }
                }
            }
        }

        self.failure_in_section("COLUMNS")
    }

    fn rhs_parse_name(&self, name: &str, rowidx: &mut HighsInt, has_entry: &mut bool) {
        let idx = *self.rowname2idx.get(name).expect("parseRhs: row name");
        *rowidx = idx;
        debug_assert!(idx < self.num_row);
        if idx > -1 {
            *has_entry = self.has_row_entry_[idx as usize];
        } else {
            *has_entry = idx == -1 && self.has_obj_entry_;
        }
    }

    fn rhs_add_rhs(&mut self, val: f64, rowidx: HighsInt) {
        if rowidx > -1 {
            let r = rowidx as usize;
            if self.row_type[r] == Boundtype::kEq || self.row_type[r] == Boundtype::kLe {
                self.row_upper[r] = val;
            }
            if self.row_type[r] == Boundtype::kEq || self.row_type[r] == Boundtype::kGe {
                self.row_lower[r] = val;
            }
            self.has_row_entry_[r] = true;
        } else if rowidx == -1 {
            // objective shift
            self.obj_offset = -val;
            self.has_obj_entry_ = true;
        }
    }

    fn parse_rhs(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut strline = String::new();

        self.has_row_entry_ = vec![false; self.num_row as usize];
        self.has_obj_entry_ = false;
        let mut has_entry = false;

        let mut skip = false;
        let mut num_ignored_row_name: usize = 0;
        let mut report_ignored_row_name_frequency: usize = 1;
        let mut num_ignored_duplicate_rhs: usize = 0;
        let mut report_ignored_duplicate_rhs_frequency: usize = 1;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut begin = 0usize;
            let mut end = 0usize;
            let mut word = String::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);

            // start of new section?
            if key != Parsekey::kNone && key != Parsekey::kRhs {
                self.warning_issued_ = num_ignored_row_name > 0 || num_ignored_duplicate_rhs > 0;
                if self.warning_issued_ {
                    self.log_user(
                        HighsLogType::kWarning,
                        &format!(
                            "RHS section: ignored {} undefined rows and {} duplicate values\n",
                            num_ignored_row_name as i32, num_ignored_duplicate_rhs as i32
                        ),
                    );
                }
                self.log_dev(HighsLogType::kInfo, "readMPS: Read RHS     OK\n");
                return key;
            }

            // Ignore lack of name for SIF format;
            // we know we have this case when "word" is a row name
            if key == Parsekey::kNone && self.rowname2idx.contains_key(&word) {
                end = begin;
            }

            let mut rowidx: HighsInt = 0;

            let mut marker = first_word(&strline, end);
            let mut end_marker = first_word_end(&strline, end);

            word = first_word(&strline, end_marker);
            end = first_word_end(&strline, end_marker);

            if word.is_empty() {
                let m = trimmed(marker.clone());
                self.log_user(HighsLogType::kError, &format!("No bound given for row \"{}\"\n", m));
                return Parsekey::kFail;
            }

            let mut found = self.rowname2idx.contains_key(&marker);
            // SIF format sometimes uses the name of the model as the RHS name
            if !found && marker == self.mps_name {
                marker = word.clone();
                end_marker = end;
                word = first_word(&strline, end_marker);
                end = first_word_end(&strline, end_marker);
                if word.is_empty() {
                    let m = trimmed(marker.clone());
                    self.log_user(HighsLogType::kError, &format!("No bound given for SIF row \"{}\"\n", m));
                    return Parsekey::kFail;
                }
                found = self.rowname2idx.contains_key(&marker);
            }
            let _ = end_marker;

            for pair in 0..2 {
                if pair == 1 {
                    if is_end(&strline, end, kDefaultNonChars) {
                        break;
                    }
                    // parse second coefficient
                    marker = first_word(&strline, end);
                    if word.is_empty() {
                        let m = trimmed(marker.clone());
                        self.log_user(
                            HighsLogType::kError,
                            &format!("No coefficient given for rhs of row \"{}\"\n", m),
                        );
                        return Parsekey::kFail;
                    }
                    end_marker = first_word_end(&strline, end);

                    end_marker += 1;
                    word = first_word(&strline, end_marker);
                    end = first_word_end(&strline, end_marker);

                    if !is_end(&strline, end, kDefaultNonChars) {
                        self.log_user(
                            HighsLogType::kError,
                            &format!(
                                "Spurious data \"{}\" at the end of line \"{}\" in the RHS section\n",
                                substr_from(&strline, end),
                                strline
                            ),
                        );
                        return Parsekey::kFail;
                    }
                    found = self.rowname2idx.contains_key(&marker);
                }
                if !found {
                    num_ignored_row_name += 1;
                    if num_ignored_row_name % report_ignored_row_name_frequency == 0 {
                        self.log_user(
                            HighsLogType::kWarning,
                            &format!("Row name \"{}\" in RHS section is not defined: ignored\n", marker),
                        );
                        report_ignored_row_name_frequency *= 2;
                    }
                    if pair == 1 {
                        break;
                    }
                    continue;
                }
                let mut value = 0.0;
                let value_status;
                if pair == 0 {
                    value_status = word_is_finite_double(&word, &mut value);
                    self.rhs_parse_name(&marker, &mut rowidx, &mut has_entry);
                } else {
                    self.rhs_parse_name(&marker, &mut rowidx, &mut has_entry);
                    value_status = word_is_finite_double(&word, &mut value);
                }
                if has_entry {
                    num_ignored_duplicate_rhs += 1;
                    if num_ignored_duplicate_rhs % report_ignored_duplicate_rhs_frequency == 0 {
                        self.log_user(
                            HighsLogType::kWarning,
                            &format!(
                                "Row name \"{}\" in RHS section has duplicate value {}: ignored\n",
                                marker,
                                c_format_g(value, 6)
                            ),
                        );
                        report_ignored_duplicate_rhs_frequency *= 2;
                    }
                } else {
                    if value_status == kDoubleStatusNan || value_status == kDoubleStatusIllegal {
                        self.log_user(
                            HighsLogType::kError,
                            &format!("Illegal RHS ({}) for row \"{}\"\n", word, marker),
                        );
                        return Parsekey::kFail;
                    }
                    self.rhs_add_rhs(value, rowidx);
                }
            }
        }

        self.failure_in_section("RHS")
    }

    fn parse_bounds(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut strline = String::new();
        let mut num_mi: HighsInt = 0;
        let mut num_pl: HighsInt = 0;
        let mut num_bv: HighsInt = 0;
        let mut num_li: HighsInt = 0;
        let mut num_ui: HighsInt = 0;
        let mut num_si: HighsInt = 0;
        let mut num_sc: HighsInt = 0;
        let mut has_lower: Vec<bool> = vec![false; self.num_col as usize];
        let mut has_upper: Vec<bool> = vec![false; self.num_col as usize];
        let mut skip = false;
        let mut num_ignored_duplicate_bound: usize = 0;
        let mut report_ignored_duplicate_bound_frequency: usize = 1;
        let mut num_fractional_integer_bound: usize = 0;
        let mut report_fractional_integer_bound_frequency: usize = 1;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut begin = 0usize;
            let mut end = 0usize;
            let mut word = String::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);

            // start of new section?
            if key != Parsekey::kNone {
                for (n, t) in [
                    (num_mi, "MI"),
                    (num_pl, "PL"),
                    (num_bv, "BV"),
                    (num_li, "LI"),
                    (num_ui, "UI"),
                    (num_si, "SI"),
                    (num_sc, "SC"),
                ] {
                    if n != 0 {
                        self.log_user(
                            HighsLogType::kInfo,
                            &format!("Number of {} entries in BOUNDS section is {}\n", t, n),
                        );
                    }
                }
                self.warning_issued_ = num_ignored_duplicate_bound != 0 || num_fractional_integer_bound > 0;
                if self.warning_issued_ {
                    self.log_user(
                        HighsLogType::kWarning,
                        &format!(
                            "BOUNDS section: ignored {} duplicate values and {} fractional integer bounds\n",
                            num_ignored_duplicate_bound as i32, num_fractional_integer_bound as i32
                        ),
                    );
                }
                self.log_dev(HighsLogType::kInfo, "readMPS: Read BOUNDS  OK\n");
                return key;
            }
            let mut is_lb = false;
            let mut is_ub = false;
            let mut is_integral = false;
            let mut is_semi = false;
            let mut is_defaultbound = false;
            let bound_type = word.clone();
            match word.as_str() {
                "UP" => is_ub = true,
                "LO" => is_lb = true,
                "FX" => {
                    is_lb = true;
                    is_ub = true;
                }
                "MI" => {
                    is_lb = true;
                    is_defaultbound = true;
                    num_mi += 1;
                }
                "PL" => {
                    is_ub = true;
                    is_defaultbound = true;
                    num_pl += 1;
                }
                "BV" => {
                    is_lb = true;
                    is_ub = true;
                    is_integral = true;
                    is_defaultbound = true;
                    num_bv += 1;
                }
                "LI" => {
                    is_lb = true;
                    is_integral = true;
                    num_li += 1;
                }
                "UI" => {
                    is_ub = true;
                    is_integral = true;
                    num_ui += 1;
                }
                "FR" => {
                    is_lb = true;
                    is_ub = true;
                    is_defaultbound = true;
                }
                "SI" => {
                    is_ub = true;
                    is_integral = true;
                    is_semi = true;
                    num_si += 1;
                }
                "SC" => {
                    is_ub = true;
                    is_semi = true;
                    num_sc += 1;
                }
                _ => {
                    let w = trimmed(word.clone());
                    self.log_user(
                        HighsLogType::kError,
                        &format!("Entry in BOUNDS section of MPS file is of type \"{}\"\n", w),
                    );
                    return Parsekey::kFail;
                }
            }

            let bound_name = first_word(&strline, end);
            let end_bound_name = first_word_end(&strline, end);

            let mut marker;
            let end_marker;
            if self.colname2idx.contains_key(&bound_name) {
                // SIF format might not have the bound name, so skip
                // it if it's a column name
                marker = bound_name;
                end_marker = end_bound_name;
            } else {
                marker = first_word(&strline, end_bound_name);
                end_marker = first_word_end(&strline, end_bound_name);
            }

            let mut colidx = self.get_col_idx(&marker, false);
            if colidx < 0 {
                // add new column if did not exist yet
                colidx = self.get_col_idx(&marker, true);
                debug_assert!(colidx == self.num_col - 1);
                has_lower.push(false);
                has_upper.push(false);
            }
            let c = colidx as usize;
            // Determine whether this entry yields a duplicate bound definition
            if (is_lb && has_lower[c]) || (is_ub && has_upper[c]) {
                num_ignored_duplicate_bound += 1;
                if num_ignored_duplicate_bound % report_ignored_duplicate_bound_frequency == 0 {
                    self.log_user(
                        HighsLogType::kWarning,
                        &format!(
                            "Column name \"{}\" in BOUNDS section has duplicate {} bound definition: ignored\n",
                            marker,
                            if is_lb { "lower" } else { "upper" }
                        ),
                    );
                    report_ignored_duplicate_bound_frequency *= 2;
                }
                continue;
            }

            if is_defaultbound {
                // MI, PL, BV or FR
                if is_integral {
                    // binary: BV
                    if !is_lb || !is_ub {
                        trim(&mut marker, kDefaultNonChars);
                        self.log_user(
                            HighsLogType::kError,
                            &format!("BV row {} but [is_lb, is_ub] = [{}, {}]\n", marker, is_lb as i32, is_ub as i32),
                        );
                        debug_assert!(is_lb && is_ub);
                        return Parsekey::kFail;
                    }
                    // Mark the column as integer and binary
                    self.col_integrality[c] = HighsVarType::kInteger;
                    self.col_binary[c] = true;
                    debug_assert!(self.col_lower[c] == 0.0);
                    self.col_upper[c] = 1.0;
                } else {
                    // Defining free or infinite lower/upper bound
                    self.col_binary[c] = false;
                    if is_lb {
                        self.col_lower[c] = -kHighsInf;
                    }
                    if is_ub {
                        self.col_upper[c] = kHighsInf;
                    }
                }
                if is_lb {
                    has_lower[c] = true;
                }
                if is_ub {
                    has_upper[c] = true;
                }
                continue;
            }
            // Bounds now are UP, LO, FX, LI, UI, SI or SC
            word = first_word(&strline, end_marker);
            end = first_word_end(&strline, end_marker);

            if word.is_empty() {
                let m = trimmed(marker.clone());
                self.log_user(
                    HighsLogType::kError,
                    &format!("No bound given for {} row \"{}\"\n", bound_type, m),
                );
                return Parsekey::kFail;
            }
            let mut value = 0.0;
            let value_status = word_is_finite_double(&word, &mut value);
            if value_status == kDoubleStatusNan || value_status == kDoubleStatusIllegal {
                self.log_user(
                    HighsLogType::kError,
                    &format!("Illegal coefficient ({}) for bound on column \"{}\"\n", word, marker),
                );
                return Parsekey::kFail;
            }
            // Set any integrality and check for fractional bound
            if is_integral {
                debug_assert!(is_lb || is_ub || is_semi);
                let i_value = value as HighsInt;
                let dl = value - i_value as f64;
                if dl != 0.0 {
                    num_fractional_integer_bound += 1;
                    if num_fractional_integer_bound % report_fractional_integer_bound_frequency == 0 {
                        self.log_user(
                            HighsLogType::kWarning,
                            &format!(
                                "Bound for LI/UI/SI column \"{}\" is {}: not integer\n",
                                marker,
                                c_format_g(value, 6)
                            ),
                        );
                        report_fractional_integer_bound_frequency *= 2;
                    }
                }
                if is_semi {
                    // Bound marker SI defines the column as semi-integer
                    self.col_integrality[c] = HighsVarType::kSemiInteger;
                } else {
                    // Bound marker LI or UI defines the column as integer
                    self.col_integrality[c] = HighsVarType::kInteger;
                }
            } else if is_semi {
                // Bound marker SC defines the column as semi-continuous
                self.col_integrality[c] = HighsVarType::kSemiContinuous;
            }
            // Assign the bounds that have been read
            if !is_end(&strline, end, kDefaultNonChars) {
                self.log_user(
                    HighsLogType::kError,
                    &format!(
                        "Spurious data \"{}\" at the end of line \"{}\" in the BOUNDS section\n",
                        substr_from(&strline, end),
                        strline
                    ),
                );
                return Parsekey::kFail;
            }
            if is_lb {
                self.col_lower[c] = value;
                has_lower[c] = true;
            }
            if is_ub {
                self.col_upper[c] = value;
                has_upper[c] = true;
            }
            // Column is not binary by default
            self.col_binary[c] = false;
        }
        self.failure_in_section("BOUNDS")
    }

    fn ranges_add_rhs(&mut self, val: f64, rowidx: HighsInt) {
        let r = rowidx as usize;
        if (self.row_type[r] == Boundtype::kEq && val < 0.0) || self.row_type[r] == Boundtype::kLe {
            debug_assert!(self.row_upper[r] < kHighsInf);
            self.row_lower[r] = self.row_upper[r] - val.abs();
        } else if (self.row_type[r] == Boundtype::kEq && val > 0.0) || self.row_type[r] == Boundtype::kGe {
            debug_assert!(self.row_lower[r] > -kHighsInf);
            self.row_upper[r] = self.row_lower[r] + val.abs();
        }
        self.has_row_entry_[r] = true;
    }

    fn parse_ranges(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut strline = String::new();

        self.has_row_entry_ = vec![false; self.num_row as usize];

        let mut skip = false;
        let mut num_ignored_row_name: usize = 0;
        let mut report_ignored_row_name_frequency: usize = 1;
        let mut num_ignored_duplicate_range: usize = 0;
        let mut report_ignored_duplicate_range_frequency: usize = 1;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut begin = 0usize;
            let mut end = 0usize;
            let mut word = String::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);

            if key != Parsekey::kNone {
                self.warning_issued_ = num_ignored_row_name > 0 || num_ignored_duplicate_range > 0;
                if self.warning_issued_ {
                    self.log_user(
                        HighsLogType::kWarning,
                        &format!(
                            "RANGES section: ignored {} undefined/illegal rows and {} duplicate values\n",
                            num_ignored_row_name as i32, num_ignored_duplicate_range as i32
                        ),
                    );
                }
                self.log_dev(HighsLogType::kInfo, "readMPS: Read RANGES  OK\n");
                return key;
            }

            for pair in 0..2 {
                if pair == 1 && is_end(&strline, end, kDefaultNonChars) {
                    break;
                }
                let mut marker = first_word(&strline, end);
                let end_marker = first_word_end(&strline, end);

                word = first_word(&strline, end_marker);
                end = first_word_end(&strline, end_marker);

                if word.is_empty() {
                    trim(&mut marker, kDefaultNonChars);
                    self.log_user(HighsLogType::kError, &format!("No range given for row \"{}\"\n", marker));
                    return Parsekey::kFail;
                }
                match self.rowname2idx.get(&marker).copied() {
                    None => {
                        num_ignored_row_name += 1;
                        if num_ignored_row_name % report_ignored_row_name_frequency == 0 {
                            self.log_user(
                                HighsLogType::kWarning,
                                &format!("Row name \"{}\" in RANGES section is not defined: ignored\n", marker),
                            );
                            report_ignored_row_name_frequency *= 2;
                        }
                    }
                    Some(rowidx) => {
                        debug_assert!(rowidx < self.num_row);
                        if rowidx < 0 {
                            num_ignored_row_name += 1;
                            if num_ignored_row_name % report_ignored_row_name_frequency == 0 {
                                self.log_user(
                                    HighsLogType::kWarning,
                                    &format!("Row name \"{}\" in RANGES section is not valid: ignored\n", marker),
                                );
                                report_ignored_row_name_frequency *= 2;
                            }
                        } else {
                            let mut value = 0.0;
                            let value_status = word_is_finite_double(&word, &mut value);
                            if self.has_row_entry_[rowidx as usize] {
                                num_ignored_duplicate_range += 1;
                                if num_ignored_duplicate_range % report_ignored_duplicate_range_frequency == 0 {
                                    self.log_user(
                                        HighsLogType::kWarning,
                                        &format!(
                                            "Row name \"{}\" in RANGES section has duplicate value {}: ignored\n",
                                            marker,
                                            c_format_g(value, 6)
                                        ),
                                    );
                                    report_ignored_duplicate_range_frequency *= 2;
                                }
                            } else {
                                if value_status == kDoubleStatusNan || value_status == kDoubleStatusIllegal {
                                    self.log_user(
                                        HighsLogType::kError,
                                        &format!("Illegal range ({}) for row \"{}\"\n", word, marker),
                                    );
                                    return Parsekey::kFail;
                                }
                                self.ranges_add_rhs(value, rowidx);
                            }
                        }
                    }
                }
                if pair == 1 && !is_end(&strline, end, kDefaultNonChars) {
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "Spurious data \"{}\" at the end of line \"{}\" in the RANGES section\n",
                            substr_from(&strline, end),
                            strline
                        ),
                    );
                    return Parsekey::kFail;
                }
            }
        }

        self.failure_in_section("RANGES")
    }

    fn parse_hessian(&mut self, file: &mut MpsLines, keyword: Parsekey) -> Parsekey {
        // Parse Hessian information from QUADOBJ or QMATRIX
        // section according to keyword
        debug_assert!(keyword == Parsekey::kQuadobj || keyword == Parsekey::kQmatrix);
        let section_name = if keyword == Parsekey::kQuadobj { "QUADOBJ" } else { "QMATRIX" };
        self.parse_quad_matrix(file, section_name, QTarget::Objective)
    }

    fn parse_quad_rows(&mut self, file: &mut MpsLines, keyword: Parsekey) -> Parsekey {
        // Parse Hessian information from QSECTION or QCMATRIX
        // section according to keyword
        debug_assert!(keyword == Parsekey::kQsection || keyword == Parsekey::kQcmatrix);
        let section_name = if keyword == Parsekey::kQsection { "QSECTION" } else { "QCMATRIX" };
        let mut strline = String::new();
        let mut col_name = String::new();

        let rowname = first_word(&self.section_args, 0);
        if rowname.is_empty() {
            self.log_user(
                HighsLogType::kError,
                &format!("No row name given in argument of {}\n", section_name),
            );
            return Parsekey::kFail;
        }

        let mit = self.rowname2idx.get(&rowname).copied();
        // if a free row or undefined, ignore the section
        if mit.is_none() || mit == Some(-2) {
            if mit.is_none() {
                self.warning_issued_ = true;
                self.log_user(
                    HighsLogType::kWarning,
                    &format!("Row name \"{}\" in {} section is not defined: ignored\n", rowname, section_name),
                );
            }
            // read lines until start of new section
            let mut skip = false;
            while self.get_mps_line(file, &mut strline, &mut skip) {
                if skip {
                    continue;
                }
                if self.timeout() {
                    return Parsekey::kTimeout;
                }

                let (mut begin, mut end) = (0, 0);
                let key = self.check_first_word(&strline, &mut begin, &mut end, &mut col_name);

                // start of new section?
                if key != Parsekey::kNone {
                    self.log_dev(HighsLogType::kInfo, &format!("readMPS: Read {}  OK\n", section_name));
                    return key;
                }
            }
            return self.failure_in_section("QMATRIX/QCMATRIX/QUADOBJ/QSECTION");
        }

        let rowidx = mit.unwrap();
        debug_assert!(rowidx >= -1);
        debug_assert!(rowidx < self.num_row);
        if rowidx >= 0 {
            self.qrows_entries.resize(self.num_row as usize, Vec::new());
        }
        let target = if rowidx == -1 { QTarget::Objective } else { QTarget::Row(rowidx as usize) };
        self.parse_quad_matrix(file, section_name, target)
    }

    fn parse_quad_matrix(&mut self, file: &mut MpsLines, section_name: &str, target: QTarget) -> Parsekey {
        let mut q_entries = match target {
            QTarget::Objective => std::mem::take(&mut self.q_entries),
            QTarget::Row(r) => std::mem::take(&mut self.qrows_entries[r]),
        };
        let key = self.parse_quad_matrix_entries(file, section_name, &mut q_entries);
        match target {
            QTarget::Objective => self.q_entries = q_entries,
            QTarget::Row(r) => self.qrows_entries[r] = q_entries,
        }
        key
    }

    fn parse_quad_matrix_entries(
        &mut self,
        file: &mut MpsLines,
        section_name: &str,
        q_entries: &mut Vec<Triplet>,
    ) -> Parsekey {
        // Parse a QUADOBJ, QSECTION, QMATRIX or QCMATRIX section
        let triangular = section_name == "QUADOBJ" || section_name == "QSECTION";
        let mut strline = String::new();
        let mut col_name = String::new();
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut begin = 0usize;
            let mut end = 0usize;
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut col_name);

            // start of new section?
            if key != Parsekey::kNone {
                self.log_dev(HighsLogType::kInfo, &format!("readMPS: Read {} OK\n", section_name));
                return key;
            }

            // Get the column index from the name
            let colidx = self.get_col_idx(&col_name, true);
            debug_assert!(colidx >= 0 && colidx < self.num_col);

            // Loop over the maximum of two entries per row of the file
            for entry in 0..2 {
                // Get the row name
                let mut row_name = first_word(&strline, end);
                let end_row_name = first_word_end(&strline, end);

                if row_name.is_empty() {
                    break;
                }

                let coeff_name = first_word(&strline, end_row_name);
                let end_coeff_name = first_word_end(&strline, end_row_name);

                if coeff_name.is_empty() {
                    trim(&mut row_name, kDefaultNonChars);
                    trim(&mut col_name, kDefaultNonChars);
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "{} has no coefficient for entry \"{}\" in column \"{}\"\n",
                            section_name, row_name, col_name
                        ),
                    );
                    return Parsekey::kFail;
                }

                let rowidx = self.get_col_idx(&row_name, true);
                debug_assert!(rowidx >= 0 && rowidx < self.num_col);

                let mut coeff = 0.0;
                let value_status = word_is_finite_double(&coeff_name, &mut coeff);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "Illegal coefficient ({}) for entry \"{}\" in column \"{}\" of Hessian\n",
                            coeff_name, row_name, col_name
                        ),
                    );
                    return Parsekey::kFail;
                }
                if coeff != 0.0 {
                    q_entries.push((rowidx, colidx, coeff));
                    // For a triangular section (QUADOBJ/QSECTION), make a
                    // separate record of the entry in the opposite triangle
                    if triangular && rowidx != colidx {
                        q_entries.push((colidx, rowidx, coeff));
                    }
                }
                end = end_coeff_name;
                // Don't read more if end of line reached
                if end == strline.len() {
                    break;
                }
                if entry == 1 {
                    // Finished entry 1, and end of line not reached, so error
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "Spurious data \"{}\" at the end of line \"{}\" in the QMATRIX/QCMATRIX/QUADOBJ/QSECTION section\n",
                            substr_from(&strline, end),
                            strline
                        ),
                    );
                    return Parsekey::kFail;
                }
            }
        }

        self.failure_in_section("QMATRIX/QCMATRIX/QUADOBJ/QSECTION")
    }

    fn parse_cones(&mut self, file: &mut MpsLines) -> Parsekey {
        let mut end = 0usize;

        // first argument should be cone name
        let conename = first_word(&self.section_args, end);
        end = first_word_end(&self.section_args, end);

        if conename.is_empty() {
            self.log_user(HighsLogType::kError, "Cone name missing in CSECTION\n");
            return Parsekey::kFail;
        }

        // second argument is cone parameter, but is optional
        // third argument is cone type
        let secondarg = first_word(&self.section_args, end);
        end = first_word_end(&self.section_args, end);
        let thirdarg = first_word(&self.section_args, end);

        let mut coneparam = "0.0".to_string();
        let mut conetypestr;
        if thirdarg.is_empty() {
            conetypestr = secondarg;
        } else {
            coneparam = secondarg;
            conetypestr = thirdarg;
        }

        if conetypestr.is_empty() {
            trim(&mut self.section_args, kDefaultNonChars);
            self.log_user(
                HighsLogType::kError,
                &format!("Cone type missing in CSECTION {}\n", self.section_args),
            );
            return Parsekey::kFail;
        }

        let conetype = match conetypestr.as_str() {
            "ZERO" => ConeType::kZero,
            "QUAD" => ConeType::kQuad,
            "RQUAD" => ConeType::kRQuad,
            "PEXP" => ConeType::kPExp,
            "PPOW" => ConeType::kPPow,
            "DEXP" => ConeType::kDExp,
            "DPOW" => ConeType::kDPow,
            _ => {
                trim(&mut conetypestr, kDefaultNonChars);
                self.log_user(HighsLogType::kError, &format!("Unrecognized cone type {}\n", conetypestr));
                return Parsekey::kFail;
            }
        };

        self.cone_name.push(conename);
        self.cone_type.push(conetype);
        self.cone_param.push(atof(&coneparam));
        self.cone_entries.push(Vec::new());

        // now parse the cone entries: one column per line
        let mut strline = String::new();
        let mut skip = false;
        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut begin = 0usize;
            let mut colname = String::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut colname);

            if key != Parsekey::kNone {
                self.log_dev(HighsLogType::kInfo, "readMPS: Read CSECTION OK\n");
                return key;
            }

            // colname -> colidx
            let colidx = self.get_col_idx(&colname, true);
            debug_assert!(colidx >= 0 && colidx < self.num_col);

            self.cone_entries.last_mut().unwrap().push(colidx);
        }

        self.failure_in_section("CONES")
    }

    fn parse_sos(&mut self, file: &mut MpsLines, keyword: Parsekey) -> Parsekey {
        let mut strline = String::new();
        let mut skip = false;

        while self.get_mps_line(file, &mut strline, &mut skip) {
            if skip {
                continue;
            }
            if self.timeout() {
                return Parsekey::kTimeout;
            }

            let mut begin = 0usize;
            let mut end = 0usize;
            let mut word = String::new();
            let key = self.check_first_word(&strline, &mut begin, &mut end, &mut word);

            if key != Parsekey::kNone {
                self.log_dev(HighsLogType::kInfo, "readMPS: Read SETS    OK\n");
                return key;
            }

            if word == "S1" || word == "S2" {
                // a new SOS is starting
                let sosname = first_word(&strline, end);
                if sosname.is_empty() {
                    self.log_user(HighsLogType::kError, "No name given for SOS\n");
                    return Parsekey::kFail;
                }
                self.sos_type.push(if word.as_bytes()[1] == b'1' { 1 } else { 2 });
                self.sos_name.push(sosname);
                self.sos_entries.push(Vec::new());
                continue;
            }

            // a SOS is continuing
            // word is currently the column name and there may be a weight following
            if self.sos_entries.is_empty() {
                trim(&mut strline, kDefaultNonChars);
                self.log_user(
                    HighsLogType::kError,
                    &format!("SOS type specification missing before {}.\n", strline),
                );
                return Parsekey::kFail;
            }

            let colname;
            if keyword == Parsekey::kSos {
                // first word is column index
                colname = word.clone();
            } else {
                // first word is SOS name, second word is colname, third word is weight
                // we expect SOS definitions to be contiguous for now
                if &word != self.sos_name.last().unwrap() {
                    trim(&mut word, kDefaultNonChars);
                    self.log_user(
                        HighsLogType::kError,
                        &format!(
                            "SOS specification for SOS {} mixed with SOS {}. This is currently not supported.\n",
                            self.sos_name.last().unwrap(),
                            word
                        ),
                    );
                    return Parsekey::kFail;
                }

                if is_end(&strline, end, kDefaultNonChars) {
                    trim(&mut strline, kDefaultNonChars);
                    self.log_user(
                        HighsLogType::kError,
                        &format!("Missing variable in SOS specification line {}.\n", strline),
                    );
                    return Parsekey::kFail;
                }
                colname = first_word(&strline, end);
                end = first_word_end(&strline, end);
            }

            // colname -> colidx
            let colidx = self.get_col_idx(&colname, true);
            debug_assert!(colidx >= 0 && colidx < self.num_col);

            // last word is weight, allow to omit
            let mut weight = 0.0;
            if !is_end(&strline, end, kDefaultNonChars) {
                word = first_word(&strline, end);
                let value_status = word_is_finite_double(&word, &mut weight);
                if value_status != 0 {
                    self.log_user(
                        HighsLogType::kError,
                        &format!("Illegal SOS weight ({}) for column \"{}\"\n", word, colname),
                    );
                    return Parsekey::kFail;
                }
            }

            self.sos_entries.last_mut().unwrap().push((colidx, weight));
        }

        self.failure_in_section("SOS")
    }

    #[allow(dead_code)]
    fn all_zeroed(&self, value: &[f64]) -> bool {
        for i_row in 0..self.num_row as usize {
            if value[i_row] != 0.0 {
                return false;
            }
        }
        true
    }
}
