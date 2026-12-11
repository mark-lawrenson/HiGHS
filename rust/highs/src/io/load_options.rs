//! Port of `highs/io/LoadOptions.h`, `highs/io/LoadOptions.cpp`.

use crate::io::highs_io::*;
use crate::lp_data::h_const::HighsLogType;
use crate::lp_data::highs_options::*;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighsLoadOptionsStatus {
    kError = -1,
    kOk = 0,
    kEmpty = 1,
}

/// `trim(str, chars)` of util/stringutil: strip any of `chars` from both ends.
fn trim(s: &str, chars: &str) -> String {
    s.trim_matches(|c: char| chars.contains(c)).to_string()
}

/// For extended options to be parsed from a file. Assuming options file is specified.
pub fn load_options_from_file(report_log_options: &HighsLogOptions, options: &mut HighsOptions, filename: &str) -> HighsLoadOptionsStatus {
    if filename.is_empty() {
        return HighsLoadOptionsStatus::kEmpty;
    }
    // loadOptionsFromFile needs its own non-chars string since the default setting
    // in io/stringutil.h excludes \" and \' that can appear in an MPS name
    let non_chars = "\t\n\u{b}\u{c}\r\"' ";
    let Ok(bytes) = std::fs::read(filename) else {
        highs_log_user(report_log_options, HighsLogType::kError, "Options file not found\n");
        return HighsLoadOptionsStatus::kError;
    };
    let text = String::from_utf8_lossy(&bytes);
    // getline splits on '\n' and yields a final empty line after a trailing '\n',
    // which, being empty, is skipped as the C++ skips it
    for (i, line) in text.split('\n').enumerate() {
        let line_count = i + 1;
        if line.is_empty() || line.starts_with('#') || !line.bytes().any(|b| b != b' ') {
            continue;
        }
        let equals = line.find('=');
        let Some(equals) = equals.filter(|&e| e + 1 < line.len()) else {
            highs_log_user(report_log_options, HighsLogType::kError, &format!("Error on line {line_count} (\"{line}\") of options file\n"));
            return HighsLoadOptionsStatus::kError;
        };
        let option = trim(&line[..equals], non_chars);
        let value = trim(&line[equals + 1..], non_chars);
        if set_local_option_value(report_log_options, &option, options, value.as_str()) != OptionStatus::kOk {
            highs_log_user(report_log_options, HighsLogType::kError, &format!("Cannot read value \"{value}\" for option \"{option}\"\n"));
            return HighsLoadOptionsStatus::kError;
        }
    }
    HighsLoadOptionsStatus::kOk
}
