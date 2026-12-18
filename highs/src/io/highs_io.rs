//! Port of `highs/io/HighsIO.h`, `highs/io/HighsIO.cpp`.
//!
//! The C++ logging functions take a printf format and varargs; here they take the
//! message already formatted (`&format!(...)`), with the C format's `%g`/`%-9s`
//! semantics reproduced by the caller where the text is compared.
//!
//! `HighsLogOptions` holds pointers into `HighsOptions` in the C++
//! (`output_flag`, `log_to_console`, `log_dev_level`). Here it holds the values,
//! and `HighsOptions` writes them whenever one of those options changes, so a
//! `&HighsLogOptions` read from the options always sees the current values.

use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex};

use crate::lp_data::h_const::*;
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_int::HighsInt;

pub const kIoBufferSize: HighsInt = 1024;

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HighsFileType {
    kMinimal = 0,
    #[default]
    kFull,
    kMps,
    kLp,
    kMd,
}

pub const HighsLogTypeTag: [&str; 6] = ["", "", "", "", "WARNING: ", "ERROR:   "];

pub type LogDevLevel = HighsInt;
pub const kHighsLogDevLevelMin: HighsInt = 0;
pub const kHighsLogDevLevelNone: HighsInt = kHighsLogDevLevelMin;
pub const kHighsLogDevLevelInfo: HighsInt = 1;
pub const kHighsLogDevLevelDetailed: HighsInt = 2;
pub const kHighsLogDevLevelVerbose: HighsInt = 3;
pub const kHighsLogDevLevelMax: HighsInt = kHighsLogDevLevelVerbose;

/// Clones of the options share the callback and its captured state.
pub type HighsUserLogCallback = Arc<dyn Fn(HighsLogType, &str) + Send + Sync>;

/// A log file shared by every copy of the options that logs to it (the C++ `FILE*`).
pub type HighsLogStream = Arc<Mutex<File>>;

#[derive(Clone, Default)]
pub struct HighsLogOptions {
    pub log_stream: Option<HighsLogStream>,
    pub output_flag: bool,
    pub log_to_console: bool,
    pub log_dev_level: HighsInt,
    pub user_log_callback: Option<HighsUserLogCallback>,
    pub user_callback: Option<HighsUserLogCallback>,
    pub user_callback_active: bool,
}

impl std::fmt::Debug for HighsLogOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HighsLogOptions")
            .field("log_stream", &self.log_stream.is_some())
            .field("output_flag", &self.output_flag)
            .field("log_to_console", &self.log_to_console)
            .field("log_dev_level", &self.log_dev_level)
            .field("user_callback_active", &self.user_callback_active)
            .finish()
    }
}

impl HighsLogOptions {
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Write the HiGHS version and copyright statement
pub fn highs_log_header(log_options: &HighsLogOptions, log_githash: bool) {
    let githash_text = if log_githash {
        format!(" (git hash: {})", crate::lp_data::highs::HIGHS_GITHASH)
    } else {
        String::new()
    };
    highs_log_user(
        log_options,
        HighsLogType::kInfo,
        &format!(
            "Running HiGHS {}.{}.{}{}: {}\n",
            crate::lp_data::highs::HIGHS_VERSION_MAJOR,
            crate::lp_data::highs::HIGHS_VERSION_MINOR,
            crate::lp_data::highs::HIGHS_VERSION_PATCH,
            githash_text,
            kHighsCopyrightStatement
        ),
    );
    highs_log_user(log_options, HighsLogType::kInfo, &format!("{}\n", THIRD_PARTY_NOTICE_HEADER));
}

/// `HighsExternalApi::thirdPartyNoticeHeader()`: no external library is linked.
pub const THIRD_PARTY_NOTICE_HEADER: &str = "";

/// Convert a double number to a string using given tolerance
pub fn highs_double_to_string(val: f64, tolerance: f64) -> String {
    let l = if val.abs() == kHighsInf {
        1.0
    } else {
        1.0 - tolerance + (tolerance.max(val.abs()) / tolerance).log10()
    };
    match l as i32 {
        0 => "0".to_string(),
        p @ 1..=15 => c_format_g(val, p as usize),
        _ => c_format_g(val, 16),
    }
}

/// Convert a MIP relative gap number to a string
pub fn highs_gap_to_string(gap: f64) -> String {
    highs_double_to_string(100.0 * gap, (1e-2f64).min(1e-1 * gap).max(1e-6))
}

fn write_stream(stream: &HighsLogStream, s: &str) {
    if let Ok(mut f) = stream.lock() {
        let _ = f.write_all(s.as_bytes());
        let _ = f.flush();
    }
}

fn write_stdout(s: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
}

/// The C++ writes at most kIoBufferSize - 1 bytes of a message to a callback.
fn truncate_to_buffer(s: &mut String) {
    let max = kIoBufferSize as usize - 1;
    if s.len() > max {
        let mut cut = max;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
}

fn has_log_sink(log_options: &HighsLogOptions) -> bool {
    log_options.log_stream.is_some()
        || log_options.log_to_console
        || log_options.user_log_callback.is_some()
        || (log_options.user_callback.is_some() && log_options.user_callback_active)
}

/// Whether `highs_log_user` would write a message. The C++ formats only after
/// this test; a caller that builds its message first should ask it.
pub fn highs_log_user_enabled(log_options: &HighsLogOptions) -> bool {
    log_options.output_flag && has_log_sink(log_options)
}

/// Whether `highs_log_dev` would write a message of this type.
pub fn highs_log_dev_enabled(log_options: &HighsLogOptions, type_: HighsLogType) -> bool {
    log_options.output_flag
        && log_options.log_dev_level != 0
        && has_log_sink(log_options)
        && !(type_ == HighsLogType::kDetailed && log_options.log_dev_level < kHighsLogDevLevelDetailed)
        && !(type_ == HighsLogType::kVerbose && log_options.log_dev_level < kHighsLogDevLevelVerbose)
}

/// `highsLogDev(log_options, type, format, ...)`: formats the message only when
/// it is written, as the C++ varargs call does. Solves format nothing when dev
/// logging is off; formatting first cost 2-3% of node-heavy MIP solves.
#[macro_export]
macro_rules! highs_log_dev {
    ($log_options:expr, $type_:expr, $($arg:tt)*) => {{
        let (log_options, type_) = ($log_options, $type_);
        if $crate::io::highs_io::highs_log_dev_enabled(log_options, type_) {
            $crate::io::highs_io::highs_log_dev(log_options, type_, &format!($($arg)*));
        }
    }};
}

/// For _single-line_ user logging with message type notification
pub fn highs_log_user(log_options: &HighsLogOptions, type_: HighsLogType, message: &str) {
    if !log_options.output_flag {
        return;
    }
    let log_to_file = log_options.log_stream.is_some();
    let log_to_console = log_options.log_to_console;
    let log_to_callback = log_options.user_log_callback.is_some()
        || (log_options.user_callback.is_some() && log_options.user_callback_active);
    if !log_to_file && !log_to_console && !log_to_callback {
        return;
    }
    debug_assert!(type_ != HighsLogType::kDetailed);
    debug_assert!(type_ != HighsLogType::kVerbose);
    let prefix = type_ == HighsLogType::kWarning || type_ == HighsLogType::kError;
    let tag = if prefix { format!("{:<9}", HighsLogTypeTag[type_ as usize]) } else { String::new() };
    if let Some(stream) = &log_options.log_stream {
        write_stream(stream, &format!("{tag}{message}"));
    }
    if log_to_console {
        write_stdout(&format!("{tag}{message}"));
    }
    if log_to_callback {
        let mut msg = format!("{tag}{message}");
        truncate_to_buffer(&mut msg);
        if let Some(cb) = &log_options.user_log_callback {
            cb(type_, &msg);
        }
        if log_options.user_callback_active {
            if let Some(cb) = &log_options.user_callback {
                cb(type_, &msg);
            }
        }
    }
}

/// For development logging
pub fn highs_log_dev(log_options: &HighsLogOptions, type_: HighsLogType, message: &str) {
    if !log_options.output_flag || log_options.log_dev_level == 0 {
        return;
    }
    let log_to_file = log_options.log_stream.is_some();
    let log_to_console = log_options.log_to_console;
    let log_to_callback = log_options.user_log_callback.is_some()
        || (log_options.user_callback.is_some() && log_options.user_callback_active);
    if !log_to_file && !log_to_console && !log_to_callback {
        return;
    }
    if type_ == HighsLogType::kDetailed && log_options.log_dev_level < kHighsLogDevLevelDetailed {
        return;
    }
    if type_ == HighsLogType::kVerbose && log_options.log_dev_level < kHighsLogDevLevelVerbose {
        return;
    }
    if let Some(stream) = &log_options.log_stream {
        write_stream(stream, message);
    }
    if log_to_console {
        write_stdout(message);
    }
    if log_to_callback {
        let mut msg = message.to_string();
        truncate_to_buffer(&mut msg);
        if let Some(cb) = &log_options.user_log_callback {
            cb(type_, &msg);
        } else if log_options.user_callback_active {
            if let Some(cb) = &log_options.user_callback {
                cb(type_, &msg);
            }
        }
    }
}

/// Gets filename extension
pub fn get_filename_ext(filename: &str) -> String {
    match filename.rfind('.') {
        Some(found) => filename[found + 1..].to_string(),
        None => String::new(),
    }
}

/// Where the C++ passes a `FILE*` to report to: stdout (logged through
/// highsLogUser), or a file.
pub enum HighsOutput<'a> {
    Stdout,
    File(&'a mut dyn Write),
}

/// Replaces fprintf(file,... so that when file=stdout highsLogUser is used
pub fn highs_fprintf_string(file: Option<&mut HighsOutput>, log_options: &HighsLogOptions, s: &str) {
    match file {
        None => {}
        Some(HighsOutput::Stdout) => highs_log_user(log_options, HighsLogType::kInfo, s),
        Some(HighsOutput::File(f)) => {
            let _ = f.write_all(s.as_bytes());
        }
    }
}

/// For development logging when true log_options may not be available
pub fn highs_report_dev_info(log_options: Option<&HighsLogOptions>, line: &str) {
    match log_options {
        Some(lo) => highs_log_dev(lo, HighsLogType::kInfo, line),
        None => print!("{line}"),
    }
}

pub fn highs_open_log_file(options: &mut HighsOptions, log_file: &str) {
    crate::lp_data::highs_options::highs_open_log_file(options, log_file);
}

pub fn highs_report_log_options(log_options: &HighsLogOptions) {
    println!("\nHighs log options");
    if log_options.log_stream.is_none() {
        println!("   log_stream = NULL");
    } else {
        println!("   log_stream = Not NULL");
    }
    println!("   output_flag = {}", highs_bool_to_string(log_options.output_flag, 2));
    println!("   log_to_console = {}", highs_bool_to_string(log_options.log_to_console, 2));
    println!("   log_dev_level = {}\n", log_options.log_dev_level);
}

pub fn highs_print_string_as_heading(text: &str) {
    let bar = "=".repeat(text.len() + 2);
    print!("\n{bar}\n {text}\n{bar}\n");
}

pub fn highs_bool_to_string(b: bool, field_width: HighsInt) -> String {
    let abs_field_width = field_width.abs();
    if abs_field_width <= 1 {
        return if b { "T" } else { "F" }.to_string();
    }
    if abs_field_width <= 2 {
        return if b { "true" } else { "false" }.to_string();
    }
    if field_width < 0 {
        return if b { "true " } else { "false" }.to_string();
    }
    if b { " true" } else { "false" }.to_string()
}

pub fn highs_int_to_plural(i: HighsInt, y: bool) -> String {
    if y {
        return if i == 1 { "y" } else { "ies" }.to_string();
    }
    if i == 1 { "" } else { "s" }.to_string()
}

pub fn highs_int_to_be(i: HighsInt) -> String {
    if i == 1 { "is" } else { "are" }.to_string()
}

/// The release build's `std::to_string(static_cast<int>(time))`.
pub fn highs_time_to_string(time: f64) -> String {
    (time as i32).to_string()
}

pub fn highs_time_second_to_string(time: f64) -> String {
    highs_time_to_string(time) + "s"
}

pub fn highs_insert_md_escapes(from_string: &str) -> String {
    let mut to_string = String::new();
    for ch in from_string.chars() {
        if ch == '_' {
            to_string.push('\\');
        }
        to_string.push(ch);
    }
    to_string
}

pub fn highs_insert_md_id(from_string: &str) -> String {
    from_string.chars().map(|c| if c == '_' { '-' } else { c }).collect()
}

/// C's `printf("%.{precision}g", val)`.
pub fn c_format_g(val: f64, precision: usize) -> String {
    c_format_g_flags(val, precision, false)
}

/// C's `%g` (or `%#g` when `alternate`) with the given precision.
pub fn c_format_g_flags(val: f64, precision: usize, alternate: bool) -> String {
    if val.is_nan() {
        return if val.is_sign_negative() { "-nan" } else { "nan" }.to_string();
    }
    if val.is_infinite() {
        return if val < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    let p = if precision == 0 { 1 } else { precision };
    // The exponent X that %e with precision p-1 would give
    let x: i32 = if val == 0.0 {
        0
    } else {
        let e = format!("{:.*e}", p - 1, val);
        e[e.find('e').unwrap() + 1..].parse().unwrap()
    };
    let mut s = if p as i32 > x && x >= -4 {
        format!("{:.*}", (p as i32 - 1 - x) as usize, val)
    } else {
        let e = format!("{:.*e}", p - 1, val);
        let (mant, exp) = e.split_at(e.find('e').unwrap());
        let exp: i32 = exp[1..].parse().unwrap();
        let sign = if exp < 0 { '-' } else { '+' };
        let mant = if alternate { mant.to_string() } else { strip_zeros(mant) };
        return format!("{mant}e{sign}{:02}", exp.abs());
    };
    if !alternate {
        s = strip_zeros(&s);
    }
    s
}

fn strip_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}
