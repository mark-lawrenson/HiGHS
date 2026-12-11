//! Port of `highs/ipm/hipo/auxiliary/Logger.cpp`, `highs/ipm/hipo/auxiliary/Logger.h`.
//! The printf-style templates become methods taking the formatted message.
use super::int_config::Int;
use crate::io::highs_io::{
    HighsLogOptions, highs_log_dev, highs_log_user, kHighsLogDevLevelDetailed, kHighsLogDevLevelInfo,
    kHighsLogDevLevelVerbose,
};
use crate::lp_data::h_const::HighsLogType;

pub fn logger_printf(message: &str) {
    print!("{message}");
}

#[derive(Default)]
pub struct Logger {
    // SAFETY: points to the log options of the Highs object that runs HiPO,
    // which outlive the solver that holds this logger, as in the C++.
    log_options_: Option<*const HighsLogOptions>,
    use_printf_: bool,
}

unsafe impl Send for Logger {}
unsafe impl Sync for Logger {}

impl Logger {
    pub fn new(use_printf: bool) -> Self {
        Logger { log_options_: None, use_printf_: use_printf }
    }

    pub fn set_options(&mut self, log_options: Option<&HighsLogOptions>) {
        self.log_options_ = log_options.map(|p| p as *const HighsLogOptions);
    }

    fn opts(&self) -> Option<&HighsLogOptions> {
        // SAFETY: see the field.
        self.log_options_.map(|p| unsafe { &*p })
    }

    pub fn debug(&self, level: Int) -> bool {
        if let Some(o) = self.opts() {
            if o.log_dev_level == kHighsLogDevLevelInfo {
                return level == 1;
            }
            if o.log_dev_level == kHighsLogDevLevelDetailed {
                return level == 1 || level == 2;
            }
            if o.log_dev_level == kHighsLogDevLevelVerbose {
                return level == 1 || level == 2 || level == 3;
            }
        }
        false
    }

    fn user(&self, t: HighsLogType, message: &str) {
        if let Some(o) = self.opts() {
            highs_log_user(o, t, message);
        } else if self.use_printf_ {
            logger_printf(message);
        }
    }

    fn dev(&self, t: HighsLogType, message: &str) {
        if let Some(o) = self.opts() {
            highs_log_dev(o, t, message);
        } else if self.use_printf_ {
            logger_printf(message);
        }
    }

    pub fn print(&self, message: &str) {
        self.user(HighsLogType::kInfo, message);
    }
    pub fn printw(&self, message: &str) {
        self.user(HighsLogType::kWarning, message);
    }
    pub fn printe(&self, message: &str) {
        self.user(HighsLogType::kError, message);
    }
    pub fn print_info(&self, message: &str) {
        self.dev(HighsLogType::kInfo, message);
    }
    pub fn print_detailed(&self, message: &str) {
        self.dev(HighsLogType::kDetailed, message);
    }
    pub fn print_verbose(&self, message: &str) {
        self.dev(HighsLogType::kVerbose, message);
    }
}

fn pad(s: String, width: Int) -> String {
    format!("{:>w$}", s, w = width.max(0) as usize)
}

/// What std::ostream prints for d with std::scientific and precision prec.
fn sci_str(d: f64, prec: usize) -> String {
    if !d.is_finite() {
        return if d.is_nan() { "nan".into() } else if d > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{:.*e}", prec, d);
    let (mant, exp) = s.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    format!("{}e{}{:02}", mant, if e < 0 { '-' } else { '+' }, e.abs())
}

/// What std::ostream prints for d with std::fixed and precision prec.
fn fix_str(d: f64, prec: usize) -> String {
    if !d.is_finite() {
        return if d.is_nan() { "nan".into() } else if d > 0.0 { "inf".into() } else { "-inf".into() };
    }
    format!("{:.*}", prec, d)
}

pub fn sci(d: f64, width: Int, prec: Int) -> String {
    pad(sci_str(d, prec.max(0) as usize), width)
}

pub fn fix(d: f64, width: Int, prec: Int) -> String {
    pad(fix_str(d, prec.max(0) as usize), width)
}

pub fn integer(i: Int, width: Int) -> String {
    pad(i.to_string(), width)
}

pub fn textline(text: &str) -> String {
    format!("{:<32}", text)
}
