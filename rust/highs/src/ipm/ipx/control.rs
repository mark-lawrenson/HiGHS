//! Port of `highs/ipm/ipx/control.cc`, `control.h`: parameters, logging,
//! timing and interrupts of one IPX run.

use super::ipx_internal::*;
use super::ipx_status::*;
use super::multistream::Multistream;
use super::timer::Timer;
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::{kCallbackIpmInterrupt, HighsLogType};
use crate::lp_data::highs_callback::HighsCallback;
use std::cell::RefCell;
use std::fs::OpenOptions;

pub struct Control {
    parameters_: Parameters,
    // SAFETY: the callback is owned by the caller of LpSolver::set_callback
    // (Highs, or the test), which outlives the solve, as in the C++.
    callback_: *mut HighsCallback,
    logfile_: Option<std::fs::File>,
    timer_: Timer,
    interval_: RefCell<Timer>,
    output_: RefCell<Multistream>,
}

impl Default for Control {
    fn default() -> Self {
        Control {
            parameters_: Parameters::default(),
            callback_: std::ptr::null_mut(),
            logfile_: None,
            timer_: Timer::default(),
            interval_: RefCell::new(Timer::default()),
            output_: RefCell::new(Multistream::default()),
        }
    }
}

impl Control {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return IPX_ERROR_time_interrupt or IPX_ERROR_user_interrupt if the solve
    /// must stop, else 0.
    pub fn interrupt_check(&self, ipm_iteration_count: Int) -> Int {
        // The C++ first calls HighsTaskExecutor::getThisWorkerDeque()->
        // checkInterrupt() when the scheduler runs; it cancels a task from
        // another thread and never changes a single-threaded path.
        // TODO(ipx): call it once util ports HighsTaskExecutor.
        if self.parameters_.time_limit >= 0.0 && self.parameters_.time_limit < self.elapsed() {
            return IPX_ERROR_time_interrupt;
        }
        debug_assert!(!self.callback_.is_null());
        if !self.callback_.is_null() {
            // SAFETY: see the field.
            let callback = unsafe { &mut *self.callback_ };
            if callback.user_callback.is_some() && callback.active[kCallbackIpmInterrupt as usize] != 0 {
                callback.clear_highs_callback_output();
                callback.data_out.ipm_iteration_count = ipm_iteration_count;
                if callback.callback_action(kCallbackIpmInterrupt, "IPM interrupt") {
                    return IPX_ERROR_user_interrupt;
                }
            }
        }
        0
    }

    fn log_options(&self) -> &HighsLogOptions {
        debug_assert!(!self.parameters_.log_options.is_null());
        // SAFETY: log_options points into the HighsOptions of the caller,
        // which outlive the solve, as in the C++.
        unsafe { &*self.parameters_.log_options }
    }

    /// `hLog(std::stringstream&)` and `hLog(const std::string&)`: the caller
    /// clears its stream.
    pub fn h_log(&self, s: &str) {
        if self.parameters_.highs_logging {
            highs_log_user(self.log_options(), HighsLogType::kInfo, s);
        } else {
            self.output_.borrow_mut().write_str(s);
        }
        self.interval_.borrow_mut().reset(false);
    }

    pub fn h_interval_log(&self, s: &str) {
        let print_interval = self.parameters_.print_interval;
        if print_interval >= 0.0 && self.interval_.borrow().elapsed() >= print_interval {
            self.interval_.borrow_mut().reset(false);
            if self.parameters_.highs_logging {
                highs_log_user(self.log_options(), HighsLogType::kInfo, s);
            } else {
                self.output_.borrow_mut().write_str(s);
            }
        }
    }

    /// `Debug(level)` returns a stream that prints only if debug >= level.
    pub fn debug_enabled(&self, level: Int) -> bool {
        self.parameters_.debug >= level
    }

    /// `Debug(level) << s`.
    pub fn debug(&self, level: Int, s: &str) {
        if self.debug_enabled(level) {
            self.output_.borrow_mut().write_str(s);
        }
    }

    pub fn reset_print_interval(&self) {
        self.interval_.borrow_mut().reset(false);
    }

    pub fn elapsed(&self) -> f64 {
        self.timer_.offset_ + self.timer_.elapsed()
    }

    pub fn dualize(&self) -> Int { self.parameters_.dualize }
    pub fn scale(&self) -> Int { self.parameters_.scale }
    pub fn ipm_maxiter(&self) -> Int { self.parameters_.ipm_maxiter }
    pub fn ipm_feasibility_tol(&self) -> f64 { self.parameters_.ipm_feasibility_tol }
    pub fn ipm_optimality_tol(&self) -> f64 { self.parameters_.ipm_optimality_tol }
    pub fn ipm_drop_primal(&self) -> f64 { self.parameters_.ipm_drop_primal }
    pub fn ipm_drop_dual(&self) -> f64 { self.parameters_.ipm_drop_dual }
    pub fn kkt_tol(&self) -> f64 { self.parameters_.kkt_tol }
    pub fn crash_basis(&self) -> Int { self.parameters_.crash_basis }
    pub fn dependency_tol(&self) -> f64 { self.parameters_.dependency_tol }
    pub fn volume_tol(&self) -> f64 { self.parameters_.volume_tol }
    pub fn rows_per_slice(&self) -> Int { self.parameters_.rows_per_slice }
    pub fn maxskip_updates(&self) -> Int { self.parameters_.maxskip_updates }
    pub fn lu_kernel(&self) -> Int { self.parameters_.lu_kernel }
    pub fn lu_pivottol(&self) -> f64 { self.parameters_.lu_pivottol }
    pub fn run_crossover(&self) -> Int { self.parameters_.run_crossover }
    pub fn start_crossover_tol(&self) -> f64 { self.parameters_.start_crossover_tol }
    pub fn pfeasibility_tol(&self) -> f64 { self.parameters_.pfeasibility_tol }
    pub fn dfeasibility_tol(&self) -> f64 { self.parameters_.dfeasibility_tol }
    pub fn switchiter(&self) -> Int { self.parameters_.switchiter }
    pub fn stop_at_switch(&self) -> Int { self.parameters_.stop_at_switch }
    pub fn update_heuristic(&self) -> Int { self.parameters_.update_heuristic }
    pub fn maxpasses(&self) -> Int { self.parameters_.maxpasses }
    pub fn report_basis_data(&self) -> bool { self.parameters_.analyse_basis_data }
    pub fn run_centring(&self) -> Int { self.parameters_.run_centring }
    pub fn max_centring_steps(&self) -> Int { self.parameters_.max_centring_steps }
    pub fn centring_ratio_tolerance(&self) -> f64 { self.parameters_.centring_ratio_tolerance }
    pub fn centring_ratio_reduction(&self) -> f64 { self.parameters_.centring_ratio_reduction }
    pub fn centring_alpha_scaling(&self) -> f64 { self.parameters_.centring_alpha_scaling }
    pub fn bad_products_tolerance(&self) -> Int { self.parameters_.bad_products_tolerance }
    pub fn timeless_log(&self) -> bool { self.parameters_.timeless_log }
    pub fn time_limit(&self) -> f64 { self.parameters_.time_limit }
    pub fn set_timer_offset(&mut self, offset: f64) {
        self.timer_.offset_ = offset;
    }

    pub fn parameters(&self) -> &Parameters {
        &self.parameters_
    }
    pub fn set_parameters(&mut self, new_parameters: &Parameters) {
        self.parameters_ = new_parameters.clone();
        self.make_stream();
    }
    pub fn set_callback(&mut self, callback: *mut HighsCallback) {
        self.callback_ = callback;
    }

    pub fn open_logfile(&mut self) {
        self.logfile_ = None;
        if let Some(filename) = self.parameters_.logfile.as_deref() {
            if !filename.is_empty() {
                self.logfile_ = OpenOptions::new().create(true).append(true).open(filename).ok();
            }
        }
        self.make_stream();
    }
    pub fn close_logfile(&mut self) {
        self.logfile_ = None;
        self.make_stream();
    }
    pub fn reset_timer(&mut self) {
        self.timer_.reset(false);
    }

    fn make_stream(&mut self) {
        let mut out = self.output_.borrow_mut();
        out.clear();
        out.stdout = self.parameters_.display != 0;
        out.file = self.logfile_.as_ref().and_then(|f| f.try_clone().ok());
    }
}

/// `Format(Int i, int width)`.
pub fn format_int(i: Int, width: usize) -> String {
    format!("{i:>width$}")
}

/// `Format(const char* c, int width)`.
pub fn format_str(c: &str, width: usize) -> String {
    format!("{c:>width$}")
}

/// `std::scientific` with precision prec: mantissa, 'e', sign, at least two
/// exponent digits.
fn scientific_string(d: f64, prec: usize) -> String {
    if !d.is_finite() {
        return if d.is_nan() { "nan".into() } else if d > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let s = format!("{d:.prec$e}");
    let (mant, exp) = s.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    format!("{mant}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// `Scientific(d, width, prec)`.
pub fn scientific(d: f64, width: usize, prec: usize) -> String {
    format!("{:>width$}", scientific_string(d, prec))
}

/// `Fixed(d, width, prec)`.
pub fn fixed(d: f64, width: usize, prec: usize) -> String {
    if !d.is_finite() {
        let s = if d.is_nan() { "nan" } else if d > 0.0 { "inf" } else { "-inf" };
        return format!("{s:>width$}");
    }
    format!("{d:>width$.prec$}")
}

pub fn sci2(d: f64) -> String { scientific(d, 0, 2) }
pub fn sci8(d: f64) -> String { scientific(d, 0, 8) }
pub fn fix2(d: f64) -> String { fixed(d, 0, 2) }
pub fn fix8(d: f64) -> String { fixed(d, 0, 8) }
pub fn time(d: f64) -> String { fixed(d, 8, 1) }

/// `Textline(text)`: four spaces, then text left-aligned in 52 columns.
pub fn textline(text: &str) -> String {
    format!("    {text:<52}")
}
