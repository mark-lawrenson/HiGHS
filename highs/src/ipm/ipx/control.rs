//! Port of `highs/ipm/ipx/control.cc`, `control.h`: parameters, logging,
//! timing and interrupts of one IPX run.

use super::ipx_internal::*;
use super::ipx_status::*;
use super::multistream::Multistream;
use super::timer::Timer;
use crate::parallel::highs_task_executor::HighsTaskExecutor;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::h_const::{kCallbackIpmInterrupt, HighsLogType};
use crate::lp_data::highs_callback::HighsCallback;
use std::cell::RefCell;
use std::fs::OpenOptions;

pub struct Control {
    parameters_: RefCell<Parameters>,
    callback_: RefCell<HighsCallback>,
    logfile_: RefCell<Option<std::fs::File>>,
    timer_: RefCell<Timer>,
    interval_: RefCell<Timer>,
    output_: RefCell<Multistream>,
}

impl Default for Control {
    fn default() -> Self {
        Control {
            parameters_: RefCell::default(),
            callback_: RefCell::default(),
            logfile_: RefCell::default(),
            timer_: RefCell::default(),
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
        if HighsTaskExecutor::is_running() {
            HighsTaskExecutor::get_this_worker_deque().check_interrupt();
        }
        if self.parameters_.borrow().time_limit >= 0.0 && self.parameters_.borrow().time_limit < self.elapsed() {
            return IPX_ERROR_time_interrupt;
        }
        {
            let mut callback = self.callback_.borrow_mut();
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


    /// `hLog(std::stringstream&)` and `hLog(const std::string&)`: the caller
    /// clears its stream.
    pub fn h_log(&self, s: &str) {
        if self.parameters_.borrow().highs_logging {
            highs_log_user(&self.parameters_.borrow().log_options, HighsLogType::kInfo, s);
        } else {
            self.output_.borrow_mut().write_str(s);
        }
        self.interval_.borrow_mut().reset(false);
    }

    pub fn h_interval_log(&self, s: &str) {
        let print_interval = self.parameters_.borrow().print_interval;
        if print_interval >= 0.0 && self.interval_.borrow().elapsed() >= print_interval {
            self.interval_.borrow_mut().reset(false);
            if self.parameters_.borrow().highs_logging {
                highs_log_user(&self.parameters_.borrow().log_options, HighsLogType::kInfo, s);
            } else {
                self.output_.borrow_mut().write_str(s);
            }
        }
    }

    /// `Debug(level)` returns a stream that prints only if debug >= level.
    pub fn debug_enabled(&self, level: Int) -> bool {
        self.parameters_.borrow().debug >= level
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
        self.timer_.borrow().offset_ + self.timer_.borrow().elapsed()
    }

    pub fn dualize(&self) -> Int { self.parameters_.borrow().dualize }
    pub fn scale(&self) -> Int { self.parameters_.borrow().scale }
    pub fn ipm_maxiter(&self) -> Int { self.parameters_.borrow().ipm_maxiter }
    pub fn ipm_feasibility_tol(&self) -> f64 { self.parameters_.borrow().ipm_feasibility_tol }
    pub fn ipm_optimality_tol(&self) -> f64 { self.parameters_.borrow().ipm_optimality_tol }
    pub fn ipm_drop_primal(&self) -> f64 { self.parameters_.borrow().ipm_drop_primal }
    pub fn ipm_drop_dual(&self) -> f64 { self.parameters_.borrow().ipm_drop_dual }
    pub fn kkt_tol(&self) -> f64 { self.parameters_.borrow().kkt_tol }
    pub fn crash_basis(&self) -> Int { self.parameters_.borrow().crash_basis }
    pub fn dependency_tol(&self) -> f64 { self.parameters_.borrow().dependency_tol }
    pub fn volume_tol(&self) -> f64 { self.parameters_.borrow().volume_tol }
    pub fn rows_per_slice(&self) -> Int { self.parameters_.borrow().rows_per_slice }
    pub fn maxskip_updates(&self) -> Int { self.parameters_.borrow().maxskip_updates }
    pub fn lu_kernel(&self) -> Int { self.parameters_.borrow().lu_kernel }
    pub fn lu_pivottol(&self) -> f64 { self.parameters_.borrow().lu_pivottol }
    pub fn run_crossover(&self) -> Int { self.parameters_.borrow().run_crossover }
    pub fn start_crossover_tol(&self) -> f64 { self.parameters_.borrow().start_crossover_tol }
    pub fn pfeasibility_tol(&self) -> f64 { self.parameters_.borrow().pfeasibility_tol }
    pub fn dfeasibility_tol(&self) -> f64 { self.parameters_.borrow().dfeasibility_tol }
    pub fn switchiter(&self) -> Int { self.parameters_.borrow().switchiter }
    pub fn stop_at_switch(&self) -> Int { self.parameters_.borrow().stop_at_switch }
    pub fn update_heuristic(&self) -> Int { self.parameters_.borrow().update_heuristic }
    pub fn maxpasses(&self) -> Int { self.parameters_.borrow().maxpasses }
    pub fn report_basis_data(&self) -> bool { self.parameters_.borrow().analyse_basis_data }
    pub fn run_centring(&self) -> Int { self.parameters_.borrow().run_centring }
    pub fn max_centring_steps(&self) -> Int { self.parameters_.borrow().max_centring_steps }
    pub fn centring_ratio_tolerance(&self) -> f64 { self.parameters_.borrow().centring_ratio_tolerance }
    pub fn centring_ratio_reduction(&self) -> f64 { self.parameters_.borrow().centring_ratio_reduction }
    pub fn centring_alpha_scaling(&self) -> f64 { self.parameters_.borrow().centring_alpha_scaling }
    pub fn bad_products_tolerance(&self) -> Int { self.parameters_.borrow().bad_products_tolerance }
    pub fn timeless_log(&self) -> bool { self.parameters_.borrow().timeless_log }
    pub fn time_limit(&self) -> f64 { self.parameters_.borrow().time_limit }
    pub fn set_timer_offset(&self, offset: f64) {
        self.timer_.borrow_mut().offset_ = offset;
    }

    pub fn parameters(&self) -> Parameters {
        self.parameters_.borrow().clone()
    }
    pub fn set_parameters(&self, new_parameters: &Parameters) {
        self.parameters_.replace(new_parameters.clone());
        self.make_stream();
    }
    pub fn swap_callback(&self, callback: &mut HighsCallback) {
        std::mem::swap(callback, &mut self.callback_.borrow_mut());
    }

    pub fn open_logfile(&self) {
        *self.logfile_.borrow_mut() = None;
        if let Some(filename) = self.parameters_.borrow().logfile.as_deref() {
            if !filename.is_empty() {
                *self.logfile_.borrow_mut() = OpenOptions::new().create(true).append(true).open(filename).ok();
            }
        }
        self.make_stream();
    }
    pub fn close_logfile(&self) {
        *self.logfile_.borrow_mut() = None;
        self.make_stream();
    }
    pub fn reset_timer(&self) {
        self.timer_.borrow_mut().reset(false);
    }

    fn make_stream(&self) {
        let mut out = self.output_.borrow_mut();
        out.clear();
        out.stdout = self.parameters_.borrow().display != 0;
        out.file = self.logfile_.borrow().as_ref().and_then(|f| f.try_clone().ok());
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
