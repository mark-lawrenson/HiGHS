//! Port of `highs/util/HighsTimer.h`.

use crate::util::highs_int::HighsInt;

pub const check_clock: HighsInt = -46;
pub const simplex_no_basis_clock: HighsInt = 8;
pub const hipo_analytic_centre_clock: HighsInt = 9;
pub const ipx_analytic_centre_clock: HighsInt = 10;
pub const kNoClockCalls: bool = false;

/// `std::chrono::steady_clock::now().time_since_epoch()` in seconds, as
/// `duration_cast<duration<double>>` computes it from libstdc++'s nanoseconds.
#[cfg(unix)]
pub fn steady_clock_seconds() -> f64 {
    let ts = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    let ns = ts.tv_sec * 1_000_000_000 + i64::from(ts.tv_nsec);
    ns as f64 / 1e9
}

#[cfg(not(unix))]
pub fn steady_clock_seconds() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    // A clock's sign records whether it is running, so zero is not usable.
    1.0 + START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

#[derive(Clone, Debug)]
pub struct HighsTimer {
    /// Dummy positive start time for clocks - so they can be checked as
    /// having been stopped
    pub initial_clock_start: f64,
    pub num_clock: HighsInt,
    pub clock_num_call: Vec<HighsInt>,
    pub clock_start: Vec<f64>,
    pub clock_time: Vec<f64>,
    pub clock_names: Vec<String>,
    // Fundamental clocks
    pub presolve_clock: HighsInt,
    pub solve_clock: HighsInt,
    pub postsolve_clock: HighsInt,
    pub printf_flag: bool,
}

impl Default for HighsTimer {
    fn default() -> Self {
        HighsTimer::new()
    }
}

impl HighsTimer {
    pub fn new() -> Self {
        let mut t = HighsTimer {
            initial_clock_start: 1.0,
            num_clock: 0,
            clock_num_call: Vec::new(),
            clock_start: Vec::new(),
            clock_time: Vec::new(),
            clock_names: Vec::new(),
            presolve_clock: 0,
            solve_clock: 0,
            postsolve_clock: 0,
            printf_flag: true,
        };
        let i_clock = t.clock_def("Run HiGHS");
        debug_assert!(i_clock == 0);
        t.presolve_clock = t.clock_def("Presolve");
        t.solve_clock = t.clock_def("Solve");
        t.postsolve_clock = t.clock_def("Postsolve");
        t.printf_flag = true;
        t
    }

    pub fn set_printf_flag(&mut self, output_flag: bool, log_to_console: bool) {
        self.printf_flag = if output_flag { log_to_console } else { false };
    }

    /// Define a clock
    pub fn clock_def(&mut self, name: &str) -> HighsInt {
        let i_clock = self.num_clock;
        self.clock_num_call.push(0);
        self.clock_start.push(self.initial_clock_start);
        self.clock_time.push(0.0);
        self.clock_names.push(name.to_string());
        self.num_clock += 1;
        i_clock
    }

    /// Reset a HighsTimer instance to its state after the constructor
    /// (as the C++, this does not clear `clock_time`)
    pub fn reset_highs_timer(&mut self) {
        self.num_clock = 0;
        self.clock_num_call.clear();
        self.clock_start.clear();
        self.clock_names.clear();
        let i_clock = self.clock_def("Run HiGHS");
        debug_assert!(i_clock == 0);
        self.presolve_clock = self.clock_def("Presolve");
        self.solve_clock = self.clock_def("Solve");
        self.postsolve_clock = self.clock_def("Postsolve");
        self.printf_flag = true;
    }

    /// Zero the data for all clocks
    pub fn zero_all_clocks(&mut self) {
        for i in 0..self.num_clock as usize {
            self.clock_num_call[i] = 0;
            self.clock_start[i] = self.initial_clock_start;
            self.clock_time[i] = 0.0;
        }
    }

    pub fn write_all_clocks(&self) {
        for i in 0..self.num_clock as usize {
            if self.clock_num_call[i] != 0 && self.printf_flag {
                println!(
                    "Time {:7.5} for {:9} calls of clock {:3}: {}",
                    self.clock_time[i], self.clock_num_call[i], i, self.clock_names[i]
                );
            }
        }
    }

    /// Start a clock
    pub fn start(&mut self, i_clock: HighsInt) {
        debug_assert!(i_clock >= 0);
        debug_assert!(i_clock < self.num_clock);
        let ic = i_clock as usize;
        let clock_stopped = self.clock_start[ic] > 0.0;
        if i_clock != hipo_analytic_centre_clock && i_clock != ipx_analytic_centre_clock {
            if !clock_stopped && self.printf_flag {
                println!("Clock {} - {} - still running", i_clock, self.clock_names[ic]);
            }
            debug_assert!(clock_stopped);
        }
        self.clock_start[ic] = -self.get_wall_time();
    }

    /// Stop a clock
    pub fn stop(&mut self, i_clock: HighsInt) {
        debug_assert!(i_clock >= 0);
        debug_assert!(i_clock < self.num_clock);
        let ic = i_clock as usize;
        let clock_stopped = self.clock_start[ic] > 0.0;
        if clock_stopped && self.printf_flag {
            println!("Clock {} - {} - not running", i_clock, self.clock_names[ic]);
        }
        debug_assert!(!clock_stopped);
        let wall_time = self.get_wall_time();
        let call_clock_times = wall_time + self.clock_start[ic];
        self.clock_time[ic] += call_clock_times;
        self.clock_num_call[ic] += 1;
        self.clock_start[ic] = wall_time;
    }

    /// Read the time of a clock
    pub fn read(&self, i_clock: HighsInt) -> f64 {
        debug_assert!(i_clock >= 0);
        debug_assert!(i_clock < self.num_clock);
        let ic = i_clock as usize;
        if self.clock_start[ic] < 0.0 {
            // The clock's been started, so find the current time
            let wall_time = self.get_wall_time();
            self.clock_time[ic] + wall_time + self.clock_start[ic]
        } else {
            // The clock is currently stopped, so read the current time
            self.clock_time[ic]
        }
    }

    /// Return whether a clock is running
    pub fn running(&self, i_clock: HighsInt) -> bool {
        debug_assert!(i_clock >= 0);
        debug_assert!(i_clock < self.num_clock);
        self.clock_start[i_clock as usize] < 0.0
    }

    /// Return number of calls to a clock
    pub fn num_call(&self, i_clock: HighsInt) -> HighsInt {
        self.clock_num_call[i_clock as usize]
    }

    /// Add number of calls and time to a clock
    pub fn add(&mut self, i_clock: HighsInt, num_call: HighsInt, time: f64) {
        self.clock_num_call[i_clock as usize] += num_call;
        self.clock_time[i_clock as usize] += time;
    }

    pub fn report(&self, grep_stamp: &str, clock_list: &[HighsInt], ideal_sum_time: f64) -> bool {
        let tolerance_percent_report = 1.0;
        self.report_on_tolerance(grep_stamp, clock_list, ideal_sum_time, tolerance_percent_report)
    }

    pub fn report_on_tolerance(
        &self,
        grep_stamp: &str,
        clock_list: &[HighsInt],
        ideal_sum_time: f64,
        tolerance_percent_report: f64,
    ) -> bool {
        let num_clock_list_entries = clock_list.len();
        let current_run_highs_time = self.read(0);
        let mut non_null_report = false;
        if !self.printf_flag {
            return non_null_report;
        }
        let mut sum_calls: HighsInt = 0;
        let mut sum_clock_times = 0.0;
        for &i_clock in clock_list {
            let ic = i_clock as usize;
            let clock_stopped = self.clock_start[ic] > 0.0;
            if i_clock != hipo_analytic_centre_clock && i_clock != ipx_analytic_centre_clock {
                if !clock_stopped {
                    println!("Clock {} - {} - still running", i_clock, self.clock_names[ic]);
                }
                debug_assert!(clock_stopped);
            }
            sum_calls += self.clock_num_call[ic];
            sum_clock_times += self.clock_time[ic];
        }
        if sum_calls == 0 {
            return non_null_report;
        }
        if sum_clock_times < 0.0 {
            return non_null_report;
        }

        let mut percent_sum_clock_times = vec![0.0; num_clock_list_entries];
        let mut max_percent_sum_clock_times: f64 = 0.0;
        for i in 0..num_clock_list_entries {
            let ic = clock_list[i] as usize;
            percent_sum_clock_times[i] = 100.0 * self.clock_time[ic] / sum_clock_times;
            max_percent_sum_clock_times = percent_sum_clock_times[i].max(max_percent_sum_clock_times);
        }
        if max_percent_sum_clock_times < tolerance_percent_report {
            return non_null_report;
        }

        non_null_report = true;

        print!("\n{}-time  Operation                       :    Time     ( Total", grep_stamp);
        if ideal_sum_time > 0.0 {
            print!(";  Ideal");
        }
        println!(";  Local):    Calls  Time/Call");
        let mut sum_time = 0.0;
        for i in 0..num_clock_list_entries {
            let ic = clock_list[i] as usize;
            let time = self.clock_time[ic];
            let percent_run_highs = 100.0 * time / current_run_highs_time;
            if self.clock_num_call[ic] > 0 {
                let time_per_call = time / self.clock_num_call[ic] as f64;
                let report_time = if tolerance_percent_report > 0.0 {
                    percent_sum_clock_times[i] >= tolerance_percent_report
                } else {
                    self.clock_num_call[ic] > 0
                };
                if report_time {
                    print!(
                        "{}-time  {:<32}: {:11.4e} ({:5.1}%",
                        grep_stamp, self.clock_names[ic], time, percent_run_highs
                    );
                    if ideal_sum_time > 0.0 {
                        print!("; {:5.1}%", 100.0 * time / ideal_sum_time);
                    }
                    println!(
                        "; {:5.1}%):{:9} {:11.4e}",
                        percent_sum_clock_times[i], self.clock_num_call[ic], time_per_call
                    );
                }
            }
            sum_time += time;
        }
        let percent_run_highs = 100.0 * sum_time / current_run_highs_time;
        print!(
            "{}-time  SUM                             : {:11.4e} ({:5.1}%",
            grep_stamp, sum_time, percent_run_highs
        );
        if ideal_sum_time > 0.0 {
            print!("; {:5.1}%", 100.0 * sum_time / ideal_sum_time);
        }
        println!("; {:5.1}%)", 100.0);
        println!("{}-time  TOTAL                           : {:11.4e}", grep_stamp, current_run_highs_time);
        non_null_report
    }

    /// Return the current wall-clock time (a monotonic clock: see #3801)
    #[inline]
    pub fn get_wall_time(&self) -> f64 {
        if kNoClockCalls { 0.0 } else { steady_clock_seconds() }
    }
}

/// Clocks that `HighsClockScope` can start and stop.
pub trait HighsClocks {
    fn start(&mut self, clock: HighsInt);
    fn stop(&mut self, clock: HighsInt);
}

impl HighsClocks for HighsTimer {
    fn start(&mut self, clock: HighsInt) {
        HighsTimer::start(self, clock)
    }
    fn stop(&mut self, clock: HighsInt) {
        HighsTimer::stop(self, clock)
    }
}

/// Starts a clock and stops it when the scope is left, on every exit. The
/// clock is only used if active is true.
pub struct HighsClockScope<'a, C: HighsClocks> {
    pub clocks_: &'a mut C,
    pub clock_: HighsInt,
    pub active_: bool,
}

impl<'a, C: HighsClocks> HighsClockScope<'a, C> {
    pub fn new(clocks: &'a mut C, clock: HighsInt, active: bool) -> Self {
        if active {
            clocks.start(clock);
        }
        HighsClockScope { clocks_: clocks, clock_: clock, active_: active }
    }
}

impl<'a, C: HighsClocks> Drop for HighsClockScope<'a, C> {
    fn drop(&mut self) {
        if self.active_ {
            self.clocks_.stop(self.clock_);
        }
    }
}
