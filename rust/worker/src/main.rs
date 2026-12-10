//! mip-torture worker for the Rust port of HiGHS: a persistent process that solves one
//! MPS file per request line. A port of mip-torture's `workers/highs-shim/shim.cpp`
//! to the Rust `Highs` API, with the same options, statuses, fields and number text.
//!
//! Protocol (one line each way, see mip-torture's crates/mip-torture/src/protocol.rs):
//!   -> solve <id> <mps-path> [option=value ...]
//!   <- done <id> status=<s> [objective=<g>] [dual_bound=<g>] [x=<g>,<g>,...]
//! Options are time_limit, threads, seed, rel_gap, abs_gap, or any HiGHS option name.
//!
//! Everything this process prints is untrusted input to the harness.

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_longlong};
use std::io::{BufRead, Write};

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{HighsModelStatus, HighsOptionType, HighsVarType, kSolutionStatusFeasible};
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

// The shim reads numbers with strtoll/strtod and prints them with an ostream at
// precision 17, which is printf's %.17g. The same libc functions give the same text.
unsafe extern "C" {
    fn strtoll(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_longlong;
    fn strtod(text: *const c_char, end: *mut *mut c_char) -> c_double;
    fn snprintf(buffer: *mut c_char, size: usize, format: *const c_char, ...) -> c_int;
}

fn c_text(value: &str) -> CString {
    // A request line is split on whitespace, so a NUL is the only byte CString refuses.
    CString::new(value.split('\0').next().unwrap_or("")).unwrap()
}

fn parse_int(value: &str) -> i64 {
    // SAFETY: the argument is a NUL-terminated string that lives for the call.
    unsafe { strtoll(c_text(value).as_ptr(), std::ptr::null_mut(), 10) }
}

fn parse_double(value: &str) -> f64 {
    // SAFETY: the argument is a NUL-terminated string that lives for the call.
    unsafe { strtod(c_text(value).as_ptr(), std::ptr::null_mut()) }
}

fn g17(value: f64) -> String {
    let mut buffer = [0 as c_char; 64];
    // SAFETY: the buffer is 64 bytes, more than %.17g of any double needs, and snprintf
    // writes at most that many with a terminating NUL.
    unsafe {
        snprintf(buffer.as_mut_ptr(), buffer.len(), c"%.17g".as_ptr(), value);
        CStr::from_ptr(buffer.as_ptr()).to_string_lossy().into_owned()
    }
}

// The protocol's solver-independent option names, in HiGHS terms.
fn native_name(name: &str) -> &str {
    match name {
        "seed" => "random_seed",
        "rel_gap" => "mip_rel_gap",
        "abs_gap" => "mip_abs_gap",
        _ => name,
    }
}

fn set_option(highs: &mut Highs, protocol_name: &str, value: &str) -> bool {
    let name = native_name(protocol_name);
    let mut option_type = HighsOptionType::kBool;
    if highs.get_option_type(name, &mut option_type) != HighsStatus::kOk {
        return false;
    }
    let status = match option_type {
        HighsOptionType::kBool => highs.set_option_value(name, value == "true" || value == "on" || value == "1"),
        HighsOptionType::kInt => highs.set_option_value(name, parse_int(value) as HighsInt),
        HighsOptionType::kDouble => highs.set_option_value(name, parse_double(value)),
        HighsOptionType::kString => highs.set_option_value(name, value),
    };
    status == HighsStatus::kOk
}

fn is_mip(highs: &Highs, num_col: HighsInt) -> bool {
    let integrality = &highs.get_lp().integrality_;
    (0..num_col as usize).any(|col| integrality.get(col).is_some_and(|&kind| kind != HighsVarType::kContinuous))
}

struct Worker {
    // The thread pool is process-wide and fixed once started: HiGHS refuses to run with
    // another thread count until it is reset. A request without the option leaves the
    // choice to HiGHS, which is a size of its own.
    scheduler_threads: i64,
}

impl Worker {
    fn solve(&mut self, path: &str, options: &[(String, String)]) -> String {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", false);
        let mut threads: i64 = 0;
        for (name, value) in options {
            if name == "threads" {
                threads = parse_int(value) as HighsInt as i64;
            }
        }
        if self.scheduler_threads != -1 && self.scheduler_threads != threads {
            Highs::reset_global_scheduler(true);
        }
        self.scheduler_threads = threads;
        for (name, value) in options {
            if !set_option(&mut highs, name, value) {
                return format!("status=error reason=bad-option:{name}");
            }
        }
        if highs.read_model(path) == HighsStatus::kError {
            return "status=error reason=read-model".to_string();
        }
        let run_status = highs.run();
        let model_status = *highs.get_model_status();
        let num_col = highs.get_lp().num_col_;

        let status = match model_status {
            HighsModelStatus::kOptimal => "optimal",
            HighsModelStatus::kInfeasible => "infeasible",
            HighsModelStatus::kUnboundedOrInfeasible => "infeasible_or_unbounded",
            HighsModelStatus::kUnbounded => "unbounded",
            HighsModelStatus::kObjectiveBound
            | HighsModelStatus::kObjectiveTarget
            | HighsModelStatus::kTimeLimit
            | HighsModelStatus::kIterationLimit
            | HighsModelStatus::kSolutionLimit
            | HighsModelStatus::kInterrupt
            | HighsModelStatus::kMemoryLimit
            | HighsModelStatus::kUnknown => "limit",
            _ => "error",
        };
        let mut out = format!("status={status}");
        if status == "error" {
            out += &format!(" reason=model-status-{}-run-{}", model_status as i32, run_status as i32);
        }

        let info = highs.get_info();
        let solution = highs.get_solution();
        let has_point = (status == "optimal" || status == "limit")
            && info.primal_solution_status == kSolutionStatusFeasible
            && solution.col_value.len() >= num_col as usize;
        if has_point {
            out += &format!(" objective={}", g17(info.objective_function_value));
        }
        if status == "optimal" || status == "limit" {
            if is_mip(&highs, num_col) {
                out += &format!(" dual_bound={}", g17(info.mip_dual_bound));
            } else if status == "optimal" && has_point {
                // An LP solved to optimality claims its objective as the bound.
                out += &format!(" dual_bound={}", g17(info.objective_function_value));
            }
        }
        if has_point {
            out += " x=";
            let x: Vec<String> = solution.col_value[..num_col as usize].iter().map(|&value| g17(value)).collect();
            out += &x.join(",");
        }
        out
    }
}

fn main() {
    let mut worker = Worker { scheduler_threads: -1 };
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let mut tokens = line.split_whitespace();
        let verb = tokens.next().unwrap_or("");
        let id = tokens.next().unwrap_or("");
        let path = tokens.next().unwrap_or("");
        let reply = if verb != "solve" || path.is_empty() {
            format!("done {} status=error reason=bad-request", if id.is_empty() { "?" } else { id })
        } else {
            let options: Vec<(String, String)> = tokens
                .filter_map(|token| token.split_once('='))
                .map(|(name, value)| (name.to_string(), value.to_string()))
                .collect();
            format!("done {id} {}", worker.solve(path, &options))
        };
        if writeln!(stdout, "{reply}").and_then(|()| stdout.flush()).is_err() {
            break;
        }
    }
}
