//! mip-torture worker for the Rust port of HiGHS: a persistent process that solves one
//! MPS file per request line. A port of mip-torture's `workers/highs-shim/shim.cpp`
//! to the Rust `Highs` API, with the same options, statuses, fields and number text.
//!
//! Protocol (one line each way, see mip-torture's crates/mip-torture/src/protocol.rs):
//!   -> solve <id> <mps-path> [option=value ...]
//!   <- done <id> status=<s> [objective=<g>] [dual_bound=<g>] [x=<g>,<g>,...]
//! With MT_WORK_COUNTERS set, as the shim, the reply also carries nodes=, lp_iterations=,
//! ipm_iterations= and crossover_iterations= after the status.
//! Options are time_limit, threads, seed, rel_gap, abs_gap, or any HiGHS option name.
//!
//! Everything this process prints is untrusted input to the harness.

#![forbid(unsafe_code)]

use std::io::{BufRead, Write};

use highs::highs_api::highs::Highs;
use highs::io::highs_io::c_format_g;
use highs::lp_data::h_const::{HighsModelStatus, HighsOptionType, HighsVarType, kSolutionStatusFeasible};
use highs::lp_data::highs_options::c_atof;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

// Like base-10 strtoll, stop at the first non-digit and saturate on overflow.
fn parse_int(value: &str) -> i64 {
    let value = value.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']);
    let sign = if value.starts_with('-') { -1 } else { 1 };
    let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
    digits.bytes().take_while(u8::is_ascii_digit).fold(0i64, |n, b| n.saturating_mul(10).saturating_add(sign * i64::from(b - b'0')))
}

fn parse_double(value: &str) -> f64 {
    let value = value.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']);
    let unsigned = value.strip_prefix(['+', '-']).unwrap_or(value);
    let magnitude = if let Some(hex) = unsigned.strip_prefix("0x").or_else(|| unsigned.strip_prefix("0X")) {
        hex_float(hex)
    } else if unsigned.get(..4).is_some_and(|s| s.eq_ignore_ascii_case("nan(")) {
        // glibc interprets a numeric NaN payload as an unsigned C integer.
        let payload = unsigned[4..].split_once(')').map_or("", |(s, _)| s);
        let (digits, radix) = match payload.strip_prefix("0x").or_else(|| payload.strip_prefix("0X")) {
            Some(hex) => (hex, 16),
            None if payload.starts_with('0') => (payload, 8),
            None => (payload, 10),
        };
        let bits = if digits.chars().all(|c| c.is_digit(radix)) && !digits.is_empty() {
            u64::from_str_radix(digits, radix).unwrap_or(u64::MAX)
        } else {
            0
        };
        f64::from_bits(f64::NAN.to_bits() | (bits & ((1 << 51) - 1)))
    } else {
        return c_atof(value);
    };
    if value.starts_with('-') { -magnitude } else { magnitude }
}

// strtod also accepts hexadecimal significands, with an optional binary exponent.
fn hex_float(hex: &str) -> f64 {
    let mut significand = 0u64;
    let mut scale = 0i64;
    let mut fraction = false;
    let mut sticky = false;
    for (i, c) in hex.char_indices() {
        if c == '.' && !fraction {
            fraction = true;
        } else if let Some(digit) = c.to_digit(16) {
            if fraction {
                scale -= 4;
            }
            if significand < 1 << 60 {
                significand = (significand << 4) | u64::from(digit);
            } else {
                scale += 4;
                sticky |= digit != 0;
            }
        } else {
            let suffix = &hex[i + c.len_utf8()..];
            if matches!(c, 'p' | 'P') && !suffix.starts_with(char::is_whitespace) {
                scale = scale.saturating_add(parse_int(suffix));
            }
            break;
        }
    }
    let top = 63 - i64::from(significand.leading_zeros());
    let exponent = scale.saturating_add(top);
    if significand == 0 || exponent < -1075 {
        return 0.0;
    }
    if exponent > 1023 {
        return f64::INFINITY;
    }
    // Align the leading bit at bit 63. Subnormals have fewer than 53 bits;
    // round directly at their spacing so halfway cases are rounded only once.
    let aligned = u128::from(significand) << (63 - top);
    let shift = 11 + (-1022 - exponent).max(0);
    let mut rounded = (aligned >> shift) as u64;
    let half = 1u128 << (shift - 1);
    let remainder = aligned & (2 * half - 1);
    if remainder > half || (remainder == half && (sticky || rounded & 1 != 0)) {
        rounded += 1;
    }
    // Adding the implicit leading bit also carries rounding into the exponent.
    f64::from_bits((((exponent + 1022).max(0) as u64) << 52) + rounded)
}

fn g17(value: f64) -> String {
    c_format_g(value, 17)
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
    // `MT_WORK_COUNTERS`, read once as the shim's static
    work_counters: bool,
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

        if self.work_counters {
            let mut nodes: i64 = 0;
            if highs.get_info_value("mip_node_count", &mut nodes) == HighsStatus::kOk && nodes >= 0 {
                out += &format!(" nodes={nodes}");
            }
            // HiGHS puts the total LP iterations of a MIP in this counter.
            for (info, field) in [
                ("simplex_iteration_count", "lp_iterations"),
                ("ipm_iteration_count", "ipm_iterations"),
                ("crossover_iteration_count", "crossover_iterations"),
            ] {
                let mut iterations: HighsInt = 0;
                if highs.get_info_value(info, &mut iterations) == HighsStatus::kOk && iterations >= 0 {
                    out += &format!(" {field}={iterations}");
                }
            }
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
    let mut worker = Worker { scheduler_threads: -1, work_counters: std::env::var_os("MT_WORK_COUNTERS").is_some() };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_numbers_use_the_longest_valid_prefix() {
        assert_eq!(parse_int("+012.5"), 12);
        assert_eq!(parse_int("--1"), 0);
        assert_eq!(parse_int("9223372036854775808"), i64::MAX);
        assert_eq!(parse_int("-9223372036854775809"), i64::MIN);
        assert_eq!(parse_double("-.5e+"), -0.5);
        assert_eq!(parse_double("+1.25E2\0x"), 125.0);
        assert_eq!(parse_double("-1e-500").to_bits(), (-0.0_f64).to_bits());
        assert_eq!(parse_double("-INF"), f64::NEG_INFINITY);
        assert_eq!(parse_double("-NaN(0x2a)").to_bits(), 0xfff8_0000_0000_002a);
    }

    #[test]
    fn hex_options_round_once_to_nearest_even() {
        assert_eq!(parse_double("-0X1.8p+2tail"), -6.0);
        assert_eq!(parse_double("0x1.00000000000008"), 1.0);
        assert_eq!(parse_double("0x1.00000000000008001"), 1.0 + f64::EPSILON);
        assert_eq!(parse_double("0x1p-1075").to_bits(), 0);
        assert_eq!(parse_double("0x1.8p-1074").to_bits(), 2);
        assert_eq!(parse_double("0x1.fffffffffffff8p1023"), f64::INFINITY);
    }

    #[test]
    fn solution_numbers_match_precision_17_general_format() {
        assert_eq!(g17(-0.0), "-0");
        assert_eq!(g17(0.1), "0.10000000000000001");
        assert_eq!(g17(1.0 + 1.0 / 131072.0), "1.0000076293945312");
        assert_eq!(g17(1.0 + 3.0 / 131072.0), "1.0000228881835938");
        assert_eq!(g17(0.0001), "0.0001");
        assert_eq!(g17(1e-5), "1.0000000000000001e-05");
        assert_eq!(g17(1e16), "10000000000000000");
        assert_eq!(g17(1e17), "1e+17");
        assert_eq!(g17(f64::from_bits(1)), "4.9406564584124654e-324");
        assert_eq!(g17(f64::MAX), "1.7976931348623157e+308");
    }
}
