//! The Rust side of rust/tools/diff.sh: solves one model and prints what diff.sh
//! compares, one key=value per line, exactly as rust/tools/probe.cpp does for the C++.
//!   highs-rs-probe <model> [option=value ...]

use highs::highs_api::highs::Highs;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

fn real(key: &str, value: f64) {
    // The C++ prints %.17g; Rust's shortest round-trip text differs in form, so diff.sh
    // compares the bits and shows the decimal only to people.
    println!("{key}={value:e} {:016x}", value.to_bits());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: highs-rs-probe <model> [option=value ...]");
        std::process::exit(2);
    }
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", false);
    highs.set_option_value("threads", 1 as HighsInt);
    for arg in &args[2..] {
        let Some((name, value)) = arg.split_once('=') else { std::process::exit(2) };
        if highs.set_option_value(name, value) != HighsStatus::kOk {
            println!("error=bad-option:{name}");
            std::process::exit(1);
        }
    }
    if highs.read_model(&args[1]) == HighsStatus::kError {
        println!("error=read-model");
        std::process::exit(1);
    }
    let run_status = highs.run();
    let info = highs.get_info();
    println!("run_status={}", run_status as i32);
    println!("model_status={}", highs.model_status_to_string(*highs.get_model_status()));
    println!("primal_solution_status={}", info.primal_solution_status);
    real("objective", info.objective_function_value);
    real("mip_dual_bound", info.mip_dual_bound);
    println!("simplex_iterations={}", info.simplex_iteration_count);
    println!("ipm_iterations={}", info.ipm_iteration_count);
    println!("crossover_iterations={}", info.crossover_iteration_count);
    println!("pdlp_iterations={}", info.pdlp_iteration_count);
    println!("qp_iterations={}", info.qp_iteration_count);
    println!("mip_nodes={}", info.mip_node_count);
}
