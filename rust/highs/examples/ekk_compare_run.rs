// Highs::run, presolve off, simplex, default scaling: prints the same line as
// rust/tools/ekk-compare/oracle_run.cpp; see ekk-compare.sh.
use highs::highs_api::highs::Highs;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    highs::parallel::highs_parallel::initialize_scheduler(1);
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&path);
    h.set_option_value("presolve", "off");
    h.set_option_value("solver", "simplex");
    h.set_option_value("less_infeasible_DSE_check", false);
    h.set_option_value("solve_relaxation", true);
    h.run();
    let sol = h.get_solution();
    let (mut hc, mut hd) = (0u64, 0u64);
    for v in &sol.col_value { hc = hc.wrapping_mul(1000003) ^ v.to_bits(); }
    for v in &sol.row_dual { hd = hd.wrapping_mul(1000003) ^ v.to_bits(); }
    let info = h.get_info();
    println!(
        "col {:016x} dual {:016x} {} iters {} obj {:016x}",
        hc,
        hd,
        h.model_status_to_string(*h.get_model_status()),
        info.simplex_iteration_count,
        info.objective_function_value.to_bits()
    );
}
