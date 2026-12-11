// HEkk::solve called directly (presolve and scaling off): prints hashes of the
// primal values and row duals, the bits of the objective, the status and the
// iterations. Compare with rust/tools/ekk-compare/oracle_solve.cpp; see ekk-compare.sh.
use highs::highs_api::highs::Highs;
use highs::lp_data::highs_lp_solver_object::HighsLpSolverObject;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    highs::parallel::highs_parallel::initialize_scheduler(1);
    let mut h = Highs::new();
    h.options_.output_flag = false;
    h.read_model(&path);
    h.options_.simplex_scale_strategy = 0;
    h.options_.less_infeasible_DSE_check = false;
    let Highs { model_, basis_, solution_, info_, ekk_instance_, callback_, options_, timer_, .. } = &mut h;
    let mut so = HighsLpSolverObject::new(&mut model_.lp_, basis_, solution_, info_, ekk_instance_, callback_, options_, timer_);
    let ekk = so.ekk_instance();
    ekk.move_lp(&mut so);
    let st = ekk.solve(false);
    let sol = ekk.get_solution();
    let (mut hc, mut hd) = (0u64, 0u64);
    for v in &sol.col_value { hc = hc.wrapping_mul(1000003) ^ v.to_bits(); }
    for v in &sol.row_dual { hd = hd.wrapping_mul(1000003) ^ v.to_bits(); }
    let mut o = highs::util::highs_c_double::HighsCDouble::from(ekk.lp_.offset_);
    for j in 0..ekk.lp_.num_col_ as usize { o += highs::util::highs_c_double::HighsCDouble::from(ekk.lp_.col_cost_[j]) * sol.col_value[j]; }
    print!("col {:016x} dual {:016x} lpobj {:016x} ", hc, hd, f64::from(o).to_bits());
    println!(
        "status {:?} model {:?} iters {} obj {:016x}",
        st, ekk.model_status_, ekk.iteration_count_, ekk.info_.primal_objective_value.to_bits()
    );
}
