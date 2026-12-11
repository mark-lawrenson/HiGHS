// HEkk::solve then get_ranging_data: prints a hash of each ranging record.
// Compare with rust/tools/ekk-compare/oracle_ranging.cpp; see ekk-compare.sh.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::HighsModelStatus;
use highs::lp_data::highs_lp_solver_object::HighsLpSolverObject;
use highs::lp_data::highs_ranging::{get_ranging_data, HighsRanging, HighsRangingRecord};

fn h(r: &HighsRangingRecord) -> u64 {
    let mut x = 0u64;
    for v in &r.value_ { x = x.wrapping_mul(1000003) ^ v.to_bits(); }
    for v in &r.objective_ { x = x.wrapping_mul(1000003) ^ v.to_bits(); }
    for v in &r.in_var_ { x = x.wrapping_mul(1000003) ^ (*v as i64 as u64); }
    for v in &r.ou_var_ { x = x.wrapping_mul(1000003) ^ (*v as i64 as u64); }
    x
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    highs::parallel::highs_parallel::initialize_scheduler(1);
    let mut hh = Highs::new();
    hh.options_.output_flag = false;
    hh.read_model(&path);
    hh.options_.simplex_scale_strategy = 0;
    hh.options_.less_infeasible_DSE_check = false;
    let Highs { model_, basis_, solution_, info_, ekk_instance_, callback_, options_, timer_, .. } = &mut hh;
    let mut so = HighsLpSolverObject::new(&mut model_.lp_, basis_, solution_, info_, ekk_instance_, callback_, options_, timer_);
    let ekk = so.ekk_instance();
    ekk.move_lp(&mut so);
    ekk.solve(false);
    so.model_status_ = ekk.model_status_;
    let sol = ekk.get_solution();
    let mut o = highs::util::highs_c_double::HighsCDouble::from(ekk.lp_.offset_);
    for j in 0..ekk.lp_.num_col_ as usize { o += highs::util::highs_c_double::HighsCDouble::from(ekk.lp_.col_cost_[j]) * sol.col_value[j]; }
    so.highs_info().objective_function_value = f64::from(o);
    let lp = so.lp();
    *lp = std::mem::take(&mut ekk.lp_);
    lp.is_moved_ = false;
    ekk.set_nla_pointers_for_lp_and_scale(lp);
    assert!(so.model_status_ == HighsModelStatus::kOptimal);
    let mut r = HighsRanging::default();
    get_ranging_data(&mut r, &mut so);
    println!("{:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
        h(&r.col_cost_up), h(&r.col_cost_dn), h(&r.col_bound_up), h(&r.col_bound_dn), h(&r.row_bound_up), h(&r.row_bound_dn));
}
