//! HiGHS's own test suite (`check/` in this repository), ported to Rust.
//! One module per C++ file, one #[test] per Catch2 TEST_CASE: see PORTING.md.
#![forbid(unsafe_code)]
#![allow(non_snake_case, dead_code, unused_variables, unused_mut, unused_imports, clippy::all)]

/// The path of a file in `check/instances`.
pub fn instance(name: &str) -> String {
    check_file(&format!("instances/{name}"))
}

fn check_file(name: &str) -> String {
    format!("{}/../check/{name}", env!("CARGO_MANIFEST_DIR"))
}

mod avgas;
mod special_lps;
mod test_alien_basis;
mod test_basis;
mod test_basis_solves;
mod test_callbacks;
mod test_check_solution;
mod test_crossover;
mod test_dualize;
mod test_ekk;
mod test_factor;
mod test_filereader;
mod test_h_set;
mod test_hi_pdlp;
mod test_highs_c_double;
mod test_highs_external_deps;
mod test_highs_g_fk_solve;
mod test_highs_hash;
mod test_highs_hessian;
mod test_highs_integers;
mod test_highs_model;
mod test_highs_parallel;
mod test_highs_rb_tree;
mod test_highs_sparse_matrix;
mod test_highs_version;
mod test_hipo;
mod test_i_crash;
mod test_io;
mod test_iis;
mod test_info;
mod test_ipm;
mod test_ipx;
mod test_logging;
mod test_lp_file_format;
mod test_lp_modification;
mod test_lp_orientation;
mod test_lp_solvers;
mod test_lp_validation;
mod test_mip_solver;
mod test_model_properties;
mod test_multi_objective;
mod test_names;
mod test_options;
mod test_pdlp;
mod test_presolve;
mod test_presolve_rules;
mod test_qp_oracle;
mod test_qp_solver;
mod test_ranging;
mod test_rays;
mod test_run_data;
mod test_semi_variables;
mod test_setup;
mod test_solver_select;
mod test_sort;
mod test_sparse_graph_utils;
mod test_special_lps;
mod test_symmetry;
mod test_throw;
mod test_tsp_solver;
mod test_user_scale;
