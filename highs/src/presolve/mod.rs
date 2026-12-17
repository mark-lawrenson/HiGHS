//! Port of the C++ in `presolve`: see rust/PORTING.md.
#![forbid(unsafe_code)]

pub mod h_presolve;
pub mod h_presolve_aggregator;
pub mod h_presolve_analysis;
pub mod h_presolve_clique_table;
pub mod h_presolve_col_stuffing;
pub mod h_presolve_dependent;
pub mod h_presolve_dominated_cols;
pub mod h_presolve_dual_fixing;
pub mod h_presolve_enumeration;
pub mod h_presolve_fourier_motzkin;
pub mod h_presolve_implied_ints;
pub mod h_presolve_initial_sweep;
pub mod h_presolve_parallel_rows_and_cols;
pub mod h_presolve_probing;
pub mod h_presolve_probing_util;
pub mod h_presolve_sparsify;
pub mod h_presolve_strengthen_ineq;
pub mod h_presolve_test;
pub mod h_presolve_utils;
pub mod h_presolve_var_bnd_aggregation;
pub mod h_presolve_zero_cost_singleton;
pub mod highs_postsolve_stack;
pub mod highs_symmetry;
pub mod i_crash;
pub mod i_crash_util;
pub mod i_crash_x;
pub mod presolve_component;
pub mod presolve_timer;
