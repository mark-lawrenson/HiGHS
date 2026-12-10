//! HiGHS in Rust: a faithful port of the C++ in this repository. See rust/PORTING.md.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals, dead_code, unused_variables, unused_mut, unused_imports, clippy::all)]

pub mod ext;
pub mod highs_api;
pub mod io;
pub mod ipm;
pub mod lp_data;
pub mod mip;
pub mod model;
pub mod parallel;
pub mod pdlp;
pub mod presolve;
pub mod qpsolver;
pub mod simplex;
pub mod util;
