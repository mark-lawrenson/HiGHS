//! HiGHS in Rust: a faithful port of the C++ solver at PORT_BASE. See PORTING.md.
#![forbid(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals, dead_code, unused_variables, unused_mut, unused_imports, clippy::all)]

#[forbid(unsafe_code)]
pub mod ext;
#[forbid(unsafe_code)]
pub mod highs_api;
#[forbid(unsafe_code)]
pub mod io;
pub mod ipm;
#[forbid(unsafe_code)]
pub mod lp_data;
pub mod mip;
#[forbid(unsafe_code)]
pub mod model;
#[forbid(unsafe_code)]
pub mod parallel;
#[forbid(unsafe_code)]
pub mod pdlp;
#[forbid(unsafe_code)]
pub mod presolve;
#[forbid(unsafe_code)]
pub mod qpsolver;
#[forbid(unsafe_code)]
pub mod simplex;
pub mod util;
