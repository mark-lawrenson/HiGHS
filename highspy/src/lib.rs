//! `highspy._core` on the Rust solver: a port of `reference/highs_bindings.cpp`.
//!
//! Each pybind11 class `X` of the reference is a `#[pyclass(name = "X")]` here, with
//! the same attribute and method names, so the unchanged Python package in
//! `highspy/` runs on it. Solver data classes wrap the Rust type in `inner`.

use pyo3::prelude::*;

mod cb;
mod enums;
mod highs;
mod highs_more;
mod types;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    enums::register(m)?;
    types::register(m)?;
    highs::register(m)?;
    cb::register(m)?;
    Ok(())
}
