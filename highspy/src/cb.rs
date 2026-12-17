//! The `cb` submodule (reference lines 1812-1891) and the callback methods of
//! `_Highs` (reference lines 940-990 and 1574-1584).
//!
//! The Python callback gets fresh `HighsCallbackOutput` and `HighsCallbackInput`
//! objects holding copies of the solver's data; what the callback sets in the
//! input (interrupt, user solution) is copied back when it returns. A Python
//! exception raised by the callback unwinds the solve as the C++ exception does
//! (`resume_unwind` with a `CallbackError` payload): inside `optimizeModel` the
//! solver catches it and returns `kError` with `kSolveError`; elsewhere it leaves
//! `run`, where `callback_error` turns the payload back into the Python exception.

use std::any::Any;

use highs::lp_data::h_const::HighsLogType;
use highs::lp_data::highs_callback::{HighsCallbackInput, HighsCallbackOutput};
use highs::lp_data::highs_status::HighsStatus;
use numpy::PyArray1;
use numpy::ndarray::ArrayView1;
use numpy::{Element, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyWeakrefReference};

use crate::highs::PyHighs;

/// `HighsCallbackType` members in the reference's order; the first name of a
/// value is its `name`, as in pybind11.
const MEMBERS: [(&str, i32); 16] = [
    ("kCallbackMin", 0),
    ("kCallbackLogging", 0),
    ("kCallbackSimplexInterrupt", 1),
    ("kCallbackIpmInterrupt", 2),
    ("kCallbackMipSolution", 3),
    ("kCallbackMipImprovingSolution", 4),
    ("kCallbackMipLogging", 5),
    ("kCallbackMipInterrupt", 6),
    ("kCallbackMipGetCutPool", 7),
    ("kCallbackMipDefineLazyConstraints", 8),
    ("kCallbackMipUserSolution", 9),
    ("kHighsCallbackQpFirstFeasiblePoint", 10),
    ("kHighsCallbackQpInterrupt", 11),
    ("kCallbackPdlpInterrupt", 12),
    ("kCallbackMax", 12),
    ("kNumCallbackType", 13),
];

/// A `py::enum_` without `py::arithmetic`: any int value is accepted.
#[pyclass(name = "HighsCallbackType", module = "highspy._core.cb", from_py_object)]
#[derive(Clone)]
pub struct PyHighsCallbackType {
    value: i32,
}

#[pymethods]
impl PyHighsCallbackType {
    #[new]
    fn new(value: i32) -> Self {
        Self { value }
    }

    #[getter]
    fn name(&self) -> &'static str {
        MEMBERS.iter().find(|(_, v)| *v == self.value).map_or("???", |(n, _)| n)
    }

    #[getter]
    fn value(&self) -> i32 {
        self.value
    }

    fn __int__(&self) -> i32 {
        self.value
    }

    fn __index__(&self) -> i32 {
        self.value
    }

    fn __hash__(&self) -> isize {
        self.value as isize
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if other.is_none() {
            return Ok(false);
        }
        PyAnyMethods::eq(self.value.into_pyobject(other.py())?.as_any(), other)
    }

    fn __ne__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(!self.__eq__(other)?)
    }

    fn __repr__(&self) -> String {
        format!("<HighsCallbackType.{}: {}>", self.name(), self.value)
    }

    fn __str__(&self) -> String {
        format!("HighsCallbackType.{}", self.name())
    }

    fn __getstate__(&self) -> i32 {
        self.value
    }

    fn __setstate__(&mut self, state: i32) {
        self.value = state;
    }

    fn __getnewargs__(&self) -> (i32,) {
        (self.value,)
    }
}

/// A writeable array over `data`, kept alive by `owner`, as `make_readonly_ptr`.
/// `data` must live in `owner` and keep its buffer while `owner` lives.
fn view<'py, T: Element>(owner: Bound<'py, PyAny>, data: &[T]) -> Bound<'py, PyArray1<T>> {
    // SAFETY: the buffer belongs to a Vec inside the Python object `owner`, which
    // the array keeps alive; those Vecs are only changed in place (see repairSolution).
    unsafe { PyArray1::borrow_from_array(&ArrayView1::from(data), owner) }
}

fn status(py: Python<'_>, s: HighsStatus) -> PyResult<Py<PyAny>> {
    let name = match s {
        HighsStatus::kError => "kError",
        HighsStatus::kOk => "kOk",
        HighsStatus::kWarning => "kWarning",
    };
    Ok(py.import("highspy._core")?.getattr("HighsStatus")?.getattr(name)?.unbind())
}

const LOG_TYPES: [(HighsLogType, &str); 5] = [
    (HighsLogType::kInfo, "kInfo"),
    (HighsLogType::kDetailed, "kDetailed"),
    (HighsLogType::kVerbose, "kVerbose"),
    (HighsLogType::kWarning, "kWarning"),
    (HighsLogType::kError, "kError"),
];

fn to_int(obj: &Bound<'_, PyAny>) -> PyResult<i64> {
    match obj.extract::<i64>() {
        Ok(v) => Ok(v),
        Err(e) => obj.call_method0("__int__").and_then(|v| v.extract()).map_err(|_| e),
    }
}

#[pyclass(name = "HighsCallbackOutput", module = "highspy._core.cb")]
pub struct PyHighsCallbackOutput {
    pub inner: HighsCallbackOutput,
}

#[pymethods]
impl PyHighsCallbackOutput {
    #[new]
    fn new() -> Self {
        Self { inner: HighsCallbackOutput::default() }
    }

    #[getter]
    fn get_log_type(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let name = LOG_TYPES.iter().find(|(t, _)| *t == self.inner.log_type).unwrap().1;
        Ok(py.import("highspy._core")?.getattr("HighsLogType")?.getattr(name)?.unbind())
    }
    #[setter]
    fn set_log_type(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = to_int(value)?;
        self.inner.log_type = LOG_TYPES
            .iter()
            .find(|(t, _)| *t as i64 == v)
            .ok_or_else(|| PyValueError::new_err(format!("invalid HighsLogType {v}")))?
            .0;
        Ok(())
    }

    #[getter]
    fn get_running_time(&self) -> f64 {
        self.inner.running_time
    }
    #[setter]
    fn set_running_time(&mut self, v: f64) {
        self.inner.running_time = v;
    }
    #[getter]
    fn get_simplex_iteration_count(&self) -> i32 {
        self.inner.simplex_iteration_count
    }
    #[setter]
    fn set_simplex_iteration_count(&mut self, v: i32) {
        self.inner.simplex_iteration_count = v;
    }
    #[getter]
    fn get_ipm_iteration_count(&self) -> i32 {
        self.inner.ipm_iteration_count
    }
    #[setter]
    fn set_ipm_iteration_count(&mut self, v: i32) {
        self.inner.ipm_iteration_count = v;
    }
    #[getter]
    fn get_pdlp_iteration_count(&self) -> i32 {
        self.inner.pdlp_iteration_count
    }
    #[setter]
    fn set_pdlp_iteration_count(&mut self, v: i32) {
        self.inner.pdlp_iteration_count = v;
    }
    #[getter]
    fn get_objective_function_value(&self) -> f64 {
        self.inner.objective_function_value
    }
    #[setter]
    fn set_objective_function_value(&mut self, v: f64) {
        self.inner.objective_function_value = v;
    }
    #[getter]
    fn get_mip_node_count(&self) -> i64 {
        self.inner.mip_node_count
    }
    #[setter]
    fn set_mip_node_count(&mut self, v: i64) {
        self.inner.mip_node_count = v;
    }
    #[getter]
    fn get_mip_primal_bound(&self) -> f64 {
        self.inner.mip_primal_bound
    }
    #[setter]
    fn set_mip_primal_bound(&mut self, v: f64) {
        self.inner.mip_primal_bound = v;
    }
    #[getter]
    fn get_mip_dual_bound(&self) -> f64 {
        self.inner.mip_dual_bound
    }
    #[setter]
    fn set_mip_dual_bound(&mut self, v: f64) {
        self.inner.mip_dual_bound = v;
    }
    #[getter]
    fn get_mip_gap(&self) -> f64 {
        self.inner.mip_gap
    }
    #[setter]
    fn set_mip_gap(&mut self, v: f64) {
        self.inner.mip_gap = v;
    }
    #[getter]
    fn get_cutpool_num_col(&self) -> i32 {
        self.inner.cutpool_num_col
    }
    #[setter]
    fn set_cutpool_num_col(&mut self, v: i32) {
        self.inner.cutpool_num_col = v;
    }
    #[getter]
    fn get_cutpool_num_cut(&self) -> i32 {
        self.inner.cutpool_num_cut
    }
    #[setter]
    fn set_cutpool_num_cut(&mut self, v: i32) {
        self.inner.cutpool_num_cut = v;
    }

    #[getter]
    fn mip_solution<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf.clone().into_any(), &slf.borrow().inner.mip_solution)
    }
    #[getter]
    fn cutpool_start<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<i32>> {
        view(slf.clone().into_any(), &slf.borrow().inner.cutpool_start)
    }
    #[getter]
    fn cutpool_index<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<i32>> {
        view(slf.clone().into_any(), &slf.borrow().inner.cutpool_index)
    }
    #[getter]
    fn cutpool_value<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf.clone().into_any(), &slf.borrow().inner.cutpool_value)
    }
    #[getter]
    fn cutpool_lower<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf.clone().into_any(), &slf.borrow().inner.cutpool_lower)
    }
    #[getter]
    fn cutpool_upper<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf.clone().into_any(), &slf.borrow().inner.cutpool_upper)
    }
}

#[pyclass(name = "HighsCallbackInput", module = "highspy._core.cb")]
pub struct PyHighsCallbackInput {
    pub inner: HighsCallbackInput,
}

/// A numpy array of `T` (the `dense_array_t<T>` argument of the reference, which
/// converts with `forcecast`).
fn dense<T: Element + Copy>(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, T::get_dtype(py)))?;
    let arr: PyReadonlyArrayDyn<'_, T> = arr.extract()?;
    Ok(arr.as_array().iter().copied().collect())
}

#[pymethods]
impl PyHighsCallbackInput {
    #[new]
    fn new() -> Self {
        Self { inner: HighsCallbackInput::default() }
    }

    #[getter]
    fn get_user_interrupt(&self) -> bool {
        self.inner.user_interrupt
    }
    #[setter]
    fn set_user_interrupt(&mut self, v: bool) {
        self.inner.user_interrupt = v;
    }
    #[getter]
    fn get_user_has_solution(&self) -> bool {
        self.inner.user_has_solution
    }
    #[setter]
    fn set_user_has_solution(&mut self, v: bool) {
        self.inner.user_has_solution = v;
    }

    #[getter]
    fn user_solution<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        view(slf.clone().into_any(), &slf.borrow().inner.user_solution)
    }

    /// `setSolution(value)` or `setSolution(index, value)`.
    #[pyo3(name = "setSolution", signature = (*args))]
    fn set_solution(&mut self, py: Python<'_>, args: Vec<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let s = match args.as_slice() {
            [value] => {
                let value = dense::<f64>(py, value)?;
                self.inner.set_solution(value.len() as i32, &value)
            }
            [index, value] => {
                let index = dense::<i32>(py, index)?;
                let value = dense::<f64>(py, value)?;
                if index.len() == value.len() {
                    self.inner.set_solution_by_index(index.len() as i32, &index, &value)
                } else {
                    HighsStatus::kError
                }
            }
            _ => return Err(PyTypeError::new_err("setSolution(): incompatible function arguments")),
        };
        status(py, s)
    }

    #[pyo3(name = "repairSolution")]
    fn repair_solution_py(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // Keep the buffer that arrays from `user_solution` point at: the solver
        // replaces the Vec, where the C++ assigns into the vector.
        let kept = self.inner.user_solution.clone();
        let mut kept = std::mem::replace(&mut self.inner.user_solution, kept);
        let s = self.inner.repair_solution();
        if kept.len() == self.inner.user_solution.len() {
            kept.copy_from_slice(&self.inner.user_solution);
            self.inner.user_solution = kept;
        } else {
            // Arrays may still point into it.
            std::mem::forget(kept);
        }
        status(py, s)
    }
}

/// The payload of the unwind that carries a Python exception out of a callback.
pub struct CallbackError(pub PyErr);

/// The Python exception for a panic that unwound out of a solve: the callback's
/// own exception, or a PanicException for any other panic.
pub fn callback_error(payload: Box<dyn Any + Send>) -> PyErr {
    match payload.downcast::<CallbackError>() {
        Ok(e) => e.0,
        Err(payload) => pyo3::panic::PanicException::new_err(
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic from Rust code".to_string()),
        ),
    }
}

/// `f`, with a Python exception from a callback it ran (a logging callback)
/// raised again here, as pybind11 does.
fn unwind<R>(f: impl FnOnce() -> R) -> PyResult<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(callback_error)
}

/// The user data as the reference holds it: a borrowed handle. A weak reference
/// where the object allows one (`highspy.Highs` passes itself, which a strong
/// reference would keep alive forever); a strong one otherwise.
enum UserData {
    Weak(Py<PyWeakrefReference>),
    Strong(Py<PyAny>),
}

#[pymethods]
impl PyHighs {
    #[pyo3(name = "setCallback", signature = (callback, data))]
    fn py_set_callback(&self, py: Python<'_>, callback: Option<Bound<'_, PyAny>>, data: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let s = match callback {
            None => self.with(py, |h| h.set_c_callback(None))?,
            Some(f) => {
                if !f.is_callable() {
                    return Err(PyTypeError::new_err("setCallback(): incompatible function arguments"));
                }
                let f = f.unbind();
                let data = match PyWeakrefReference::new(&data) {
                    Ok(w) => UserData::Weak(w.unbind()),
                    Err(_) => UserData::Strong(data.unbind()),
                };
                self.with(py, move |h| {
                    h.set_callback(move |kind, message, out, input| {
                        Python::attach(|py| {
                            if let Err(e) = call(py, &f, &data, kind, message, out, input) {
                                std::panic::resume_unwind(Box::new(CallbackError(e)));
                            }
                        })
                    })
                })?
            }
        };
        status(py, s)
    }

    #[pyo3(name = "startCallback")]
    fn py_start_callback(&self, py: Python<'_>, callback_type: PyRef<'_, PyHighsCallbackType>) -> PyResult<Py<PyAny>> {
        let kind = callback_type.value;
        drop(callback_type);
        let s = self.with(py, |h| unwind(|| h.start_callback(kind)))??;
        status(py, s)
    }

    #[pyo3(name = "stopCallback")]
    fn py_stop_callback(&self, py: Python<'_>, callback_type: PyRef<'_, PyHighsCallbackType>) -> PyResult<Py<PyAny>> {
        let kind = callback_type.value;
        drop(callback_type);
        let s = self.with(py, |h| unwind(|| h.stop_callback(kind)))??;
        status(py, s)
    }

    #[pyo3(name = "startCallbackInt")]
    fn py_start_callback_int(&self, py: Python<'_>, callback_type: i32) -> PyResult<Py<PyAny>> {
        let s = self.with(py, |h| unwind(|| h.start_callback(callback_type)))??;
        status(py, s)
    }

    #[pyo3(name = "stopCallbackInt")]
    fn py_stop_callback_int(&self, py: Python<'_>, callback_type: i32) -> PyResult<Py<PyAny>> {
        let s = self.with(py, |h| unwind(|| h.stop_callback(callback_type)))??;
        status(py, s)
    }
}

/// `fn(callbackType, msg, dataOut, dataIn, user_data)`, then what the callback
/// set in `dataIn` back into the solver's.
fn call(
    py: Python<'_>,
    f: &Py<PyAny>,
    data: &UserData,
    kind: i32,
    message: &str,
    out: &HighsCallbackOutput,
    input: &mut HighsCallbackInput,
) -> PyResult<()> {
    let data = match data {
        UserData::Weak(w) => w.bind(py).upgrade().map_or_else(|| py.None(), |o| o.unbind()),
        UserData::Strong(o) => o.clone_ref(py),
    };
    let py_out = Bound::new(py, PyHighsCallbackOutput { inner: out.clone() })?;
    let py_in = Bound::new(py, PyHighsCallbackInput { inner: input.clone() })?;
    f.call1(py, (kind, message, py_out, py_in.clone(), data))?;
    let back = py_in.borrow();
    input.user_interrupt = back.inner.user_interrupt;
    input.user_has_solution = back.inner.user_has_solution;
    input.user_solution.clone_from(&back.inner.user_solution);
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let sub = PyModule::new(py, "cb")?;
    sub.setattr("__doc__", "Callback interface submodule")?;
    sub.add_class::<PyHighsCallbackType>()?;
    sub.add_class::<PyHighsCallbackOutput>()?;
    sub.add_class::<PyHighsCallbackInput>()?;
    let ty = sub.getattr("HighsCallbackType")?;
    let members = PyDict::new(py);
    for (name, value) in MEMBERS {
        let v = Bound::new(py, PyHighsCallbackType { value })?;
        ty.setattr(name, &v)?;
        sub.setattr(name, &v)?;
        members.set_item(name, &v)?;
    }
    ty.setattr("__members__", members)?;
    m.add_submodule(&sub)?;
    py.import("sys")?.getattr("modules")?.set_item("highspy._core.cb", &sub)?;
    Ok(())
}
