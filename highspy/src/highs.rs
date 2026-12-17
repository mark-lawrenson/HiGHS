//! The `_Highs` class (reference lines 1376-1585 and the helpers in lines 1-997).
//! Its methods are split over `highs.rs`, `highs_more.rs` and `cb.rs`
//! (multiple-pymethods).

use std::sync::{Mutex, MutexGuard};
use std::thread::{self, ThreadId};

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{HighsInfoType, HighsOptionType, HighsVarType};
use highs::lp_data::highs_iis::HighsIis;
use highs::lp_data::highs_options::OptionValue;
use highs::lp_data::highs_ranging::HighsRanging;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;
use numpy::{Element, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyTuple};

use crate::enums::{
    PyHighsInfoType, PyHighsModelStatus, PyHighsOptionType, PyHighsPresolveStatus, PyHighsStatus,
};
use crate::types::{
    PyHighsBasis, PyHighsHessian, PyHighsIis, PyHighsInfo, PyHighsLinearObjective, PyHighsLp, PyHighsModel,
    PyHighsObjectiveSolution, PyHighsOptions, PyHighsRanging, PyHighsSolution,
};

#[pyclass(name = "_Highs", module = "highspy._core", subclass)]
pub struct PyHighs {
    inner: Mutex<Highs>,
    /// The thread inside `run`, so that a callback calling back into this
    /// object gets an error instead of a deadlock.
    running: Mutex<Option<ThreadId>>,
}

impl PyHighs {
    /// Read or change the solver. Waits, without the GIL, while another thread
    /// runs a solve, as the C++ object would be shared. A call from inside this
    /// object's own solve (a callback) raises instead.
    pub fn with<R>(&self, py: Python<'_>, f: impl FnOnce(&mut Highs) -> R) -> PyResult<R> {
        let mut guard = self.lock(py)?;
        // Logging callbacks also fire outside solves; see `without_gil`.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut guard))).map_err(crate::cb::callback_error)
    }

    /// `with`, with the GIL released for the whole call: for `run` and other
    /// long solves (the reference uses `py::gil_scoped_release` on them).
    /// Callbacks reacquire the GIL themselves.
    pub fn without_gil<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Highs) -> R + Send) -> PyResult<R> {
        let mut guard = self.lock(py)?;
        *self.running.lock().unwrap() = Some(thread::current().id());
        let highs: &mut Highs = &mut guard;
        // A Python exception in a callback unwinds through the solver, as the C++
        // exception does; turn it back into that exception and clear `running`.
        let result = py.detach(move || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(highs))));
        *self.running.lock().unwrap() = None;
        result.map_err(crate::cb::callback_error)
    }

    fn lock(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, Highs>> {
        if *self.running.lock().unwrap() == Some(thread::current().id()) {
            return Err(PyRuntimeError::new_err(
                "a HiGHS callback cannot call methods of the Highs object that is solving",
            ));
        }
        // A guard cannot leave a GIL-free closure, so wait there until the solve
        // ends and take the lock with the GIL held. Another thread may win the
        // race; then wait again.
        loop {
            match self.inner.try_lock() {
                Ok(guard) => return Ok(guard),
                Err(std::sync::TryLockError::Poisoned(e)) => return Ok(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => py.detach(|| drop(self.inner.lock())),
            }
        }
    }
}

#[pymethods]
impl PyHighs {
    #[new]
    fn new() -> Self {
        Self { inner: Mutex::new(Highs::new()), running: Mutex::new(None) }
    }
}

// ---------------------------------------------------------------------------
// Conversions shared by highs.rs and highs_more.rs.

/// `dense_array_t<T>` (c_style | forcecast): any array-like, cast to `T` and
/// read in C order, as pybind11 reads the buffer.
pub(crate) fn array<T: Element + Copy>(obj: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, T>>() {
        if let Ok(s) = a.as_slice() {
            return Ok(s.to_vec());
        }
    }
    let py = obj.py();
    let a = py
        .import("numpy")?
        .call_method1("ascontiguousarray", (obj, numpy::dtype::<T>(py)))?
        .call_method0("ravel")?;
    let a: PyReadonlyArray1<'_, T> = a.extract()?;
    Ok(a.as_slice()?.to_vec())
}

/// A `HighsVarType` array: numpy passes it as `uint8`.
pub(crate) fn var_types(obj: &Bound<'_, PyAny>) -> PyResult<Vec<HighsVarType>> {
    array::<u8>(obj)?
        .into_iter()
        .map(|v| {
            HighsVarType::from_int(v as HighsInt)
                .ok_or_else(|| PyValueError::new_err(format!("{v} is not a HighsVarType")))
        })
        .collect()
}

pub(crate) fn st(status: HighsStatus) -> PyHighsStatus {
    PyHighsStatus::from(status)
}

pub(crate) fn np<'py, T: Element>(py: Python<'py>, v: Vec<T>) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_vec(py, v)
}

/// pybind11's answer when no overload takes the arguments.
pub(crate) fn no_overload(name: &str, args: &Bound<'_, PyTuple>) -> PyErr {
    let types: Vec<String> = args
        .iter()
        .map(|a| a.get_type().name().map(|n| n.to_string()).unwrap_or_default())
        .collect();
    PyTypeError::new_err(format!(
        "{name}(): incompatible function arguments. Invoked with types: _Highs, {}",
        types.join(", ")
    ))
}

fn is_numpy_bool(v: &Bound<'_, PyAny>) -> bool {
    v.get_type()
        .fully_qualified_name()
        .map(|n| n.to_string() == "numpy.bool_" || n.to_string() == "numpy.bool")
        .unwrap_or(false)
}

#[pymethods]
impl PyHighs {
    fn version(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |h| h.version())
    }
    #[pyo3(name = "versionMajor")]
    fn version_major(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.version_major())
    }
    #[pyo3(name = "versionMinor")]
    fn version_minor(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.version_minor())
    }
    #[pyo3(name = "versionPatch")]
    fn version_patch(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.version_patch())
    }
    fn githash(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |h| h.githash())
    }
    #[pyo3(name = "getThirdPartyNotice")]
    fn get_third_party_notice(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |h| h.get_third_party_notice())
    }
    fn clear(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.clear()))
    }
    #[pyo3(name = "clearModel")]
    fn clear_model(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.clear_model()))
    }
    #[pyo3(name = "clearSolver")]
    fn clear_solver(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.clear_solver()))
    }
    #[pyo3(name = "releaseMemory")]
    fn release_memory(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.release_memory()))
    }

    /// passModel(HighsModel), passModel(20 arrays and sizes), passModel(HighsLp),
    /// passModel(15 arrays and sizes).
    #[pyo3(name = "passModel", signature = (*args))]
    fn pass_model(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<PyHighsStatus> {
        let a = |i: usize| args.get_item(i);
        match args.len() {
            1 => {
                let x = a(0)?;
                if let Ok(m) = x.cast::<PyHighsModel>() {
                    let model = m.borrow().inner.clone();
                    return self.with(py, |h| st(h.pass_model(model)));
                }
                if let Ok(lp) = x.cast::<PyHighsLp>() {
                    let lp = lp.borrow().inner.clone();
                    return self.with(py, |h| st(h.pass_model(lp)));
                }
                Err(no_overload("passModel", args))
            }
            20 => {
                let i = |k: usize| -> PyResult<HighsInt> { a(k)?.extract() };
                let (num_col, num_row, num_nz, q_num_nz, a_format, q_format, sense) =
                    (i(0)?, i(1)?, i(2)?, i(3)?, i(4)?, i(5)?, i(6)?);
                let offset: f64 = a(7)?.extract()?;
                let d = |k: usize| -> PyResult<Vec<f64>> { array::<f64>(&a(k)?) };
                let n = |k: usize| -> PyResult<Vec<HighsInt>> { array::<HighsInt>(&a(k)?) };
                let (cost, cl, cu, rl, ru) = (d(8)?, d(9)?, d(10)?, d(11)?, d(12)?);
                let (ast, aix, av) = (n(13)?, n(14)?, d(15)?);
                let (qst, qix, qv) = (n(16)?, n(17)?, d(18)?);
                let integ = n(19)?;
                self.with(py, |h| {
                    st(h.pass_model_arrays(
                        num_col, num_row, num_nz, q_num_nz, a_format, q_format, sense, offset, &cost, &cl, &cu,
                        &rl, &ru, &ast, &aix, &av, &qst, &qix, &qv,
                        (!integ.is_empty()).then_some(&integ[..]),
                    ))
                })
            }
            15 => {
                let i = |k: usize| -> PyResult<HighsInt> { a(k)?.extract() };
                let (num_col, num_row, num_nz, a_format, sense) = (i(0)?, i(1)?, i(2)?, i(3)?, i(4)?);
                let offset: f64 = a(5)?.extract()?;
                let d = |k: usize| -> PyResult<Vec<f64>> { array::<f64>(&a(k)?) };
                let n = |k: usize| -> PyResult<Vec<HighsInt>> { array::<HighsInt>(&a(k)?) };
                let (cost, cl, cu, rl, ru) = (d(6)?, d(7)?, d(8)?, d(9)?, d(10)?);
                let (ast, aix, av) = (n(11)?, n(12)?, d(13)?);
                let integ = n(14)?;
                self.with(py, |h| {
                    st(h.pass_mip(
                        num_col, num_row, num_nz, a_format, sense, offset, &cost, &cl, &cu, &rl, &ru, &ast,
                        &aix, &av,
                        (!integ.is_empty()).then_some(&integ[..]),
                    ))
                })
            }
            _ => Err(no_overload("passModel", args)),
        }
    }

    /// passHessian(HighsHessian) and passHessian(dim, num_nz, format, start, index, value).
    #[pyo3(name = "passHessian", signature = (*args))]
    fn pass_hessian(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<PyHighsStatus> {
        match args.len() {
            1 => {
                let x = args.get_item(0)?;
                let Ok(q) = x.cast::<PyHighsHessian>() else {
                    return Err(no_overload("passHessian", args));
                };
                let q = q.borrow().inner.clone();
                self.with(py, |h| st(h.pass_hessian(q)))
            }
            6 => {
                let dim: HighsInt = args.get_item(0)?.extract()?;
                let num_nz: HighsInt = args.get_item(1)?.extract()?;
                let format: HighsInt = args.get_item(2)?.extract()?;
                let start = array::<HighsInt>(&args.get_item(3)?)?;
                let index = array::<HighsInt>(&args.get_item(4)?)?;
                let value = array::<f64>(&args.get_item(5)?)?;
                self.with(py, |h| st(h.pass_hessian_arrays(dim, num_nz, format, &start, &index, &value)))
            }
            _ => Err(no_overload("passHessian", args)),
        }
    }

    #[pyo3(name = "addLinearObjective")]
    fn add_linear_objective(&self, py: Python<'_>, linear_objective: PyRef<'_, PyHighsLinearObjective>) -> PyResult<PyHighsStatus> {
        let lo = linear_objective.inner.clone();
        self.with(py, |h| st(h.add_linear_objective(&lo, -1)))
    }
    #[pyo3(name = "getNumLinearObjectives")]
    fn get_num_linear_objectives(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.get_num_linear_objectives())
    }
    #[pyo3(name = "getLinearObjective")]
    fn get_linear_objective(&self, py: Python<'_>, idx: HighsInt) -> PyResult<PyHighsLinearObjective> {
        let lo = self.with(py, |h| {
            (idx >= 0 && idx < h.get_num_linear_objectives()).then(|| h.get_linear_objective(idx).clone())
        })?;
        lo.map(PyHighsLinearObjective::from)
            .ok_or_else(|| PyIndexError::new_err(format!("no linear objective {idx}")))
    }
    #[pyo3(name = "clearLinearObjectives")]
    fn clear_linear_objectives(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.clear_linear_objectives()))
    }
    #[pyo3(name = "passColName")]
    fn pass_col_name(&self, py: Python<'_>, col: HighsInt, name: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.pass_col_name(col, name)))
    }
    #[pyo3(name = "passRowName")]
    fn pass_row_name(&self, py: Python<'_>, row: HighsInt, name: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.pass_row_name(row, name)))
    }
    #[pyo3(name = "readModel")]
    fn read_model(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.read_model(filename)))
    }
    #[pyo3(name = "readBasis")]
    fn read_basis(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.read_basis(filename)))
    }
    #[pyo3(name = "writeBasis")]
    fn write_basis(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_basis(filename)))
    }

    /// postsolve(solution, basis) and postsolve(solution).
    #[pyo3(signature = (*args))]
    fn postsolve(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<PyHighsStatus> {
        let solution = match args.len() {
            1 | 2 => match args.get_item(0)?.cast::<PyHighsSolution>() {
                Ok(s) => s.borrow().inner.clone(),
                Err(_) => return Err(no_overload("postsolve", args)),
            },
            _ => return Err(no_overload("postsolve", args)),
        };
        if args.len() == 2 {
            let Ok(b) = args.get_item(1)?.cast::<PyHighsBasis>().map(|b| b.borrow().inner.clone()) else {
                return Err(no_overload("postsolve", args));
            };
            self.with(py, |h| st(h.postsolve_with_basis(&solution, &b)))
        } else {
            self.with(py, |h| st(h.postsolve(&solution)))
        }
    }

    fn run(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        Ok(st(self.without_gil(py, |h| h.run())?))
    }
    fn presolve(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        Ok(st(self.without_gil(py, |h| h.presolve())?))
    }

    #[staticmethod]
    #[pyo3(name = "resetThreadScheduler")]
    fn reset_thread_scheduler(py: Python<'_>, blocking: bool) {
        py.detach(|| Highs::reset_thread_scheduler(blocking))
    }
    #[staticmethod]
    #[pyo3(name = "getThreadSchedulerNumThreads")]
    fn get_thread_scheduler_num_threads() -> HighsInt {
        Highs::get_thread_scheduler_num_threads()
    }
    #[staticmethod]
    #[pyo3(name = "resetGlobalScheduler")]
    fn reset_global_scheduler(py: Python<'_>, blocking: bool) {
        py.detach(|| Highs::reset_global_scheduler(blocking))
    }

    #[pyo3(
        name = "feasibilityRelaxation",
        signature = (global_lower_penalty, global_upper_penalty, global_rhs_penalty,
                     local_lower_penalty = None, local_upper_penalty = None, local_rhs_penalty = None)
    )]
    fn feasibility_relaxation(
        &self,
        py: Python<'_>,
        global_lower_penalty: f64,
        global_upper_penalty: f64,
        global_rhs_penalty: f64,
        local_lower_penalty: Option<Bound<'_, PyAny>>,
        local_upper_penalty: Option<Bound<'_, PyAny>>,
        local_rhs_penalty: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyHighsStatus> {
        let v = |o: Option<Bound<'_, PyAny>>| -> PyResult<Option<Vec<f64>>> {
            match o {
                Some(o) if !o.is_none() => Ok(Some(o.extract::<Vec<f64>>().or_else(|_| array::<f64>(&o))?)),
                _ => Ok(None),
            }
        };
        let (llp, lup, lrp) = (v(local_lower_penalty)?, v(local_upper_penalty)?, v(local_rhs_penalty)?);
        self.with(py, |h| {
            st(h.feasibility_relaxation(
                global_lower_penalty,
                global_upper_penalty,
                global_rhs_penalty,
                llp.as_deref(),
                lup.as_deref(),
                lrp.as_deref(),
            ))
        })
    }

    #[pyo3(name = "getIis")]
    fn get_iis(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, PyHighsIis)> {
        self.with(py, |h| {
            let mut iis = HighsIis::default();
            let status = h.get_iis(&mut iis);
            (st(status), PyHighsIis::from(iis))
        })
    }
    #[pyo3(name = "writeSolution")]
    fn write_solution(&self, py: Python<'_>, filename: &str, style: HighsInt) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_solution(filename, style)))
    }
    #[pyo3(name = "readSolution")]
    fn read_solution(&self, py: Python<'_>, filename: &str, style: HighsInt) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.read_solution(filename, style)))
    }

    /// The four overloads (bool, int, double, string), tried in that order as
    /// pybind11 does.
    #[pyo3(name = "setOptionValue")]
    fn set_option_value(&self, py: Python<'_>, option: &str, value: &Bound<'_, PyAny>) -> PyResult<PyHighsStatus> {
        let v: OptionValue = if value.is_instance_of::<PyBool>() || is_numpy_bool(value) {
            OptionValue::Bool(value.is_truthy()?)
        } else if !value.is_instance_of::<PyFloat>() && value.extract::<HighsInt>().is_ok() {
            OptionValue::Int(value.extract()?)
        } else if let Ok(d) = value.extract::<f64>() {
            OptionValue::Double(d)
        } else if let Ok(s) = value.extract::<String>() {
            OptionValue::String(s)
        } else {
            return Err(PyTypeError::new_err(format!(
                "setOptionValue(): incompatible function arguments. Invoked with types: _Highs, str, {}",
                value.get_type().name()?
            )));
        };
        self.with(py, |h| st(h.set_option_value(option, v)))
    }
    #[pyo3(name = "readOptions")]
    fn read_options(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.read_options(filename)))
    }
    #[pyo3(name = "passOptions")]
    fn pass_options(&self, py: Python<'_>, options: PyRef<'_, PyHighsOptions>) -> PyResult<PyHighsStatus> {
        let o = options.inner.clone();
        self.with(py, |h| st(h.pass_options(&o)))
    }
    #[pyo3(name = "getOptions")]
    fn get_options(&self, py: Python<'_>) -> PyResult<PyHighsOptions> {
        self.with(py, |h| PyHighsOptions::from(h.get_options().clone()))
    }

    #[pyo3(name = "getOptionValue")]
    fn get_option_value(&self, py: Python<'_>, option: &str) -> PyResult<(PyHighsStatus, Py<PyAny>)> {
        enum V {
            B(bool),
            I(HighsInt),
            D(f64),
            S(String),
        }
        let (status, v) = self.with(py, |h| {
            let mut t = HighsOptionType::kBool;
            let status = h.get_option_type(option, &mut t);
            if status != HighsStatus::kOk {
                return (status, V::I(0));
            }
            match t {
                HighsOptionType::kBool => {
                    let mut v = false;
                    (h.get_option_value(option, &mut v), V::B(v))
                }
                HighsOptionType::kInt => {
                    let mut v: HighsInt = 0;
                    (h.get_option_value(option, &mut v), V::I(v))
                }
                HighsOptionType::kDouble => {
                    let mut v = 0.0f64;
                    (h.get_option_value(option, &mut v), V::D(v))
                }
                HighsOptionType::kString => {
                    let mut v = String::new();
                    (h.get_option_value(option, &mut v), V::S(v))
                }
            }
        })?;
        let obj = match v {
            V::B(b) => PyBool::new(py, b).to_owned().into_any().unbind(),
            V::I(i) => i.into_pyobject(py)?.into_any().unbind(),
            V::D(d) => d.into_pyobject(py)?.into_any().unbind(),
            V::S(s) => s.into_pyobject(py)?.into_any().unbind(),
        };
        Ok((st(status), obj))
    }
    #[pyo3(name = "getOptionType")]
    fn get_option_type(&self, py: Python<'_>, option: &str) -> PyResult<(PyHighsStatus, PyHighsOptionType)> {
        self.with(py, |h| {
            let mut t = HighsOptionType::kBool;
            let status = h.get_option_type(option, &mut t);
            (st(status), PyHighsOptionType::from(t))
        })
    }
    #[pyo3(name = "resetOptions")]
    fn reset_options(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.reset_options()))
    }
    #[pyo3(name = "writeOptions")]
    fn write_options(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_options(filename, false)))
    }
    #[pyo3(name = "getInfo")]
    fn get_info(&self, py: Python<'_>) -> PyResult<PyHighsInfo> {
        self.with(py, |h| PyHighsInfo::from(h.get_info().clone()))
    }
    #[pyo3(name = "getInfoValue")]
    fn get_info_value(&self, py: Python<'_>, info: &str) -> PyResult<(PyHighsStatus, Py<PyAny>)> {
        enum V {
            L(i64),
            I(HighsInt),
            D(f64),
        }
        let (status, v) = self.with(py, |h| {
            let mut t = HighsInfoType::kInt;
            let status = h.get_info_type(info, &mut t);
            if status != HighsStatus::kOk {
                return (status, V::I(0));
            }
            match t {
                HighsInfoType::kInt64 => {
                    let mut v: i64 = 0;
                    (h.get_info_value(info, &mut v), V::L(v))
                }
                HighsInfoType::kInt => {
                    let mut v: HighsInt = 0;
                    (h.get_info_value(info, &mut v), V::I(v))
                }
                HighsInfoType::kDouble => {
                    let mut v = 0.0f64;
                    (h.get_info_value(info, &mut v), V::D(v))
                }
            }
        })?;
        let obj = match v {
            V::L(i) => i.into_pyobject(py)?.into_any().unbind(),
            V::I(i) => i.into_pyobject(py)?.into_any().unbind(),
            V::D(d) => d.into_pyobject(py)?.into_any().unbind(),
        };
        Ok((st(status), obj))
    }
    #[pyo3(name = "getInfoType")]
    fn get_info_type(&self, py: Python<'_>, info: &str) -> PyResult<(PyHighsStatus, PyHighsInfoType)> {
        self.with(py, |h| {
            let mut t = HighsInfoType::kInt;
            let status = h.get_info_type(info, &mut t);
            (st(status), PyHighsInfoType::from(t))
        })
    }
    #[pyo3(name = "writeInfo")]
    fn write_info(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_info(filename)))
    }
    #[pyo3(name = "getInfinity")]
    fn get_infinity(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |h| h.get_infinity())
    }
    #[pyo3(name = "getRunTime")]
    fn get_run_time(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |h| h.get_run_time())
    }
    #[pyo3(name = "getPresolvedLp")]
    fn get_presolved_lp(&self, py: Python<'_>) -> PyResult<PyHighsLp> {
        self.with(py, |h| PyHighsLp::from(h.get_presolved_lp().clone()))
    }
    #[pyo3(name = "getLp")]
    fn get_lp(&self, py: Python<'_>) -> PyResult<PyHighsLp> {
        self.with(py, |h| PyHighsLp::from(h.get_lp().clone()))
    }
    #[pyo3(name = "getModel")]
    fn get_model(&self, py: Python<'_>) -> PyResult<PyHighsModel> {
        self.with(py, |h| PyHighsModel::from(h.get_model().clone()))
    }
    #[pyo3(name = "getSolution")]
    fn get_solution(&self, py: Python<'_>) -> PyResult<PyHighsSolution> {
        self.with(py, |h| PyHighsSolution::from(h.get_solution().clone()))
    }
    #[pyo3(name = "getSavedMipSolutions")]
    fn get_saved_mip_solutions(&self, py: Python<'_>) -> PyResult<Vec<PyHighsObjectiveSolution>> {
        self.with(py, |h| h.get_saved_mip_solutions().iter().cloned().map(PyHighsObjectiveSolution::from).collect())
    }
    #[pyo3(name = "getBasis")]
    fn get_basis(&self, py: Python<'_>) -> PyResult<PyHighsBasis> {
        self.with(py, |h| PyHighsBasis::from(h.get_basis().clone()))
    }
    #[pyo3(name = "getModelStatus")]
    fn get_model_status(&self, py: Python<'_>) -> PyResult<PyHighsModelStatus> {
        self.with(py, |h| PyHighsModelStatus::from(*h.get_model_status()))
    }
    #[pyo3(name = "getModelPresolveStatus")]
    fn get_model_presolve_status(&self, py: Python<'_>) -> PyResult<PyHighsPresolveStatus> {
        self.with(py, |h| PyHighsPresolveStatus::from(*h.get_model_presolve_status()))
    }
    #[pyo3(name = "getRanging")]
    fn get_ranging(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, PyHighsRanging)> {
        self.with(py, |h| {
            let mut r = HighsRanging::default();
            let status = h.get_ranging(&mut r);
            (st(status), PyHighsRanging::from(r))
        })
    }
    #[pyo3(name = "getObjectiveValue")]
    fn get_objective_value(&self, py: Python<'_>) -> PyResult<f64> {
        self.with(py, |h| h.get_objective_value())
    }
    /// The C++ binding takes the output `double&` by value, so the value is lost
    /// and only the status comes back.
    #[pyo3(name = "getDualObjectiveValue")]
    fn get_dual_objective_value(&self, py: Python<'_>, mut dual_objective_value: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.get_dual_objective_value(&mut dual_objective_value)))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHighs>()?;
    Ok(())
}
