//! The solver's data classes (reference lines 1132-1375 and 1586-1660).
//!
//! Each Python class wraps the Rust value in `inner`; `Py<X>::from(value)` builds one
//! and `.inner` gives the Rust value back. Other files use these names as they are.

use pyo3::prelude::*;

#[pyclass(name = "HighsSparseMatrix", module = "highspy._core", from_py_object, weakref)]
#[derive(Clone)]
pub struct PyHighsSparseMatrix {
    pub inner: highs::util::highs_sparse_matrix::HighsSparseMatrix,
}

impl From<highs::util::highs_sparse_matrix::HighsSparseMatrix> for PyHighsSparseMatrix {
    fn from(inner: highs::util::highs_sparse_matrix::HighsSparseMatrix) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsLpMods", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsLpMods {
    pub inner: highs::lp_data::h_struct::HighsLpMods,
}

impl From<highs::lp_data::h_struct::HighsLpMods> for PyHighsLpMods {
    fn from(inner: highs::lp_data::h_struct::HighsLpMods) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsScale", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsScale {
    pub inner: highs::lp_data::h_struct::HighsScale,
}

impl From<highs::lp_data::h_struct::HighsScale> for PyHighsScale {
    fn from(inner: highs::lp_data::h_struct::HighsScale) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsLp", module = "highspy._core", from_py_object, weakref)]
#[derive(Clone)]
pub struct PyHighsLp {
    pub inner: highs::lp_data::highs_lp::HighsLp,
}

impl From<highs::lp_data::highs_lp::HighsLp> for PyHighsLp {
    fn from(inner: highs::lp_data::highs_lp::HighsLp) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsHessian", module = "highspy._core", from_py_object, weakref)]
#[derive(Clone)]
pub struct PyHighsHessian {
    pub inner: highs::model::highs_hessian::HighsHessian,
}

impl From<highs::model::highs_hessian::HighsHessian> for PyHighsHessian {
    fn from(inner: highs::model::highs_hessian::HighsHessian) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsModel", module = "highspy._core", from_py_object, weakref)]
#[derive(Clone)]
pub struct PyHighsModel {
    pub inner: highs::model::highs_model::HighsModel,
}

impl From<highs::model::highs_model::HighsModel> for PyHighsModel {
    fn from(inner: highs::model::highs_model::HighsModel) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsInfo", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsInfo {
    pub inner: highs::lp_data::highs_info::HighsInfo,
}

impl From<highs::lp_data::highs_info::HighsInfo> for PyHighsInfo {
    fn from(inner: highs::lp_data::highs_info::HighsInfo) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsOptions", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsOptions {
    pub inner: highs::lp_data::highs_options::HighsOptions,
}

impl From<highs::lp_data::highs_options::HighsOptions> for PyHighsOptions {
    fn from(inner: highs::lp_data::highs_options::HighsOptions) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsIis", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsIis {
    pub inner: highs::lp_data::highs_iis::HighsIis,
}

impl From<highs::lp_data::highs_iis::HighsIis> for PyHighsIis {
    fn from(inner: highs::lp_data::highs_iis::HighsIis) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsSolution", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsSolution {
    pub inner: highs::lp_data::h_struct::HighsSolution,
}

impl From<highs::lp_data::h_struct::HighsSolution> for PyHighsSolution {
    fn from(inner: highs::lp_data::h_struct::HighsSolution) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsObjectiveSolution", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsObjectiveSolution {
    pub inner: highs::lp_data::h_struct::HighsObjectiveSolution,
}

impl From<highs::lp_data::h_struct::HighsObjectiveSolution> for PyHighsObjectiveSolution {
    fn from(inner: highs::lp_data::h_struct::HighsObjectiveSolution) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsBasis", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsBasis {
    pub inner: highs::lp_data::h_struct::HighsBasis,
}

impl From<highs::lp_data::h_struct::HighsBasis> for PyHighsBasis {
    fn from(inner: highs::lp_data::h_struct::HighsBasis) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsRangingRecord", module = "highspy._core", from_py_object, weakref)]
#[derive(Clone)]
pub struct PyHighsRangingRecord {
    pub inner: highs::lp_data::highs_ranging::HighsRangingRecord,
}

impl From<highs::lp_data::highs_ranging::HighsRangingRecord> for PyHighsRangingRecord {
    fn from(inner: highs::lp_data::highs_ranging::HighsRangingRecord) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsRanging", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsRanging {
    pub inner: highs::lp_data::highs_ranging::HighsRanging,
}

impl From<highs::lp_data::highs_ranging::HighsRanging> for PyHighsRanging {
    fn from(inner: highs::lp_data::highs_ranging::HighsRanging) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsIisInfo", module = "highspy._core", from_py_object, weakref)]
#[derive(Clone)]
pub struct PyHighsIisInfo {
    pub inner: highs::lp_data::highs_iis::HighsIisInfo,
}

impl From<highs::lp_data::highs_iis::HighsIisInfo> for PyHighsIisInfo {
    fn from(inner: highs::lp_data::highs_iis::HighsIisInfo) -> Self {
        Self { inner }
    }
}

#[pyclass(name = "HighsLinearObjective", module = "highspy._core", from_py_object)]
#[derive(Clone)]
pub struct PyHighsLinearObjective {
    pub inner: highs::lp_data::h_struct::HighsLinearObjective,
}

impl From<highs::lp_data::h_struct::HighsLinearObjective> for PyHighsLinearObjective {
    fn from(inner: highs::lp_data::h_struct::HighsLinearObjective) -> Self {
        Self { inner }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHighsSparseMatrix>()?;
    m.add_class::<PyHighsLpMods>()?;
    m.add_class::<PyHighsScale>()?;
    m.add_class::<PyHighsLp>()?;
    m.add_class::<PyHighsHessian>()?;
    m.add_class::<PyHighsModel>()?;
    m.add_class::<PyHighsInfo>()?;
    m.add_class::<PyHighsOptions>()?;
    m.add_class::<PyHighsIis>()?;
    m.add_class::<PyHighsSolution>()?;
    m.add_class::<PyHighsObjectiveSolution>()?;
    m.add_class::<PyHighsBasis>()?;
    m.add_class::<PyHighsRangingRecord>()?;
    m.add_class::<PyHighsRanging>()?;
    m.add_class::<PyHighsIisInfo>()?;
    m.add_class::<PyHighsLinearObjective>()?;
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Attributes.
//
// pybind11's `def_readwrite` copies a field of a vector or string type out to a new Python
// object (pybind11/stl.h), so `lp.col_lower_.append(x)` changes nothing, as in C++. A
// field of a class type is returned by reference (`reference_internal`): `lp.a_matrix_` is
// a view of the matrix inside `lp`, and `lp.a_matrix_.start_ = ...` changes `lp`. Here
// such a view is an object of the field's class whose reads and writes go to the field
// inside its root object (`LINKS`); its own `inner` is a copy, refreshed on every write
// through it.
// ---------------------------------------------------------------------------------------

use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyRuntimeError;
use pyo3::pyclass::boolean_struct::False;
use pyo3::PyClassInitializer;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyTuple;

use crate::enums::{PyHighsBasisStatus, PyHighsVarType, PyHessianFormat, PyMatrixFormat, PyObjSense};
use highs::lp_data::h_struct as hs;

/// Views: a weak map from a view to `(root, path)`, the object that owns the data and
/// the field names that lead from it to the viewed field.
static LINKS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn links(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    let l = LINKS.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        Ok(py.import("weakref")?.getattr("WeakKeyDictionary")?.call0()?.unbind())
    })?;
    Ok(l.bind(py))
}

fn link_of<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Option<(Bound<'py, PyAny>, Vec<String>)>> {
    let l = links(obj.py())?.call_method1("get", (obj,))?;
    if l.is_none() {
        return Ok(None);
    }
    Ok(Some(l.extract::<(Bound<'py, PyAny>, Vec<String>)>()?))
}

/// A field inside a root object, borrowed for one access.
enum Place<'a> {
    Lp(&'a mut highs::lp_data::highs_lp::HighsLp),
    Model(&'a mut highs::model::highs_model::HighsModel),
    Iis(&'a mut highs::lp_data::highs_iis::HighsIis),
    Ranging(&'a mut highs::lp_data::highs_ranging::HighsRanging),
    Matrix(&'a mut highs::util::highs_sparse_matrix::HighsSparseMatrix),
    Hessian(&'a mut highs::model::highs_hessian::HighsHessian),
    IisInfo(&'a mut highs::lp_data::highs_iis::HighsIisInfo),
    Record(&'a mut highs::lp_data::highs_ranging::HighsRangingRecord),
}

impl<'a> Place<'a> {
    fn step(self, field: &str) -> Place<'a> {
        match (self, field) {
            (Place::Lp(x), "a_matrix_") => Place::Matrix(&mut x.a_matrix_),
            (Place::Model(x), "lp_") => Place::Lp(&mut x.lp_),
            (Place::Model(x), "hessian_") => Place::Hessian(&mut x.hessian_),
            (Place::Iis(x), "info_") => Place::IisInfo(&mut x.info_),
            (Place::Iis(x), "model_") => Place::Model(&mut x.model_),
            (Place::Ranging(x), "col_cost_up") => Place::Record(&mut x.col_cost_up),
            (Place::Ranging(x), "col_cost_dn") => Place::Record(&mut x.col_cost_dn),
            (Place::Ranging(x), "col_bound_up") => Place::Record(&mut x.col_bound_up),
            (Place::Ranging(x), "col_bound_dn") => Place::Record(&mut x.col_bound_dn),
            (Place::Ranging(x), "row_bound_up") => Place::Record(&mut x.row_bound_up),
            (Place::Ranging(x), "row_bound_dn") => Place::Record(&mut x.row_bound_dn),
            (_, f) => unreachable!("no view of field {f}"),
        }
    }
}

/// Runs `f` on the field at `path` inside `root`.
fn at<R>(root: &Bound<'_, PyAny>, path: &[String], f: impl FnOnce(Place<'_>) -> R) -> PyResult<R> {
    macro_rules! go {
        ($c:ty, $v:ident) => {
            if let Ok(x) = root.cast::<$c>() {
                let mut b = x.try_borrow_mut()?;
                let mut p = Place::$v(&mut b.inner);
                for s in path {
                    p = p.step(s);
                }
                return Ok(f(p));
            }
        };
    }
    go!(PyHighsLp, Lp);
    go!(PyHighsModel, Model);
    go!(PyHighsIis, Iis);
    go!(PyHighsRanging, Ranging);
    unreachable!("a view whose root is not a HighsLp, HighsModel, HighsIis or HighsRanging")
}

trait Node: pyo3::PyClass<Frozen = False> + From<<Self as Node>::T> + Into<PyClassInitializer<Self>> {
    type T: Clone + Default;
    /// Whether an object of this class can be a view (`LINKS`).
    const VIEW: bool = false;
    fn inner_ref(&self) -> &Self::T;
    fn inner_mut(&mut self) -> &mut Self::T;
    fn project<'a>(_p: Place<'a>) -> &'a mut Self::T {
        unreachable!("not a view class")
    }
}

macro_rules! node {
    ($c:ident, $t:ty) => {
        impl Node for $c {
            type T = $t;
            fn inner_ref(&self) -> &$t {
                &self.inner
            }
            fn inner_mut(&mut self) -> &mut $t {
                &mut self.inner
            }
        }
    };
    ($c:ident, $t:ty, $v:ident) => {
        impl Node for $c {
            type T = $t;
            const VIEW: bool = true;
            fn inner_ref(&self) -> &$t {
                &self.inner
            }
            fn inner_mut(&mut self) -> &mut $t {
                &mut self.inner
            }
            fn project<'a>(p: Place<'a>) -> &'a mut $t {
                match p {
                    Place::$v(x) => x,
                    _ => unreachable!("a view of the wrong class"),
                }
            }
        }
    };
}

node!(PyHighsSparseMatrix, highs::util::highs_sparse_matrix::HighsSparseMatrix, Matrix);
node!(PyHighsLpMods, hs::HighsLpMods);
node!(PyHighsScale, hs::HighsScale);
node!(PyHighsLp, highs::lp_data::highs_lp::HighsLp, Lp);
node!(PyHighsHessian, highs::model::highs_hessian::HighsHessian, Hessian);
node!(PyHighsModel, highs::model::highs_model::HighsModel, Model);
node!(PyHighsInfo, highs::lp_data::highs_info::HighsInfo);
node!(PyHighsOptions, highs::lp_data::highs_options::HighsOptions);
node!(PyHighsIis, highs::lp_data::highs_iis::HighsIis);
node!(PyHighsSolution, hs::HighsSolution);
node!(PyHighsObjectiveSolution, hs::HighsObjectiveSolution);
node!(PyHighsBasis, hs::HighsBasis);
node!(PyHighsRangingRecord, highs::lp_data::highs_ranging::HighsRangingRecord, Record);
node!(PyHighsRanging, highs::lp_data::highs_ranging::HighsRanging);
node!(PyHighsIisInfo, highs::lp_data::highs_iis::HighsIisInfo, IisInfo);
node!(PyHighsLinearObjective, hs::HighsLinearObjective);

/// Reads the value of `slf`: its own, or the viewed field's.
fn get<C: Node, R>(slf: &Bound<'_, C>, f: impl FnOnce(&C::T) -> R) -> PyResult<R> {
    if C::VIEW {
        if let Some((root, path)) = link_of(slf.as_any())? {
            return at(&root, &path, |p| f(C::project(p)));
        }
    }
    Ok(f(slf.try_borrow()?.inner_ref()))
}

/// Changes the value of `slf`: its own, or the viewed field and the view's copy.
fn set<C: Node>(slf: &Bound<'_, C>, f: impl FnOnce(&mut C::T)) -> PyResult<()> {
    if C::VIEW {
        if let Some((root, path)) = link_of(slf.as_any())? {
            let now = at(&root, &path, |p| {
                let t = C::project(p);
                f(t);
                t.clone()
            })?;
            *slf.try_borrow_mut()?.inner_mut() = now;
            return Ok(());
        }
    }
    f(slf.try_borrow_mut()?.inner_mut());
    Ok(())
}

/// A view of the field `field` of `slf`, whose value `f` reads.
fn view<'py, P: Node, C: Node>(
    slf: &Bound<'py, P>,
    field: &str,
    f: impl FnOnce(&P::T) -> C::T,
) -> PyResult<Bound<'py, C>> {
    let py = slf.py();
    let obj = Bound::new(py, C::from(get(slf, f)?))?;
    let (root, mut path) = match if P::VIEW { link_of(slf.as_any())? } else { None } {
        Some(l) => l,
        None => (slf.clone().into_any(), Vec::new()),
    };
    path.push(field.to_string());
    links(py)?.set_item(&obj, (root, PyTuple::new(py, path)?))?;
    Ok(obj)
}

/// Getter and setter pairs. `val`: the field as Python sees it (vectors as lists, by
/// copy); `enm`/`venm`: an enum or a vector of enums, through the enum class of
/// `enums.rs`; `copy`: a class-typed field returned by copy; `view`: a class-typed field
/// returned as a view.
macro_rules! fields {
    ($c:ident; $($kind:ident $name:ident $set:ident : $ty:ty;)*) => {
        $(fields!(@ $kind $c $name $set $ty);)*
    };
    (@ val $c:ident $name:ident $set:ident $ty:ty) => {
        #[pymethods]
        impl $c {
            #[getter]
            fn $name(slf: &Bound<'_, Self>) -> PyResult<$ty> {
                get(slf, |t| t.$name.clone())
            }
            #[setter]
            fn $set(slf: &Bound<'_, Self>, v: $ty) -> PyResult<()> {
                set(slf, |t| t.$name = v)
            }
        }
    };
    (@ enm $c:ident $name:ident $set:ident $ty:ty) => {
        #[pymethods]
        impl $c {
            #[getter]
            fn $name(slf: &Bound<'_, Self>) -> PyResult<$ty> {
                get(slf, |t| <$ty>::from(t.$name))
            }
            #[setter]
            fn $set(slf: &Bound<'_, Self>, v: $ty) -> PyResult<()> {
                set(slf, |t| t.$name = v.into())
            }
        }
    };
    (@ venm $c:ident $name:ident $set:ident $ty:ty) => {
        #[pymethods]
        impl $c {
            #[getter]
            fn $name(slf: &Bound<'_, Self>) -> PyResult<Vec<$ty>> {
                get(slf, |t| t.$name.iter().map(|&e| <$ty>::from(e)).collect())
            }
            #[setter]
            fn $set(slf: &Bound<'_, Self>, v: Vec<$ty>) -> PyResult<()> {
                set(slf, |t| t.$name = v.into_iter().map(Into::into).collect())
            }
        }
    };
    (@ copy $c:ident $name:ident $set:ident $ty:ty) => {
        #[pymethods]
        impl $c {
            #[getter]
            fn $name(slf: &Bound<'_, Self>) -> PyResult<$ty> {
                Ok(<$ty>::from(get(slf, |t| t.$name.clone())?))
            }
            #[setter]
            fn $set(slf: &Bound<'_, Self>, v: &Bound<'_, $ty>) -> PyResult<()> {
                let v = get(v, |x| x.clone())?;
                set(slf, |t| t.$name = v)
            }
        }
    };
    (@ view $c:ident $name:ident $set:ident $ty:ty) => {
        #[pymethods]
        impl $c {
            #[getter]
            fn $name<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, $ty>> {
                view(slf, stringify!($name), |t| t.$name.clone())
            }
            #[setter]
            fn $set(slf: &Bound<'_, Self>, v: &Bound<'_, $ty>) -> PyResult<()> {
                let v = get(v, |x| x.clone())?;
                set(slf, |t| t.$name = v)
            }
        }
    };
}

macro_rules! new {
    ($($c:ident),*) => {
        $(
            #[pymethods]
            impl $c {
                #[new]
                fn py_new() -> Self {
                    Self::from(<Self as Node>::T::default())
                }
            }
        )*
    };
}

// HighsLpMods and HighsScale have no constructor and no attributes in the reference.
new!(
    PyHighsSparseMatrix, PyHighsLp, PyHighsHessian, PyHighsModel, PyHighsInfo, PyHighsOptions,
    PyHighsIis, PyHighsSolution, PyHighsObjectiveSolution, PyHighsBasis, PyHighsRangingRecord,
    PyHighsRanging, PyHighsIisInfo, PyHighsLinearObjective
);

fields!(PyHighsSparseMatrix;
    enm format_ set_format_: PyMatrixFormat;
    val num_col_ set_num_col_: i32;
    val num_row_ set_num_row_: i32;
    val start_ set_start_: Vec<i32>;
    val p_end_ set_p_end_: Vec<i32>;
    val index_ set_index_: Vec<i32>;
    val value_ set_value_: Vec<f64>;
);

/// `col_cost_` is a numpy array (`make_readonly_ptr`/`make_setter_ptr`); the others are
/// lists.
#[pymethods]
impl PyHighsLp {
    #[getter]
    fn col_cost_<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = get(slf, |t| t.col_cost_.clone())?;
        Ok(PyArray1::from_vec(slf.py(), v))
    }
    #[setter]
    fn set_col_cost_(slf: &Bound<'_, Self>, v: PyArrayLikeDyn<'_, f64, AllowTypeChange>) -> PyResult<()> {
        if v.ndim() != 1 {
            return Err(PyRuntimeError::new_err("Expected a 1D array"));
        }
        let v: Vec<f64> = v.as_array().iter().copied().collect();
        set(slf, |t| t.col_cost_ = v)
    }
}

fields!(PyHighsLp;
    val num_col_ set_num_col_: i32;
    val num_row_ set_num_row_: i32;
    val col_lower_ set_col_lower_: Vec<f64>;
    val col_upper_ set_col_upper_: Vec<f64>;
    val row_lower_ set_row_lower_: Vec<f64>;
    val row_upper_ set_row_upper_: Vec<f64>;
    view a_matrix_ set_a_matrix_: PyHighsSparseMatrix;
    enm sense_ set_sense_: PyObjSense;
    val offset_ set_offset_: f64;
    val model_name_ set_model_name_: String;
    val col_names_ set_col_names_: Vec<String>;
    val row_names_ set_row_names_: Vec<String>;
    venm integrality_ set_integrality_: PyHighsVarType;
    copy scale_ set_scale_: PyHighsScale;
    val is_scaled_ set_is_scaled_: bool;
    val is_moved_ set_is_moved_: bool;
    copy mods_ set_mods_: PyHighsLpMods;
);

fields!(PyHighsHessian;
    val dim_ set_dim_: i32;
    enm format_ set_format_: PyHessianFormat;
    val start_ set_start_: Vec<i32>;
    val index_ set_index_: Vec<i32>;
    val value_ set_value_: Vec<f64>;
);

fields!(PyHighsModel;
    view lp_ set_lp_: PyHighsLp;
    view hessian_ set_hessian_: PyHighsHessian;
);

fields!(PyHighsInfo;
    val valid set_valid: bool;
    val mip_node_count set_mip_node_count: i64;
    val simplex_iteration_count set_simplex_iteration_count: i32;
    val ipm_iteration_count set_ipm_iteration_count: i32;
    val qp_iteration_count set_qp_iteration_count: i32;
    val crossover_iteration_count set_crossover_iteration_count: i32;
    val pdlp_iteration_count set_pdlp_iteration_count: i32;
    val primal_solution_status set_primal_solution_status: i32;
    val dual_solution_status set_dual_solution_status: i32;
    val basis_validity set_basis_validity: i32;
    val centring_status set_centring_status: i32;
    val objective_function_value set_objective_function_value: f64;
    val mip_dual_bound set_mip_dual_bound: f64;
    val mip_gap set_mip_gap: f64;
    val max_integrality_violation set_max_integrality_violation: f64;
    val num_primal_infeasibilities set_num_primal_infeasibilities: i32;
    val max_primal_infeasibility set_max_primal_infeasibility: f64;
    val sum_primal_infeasibilities set_sum_primal_infeasibilities: f64;
    val num_dual_infeasibilities set_num_dual_infeasibilities: i32;
    val max_dual_infeasibility set_max_dual_infeasibility: f64;
    val sum_dual_infeasibilities set_sum_dual_infeasibilities: f64;
    val num_relative_primal_infeasibilities set_num_relative_primal_infeasibilities: i32;
    val max_relative_primal_infeasibility set_max_relative_primal_infeasibility: f64;
    val num_relative_dual_infeasibilities set_num_relative_dual_infeasibilities: i32;
    val max_relative_dual_infeasibility set_max_relative_dual_infeasibility: f64;
    val num_primal_residual_errors set_num_primal_residual_errors: i32;
    val max_primal_residual_error set_max_primal_residual_error: f64;
    val num_dual_residual_errors set_num_dual_residual_errors: i32;
    val max_dual_residual_error set_max_dual_residual_error: f64;
    val num_relative_primal_residual_errors set_num_relative_primal_residual_errors: i32;
    val max_relative_primal_residual_error set_max_relative_primal_residual_error: f64;
    val num_relative_dual_residual_errors set_num_relative_dual_residual_errors: i32;
    val max_relative_dual_residual_error set_max_relative_dual_residual_error: f64;
    val num_complementarity_violations set_num_complementarity_violations: i32;
    val max_complementarity_violation set_max_complementarity_violation: f64;
    val primal_dual_objective_error set_primal_dual_objective_error: f64;
    val primal_dual_integral set_primal_dual_integral: f64;
    val active_cost_norm set_active_cost_norm: f64;
    val active_bound_norm set_active_bound_norm: f64;
);

fields!(PyHighsOptions;
    val presolve set_presolve: String;
    val solver set_solver: String;
    val parallel set_parallel: String;
    val run_crossover set_run_crossover: String;
    val time_limit set_time_limit: f64;
    val read_solution_file set_read_solution_file: String;
    val read_basis_file set_read_basis_file: String;
    val write_model_file set_write_model_file: String;
    val solution_file set_solution_file: String;
    val write_basis_file set_write_basis_file: String;
    val random_seed set_random_seed: i32;
    val ranging set_ranging: String;
    val infinite_cost set_infinite_cost: f64;
    val infinite_bound set_infinite_bound: f64;
    val small_matrix_value set_small_matrix_value: f64;
    val large_matrix_value set_large_matrix_value: f64;
    val kkt_tolerance set_kkt_tolerance: f64;
    val primal_feasibility_tolerance set_primal_feasibility_tolerance: f64;
    val dual_feasibility_tolerance set_dual_feasibility_tolerance: f64;
    val primal_residual_tolerance set_primal_residual_tolerance: f64;
    val dual_residual_tolerance set_dual_residual_tolerance: f64;
    val optimality_tolerance set_optimality_tolerance: f64;
    val objective_bound set_objective_bound: f64;
    val objective_target set_objective_target: f64;
    val threads set_threads: i32;
    val user_objective_scale set_user_objective_scale: i32;
    val user_bound_scale set_user_bound_scale: i32;
    val highs_debug_level set_highs_debug_level: i32;
    val highs_analysis_level set_highs_analysis_level: i32;
    val simplex_strategy set_simplex_strategy: i32;
    val simplex_scale_strategy set_simplex_scale_strategy: i32;
    val simplex_crash_strategy set_simplex_crash_strategy: i32;
    val simplex_dual_edge_weight_strategy set_simplex_dual_edge_weight_strategy: i32;
    val simplex_primal_edge_weight_strategy set_simplex_primal_edge_weight_strategy: i32;
    val simplex_iteration_limit set_simplex_iteration_limit: i32;
    val simplex_update_limit set_simplex_update_limit: i32;
    val simplex_min_concurrency set_simplex_min_concurrency: i32;
    val simplex_max_concurrency set_simplex_max_concurrency: i32;
    val log_file set_log_file: String;
    val write_model_to_file set_write_model_to_file: bool;
    val write_solution_to_file set_write_solution_to_file: bool;
    val write_solution_style set_write_solution_style: i32;
    val glpsol_cost_row_location set_glpsol_cost_row_location: i32;
    val write_presolved_model_file set_write_presolved_model_file: String;
    val output_flag set_output_flag: bool;
    val log_to_console set_log_to_console: bool;
    val timeless_log set_timeless_log: bool;
    val ipm_optimality_tolerance set_ipm_optimality_tolerance: f64;
    val ipm_iteration_limit set_ipm_iteration_limit: i32;
    val pdlp_scaling_mode set_pdlp_scaling_mode: i32;
    val pdlp_iteration_limit set_pdlp_iteration_limit: i32;
    val pdlp_cupdlpc_restart_method set_pdlp_cupdlpc_restart_method: i32;
    val pdlp_optimality_tolerance set_pdlp_optimality_tolerance: f64;
    val qp_iteration_limit set_qp_iteration_limit: i32;
    val qp_nullspace_limit set_qp_nullspace_limit: i32;
    val qp_regularization_value set_qp_regularization_value: f64;
    val mip_heuristic_run_feasibility_jump set_mip_heuristic_run_feasibility_jump: bool;
    val mip_heuristic_run_rins set_mip_heuristic_run_rins: bool;
    val mip_heuristic_run_rens set_mip_heuristic_run_rens: bool;
    val mip_heuristic_run_root_reduced_cost set_mip_heuristic_run_root_reduced_cost: bool;
    val mip_heuristic_run_zi_round set_mip_heuristic_run_zi_round: bool;
    val mip_heuristic_run_shifting set_mip_heuristic_run_shifting: bool;
    val blend_multi_objectives set_blend_multi_objectives: bool;
    val log_dev_level set_log_dev_level: i32;
    val log_githash set_log_githash: bool;
    val solve_relaxation set_solve_relaxation: bool;
    val allow_unbounded_or_infeasible set_allow_unbounded_or_infeasible: bool;
    val allowed_matrix_scale_factor set_allowed_matrix_scale_factor: i32;
    val ipx_dualize_strategy set_ipx_dualize_strategy: i32;
    val simplex_dualize_strategy set_simplex_dualize_strategy: i32;
    val simplex_permute_strategy set_simplex_permute_strategy: i32;
    val simplex_price_strategy set_simplex_price_strategy: i32;
    val mip_detect_symmetry set_mip_detect_symmetry: bool;
    val mip_max_nodes set_mip_max_nodes: i32;
    val mip_max_stall_nodes set_mip_max_stall_nodes: i32;
    val mip_max_leaves set_mip_max_leaves: i32;
    val mip_max_improving_sols set_mip_max_improving_sols: i32;
    val mip_lp_age_limit set_mip_lp_age_limit: i32;
    val mip_pool_age_limit set_mip_pool_age_limit: i32;
    val mip_pool_soft_limit set_mip_pool_soft_limit: i32;
    val mip_pscost_minreliable set_mip_pscost_minreliable: i32;
    val mip_min_cliquetable_entries_for_parallelism set_mip_min_cliquetable_entries_for_parallelism: i32;
    val mip_report_level set_mip_report_level: i32;
    val mip_feasibility_tolerance set_mip_feasibility_tolerance: f64;
    val mip_rel_gap set_mip_rel_gap: f64;
    val mip_abs_gap set_mip_abs_gap: f64;
    val mip_heuristic_effort set_mip_heuristic_effort: f64;
    val mip_min_logging_interval set_mip_min_logging_interval: f64;
);

#[pymethods]
impl PyHighsIis {
    fn clear(slf: &Bound<'_, Self>) -> PyResult<()> {
        set(slf, |t| t.clear())
    }
}

fields!(PyHighsIis;
    val valid_ set_valid_: bool;
    val status_ set_status_: i32;
    val strategy_ set_strategy_: i32;
    val col_index_ set_col_index_: Vec<i32>;
    val row_index_ set_row_index_: Vec<i32>;
    val col_bound_ set_col_bound_: Vec<i32>;
    val row_bound_ set_row_bound_: Vec<i32>;
    val col_status_ set_col_status_: Vec<i32>;
    val row_status_ set_row_status_: Vec<i32>;
    view info_ set_info_: PyHighsIisInfo;
    view model_ set_model_: PyHighsModel;
);

fields!(PyHighsSolution;
    val value_valid set_value_valid: bool;
    val dual_valid set_dual_valid: bool;
    val col_value set_col_value: Vec<f64>;
    val col_dual set_col_dual: Vec<f64>;
    val row_value set_row_value: Vec<f64>;
    val row_dual set_row_dual: Vec<f64>;
);

fields!(PyHighsObjectiveSolution;
    val objective set_objective: f64;
    val col_value set_col_value: Vec<f64>;
);

fields!(PyHighsBasis;
    val valid set_valid: bool;
    val alien set_alien: bool;
    val was_alien set_was_alien: bool;
    val debug_id set_debug_id: i32;
    val debug_update_count set_debug_update_count: i32;
    val debug_origin_name set_debug_origin_name: String;
    venm col_status set_col_status: PyHighsBasisStatus;
    venm row_status set_row_status: PyHighsBasisStatus;
);

fields!(PyHighsRangingRecord;
    val value_ set_value_: Vec<f64>;
    val objective_ set_objective_: Vec<f64>;
    val in_var_ set_in_var_: Vec<i32>;
    val ou_var_ set_ou_var_: Vec<i32>;
);

fields!(PyHighsRanging;
    val valid set_valid: bool;
    view col_cost_up set_col_cost_up: PyHighsRangingRecord;
    view col_cost_dn set_col_cost_dn: PyHighsRangingRecord;
    view col_bound_up set_col_bound_up: PyHighsRangingRecord;
    view col_bound_dn set_col_bound_dn: PyHighsRangingRecord;
    view row_bound_up set_row_bound_up: PyHighsRangingRecord;
    view row_bound_dn set_row_bound_dn: PyHighsRangingRecord;
);

fields!(PyHighsIisInfo;
    val num_lp_solved set_num_lp_solved: i32;
    val sum_simplex_iteration_counts set_sum_simplex_iteration_counts: i32;
    val min_simplex_iteration_count set_min_simplex_iteration_count: i32;
    val max_simplex_iteration_count set_max_simplex_iteration_count: i32;
    val sum_simplex_times set_sum_simplex_times: f64;
    val min_simplex_time set_min_simplex_time: f64;
    val max_simplex_time set_max_simplex_time: f64;
);

fields!(PyHighsLinearObjective;
    val weight set_weight: f64;
    val offset set_offset: f64;
    val coefficients set_coefficients: Vec<f64>;
    val abs_tolerance set_abs_tolerance: f64;
    val rel_tolerance set_rel_tolerance: f64;
    val priority set_priority: i32;
);
