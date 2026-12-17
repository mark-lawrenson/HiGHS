//! More `_Highs` methods; see highs.rs. Basis solves, rays, row and column
//! getters, and model changes (reference lines 200-937 and 1488-1574).

use highs::lp_data::h_const::{HighsBasisStatus, HighsModelStatus, HighsVarType, ObjSense};
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::highs::{PyHighs, array, no_overload, np, st, var_types};
use crate::enums::{PyHighsBasisStatus, PyHighsModelStatus, PyHighsStatus, PyHighsVarType, PyObjSense};
use crate::types::{PyHighsBasis, PyHighsLp, PyHighsSolution};

type Dense<'py> = (PyHighsStatus, Bound<'py, PyArray1<f64>>);
type Sparse<'py> = (PyHighsStatus, Bound<'py, PyArray1<f64>>, HighsInt, Bound<'py, PyArray1<HighsInt>>);

fn dense(py: Python<'_>, (s, v): (HighsStatus, Vec<f64>)) -> Dense<'_> {
    (st(s), np(py, v))
}

fn sparse(py: Python<'_>, (s, v, nz, ix): (HighsStatus, Vec<f64>, HighsInt, Vec<HighsInt>)) -> Sparse<'_> {
    (st(s), np(py, v), nz, np(py, ix))
}

/// The C++ helpers run a sparse solve only when the model has rows.
fn solve_sparse(
    h: &mut highs::highs_api::highs::Highs,
    len: usize,
    f: impl FnOnce(&mut highs::highs_api::highs::Highs, &mut [f64], &mut [HighsInt], &mut [HighsInt]) -> HighsStatus,
) -> (HighsStatus, Vec<f64>, HighsInt, Vec<HighsInt>) {
    let num_row = h.get_num_row();
    let mut v = vec![0.0; len];
    let mut ix = vec![0; len];
    let mut nz = [0 as HighsInt];
    let mut s = HighsStatus::kOk;
    if num_row > 0 {
        s = f(h, &mut v, &mut nz, &mut ix);
    }
    (s, v, nz[0], ix)
}

fn solve_dense(
    h: &mut highs::highs_api::highs::Highs,
    len: usize,
    f: impl FnOnce(&mut highs::highs_api::highs::Highs, &mut [f64]) -> HighsStatus,
) -> (HighsStatus, Vec<f64>) {
    let num_row = h.get_num_row();
    let mut v = vec![0.0; len];
    let mut s = HighsStatus::kOk;
    if num_row > 0 {
        s = f(h, &mut v);
    }
    (s, v)
}

#[pymethods]
impl PyHighs {
    #[pyo3(name = "getBasicVariables")]
    fn get_basic_variables<'py>(&self, py: Python<'py>) -> PyResult<(PyHighsStatus, Bound<'py, PyArray1<HighsInt>>)> {
        let (s, v) = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            let mut v = vec![0 as HighsInt; n];
            let s = if n > 0 { h.get_basic_variables(&mut v) } else { HighsStatus::kOk };
            (s, v)
        })?;
        Ok((st(s), np(py, v)))
    }

    #[pyo3(name = "getBasisInverseRow")]
    fn get_basis_inverse_row<'py>(&self, py: Python<'py>, row: HighsInt) -> PyResult<Dense<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_dense(h, n, |h, v| h.get_basis_inverse_row(row, v, None, None))
        })?;
        Ok(dense(py, r))
    }
    #[pyo3(name = "getBasisInverseRowSparse")]
    fn get_basis_inverse_row_sparse<'py>(&self, py: Python<'py>, row: HighsInt) -> PyResult<Sparse<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_sparse(h, n, |h, v, nz, ix| h.get_basis_inverse_row(row, v, Some(nz), Some(ix)))
        })?;
        Ok(sparse(py, r))
    }
    #[pyo3(name = "getBasisInverseCol")]
    fn get_basis_inverse_col<'py>(&self, py: Python<'py>, col: HighsInt) -> PyResult<Dense<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_dense(h, n, |h, v| h.get_basis_inverse_col(col, v, None, None))
        })?;
        Ok(dense(py, r))
    }
    #[pyo3(name = "getBasisInverseColSparse")]
    fn get_basis_inverse_col_sparse<'py>(&self, py: Python<'py>, col: HighsInt) -> PyResult<Sparse<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_sparse(h, n, |h, v, nz, ix| h.get_basis_inverse_col(col, v, Some(nz), Some(ix)))
        })?;
        Ok(sparse(py, r))
    }
    #[pyo3(name = "getBasisSolve")]
    fn get_basis_solve<'py>(&self, py: Python<'py>, rhs: &Bound<'py, PyAny>) -> PyResult<Dense<'py>> {
        let rhs = array::<f64>(rhs)?;
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_dense(h, n, |h, v| h.get_basis_solve(&padded(&rhs, n), v, None, None))
        })?;
        Ok(dense(py, r))
    }
    #[pyo3(name = "getBasisSolveSparse")]
    fn get_basis_solve_sparse<'py>(&self, py: Python<'py>, rhs: &Bound<'py, PyAny>) -> PyResult<Sparse<'py>> {
        let rhs = array::<f64>(rhs)?;
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_sparse(h, n, |h, v, nz, ix| h.get_basis_solve(&padded(&rhs, n), v, Some(nz), Some(ix)))
        })?;
        Ok(sparse(py, r))
    }
    #[pyo3(name = "getBasisTransposeSolve")]
    fn get_basis_transpose_solve<'py>(&self, py: Python<'py>, rhs: &Bound<'py, PyAny>) -> PyResult<Dense<'py>> {
        let rhs = array::<f64>(rhs)?;
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_dense(h, n, |h, v| h.get_basis_transpose_solve(&padded(&rhs, n), v, None, None))
        })?;
        Ok(dense(py, r))
    }
    #[pyo3(name = "getBasisTransposeSolveSparse")]
    fn get_basis_transpose_solve_sparse<'py>(&self, py: Python<'py>, rhs: &Bound<'py, PyAny>) -> PyResult<Sparse<'py>> {
        let rhs = array::<f64>(rhs)?;
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_sparse(h, n, |h, v, nz, ix| h.get_basis_transpose_solve(&padded(&rhs, n), v, Some(nz), Some(ix)))
        })?;
        Ok(sparse(py, r))
    }
    #[pyo3(name = "getReducedRow")]
    fn get_reduced_row<'py>(&self, py: Python<'py>, row: HighsInt) -> PyResult<Dense<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_col() as usize;
            solve_dense(h, n, |h, v| h.get_reduced_row(row, v, None, None, None))
        })?;
        Ok(dense(py, r))
    }
    /// As in the reference, the vectors have one entry per row, not per column.
    #[pyo3(name = "getReducedRowSparse")]
    fn get_reduced_row_sparse<'py>(&self, py: Python<'py>, row: HighsInt) -> PyResult<Sparse<'py>> {
        let r = self.with(py, |h| {
            let (m, n) = (h.get_num_row() as usize, h.get_num_col() as usize);
            // The solver writes one entry per column; the reference's buffer
            // has one per row. Give the solver room and return the row count.
            let mut r = solve_sparse(h, m.max(n), |h, v, nz, ix| h.get_reduced_row(row, v, Some(nz), Some(ix), None));
            r.1.truncate(m);
            r.3.truncate(m);
            r
        })?;
        Ok(sparse(py, r))
    }
    #[pyo3(name = "getReducedColumn")]
    fn get_reduced_column<'py>(&self, py: Python<'py>, col: HighsInt) -> PyResult<Dense<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_dense(h, n, |h, v| h.get_reduced_column(col, v, None, None))
        })?;
        Ok(dense(py, r))
    }
    #[pyo3(name = "getReducedColumnSparse")]
    fn get_reduced_column_sparse<'py>(&self, py: Python<'py>, col: HighsInt) -> PyResult<Sparse<'py>> {
        let r = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            solve_sparse(h, n, |h, v, nz, ix| h.get_reduced_column(col, v, Some(nz), Some(ix)))
        })?;
        Ok(sparse(py, r))
    }

    #[pyo3(name = "getFixedLp")]
    fn get_fixed_lp(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, PyHighsLp)> {
        self.with(py, |h| {
            let mut lp = HighsLp::default();
            let s = h.get_fixed_lp(&mut lp);
            (st(s), PyHighsLp::from(lp))
        })
    }

    #[pyo3(name = "getDualRayExist")]
    fn get_dual_ray_exist(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, bool)> {
        self.with(py, |h| {
            let mut has = false;
            let s = h.get_dual_ray(&mut has, None);
            (st(s), has)
        })
    }
    #[pyo3(name = "getDualRay")]
    fn get_dual_ray<'py>(&self, py: Python<'py>) -> PyResult<(PyHighsStatus, bool, Bound<'py, PyArray1<f64>>)> {
        let (s, has, v) = self.with(py, |h| {
            let n = h.get_num_row() as usize;
            let mut has = false;
            let mut v = vec![0.0; n];
            let s = if n > 0 { h.get_dual_ray(&mut has, Some(&mut v)) } else { HighsStatus::kOk };
            (s, has, v)
        })?;
        Ok((st(s), has, np(py, v)))
    }
    #[pyo3(name = "getDualUnboundednessDirectionExist")]
    fn get_dual_unboundedness_direction_exist(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, bool)> {
        self.with(py, |h| {
            let mut has = false;
            let s = h.get_dual_unboundedness_direction(&mut has, None);
            (st(s), has)
        })
    }
    #[pyo3(name = "getDualUnboundednessDirection")]
    fn get_dual_unboundedness_direction<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(PyHighsStatus, bool, Bound<'py, PyArray1<f64>>)> {
        let (s, has, v) = self.with(py, |h| {
            let n = h.get_num_col() as usize;
            let mut has = false;
            let mut v = vec![0.0; n];
            let s = if n > 0 { h.get_dual_unboundedness_direction(&mut has, Some(&mut v)) } else { HighsStatus::kOk };
            (s, has, v)
        })?;
        Ok((st(s), has, np(py, v)))
    }
    #[pyo3(name = "getPrimalRayExist")]
    fn get_primal_ray_exist(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, bool)> {
        self.with(py, |h| {
            let mut has = false;
            let s = h.get_primal_ray(&mut has, None);
            (st(s), has)
        })
    }
    #[pyo3(name = "getPrimalRay")]
    fn get_primal_ray<'py>(&self, py: Python<'py>) -> PyResult<(PyHighsStatus, bool, Bound<'py, PyArray1<f64>>)> {
        let (s, has, v) = self.with(py, |h| {
            let n = h.get_num_col() as usize;
            let mut has = false;
            let mut v = vec![0.0; n];
            let s = if n > 0 { h.get_primal_ray(&mut has, Some(&mut v)) } else { HighsStatus::kOk };
            (s, has, v)
        })?;
        Ok((st(s), has, np(py, v)))
    }

    #[pyo3(name = "getNumCol")]
    fn get_num_col(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.get_num_col())
    }
    #[pyo3(name = "getNumRow")]
    fn get_num_row(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.get_num_row())
    }
    #[pyo3(name = "getNumNz")]
    fn get_num_nz(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.get_num_nz())
    }
    #[pyo3(name = "getHessianNumNz")]
    fn get_hessian_num_nz(&self, py: Python<'_>) -> PyResult<HighsInt> {
        self.with(py, |h| h.get_hessian_num_nz())
    }
    #[pyo3(name = "getObjectiveSense")]
    fn get_objective_sense(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, PyObjSense)> {
        self.with(py, |h| {
            let mut sense = ObjSense::kMinimize;
            let s = h.get_objective_sense(&mut sense);
            (st(s), PyObjSense::from(sense))
        })
    }
    #[pyo3(name = "getObjectiveOffset")]
    fn get_objective_offset(&self, py: Python<'_>) -> PyResult<(PyHighsStatus, f64)> {
        self.with(py, |h| {
            let mut offset = 0.0;
            let s = h.get_objective_offset(&mut offset);
            (st(s), offset)
        })
    }

    #[pyo3(name = "getCol")]
    fn get_col(&self, py: Python<'_>, col: HighsInt) -> PyResult<(PyHighsStatus, f64, f64, f64, HighsInt)> {
        self.with(py, |h| {
            let (mut c, mut l, mut u) = ([0.0], [0.0], [0.0]);
            let (mut num_col, mut num_nz) = (0, 0);
            let s = h.get_cols_by_set(
                1, &[col], &mut num_col, &mut c, &mut l, &mut u, &mut num_nz, &mut [], &mut [], &mut [],
            );
            (st(s), c[0], l[0], u[0], num_nz)
        })
    }
    #[pyo3(name = "getColEntries")]
    fn get_col_entries<'py>(
        &self,
        py: Python<'py>,
        col: HighsInt,
    ) -> PyResult<(PyHighsStatus, Bound<'py, PyArray1<HighsInt>>, Bound<'py, PyArray1<f64>>)> {
        let (s, ix, v) = self.with(py, |h| {
            let (mut num_col, mut num_nz) = (0, 0);
            h.get_cols_by_set(1, &[col], &mut num_col, &mut [], &mut [], &mut [], &mut num_nz, &mut [], &mut [], &mut []);
            let nz = num_nz.max(1) as usize;
            let (mut start, mut ix, mut v) = ([0 as HighsInt], vec![0 as HighsInt; nz], vec![0.0; nz]);
            let s = h.get_cols_by_set(
                1, &[col], &mut num_col, &mut [], &mut [], &mut [], &mut num_nz, &mut start, &mut ix, &mut v,
            );
            (s, ix, v)
        })?;
        Ok((st(s), np(py, ix), np(py, v)))
    }
    #[pyo3(name = "getColIntegrality")]
    fn get_col_integrality(&self, py: Python<'_>, col: HighsInt) -> PyResult<(PyHighsStatus, PyHighsVarType)> {
        self.with(py, |h| {
            let mut t = HighsVarType::kContinuous;
            let s = h.get_col_integrality(col, &mut t);
            (st(s), PyHighsVarType::from(t))
        })
    }
    #[pyo3(name = "getRow")]
    fn get_row(&self, py: Python<'_>, row: HighsInt) -> PyResult<(PyHighsStatus, f64, f64, HighsInt)> {
        self.with(py, |h| {
            let (mut l, mut u) = ([0.0], [0.0]);
            let (mut num_row, mut num_nz) = (0, 0);
            let s = h.get_rows_by_set(1, &[row], &mut num_row, &mut l, &mut u, &mut num_nz, &mut [], &mut [], &mut []);
            (st(s), l[0], u[0], num_nz)
        })
    }
    #[pyo3(name = "getRowEntries")]
    fn get_row_entries<'py>(
        &self,
        py: Python<'py>,
        row: HighsInt,
    ) -> PyResult<(PyHighsStatus, Bound<'py, PyArray1<HighsInt>>, Bound<'py, PyArray1<f64>>)> {
        let (s, ix, v) = self.with(py, |h| {
            let (mut num_row, mut num_nz) = (0, 0);
            h.get_rows_by_set(1, &[row], &mut num_row, &mut [], &mut [], &mut num_nz, &mut [], &mut [], &mut []);
            let nz = num_nz.max(1) as usize;
            let (mut start, mut ix, mut v) = ([0 as HighsInt], vec![0 as HighsInt; nz], vec![0.0; nz]);
            let s = h.get_rows_by_set(1, &[row], &mut num_row, &mut [], &mut [], &mut num_nz, &mut start, &mut ix, &mut v);
            (s, ix, v)
        })?;
        Ok((st(s), np(py, ix), np(py, v)))
    }

    #[pyo3(name = "getCols")]
    #[allow(clippy::type_complexity)]
    fn get_cols<'py>(
        &self,
        py: Python<'py>,
        num_set_entries: HighsInt,
        indices: &Bound<'py, PyAny>,
    ) -> PyResult<(
        PyHighsStatus,
        HighsInt,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        HighsInt,
    )> {
        let set = array::<HighsInt>(indices)?;
        let (s, num_col, c, l, u, num_nz) = self.with(py, |h| {
            let dim = num_set_entries.max(1) as usize;
            let (mut c, mut l, mut u) = (vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]);
            let (mut num_col, mut num_nz) = (0, 0);
            let s = h.get_cols_by_set(
                num_set_entries, &set, &mut num_col, &mut c, &mut l, &mut u, &mut num_nz, &mut [], &mut [], &mut [],
            );
            (s, num_col, c, l, u, num_nz)
        })?;
        Ok((st(s), num_col, np(py, c), np(py, l), np(py, u), num_nz))
    }
    #[pyo3(name = "getColsEntries")]
    #[allow(clippy::type_complexity)]
    fn get_cols_entries<'py>(
        &self,
        py: Python<'py>,
        num_set_entries: HighsInt,
        indices: &Bound<'py, PyAny>,
    ) -> PyResult<(
        PyHighsStatus,
        Bound<'py, PyArray1<HighsInt>>,
        Bound<'py, PyArray1<HighsInt>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let set = array::<HighsInt>(indices)?;
        let (s, start, ix, v) = self.with(py, |h| {
            let dim = num_set_entries.max(1) as usize;
            let (mut num_col, mut num_nz) = (0, 0);
            h.get_cols_by_set(
                num_set_entries, &set, &mut num_col, &mut [], &mut [], &mut [], &mut num_nz, &mut [], &mut [], &mut [],
            );
            let nz = num_nz.max(1) as usize;
            let (mut start, mut ix, mut v) = (vec![0 as HighsInt; dim], vec![0 as HighsInt; nz], vec![0.0; nz]);
            let s = h.get_cols_by_set(
                num_set_entries, &set, &mut num_col, &mut [], &mut [], &mut [], &mut num_nz, &mut start, &mut ix, &mut v,
            );
            (s, start, ix, v)
        })?;
        Ok((st(s), np(py, start), np(py, ix), np(py, v)))
    }
    #[pyo3(name = "getRows")]
    #[allow(clippy::type_complexity)]
    fn get_rows<'py>(
        &self,
        py: Python<'py>,
        num_set_entries: HighsInt,
        indices: &Bound<'py, PyAny>,
    ) -> PyResult<(PyHighsStatus, HighsInt, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, HighsInt)> {
        let set = array::<HighsInt>(indices)?;
        let (s, num_row, l, u, num_nz) = self.with(py, |h| {
            let dim = num_set_entries.max(1) as usize;
            let (mut l, mut u) = (vec![0.0; dim], vec![0.0; dim]);
            let (mut num_row, mut num_nz) = (0, 0);
            let s = h.get_rows_by_set(
                num_set_entries, &set, &mut num_row, &mut l, &mut u, &mut num_nz, &mut [], &mut [], &mut [],
            );
            (s, num_row, l, u, num_nz)
        })?;
        Ok((st(s), num_row, np(py, l), np(py, u), num_nz))
    }
    #[pyo3(name = "getRowsEntries")]
    #[allow(clippy::type_complexity)]
    fn get_rows_entries<'py>(
        &self,
        py: Python<'py>,
        num_set_entries: HighsInt,
        indices: &Bound<'py, PyAny>,
    ) -> PyResult<(
        PyHighsStatus,
        Bound<'py, PyArray1<HighsInt>>,
        Bound<'py, PyArray1<HighsInt>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let set = array::<HighsInt>(indices)?;
        let (s, start, ix, v) = self.with(py, |h| {
            let dim = num_set_entries.max(1) as usize;
            let (mut num_row, mut num_nz) = (0, 0);
            h.get_rows_by_set(num_set_entries, &set, &mut num_row, &mut [], &mut [], &mut num_nz, &mut [], &mut [], &mut []);
            let nz = num_nz.max(1) as usize;
            let (mut start, mut ix, mut v) = (vec![0 as HighsInt; dim], vec![0 as HighsInt; nz], vec![0.0; nz]);
            let s = h.get_rows_by_set(
                num_set_entries, &set, &mut num_row, &mut [], &mut [], &mut num_nz, &mut start, &mut ix, &mut v,
            );
            (s, start, ix, v)
        })?;
        Ok((st(s), np(py, start), np(py, ix), np(py, v)))
    }

    #[pyo3(name = "getColName")]
    fn get_col_name(&self, py: Python<'_>, col: HighsInt) -> PyResult<(PyHighsStatus, String)> {
        self.with(py, |h| {
            let mut name = String::new();
            let s = h.get_col_name(col, &mut name);
            (st(s), name)
        })
    }
    #[pyo3(name = "getColByName")]
    fn get_col_by_name(&self, py: Python<'_>, name: &str) -> PyResult<(PyHighsStatus, HighsInt)> {
        self.with(py, |h| {
            let mut col = 0;
            let s = h.get_col_by_name(name, &mut col);
            (st(s), col)
        })
    }
    #[pyo3(name = "getRowName")]
    fn get_row_name(&self, py: Python<'_>, row: HighsInt) -> PyResult<(PyHighsStatus, String)> {
        self.with(py, |h| {
            let mut name = String::new();
            let s = h.get_row_name(row, &mut name);
            (st(s), name)
        })
    }
    #[pyo3(name = "getRowByName")]
    fn get_row_by_name(&self, py: Python<'_>, name: &str) -> PyResult<(PyHighsStatus, HighsInt)> {
        self.with(py, |h| {
            let mut row = 0;
            let s = h.get_row_by_name(name, &mut row);
            (st(s), row)
        })
    }

    #[pyo3(name = "writeModel")]
    fn write_model(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_model(filename)))
    }
    #[pyo3(name = "writePresolvedModel")]
    fn write_presolved_model(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_presolved_model(filename)))
    }
    #[pyo3(name = "writeIisModel")]
    fn write_iis_model(&self, py: Python<'_>, filename: &str) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.write_iis_model(filename)))
    }
    fn crossover(&self, py: Python<'_>, solution: PyRef<'_, PyHighsSolution>) -> PyResult<PyHighsStatus> {
        let s = solution.inner.clone();
        self.with(py, |h| st(h.crossover(&s)))
    }
    #[pyo3(name = "changeObjectiveSense")]
    fn change_objective_sense(&self, py: Python<'_>, sense: PyObjSense) -> PyResult<PyHighsStatus> {
        let sense: ObjSense = sense.into();
        self.with(py, |h| st(h.change_objective_sense(sense)))
    }
    #[pyo3(name = "changeObjectiveOffset")]
    fn change_objective_offset(&self, py: Python<'_>, offset: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.change_objective_offset(offset)))
    }
    #[pyo3(name = "changeColIntegrality")]
    fn change_col_integrality(&self, py: Python<'_>, col: HighsInt, integrality: PyHighsVarType) -> PyResult<PyHighsStatus> {
        let t: HighsVarType = integrality.into();
        self.with(py, |h| st(h.change_col_integrality(col, t)))
    }
    #[pyo3(name = "changeColCost")]
    fn change_col_cost(&self, py: Python<'_>, col: HighsInt, cost: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.change_col_cost(col, cost)))
    }
    #[pyo3(name = "changeColBounds")]
    fn change_col_bounds(&self, py: Python<'_>, col: HighsInt, lower: f64, upper: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.change_col_bounds(col, lower, upper)))
    }
    #[pyo3(name = "changeRowBounds")]
    fn change_row_bounds(&self, py: Python<'_>, row: HighsInt, lower: f64, upper: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.change_row_bounds(row, lower, upper)))
    }
    #[pyo3(name = "changeCoeff")]
    fn change_coeff(&self, py: Python<'_>, row: HighsInt, col: HighsInt, value: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.change_coeff(row, col, value)))
    }

    #[pyo3(name = "addRows")]
    #[allow(clippy::too_many_arguments)]
    fn add_rows(
        &self,
        py: Python<'_>,
        num_row: HighsInt,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
        num_new_nz: HighsInt,
        starts: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (l, u) = (array::<f64>(lower)?, array::<f64>(upper)?);
        let (s, i, v) = (array::<HighsInt>(starts)?, array::<HighsInt>(indices)?, array::<f64>(values)?);
        self.with(py, |h| st(h.add_rows(num_row, &l, &u, num_new_nz, &s, &i, &v)))
    }
    #[pyo3(name = "addRow")]
    fn add_row(
        &self,
        py: Python<'_>,
        lower: f64,
        upper: f64,
        num_new_nz: HighsInt,
        indices: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (i, v) = (array::<HighsInt>(indices)?, array::<f64>(values)?);
        self.with(py, |h| st(h.add_row(lower, upper, num_new_nz, &i, &v)))
    }
    #[pyo3(name = "addCol")]
    #[allow(clippy::too_many_arguments)]
    fn add_col(
        &self,
        py: Python<'_>,
        cost: f64,
        lower: f64,
        upper: f64,
        num_new_nz: HighsInt,
        indices: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (i, v) = (array::<HighsInt>(indices)?, array::<f64>(values)?);
        self.with(py, |h| st(h.add_col(cost, lower, upper, num_new_nz, &i, &v)))
    }
    #[pyo3(name = "addCols")]
    #[allow(clippy::too_many_arguments)]
    fn add_cols(
        &self,
        py: Python<'_>,
        num_col: HighsInt,
        cost: &Bound<'_, PyAny>,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
        num_new_nz: HighsInt,
        starts: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (c, l, u) = (array::<f64>(cost)?, array::<f64>(lower)?, array::<f64>(upper)?);
        let (s, i, v) = (array::<HighsInt>(starts)?, array::<HighsInt>(indices)?, array::<f64>(values)?);
        self.with(py, |h| st(h.add_cols(num_col, &c, &l, &u, num_new_nz, &s, &i, &v)))
    }
    #[pyo3(name = "addVar")]
    fn add_var(&self, py: Python<'_>, lower: f64, upper: f64) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.add_var(lower, upper)))
    }
    #[pyo3(name = "addVars")]
    fn add_vars(
        &self,
        py: Python<'_>,
        num_vars: HighsInt,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (l, u) = (array::<f64>(lower)?, array::<f64>(upper)?);
        self.with(py, |h| st(h.add_vars(num_vars, &l, &u)))
    }
    #[pyo3(name = "ensureColwise")]
    fn ensure_colwise(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.ensure_colwise()))
    }
    #[pyo3(name = "ensureRowwise")]
    fn ensure_rowwise(&self, py: Python<'_>) -> PyResult<PyHighsStatus> {
        self.with(py, |h| st(h.ensure_rowwise()))
    }
    #[pyo3(name = "changeColsCost")]
    fn change_cols_cost(
        &self,
        py: Python<'_>,
        num_set_entries: HighsInt,
        indices: &Bound<'_, PyAny>,
        cost: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (i, c) = (array::<HighsInt>(indices)?, array::<f64>(cost)?);
        self.with(py, |h| st(h.change_cols_cost_by_set(num_set_entries, &i, &c)))
    }
    #[pyo3(name = "changeColsBounds")]
    fn change_cols_bounds(
        &self,
        py: Python<'_>,
        num_set_entries: HighsInt,
        indices: &Bound<'_, PyAny>,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (i, l, u) = (array::<HighsInt>(indices)?, array::<f64>(lower)?, array::<f64>(upper)?);
        self.with(py, |h| st(h.change_cols_bounds_by_set(num_set_entries, &i, &l, &u)))
    }
    #[pyo3(name = "changeColsIntegrality")]
    fn change_cols_integrality(
        &self,
        py: Python<'_>,
        num_set_entries: HighsInt,
        indices: &Bound<'_, PyAny>,
        integrality: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (i, t) = (array::<HighsInt>(indices)?, var_types(integrality)?);
        self.with(py, |h| st(h.change_cols_integrality_by_set(num_set_entries, &i, &t)))
    }
    #[pyo3(name = "changeRowsBounds")]
    fn change_rows_bounds(
        &self,
        py: Python<'_>,
        num_set_entries: HighsInt,
        indices: &Bound<'_, PyAny>,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
    ) -> PyResult<PyHighsStatus> {
        let (i, l, u) = (array::<HighsInt>(indices)?, array::<f64>(lower)?, array::<f64>(upper)?);
        self.with(py, |h| st(h.change_rows_bounds_by_set(num_set_entries, &i, &l, &u)))
    }
    #[pyo3(name = "deleteCols")]
    fn delete_cols(&self, py: Python<'_>, num_set_entries: HighsInt, indices: &Bound<'_, PyAny>) -> PyResult<PyHighsStatus> {
        let i = array::<HighsInt>(indices)?;
        self.with(py, |h| st(h.delete_cols_by_set(num_set_entries, &i)))
    }
    /// The reference binds `deleteVars` to the same helper as `deleteCols`.
    #[pyo3(name = "deleteVars")]
    fn delete_vars(&self, py: Python<'_>, num_set_entries: HighsInt, indices: &Bound<'_, PyAny>) -> PyResult<PyHighsStatus> {
        self.delete_cols(py, num_set_entries, indices)
    }
    #[pyo3(name = "deleteRows")]
    fn delete_rows(&self, py: Python<'_>, num_set_entries: HighsInt, indices: &Bound<'_, PyAny>) -> PyResult<PyHighsStatus> {
        let i = array::<HighsInt>(indices)?;
        self.with(py, |h| st(h.delete_rows_by_set(num_set_entries, &i)))
    }

    /// setSolution(HighsSolution) and setSolution(num_entries, index, value).
    #[pyo3(name = "setSolution", signature = (*args))]
    fn set_solution(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<PyHighsStatus> {
        match args.len() {
            1 => {
                let Ok(s) = args.get_item(0)?.cast::<PyHighsSolution>().map(|s| s.borrow().inner.clone()) else {
                    return Err(no_overload("setSolution", args));
                };
                self.with(py, |h| st(h.set_solution(&s)))
            }
            3 => {
                let n: HighsInt = args.get_item(0)?.extract()?;
                let i = array::<HighsInt>(&args.get_item(1)?)?;
                let v = array::<f64>(&args.get_item(2)?)?;
                self.with(py, |h| st(h.set_sparse_solution(n, &i, &v)))
            }
            _ => Err(no_overload("setSolution", args)),
        }
    }
    /// setBasis(HighsBasis) and setBasis() for the logical basis.
    #[pyo3(name = "setBasis", signature = (*args))]
    fn set_basis(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<PyHighsStatus> {
        match args.len() {
            0 => self.with(py, |h| st(h.set_logical_basis())),
            1 => {
                let Ok(b) = args.get_item(0)?.cast::<PyHighsBasis>().map(|b| b.borrow().inner.clone()) else {
                    return Err(no_overload("setBasis", args));
                };
                self.with(py, |h| st(h.set_basis(&b, "")))
            }
            _ => Err(no_overload("setBasis", args)),
        }
    }

    #[pyo3(name = "modelStatusToString")]
    fn model_status_to_string(&self, py: Python<'_>, status: PyHighsModelStatus) -> PyResult<String> {
        let s: HighsModelStatus = status.into();
        self.with(py, |h| h.model_status_to_string(s))
    }
    #[pyo3(name = "solutionStatusToString")]
    fn solution_status_to_string(&self, py: Python<'_>, status: HighsInt) -> PyResult<String> {
        self.with(py, |h| h.solution_status_to_string(status))
    }
    #[pyo3(name = "basisStatusToString")]
    fn basis_status_to_string(&self, py: Python<'_>, status: PyHighsBasisStatus) -> PyResult<String> {
        let s: HighsBasisStatus = status.into();
        self.with(py, |h| h.basis_status_to_string(s))
    }
    #[pyo3(name = "basisValidityToString")]
    fn basis_validity_to_string(&self, py: Python<'_>, validity: HighsInt) -> PyResult<String> {
        self.with(py, |h| h.basis_validity_to_string(validity))
    }
}

/// The C++ reads `num_row` entries from the caller's buffer; a shorter one is
/// zero-filled here instead of being read past its end.
fn padded(rhs: &[f64], n: usize) -> Vec<f64> {
    let mut v = rhs.to_vec();
    v.resize(v.len().max(n), 0.0);
    v
}
