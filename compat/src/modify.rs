//! Ported from reference/highs_c_api.cpp; see lib.rs for the shared pointer helpers.
//!
//! Lines 560 to 1200 of the dispatcher: basis and solution access, model
//! modification, and model queries. The Rust methods check the length of every
//! slice, so a null C array becomes an empty slice wherever the C++ method
//! reports a null argument itself; that keeps its checks and messages.
#![allow(non_snake_case)]

use std::ffi::{c_char, c_double, c_void};

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{HighsBasisStatus, HighsVarType, ObjSense, kHighsInf};
use highs::lp_data::h_struct::{HighsBasis, HighsSolution};
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

use crate::{ERROR, c_str, copy_out, highs_mut, highs_ref, put};

// The C header's kHighsMaximumStringLength: the size of a name buffer.
const MAXIMUM_STRING_LENGTH: usize = 512;

/// SAFETY: `ptr` is null or readable for `len` values when `len` is positive.
/// A null pointer or a non-positive length gives an empty slice.
unsafe fn arg<'a, T>(ptr: *const T, len: HighsInt) -> &'a [T] {
    if ptr.is_null() || len <= 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(ptr, len as usize) }
}

/// SAFETY: `ptr` is null or writable for `len` values when `len` is positive,
/// and not aliased. A null pointer or a non-positive length gives an empty slice.
unsafe fn arg_mut<'a, T>(ptr: *mut T, len: HighsInt) -> &'a mut [T] {
    if ptr.is_null() || len <= 0 {
        return &mut [];
    }
    unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) }
}

/// SAFETY: as for `arg_mut`. A null pointer is None: an output not wanted.
unsafe fn out<'a, T>(ptr: *mut T, len: HighsInt) -> Option<&'a mut [T]> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Forwarded contract.
    Some(unsafe { arg_mut(ptr, len) })
}

/// The number of entries of the interval [from, to] in [0, dim), or 0 where the
/// interval is empty or out of range, which the Rust method then refuses.
fn range_len(from: HighsInt, to: HighsInt, dim: HighsInt) -> HighsInt {
    if 0 <= from && from <= to && to < dim { to - from + 1 } else { 0 }
}

/// SAFETY: `handle` is null or a live handle from Highs_create, not aliased.
unsafe fn call(handle: *mut c_void, f: impl FnOnce(&mut Highs) -> HighsStatus) -> HighsInt {
    // SAFETY: Forwarded contract.
    unsafe { highs_mut(handle) }.map_or(ERROR, |h| f(h) as HighsInt)
}

fn var_types(integrality: &[HighsInt]) -> Option<Vec<HighsVarType>> {
    integrality.iter().map(|&i| HighsVarType::from_int(i)).collect()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getBasis(
    highs: *const c_void,
    col_status: *mut HighsInt,
    row_status: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { highs_ref(highs) }) else {
        return ERROR;
    };
    let basis = h.get_basis();
    if !basis.valid {
        return ERROR;
    }
    let (cols, rows) = (basis.col_status.len(), basis.row_status.len());
    if (cols > 0 && col_status.is_null()) || (rows > 0 && row_status.is_null()) {
        return ERROR;
    }
    for (i, s) in basis.col_status.iter().enumerate() {
        // SAFETY: The caller supplies storage for every column of the model.
        unsafe { col_status.add(i).write(*s as HighsInt) };
    }
    for (i, s) in basis.row_status.iter().enumerate() {
        // SAFETY: The caller supplies storage for every row of the model.
        unsafe { row_status.add(i).write(*s as HighsInt) };
    }
    HighsStatus::kOk as HighsInt
}

macro_rules! get_ray {
    ($api:ident, $method:ident, $dim:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(
            highs: *const c_void,
            has_ray: *mut HighsInt,
            ray_value: *mut c_double,
        ) -> HighsInt {
            if has_ray.is_null() {
                return ERROR;
            }
            // SAFETY: The caller supplies a live handle, a writable flag and
            // null or storage for the documented dimension of the model.
            unsafe {
                let Some(h) = highs_mut(highs.cast_mut()) else {
                    return ERROR;
                };
                let mut v = false;
                let status = h.$method(&mut v, out(ray_value, h.$dim()));
                has_ray.write(v as HighsInt);
                status as HighsInt
            }
        }
    };
}

get_ray!(Highs_getDualRay, get_dual_ray, get_num_row);
get_ray!(Highs_getDualUnboundednessDirection, get_dual_unboundedness_direction, get_num_col);
get_ray!(Highs_getPrimalRay, get_primal_ray, get_num_col);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getObjectiveValue(highs: *const c_void) -> c_double {
    // SAFETY: The caller supplies a live handle.
    unsafe { highs_ref(highs) }.map_or(ERROR as c_double, Highs::get_objective_value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getBasicVariables(
    highs: *const c_void,
    basic_variables: *mut HighsInt,
) -> HighsInt {
    if basic_variables.is_null() {
        return ERROR;
    }
    // SAFETY: The caller supplies a live handle and storage for every row.
    unsafe {
        call(highs.cast_mut(), |h| {
            let rows = h.get_num_row();
            h.get_basic_variables(arg_mut(basic_variables, rows))
        })
    }
}

// getBasisInverseRow/Col, getReducedRow/Column: an index, a dense vector of
// `$dim` entries, an optional count and optional indices of `$dim` entries.
macro_rules! basis_vector {
    ($api:ident, $dim:ident, |$h:ident, $i:ident, $v:ident, $nz:ident, $ix:ident| $body:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(
            highs: *const c_void,
            index: HighsInt,
            vector: *mut c_double,
            num_nz: *mut HighsInt,
            indices: *mut HighsInt,
        ) -> HighsInt {
            if vector.is_null() {
                return ERROR;
            }
            // SAFETY: The caller supplies a live handle, storage for the
            // dimension of the vector and, when not null, the count and indices.
            unsafe {
                call(highs.cast_mut(), |$h| {
                    let dim = $h.$dim();
                    let ($i, $v, $nz, $ix) =
                        (index, arg_mut(vector, dim), out(num_nz, 1), out(indices, dim));
                    $body
                })
            }
        }
    };
}

basis_vector!(Highs_getBasisInverseRow, get_num_row, |h, i, v, nz, ix| h
    .get_basis_inverse_row(i, v, nz, ix));
basis_vector!(Highs_getBasisInverseCol, get_num_row, |h, i, v, nz, ix| h
    .get_basis_inverse_col(i, v, nz, ix));
basis_vector!(Highs_getReducedRow, get_num_col, |h, i, v, nz, ix| h
    .get_reduced_row(i, v, nz, ix, None));
basis_vector!(Highs_getReducedColumn, get_num_row, |h, i, v, nz, ix| h
    .get_reduced_column(i, v, nz, ix));

macro_rules! basis_solve {
    ($api:ident, $method:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(
            highs: *const c_void,
            rhs: *const c_double,
            solution_vector: *mut c_double,
            solution_num_nz: *mut HighsInt,
            solution_index: *mut HighsInt,
        ) -> HighsInt {
            if rhs.is_null() || solution_vector.is_null() {
                return ERROR;
            }
            // SAFETY: The caller supplies a live handle, a right-hand side and
            // a solution of one entry per row and, when not null, the count
            // and indices.
            unsafe {
                call(highs.cast_mut(), |h| {
                    let rows = h.get_num_row();
                    h.$method(
                        arg(rhs, rows),
                        arg_mut(solution_vector, rows),
                        out(solution_num_nz, 1),
                        out(solution_index, rows),
                    )
                })
            }
        }
    };
}

basis_solve!(Highs_getBasisSolve, get_basis_solve);
basis_solve!(Highs_getBasisTransposeSolve, get_basis_transpose_solve);

/// SAFETY: `status` is readable for `len` values when `len` is positive.
unsafe fn basis_statuses(status: *const HighsInt, len: HighsInt) -> Option<Vec<HighsBasisStatus>> {
    if len <= 0 {
        return Some(Vec::new());
    }
    if status.is_null() {
        return None;
    }
    // SAFETY: Forwarded contract.
    unsafe { arg(status, len) }.iter().map(|&s| HighsBasisStatus::from_int(s)).collect()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setBasis(
    highs: *mut c_void,
    col_status: *const HighsInt,
    row_status: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a status for
    // every column and row of the model.
    unsafe {
        call(highs, |h| {
            let mut basis = HighsBasis::default();
            let (Some(cols), Some(rows)) = (
                basis_statuses(col_status, h.get_num_col()),
                basis_statuses(row_status, h.get_num_row()),
            ) else {
                return HighsStatus::kError;
            };
            basis.col_status = cols;
            basis.row_status = rows;
            h.set_basis(&basis, "")
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setLogicalBasis(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, Highs::set_logical_basis) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setSolution(
    highs: *mut c_void,
    col_value: *const c_double,
    row_value: *const c_double,
    col_dual: *const c_double,
    row_dual: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and, for each array
    // not null, a value for every column or row of the model.
    unsafe {
        call(highs, |h| {
            let (cols, rows) = (h.get_num_col(), h.get_num_row());
            let solution = HighsSolution {
                col_value: arg(col_value, cols).to_vec(),
                col_dual: arg(col_dual, cols).to_vec(),
                row_value: arg(row_value, rows).to_vec(),
                row_dual: arg(row_dual, rows).to_vec(),
                ..HighsSolution::default()
            };
            h.set_solution(&solution)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setSparseSolution(
    highs: *mut c_void,
    num_entries: HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and arrays of
    // num_entries values, index possibly null.
    unsafe {
        call(highs, |h| {
            h.set_sparse_solution(num_entries, arg(index, num_entries), arg(value, num_entries))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRunTime(highs: *const c_void) -> c_double {
    // SAFETY: The caller supplies a live handle.
    unsafe { highs_ref(highs) }.map_or(ERROR as c_double, Highs::get_run_time)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_zeroAllClocks(highs: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle, not in use elsewhere.
    unsafe {
        call(highs.cast_mut(), |h| {
            h.zero_all_clocks();
            HighsStatus::kOk
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addCol(
    highs: *mut c_void,
    cost: c_double,
    lower: c_double,
    upper: c_double,
    num_new_nz: HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_new_nz
    // indices and values.
    unsafe {
        call(highs, |h| {
            h.add_col(cost, lower, upper, num_new_nz, arg(index, num_new_nz), arg(value, num_new_nz))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addCols(
    highs: *mut c_void,
    num_new_col: HighsInt,
    costs: *const c_double,
    lower: *const c_double,
    upper: *const c_double,
    num_new_nz: HighsInt,
    starts: *const HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // Starts are read only when there are nonzeros.
    let num_starts = if num_new_nz > 0 { num_new_col } else { 0 };
    // SAFETY: The caller supplies a live exclusive handle, num_new_col costs,
    // bounds and (with nonzeros) starts, and num_new_nz indices and values.
    unsafe {
        call(highs, |h| {
            h.add_cols(
                num_new_col,
                arg(costs, num_new_col),
                arg(lower, num_new_col),
                arg(upper, num_new_col),
                num_new_nz,
                arg(starts, num_starts),
                arg(index, num_new_nz),
                arg(value, num_new_nz),
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addVar(highs: *mut c_void, lower: c_double, upper: c_double) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.add_var(lower, upper)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addVars(
    highs: *mut c_void,
    num_new_var: HighsInt,
    lower: *const c_double,
    upper: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_new_var bounds.
    unsafe {
        call(highs, |h| h.add_vars(num_new_var, arg(lower, num_new_var), arg(upper, num_new_var)))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addRow(
    highs: *mut c_void,
    lower: c_double,
    upper: c_double,
    num_new_nz: HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_new_nz
    // indices and values.
    unsafe {
        call(highs, |h| {
            h.add_row(lower, upper, num_new_nz, arg(index, num_new_nz), arg(value, num_new_nz))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addRows(
    highs: *mut c_void,
    num_new_row: HighsInt,
    lower: *const c_double,
    upper: *const c_double,
    num_new_nz: HighsInt,
    starts: *const HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // Starts are read only when there are nonzeros.
    let num_starts = if num_new_nz > 0 { num_new_row } else { 0 };
    // SAFETY: The caller supplies a live exclusive handle, num_new_row bounds
    // and (with nonzeros) starts, and num_new_nz indices and values.
    unsafe {
        call(highs, |h| {
            h.add_rows(
                num_new_row,
                arg(lower, num_new_row),
                arg(upper, num_new_row),
                num_new_nz,
                arg(starts, num_starts),
                arg(index, num_new_nz),
                arg(value, num_new_nz),
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_ensureColwise(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, Highs::ensure_colwise) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_ensureRowwise(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, Highs::ensure_rowwise) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeObjectiveSense(highs: *mut c_void, sense: HighsInt) -> HighsInt {
    // As in C++, anything but kMaximize means kMinimize.
    let sense = if sense == ObjSense::kMaximize as HighsInt {
        ObjSense::kMaximize
    } else {
        ObjSense::kMinimize
    };
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_objective_sense(sense)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeObjectiveOffset(highs: *mut c_void, offset: c_double) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_objective_offset(offset)) }
}

// An integrality that is not a HighsVarType enumerator is refused with kError:
// the Rust enum cannot hold the out-of-range value C++ would cast to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColIntegrality(
    highs: *mut c_void,
    col: HighsInt,
    integrality: HighsInt,
) -> HighsInt {
    let Some(ty) = HighsVarType::from_int(integrality) else {
        return ERROR;
    };
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_col_integrality(col, ty)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColsIntegralityByRange(
    highs: *mut c_void,
    from_col: HighsInt,
    to_col: HighsInt,
    integrality: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and an integrality
    // for every column of the interval.
    unsafe {
        call(highs, |h| {
            let n = range_len(from_col, to_col, h.get_num_col());
            let Some(types) = var_types(arg(integrality, n)) else {
                return HighsStatus::kError;
            };
            h.change_cols_integrality_by_range(from_col, to_col, &types)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColsIntegralityBySet(
    highs: *mut c_void,
    num_set_entries: HighsInt,
    set: *const HighsInt,
    integrality: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_set_entries
    // indices and integralities.
    unsafe {
        call(highs, |h| {
            let Some(types) = var_types(arg(integrality, num_set_entries)) else {
                return HighsStatus::kError;
            };
            h.change_cols_integrality_by_set(num_set_entries, arg(set, num_set_entries), &types)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColsIntegralityByMask(
    highs: *mut c_void,
    mask: *const HighsInt,
    integrality: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle, and a mask entry
    // and an integrality for every column.
    unsafe {
        call(highs, |h| {
            let cols = h.get_num_col();
            let Some(types) = var_types(arg(integrality, cols)) else {
                return HighsStatus::kError;
            };
            h.change_cols_integrality_by_mask(arg(mask, cols), &types)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_clearIntegrality(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, Highs::clear_integrality) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColCost(highs: *mut c_void, col: HighsInt, cost: c_double) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_col_cost(col, cost)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColsCostByRange(
    highs: *mut c_void,
    from_col: HighsInt,
    to_col: HighsInt,
    cost: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a cost for every
    // column of the interval.
    unsafe {
        call(highs, |h| {
            let n = range_len(from_col, to_col, h.get_num_col());
            h.change_cols_cost_by_range(from_col, to_col, arg(cost, n))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColsCostBySet(
    highs: *mut c_void,
    num_set_entries: HighsInt,
    set: *const HighsInt,
    cost: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_set_entries
    // indices and costs.
    unsafe {
        call(highs, |h| {
            h.change_cols_cost_by_set(
                num_set_entries,
                arg(set, num_set_entries),
                arg(cost, num_set_entries),
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColsCostByMask(
    highs: *mut c_void,
    mask: *const HighsInt,
    cost: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle, and a mask entry
    // and a cost for every column.
    unsafe {
        call(highs, |h| {
            let cols = h.get_num_col();
            h.change_cols_cost_by_mask(arg(mask, cols), arg(cost, cols))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeColBounds(
    highs: *mut c_void,
    col: HighsInt,
    lower: c_double,
    upper: c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_col_bounds(col, lower, upper)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeRowBounds(
    highs: *mut c_void,
    row: HighsInt,
    lower: c_double,
    upper: c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_row_bounds(row, lower, upper)) }
}

// changeColsBounds and changeRowsBounds by range, set and mask.
macro_rules! change_bounds {
    ($range:ident, $set:ident, $mask:ident, $dim:ident,
     $by_range:ident, $by_set:ident, $by_mask:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $range(
            highs: *mut c_void,
            from: HighsInt,
            to: HighsInt,
            lower: *const c_double,
            upper: *const c_double,
        ) -> HighsInt {
            // SAFETY: The caller supplies a live exclusive handle and bounds
            // for every entry of the interval.
            unsafe {
                call(highs, |h| {
                    let n = range_len(from, to, h.$dim());
                    h.$by_range(from, to, arg(lower, n), arg(upper, n))
                })
            }
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $set(
            highs: *mut c_void,
            num_set_entries: HighsInt,
            set: *const HighsInt,
            lower: *const c_double,
            upper: *const c_double,
        ) -> HighsInt {
            let n = num_set_entries;
            // SAFETY: The caller supplies a live exclusive handle and
            // num_set_entries indices and bounds.
            unsafe { call(highs, |h| h.$by_set(n, arg(set, n), arg(lower, n), arg(upper, n))) }
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $mask(
            highs: *mut c_void,
            mask: *const HighsInt,
            lower: *const c_double,
            upper: *const c_double,
        ) -> HighsInt {
            // SAFETY: The caller supplies a live exclusive handle, and a mask
            // entry and bounds for every column or row of the model.
            unsafe {
                call(highs, |h| {
                    let n = h.$dim();
                    h.$by_mask(arg(mask, n), arg(lower, n), arg(upper, n))
                })
            }
        }
    };
}

change_bounds!(
    Highs_changeColsBoundsByRange,
    Highs_changeColsBoundsBySet,
    Highs_changeColsBoundsByMask,
    get_num_col,
    change_cols_bounds_by_range,
    change_cols_bounds_by_set,
    change_cols_bounds_by_mask
);
change_bounds!(
    Highs_changeRowsBoundsByRange,
    Highs_changeRowsBoundsBySet,
    Highs_changeRowsBoundsByMask,
    get_num_row,
    change_rows_bounds_by_range,
    change_rows_bounds_by_set,
    change_rows_bounds_by_mask
);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_changeCoeff(
    highs: *mut c_void,
    row: HighsInt,
    col: HighsInt,
    value: c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.change_coeff(row, col, value)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getObjectiveSense(highs: *const c_void, sense: *mut HighsInt) -> HighsInt {
    if sense.is_null() {
        return ERROR;
    }
    // SAFETY: The caller supplies a live handle and a writable sense.
    unsafe {
        let Some(h) = highs_ref(highs) else {
            return ERROR;
        };
        let mut s = ObjSense::kMinimize;
        let status = h.get_objective_sense(&mut s);
        sense.write(s as HighsInt);
        status as HighsInt
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getObjectiveOffset(highs: *const c_void, offset: *mut c_double) -> HighsInt {
    if offset.is_null() {
        return ERROR;
    }
    // SAFETY: The caller supplies a live handle and a writable offset.
    unsafe {
        let Some(h) = highs_ref(highs) else {
            return ERROR;
        };
        let mut o = 0.0;
        let status = h.get_objective_offset(&mut o);
        offset.write(o);
        status as HighsInt
    }
}

type Vectors<'a> = (
    &'a mut HighsInt,
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut HighsInt,
    &'a mut [HighsInt],
    &'a mut [HighsInt],
    &'a mut [f64],
);

/// getCols and getRows: the Rust method is called once to count the vectors
/// and nonzeros, then again to fill the outputs, each a slice of exactly that
/// size or empty where the caller passed null. As in C++, the two counts are
/// written whatever the status. `cost` is null for rows.
///
/// SAFETY: `num` and `num_nz` are null or writable; each other output is null
/// or writable for as many values as the selection has vectors or nonzeros.
#[allow(clippy::too_many_arguments)]
unsafe fn get_vectors(
    num: *mut HighsInt,
    cost: *mut c_double,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    start: *mut HighsInt,
    index: *mut HighsInt,
    value: *mut c_double,
    f: impl Fn(Vectors<'_>) -> HighsStatus,
) -> HighsInt {
    if num.is_null() || num_nz.is_null() {
        return ERROR;
    }
    let (mut n, mut nz) = (0, 0);
    let mut status = f((&mut n, &mut [], &mut [], &mut [], &mut nz, &mut [], &mut [], &mut []));
    if status != HighsStatus::kError && n > 0 {
        let (len, len_nz) = (n, nz);
        // SAFETY: Forwarded contract, for the counts just found.
        status = unsafe {
            f((
                &mut n,
                arg_mut(cost, len),
                arg_mut(lower, len),
                arg_mut(upper, len),
                &mut nz,
                arg_mut(start, len),
                arg_mut(index, len_nz),
                arg_mut(value, len_nz),
            ))
        };
    }
    // SAFETY: Checked not null above; the caller supplies writable counts.
    unsafe {
        num.write(n);
        num_nz.write(nz);
    }
    status as HighsInt
}

/// SAFETY: as for `get_vectors`, with `highs` null or a live handle.
#[allow(clippy::too_many_arguments)]
unsafe fn get_cols(
    highs: *const c_void,
    num_col: *mut HighsInt,
    costs: *mut c_double,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
    f: impl Fn(&Highs, Vectors<'_>) -> HighsStatus,
) -> HighsInt {
    // SAFETY: Forwarded contracts.
    unsafe {
        let Some(h) = highs_ref(highs) else {
            return ERROR;
        };
        get_vectors(num_col, costs, lower, upper, num_nz, matrix_start, matrix_index, matrix_value, |v| f(h, v))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getColsByRange(
    highs: *const c_void,
    from_col: HighsInt,
    to_col: HighsInt,
    num_col: *mut HighsInt,
    costs: *mut c_double,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle and outputs sized for the
    // selected columns and their nonzeros.
    unsafe {
        get_cols(highs, num_col, costs, lower, upper, num_nz, matrix_start, matrix_index, matrix_value,
            |h, (n, c, l, u, nz, s, i, v)| h.get_cols_by_range(from_col, to_col, n, c, l, u, nz, s, i, v))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getColsBySet(
    highs: *const c_void,
    num_set_entries: HighsInt,
    set: *const HighsInt,
    num_col: *mut HighsInt,
    costs: *mut c_double,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle, num_set_entries indices and
    // outputs sized for the selected columns and their nonzeros.
    unsafe {
        let set = arg(set, num_set_entries);
        get_cols(highs, num_col, costs, lower, upper, num_nz, matrix_start, matrix_index, matrix_value,
            |h, (n, c, l, u, nz, s, i, v)| h.get_cols_by_set(num_set_entries, set, n, c, l, u, nz, s, i, v))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getColsByMask(
    highs: *const c_void,
    mask: *const HighsInt,
    num_col: *mut HighsInt,
    costs: *mut c_double,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle, a mask entry for every column
    // and outputs sized for the selected columns and their nonzeros.
    unsafe {
        get_cols(highs, num_col, costs, lower, upper, num_nz, matrix_start, matrix_index, matrix_value,
            |h, (n, c, l, u, nz, s, i, v)| {
                h.get_cols_by_mask(arg(mask, h.get_num_col()), n, c, l, u, nz, s, i, v)
            })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRowsByRange(
    highs: *const c_void,
    from_row: HighsInt,
    to_row: HighsInt,
    num_row: *mut HighsInt,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle and outputs sized for the
    // selected rows and their nonzeros.
    unsafe {
        get_cols(highs, num_row, std::ptr::null_mut(), lower, upper, num_nz, matrix_start, matrix_index, matrix_value,
            |h, (n, _, l, u, nz, s, i, v)| h.get_rows_by_range(from_row, to_row, n, l, u, nz, s, i, v))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRowsBySet(
    highs: *const c_void,
    num_set_entries: HighsInt,
    set: *const HighsInt,
    num_row: *mut HighsInt,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle, num_set_entries indices and
    // outputs sized for the selected rows and their nonzeros.
    unsafe {
        let set = arg(set, num_set_entries);
        get_cols(highs, num_row, std::ptr::null_mut(), lower, upper, num_nz, matrix_start, matrix_index, matrix_value,
            |h, (n, _, l, u, nz, s, i, v)| h.get_rows_by_set(num_set_entries, set, n, l, u, nz, s, i, v))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRowsByMask(
    highs: *const c_void,
    mask: *const HighsInt,
    num_row: *mut HighsInt,
    lower: *mut c_double,
    upper: *mut c_double,
    num_nz: *mut HighsInt,
    matrix_start: *mut HighsInt,
    matrix_index: *mut HighsInt,
    matrix_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle, a mask entry for every row
    // and outputs sized for the selected rows and their nonzeros.
    unsafe {
        get_cols(highs, num_row, std::ptr::null_mut(), lower, upper, num_nz, matrix_start, matrix_index, matrix_value,
            |h, (n, _, l, u, nz, s, i, v)| {
                h.get_rows_by_mask(arg(mask, h.get_num_row()), n, l, u, nz, s, i, v)
            })
    }
}

/// Highs_getHighsLpColOrRowName: copies the name, terminated, into a buffer of
/// kHighsMaximumStringLength bytes. A longer name is cut to fit the buffer,
/// where C++ strcpy would overrun it.
///
/// SAFETY: `highs` is null or a live handle; `name` is null or writable for
/// kHighsMaximumStringLength bytes.
unsafe fn get_name(highs: *const c_void, is_col: bool, index: HighsInt, name: *mut c_char) -> HighsInt {
    if name.is_null() {
        return ERROR;
    }
    // SAFETY: Forwarded contract.
    let Some(h) = (unsafe { highs_ref(highs) }) else {
        return ERROR;
    };
    let mut name_v = String::new();
    if h.get_col_or_row_name(h.get_lp(), is_col, index, &mut name_v) == HighsStatus::kError {
        return ERROR;
    }
    let bytes = &name_v.as_bytes()[..name_v.len().min(MAXIMUM_STRING_LENGTH - 1)];
    // SAFETY: The buffer holds kHighsMaximumStringLength bytes; at most that
    // many are written, including the terminator.
    unsafe {
        copy_out(bytes, name.cast::<u8>());
        name.add(bytes.len()).write(0);
    }
    HighsStatus::kOk as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRowName(highs: *const c_void, row: HighsInt, name: *mut c_char) -> HighsInt {
    // SAFETY: Forward the public API's pointer contracts.
    unsafe { get_name(highs, false, row, name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getColName(highs: *const c_void, col: HighsInt, name: *mut c_char) -> HighsInt {
    // SAFETY: Forward the public API's pointer contracts.
    unsafe { get_name(highs, true, col, name) }
}

/// getRowByName and getColByName. As in C++, the index is written whatever
/// the status; here it is -1 where the name was not found.
///
/// SAFETY: `highs` is null or a live handle not in use elsewhere; `name` is
/// null or a C string; `index` is null or writable.
unsafe fn get_by_name(
    highs: *const c_void,
    name: *const c_char,
    index: *mut HighsInt,
    f: impl FnOnce(&mut Highs, &str, &mut HighsInt) -> HighsStatus,
) -> HighsInt {
    if index.is_null() {
        return ERROR;
    }
    // SAFETY: Forwarded contracts.
    unsafe {
        let (Some(h), Some(name)) = (highs_mut(highs.cast_mut()), c_str(name)) else {
            return ERROR;
        };
        let mut local = -1;
        let status = f(h, name, &mut local);
        put(index, local);
        status as HighsInt
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRowByName(highs: *const c_void, name: *const c_char, row: *mut HighsInt) -> HighsInt {
    // SAFETY: Forward the public API's pointer contracts.
    unsafe { get_by_name(highs, name, row, Highs::get_row_by_name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getColByName(highs: *const c_void, name: *const c_char, col: *mut HighsInt) -> HighsInt {
    // SAFETY: Forward the public API's pointer contracts.
    unsafe { get_by_name(highs, name, col, Highs::get_col_by_name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_deleteColsByRange(highs: *mut c_void, from_col: HighsInt, to_col: HighsInt) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.delete_cols_by_range(from_col, to_col)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_deleteColsBySet(
    highs: *mut c_void,
    num_set_entries: HighsInt,
    set: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_set_entries indices.
    unsafe { call(highs, |h| h.delete_cols_by_set(num_set_entries, arg(set, num_set_entries))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_deleteColsByMask(highs: *mut c_void, mask: *mut HighsInt) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a writable mask
    // entry for every column.
    unsafe {
        call(highs, |h| {
            let cols = h.get_num_col();
            h.delete_cols_by_mask(arg_mut(mask, cols))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_deleteRowsByRange(highs: *mut c_void, from_row: HighsInt, to_row: HighsInt) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.delete_rows_by_range(from_row, to_row)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_deleteRowsBySet(
    highs: *mut c_void,
    num_set_entries: HighsInt,
    set: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and num_set_entries indices.
    unsafe { call(highs, |h| h.delete_rows_by_set(num_set_entries, arg(set, num_set_entries))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_deleteRowsByMask(highs: *mut c_void, mask: *mut HighsInt) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a writable mask
    // entry for every row.
    unsafe {
        call(highs, |h| {
            let rows = h.get_num_row();
            h.delete_rows_by_mask(arg_mut(mask, rows))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_scaleCol(highs: *mut c_void, col: HighsInt, scaleval: c_double) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.scale_col(col, scaleval)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_scaleRow(highs: *mut c_void, row: HighsInt, scaleval: c_double) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { call(highs, |h| h.scale_row(row, scaleval)) }
}

// getInfinity and getSizeofHighsInt read no state of the handle.
#[unsafe(no_mangle)]
pub extern "C" fn Highs_getInfinity(_highs: *const c_void) -> c_double {
    kHighsInf
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_getSizeofHighsInt(_highs: *const c_void) -> HighsInt {
    size_of::<HighsInt>() as HighsInt
}

macro_rules! get_count {
    ($api:ident, |$h:ident| $body:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(highs: *const c_void) -> HighsInt {
            // SAFETY: The caller supplies a live handle.
            unsafe { highs_ref(highs) }.map_or(ERROR, |$h| $body)
        }
    };
}

get_count!(Highs_getNumRow, |h| h.get_num_row());
get_count!(Highs_getNumNz, |h| h.get_num_nz());
get_count!(Highs_getHessianNumNz, |h| h.get_hessian_num_nz());
get_count!(Highs_getPresolvedNumCol, |h| h.get_presolved_lp().num_col_);
get_count!(Highs_getPresolvedNumRow, |h| h.get_presolved_lp().num_row_);
get_count!(Highs_getPresolvedNumNz, |h| h.get_presolved_lp().num_nz());
