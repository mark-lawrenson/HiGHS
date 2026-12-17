//! Ported from reference/highs_c_api.cpp; see lib.rs for the shared pointer helpers.
#![allow(non_snake_case)]

use std::ffi::{CString, c_char, c_double, c_void};
use std::sync::{Arc, OnceLock};

use highs::highs_api::highs::{
    HIGHS_GITHASH, HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH, Highs,
    highs_version,
};
use highs::lp_data::h_const::{
    HighsInfoType, HighsModelStatus, MatrixFormat, kSolutionStatusNone, kSolutionStylePretty, kSolutionStyleRaw,
};
use highs::lp_data::h_struct::{HessianRequest, HighsLinearObjective, HighsSolution};
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

use crate::{ERROR, c_str, copy_out, highs_mut, highs_ref, put, read_named, slice};

/// The C header's `kHighsMaximumStringLength`: string outputs hold at most
/// this many bytes, including the terminating NUL.
const MAXIMUM_STRING_LENGTH: usize = 512;

const OK: HighsInt = HighsStatus::kOk as HighsInt;

/// The C header's `HighsCHessianFunctionType`.
type CHessianFunction = unsafe extern "C" fn(
    HighsInt,
    *const HighsInt,
    *const HighsInt,
    *const c_double,
    *mut HighsInt,
    *mut HighsInt,
    *mut c_double,
    *mut c_void,
) -> HighsInt;

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
}

/// SAFETY: as for `slice`. An unreadable array (null with a positive length,
/// or a negative length) becomes empty, so the solver reports it as missing.
unsafe fn array<'a, T>(ptr: *const T, len: impl TryInto<usize>) -> &'a [T] {
    // SAFETY: Forwarded contract.
    unsafe { slice(ptr, len) }.unwrap_or(&[])
}

/// The number of start entries a matrix of `num_nz` entries in `format` has.
fn num_start(num_col: HighsInt, num_row: HighsInt, num_nz: HighsInt, format: HighsInt) -> HighsInt {
    if num_nz <= 0 {
        0
    } else if format == MatrixFormat::kRowwise as HighsInt {
        num_row
    } else {
        num_col
    }
}

/// Write `value` and a NUL into `dst`, as strcpy does, truncated to the
/// header's buffer length. A null destination is skipped.
/// SAFETY: `dst` is null or writable for `MAXIMUM_STRING_LENGTH` bytes.
unsafe fn copy_string(value: &str, dst: *mut c_char) {
    if dst.is_null() {
        return;
    }
    let bytes = value.as_bytes();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let len = end.min(MAXIMUM_STRING_LENGTH - 1);
    // SAFETY: The caller provides MAXIMUM_STRING_LENGTH writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), dst, len);
        dst.add(len).write(0);
    }
}

/// The outputs of a one-shot call, copied as `Highs_lpCall` and `Highs_qpCall` copy them.
struct CallOutputs {
    col_value: *mut c_double,
    col_dual: *mut c_double,
    row_value: *mut c_double,
    row_dual: *mut c_double,
    col_basis_status: *mut HighsInt,
    row_basis_status: *mut HighsInt,
}

/// Solve the model `pass` gives a fresh quiet Highs and copy the results.
/// SAFETY: Each output is null or writable for `num_col` or `num_row` values.
unsafe fn one_shot(
    num_col: HighsInt,
    num_row: HighsInt,
    out: CallOutputs,
    model_status: *mut HighsInt,
    pass: impl FnOnce(&mut Highs) -> HighsStatus,
) -> HighsInt {
    if model_status.is_null() {
        return ERROR;
    }
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", false);
    // SAFETY: model_status is writable for one value.
    unsafe { model_status.write(HighsModelStatus::kNotset as HighsInt) };
    let status = pass(&mut highs);
    if status == HighsStatus::kError {
        return status as HighsInt;
    }
    let status = highs.run();
    if status == HighsStatus::kOk {
        let solution = highs.get_solution();
        let basis = highs.get_basis();
        let info = highs.get_info();
        // SAFETY: model_status is writable for one value.
        unsafe { model_status.write(*highs.get_model_status() as HighsInt) };
        let primal = info.primal_solution_status != kSolutionStatusNone;
        let dual = info.dual_solution_status != kSolutionStatusNone;
        let n = num_col.max(0) as usize;
        let m = num_row.max(0) as usize;
        let head = |v: &[f64], k: usize| -> Vec<f64> { v[..k.min(v.len())].to_vec() };
        // SAFETY: Each output is null or writable for num_col or num_row values.
        unsafe {
            if primal {
                copy_out(&head(&solution.col_value, n), out.col_value);
                copy_out(&head(&solution.row_value, m), out.row_value);
            }
            if dual {
                copy_out(&head(&solution.col_dual, n), out.col_dual);
                copy_out(&head(&solution.row_dual, m), out.row_dual);
            }
            if basis.valid {
                let col: Vec<HighsInt> = basis.col_status.iter().take(n).map(|&s| s as HighsInt).collect();
                let row: Vec<HighsInt> = basis.row_status.iter().take(m).map(|&s| s as HighsInt).collect();
                copy_out(&col, out.col_basis_status);
                copy_out(&row, out.row_basis_status);
            }
        }
    }
    status as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_lpCall(
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
    a_format: HighsInt,
    sense: HighsInt,
    offset: c_double,
    col_cost: *const c_double,
    col_lower: *const c_double,
    col_upper: *const c_double,
    row_lower: *const c_double,
    row_upper: *const c_double,
    a_start: *const HighsInt,
    a_index: *const HighsInt,
    a_value: *const c_double,
    col_value: *mut c_double,
    col_dual: *mut c_double,
    row_value: *mut c_double,
    row_dual: *mut c_double,
    col_basis_status: *mut HighsInt,
    row_basis_status: *mut HighsInt,
    model_status: *mut HighsInt,
) -> HighsInt {
    let out = CallOutputs { col_value, col_dual, row_value, row_dual, col_basis_status, row_basis_status };
    // SAFETY: The caller supplies arrays of the documented lengths.
    unsafe {
        one_shot(num_col, num_row, out, model_status, |h| {
            h.pass_mip(
                num_col,
                num_row,
                num_nz,
                a_format,
                sense,
                offset,
                array(col_cost, num_col),
                array(col_lower, num_col),
                array(col_upper, num_col),
                array(row_lower, num_row),
                array(row_upper, num_row),
                array(a_start, num_start(num_col, num_row, num_nz, a_format)),
                array(a_index, num_nz),
                array(a_value, num_nz),
                None,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_mipCall(
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
    a_format: HighsInt,
    sense: HighsInt,
    offset: c_double,
    col_cost: *const c_double,
    col_lower: *const c_double,
    col_upper: *const c_double,
    row_lower: *const c_double,
    row_upper: *const c_double,
    a_start: *const HighsInt,
    a_index: *const HighsInt,
    a_value: *const c_double,
    integrality: *const HighsInt,
    col_value: *mut c_double,
    row_value: *mut c_double,
    model_status: *mut HighsInt,
) -> HighsInt {
    let null = std::ptr::null_mut();
    let out = CallOutputs {
        col_value,
        col_dual: null,
        row_value,
        row_dual: null,
        col_basis_status: null.cast(),
        row_basis_status: null.cast(),
    };
    // SAFETY: The caller supplies arrays of the documented lengths.
    unsafe {
        let integrality = (!integrality.is_null()).then(|| array(integrality, num_col));
        one_shot(num_col, num_row, out, model_status, |h| {
            h.pass_mip(
                num_col,
                num_row,
                num_nz,
                a_format,
                sense,
                offset,
                array(col_cost, num_col),
                array(col_lower, num_col),
                array(col_upper, num_col),
                array(row_lower, num_row),
                array(row_upper, num_row),
                array(a_start, num_start(num_col, num_row, num_nz, a_format)),
                array(a_index, num_nz),
                array(a_value, num_nz),
                integrality,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_qpCall(
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
    q_num_nz: HighsInt,
    a_format: HighsInt,
    q_format: HighsInt,
    sense: HighsInt,
    offset: c_double,
    col_cost: *const c_double,
    col_lower: *const c_double,
    col_upper: *const c_double,
    row_lower: *const c_double,
    row_upper: *const c_double,
    a_start: *const HighsInt,
    a_index: *const HighsInt,
    a_value: *const c_double,
    q_start: *const HighsInt,
    q_index: *const HighsInt,
    q_value: *const c_double,
    col_value: *mut c_double,
    col_dual: *mut c_double,
    row_value: *mut c_double,
    row_dual: *mut c_double,
    col_basis_status: *mut HighsInt,
    row_basis_status: *mut HighsInt,
    model_status: *mut HighsInt,
) -> HighsInt {
    let out = CallOutputs { col_value, col_dual, row_value, row_dual, col_basis_status, row_basis_status };
    // SAFETY: The caller supplies arrays of the documented lengths.
    unsafe {
        one_shot(num_col, num_row, out, model_status, |h| {
            h.pass_model_arrays(
                num_col,
                num_row,
                num_nz,
                q_num_nz,
                a_format,
                q_format,
                sense,
                offset,
                array(col_cost, num_col),
                array(col_lower, num_col),
                array(col_upper, num_col),
                array(row_lower, num_row),
                array(row_upper, num_row),
                array(a_start, num_start(num_col, num_row, num_nz, a_format)),
                array(a_index, num_nz),
                array(a_value, num_nz),
                array(q_start, if q_num_nz > 0 { num_col } else { 0 }),
                array(q_index, q_num_nz),
                array(q_value, q_num_nz),
                None,
            )
        })
    }
}

fn static_c_string(cell: &'static OnceLock<CString>, value: impl FnOnce() -> String) -> *const c_char {
    cell.get_or_init(|| CString::new(value()).unwrap_or_default()).as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_version() -> *const c_char {
    static VERSION: OnceLock<CString> = OnceLock::new();
    static_c_string(&VERSION, highs_version)
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_versionMajor() -> HighsInt {
    HighsInt::from(HIGHS_VERSION_MAJOR)
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_versionMinor() -> HighsInt {
    HighsInt::from(HIGHS_VERSION_MINOR)
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_versionPatch() -> HighsInt {
    HighsInt::from(HIGHS_VERSION_PATCH)
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_githash() -> *const c_char {
    static GITHASH: OnceLock<CString> = OnceLock::new();
    static_c_string(&GITHASH, || HIGHS_GITHASH.to_owned())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_presolve(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { highs_mut(highs) }.map_or(ERROR, |h| h.presolve() as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_postsolve(
    highs: *mut c_void,
    col_value: *const c_double,
    col_dual: *const c_double,
    row_dual: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else {
        return ERROR;
    };
    let presolved_lp = h.get_presolved_lp();
    let num_col = presolved_lp.num_col_.max(0) as usize;
    let num_row = presolved_lp.num_row_.max(0) as usize;
    let mut solution = HighsSolution::default();
    // SAFETY: Each non-null input holds the presolved model's columns or rows.
    unsafe {
        if !col_value.is_null() {
            solution.value_valid = true;
            solution.col_value = std::slice::from_raw_parts(col_value, num_col).to_vec();
            solution.row_value.resize(num_row, 0.0);
        }
        if !col_dual.is_null() || !row_dual.is_null() {
            solution.dual_valid = true;
            if !col_dual.is_null() {
                solution.col_dual = std::slice::from_raw_parts(col_dual, num_col).to_vec();
            }
            if !row_dual.is_null() {
                solution.row_dual = std::slice::from_raw_parts(row_dual, num_row).to_vec();
            }
        }
    }
    h.postsolve(&solution) as HighsInt
}

/// Dispatch `f` with a live exclusive handle and a UTF-8 C string.
/// SAFETY: `highs` is null or a live exclusive handle; `name` null or a C string.
unsafe fn with_str(
    highs: *const c_void,
    name: *const c_char,
    f: impl FnOnce(&mut Highs, &str) -> HighsStatus,
) -> HighsInt {
    // SAFETY: Forwarded contracts. The C API takes `const void*` for some
    // calls that change the instance, as the C++ dispatcher casts it away.
    match unsafe { (highs_mut(highs.cast_mut()), c_str(name)) } {
        (Some(h), Some(name)) => f(h, name) as HighsInt,
        _ => ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_writeModel(highs: *mut c_void, filename: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.write_model(f)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_writePresolvedModel(
    highs: *mut c_void,
    filename: *const c_char,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.write_presolved_model(f)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_writeSolution(highs: *const c_void, filename: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.write_solution(f, kSolutionStyleRaw)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_writeSolutionPretty(
    highs: *const c_void,
    filename: *const c_char,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.write_solution(f, kSolutionStylePretty)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passLp(
    highs: *mut c_void,
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
    a_format: HighsInt,
    sense: HighsInt,
    offset: c_double,
    col_cost: *const c_double,
    col_lower: *const c_double,
    col_upper: *const c_double,
    row_lower: *const c_double,
    row_upper: *const c_double,
    a_start: *const HighsInt,
    a_index: *const HighsInt,
    a_value: *const c_double,
) -> HighsInt {
    // SAFETY: Same contract as Highs_passMip, with no integrality.
    unsafe {
        Highs_passMip(
            highs,
            num_col,
            num_row,
            num_nz,
            a_format,
            sense,
            offset,
            col_cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            a_start,
            a_index,
            a_value,
            std::ptr::null(),
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passMip(
    highs: *mut c_void,
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
    a_format: HighsInt,
    sense: HighsInt,
    offset: c_double,
    col_cost: *const c_double,
    col_lower: *const c_double,
    col_upper: *const c_double,
    row_lower: *const c_double,
    row_upper: *const c_double,
    a_start: *const HighsInt,
    a_index: *const HighsInt,
    a_value: *const c_double,
    integrality: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else {
        return ERROR;
    };
    // SAFETY: The caller supplies arrays of the documented lengths.
    unsafe {
        let integrality = (!integrality.is_null()).then(|| array(integrality, num_col));
        h.pass_mip(
            num_col,
            num_row,
            num_nz,
            a_format,
            sense,
            offset,
            array(col_cost, num_col),
            array(col_lower, num_col),
            array(col_upper, num_col),
            array(row_lower, num_row),
            array(row_upper, num_row),
            array(a_start, num_start(num_col, num_row, num_nz, a_format)),
            array(a_index, num_nz),
            array(a_value, num_nz),
            integrality,
        ) as HighsInt
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passModel(
    highs: *mut c_void,
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
    q_num_nz: HighsInt,
    a_format: HighsInt,
    q_format: HighsInt,
    sense: HighsInt,
    offset: c_double,
    col_cost: *const c_double,
    col_lower: *const c_double,
    col_upper: *const c_double,
    row_lower: *const c_double,
    row_upper: *const c_double,
    a_start: *const HighsInt,
    a_index: *const HighsInt,
    a_value: *const c_double,
    q_start: *const HighsInt,
    q_index: *const HighsInt,
    q_value: *const c_double,
    integrality: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else {
        return ERROR;
    };
    // SAFETY: The caller supplies arrays of the documented lengths.
    unsafe {
        let integrality = (!integrality.is_null()).then(|| array(integrality, num_col));
        h.pass_model_arrays(
            num_col,
            num_row,
            num_nz,
            q_num_nz,
            a_format,
            q_format,
            sense,
            offset,
            array(col_cost, num_col),
            array(col_lower, num_col),
            array(col_upper, num_col),
            array(row_lower, num_row),
            array(row_upper, num_row),
            array(a_start, num_start(num_col, num_row, num_nz, a_format)),
            array(a_index, num_nz),
            array(a_value, num_nz),
            array(q_start, if q_num_nz > 0 { num_col } else { 0 }),
            array(q_index, q_num_nz),
            array(q_value, q_num_nz),
            integrality,
        ) as HighsInt
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passHessian(
    highs: *mut c_void,
    dim: HighsInt,
    num_nz: HighsInt,
    format: HighsInt,
    start: *const HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else {
        return ERROR;
    };
    // SAFETY: The caller supplies arrays of the documented lengths.
    let (start, index, value) = unsafe { (array(start, dim), array(index, num_nz), array(value, num_nz)) };
    h.pass_hessian_arrays(dim, num_nz, format, start, index, value) as HighsInt
}

/// Adapt a C Hessian oracle to the solver's requests, making the calls the
/// C++ `HessianOracle` makes for each.
fn c_oracle(call: CHessianFunction, data: *mut c_void) -> highs::lp_data::h_struct::HighsHessianFunctionType {
    // The caller's data pointer is opaque here and only passed back to it.
    let data = data as usize;
    Arc::new(move |request: HessianRequest<'_>| {
        let data = data as *mut c_void;
        let null_i = std::ptr::null_mut::<HighsInt>();
        // SAFETY: The caller of Highs_passHessianOracle supplied a callback
        // that accepts these arguments while its data stays live; every
        // pointer passed is valid for the extent the C++ passes it with.
        unsafe {
            match request {
                HessianRequest::HasProduct => {
                    let num_nz: HighsInt = 0;
                    let index: HighsInt = 0;
                    let mut value: c_double = 0.0;
                    let value_ptr: *mut c_double = &mut value;
                    call(2, &num_nz, &index, value_ptr, null_i, null_i, value_ptr, data) == 0
                }
                HessianRequest::Entry { col, row, value } => {
                    let mut row = row;
                    call(0, std::ptr::null(), &col, std::ptr::null(), null_i, &mut row, value, data) == 0
                }
                HessianRequest::Column { col, count, indices, values } => {
                    call(1, std::ptr::null(), &col, std::ptr::null(), count, indices.as_mut_ptr(), values.as_mut_ptr(), data)
                        == 0
                }
                HessianRequest::Product { indices, x, output } => {
                    let status = match indices {
                        None => call(2, std::ptr::null(), std::ptr::null(), x.as_ptr(), null_i, null_i, output.as_mut_ptr(), data),
                        Some(indices) => {
                            let n = indices.len() as HighsInt;
                            call(2, &n, indices.as_ptr(), x.as_ptr(), null_i, null_i, output.as_mut_ptr(), data)
                        }
                    };
                    status == 0
                }
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passHessianOracle(
    highs: *mut c_void,
    dim: HighsInt,
    oracleCall: Option<CHessianFunction>,
    oracle_data: *mut c_void,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else {
        return ERROR;
    };
    h.pass_hessian_oracle(dim, oracleCall.map(|call| c_oracle(call, oracle_data))) as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_checkHessianOracle(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    unsafe { highs_ref(highs) }.map_or(ERROR, |h| h.check_hessian_oracle(false) as HighsInt)
}

/// Build one linear objective from the C arrays, as the C++ dispatcher does.
/// SAFETY: `coefficients` is readable for `num_col` values when num_col > 0.
unsafe fn linear_objective(
    num_col: HighsInt,
    weight: f64,
    offset: f64,
    coefficients: *const c_double,
    abs_tolerance: f64,
    rel_tolerance: f64,
    priority: HighsInt,
) -> Option<HighsLinearObjective> {
    // SAFETY: Forwarded contract.
    let coefficients = unsafe { slice(coefficients, num_col.max(0)) }?.to_vec();
    Some(HighsLinearObjective { weight, offset, coefficients, abs_tolerance, rel_tolerance, priority })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passLinearObjectives(
    highs: *const c_void,
    num_linear_objective: HighsInt,
    weight: *const c_double,
    offset: *const c_double,
    coefficients: *const c_double,
    abs_tolerance: *const c_double,
    rel_tolerance: *const c_double,
    priority: *const HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let status = unsafe { Highs_clearLinearObjectives(highs) };
    if status != OK {
        return status;
    }
    // SAFETY: Checked live by Highs_clearLinearObjectives.
    let h = unsafe { highs_mut(highs.cast_mut()) }.expect("live handle");
    let n = num_linear_objective.max(0);
    // SAFETY: The caller supplies arrays of num_linear_objective values.
    let arrays = unsafe {
        (
            slice(weight, n),
            slice(offset, n),
            slice(abs_tolerance, n),
            slice(rel_tolerance, n),
            slice(priority, n),
        )
    };
    let (Some(weight), Some(offset), Some(abs_tolerance), Some(rel_tolerance), Some(priority)) = arrays else {
        return ERROR;
    };
    for i in 0..n as usize {
        let num_col = h.get_num_col();
        let coefficients_i = if num_col > 0 && !coefficients.is_null() {
            // SAFETY: coefficients holds num_linear_objective * num_col values.
            unsafe { coefficients.add(i * num_col as usize) }
        } else {
            coefficients
        };
        // SAFETY: As above.
        let Some(objective) = (unsafe {
            linear_objective(num_col, weight[i], offset[i], coefficients_i, abs_tolerance[i], rel_tolerance[i], priority[i])
        }) else {
            return ERROR;
        };
        let status = h.add_linear_objective(&objective, i as HighsInt) as HighsInt;
        if status != OK {
            return status;
        }
    }
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_addLinearObjective(
    highs: *const c_void,
    weight: c_double,
    offset: c_double,
    coefficients: *const c_double,
    abs_tolerance: c_double,
    rel_tolerance: c_double,
    priority: HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs.cast_mut()) }) else {
        return ERROR;
    };
    // SAFETY: coefficients holds one value for each column.
    let objective = unsafe {
        linear_objective(h.get_num_col(), weight, offset, coefficients, abs_tolerance, rel_tolerance, priority)
    };
    objective.map_or(ERROR, |o| h.add_linear_objective(&o, -1) as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_clearLinearObjectives(highs: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { highs_mut(highs.cast_mut()) }.map_or(ERROR, |h| h.clear_linear_objectives() as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passRowName(highs: *const c_void, row: HighsInt, name: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, name, |h, name| h.pass_row_name(row, name)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passColName(highs: *const c_void, col: HighsInt, name: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, name, |h, name| h.pass_col_name(col, name)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_passModelName(highs: *const c_void, name: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, name, |h, name| h.pass_model_name(name)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_readOptions(highs: *const c_void, filename: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.read_options(f)) }
}

macro_rules! dispatch {
    ($api:ident, $method:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(highs: *mut c_void) -> HighsInt {
            // SAFETY: The caller supplies a live exclusive handle.
            unsafe { highs_mut(highs) }.map_or(ERROR, |h| h.$method() as HighsInt)
        }
    };
}

dispatch!(Highs_clear, clear);
dispatch!(Highs_clearModel, clear_model);
dispatch!(Highs_clearSolver, clear_solver);
dispatch!(Highs_releaseMemory, release_memory);
dispatch!(Highs_resetOptions, reset_options);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getNumOptions(highs: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    unsafe { highs_ref(highs) }.map_or(ERROR, Highs::get_num_options)
}

/// Gives the caller a string from `malloc`, which it releases with `free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getOptionName(highs: *const c_void, index: HighsInt, name: *mut *mut c_char) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { highs_ref(highs) }) else {
        return ERROR;
    };
    if name.is_null() {
        return ERROR;
    }
    let mut name_v = String::new();
    let status = h.get_option_name(index, &mut name_v) as HighsInt;
    let bytes = name_v.as_bytes();
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    // SAFETY: malloc returns null or len + 1 writable bytes; name is writable.
    unsafe {
        let buffer = malloc(len + 1).cast::<c_char>();
        if !buffer.is_null() {
            std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buffer, len);
            buffer.add(len).write(0);
        }
        name.write(buffer);
    }
    status
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getBoolOptionValue(highs: *const c_void, option: *const c_char, value: *mut HighsInt) -> HighsInt {
    // SAFETY: Forwarded contracts.
    unsafe { Highs_getBoolOptionValues(highs, option, value, std::ptr::null_mut()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getIntOptionValue(highs: *const c_void, option: *const c_char, value: *mut HighsInt) -> HighsInt {
    let null = std::ptr::null_mut();
    // SAFETY: Forwarded contracts.
    unsafe { Highs_getIntOptionValues(highs, option, value, null, null, null) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getDoubleOptionValue(
    highs: *const c_void,
    option: *const c_char,
    value: *mut c_double,
) -> HighsInt {
    let null = std::ptr::null_mut();
    // SAFETY: Forwarded contracts.
    unsafe { Highs_getDoubleOptionValues(highs, option, value, null, null, null) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getStringOptionValue(
    highs: *const c_void,
    option: *const c_char,
    value: *mut c_char,
) -> HighsInt {
    // SAFETY: Forwarded contracts.
    unsafe { Highs_getStringOptionValues(highs, option, value, std::ptr::null_mut()) }
}

// The getters below write their outputs only on success: the C++ writes
// uninitialized values on failure.

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getBoolOptionValues(
    highs: *const c_void,
    option: *const c_char,
    current_value: *mut HighsInt,
    default_value: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle and a C string.
    let (Some(h), Some(option)) = (unsafe { (highs_ref(highs), c_str(option)) }) else {
        return ERROR;
    };
    let (mut current, mut default) = (false, false);
    let status = h.get_bool_option_values(option, Some(&mut current), Some(&mut default));
    if status == HighsStatus::kOk {
        // SAFETY: Each output is null or writable for one value.
        unsafe {
            put(current_value, current as HighsInt);
            put(default_value, default as HighsInt);
        }
    }
    status as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getIntOptionValues(
    highs: *const c_void,
    option: *const c_char,
    current_value: *mut HighsInt,
    min_value: *mut HighsInt,
    max_value: *mut HighsInt,
    default_value: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle and a C string.
    let (Some(h), Some(option)) = (unsafe { (highs_ref(highs), c_str(option)) }) else {
        return ERROR;
    };
    let mut v = [0; 4];
    let [a, b, c, d] = &mut v;
    let status = h.get_int_option_values(option, Some(a), Some(b), Some(c), Some(d));
    if status == HighsStatus::kOk {
        // SAFETY: Each output is null or writable for one value.
        unsafe {
            for (dst, value) in [current_value, min_value, max_value, default_value].into_iter().zip(v) {
                put(dst, value);
            }
        }
    }
    status as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getDoubleOptionValues(
    highs: *const c_void,
    option: *const c_char,
    current_value: *mut c_double,
    min_value: *mut c_double,
    max_value: *mut c_double,
    default_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle and a C string.
    let (Some(h), Some(option)) = (unsafe { (highs_ref(highs), c_str(option)) }) else {
        return ERROR;
    };
    let mut v = [0.0; 4];
    let [a, b, c, d] = &mut v;
    let status = h.get_double_option_values(option, Some(a), Some(b), Some(c), Some(d));
    if status == HighsStatus::kOk {
        // SAFETY: Each output is null or writable for one value.
        unsafe {
            for (dst, value) in [current_value, min_value, max_value, default_value].into_iter().zip(v) {
                put(dst, value);
            }
        }
    }
    status as HighsInt
}

/// Each non-null output must hold `kHighsMaximumStringLength` bytes; longer
/// values are truncated there, where the C++ strcpy would overrun.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getStringOptionValues(
    highs: *const c_void,
    option: *const c_char,
    current_value: *mut c_char,
    default_value: *mut c_char,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle and a C string.
    let (Some(h), Some(option)) = (unsafe { (highs_ref(highs), c_str(option)) }) else {
        return ERROR;
    };
    let (mut current, mut default) = (String::new(), String::new());
    let status = h.get_string_option_values(option, Some(&mut current), Some(&mut default));
    if status == HighsStatus::kOk {
        // SAFETY: Each output is null or writable for the header's string length.
        unsafe {
            copy_string(&current, current_value);
            copy_string(&default, default_value);
        }
    }
    status as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_writeOptions(highs: *const c_void, filename: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.write_options(f, false)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_writeOptionsDeviations(highs: *const c_void, filename: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live handle and a C string.
    unsafe { with_str(highs, filename, |h, f| h.write_options(f, true)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getInfoType(highs: *const c_void, info: *const c_char, type_: *mut HighsInt) -> HighsInt {
    // SAFETY: Forward the public API's pointer contracts to read_named.
    unsafe {
        read_named(highs, info, type_, |h, info| {
            let mut ty = HighsInfoType::kInt;
            (h.get_info_type(info, &mut ty), ty as HighsInt)
        })
    }
}
