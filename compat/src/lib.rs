//! The optional C boundary: the legacy HiGHS C API on the Rust solver.
//!
//! Callers must follow the ownership and buffer contracts in `highs_c_api.h`:
//! handles must be live and calls on each handle serialized. Strings must be
//! terminated, and output pointers must be writable for the documented length
//! and not alias the solver. No foreign pointers reach the solver's safe API.

#![allow(non_snake_case)]

use std::ffi::{CStr, c_char, c_double, c_void};
use std::ptr;

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{HighsOptionType, HighsVarType, kSolutionStatusNone};
use highs::lp_data::highs_info::InfoValueOut;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

const ERROR: HighsInt = HighsStatus::kError as HighsInt;

mod model;
mod modify;
mod query;

// Shared pointer helpers for the ported dispatcher (`reference/highs_c_api.cpp`).
// Each one turns a caller contract into a Rust value or None; None maps to kError.

/// SAFETY: `handle` is null or a live handle from Highs_create.
unsafe fn highs_ref<'a>(handle: *const c_void) -> Option<&'a Highs> {
    unsafe { handle.cast::<Highs>().as_ref() }
}

/// SAFETY: `handle` is null or a live handle from Highs_create, not aliased.
unsafe fn highs_mut<'a>(handle: *mut c_void) -> Option<&'a mut Highs> {
    unsafe { handle.cast::<Highs>().as_mut() }
}

/// SAFETY: `ptr` is null or readable for `len` values. A null pointer or a
/// negative length gives None; a zero length gives an empty slice.
unsafe fn slice<'a, T>(ptr: *const T, len: impl TryInto<usize>) -> Option<&'a [T]> {
    let len = len.try_into().ok()?;
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// SAFETY: `ptr` is null or a terminated C string. Requires UTF-8.
unsafe fn c_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

/// SAFETY: `dst` is null or writable for `src.len()` values that do not overlap `src`.
/// A null destination is skipped, as the C++ dispatcher skips null outputs.
unsafe fn copy_out<T: Copy>(src: &[T], dst: *mut T) {
    if !dst.is_null() && !src.is_empty() {
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    }
}

/// SAFETY: `dst` is null or writable for one value.
unsafe fn put<T>(dst: *mut T, value: T) {
    if !dst.is_null() {
        unsafe { dst.write(value) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_create() -> *mut c_void {
    Box::into_raw(Box::new(Highs::new())).cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        // SAFETY: The caller transfers back the Box from Highs_create once.
        drop(unsafe { Box::from_raw(handle.cast::<Highs>()) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_readModel(handle: *mut c_void, filename: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and a C string.
    unsafe { with_name(handle, filename, |h, name| h.read_model(name)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_run(handle: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { handle.cast::<Highs>().as_mut() }.map_or(ERROR, |h| h.run() as HighsInt)
}

// This boundary accepts UTF-8 strings, as the Rust solver API does.
unsafe fn with_name(
    handle: *mut c_void,
    name: *const c_char,
    f: impl FnOnce(&mut Highs, &str) -> HighsStatus,
) -> HighsInt {
    if name.is_null() {
        return ERROR;
    }
    // SAFETY: Forwarded contracts from the export.
    match unsafe {
        (
            handle.cast::<Highs>().as_mut(),
            CStr::from_ptr(name).to_str(),
        )
    } {
        (Some(highs), Ok(name)) => f(highs, name) as HighsInt,
        _ => ERROR,
    }
}

macro_rules! set_option {
    ($api:ident, $ty:ty, $convert:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(
            handle: *mut c_void,
            name: *const c_char,
            value: $ty,
        ) -> HighsInt {
            // SAFETY: The caller supplies a live exclusive handle and a C string.
            unsafe {
                with_name(handle, name, |h, name| {
                    h.set_option_value(name, $convert(value))
                })
            }
        }
    };
}

set_option!(Highs_setBoolOptionValue, HighsInt, |value| value != 0);
set_option!(Highs_setIntOptionValue, HighsInt, |value| value);
set_option!(Highs_setDoubleOptionValue, c_double, |value| value);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setStringOptionValue(
    handle: *mut c_void,
    name: *const c_char,
    value: *const c_char,
) -> HighsInt {
    if value.is_null() {
        return ERROR;
    }
    // SAFETY: The caller supplies a live exclusive handle and two C strings.
    unsafe {
        let Ok(value) = CStr::from_ptr(value).to_str() else {
            return ERROR;
        };
        with_name(handle, name, |h, name| h.set_option_value(name, value))
    }
}

unsafe fn read_named<T>(
    handle: *const c_void,
    name: *const c_char,
    value: *mut T,
    f: impl FnOnce(&Highs, &str) -> (HighsStatus, T),
) -> HighsInt {
    if handle.is_null() || name.is_null() || value.is_null() {
        return ERROR;
    }
    // SAFETY: The caller supplies a live handle, C string and writable output.
    // Use write rather than a reference because the output may be uninitialized.
    unsafe {
        let Ok(name) = CStr::from_ptr(name).to_str() else {
            return ERROR;
        };
        let (status, result) = f(&*handle.cast::<Highs>(), name);
        if status == HighsStatus::kOk {
            value.write(result);
        }
        status as HighsInt
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getOptionType(
    handle: *const c_void,
    name: *const c_char,
    value: *mut HighsInt,
) -> HighsInt {
    // SAFETY: Forward the public API's pointer contracts to read_named.
    unsafe {
        read_named(handle, name, value, |h, name| {
            let mut ty = HighsOptionType::kBool;
            (h.get_option_type(name, &mut ty), ty as HighsInt)
        })
    }
}

fn read_info<T: InfoValueOut + Default>(h: &Highs, name: &str) -> (HighsStatus, T) {
    let mut value = T::default();
    (h.get_info_value(name, &mut value), value)
}

macro_rules! get_info {
    ($api:ident, $ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(
            handle: *const c_void,
            name: *const c_char,
            value: *mut $ty,
        ) -> HighsInt {
            // SAFETY: Forward the public API's pointer contracts to read_named.
            unsafe { read_named(handle, name, value, read_info) }
        }
    };
}

get_info!(Highs_getIntInfoValue, HighsInt);
get_info!(Highs_getInt64InfoValue, i64);
get_info!(Highs_getDoubleInfoValue, c_double);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getNumCol(handle: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    unsafe { handle.cast::<Highs>().as_ref() }.map_or(ERROR, Highs::get_num_col)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getModelStatus(handle: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    unsafe { handle.cast::<Highs>().as_ref() }.map_or(ERROR, |h| *h.get_model_status() as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getColIntegrality(
    handle: *const c_void,
    col: HighsInt,
    integrality: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { handle.cast::<Highs>().as_ref() }) else {
        return ERROR;
    };
    if integrality.is_null() {
        return ERROR;
    }
    let mut ty = HighsVarType::kContinuous;
    let status = h.get_col_integrality(col, &mut ty);
    if status == HighsStatus::kOk {
        // SAFETY: The caller supplies writable storage for one HighsInt.
        unsafe { integrality.write(ty as HighsInt) };
    }
    status as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getSolution(
    handle: *const c_void,
    col_value: *mut c_double,
    col_dual: *mut c_double,
    row_value: *mut c_double,
    row_dual: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { handle.cast::<Highs>().as_ref() }) else {
        return ERROR;
    };
    if h.get_info().primal_solution_status == kSolutionStatusNone {
        return ERROR;
    }
    let s = h.get_solution();
    for (src, dst) in [
        (&s.col_value, col_value),
        (&s.col_dual, col_dual),
        (&s.row_value, row_value),
        (&s.row_dual, row_dual),
    ] {
        if !dst.is_null() {
            // SAFETY: The caller provides nonoverlapping storage for all model
            // columns or rows, respectively. No more values are in the result.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        }
    }
    HighsStatus::kOk as HighsInt
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_resetGlobalScheduler(blocking: HighsInt) {
    Highs::reset_global_scheduler(blocking != 0);
}
