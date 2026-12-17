//! Ported from reference/highs_c_api.cpp; see lib.rs for the shared pointer helpers.
//!
//! Model extraction, IIS, crossover, ranging, the C callback bridge and the
//! deprecated wrappers (lines 760-775 and 1200 to the end of the C++ file).
#![allow(non_snake_case)]

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_void};
use std::ptr;

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::MatrixFormat;
use highs::lp_data::h_struct::HighsSolution;
use highs::lp_data::highs_callback::{HighsCallbackInput, HighsCallbackOutput};
use highs::lp_data::highs_iis::HighsIis;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_ranging::{HighsRanging, HighsRangingRecord};
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

use crate::{ERROR, c_str, copy_out, highs_mut, highs_ref, slice};

const OK: HighsInt = HighsStatus::kOk as HighsInt;

/// Copy at most `n` leading values; a negative `n` copies nothing. The C++
/// copies exactly `n`, reading past a shorter vector; this never does.
unsafe fn copy_n<T: Copy>(src: &[T], n: HighsInt, dst: *mut T) {
    let n = usize::try_from(n).unwrap_or(0).min(src.len());
    // SAFETY: Forwarded from the caller: `dst` is null or writable for `n` values.
    unsafe { copy_out(&src[..n], dst) };
}

/// The static `Highs_getHighsLpData`. Outputs C++ dereferences unconditionally
/// must be non-null, or the call returns kError before writing anything.
#[allow(clippy::too_many_arguments)]
unsafe fn get_highs_lp_data(
    lp: &HighsLp,
    a_format: HighsInt,
    num_col: *mut HighsInt,
    num_row: *mut HighsInt,
    num_nz: *mut HighsInt,
    sense: *mut HighsInt,
    offset: *mut c_double,
    col_cost: *mut c_double,
    col_lower: *mut c_double,
    col_upper: *mut c_double,
    row_lower: *mut c_double,
    row_upper: *mut c_double,
    a_start: *mut HighsInt,
    a_index: *mut HighsInt,
    a_value: *mut c_double,
    integrality: *mut HighsInt,
) -> HighsInt {
    if num_col.is_null() || num_row.is_null() || num_nz.is_null() || sense.is_null() || offset.is_null() {
        return ERROR;
    }
    let colwise = a_format == MatrixFormat::kColwise as HighsInt;
    let (nc, nr) = (lp.num_col_, lp.num_row_);
    // SAFETY: The caller supplies writable storage for each scalar output and,
    // for each non-null array, room for the documented number of values.
    unsafe {
        sense.write(lp.sense_ as HighsInt);
        offset.write(lp.offset_);
        num_col.write(nc);
        num_row.write(nr);
        num_nz.write(0);
        if nc > 0 {
            copy_n(&lp.col_cost_, nc, col_cost);
            copy_n(&lp.col_lower_, nc, col_lower);
            copy_n(&lp.col_upper_, nc, col_upper);
        }
        if nr > 0 {
            copy_n(&lp.row_lower_, nr, row_lower);
            copy_n(&lp.row_upper_, nr, row_upper);
        }
        if nc > 0 && nr > 0 {
            let num_start = if colwise { nc } else { nr };
            let transposed;
            let matrix = if colwise == lp.a_matrix_.is_colwise() {
                &lp.a_matrix_
            } else {
                let mut local = lp.a_matrix_.clone();
                if colwise {
                    local.ensure_colwise();
                } else {
                    local.ensure_rowwise();
                }
                transposed = local;
                &transposed
            };
            let nz = matrix.num_nz();
            num_nz.write(nz);
            copy_n(&matrix.start_, num_start, a_start);
            copy_n(&matrix.index_, nz, a_index);
            copy_n(&matrix.value_, nz, a_value);
        }
        if !lp.integrality_.is_empty() && !integrality.is_null() {
            for (i, ty) in lp.integrality_.iter().take(nc.max(0) as usize).enumerate() {
                integrality.add(i).write(*ty as HighsInt);
            }
        }
    }
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getModel(
    highs: *const c_void,
    a_format: HighsInt,
    _q_format: HighsInt,
    num_col: *mut HighsInt,
    num_row: *mut HighsInt,
    num_nz: *mut HighsInt,
    q_num_nz: *mut HighsInt,
    sense: *mut HighsInt,
    offset: *mut c_double,
    col_cost: *mut c_double,
    col_lower: *mut c_double,
    col_upper: *mut c_double,
    row_lower: *mut c_double,
    row_upper: *mut c_double,
    a_start: *mut HighsInt,
    a_index: *mut HighsInt,
    a_value: *mut c_double,
    q_start: *mut HighsInt,
    q_index: *mut HighsInt,
    q_value: *mut c_double,
    integrality: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { highs_ref(highs) }) else { return ERROR };
    let hessian = &h.get_model().hessian_;
    if hessian.dim_ > 0 && q_num_nz.is_null() {
        return ERROR;
    }
    // SAFETY: Forward the export's output contracts.
    let status = unsafe {
        get_highs_lp_data(
            h.get_lp(), a_format, num_col, num_row, num_nz, sense, offset, col_cost, col_lower,
            col_upper, row_lower, row_upper, a_start, a_index, a_value, integrality,
        )
    };
    if status != OK {
        return status;
    }
    if hessian.dim_ > 0 {
        // SAFETY: num_col was just written; q outputs follow the C contract.
        unsafe {
            let nc = *num_col;
            let q_nz = hessian.start_.get(nc as usize).copied().unwrap_or(0);
            q_num_nz.write(q_nz);
            copy_n(&hessian.start_, nc, q_start);
            copy_n(&hessian.index_, q_nz, q_index);
            copy_n(&hessian.value_, q_nz, q_value);
        }
    }
    OK
}

macro_rules! get_lp_export {
    ($api:ident, $lp:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(
            highs: *const c_void,
            a_format: HighsInt,
            num_col: *mut HighsInt,
            num_row: *mut HighsInt,
            num_nz: *mut HighsInt,
            sense: *mut HighsInt,
            offset: *mut c_double,
            col_cost: *mut c_double,
            col_lower: *mut c_double,
            col_upper: *mut c_double,
            row_lower: *mut c_double,
            row_upper: *mut c_double,
            a_start: *mut HighsInt,
            a_index: *mut HighsInt,
            a_value: *mut c_double,
            integrality: *mut HighsInt,
        ) -> HighsInt {
            // SAFETY: The caller supplies a live handle.
            let Some(h) = (unsafe { highs_ref(highs) }) else { return ERROR };
            let lp: fn(&Highs) -> &HighsLp = $lp;
            // SAFETY: Forward the export's output contracts.
            unsafe {
                get_highs_lp_data(
                    lp(h), a_format, num_col, num_row, num_nz, sense, offset, col_cost, col_lower,
                    col_upper, row_lower, row_upper, a_start, a_index, a_value, integrality,
                )
            }
        }
    };
}

get_lp_export!(Highs_getLp, Highs::get_lp);
get_lp_export!(Highs_getPresolvedLp, Highs::get_presolved_lp);
get_lp_export!(Highs_getIisLp, Highs::get_iis_lp);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getFixedLp(
    highs: *const c_void,
    a_format: HighsInt,
    num_col: *mut HighsInt,
    num_row: *mut HighsInt,
    num_nz: *mut HighsInt,
    sense: *mut HighsInt,
    offset: *mut c_double,
    col_cost: *mut c_double,
    col_lower: *mut c_double,
    col_upper: *mut c_double,
    row_lower: *mut c_double,
    row_upper: *mut c_double,
    a_start: *mut HighsInt,
    a_index: *mut HighsInt,
    a_value: *mut c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { highs_ref(highs) }) else { return ERROR };
    let mut lp = HighsLp::default();
    let status = h.get_fixed_lp(&mut lp) as HighsInt;
    if status == ERROR {
        return status;
    }
    // SAFETY: Forward the export's output contracts; no integrality output.
    let data = unsafe {
        get_highs_lp_data(
            &lp, a_format, num_col, num_row, num_nz, sense, offset, col_cost, col_lower, col_upper,
            row_lower, row_upper, a_start, a_index, a_value, ptr::null_mut(),
        )
    };
    if data != OK { data } else { status }
}

unsafe fn presolved_name(highs: *const c_void, is_col: bool, index: HighsInt, name: *mut c_char) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    let Some(h) = (unsafe { highs_ref(highs) }) else { return ERROR };
    let mut value = String::new();
    if h.get_col_or_row_name(h.get_presolved_lp(), is_col, index, &mut value) == HighsStatus::kError {
        return ERROR;
    }
    if name.is_null() {
        return ERROR;
    }
    // SAFETY: As strcpy, `name` is writable for the name and its terminator.
    unsafe {
        copy_out(value.as_bytes(), name.cast::<u8>());
        name.add(value.len()).write(0);
    }
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getPresolvedColName(highs: *const c_void, col: HighsInt, name: *mut c_char) -> HighsInt {
    // SAFETY: Forward the export's contracts.
    unsafe { presolved_name(highs, true, col, name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getPresolvedRowName(highs: *const c_void, row: HighsInt, name: *mut c_char) -> HighsInt {
    // SAFETY: Forward the export's contracts.
    unsafe { presolved_name(highs, false, row, name) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getIis(
    highs: *mut c_void,
    iis_num_col: *mut HighsInt,
    iis_num_row: *mut HighsInt,
    col_index: *mut HighsInt,
    row_index: *mut HighsInt,
    col_bound: *mut HighsInt,
    row_bound: *mut HighsInt,
    col_status: *mut HighsInt,
    row_status: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else { return ERROR };
    if iis_num_col.is_null() || iis_num_row.is_null() {
        return ERROR;
    }
    let mut iis = HighsIis::default();
    let status = h.get_iis(&mut iis) as HighsInt;
    if status == ERROR {
        return status;
    }
    let (nc, nr) = (iis.col_index_.len() as HighsInt, iis.row_index_.len() as HighsInt);
    let (lp_nc, lp_nr) = (h.get_lp().num_col_, h.get_lp().num_row_);
    // SAFETY: The caller supplies writable counts and, for each non-null array,
    // room for the IIS size or the model's column/row count respectively.
    unsafe {
        iis_num_col.write(nc);
        iis_num_row.write(nr);
        copy_n(&iis.col_index_, nc, col_index);
        copy_n(&iis.row_index_, nr, row_index);
        copy_n(&iis.col_bound_, nc, col_bound);
        copy_n(&iis.row_bound_, nr, row_bound);
        copy_n(&iis.col_status_, lp_nc, col_status);
        copy_n(&iis.row_status_, lp_nr, row_status);
    }
    status
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_crossover(
    highs: *mut c_void,
    num_col: HighsInt,
    num_row: HighsInt,
    col_value: *const c_double,
    col_dual: *const c_double,
    row_dual: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else { return ERROR };
    let mut solution = HighsSolution::default();
    if !col_value.is_null() {
        // SAFETY: A non-null col_value holds num_col values.
        let Some(v) = (unsafe { slice(col_value, num_col) }) else { return ERROR };
        solution.value_valid = true;
        solution.col_value = v.to_vec();
    }
    if !col_dual.is_null() && !row_dual.is_null() {
        // SAFETY: Non-null duals hold num_col and num_row values.
        let (Some(cd), Some(rd)) = (unsafe { (slice(col_dual, num_col), slice(row_dual, num_row)) }) else {
            return ERROR;
        };
        solution.dual_valid = true;
        solution.col_dual = cd.to_vec();
        solution.row_dual = rd.to_vec();
    }
    h.crossover(&solution) as HighsInt
}

/// The four outputs of one ranging record.
type RangingOut = (*mut c_double, *mut c_double, *mut HighsInt, *mut HighsInt);

unsafe fn put_ranging(record: &HighsRangingRecord, n: HighsInt, out: RangingOut) {
    // SAFETY: Forwarded: each non-null output has room for `n` values.
    unsafe {
        copy_n(&record.value_, n, out.0);
        copy_n(&record.objective_, n, out.1);
        copy_n(&record.in_var_, n, out.2);
        copy_n(&record.ou_var_, n, out.3);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getRanging(
    highs: *mut c_void,
    col_cost_up_value: *mut c_double,
    col_cost_up_objective: *mut c_double,
    col_cost_up_in_var: *mut HighsInt,
    col_cost_up_ou_var: *mut HighsInt,
    col_cost_dn_value: *mut c_double,
    col_cost_dn_objective: *mut c_double,
    col_cost_dn_in_var: *mut HighsInt,
    col_cost_dn_ou_var: *mut HighsInt,
    col_bound_up_value: *mut c_double,
    col_bound_up_objective: *mut c_double,
    col_bound_up_in_var: *mut HighsInt,
    col_bound_up_ou_var: *mut HighsInt,
    col_bound_dn_value: *mut c_double,
    col_bound_dn_objective: *mut c_double,
    col_bound_dn_in_var: *mut HighsInt,
    col_bound_dn_ou_var: *mut HighsInt,
    row_bound_up_value: *mut c_double,
    row_bound_up_objective: *mut c_double,
    row_bound_up_in_var: *mut HighsInt,
    row_bound_up_ou_var: *mut HighsInt,
    row_bound_dn_value: *mut c_double,
    row_bound_dn_objective: *mut c_double,
    row_bound_dn_in_var: *mut HighsInt,
    row_bound_dn_ou_var: *mut HighsInt,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else { return ERROR };
    let mut ranging = HighsRanging::default();
    let status = h.get_ranging(&mut ranging) as HighsInt;
    if status == ERROR {
        return status;
    }
    let (nc, nr) = (h.get_num_col(), h.get_num_row());
    // SAFETY: Each non-null output has room for num_col or num_row values.
    unsafe {
        put_ranging(&ranging.col_cost_up, nc, (col_cost_up_value, col_cost_up_objective, col_cost_up_in_var, col_cost_up_ou_var));
        put_ranging(&ranging.col_cost_dn, nc, (col_cost_dn_value, col_cost_dn_objective, col_cost_dn_in_var, col_cost_dn_ou_var));
        put_ranging(&ranging.col_bound_up, nc, (col_bound_up_value, col_bound_up_objective, col_bound_up_in_var, col_bound_up_ou_var));
        put_ranging(&ranging.col_bound_dn, nc, (col_bound_dn_value, col_bound_dn_objective, col_bound_dn_in_var, col_bound_dn_ou_var));
        put_ranging(&ranging.row_bound_up, nr, (row_bound_up_value, row_bound_up_objective, row_bound_up_in_var, row_bound_up_ou_var));
        put_ranging(&ranging.row_bound_dn, nr, (row_bound_dn_value, row_bound_dn_objective, row_bound_dn_in_var, row_bound_dn_ou_var));
    }
    status
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_feasibilityRelaxation(
    highs: *mut c_void,
    global_lower_penalty: c_double,
    global_upper_penalty: c_double,
    global_rhs_penalty: c_double,
    local_lower_penalty: *const c_double,
    local_upper_penalty: *const c_double,
    local_rhs_penalty: *const c_double,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else { return ERROR };
    let (nc, nr) = (h.get_num_col(), h.get_num_row());
    // SAFETY: Non-null local penalties hold num_col, num_col and num_row values.
    let (lower, upper, rhs) = unsafe {
        (
            (!local_lower_penalty.is_null()).then(|| slice(local_lower_penalty, nc)).flatten(),
            (!local_upper_penalty.is_null()).then(|| slice(local_upper_penalty, nc)).flatten(),
            (!local_rhs_penalty.is_null()).then(|| slice(local_rhs_penalty, nr)).flatten(),
        )
    };
    h.feasibility_relaxation(global_lower_penalty, global_upper_penalty, global_rhs_penalty, lower, upper, rhs)
        as HighsInt
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_resetThreadScheduler(blocking: HighsInt) {
    Highs::reset_thread_scheduler(blocking != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn Highs_getThreadSchedulerNumThreads() -> HighsInt {
    Highs::get_thread_scheduler_num_threads()
}

/// `HighsCallbackDataOut` of `lp_data/HighsCallbackStruct.h`, field for field.
#[repr(C)]
pub struct HighsCallbackDataOut {
    cbdata: *mut c_void,
    log_type: c_int,
    running_time: c_double,
    simplex_iteration_count: HighsInt,
    ipm_iteration_count: HighsInt,
    pdlp_iteration_count: HighsInt,
    qpasm_iteration_count: HighsInt,
    objective_function_value: c_double,
    mip_node_count: i64,
    mip_total_lp_iterations: i64,
    mip_primal_bound: c_double,
    mip_dual_bound: c_double,
    mip_gap: c_double,
    mip_solution: *mut c_double,
    mip_solution_size: HighsInt,
    cutpool_num_col: HighsInt,
    cutpool_num_cut: HighsInt,
    cutpool_num_nz: HighsInt,
    cutpool_start: *mut HighsInt,
    cutpool_index: *mut HighsInt,
    cutpool_value: *mut c_double,
    cutpool_lower: *mut c_double,
    cutpool_upper: *mut c_double,
    qp_solution: *mut c_double,
    qp_solution_size: HighsInt,
    external_solution_query_origin: HighsInt,
}

/// `HighsCallbackDataIn` of `lp_data/HighsCallbackStruct.h`, field for field.
#[repr(C)]
pub struct HighsCallbackDataIn {
    user_interrupt: c_int,
    user_solution: *mut c_double,
    cbdata: *mut c_void,
    user_has_solution: c_int,
    user_solution_size: HighsInt,
}

pub type HighsCCallbackType = Option<
    unsafe extern "C" fn(c_int, *const c_char, *const HighsCallbackDataOut, *mut HighsCallbackDataIn, *mut c_void),
>;

/// As `std::vector::data()`: null when empty. The C side only reads it.
fn data<T>(v: &[T]) -> *mut T {
    if v.is_empty() { ptr::null_mut() } else { v.as_ptr().cast_mut() }
}

fn data_out(out: &HighsCallbackOutput) -> HighsCallbackDataOut {
    HighsCallbackDataOut {
        cbdata: ptr::from_ref(out).cast_mut().cast(),
        log_type: out.log_type as c_int,
        running_time: out.running_time,
        simplex_iteration_count: out.simplex_iteration_count,
        ipm_iteration_count: out.ipm_iteration_count,
        pdlp_iteration_count: out.pdlp_iteration_count,
        qpasm_iteration_count: out.qpasm_iteration_count,
        objective_function_value: out.objective_function_value,
        mip_node_count: out.mip_node_count,
        mip_total_lp_iterations: out.mip_total_lp_iterations,
        mip_primal_bound: out.mip_primal_bound,
        mip_dual_bound: out.mip_dual_bound,
        mip_gap: out.mip_gap,
        mip_solution: data(&out.mip_solution),
        mip_solution_size: out.mip_solution.len() as HighsInt,
        cutpool_num_col: out.cutpool_num_col,
        cutpool_num_cut: out.cutpool_lower.len() as HighsInt,
        cutpool_num_nz: out.cutpool_value.len() as HighsInt,
        cutpool_start: data(&out.cutpool_start),
        cutpool_index: data(&out.cutpool_index),
        cutpool_value: data(&out.cutpool_value),
        cutpool_lower: data(&out.cutpool_lower),
        cutpool_upper: data(&out.cutpool_upper),
        qp_solution: data(&out.qp_solution),
        qp_solution_size: out.qp_solution.len() as HighsInt,
        external_solution_query_origin: out.external_solution_query_origin,
    }
}

/// The C function and its user data, kept in the solver's callback closure.
struct CCallback {
    function: unsafe extern "C" fn(c_int, *const c_char, *const HighsCallbackDataOut, *mut HighsCallbackDataIn, *mut c_void),
    user_data: *mut c_void,
}

// SAFETY: The C caller of Highs_setCallback promises that its callback may be
// invoked, with its user data, from whichever solver thread raises an event.
// The solver serializes the invocations behind a mutex.
unsafe impl Send for CCallback {}

impl CCallback {
    fn call(&self, kind: i32, message: &str, out: &HighsCallbackOutput, input: &mut HighsCallbackInput) {
        let message = CString::new(message.split('\0').next().unwrap_or_default()).unwrap_or_default();
        let c_out = data_out(out);
        let input: *mut HighsCallbackInput = input;
        // SAFETY: `input` is live for this call; the C side reaches it only
        // through cbdata and user_solution, both derived from this pointer.
        let mut c_in = unsafe {
            HighsCallbackDataIn {
                user_interrupt: (*input).user_interrupt as c_int,
                user_solution: data(&(*input).user_solution),
                cbdata: input.cast(),
                user_has_solution: (*input).user_has_solution as c_int,
                user_solution_size: (*input).user_solution.len() as HighsInt,
            }
        };
        let own_solution = c_in.user_solution;
        // SAFETY: The registered C callback per the caller's contract, given
        // structs and a message that outlive the call.
        unsafe { (self.function)(kind, message.as_ptr(), &c_out, &mut c_in, self.user_data) };
        // SAFETY: As above; the C side has returned.
        unsafe {
            let input = &mut *input;
            input.user_interrupt = c_in.user_interrupt != 0;
            input.user_has_solution = c_in.user_has_solution != 0;
            // A callback may point user_solution at its own buffer instead.
            if !c_in.user_solution.is_null() && c_in.user_solution != own_solution {
                let n = usize::try_from(c_in.user_solution_size).unwrap_or(0).min(input.user_solution.len());
                ptr::copy_nonoverlapping(c_in.user_solution, input.user_solution.as_mut_ptr(), n);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setCallback(
    highs: *mut c_void,
    user_callback: HighsCCallbackType,
    user_callback_data: *mut c_void,
) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    let Some(h) = (unsafe { highs_mut(highs) }) else { return ERROR };
    // C++ would call a null function; here a null callback clears it instead.
    let Some(function) = user_callback else { return h.set_c_callback(None) as HighsInt };
    let callback = CCallback { function, user_data: user_callback_data };
    h.set_callback(move |kind, message, out, input| callback.call(kind, message, out, input)) as HighsInt
}

#[unsafe(no_mangle)]
// C++ passes the HighsInt to startCallback(const int), narrowing it as `as` does.
pub unsafe extern "C" fn Highs_startCallback(highs: *mut c_void, callback_type: HighsInt) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { highs_mut(highs) }.map_or(ERROR, |h| h.start_callback(callback_type as c_int) as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_stopCallback(highs: *mut c_void, callback_type: HighsInt) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe { highs_mut(highs) }.map_or(ERROR, |h| h.stop_callback(callback_type as c_int) as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getCallbackDataOutItem(
    data_out: *const HighsCallbackDataOut,
    item_name: *const c_char,
) -> *const c_void {
    // SAFETY: The caller passes the data_out its callback received and a C string.
    let (Some(d), Some(name)) = (unsafe { data_out.as_ref() }, unsafe { c_str(item_name) }) else {
        return ptr::null();
    };
    fn p<T>(r: &T) -> *const c_void {
        ptr::from_ref(r).cast()
    }
    match name {
        "log_type" => p(&d.log_type),
        "running_time" => p(&d.running_time),
        "simplex_iteration_count" => p(&d.simplex_iteration_count),
        "ipm_iteration_count" => p(&d.ipm_iteration_count),
        "pdlp_iteration_count" => p(&d.pdlp_iteration_count),
        "qpasm_iteration_count" => p(&d.qpasm_iteration_count),
        "objective_function_value" => p(&d.objective_function_value),
        "mip_node_count" => p(&d.mip_node_count),
        "mip_total_lp_iterations" => p(&d.mip_total_lp_iterations),
        "mip_primal_bound" => p(&d.mip_primal_bound),
        "mip_dual_bound" => p(&d.mip_dual_bound),
        "mip_gap" => p(&d.mip_gap),
        "mip_solution" => d.mip_solution.cast_const().cast(),
        "cutpool_num_col" => p(&d.cutpool_num_col),
        "cutpool_num_cut" => p(&d.cutpool_num_cut),
        "cutpool_num_nz" => p(&d.cutpool_num_nz),
        "cutpool_start" => d.cutpool_start.cast_const().cast(),
        "cutpool_index" => d.cutpool_index.cast_const().cast(),
        "cutpool_value" => d.cutpool_value.cast_const().cast(),
        "cutpool_lower" => d.cutpool_lower.cast_const().cast(),
        "cutpool_upper" => d.cutpool_upper.cast_const().cast(),
        "qp_solution" => d.qp_solution.cast_const().cast(),
        _ => ptr::null(),
    }
}

/// `callbackInputCall`: run `f` on the HighsCallbackInput behind cbdata and
/// refresh the C view of it, which is copied back when the callback returns.
unsafe fn callback_input_call(
    data_in: *mut HighsCallbackDataIn,
    f: impl FnOnce(&mut HighsCallbackInput) -> HighsStatus,
) -> HighsInt {
    // SAFETY: The caller passes the data_in its callback received, or null.
    let Some(d) = (unsafe { data_in.as_mut() }) else { return ERROR };
    // SAFETY: cbdata was set by CCallback::call to the live HighsCallbackInput.
    let Some(obj) = (unsafe { d.cbdata.cast::<HighsCallbackInput>().as_mut() }) else { return ERROR };
    let status = f(obj);
    d.user_has_solution = obj.user_has_solution as c_int;
    // repairSolution can replace the buffer; keep the C view pointing at it.
    if d.user_solution.is_null() || d.user_solution_size as usize == obj.user_solution.len() {
        d.user_solution = data(&obj.user_solution);
        d.user_solution_size = obj.user_solution.len() as HighsInt;
    }
    status as HighsInt
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setCallbackSolution(
    data_in: *mut HighsCallbackDataIn,
    num_entries: HighsInt,
    value: *const c_double,
) -> HighsInt {
    // SAFETY: A non-null value holds num_entries values. Null reaches the
    // solver as empty, which it reports as C++ does.
    let value = unsafe { slice(value, num_entries) }.unwrap_or_default();
    // SAFETY: Forward the export's contract.
    unsafe { callback_input_call(data_in, |obj| obj.set_solution(num_entries, value)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setCallbackSparseSolution(
    data_in: *mut HighsCallbackDataIn,
    num_entries: HighsInt,
    index: *const HighsInt,
    value: *const c_double,
) -> HighsInt {
    // SAFETY: Non-null index and value hold num_entries values each.
    let (index_s, value_s) =
        unsafe { (slice(index, num_entries).unwrap_or_default(), slice(value, num_entries).unwrap_or_default()) };
    // SAFETY: Forward the export's contract.
    unsafe {
        callback_input_call(data_in, |obj| {
            // An empty packed solution: the Rust API cannot tell it from a
            // full one, so give assessUserColValues' answer here (no log).
            if !index.is_null() && num_entries == 0 {
                return HighsStatus::kWarning;
            }
            obj.set_solution_by_index(num_entries, index_s, value_s)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_repairCallbackSolution(data_in: *mut HighsCallbackDataIn) -> HighsInt {
    // SAFETY: Forward the export's contract.
    unsafe { callback_input_call(data_in, HighsCallbackInput::repair_solution) }
}

// *********************
// * Deprecated methods*
// *********************

#[unsafe(no_mangle)]
pub extern "C" fn Highs_compilationDate() -> *const c_char {
    c"Deprecated".as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_call(
    num_col: HighsInt,
    num_row: HighsInt,
    num_nz: HighsInt,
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
    println!("Method Highs_call is deprecated: alternative method is Highs_lpCall");
    let aformat_columnwise = 1;
    let sense = 1;
    let offset = 0.0;
    // SAFETY: Forward the export's contracts, which are Highs_lpCall's.
    unsafe {
        crate::model::Highs_lpCall(
            num_col, num_row, num_nz, aformat_columnwise, sense, offset, col_cost, col_lower, col_upper,
            row_lower, row_upper, a_start, a_index, a_value, col_value, col_dual, row_value, row_dual,
            col_basis_status, row_basis_status, model_status,
        )
    }
}

/// Log the deprecation on the handle, as `Highs::deprecationMessage`.
unsafe fn deprecated(highs: *const c_void, method: &str, alternative: &str) -> bool {
    // SAFETY: The caller supplies a live handle or null.
    match unsafe { highs_ref(highs) } {
        Some(h) => {
            h.deprecation_message(method, alternative);
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_setOptionValue(highs: *mut c_void, option: *const c_char, value: *const c_char) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle and two C strings.
    unsafe {
        if !deprecated(highs, "Highs_setOptionValue", "Highs_setStringOptionValue") {
            return ERROR;
        }
        let (Some(h), Some(option), Some(value)) = (highs_mut(highs), c_str(option), c_str(value)) else {
            return ERROR;
        };
        h.set_option_value(option, value) as HighsInt
    }
}

macro_rules! quiet {
    ($api:ident, $($arg:ident: $ty:ty),*) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(highs: *mut c_void $(, $arg: $ty)*) -> HighsInt {
            $(let _ = $arg;)*
            // SAFETY: The caller supplies a live exclusive handle.
            unsafe {
                if !deprecated(highs, stringify!($api), "None") {
                    return ERROR;
                }
                highs_mut(highs).map_or(ERROR, |h| h.set_option_value("output_flag", false) as HighsInt)
            }
        }
    };
}

quiet!(Highs_runQuiet,);
quiet!(Highs_setHighsLogfile, logfile: *const c_void);
quiet!(Highs_setHighsOutput, outputfile: *const c_void);

macro_rules! iteration_count {
    ($api:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(highs: *const c_void) -> HighsInt {
            // SAFETY: The caller supplies a live handle.
            unsafe {
                if !deprecated(highs, stringify!($api), "Highs_getIntInfoValue") {
                    return ERROR;
                }
                highs_ref(highs).map_or(ERROR, |h| h.get_info().simplex_iteration_count)
            }
        }
    };
}

iteration_count!(Highs_getIterationCount);
iteration_count!(Highs_getSimplexIterationCount);

/// A deprecated name that logs and then calls its replacement export.
macro_rules! renamed {
    ($api:ident => $target:path, $alt:literal, $handle:ty, $ret:ty, $err:expr $(, $arg:ident: $ty:ty)*) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $api(highs: $handle $(, $arg: $ty)*) -> $ret {
            // SAFETY: The caller supplies a live handle and the replacement's
            // pointer contracts, which are this export's.
            unsafe {
                if !deprecated(highs, stringify!($api), $alt) {
                    return $err;
                }
                $target(highs $(, $arg)*)
            }
        }
    };
}

renamed!(Highs_setHighsBoolOptionValue => crate::Highs_setBoolOptionValue, "Highs_setBoolOptionValue",
    *mut c_void, HighsInt, ERROR, option: *const c_char, value: HighsInt);
renamed!(Highs_setHighsIntOptionValue => crate::Highs_setIntOptionValue, "Highs_setIntOptionValue",
    *mut c_void, HighsInt, ERROR, option: *const c_char, value: HighsInt);
renamed!(Highs_setHighsDoubleOptionValue => crate::Highs_setDoubleOptionValue, "Highs_setDoubleOptionValue",
    *mut c_void, HighsInt, ERROR, option: *const c_char, value: c_double);
renamed!(Highs_setHighsStringOptionValue => crate::Highs_setStringOptionValue, "Highs_setStringOptionValue",
    *mut c_void, HighsInt, ERROR, option: *const c_char, value: *const c_char);
renamed!(Highs_setHighsOptionValue => Highs_setOptionValue, "Highs_setOptionValue",
    *mut c_void, HighsInt, ERROR, option: *const c_char, value: *const c_char);
renamed!(Highs_getHighsBoolOptionValue => crate::model::Highs_getBoolOptionValue, "Highs_getBoolOptionValue",
    *const c_void, HighsInt, ERROR, option: *const c_char, value: *mut HighsInt);
renamed!(Highs_getHighsIntOptionValue => crate::model::Highs_getIntOptionValue, "Highs_getIntOptionValue",
    *const c_void, HighsInt, ERROR, option: *const c_char, value: *mut HighsInt);
renamed!(Highs_getHighsDoubleOptionValue => crate::model::Highs_getDoubleOptionValue, "Highs_getDoubleOptionValue",
    *const c_void, HighsInt, ERROR, option: *const c_char, value: *mut c_double);
renamed!(Highs_getHighsStringOptionValue => crate::model::Highs_getStringOptionValue, "Highs_getStringOptionValue",
    *const c_void, HighsInt, ERROR, option: *const c_char, value: *mut c_char);
renamed!(Highs_getHighsOptionType => crate::Highs_getOptionType, "Highs_getOptionType",
    *const c_void, HighsInt, ERROR, option: *const c_char, value: *mut HighsInt);
renamed!(Highs_getHighsIntInfoValue => crate::Highs_getIntInfoValue, "Highs_getIntInfoValue",
    *const c_void, HighsInt, ERROR, info: *const c_char, value: *mut HighsInt);
renamed!(Highs_getHighsDoubleInfoValue => crate::Highs_getDoubleInfoValue, "Highs_getDoubleInfoValue",
    *const c_void, HighsInt, ERROR, info: *const c_char, value: *mut c_double);
renamed!(Highs_getHighsRunTime => crate::modify::Highs_getRunTime, "Highs_getRunTime",
    *const c_void, c_double, ERROR as c_double);
renamed!(Highs_getHighsInfinity => crate::modify::Highs_getInfinity, "Highs_getInfinity",
    *const c_void, c_double, ERROR as c_double);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_resetHighsOptions(highs: *mut c_void) -> HighsInt {
    // SAFETY: The caller supplies a live exclusive handle.
    unsafe {
        if !deprecated(highs, "Highs_resetHighsOptions", "Highs_resetOptions") {
            return ERROR;
        }
        // The same call as Highs_resetOptions.
        highs_mut(highs).map_or(ERROR, |h| h.reset_options() as HighsInt)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getNumCols(highs: *const c_void) -> HighsInt {
    // SAFETY: Forward the export's contract.
    unsafe { crate::Highs_getNumCol(highs) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getNumRows(highs: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle. The same call as Highs_getNumRow.
    unsafe { highs_ref(highs) }.map_or(ERROR, Highs::get_num_row)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_getScaledModelStatus(highs: *const c_void) -> HighsInt {
    // SAFETY: The caller supplies a live handle.
    unsafe { highs_ref(highs) }.map_or(ERROR, |h| *h.get_model_status() as HighsInt)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Highs_initializeExtras(directory: *const c_char, search_if_empty: HighsInt) -> HighsInt {
    let dir = if directory.is_null() {
        ""
    } else {
        // SAFETY: A non-null directory is a C string.
        match unsafe { CStr::from_ptr(directory) }.to_str() {
            Ok(dir) => dir,
            Err(_) => return ERROR,
        }
    };
    Highs::initialize_extras(dir, search_if_empty != 0) as HighsInt
}
