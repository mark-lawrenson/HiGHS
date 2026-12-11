//! Port of `extern/amd/amd_order.c`: user-callable AMD minimum degree
//! ordering routine.
use super::amd::*;
use super::amd_1::Highs_amd_1;
use super::amd_aat::Highs_amd_aat;
use super::amd_internal::EMPTY;
use super::amd_preprocess::Highs_amd_preprocess;
use super::amd_valid::Highs_amd_valid;
use std::ffi::c_void;

pub fn Highs_amd_order(
    n: amd_int,
    Ap: &[amd_int],
    Ai: &[amd_int],
    P: &mut [amd_int],
    Control: Option<&[f64]>,
    mut Info: Option<&mut [f64]>,
    should_stop: Option<Highs_amd_ShouldStop>,
    stop_data: *mut c_void,
) -> i32 {
    let mut mem: f64 = 0.0;

    // clear the Info array, if it exists
    if let Some(info) = Info.as_deref_mut() {
        for i in 0..AMD_INFO {
            info[i] = EMPTY as f64;
        }
        info[AMD_N] = n as f64;
        info[AMD_STATUS] = AMD_OK as f64;
    }

    // make sure inputs exist and n is >= 0
    if n < 0 {
        if let Some(info) = Info.as_deref_mut() {
            info[AMD_STATUS] = AMD_INVALID as f64;
        }
        return AMD_INVALID; // arguments are invalid
    }

    if n == 0 {
        return AMD_OK; // n is 0 so there's nothing to do
    }

    let nz = Ap[n as usize];
    if let Some(info) = Info.as_deref_mut() {
        info[AMD_NZ] = nz as f64;
    }
    if nz < 0 {
        if let Some(info) = Info.as_deref_mut() {
            info[AMD_STATUS] = AMD_INVALID as f64;
        }
        return AMD_INVALID;
    }

    // check if n or nz will cause integer overflow
    let isz = std::mem::size_of::<amd_int>();
    if n as usize >= amd_int_max as usize / isz || nz as usize >= amd_int_max as usize / isz {
        if let Some(info) = Info.as_deref_mut() {
            info[AMD_STATUS] = AMD_OUT_OF_MEMORY as f64;
        }
        return AMD_OUT_OF_MEMORY; // problem too large
    }

    // check the input matrix:	AMD_OK, AMD_INVALID, or AMD_OK_BUT_JUMBLED
    let mut status = Highs_amd_valid(n, n, Ap, Ai);

    if status == AMD_INVALID {
        if let Some(info) = Info.as_deref_mut() {
            info[AMD_STATUS] = AMD_INVALID as f64;
        }
        return AMD_INVALID; // matrix is invalid
    }

    // allocate two size-n integer workspaces
    let nn = n as usize;
    let mut Len = vec![0 as amd_int; nn];
    let mut Pinv = vec![0 as amd_int; nn];
    mem += n as f64;
    mem += n as f64;

    let mut Rp: Vec<amd_int> = Vec::new();
    let mut Ri: Vec<amd_int> = Vec::new();
    let (Cp, Ci): (&[amd_int], &[amd_int]) = if status == AMD_OK_BUT_JUMBLED {
        // sort the input matrix and remove duplicate entries
        Rp = vec![0; nn + 1];
        Ri = vec![0; nz as usize];
        mem += (n + 1) as f64;
        mem += (if nz > 1 { nz } else { 1 }) as f64;
        // use Len and Pinv as workspace to create R = A'
        Highs_amd_preprocess(n, Ap, Ai, &mut Rp, &mut Ri, &mut Len, &mut Pinv);
        (&Rp, &Ri)
    } else {
        // order the input matrix as-is.  No need to compute R = A' first
        (Ap, Ai)
    };

    // determine the symmetry and count off-diagonal nonzeros in A+A'
    let nzaat = Highs_amd_aat(n, Cp, Ci, &mut Len, P, Info.as_deref_mut());

    // allocate workspace for matrix, elbow room, and 6 size-n vectors
    let mut slen = nzaat;
    let mut ok = slen.checked_add(nzaat / 5).is_some();
    slen += nzaat / 5;
    let mut i = 0;
    while ok && i < 7 {
        ok = slen.checked_add(nn).is_some();
        slen += nn;
        i += 1;
    }
    mem += slen as f64;
    ok = ok && slen < usize::MAX / isz && slen <= amd_int_max as usize;
    if !ok {
        if let Some(info) = Info.as_deref_mut() {
            info[AMD_STATUS] = AMD_OUT_OF_MEMORY as f64;
        }
        return AMD_OUT_OF_MEMORY;
    }
    let mut S = vec![0 as amd_int; slen];
    if let Some(info) = Info.as_deref_mut() {
        // memory usage, in bytes.
        info[AMD_MEMORY] = mem * isz as f64;
    }

    // order the matrix
    if Highs_amd_1(
        n, Cp, Ci, P, &mut Pinv, &mut Len, slen as amd_int, &mut S, Control, Info.as_deref_mut(), should_stop,
        stop_data,
    ) == AMD_INTERRUPTED
    {
        status = AMD_INTERRUPTED;
    }

    if let Some(info) = Info.as_deref_mut() {
        info[AMD_STATUS] = status as f64;
    }
    status // successful ordering, or interrupted
}
