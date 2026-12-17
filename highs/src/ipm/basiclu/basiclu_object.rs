//! Port of `highs/ipm/basiclu/basiclu_object.c`, `basiclu_object.h`.
//!
//! The object owns istore, xstore and the factor arrays, and reallocates them
//! as BASICLU asks. The C's malloc/realloc become Vecs; a reallocation keeps
//! the contents, as realloc does.

use super::basiclu::*;
use super::lu_initialize::lu_initialize;

#[derive(Default)]
pub struct basiclu_object {
    pub istore: Vec<lu_int>,
    pub xstore: Vec<f64>,
    pub Li: Vec<lu_int>,
    pub Ui: Vec<lu_int>,
    pub Wi: Vec<lu_int>,
    pub Lx: Vec<f64>,
    pub Ux: Vec<f64>,
    pub Wx: Vec<f64>,
    pub lhs: Vec<f64>,
    pub ilhs: Vec<lu_int>,
    pub nzlhs: lu_int,
    pub realloc_factor: f64,
}

/// Reallocate Li,Lx and/or Ui,Ux and/or Wi,Wx as requested in xstore.
fn lu_realloc_obj(obj: &mut basiclu_object) -> lu_int {
    let addmemL = obj.xstore[BASICLU_ADD_MEMORYL as usize] as lu_int;
    let addmemU = obj.xstore[BASICLU_ADD_MEMORYU as usize] as lu_int;
    let addmemW = obj.xstore[BASICLU_ADD_MEMORYW as usize] as lu_int;
    let realloc_factor = 1.0f64.max(obj.realloc_factor);

    if addmemL > 0 {
        let mut nelem = (obj.xstore[BASICLU_MEMORYL as usize] + addmemL as f64) as lu_int;
        nelem = (nelem as f64 * realloc_factor) as lu_int;
        obj.Li.resize(nelem as usize, 0);
        obj.Lx.resize(nelem as usize, 0.0);
        obj.xstore[BASICLU_MEMORYL as usize] = nelem as f64;
    }
    if addmemU > 0 {
        let mut nelem = (obj.xstore[BASICLU_MEMORYU as usize] + addmemU as f64) as lu_int;
        nelem = (nelem as f64 * realloc_factor) as lu_int;
        obj.Ui.resize(nelem as usize, 0);
        obj.Ux.resize(nelem as usize, 0.0);
        obj.xstore[BASICLU_MEMORYU as usize] = nelem as f64;
    }
    if addmemW > 0 {
        let mut nelem = (obj.xstore[BASICLU_MEMORYW as usize] + addmemW as f64) as lu_int;
        nelem = (nelem as f64 * realloc_factor) as lu_int;
        obj.Wi.resize(nelem as usize, 0);
        obj.Wx.resize(nelem as usize, 0.0);
        obj.xstore[BASICLU_MEMORYW as usize] = nelem as f64;
    }
    BASICLU_OK
}

fn isvalid(obj: &basiclu_object) -> bool {
    !obj.istore.is_empty() && !obj.xstore.is_empty()
}

/// Reset contents of lhs to zero.
fn lu_clear_lhs(obj: &mut basiclu_object) {
    let m = obj.xstore[BASICLU_DIM as usize] as lu_int;
    let nzsparse = (obj.xstore[BASICLU_SPARSE_THRESHOLD as usize] * m as f64) as lu_int;
    let nz = obj.nzlhs;
    if nz != 0 {
        if nz <= nzsparse {
            for p in 0..nz as usize {
                obj.lhs[obj.ilhs[p] as usize] = 0.0;
            }
        } else {
            obj.lhs[..m as usize].fill(0.0);
        }
        obj.nzlhs = 0;
    }
}

/// Pointers to the store and factor arrays, in the order of the basiclu_* calls.
macro_rules! stores {
    ($obj:expr) => {
        (
            View::of(&mut $obj.istore),
            View::of(&mut $obj.xstore),
            View::of(&mut $obj.Li),
            View::of(&mut $obj.Lx),
            View::of(&mut $obj.Ui),
            View::of(&mut $obj.Ux),
            View::of(&mut $obj.Wi),
            View::of(&mut $obj.Wx),
        )
    };
}

pub fn basiclu_obj_initialize(obj: &mut basiclu_object, m: lu_int) -> lu_int {
    if m < 0 {
        return BASICLU_ERROR_invalid_argument;
    }
    if m == 0 {
        *obj = basiclu_object::default();
        return BASICLU_OK;
    }
    let imemsize = (BASICLU_SIZE_ISTORE_1 + BASICLU_SIZE_ISTORE_M * m) as usize;
    let xmemsize = (BASICLU_SIZE_XSTORE_1 + BASICLU_SIZE_XSTORE_M * m) as usize;
    let fmemsize = m as usize; // initial length of Li, Lx, Ui, Ux, Wi, Wx
    obj.istore = vec![0; imemsize];
    // Differs from the C, which mallocs xstore: lu_reset clears only half of work0, so the C can read stale memory; zeroing keeps the port deterministic.
    obj.xstore = vec![0.0; xmemsize];
    obj.Li = vec![0; fmemsize];
    obj.Lx = vec![0.0; fmemsize];
    obj.Ui = vec![0; fmemsize];
    obj.Ux = vec![0.0; fmemsize];
    obj.Wi = vec![0; fmemsize];
    obj.Wx = vec![0.0; fmemsize];
    obj.lhs = vec![0.0; m as usize];
    obj.ilhs = vec![0; m as usize];
    obj.nzlhs = 0;
    obj.realloc_factor = 1.5;

    lu_initialize(m, View::of(&mut obj.istore), View::of(&mut obj.xstore));
    obj.xstore[BASICLU_MEMORYL as usize] = fmemsize as f64;
    obj.xstore[BASICLU_MEMORYU as usize] = fmemsize as f64;
    obj.xstore[BASICLU_MEMORYW as usize] = fmemsize as f64;
    BASICLU_OK
}

pub fn basiclu_obj_free(obj: &mut basiclu_object) {
    *obj = basiclu_object::default();
    obj.nzlhs = -1;
}

pub fn basiclu_obj_factorize(
    obj: &mut basiclu_object,
    Bbegin: &[lu_int],
    Bend: &[lu_int],
    Bi: &[lu_int],
    Bx: &[f64],
) -> lu_int {
    if !isvalid(obj) {
        return BASICLU_ERROR_invalid_object;
    }
    let (bb, be, bi, bx) = (View::Input(Bbegin), View::Input(Bend), View::Input(Bi), View::Input(Bx));
    let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
    let mut status = basiclu_factorize(is, xs, li, lx, ui, ux, wi, wx, bb, be, bi, bx, 0);
    while status == BASICLU_REALLOCATE {
        status = lu_realloc_obj(obj);
        if status != BASICLU_OK {
            break;
        }
        let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
        status = basiclu_factorize(is, xs, li, lx, ui, ux, wi, wx, bb, be, bi, bx, 1);
    }
    status
}

pub fn basiclu_obj_get_factors(
    obj: &mut basiclu_object,
    rowperm: Option<&mut [lu_int]>,
    colperm: Option<&mut [lu_int]>,
    Lcolptr: Option<&mut [lu_int]>,
    Lrowidx: Option<&mut [lu_int]>,
    Lvalue: Option<&mut [f64]>,
    Ucolptr: Option<&mut [lu_int]>,
    Urowidx: Option<&mut [lu_int]>,
    Uvalue: Option<&mut [f64]>,
) -> lu_int {
    if !isvalid(obj) {
        return BASICLU_ERROR_invalid_object;
    }
    let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
    basiclu_get_factors(
        is, xs, li, lx, ui, ux, wi, wx,
        View::of_opt(rowperm), View::of_opt(colperm),
        View::of_opt(Lcolptr), View::of_opt(Lrowidx), View::of_opt(Lvalue),
        View::of_opt(Ucolptr), View::of_opt(Urowidx), View::of_opt(Uvalue),
    )
}

pub fn basiclu_obj_solve_dense(obj: &mut basiclu_object, rhs: &[f64], lhs: &mut [f64], trans: u8) -> lu_int {
    if !isvalid(obj) {
        return BASICLU_ERROR_invalid_object;
    }
    let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
    basiclu_solve_dense(is, xs, li, lx, ui, ux, wi, wx, View::Input(rhs), View::of(lhs), trans)
}

pub fn basiclu_obj_solve_sparse(
    obj: &mut basiclu_object,
    nzrhs: lu_int,
    irhs: &[lu_int],
    xrhs: &[f64],
    trans: u8,
) -> lu_int {
    if !isvalid(obj) {
        return BASICLU_ERROR_invalid_object;
    }
    lu_clear_lhs(obj);
    let mut nzlhs = obj.nzlhs;
    let (ilhs, lhs) = (View::of(&mut obj.ilhs), View::of(&mut obj.lhs));
    let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
    let status = basiclu_solve_sparse(
        is, xs, li, lx, ui, ux, wi, wx, nzrhs, View::Input(irhs), View::Input(xrhs), Some(&mut nzlhs), ilhs,
        lhs, trans,
    );
    obj.nzlhs = nzlhs;
    status
}

pub fn basiclu_obj_solve_for_update(
    obj: &mut basiclu_object,
    nzrhs: lu_int,
    irhs: &[lu_int],
    xrhs: Option<&[f64]>,
    trans: u8,
    want_solution: lu_int,
) -> lu_int {
    let mut status = BASICLU_OK;
    if !isvalid(obj) {
        return BASICLU_ERROR_invalid_object;
    }
    lu_clear_lhs(obj);
    let xrhs = match xrhs {
        Some(x) => View::Input(x),
        None => View::Missing,
    };
    while status == BASICLU_OK {
        let mut nzlhs = obj.nzlhs;
        let (ilhs, lhs) = (View::of(&mut obj.ilhs), View::of(&mut obj.lhs));
        let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
        status = basiclu_solve_for_update(
            is, xs, li, lx, ui, ux, wi, wx, nzrhs, View::Input(irhs), xrhs,
            if want_solution != 0 { Some(&mut nzlhs) } else { None },
            ilhs, lhs, trans,
        );
        obj.nzlhs = nzlhs;
        if status != BASICLU_REALLOCATE {
            break;
        }
        status = lu_realloc_obj(obj);
    }
    status
}

pub fn basiclu_obj_update(obj: &mut basiclu_object, xtbl: f64) -> lu_int {
    let mut status = BASICLU_OK;
    if !isvalid(obj) {
        return BASICLU_ERROR_invalid_object;
    }
    while status == BASICLU_OK {
        let (is, xs, li, lx, ui, ux, wi, wx) = stores!(obj);
        status = basiclu_update(is, xs, li, lx, ui, ux, wi, wx, xtbl);
        if status != BASICLU_REALLOCATE {
            break;
        }
        status = lu_realloc_obj(obj);
    }
    status
}
