//! Port of `highs/ipm/basiclu/lu_internal.c`, `lu_internal.h`.
//!
//! `lu` gives access to istore, xstore. Scalars are copied in by `lu_load` and
//! back by `lu_save`; subarrays of istore, xstore and the user arrays Li, Lx, Ui,
//! Ux, Wi, Wx are aliased by `P` pointers, as in the C.

use super::basiclu::*;
use super::lu_def::*;

// private entries in xstore
const BASICLU_TASK: lu_int = 256;
const BASICLU_FTCOLUMN_IN: lu_int = 257;
const BASICLU_FTCOLUMN_OUT: lu_int = 258;
const BASICLU_PIVOT_ROW: lu_int = 259;
const BASICLU_PIVOT_COL: lu_int = 260;
const BASICLU_MIN_COLNZ: lu_int = 262;
const BASICLU_MIN_ROWNZ: lu_int = 263;
const BASICLU_MARKER: lu_int = 266;
const BASICLU_UPDATE_COST_NUMER: lu_int = 267;
const BASICLU_UPDATE_COST_DENOM: lu_int = 268;
const BASICLU_PIVOTLEN: lu_int = 269;

#[derive(Default, Clone, Copy)]
pub struct lu {
    // user parameters, not modified
    pub Lmem: lu_int,
    pub Umem: lu_int,
    pub Wmem: lu_int,
    pub droptol: f64,
    pub abstol: f64,
    pub reltol: f64,
    pub nzbias: lu_int,
    pub maxsearch: lu_int,
    pub pad: lu_int,
    pub stretch: f64,
    pub compress_thres: f64,
    pub sparse_thres: f64,
    pub search_rows: lu_int,
    pub basiclu_time_start: f64,
    pub basiclu_time_limit: f64,

    // user readable
    pub m: lu_int,
    pub addmemL: lu_int,
    pub addmemU: lu_int,
    pub addmemW: lu_int,

    pub nupdate: lu_int,
    pub nforrest: lu_int,
    pub nfactorize: lu_int,
    pub nupdate_total: lu_int,
    pub nforrest_total: lu_int,
    pub nsymperm_total: lu_int,
    pub Lnz: lu_int,
    pub Unz: lu_int,
    pub Rnz: lu_int,
    pub min_pivot: f64,
    pub max_pivot: f64,
    pub max_eta: f64,
    pub update_cost_numer: f64,
    pub update_cost_denom: f64,
    pub time_factorize: f64,
    pub time_solve: f64,
    pub time_update: f64,
    pub time_factorize_total: f64,
    pub time_solve_total: f64,
    pub time_update_total: f64,
    pub Lflops: f64,
    pub Uflops: f64,
    pub Rflops: f64,
    pub condestL: f64,
    pub condestU: f64,
    pub normL: f64,
    pub normU: f64,
    pub normestLinv: f64,
    pub normestUinv: f64,
    pub onenorm: f64,
    pub infnorm: f64,
    pub residual_test: f64,

    pub matrix_nz: lu_int,
    pub rank: lu_int,
    pub bump_size: lu_int,
    pub bump_nz: lu_int,
    pub nsearch_pivot: lu_int,
    pub nexpand: lu_int,
    pub ngarbage: lu_int,
    pub factor_flops: lu_int,
    pub time_singletons: f64,
    pub time_search_pivot: f64,
    pub time_elim_pivot: f64,

    pub pivot_error: f64,

    // private
    pub task: lu_int,
    pub pivot_row: lu_int,
    pub pivot_col: lu_int,
    pub ftran_for_update: lu_int,
    pub btran_for_update: lu_int,
    pub marker: lu_int,
    pub pivotlen: lu_int,
    pub rankdef: lu_int,
    pub min_colnz: lu_int,
    pub min_rownz: lu_int,

    // aliases to user arrays
    pub Lindex: P<lu_int>,
    pub Uindex: P<lu_int>,
    pub Windex: P<lu_int>,
    pub Lvalue: P<f64>,
    pub Uvalue: P<f64>,
    pub Wvalue: P<f64>,

    // pointers into istore; the second of each pair shares memory with the first
    pub colcount_flink: P<lu_int>,
    pub pivotcol: P<lu_int>,
    pub colcount_blink: P<lu_int>,
    pub pivotrow: P<lu_int>,
    pub rowcount_flink: P<lu_int>,
    pub Rbegin: P<lu_int>,
    pub eta_row: P<lu_int>,
    pub rowcount_blink: P<lu_int>,
    pub iwork1: P<lu_int>,
    pub Wbegin: P<lu_int>,
    pub Lbegin: P<lu_int>,
    pub Wend: P<lu_int>,
    pub Ltbegin: P<lu_int>,
    pub Wflink: P<lu_int>,
    pub Ltbegin_p: P<lu_int>,
    pub Wblink: P<lu_int>,
    pub p: P<lu_int>,
    pub pinv: P<lu_int>,
    pub pmap: P<lu_int>,
    pub qinv: P<lu_int>,
    pub qmap: P<lu_int>,
    pub Lbegin_p: P<lu_int>,
    pub Ubegin: P<lu_int>,
    pub iwork0: P<lu_int>,
    pub marked: P<lu_int>,

    // pointers into xstore
    pub work0: P<f64>,
    pub work1: P<f64>,
    pub col_pivot: P<f64>,
    pub row_pivot: P<f64>,
}

/// Initialize `this` from istore, xstore if these are a valid BASICLU instance.
/// The remaining arguments are copied only and can be null.
///
/// Return BASICLU_OK or BASICLU_ERROR_invalid_store
pub fn lu_load(
    this: &mut lu,
    istore: P<lu_int>,
    xstore: P<f64>,
    Li: P<lu_int>,
    Lx: P<f64>,
    Ui: P<lu_int>,
    Ux: P<f64>,
    Wi: P<lu_int>,
    Wx: P<f64>,
) -> lu_int {
    if istore.is_null()
        || istore[0] != BASICLU_HASH
        || xstore.is_null()
        || xstore[0] != BASICLU_HASH as f64
    {
        return BASICLU_ERROR_invalid_store;
    }
    let x = |k: lu_int| xstore[k];
    let xi = |k: lu_int| xstore[k] as lu_int;

    // user parameters
    this.Lmem = xi(BASICLU_MEMORYL);
    this.Umem = xi(BASICLU_MEMORYU);
    this.Wmem = xi(BASICLU_MEMORYW);
    this.droptol = x(BASICLU_DROP_TOLERANCE);
    this.abstol = x(BASICLU_ABS_PIVOT_TOLERANCE);
    this.reltol = x(BASICLU_REL_PIVOT_TOLERANCE);
    this.reltol = fmin(this.reltol, 1.0);
    this.nzbias = xi(BASICLU_BIAS_NONZEROS);
    this.maxsearch = xi(BASICLU_MAXN_SEARCH_PIVOT);
    this.pad = xi(BASICLU_PAD);
    this.stretch = x(BASICLU_STRETCH);
    this.compress_thres = x(BASICLU_COMPRESSION_THRESHOLD);
    this.sparse_thres = x(BASICLU_SPARSE_THRESHOLD);
    this.search_rows = (x(BASICLU_SEARCH_ROWS) != 0.0) as lu_int;
    this.basiclu_time_start = x(BASICLU_TIME_START);
    this.basiclu_time_limit = x(BASICLU_TIME_LIMIT);

    // user readable
    let m = xi(BASICLU_DIM);
    this.m = m;
    this.addmemL = 0;
    this.addmemU = 0;
    this.addmemW = 0;

    this.nupdate = xi(BASICLU_NUPDATE);
    this.nforrest = xi(BASICLU_NFORREST);
    this.nfactorize = xi(BASICLU_NFACTORIZE);
    this.nupdate_total = xi(BASICLU_NUPDATE_TOTAL);
    this.nforrest_total = xi(BASICLU_NFORREST_TOTAL);
    this.nsymperm_total = xi(BASICLU_NSYMPERM_TOTAL);
    this.Lnz = xi(BASICLU_LNZ);
    this.Unz = xi(BASICLU_UNZ);
    this.Rnz = xi(BASICLU_RNZ);
    this.min_pivot = x(BASICLU_MIN_PIVOT);
    this.max_pivot = x(BASICLU_MAX_PIVOT);
    this.max_eta = x(BASICLU_MAX_ETA);
    this.update_cost_numer = x(BASICLU_UPDATE_COST_NUMER);
    this.update_cost_denom = x(BASICLU_UPDATE_COST_DENOM);
    this.time_factorize = x(BASICLU_TIME_FACTORIZE);
    this.time_solve = x(BASICLU_TIME_SOLVE);
    this.time_update = x(BASICLU_TIME_UPDATE);
    this.time_factorize_total = x(BASICLU_TIME_FACTORIZE_TOTAL);
    this.time_solve_total = x(BASICLU_TIME_SOLVE_TOTAL);
    this.time_update_total = x(BASICLU_TIME_UPDATE_TOTAL);
    this.Lflops = x(BASICLU_LFLOPS);
    this.Uflops = x(BASICLU_UFLOPS);
    this.Rflops = x(BASICLU_RFLOPS);
    this.condestL = x(BASICLU_CONDEST_L);
    this.condestU = x(BASICLU_CONDEST_U);
    this.normL = x(BASICLU_NORM_L);
    this.normU = x(BASICLU_NORM_U);
    this.normestLinv = x(BASICLU_NORMEST_LINV);
    this.normestUinv = x(BASICLU_NORMEST_UINV);
    this.onenorm = x(BASICLU_MATRIX_ONENORM);
    this.infnorm = x(BASICLU_MATRIX_INFNORM);
    this.residual_test = x(BASICLU_RESIDUAL_TEST);

    this.matrix_nz = xi(BASICLU_MATRIX_NZ);
    this.rank = xi(BASICLU_RANK);
    this.bump_size = xi(BASICLU_BUMP_SIZE);
    this.bump_nz = xi(BASICLU_BUMP_NZ);
    this.nsearch_pivot = xi(BASICLU_NSEARCH_PIVOT);
    this.nexpand = xi(BASICLU_NEXPAND);
    this.ngarbage = xi(BASICLU_NGARBAGE);
    this.factor_flops = xi(BASICLU_FACTOR_FLOPS);
    this.time_singletons = x(BASICLU_TIME_SINGLETONS);
    this.time_search_pivot = x(BASICLU_TIME_SEARCH_PIVOT);
    this.time_elim_pivot = x(BASICLU_TIME_ELIM_PIVOT);

    this.pivot_error = x(BASICLU_PIVOT_ERROR);

    // private
    this.task = xi(BASICLU_TASK);
    this.pivot_row = xi(BASICLU_PIVOT_ROW);
    this.pivot_col = xi(BASICLU_PIVOT_COL);
    this.ftran_for_update = xi(BASICLU_FTCOLUMN_IN);
    this.btran_for_update = xi(BASICLU_FTCOLUMN_OUT);
    this.marker = xi(BASICLU_MARKER);
    this.pivotlen = xi(BASICLU_PIVOTLEN);
    this.rankdef = xi(BASICLU_RANKDEF);
    this.min_colnz = xi(BASICLU_MIN_COLNZ);
    this.min_rownz = xi(BASICLU_MIN_ROWNZ);

    // aliases to user arrays
    this.Lindex = Li;
    this.Lvalue = Lx;
    this.Uindex = Ui;
    this.Uvalue = Ux;
    this.Windex = Wi;
    this.Wvalue = Wx;

    // partition istore for factorize
    let mut iptr = istore.add(1);
    this.colcount_flink = iptr;
    iptr = iptr.add(2 * m + 2);
    this.colcount_blink = iptr;
    iptr = iptr.add(2 * m + 2);
    this.rowcount_flink = iptr;
    iptr = iptr.add(2 * m + 2);
    this.rowcount_blink = iptr;
    iptr = iptr.add(2 * m + 2);
    this.Wbegin = iptr;
    iptr = iptr.add(2 * m + 1);
    this.Wend = iptr;
    iptr = iptr.add(2 * m + 1);
    this.Wflink = iptr;
    iptr = iptr.add(2 * m + 1);
    this.Wblink = iptr;
    iptr = iptr.add(2 * m + 1);
    this.pinv = iptr;
    iptr = iptr.add(m);
    this.qinv = iptr;
    iptr = iptr.add(m);
    this.Lbegin_p = iptr;
    iptr = iptr.add(m + 1);
    this.Ubegin = iptr;
    iptr = iptr.add(m + 1);
    this.iwork0 = iptr;
    let _ = iptr.add(m);

    // share istore memory for solve/update
    this.pivotcol = this.colcount_flink;
    this.pivotrow = this.colcount_blink;
    this.Rbegin = this.rowcount_flink;
    this.eta_row = this.rowcount_flink.add(m + 1);
    this.iwork1 = this.rowcount_blink;
    this.Lbegin = this.Wbegin.add(m + 1);
    this.Ltbegin = this.Wend.add(m + 1);
    this.Ltbegin_p = this.Wflink.add(m + 1);
    this.p = this.Wblink.add(m + 1);
    this.pmap = this.pinv;
    this.qmap = this.qinv;
    this.marked = this.iwork0;

    // partition xstore for factorize and update
    let mut xptr = xstore.add(512);
    this.work0 = xptr;
    xptr = xptr.add(m);
    this.work1 = xptr;
    xptr = xptr.add(m);
    this.col_pivot = xptr;
    xptr = xptr.add(m);
    this.row_pivot = xptr;
    let _ = xptr.add(m);

    // Reset marked if increasing marker by four causes overflow.
    if this.marker > LU_INT_MAX - 4 {
        this.marked.fill(0, m);
        this.marker = 0;
    }

    // One past the final position in Wend must hold the file size.
    // The file has 2*m lines while factorizing and m lines otherwise.
    if this.nupdate >= 0 {
        this.Wend[m] = this.Wmem;
    } else {
        this.Wend[2 * m] = this.Wmem;
    }

    BASICLU_OK
}

/// Copy scalar entries (except for user parameters) from `this` to istore,
/// xstore. Store status code. Return `status`.
pub fn lu_save(this: &lu, _istore: P<lu_int>, mut xstore: P<f64>, status: lu_int) -> lu_int {
    // user readable
    xstore[BASICLU_STATUS] = status as f64;
    xstore[BASICLU_ADD_MEMORYL] = this.addmemL as f64;
    xstore[BASICLU_ADD_MEMORYU] = this.addmemU as f64;
    xstore[BASICLU_ADD_MEMORYW] = this.addmemW as f64;

    xstore[BASICLU_NUPDATE] = this.nupdate as f64;
    xstore[BASICLU_NFORREST] = this.nforrest as f64;
    xstore[BASICLU_NFACTORIZE] = this.nfactorize as f64;
    xstore[BASICLU_NUPDATE_TOTAL] = this.nupdate_total as f64;
    xstore[BASICLU_NFORREST_TOTAL] = this.nforrest_total as f64;
    xstore[BASICLU_NSYMPERM_TOTAL] = this.nsymperm_total as f64;
    xstore[BASICLU_LNZ] = this.Lnz as f64;
    xstore[BASICLU_UNZ] = this.Unz as f64;
    xstore[BASICLU_RNZ] = this.Rnz as f64;
    xstore[BASICLU_MIN_PIVOT] = this.min_pivot;
    xstore[BASICLU_MAX_PIVOT] = this.max_pivot;
    xstore[BASICLU_MAX_ETA] = this.max_eta;
    xstore[BASICLU_UPDATE_COST_NUMER] = this.update_cost_numer;
    xstore[BASICLU_UPDATE_COST_DENOM] = this.update_cost_denom;
    xstore[BASICLU_UPDATE_COST] = this.update_cost_numer / this.update_cost_denom;
    xstore[BASICLU_TIME_FACTORIZE] = this.time_factorize;
    xstore[BASICLU_TIME_SOLVE] = this.time_solve;
    xstore[BASICLU_TIME_UPDATE] = this.time_update;
    xstore[BASICLU_TIME_FACTORIZE_TOTAL] = this.time_factorize_total;
    xstore[BASICLU_TIME_SOLVE_TOTAL] = this.time_solve_total;
    xstore[BASICLU_TIME_UPDATE_TOTAL] = this.time_update_total;
    xstore[BASICLU_LFLOPS] = this.Lflops;
    xstore[BASICLU_UFLOPS] = this.Uflops;
    xstore[BASICLU_RFLOPS] = this.Rflops;
    xstore[BASICLU_CONDEST_L] = this.condestL;
    xstore[BASICLU_CONDEST_U] = this.condestU;
    xstore[BASICLU_NORM_L] = this.normL;
    xstore[BASICLU_NORM_U] = this.normU;
    xstore[BASICLU_NORMEST_LINV] = this.normestLinv;
    xstore[BASICLU_NORMEST_UINV] = this.normestUinv;
    xstore[BASICLU_MATRIX_ONENORM] = this.onenorm;
    xstore[BASICLU_MATRIX_INFNORM] = this.infnorm;
    xstore[BASICLU_RESIDUAL_TEST] = this.residual_test;

    xstore[BASICLU_MATRIX_NZ] = this.matrix_nz as f64;
    xstore[BASICLU_RANK] = this.rank as f64;
    xstore[BASICLU_BUMP_SIZE] = this.bump_size as f64;
    xstore[BASICLU_BUMP_NZ] = this.bump_nz as f64;
    xstore[BASICLU_NSEARCH_PIVOT] = this.nsearch_pivot as f64;
    xstore[BASICLU_NEXPAND] = this.nexpand as f64;
    xstore[BASICLU_NGARBAGE] = this.ngarbage as f64;
    xstore[BASICLU_FACTOR_FLOPS] = this.factor_flops as f64;
    xstore[BASICLU_TIME_SINGLETONS] = this.time_singletons;
    xstore[BASICLU_TIME_SEARCH_PIVOT] = this.time_search_pivot;
    xstore[BASICLU_TIME_ELIM_PIVOT] = this.time_elim_pivot;

    xstore[BASICLU_PIVOT_ERROR] = this.pivot_error;

    // private
    xstore[BASICLU_TASK] = this.task as f64;
    xstore[BASICLU_PIVOT_ROW] = this.pivot_row as f64;
    xstore[BASICLU_PIVOT_COL] = this.pivot_col as f64;
    xstore[BASICLU_FTCOLUMN_IN] = this.ftran_for_update as f64;
    xstore[BASICLU_FTCOLUMN_OUT] = this.btran_for_update as f64;
    xstore[BASICLU_MARKER] = this.marker as f64;
    xstore[BASICLU_PIVOTLEN] = this.pivotlen as f64;
    xstore[BASICLU_RANKDEF] = this.rankdef as f64;
    xstore[BASICLU_MIN_COLNZ] = this.min_colnz as f64;
    xstore[BASICLU_MIN_ROWNZ] = this.min_rownz as f64;

    status
}

/// Reset `this` for a new factorization. Invalidate current factorization.
pub fn lu_reset(this: &mut lu) {
    // user readable
    this.nupdate = -1; // invalidate factorization
    this.nforrest = 0;
    this.Lnz = 0;
    this.Unz = 0;
    this.Rnz = 0;
    this.min_pivot = 0.0;
    this.max_pivot = 0.0;
    this.max_eta = 0.0;
    this.update_cost_numer = 0.0;
    this.update_cost_denom = 1.0;
    this.time_factorize = 0.0;
    this.time_solve = 0.0;
    this.time_update = 0.0;
    this.Lflops = 0.0;
    this.Uflops = 0.0;
    this.Rflops = 0.0;
    this.condestL = 0.0;
    this.condestU = 0.0;
    this.normL = 0.0;
    this.normU = 0.0;
    this.normestLinv = 0.0;
    this.normestUinv = 0.0;
    this.onenorm = 0.0;
    this.infnorm = 0.0;
    this.residual_test = 0.0;

    this.matrix_nz = 0;
    this.rank = 0;
    this.bump_size = 0;
    this.bump_nz = 0;
    this.nsearch_pivot = 0;
    this.nexpand = 0;
    this.ngarbage = 0;
    this.factor_flops = 0;
    this.time_singletons = 0.0;
    this.time_search_pivot = 0.0;
    this.time_elim_pivot = 0.0;

    this.pivot_error = 0.0;

    // private
    this.task = NO_TASK;
    this.pivot_row = -1;
    this.pivot_col = -1;
    this.ftran_for_update = -1;
    this.btran_for_update = -1;
    this.marker = 0;
    this.pivotlen = 0;
    this.rankdef = 0;
    this.min_colnz = 1;
    this.min_rownz = 1;

    // One past the final position in Wend must hold the file size.
    // The file has 2*m lines during factorization.
    let m = this.m;
    this.Wend[2 * m] = this.Wmem;

    // iwork0 must be zeroed for a new factorization. The C zeroes
    // m*sizeof(lu_int) bytes of work0 (a bug upstream): with 32-bit lu_int that
    // is the first m/2 doubles and, for odd m, the low half of the next one
    // (little-endian). The port clears the same bytes.
    this.iwork0.fill(0, m);
    let n_work0 = m / 2;
    this.work0.fill(0.0, n_work0);
    if m % 2 != 0 {
        let bits = this.work0[n_work0].to_bits() & 0xffff_ffff_0000_0000;
        this.work0[n_work0] = f64::from_bits(bits);
    }
}

pub fn luTime() -> f64 {
    basiclu_wallclock()
}
