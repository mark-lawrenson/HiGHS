//! Port of `extern/metis/libmetis/gklib_defs.h`: the key-value and priority
//! queue types METIS instantiates from GKlib's templates.
use crate::ext::metis::metis::{idx_t, real_t};

#[derive(Clone, Copy, Default)]
pub struct ikv_t {
    pub key: idx_t,
    pub val: idx_t,
}

#[derive(Clone, Copy, Default)]
pub struct rkv_t {
    pub key: real_t,
    pub val: idx_t,
}

/// GK_MKPQUEUE_T(rpq_t, rkv_t): a max-priority queue of real keys
pub struct rpq_t {
    pub nnodes: usize,
    pub maxnodes: usize,
    pub heap: Vec<rkv_t>,
    pub locator: Vec<isize>,
}
