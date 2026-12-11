//! Port of `extern/metis/libmetis/struct.h`.
//!
//! Arrays the C allocates with malloc are `Vec`s; an array that is NULL in C is
//! an empty `Vec`. The graph that METIS is given keeps no reference to the
//! caller's arrays (`xadj_orig`, `adjncy_orig`): they are copied, which METIS
//! reads in the same way. The chain of coarser graphs is owned through
//! `coarser`; `finer` is not stored, since every walk up the chain is a
//! recursion down it.
use crate::ext::metis::metis::{Highs_METIS_ShouldStop, idx_t, real_t};
use std::ffi::c_void;

/// The following data structure holds information on degrees for k-way partition
#[derive(Clone, Copy, Default)]
pub struct nrinfo_t {
    pub edegrees: [idx_t; 2],
}

/// This data structure holds a graph
pub struct graph_t {
    pub nvtxs: idx_t,
    pub nedges: idx_t,
    pub ncon: idx_t,
    pub xadj: Vec<idx_t>,
    pub vwgt: Vec<idx_t>,
    pub vsize: Vec<idx_t>,
    pub adjncy: Vec<idx_t>,
    pub adjwgt: Vec<idx_t>,
    pub tvwgt: Vec<idx_t>,
    pub invtvwgt: Vec<real_t>,
    pub cmap: Vec<idx_t>,
    pub label: Vec<idx_t>,
    pub mincut: idx_t,
    pub minvol: idx_t,
    pub where_: Vec<idx_t>,
    pub pwgts: Vec<idx_t>,
    pub nbnd: idx_t,
    pub bndptr: Vec<idx_t>,
    pub bndind: Vec<idx_t>,
    pub id: Vec<idx_t>,
    pub ed: Vec<idx_t>,
    pub nrinfo: Vec<nrinfo_t>,
    pub droppedewgt: idx_t,
    pub coarser: Option<Box<graph_t>>,
}

/// The following structure stores information used by Metis
pub struct ctrl_t {
    pub optype: idx_t,
    pub dbglvl: idx_t,
    pub ctype: idx_t,
    pub iptype: idx_t,
    pub rtype: idx_t,
    pub CoarsenTo: idx_t,
    pub no2hop: idx_t,
    pub nseps: idx_t,
    pub ufactor: idx_t,
    pub compress: idx_t,
    pub ccorder: idx_t,
    pub seed: idx_t,
    pub niter: idx_t,
    pub dropedges: idx_t,
    pub maxvwgt: Vec<idx_t>,
    pub ncon: idx_t,
    pub nparts: idx_t,
    pub pfactor: real_t,
    pub ubfactors: Vec<real_t>,
    pub tpwgts: Vec<real_t>,
    pub pijbm: Vec<real_t>,
    pub cfactor: real_t,
    pub rng_state: u32,
    pub should_stop: Option<Highs_METIS_ShouldStop>,
    pub stop_data: *mut c_void,
    pub stopped: i32,
}
