//! Port of `extern/metis/libmetis/mcutil.c`: the single-constraint routines
//! that nested dissection reaches (METIS here always has ncon == 1).
use crate::ext::metis::libmetis::struct_::graph_t;
use crate::ext::metis::metis::{idx_t, real_t};

/// Computes the maximum load imbalance difference of a partitioning
/// solution over all the constraints, with respect to the allowed maximum
/// unbalance for the respective constraint.
pub fn ComputeLoadImbalanceDiff(graph: &graph_t, nparts: idx_t, pijbm: &[real_t], ubvec: &[real_t]) -> real_t {
    let ncon = graph.ncon as usize;
    let pwgts = &graph.pwgts;
    let mut max: real_t = -1.0;
    for i in 0..ncon {
        for j in 0..nparts as usize {
            let cur = pwgts[j * ncon + i] as real_t * pijbm[j * ncon + i] - ubvec[i];
            if cur > max {
                max = cur;
            }
        }
    }
    max
}
