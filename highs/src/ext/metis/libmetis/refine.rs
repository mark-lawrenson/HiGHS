//! Port of `extern/metis/libmetis/refine.c`: the 2-way edge partition memory
//! and parameters.
use crate::ext::metis::libmetis::macros::BNDInsert;
use crate::ext::metis::libmetis::struct_::graph_t;
use crate::ext::metis::metis::idx_t;

/// This function allocates memory for 2-way edge refinement
pub fn Allocate2WayPartitionMemory(graph: &mut graph_t) {
    let nvtxs = graph.nvtxs as usize;
    let ncon = graph.ncon as usize;

    graph.pwgts = vec![0; 2 * ncon];
    graph.where_ = vec![0; nvtxs];
    graph.bndptr = vec![0; nvtxs];
    graph.bndind = vec![0; nvtxs];
    graph.id = vec![0; nvtxs];
    graph.ed = vec![0; nvtxs];
}

/// This function computes the initial id/ed
pub fn Compute2WayPartitionParams(graph: &mut graph_t) {
    let nvtxs = graph.nvtxs as usize;
    assert!(graph.ncon == 1);

    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let adjwgt = &graph.adjwgt;
    let where_ = &graph.where_;
    let id = &mut graph.id;
    let ed = &mut graph.ed;

    let pwgts = &mut graph.pwgts;
    pwgts[..2].fill(0);
    let bndptr = &mut graph.bndptr;
    bndptr[..nvtxs].fill(-1);
    let bndind = &mut graph.bndind;

    // Compute pwgts
    for i in 0..nvtxs {
        pwgts[where_[i] as usize] += vwgt[i];
    }

    // Compute the required info for refinement
    let mut nbnd: idx_t = 0;
    let mut mincut: idx_t = 0;
    for i in 0..nvtxs {
        let istart = xadj[i];
        let iend = xadj[i + 1];

        let me = where_[i];
        let (mut tid, mut ted): (idx_t, idx_t) = (0, 0);

        for j in istart..iend {
            let j = j as usize;
            if me == where_[adjncy[j] as usize] {
                tid += adjwgt[j];
            } else {
                ted += adjwgt[j];
            }
        }
        id[i] = tid;
        ed[i] = ted;

        if ted > 0 || istart == iend {
            BNDInsert(&mut nbnd, bndind, bndptr, i as idx_t);
            mincut += ted;
        }
    }

    graph.mincut = mincut / 2;
    graph.nbnd = nbnd;
}
