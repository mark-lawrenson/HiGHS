//! Port of `extern/metis/libmetis/srefine.c`: separator refinement.
//!
//! The C walks from the coarsest graph up through `finer` pointers. Here the
//! chain hangs from the finest graph through `coarser`, so the walk recurses
//! down to the level just above the coarsest and refines on the way back up,
//! which visits the levels in the same order.
use crate::ext::metis::libmetis::macros::BNDInsert;
use crate::ext::metis::libmetis::sfm::{FM_2WayNodeBalance, FM_2WayNodeRefine1Sided, FM_2WayNodeRefine2Sided};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t, nrinfo_t};
use crate::ext::metis::metis::*;

/// This function is the entry point of the separator refinement. orggraph
/// is refined from the coarsest graph of its chain, which must hold a
/// separator.
pub fn Refine2WayNode(ctrl: &mut ctrl_t, orggraph: &mut graph_t) {
    if orggraph.coarser.is_none() {
        Compute2WayNodePartitionParams(orggraph);
    } else {
        refine_level(ctrl, orggraph);
    }
}

fn refine_level(ctrl: &mut ctrl_t, graph: &mut graph_t) {
    if graph.coarser.as_ref().unwrap().coarser.is_some() {
        refine_level(ctrl, graph.coarser.as_deref_mut().unwrap());
    }
    Project2WayNodePartition(graph);

    FM_2WayNodeBalance(ctrl, graph);

    match ctrl.rtype {
        METIS_RTYPE_SEP2SIDED => FM_2WayNodeRefine2Sided(ctrl, graph, ctrl.niter),
        METIS_RTYPE_SEP1SIDED => FM_2WayNodeRefine1Sided(ctrl, graph, ctrl.niter),
        _ => panic!("Unknown rtype of {}", ctrl.rtype),
    }
}

/// This function allocates memory for 2-way node-based refinement
pub fn Allocate2WayNodePartitionMemory(graph: &mut graph_t) {
    let nvtxs = graph.nvtxs as usize;
    graph.pwgts = vec![0; 3];
    graph.where_ = vec![0; nvtxs];
    graph.bndptr = vec![0; nvtxs];
    graph.bndind = vec![0; nvtxs];
    graph.nrinfo = vec![nrinfo_t::default(); nvtxs];
}

/// This function computes the edegrees[] to the left & right sides
pub fn Compute2WayNodePartitionParams(graph: &mut graph_t) {
    let nvtxs = graph.nvtxs as usize;
    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let where_ = &graph.where_;
    let rinfo = &mut graph.nrinfo;
    let pwgts = &mut graph.pwgts;
    pwgts[..3].fill(0);
    let bndind = &mut graph.bndind;
    let bndptr = &mut graph.bndptr;
    bndptr[..nvtxs].fill(-1);

    // Compute now the separator external degrees
    let mut nbnd: idx_t = 0;
    for i in 0..nvtxs {
        let me = where_[i];
        pwgts[me as usize] += vwgt[i];

        if me == 2 {
            // If it is on the separator do some computations
            BNDInsert(&mut nbnd, bndind, bndptr, i as idx_t);

            let edegrees = &mut rinfo[i].edegrees;
            edegrees[0] = 0;
            edegrees[1] = 0;

            for j in xadj[i]..xadj[i + 1] {
                let a = adjncy[j as usize] as usize;
                let other = where_[a];
                if other != 2 {
                    edegrees[other as usize] += vwgt[a];
                }
            }
        }
    }

    graph.mincut = pwgts[2];
    graph.nbnd = nbnd;
}

/// This function projects the node-based bisection
pub fn Project2WayNodePartition(graph: &mut graph_t) {
    let cgraph = graph.coarser.take().unwrap();
    let cwhere = &cgraph.where_;

    let nvtxs = graph.nvtxs as usize;

    Allocate2WayNodePartitionMemory(graph);
    let cmap = &graph.cmap;
    let where_ = &mut graph.where_;

    // Project the partition
    for i in 0..nvtxs {
        where_[i] = cwhere[cmap[i] as usize];
    }

    // FreeGraph(&graph->coarser)
    drop(cgraph);

    Compute2WayNodePartitionParams(graph);
}
