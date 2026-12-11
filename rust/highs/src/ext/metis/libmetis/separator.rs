//! Port of `extern/metis/libmetis/separator.c`: separator extraction.
use crate::ext::metis::libmetis::graph::FreeRData;
use crate::ext::metis::libmetis::sfm::{FM_2WayNodeRefine1Sided, FM_2WayNodeRefine2Sided};
use crate::ext::metis::libmetis::srefine::{Allocate2WayNodePartitionMemory, Compute2WayNodePartitionParams};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};

/// This function takes a bisection and constructs a minimum weight vertex
/// separator out of it. It uses the node-based separator refinement for it.
pub fn ConstructSeparator(ctrl: &mut ctrl_t, graph: &mut graph_t) {
    let nvtxs = graph.nvtxs as usize;
    let nbnd = graph.nbnd as usize;

    let mut where_ = graph.where_[..nvtxs].to_vec();

    // Put the nodes in the boundary into the separator
    for i in 0..nbnd {
        let j = graph.bndind[i] as usize;
        if graph.xadj[j + 1] - graph.xadj[j] > 0 {
            // Ignore islands
            where_[j] = 2;
        }
    }

    FreeRData(graph);

    Allocate2WayNodePartitionMemory(graph);
    graph.where_[..nvtxs].copy_from_slice(&where_);

    Compute2WayNodePartitionParams(graph);

    FM_2WayNodeRefine2Sided(ctrl, graph, 1);
    FM_2WayNodeRefine1Sided(ctrl, graph, 4);
}
