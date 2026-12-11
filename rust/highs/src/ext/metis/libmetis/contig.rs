//! Port of `extern/metis/libmetis/contig.c`.
use crate::ext::metis::libmetis::struct_::graph_t;
use crate::ext::metis::metis::idx_t;

/// This function returns the number of connected components in cptr,cind
/// that result after removing the vertices that belong to the vertex
/// separator (i.e., graph->where[i] == 2).
pub fn FindSepInducedComponents(graph: &graph_t, cptr: &mut [idx_t], cind: &mut [idx_t]) -> idx_t {
    let n = graph.nvtxs as usize;
    let xadj = &graph.xadj;
    let adjncy = &graph.adjncy;
    let where_ = &graph.where_;

    let mut touched = vec![0 as idx_t; n];

    for i in 0..graph.nbnd as usize {
        touched[graph.bndind[i] as usize] = 1;
    }

    let queue = cind;

    let mut nleft = 0usize;
    for i in 0..n {
        if where_[i] != 2 {
            nleft += 1;
        }
    }

    let mut i = 0usize;
    while i < n {
        if where_[i] != 2 {
            break;
        }
        i += 1;
    }

    touched[i] = 1;
    queue[0] = i as idx_t;
    let mut first = 0usize;
    let mut last = 1usize;

    cptr[0] = 0; // This actually points to queue
    let mut ncmps = 0usize;
    while first != nleft {
        if first == last {
            // Find another starting vertex
            ncmps += 1;
            cptr[ncmps] = first as idx_t;
            let mut i = 0usize;
            while i < n {
                if touched[i] == 0 {
                    break;
                }
                i += 1;
            }
            queue[last] = i as idx_t;
            last += 1;
            touched[i] = 1;
        }

        let i = queue[first] as usize;
        first += 1;
        for j in xadj[i]..xadj[i + 1] {
            let k = adjncy[j as usize] as usize;
            if touched[k] == 0 {
                queue[last] = k as idx_t;
                last += 1;
                touched[k] = 1;
            }
        }
    }
    ncmps += 1;
    cptr[ncmps] = first as idx_t;

    ncmps as idx_t
}
