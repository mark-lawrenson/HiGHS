//! Port of `extern/metis/libmetis/compress.c`: graph compression and pruning.
use crate::ext::metis::libmetis::defs::COMPRESSION_FRACTION;
use crate::ext::metis::libmetis::gklib_defs::ikv_t;
use crate::ext::metis::libmetis::graph::{CreateGraph, SetupGraph_label, SetupGraph_tvwgt};
use crate::ext::metis::libmetis::sort::ikvsorti;
use crate::ext::metis::libmetis::struct_::graph_t;
use crate::ext::metis::metis::{idx_t, real_t};

/// This function compresses a graph by merging vertices that have identical
/// adjacency lists. The compression should lead to at least 10% reduction.
/// Returns the compressed graph, or None if there was no compression.
pub fn CompressGraph(
    nvtxs: idx_t,
    xadj: &[idx_t],
    adjncy: &[idx_t],
    vwgt: Option<&[idx_t]>,
    cptr: &mut [idx_t],
    cind: &mut [idx_t],
) -> Option<graph_t> {
    let n = nvtxs as usize;
    let mut mark = vec![-1 as idx_t; n];
    let mut map = vec![-1 as idx_t; n];
    let mut keys = vec![ikv_t::default(); n];

    // Compute a key for each adjacency list
    for i in 0..n {
        let mut k: idx_t = 0;
        for j in xadj[i]..xadj[i + 1] {
            k = k.wrapping_add(adjncy[j as usize]);
        }
        keys[i].key = k.wrapping_add(i as idx_t); // Add the diagonal entry as well
        keys[i].val = i as idx_t;
    }

    ikvsorti(n, &mut keys);

    let mut l: idx_t = 0;
    cptr[0] = 0;
    let mut cnvtxs: idx_t = 0;
    for i in 0..n {
        let ii = keys[i].val as usize;
        if map[ii] == -1 {
            mark[ii] = i as idx_t; // Add the diagonal entry
            for j in xadj[ii]..xadj[ii + 1] {
                mark[adjncy[j as usize] as usize] = i as idx_t;
            }

            map[ii] = cnvtxs;
            cind[l as usize] = ii as idx_t;
            l += 1;

            for j in i + 1..n {
                let iii = keys[j].val as usize;

                if keys[i].key != keys[j].key || xadj[ii + 1] - xadj[ii] != xadj[iii + 1] - xadj[iii] {
                    break; // Break if keys or degrees are different
                }

                if map[iii] == -1 {
                    // Do a comparison if iii has not been mapped
                    let mut jj = xadj[iii];
                    while jj < xadj[iii + 1] {
                        if mark[adjncy[jj as usize] as usize] != i as idx_t {
                            break;
                        }
                        jj += 1;
                    }

                    if jj == xadj[iii + 1] {
                        // Identical adjacency structure
                        map[iii] = cnvtxs;
                        cind[l as usize] = iii as idx_t;
                        l += 1;
                    }
                }
            }

            cnvtxs += 1;
            cptr[cnvtxs as usize] = l;
        }
    }

    if (cnvtxs as f64) < COMPRESSION_FRACTION * nvtxs as f64 {
        // Sufficient compression is possible, so go ahead and create the
        // compressed graph
        let mut graph = CreateGraph();

        let mut cnedges: idx_t = 0;
        for i in 0..cnvtxs as usize {
            let ii = cind[cptr[i] as usize] as usize;
            cnedges += xadj[ii + 1] - xadj[ii];
        }

        // Allocate memory for the compressed graph
        graph.xadj = vec![0; cnvtxs as usize + 1];
        graph.vwgt = vec![0; cnvtxs as usize];
        graph.adjncy = vec![0; cnedges as usize];
        graph.adjwgt = vec![1; cnedges as usize];

        // Now go and compress the graph
        mark.fill(-1);
        l = 0;
        graph.xadj[0] = 0;
        for i in 0..cnvtxs as usize {
            mark[i] = i as idx_t; // Remove any dioganal entries in the compressed graph
            for j in cptr[i]..cptr[i + 1] {
                let ii = cind[j as usize] as usize;

                // accumulate the vertex weights of the constituent vertices
                graph.vwgt[i] += match vwgt {
                    None => 1,
                    Some(v) => v[ii],
                };

                // generate the combined adjacency list
                for jj in xadj[ii]..xadj[ii + 1] {
                    let k = map[adjncy[jj as usize] as usize];
                    if mark[k as usize] != i as idx_t {
                        mark[k as usize] = i as idx_t;
                        graph.adjncy[l as usize] = k;
                        l += 1;
                    }
                }
            }
            graph.xadj[i + 1] = l;
        }

        graph.nvtxs = cnvtxs;
        graph.nedges = l;
        graph.ncon = 1;

        SetupGraph_tvwgt(&mut graph);
        SetupGraph_label(&mut graph);
        Some(graph)
    } else {
        None
    }
}

/// This function prunes all the vertices in a graph with degree greater
/// than factor*average. Returns the pruned graph, or None.
pub fn PruneGraph(
    nvtxs: idx_t,
    xadj: &[idx_t],
    adjncy: &[idx_t],
    vwgt: Option<&[idx_t]>,
    iperm: &mut [idx_t],
    factor: real_t,
) -> Option<graph_t> {
    let n = nvtxs as usize;
    let mut perm = vec![0 as idx_t; n];

    let factor: real_t = factor * xadj[n] as real_t / nvtxs as real_t;

    let (mut pnvtxs, mut pnedges, mut nlarge): (idx_t, idx_t, idx_t) = (0, 0, 0);
    for i in 0..n {
        if (((xadj[i + 1] - xadj[i]) as real_t) < factor) {
            perm[i] = pnvtxs;
            iperm[pnvtxs as usize] = i as idx_t;
            pnvtxs += 1;
            pnedges += xadj[i + 1] - xadj[i];
        } else {
            nlarge += 1;
            perm[i] = nvtxs - nlarge;
            iperm[(nvtxs - nlarge) as usize] = i as idx_t;
        }
    }

    if nlarge > 0 && nlarge < nvtxs {
        // Prunning is possible, so go ahead and create the prunned graph
        let mut graph = CreateGraph();

        graph.xadj = vec![0; pnvtxs as usize + 1];
        graph.vwgt = vec![0; pnvtxs as usize];
        graph.adjncy = vec![0; pnedges as usize];
        graph.adjwgt = vec![1; pnedges as usize];

        graph.xadj[0] = 0;
        pnedges = 0;
        let mut l = 0usize;
        for i in 0..n {
            if (((xadj[i + 1] - xadj[i]) as real_t) < factor) {
                graph.vwgt[l] = match vwgt {
                    None => 1,
                    Some(v) => v[i],
                };

                for j in xadj[i]..xadj[i + 1] {
                    let k = perm[adjncy[j as usize] as usize];
                    if k < pnvtxs {
                        graph.adjncy[pnedges as usize] = k;
                        pnedges += 1;
                    }
                }
                l += 1;
                graph.xadj[l] = pnedges;
            }
        }

        graph.nvtxs = pnvtxs;
        graph.nedges = pnedges;
        graph.ncon = 1;

        SetupGraph_tvwgt(&mut graph);
        SetupGraph_label(&mut graph);
        Some(graph)
    } else {
        None
    }
}
