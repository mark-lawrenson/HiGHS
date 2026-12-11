//! Port of `extern/metis/libmetis/ometis.c`: multilevel nested dissection.
//!
//! A graph is passed by value where the C function takes ownership of it
//! (and frees it), and by reference where the C only works on it.
use crate::ext::metis::gklib::gk_macros::gk_max;
use crate::ext::metis::libmetis::coarsen::{CoarsenGraph, CoarsenGraphNlevels, coarsest_mut};
use crate::ext::metis::libmetis::compress::{CompressGraph, PruneGraph};
use crate::ext::metis::libmetis::contig::FindSepInducedComponents;
use crate::ext::metis::libmetis::defs::{LARGENIPARTS, MMDSWITCH};
use crate::ext::metis::libmetis::gklib::irandArrayPermute;
use crate::ext::metis::libmetis::graph::{FreeRData, SetupGraph, SetupGraph_tvwgt, SetupSplitGraph};
use crate::ext::metis::libmetis::initpart::InitSeparator;
use crate::ext::metis::libmetis::mmd::genmmd;
use crate::ext::metis::libmetis::options::SetupCtrl;
use crate::ext::metis::libmetis::srefine::{Compute2WayNodePartitionParams, Refine2WayNode};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::*;
use std::ffi::c_void;

/// This function is the entry point for the multilevel nested dissection
/// ordering code. At each bisection, a node-separator is computed using
/// a node-based refinement approach. Returns METIS_OK on success,
/// METIS_ERROR_INTERRUPTED if should_stop requested termination (perm and
/// iperm are then undefined).
pub fn Highs_METIS_NodeND(
    nvtxs: &mut idx_t,
    xadj: &[idx_t],
    adjncy: &[idx_t],
    vwgt: Option<&[idx_t]>,
    options: Option<&[idx_t]>,
    perm: &mut [idx_t],
    iperm: &mut [idx_t],
    should_stop: Option<Highs_METIS_ShouldStop>,
    stop_data: *mut c_void,
) -> i32 {
    let nv = *nvtxs;
    let n = nv as usize;
    let mut nnvtxs: idx_t = 0;
    let mut graph: Option<graph_t> = None;

    // set up the run time parameters
    let mut ctrl = match SetupCtrl(METIS_OP_OMETIS, options, 1, 3, None, None) {
        Some(c) => c,
        None => return METIS_ERROR_INPUT,
    };

    ctrl.should_stop = should_stop;
    ctrl.stop_data = stop_data;
    ctrl.stopped = 0;

    // prune the dense columns
    let mut piperm: Vec<idx_t> = Vec::new();
    if ctrl.pfactor > 0.0 {
        piperm = vec![0; n];

        graph = PruneGraph(nv, xadj, adjncy, vwgt, &mut piperm, ctrl.pfactor);
        match &graph {
            None => {
                // if there was no prunning, cleanup the pfactor
                piperm = Vec::new();
                ctrl.pfactor = 0.0;
            }
            Some(g) => {
                nnvtxs = g.nvtxs;
                ctrl.compress = 0; // disable compression if prunning took place
            }
        }
    }

    // compress the graph; note that compression only happens if not prunning
    // has taken place.
    let mut cptr: Vec<idx_t> = Vec::new();
    let mut cind: Vec<idx_t> = Vec::new();
    if ctrl.compress != 0 {
        cptr = vec![0; n + 1];
        cind = vec![0; n];

        graph = CompressGraph(nv, xadj, adjncy, vwgt, &mut cptr, &mut cind);
        match &graph {
            None => {
                // if there was no compression, cleanup the compress flag
                cptr = Vec::new();
                cind = Vec::new();
                ctrl.compress = 0;
            }
            Some(g) => {
                nnvtxs = g.nvtxs;
                ctrl.cfactor = (1.0 * nv as f64 / nnvtxs as f64) as real_t;
                if ctrl.cfactor > 1.5 && ctrl.nseps == 1 {
                    ctrl.nseps = 2;
                }
            }
        }
    }

    // if no prunning and no compression, setup the graph in the normal way.
    if ctrl.pfactor == 0.0 && ctrl.compress == 0 {
        graph = Some(SetupGraph(&ctrl, nv, 1, xadj, adjncy, vwgt));
    }
    let graph = graph.unwrap();

    // do the nested dissection ordering
    let gnvtxs = graph.nvtxs;
    if ctrl.ccorder != 0 {
        MlevelNestedDissectionCC(&mut ctrl, graph, iperm, gnvtxs);
    } else {
        MlevelNestedDissection(&mut ctrl, graph, iperm, gnvtxs);
    }

    // the recursion has freed all the graphs
    if ctrl.stopped != 0 {
        return METIS_ERROR_INTERRUPTED;
    }

    if ctrl.pfactor > 0.0 {
        // Order any prunned vertices
        let nn = nnvtxs as usize;
        perm[..nn].copy_from_slice(&iperm[..nn]); // Use perm as an auxiliary array
        for i in 0..nn {
            iperm[piperm[i] as usize] = perm[i];
        }
        for i in nn..n {
            iperm[piperm[i] as usize] = i as idx_t;
        }
    } else if ctrl.compress != 0 {
        // Uncompress the ordering
        // construct perm from iperm
        let nn = nnvtxs as usize;
        for i in 0..nn {
            perm[iperm[i] as usize] = i as idx_t;
        }
        let mut l: idx_t = 0;
        for ii in 0..nn {
            let i = perm[ii] as usize;
            for j in cptr[i]..cptr[i + 1] {
                iperm[cind[j as usize] as usize] = l;
                l += 1;
            }
        }
    }

    for i in 0..n {
        perm[iperm[i] as usize] = i as idx_t;
    }

    METIS_OK
}

/// Returns nonzero if the ordering should stop. Once the callback has
/// requested termination, the result is remembered in ctrl->stopped.
fn CheckStop(ctrl: &mut ctrl_t) -> i32 {
    if ctrl.stopped == 0 {
        if let Some(f) = ctrl.should_stop {
            if f(ctrl.stop_data) != 0 {
                ctrl.stopped = 1;
            }
        }
    }
    ctrl.stopped
}

/// This is the driver for the recursive tri-section of a graph into the
/// left, separator, and right partitions. The graphs correspond to the
/// left and right parts are further tri-sected in a recursive fashion.
/// The nodes in the separator are ordered at the end of the left & right
/// nodes.
pub fn MlevelNestedDissection(ctrl: &mut ctrl_t, mut graph: graph_t, order: &mut [idx_t], mut lastvtx: idx_t) {
    if CheckStop(ctrl) != 0 {
        return;
    }

    MlevelNodeBisectionMultiple(ctrl, &mut graph);

    // Order the nodes in the separator
    for i in 0..graph.nbnd as usize {
        lastvtx -= 1;
        order[graph.label[graph.bndind[i] as usize] as usize] = lastvtx;
    }

    let (lgraph, rgraph) = SplitGraphOrder(&mut graph);

    // Free the memory of the top level graph
    drop(graph);

    // Recurse on lgraph first, as its lastvtx depends on rgraph->nvtxs, which
    // will not be defined upon return from MlevelNestedDissection.
    let rnvtxs = rgraph.nvtxs;
    if lgraph.nvtxs > MMDSWITCH && lgraph.nedges > 0 {
        MlevelNestedDissection(ctrl, lgraph, order, lastvtx - rnvtxs);
    } else {
        let mut lgraph = lgraph;
        MMDOrder(&mut lgraph, order, lastvtx - rnvtxs);
    }
    if ctrl.stopped != 0 {
        return;
    }
    if rgraph.nvtxs > MMDSWITCH && rgraph.nedges > 0 {
        MlevelNestedDissection(ctrl, rgraph, order, lastvtx);
    } else {
        let mut rgraph = rgraph;
        MMDOrder(&mut rgraph, order, lastvtx);
    }
}

/// This routine is similar to its non 'CC' counterpart. The difference is
/// that after each tri-section, the connected components of the original
/// graph that result after removing the separator vertises are ordered
/// independently.
pub fn MlevelNestedDissectionCC(ctrl: &mut ctrl_t, mut graph: graph_t, order: &mut [idx_t], mut lastvtx: idx_t) {
    if CheckStop(ctrl) != 0 {
        return;
    }

    let nvtxs = graph.nvtxs as usize;

    MlevelNodeBisectionMultiple(ctrl, &mut graph);

    // Order the nodes in the separator
    for i in 0..graph.nbnd as usize {
        lastvtx -= 1;
        order[graph.label[graph.bndind[i] as usize] as usize] = lastvtx;
    }

    let mut cptr = vec![0 as idx_t; nvtxs + 1];
    let mut cind = vec![0 as idx_t; nvtxs];
    let ncmps = FindSepInducedComponents(&graph, &mut cptr, &mut cind);

    let sgraphs = SplitGraphOrderCC(ctrl, &mut graph, ncmps, &cptr, &mut cind);

    // Free the memory of the top level graph
    drop(graph);

    // Go and process the subgraphs
    let mut rnvtxs: idx_t = 0;
    for sgraph in sgraphs {
        // If stopped, free the subgraphs not yet processed
        if ctrl.stopped != 0 {
            continue;
        }

        let snvtxs = sgraph.nvtxs;

        if sgraph.nvtxs > MMDSWITCH && sgraph.nedges > 0 {
            MlevelNestedDissectionCC(ctrl, sgraph, order, lastvtx - rnvtxs);
        } else {
            let mut sgraph = sgraph;
            MMDOrder(&mut sgraph, order, lastvtx - rnvtxs);
        }
        rnvtxs += snvtxs;
    }
}

/// This function performs multilevel node bisection (i.e., tri-section).
/// It performs multiple bisections and selects the best.
pub fn MlevelNodeBisectionMultiple(ctrl: &mut ctrl_t, graph: &mut graph_t) {
    // if the graph is small, just find a single vertex separator
    if ctrl.nseps == 1 || graph.nvtxs < (if ctrl.compress != 0 { 1000 } else { 2000 }) {
        MlevelNodeBisectionL2(ctrl, graph, LARGENIPARTS);
        return;
    }

    let n = graph.nvtxs as usize;
    let mut bestwhere = vec![0 as idx_t; n];

    let mut mincut = graph.tvwgt[0];
    for i in 0..ctrl.nseps {
        MlevelNodeBisectionL2(ctrl, graph, LARGENIPARTS);

        if i == 0 || graph.mincut < mincut {
            mincut = graph.mincut;
            if i < ctrl.nseps - 1 {
                bestwhere.copy_from_slice(&graph.where_[..n]);
            }
        }

        if mincut == 0 {
            break;
        }

        if i < ctrl.nseps - 1 {
            FreeRData(graph);
        }
    }

    if mincut != graph.mincut {
        graph.where_[..n].copy_from_slice(&bestwhere);
        Compute2WayNodePartitionParams(graph);
    }
}

/// This function performs multilevel node bisection (i.e., tri-section).
/// It performs multiple bisections and selects the best.
pub fn MlevelNodeBisectionL2(ctrl: &mut ctrl_t, graph: &mut graph_t, niparts: idx_t) {
    let nruns = 5;

    // if the graph is small, just find a single vertex separator
    if graph.nvtxs < 5000 {
        MlevelNodeBisectionL1(ctrl, graph, niparts);
        return;
    }

    ctrl.CoarsenTo = gk_max(100, graph.nvtxs / 30);

    CoarsenGraphNlevels(ctrl, graph, 4);

    let mut mincut = graph.tvwgt[0];
    {
        let cgraph = coarsest_mut(graph);
        let cn = cgraph.nvtxs as usize;
        let mut bestwhere = vec![0 as idx_t; cn];

        for i in 0..nruns {
            MlevelNodeBisectionL1(ctrl, cgraph, (0.7 * niparts as f64) as idx_t);

            if i == 0 || cgraph.mincut < mincut {
                mincut = cgraph.mincut;
                if i < nruns - 1 {
                    bestwhere.copy_from_slice(&cgraph.where_[..cn]);
                }
            }

            if mincut == 0 {
                break;
            }

            if i < nruns - 1 {
                FreeRData(cgraph);
            }
        }

        if mincut != cgraph.mincut {
            cgraph.where_[..cn].copy_from_slice(&bestwhere);
        }
    }

    Refine2WayNode(ctrl, graph);
}

/// The top-level routine of the actual multilevel node bisection
pub fn MlevelNodeBisectionL1(ctrl: &mut ctrl_t, graph: &mut graph_t, niparts: idx_t) {
    ctrl.CoarsenTo = graph.nvtxs / 8;
    if ctrl.CoarsenTo > 100 {
        ctrl.CoarsenTo = 100;
    } else if ctrl.CoarsenTo < 40 {
        ctrl.CoarsenTo = 40;
    }

    CoarsenGraph(ctrl, graph);

    let coarsen_to = ctrl.CoarsenTo;
    let cgraph = coarsest_mut(graph);
    let niparts = gk_max(1, if cgraph.nvtxs <= coarsen_to { niparts / 2 } else { niparts });
    InitSeparator(ctrl, cgraph, niparts);

    Refine2WayNode(ctrl, graph);
}

/// This function takes a graph and a tri-section (left, right, separator)
/// and splits it into two graphs. It relies on adjwgt being all equal to 1.
pub fn SplitGraphOrder(graph: &mut graph_t) -> (graph_t, graph_t) {
    let nvtxs = graph.nvtxs as usize;

    let mut rename = vec![0 as idx_t; nvtxs];

    let mut snvtxs = [0 as idx_t; 3];
    let mut snedges = [0 as idx_t; 3];
    for i in 0..nvtxs {
        let k = graph.where_[i] as usize;
        rename[i] = snvtxs[k];
        snvtxs[k] += 1;
        snedges[k] += graph.xadj[i + 1] - graph.xadj[i];
    }

    let mut sgraphs = [SetupSplitGraph(graph, snvtxs[0], snedges[0]), SetupSplitGraph(graph, snvtxs[1], snedges[1])];

    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let label = &graph.label;
    let where_ = &graph.where_;
    let bndptr = &mut graph.bndptr;
    let bndind = &graph.bndind;

    // Go and use bndptr to also mark the boundary nodes in the two partitions
    for ii in 0..graph.nbnd as usize {
        let i = bndind[ii] as usize;
        for j in xadj[i]..xadj[i + 1] {
            bndptr[adjncy[j as usize] as usize] = 1;
        }
    }

    let mut snvtxs = [0 as idx_t; 2];
    let mut snedges = [0 as idx_t; 2];
    sgraphs[0].xadj[0] = 0;
    sgraphs[1].xadj[0] = 0;
    for i in 0..nvtxs {
        let mypart = where_[i];
        if mypart == 2 {
            continue;
        }
        let mypart = mypart as usize;
        let sg = &mut sgraphs[mypart];

        let istart = xadj[i];
        let iend = xadj[i + 1];
        if bndptr[i] == -1 {
            // This is an interior vertex
            let s = snedges[mypart] as usize;
            let len = (iend - istart) as usize;
            sg.adjncy[s..s + len].copy_from_slice(&adjncy[istart as usize..iend as usize]);
            snedges[mypart] += iend - istart;
        } else {
            let mut l = snedges[mypart] as usize;
            for j in istart..iend {
                let k = adjncy[j as usize];
                if where_[k as usize] == mypart as idx_t {
                    sg.adjncy[l] = k;
                    l += 1;
                }
            }
            snedges[mypart] = l as idx_t;
        }

        let s = snvtxs[mypart] as usize;
        sg.vwgt[s] = vwgt[i];
        sg.label[s] = label[i];
        snvtxs[mypart] += 1;
        sg.xadj[snvtxs[mypart] as usize] = snedges[mypart];
    }

    for mypart in 0..2 {
        let sg = &mut sgraphs[mypart];
        let iend = snedges[mypart] as usize;
        sg.adjwgt[..iend].fill(1);

        for i in 0..iend {
            sg.adjncy[i] = rename[sg.adjncy[i] as usize];
        }
        sg.nvtxs = snvtxs[mypart];
        sg.nedges = snedges[mypart];
        SetupGraph_tvwgt(sg);
    }

    let [lgraph, rgraph] = sgraphs;
    (lgraph, rgraph)
}

/// This function takes a graph and generates a set of graphs, each of
/// which is a connected component in the original graph.
pub fn SplitGraphOrderCC(
    ctrl: &mut ctrl_t,
    graph: &mut graph_t,
    ncmps: idx_t,
    cptr: &[idx_t],
    cind: &mut [idx_t],
) -> Vec<graph_t> {
    let nvtxs = graph.nvtxs as usize;

    // Go and use bndptr to also mark the boundary nodes in the two partitions
    for ii in 0..graph.nbnd as usize {
        let i = graph.bndind[ii] as usize;
        for j in graph.xadj[i]..graph.xadj[i + 1] {
            let a = graph.adjncy[j as usize] as usize;
            graph.bndptr[a] = 1;
        }
    }

    let mut rename = vec![0 as idx_t; nvtxs];
    let mut sgraphs = Vec::with_capacity(ncmps as usize);

    // Go and split the graph a component at a time
    for iii in 0..ncmps as usize {
        let (c0, c1) = (cptr[iii] as usize, cptr[iii + 1] as usize);
        irandArrayPermute((c1 - c0) as idx_t, &mut cind[c0..c1], (c1 - c0) as idx_t, 0, &mut ctrl.rng_state);
        let mut snvtxs: idx_t = 0;
        let mut snedges: idx_t = 0;
        for j in c0..c1 {
            let i = cind[j] as usize;
            rename[i] = snvtxs;
            snvtxs += 1;
            snedges += graph.xadj[i + 1] - graph.xadj[i];
        }

        let mut sg = SetupSplitGraph(graph, snvtxs, snedges);

        let xadj = &graph.xadj;
        let adjncy = &graph.adjncy;
        snvtxs = 0;
        snedges = 0;
        sg.xadj[0] = 0;
        for ii in c0..c1 {
            let i = cind[ii] as usize;

            let istart = xadj[i];
            let iend = xadj[i + 1];
            if graph.bndptr[i] == -1 {
                // This is an interior vertex
                let s = snedges as usize;
                let len = (iend - istart) as usize;
                sg.adjncy[s..s + len].copy_from_slice(&adjncy[istart as usize..iend as usize]);
                snedges += iend - istart;
            } else {
                let mut l = snedges as usize;
                for j in istart..iend {
                    let k = adjncy[j as usize];
                    if graph.where_[k as usize] != 2 {
                        sg.adjncy[l] = k;
                        l += 1;
                    }
                }
                snedges = l as idx_t;
            }

            sg.vwgt[snvtxs as usize] = graph.vwgt[i];
            sg.label[snvtxs as usize] = graph.label[i];
            snvtxs += 1;
            sg.xadj[snvtxs as usize] = snedges;
        }

        sg.adjwgt[..snedges as usize].fill(1);
        for i in 0..snedges as usize {
            sg.adjncy[i] = rename[sg.adjncy[i] as usize];
        }

        sg.nvtxs = snvtxs;
        sg.nedges = snedges;

        SetupGraph_tvwgt(&mut sg);
        sgraphs.push(sg);
    }

    sgraphs
}

/// This function uses MMD to order the graph. The vertices are numbered
/// from lastvtx downwards.
pub fn MMDOrder(graph: &mut graph_t, order: &mut [idx_t], lastvtx: idx_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let nedges = graph.xadj[n] as usize;

    // Relabel the vertices so that it starts from 1, and shift the arrays so
    // that they are indexed from 1, as genmmd expects.
    let mut xadj1 = vec![0 as idx_t; n + 2];
    for i in 0..=n {
        xadj1[i + 1] = graph.xadj[i] + 1;
    }
    let mut adjncy1 = vec![0 as idx_t; nedges + 1];
    for i in 0..nedges {
        adjncy1[i + 1] = graph.adjncy[i] + 1;
    }

    let len = n + 6;
    let mut perm = vec![0 as idx_t; len];
    let mut iperm = vec![0 as idx_t; len];
    let mut head = vec![0 as idx_t; len];
    let mut qsize = vec![0 as idx_t; len];
    let mut list = vec![0 as idx_t; len];
    let mut marker = vec![0 as idx_t; len];
    let mut nofsub: idx_t = 0;

    genmmd(
        nvtxs, &mut xadj1, &mut adjncy1, &mut iperm, &mut perm, 1, &mut head, &mut qsize, &mut list, &mut marker,
        IDX_MAX, &mut nofsub,
    );

    let firstvtx = lastvtx - nvtxs;
    for i in 0..n {
        order[graph.label[i] as usize] = firstvtx + iperm[i + 1] - 1;
    }
}
