//! Port of `extern/metis/libmetis/coarsen.c`: computing matchings during graph
//! coarsening. METIS here always has ncon == 1, so the multi-constraint
//! branches are not ported.
use crate::ext::metis::gklib::gk_macros::{MAKECSR, SHIFTCSR, gk_max, gk_min};
use crate::ext::metis::libmetis::bucketsort::BucketSortKeysInc;
use crate::ext::metis::libmetis::defs::{COARSEN_FRACTION, HTLENGTH, UNMATCHED};
use crate::ext::metis::libmetis::gklib::{irandArrayPermute, irandInRange, isum};
use crate::ext::metis::libmetis::gklib_defs::ikv_t;
use crate::ext::metis::libmetis::graph::CreateGraph;
use crate::ext::metis::libmetis::sort::{ikvsorti, isortd};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::*;

/// The fraction of unmatched vertices that triggers 2-hop
const UNMATCHEDFOR2HOP: f64 = 0.10;

fn eqewgts_of(graph: &graph_t) -> bool {
    for i in 1..graph.nedges as usize {
        if graph.adjwgt[0] != graph.adjwgt[i] {
            return false;
        }
    }
    true
}

fn set_maxvwgt(ctrl: &mut ctrl_t, graph: &graph_t) {
    for i in 0..graph.ncon as usize {
        ctrl.maxvwgt[i] = (1.5 * graph.tvwgt[i] as f64 / ctrl.CoarsenTo as f64) as idx_t;
    }
}

fn match_level(ctrl: &mut ctrl_t, graph: &mut graph_t, eqewgts: bool) {
    // allocate memory for cmap, if it has not already been done due to
    // multiple cuts
    if graph.cmap.is_empty() {
        graph.cmap = vec![0; graph.nvtxs as usize];
    }

    // determine which matching scheme you will use
    match ctrl.ctype {
        METIS_CTYPE_RM => {
            Match_RM(ctrl, graph);
        }
        METIS_CTYPE_SHEM => {
            if eqewgts || graph.nedges == 0 {
                Match_RM(ctrl, graph);
            } else {
                Match_SHEM(ctrl, graph);
            }
        }
        _ => panic!("Unknown ctype: {}", ctrl.ctype),
    }
}

/// The coarsest graph of the chain under graph.
pub fn coarsest_mut(graph: &mut graph_t) -> &mut graph_t {
    if graph.coarser.is_some() { coarsest_mut(graph.coarser.as_deref_mut().unwrap()) } else { graph }
}

/// This function takes a graph and creates a sequence of coarser graphs.
/// It implements the coarsening phase of the multilevel paradigm. The chain
/// hangs from graph.coarser; `coarsest_mut` finds the graph C returns.
pub fn CoarsenGraph(ctrl: &mut ctrl_t, graph: &mut graph_t) {
    // determine if the weights on the edges are all the same
    let mut eqewgts = eqewgts_of(graph);

    // set the maximum allowed coarsest vertex weight
    set_maxvwgt(ctrl, graph);

    let mut graph: &mut graph_t = graph;
    loop {
        match_level(ctrl, graph, eqewgts);

        let finer_nvtxs = graph.nvtxs;
        graph = graph.coarser.as_deref_mut().unwrap();
        eqewgts = false;

        if !(graph.nvtxs > ctrl.CoarsenTo
            && (graph.nvtxs as f64) < COARSEN_FRACTION * finer_nvtxs as f64
            && graph.nedges > graph.nvtxs / 2)
        {
            break;
        }
    }
}

/// This function takes a graph and creates a sequence of nlevels coarser
/// graphs, where nlevels is an input parameter.
pub fn CoarsenGraphNlevels(ctrl: &mut ctrl_t, graph: &mut graph_t, nlevels: idx_t) {
    // determine if the weights on the edges are all the same
    let mut eqewgts = eqewgts_of(graph);

    // set the maximum allowed coarsest vertex weight
    set_maxvwgt(ctrl, graph);

    let mut graph: &mut graph_t = graph;
    for _level in 0..nlevels {
        match_level(ctrl, graph, eqewgts);

        let finer_nvtxs = graph.nvtxs;
        graph = graph.coarser.as_deref_mut().unwrap();
        eqewgts = false;

        if graph.nvtxs < ctrl.CoarsenTo
            || graph.nvtxs as f64 > COARSEN_FRACTION * finer_nvtxs as f64
            || graph.nedges < graph.nvtxs / 2
        {
            break;
        }
    }
}

/// The traversal order shared by Match_RM and Match_SHEM: a "random" order
/// that is biased towards low-degree vertices.
fn matching_order(ctrl: &mut ctrl_t, graph: &graph_t, perm: &mut [idx_t]) {
    let nvtxs = graph.nvtxs;
    let xadj = &graph.xadj;
    let mut tperm = vec![0 as idx_t; nvtxs as usize];
    let mut degrees = vec![0 as idx_t; nvtxs as usize];

    irandArrayPermute(nvtxs, &mut tperm, nvtxs / 8, 1, &mut ctrl.rng_state);

    let avgdegree = (4.0 * (xadj[nvtxs as usize] / nvtxs) as f64) as idx_t;
    for i in 0..nvtxs as usize {
        let bnum = ((1 + xadj[i + 1] - xadj[i]) as f64).sqrt() as idx_t;
        degrees[i] = if bnum > avgdegree { avgdegree } else { bnum };
    }
    BucketSortKeysInc(nvtxs, avgdegree, &degrees, &tperm, perm);
}

/// Matches the final unmatched vertices with themselves, reorders the
/// vertices of the coarse graph for memory-friendly contraction, and creates it.
fn finish_matching(ctrl: &mut ctrl_t, graph: &mut graph_t, match_: &mut [idx_t]) -> idx_t {
    let nvtxs = graph.nvtxs as usize;
    let cmap = &mut graph.cmap;
    let mut cnvtxs: idx_t = 0;
    for i in 0..nvtxs {
        if match_[i] == UNMATCHED {
            match_[i] = i as idx_t;
            cmap[i] = cnvtxs;
            cnvtxs += 1;
        } else if i as idx_t <= match_[i] {
            cmap[i] = cnvtxs;
            cmap[match_[i] as usize] = cnvtxs;
            cnvtxs += 1;
        }
    }

    CreateCoarseGraph(ctrl, graph, cnvtxs, match_);
    cnvtxs
}

/// This function finds a matching by randomly selecting one of the
/// unmatched adjacent vertices.
pub fn Match_RM(ctrl: &mut ctrl_t, graph: &mut graph_t) -> idx_t {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let mut match_ = vec![UNMATCHED; n];
    let mut perm = vec![0 as idx_t; n];
    let mut nunmatched: usize = 0;

    matching_order(ctrl, graph, &mut perm);

    let mut cnvtxs: idx_t = 0;
    {
        let xadj = &graph.xadj;
        let vwgt = &graph.vwgt;
        let adjncy = &graph.adjncy;
        let cmap = &mut graph.cmap;
        let maxvwgt = &ctrl.maxvwgt;

        // Traverse the vertices and compute the matching
        let mut last_unmatched: idx_t = 0;
        for pi in 0..nvtxs {
            let i = perm[pi as usize] as usize;

            if match_[i] == UNMATCHED {
                // Unmatched
                let mut maxidx = i as idx_t;

                if vwgt[i] < maxvwgt[0] {
                    // Deal with island vertices. Find a non-island and match it with.
                    // The matching ignores ctrl->maxvwgt requirements
                    if xadj[i] == xadj[i + 1] {
                        last_unmatched = gk_max(pi, last_unmatched) + 1;
                        while last_unmatched < nvtxs {
                            let j = perm[last_unmatched as usize];
                            if match_[j as usize] == UNMATCHED {
                                maxidx = j;
                                break;
                            }
                            last_unmatched += 1;
                        }
                    } else {
                        // Find a random matching, subject to maxvwgt constraints
                        for j in xadj[i]..xadj[i + 1] {
                            let k = adjncy[j as usize];
                            if match_[k as usize] == UNMATCHED && vwgt[i] + vwgt[k as usize] <= maxvwgt[0] {
                                maxidx = k;
                                break;
                            }
                        }

                        // If it did not match, record for a 2-hop matching.
                        if maxidx == i as idx_t && 2 * vwgt[i] < maxvwgt[0] {
                            nunmatched += 1;
                            maxidx = UNMATCHED;
                        }
                    }
                }

                if maxidx != UNMATCHED {
                    cmap[i] = cnvtxs;
                    cmap[maxidx as usize] = cnvtxs;
                    cnvtxs += 1;
                    match_[i] = maxidx;
                    match_[maxidx as usize] = i as idx_t;
                }
            }
        }
    }

    // see if a 2-hop matching is required/allowed
    if ctrl.no2hop == 0 && nunmatched as f64 > UNMATCHEDFOR2HOP * nvtxs as f64 {
        Match_2Hop(ctrl, graph, &perm, &mut match_, cnvtxs, nunmatched);
    }

    finish_matching(ctrl, graph, &mut match_)
}

/// This function finds a matching using the HEM heuristic. The vertices
/// are visited based on increasing degree to ensure that all vertices are
/// given a chance to match with something.
pub fn Match_SHEM(ctrl: &mut ctrl_t, graph: &mut graph_t) -> idx_t {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let mut match_ = vec![UNMATCHED; n];
    let mut perm = vec![0 as idx_t; n];
    let mut nunmatched: usize = 0;

    matching_order(ctrl, graph, &mut perm);

    let mut cnvtxs: idx_t = 0;
    {
        let xadj = &graph.xadj;
        let vwgt = &graph.vwgt;
        let adjncy = &graph.adjncy;
        let adjwgt = &graph.adjwgt;
        let cmap = &mut graph.cmap;
        let maxvwgt = &ctrl.maxvwgt;

        // Traverse the vertices and compute the matching
        let mut last_unmatched: idx_t = 0;
        for pi in 0..nvtxs {
            let i = perm[pi as usize] as usize;

            if match_[i] == UNMATCHED {
                // Unmatched
                let mut maxidx = i as idx_t;
                let mut maxwgt: idx_t = -1;

                if vwgt[i] < maxvwgt[0] {
                    // Deal with island vertices. Find a non-island and match it with.
                    // The matching ignores ctrl->maxvwgt requirements
                    if xadj[i] == xadj[i + 1] {
                        last_unmatched = gk_max(pi, last_unmatched) + 1;
                        while last_unmatched < nvtxs {
                            let j = perm[last_unmatched as usize];
                            if match_[j as usize] == UNMATCHED {
                                maxidx = j;
                                break;
                            }
                            last_unmatched += 1;
                        }
                    } else {
                        // Find a heavy-edge matching, subject to maxvwgt constraints
                        for j in xadj[i]..xadj[i + 1] {
                            let k = adjncy[j as usize];
                            if match_[k as usize] == UNMATCHED
                                && maxwgt < adjwgt[j as usize]
                                && vwgt[i] + vwgt[k as usize] <= maxvwgt[0]
                            {
                                maxidx = k;
                                maxwgt = adjwgt[j as usize];
                            }
                        }

                        // If it did not match, record for a 2-hop matching.
                        if maxidx == i as idx_t && 2 * vwgt[i] < maxvwgt[0] {
                            nunmatched += 1;
                            maxidx = UNMATCHED;
                        }
                    }
                }

                if maxidx != UNMATCHED {
                    cmap[i] = cnvtxs;
                    cmap[maxidx as usize] = cnvtxs;
                    cnvtxs += 1;
                    match_[i] = maxidx;
                    match_[maxidx as usize] = i as idx_t;
                }
            }
        }
    }

    // see if a 2-hop matching is required/allowed
    if ctrl.no2hop == 0 && nunmatched as f64 > UNMATCHEDFOR2HOP * nvtxs as f64 {
        Match_2Hop(ctrl, graph, &perm, &mut match_, cnvtxs, nunmatched);
    }

    finish_matching(ctrl, graph, &mut match_)
}

/// This function matches the unmatched vertices using a 2-hop matching
/// that involves vertices that are two hops away from each other.
pub fn Match_2Hop(
    ctrl: &mut ctrl_t,
    graph: &mut graph_t,
    perm: &[idx_t],
    match_: &mut [idx_t],
    mut cnvtxs: idx_t,
    mut nunmatched: usize,
) -> idx_t {
    cnvtxs = Match_2HopAny(graph, perm, match_, cnvtxs, &mut nunmatched, 2);
    cnvtxs = Match_2HopAll(graph, perm, match_, cnvtxs, &mut nunmatched, 64);

    if nunmatched as f64 > 1.5 * UNMATCHEDFOR2HOP * graph.nvtxs as f64 {
        cnvtxs = Match_2HopAny(graph, perm, match_, cnvtxs, &mut nunmatched, 3);
    }

    if nunmatched as f64 > 2.0 * UNMATCHEDFOR2HOP * graph.nvtxs as f64 {
        let nv = graph.nvtxs as usize;
        cnvtxs = Match_2HopAny(graph, perm, match_, cnvtxs, &mut nunmatched, nv);
    }

    cnvtxs
}

/// This function matches the unmatched vertices whose degree is less than
/// maxdegree using a 2-hop matching that involves vertices that are two
/// hops away from each other.
/// The requirement of the 2-hop matching is a simple non-empty overlap
/// between the adjacency lists of the vertices.
pub fn Match_2HopAny(
    graph: &mut graph_t,
    perm: &[idx_t],
    match_: &mut [idx_t],
    mut cnvtxs: idx_t,
    r_nunmatched: &mut usize,
    maxdegree: usize,
) -> idx_t {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let adjncy = &graph.adjncy;
    let cmap = &mut graph.cmap;

    let mut nunmatched = *r_nunmatched;

    // create the inverted index
    let mut colptr = vec![0 as idx_t; n + 1];
    for i in 0..n {
        if match_[i] == UNMATCHED && ((xadj[i + 1] - xadj[i]) as usize) < maxdegree {
            for j in xadj[i]..xadj[i + 1] {
                colptr[adjncy[j as usize] as usize] += 1;
            }
        }
    }
    MAKECSR(nvtxs, &mut colptr);

    let mut rowind = vec![0 as idx_t; colptr[n] as usize];
    for pi in 0..n {
        let i = perm[pi] as usize;
        if match_[i] == UNMATCHED && ((xadj[i + 1] - xadj[i]) as usize) < maxdegree {
            for j in xadj[i]..xadj[i + 1] {
                let c = adjncy[j as usize] as usize;
                rowind[colptr[c] as usize] = i as idx_t;
                colptr[c] += 1;
            }
        }
    }
    SHIFTCSR(nvtxs, &mut colptr);

    // compute matchings by going down the inverted index
    for pi in 0..n {
        let i = perm[pi] as usize;
        if colptr[i + 1] - colptr[i] < 2 {
            continue;
        }

        let mut jj = colptr[i + 1];
        let mut j = colptr[i];
        while j < jj {
            if match_[rowind[j as usize] as usize] == UNMATCHED {
                jj -= 1;
                while jj > j {
                    if match_[rowind[jj as usize] as usize] == UNMATCHED {
                        let (a, b) = (rowind[j as usize] as usize, rowind[jj as usize] as usize);
                        cmap[a] = cnvtxs;
                        cmap[b] = cnvtxs;
                        cnvtxs += 1;
                        match_[a] = b as idx_t;
                        match_[b] = a as idx_t;
                        nunmatched = nunmatched.wrapping_sub(2);
                        break;
                    }
                    jj -= 1;
                }
            }
            j += 1;
        }
    }

    *r_nunmatched = nunmatched;
    cnvtxs
}

/// This function matches the unmatched vertices whose degree is less than
/// maxdegree using a 2-hop matching that involves vertices that are two
/// hops away from each other.
/// The requirement of the 2-hop matching is that of identical adjacency lists.
pub fn Match_2HopAll(
    graph: &mut graph_t,
    perm: &[idx_t],
    match_: &mut [idx_t],
    mut cnvtxs: idx_t,
    r_nunmatched: &mut usize,
    maxdegree: usize,
) -> idx_t {
    let nvtxs = graph.nvtxs;
    if nvtxs < 0 {
        return cnvtxs;
    }
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let adjncy = &graph.adjncy;
    let cmap = &mut graph.cmap;

    let mut nunmatched = *r_nunmatched;
    let mask = (IDX_MAX as usize / maxdegree) as idx_t;

    // collapse vertices with identical adjacency lists
    let mut keys: Vec<ikv_t> = Vec::with_capacity(nunmatched);
    for pi in 0..n {
        let i = perm[pi] as usize;
        let idegree = xadj[i + 1] - xadj[i];
        if match_[i] == UNMATCHED && idegree > 1 && (idegree as usize) < maxdegree {
            let mut k: idx_t = 0;
            for j in xadj[i]..xadj[i + 1] {
                k = k.wrapping_add(adjncy[j as usize] % mask);
            }
            let key = ((k % mask) as i64 as u64).wrapping_mul(maxdegree as u64).wrapping_add(idegree as i64 as u64);
            keys.push(ikv_t { key: key as idx_t, val: i as idx_t });
        }
    }
    let ncand = keys.len();
    ikvsorti(ncand, &mut keys);

    let mut mark = vec![0 as idx_t; n];
    for pi in 0..ncand {
        let i = keys[pi].val as usize;
        if match_[i] != UNMATCHED {
            continue;
        }

        for j in xadj[i]..xadj[i + 1] {
            mark[adjncy[j as usize] as usize] = i as idx_t;
        }

        for pk in pi + 1..ncand {
            let k = keys[pk].val as usize;
            if match_[k] != UNMATCHED {
                continue;
            }

            if keys[pi].key != keys[pk].key {
                break;
            }
            if xadj[i + 1] - xadj[i] != xadj[k + 1] - xadj[k] {
                break;
            }

            let mut jj = xadj[k];
            while jj < xadj[k + 1] {
                if mark[adjncy[jj as usize] as usize] != i as idx_t {
                    break;
                }
                jj += 1;
            }
            if jj == xadj[k + 1] {
                cmap[i] = cnvtxs;
                cmap[k] = cnvtxs;
                cnvtxs += 1;
                match_[i] = k as idx_t;
                match_[k] = i as idx_t;
                nunmatched = nunmatched.wrapping_sub(2);
                break;
            }
        }
    }

    *r_nunmatched = nunmatched;
    cnvtxs
}

/// This function creates the coarser graph. Depending on the size of the
/// candidate adjacency lists it either uses a hash table or an array
/// to do duplicate detection.
pub fn CreateCoarseGraph(ctrl: &mut ctrl_t, graph: &mut graph_t, cnvtxs: idx_t, match_: &[idx_t]) {
    let dovsize = false;
    let dropedges = ctrl.dropedges != 0;
    let mask = HTLENGTH;

    let nvtxs = graph.nvtxs;
    let ncon = graph.ncon;
    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let adjwgt = &graph.adjwgt;
    let cmap = &graph.cmap;

    // Setup structures for dropedges
    let mut keys: Vec<idx_t> = Vec::new();
    let mut noise: Vec<idx_t> = Vec::new();
    let mut medianewgts: Vec<idx_t> = Vec::new();
    if dropedges {
        let mut nkeys: idx_t = 0;
        for v in 0..nvtxs as usize {
            nkeys = gk_max(nkeys, xadj[v + 1] - xadj[v]);
        }
        nkeys = 2 * nkeys + 1;

        keys = vec![0; nkeys as usize];
        noise = vec![0; cnvtxs as usize];
        medianewgts = vec![-1; cnvtxs as usize];

        for v in 0..cnvtxs as usize {
            noise[v] = irandInRange(128, &mut ctrl.rng_state);
        }
    }

    // Initialize the coarser graph
    let mut cgraph = SetupCoarseGraph(graph_shape(graph), cnvtxs, dovsize);
    let cxadj = &mut cgraph.xadj;
    let cvwgt = &mut cgraph.vwgt;
    let cadjncy = &mut cgraph.adjncy;
    let cadjwgt = &mut cgraph.adjwgt;

    let mut htable = vec![-1 as idx_t; (mask + 1) as usize]; // hash table
    let mut dtable = vec![-1 as idx_t; cnvtxs as usize]; // direct table

    // offset of cadjncy and cadjwgt, which C advances as pointers
    let mut off: usize = 0;
    cxadj[0] = 0;
    let mut cnvtxs: idx_t = 0;
    let mut cnedges: idx_t = 0;
    for v in 0..nvtxs {
        let u = match_[v as usize];
        if u < v {
            continue;
        }
        let (v, u) = (v as usize, u as usize);

        // take care of the vertices
        assert!(ncon == 1);
        cvwgt[cnvtxs as usize] = vwgt[v];
        if v != u {
            cvwgt[cnvtxs as usize] += vwgt[u];
        }

        let mut nedges: idx_t;
        // take care of the edges
        if (xadj[v + 1] - xadj[v] + xadj[u + 1] - xadj[u]) < (mask >> 2) {
            // use mask
            // put the ID of the contracted node itself at the start, so that it can be
            // removed easily
            htable[(cnvtxs & mask) as usize] = 0;
            cadjncy[off] = cnvtxs;
            nedges = 1;

            let ends = [v, u];
            let nw = if v != u { 2 } else { 1 };
            for w in &ends[..nw] {
                for j in xadj[*w]..xadj[*w + 1] {
                    let j = j as usize;
                    let k = cmap[adjncy[j] as usize];
                    let mut kk = k & mask;
                    while htable[kk as usize] != -1 && cadjncy[off + htable[kk as usize] as usize] != k {
                        kk = (kk + 1) & mask;
                    }
                    let m = htable[kk as usize];
                    if m == -1 {
                        cadjncy[off + nedges as usize] = k;
                        cadjwgt[off + nedges as usize] = adjwgt[j];
                        htable[kk as usize] = nedges;
                        nedges += 1;
                    } else {
                        cadjwgt[off + m as usize] += adjwgt[j];
                    }
                }
            }

            // reset the htable -- reverse order (LIFO) is critical to prevent cadjncy[-1]
            // indexing due to a remove of an earlier entry
            let mut j = nedges - 1;
            while j >= 0 {
                let k = cadjncy[off + j as usize];
                let mut kk = k & mask;
                while cadjncy[(off as isize + htable[kk as usize] as isize) as usize] != k {
                    kk = (kk + 1) & mask;
                }
                htable[kk as usize] = -1;
                j -= 1;
            }

            // remove the contracted vertex from the list
            nedges -= 1;
            cadjncy[off] = cadjncy[off + nedges as usize];
            cadjwgt[off] = cadjwgt[off + nedges as usize];
        } else {
            nedges = 0;
            for j in xadj[v]..xadj[v + 1] {
                let j = j as usize;
                let k = cmap[adjncy[j] as usize];
                let m = dtable[k as usize];
                if m == -1 {
                    cadjncy[off + nedges as usize] = k;
                    cadjwgt[off + nedges as usize] = adjwgt[j];
                    dtable[k as usize] = nedges;
                    nedges += 1;
                } else {
                    cadjwgt[off + m as usize] += adjwgt[j];
                }
            }

            if v != u {
                for j in xadj[u]..xadj[u + 1] {
                    let j = j as usize;
                    let k = cmap[adjncy[j] as usize];
                    let m = dtable[k as usize];
                    if m == -1 {
                        cadjncy[off + nedges as usize] = k;
                        cadjwgt[off + nedges as usize] = adjwgt[j];
                        dtable[k as usize] = nedges;
                        nedges += 1;
                    } else {
                        cadjwgt[off + m as usize] += adjwgt[j];
                    }
                }

                // Remove the contracted self-loop, when present
                let j = dtable[cnvtxs as usize];
                if j != -1 {
                    nedges -= 1;
                    cadjncy[off + j as usize] = cadjncy[off + nedges as usize];
                    cadjwgt[off + j as usize] = cadjwgt[off + nedges as usize];
                    dtable[cnvtxs as usize] = -1;
                }
            }

            // Zero out the dtable
            for j in 0..nedges as usize {
                dtable[cadjncy[off + j] as usize] = -1;
            }
        }

        // Determine the median weight of the incident edges, which will be used
        // to keep an edge (u, v) iff wgt(u, v) >= min(medianewgts[u], medianewgts[v])
        if dropedges {
            medianewgts[cnvtxs as usize] = 8; // default for island nodes
            if nedges > 0 {
                for j in 0..nedges as usize {
                    keys[j] = (cadjwgt[off + j] << 8) + noise[cnvtxs as usize] + noise[cadjncy[off + j] as usize];
                }
                isortd(nedges as usize, &mut keys);
                medianewgts[cnvtxs as usize] =
                    keys[gk_min(nedges - 1, (xadj[v + 1] - xadj[v] + xadj[u + 1] - xadj[u]) >> 1) as usize];
            }
        }

        off += nedges as usize;
        cnedges += nedges;
        cnvtxs += 1;
        cxadj[cnvtxs as usize] = cnedges;
    }

    // compact the adjacency structure of the coarser graph to keep only +ve edges
    if dropedges {
        let mut droppedewgt: idx_t = 0;
        cnedges = 0;
        for u in 0..cnvtxs as usize {
            let istart = cxadj[u];
            let iend = cxadj[u + 1];
            for j in istart..iend {
                let j = j as usize;
                let v = cadjncy[j] as usize;
                if (cadjwgt[j] << 8) + noise[u] + noise[v] >= gk_min(medianewgts[u], medianewgts[v]) {
                    cadjncy[cnedges as usize] = cadjncy[j];
                    cadjwgt[cnedges as usize] = cadjwgt[j];
                    cnedges += 1;
                } else {
                    droppedewgt += cadjwgt[j];
                }
            }
            cxadj[u] = cnedges;
        }
        SHIFTCSR(cnvtxs, cxadj);

        cgraph.droppedewgt = droppedewgt;
    }

    cgraph.nedges = cnedges;

    for j in 0..ncon as usize {
        cgraph.tvwgt[j] = isum(cgraph.nvtxs, &cgraph.vwgt[j..], ncon as usize);
        let t = cgraph.tvwgt[j];
        cgraph.invtvwgt[j] = (1.0 / (if t > 0 { t } else { 1 }) as f64) as real_t;
    }

    ReAdjustMemory(graph, &mut cgraph);

    graph.coarser = Some(Box::new(cgraph));
}

/// What SetupCoarseGraph reads of the finer graph.
pub struct GraphShape {
    pub ncon: idx_t,
    pub nedges: idx_t,
}

fn graph_shape(graph: &graph_t) -> GraphShape {
    GraphShape { ncon: graph.ncon, nedges: graph.nedges }
}

/// Setup the various arrays for the coarse graph. The caller links it as
/// graph.coarser.
pub fn SetupCoarseGraph(graph: GraphShape, cnvtxs: idx_t, dovsize: bool) -> graph_t {
    let mut cgraph = CreateGraph();

    cgraph.nvtxs = cnvtxs;
    cgraph.ncon = graph.ncon;

    // Allocate memory for the coarser graph.
    // NOTE: The +1 in the adjwgt/adjncy is to allow the optimization of self-loop
    //       detection by adding ahead of time the self-loop.
    let ncon = cgraph.ncon as usize;
    cgraph.xadj = vec![0; cnvtxs as usize + 1];
    cgraph.adjncy = vec![0; graph.nedges as usize + 1];
    cgraph.adjwgt = vec![0; graph.nedges as usize + 1];
    cgraph.vwgt = vec![0; ncon * cnvtxs as usize];
    cgraph.tvwgt = vec![0; ncon];
    cgraph.invtvwgt = vec![0.0; ncon];

    if dovsize {
        cgraph.vsize = vec![0; cnvtxs as usize];
    }
    cgraph
}

/// This function re-adjusts the amount of memory that was allocated if
/// it will lead to significant savings
pub fn ReAdjustMemory(graph: &graph_t, cgraph: &mut graph_t) {
    if cgraph.nedges > 10000 && (cgraph.nedges as f64) < 0.9 * graph.nedges as f64 {
        cgraph.adjncy.truncate(cgraph.nedges as usize);
        cgraph.adjncy.shrink_to_fit();
        cgraph.adjwgt.truncate(cgraph.nedges as usize);
        cgraph.adjwgt.shrink_to_fit();
    }
}
