//! Port of `extern/metis/libmetis/graph.c`: setting up the graphs for METIS.
use crate::ext::metis::libmetis::gklib::isum;
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::*;

/// This function sets up the graph from the user input
pub fn SetupGraph(
    ctrl: &ctrl_t,
    nvtxs: idx_t,
    ncon: idx_t,
    xadj: &[idx_t],
    adjncy: &[idx_t],
    vwgt: Option<&[idx_t]>,
) -> graph_t {
    // allocate the graph and fill in the fields
    let mut graph = CreateGraph();
    graph.nvtxs = nvtxs;
    graph.nedges = xadj[nvtxs as usize];
    graph.ncon = ncon;
    graph.xadj = xadj[..=nvtxs as usize].to_vec();
    graph.adjncy = adjncy[..graph.nedges as usize].to_vec();
    graph.droppedewgt = 0;

    // setup the vertex weights
    graph.vwgt = match vwgt {
        Some(v) => v[..(ncon * nvtxs) as usize].to_vec(),
        None => vec![1; (ncon * nvtxs) as usize],
    };

    // setup the edge weights
    graph.adjwgt = vec![1; graph.nedges as usize];

    // setup various derived info
    SetupGraph_tvwgt(&mut graph);

    if ctrl.optype == METIS_OP_OMETIS {
        SetupGraph_label(&mut graph);
    }

    graph
}

/// Set's up the tvwgt/invtvwgt info
pub fn SetupGraph_tvwgt(graph: &mut graph_t) {
    let ncon = graph.ncon as usize;
    if graph.tvwgt.is_empty() {
        graph.tvwgt = vec![0; ncon];
    }
    if graph.invtvwgt.is_empty() {
        graph.invtvwgt = vec![0.0; ncon];
    }
    for i in 0..ncon {
        graph.tvwgt[i] = isum(graph.nvtxs, &graph.vwgt[i..], ncon);
        let t = graph.tvwgt[i];
        graph.invtvwgt[i] = (1.0 / (if t > 0 { t } else { 1 }) as f64) as real_t;
    }
}

/// Set's up the label info
pub fn SetupGraph_label(graph: &mut graph_t) {
    if graph.label.is_empty() {
        graph.label = vec![0; graph.nvtxs as usize];
    }
    for i in 0..graph.nvtxs {
        graph.label[i as usize] = i;
    }
}

/// Setup the various arrays for the split graph
pub fn SetupSplitGraph(graph: &graph_t, snvtxs: idx_t, snedges: idx_t) -> graph_t {
    let mut sgraph = CreateGraph();
    sgraph.nvtxs = snvtxs;
    sgraph.nedges = snedges;
    sgraph.ncon = graph.ncon;

    let ncon = sgraph.ncon as usize;
    sgraph.xadj = vec![0; snvtxs as usize + 1];
    sgraph.vwgt = vec![0; ncon * snvtxs as usize];
    sgraph.adjncy = vec![0; snedges as usize];
    sgraph.adjwgt = vec![0; snedges as usize];
    sgraph.label = vec![0; snvtxs as usize];
    sgraph.tvwgt = vec![0; ncon];
    sgraph.invtvwgt = vec![0.0; ncon];

    if !graph.vsize.is_empty() {
        sgraph.vsize = vec![0; snvtxs as usize];
    }
    sgraph
}

/// This function creates and initializes a graph_t data structure
pub fn CreateGraph() -> graph_t {
    graph_t {
        nvtxs: -1,
        nedges: -1,
        ncon: -1,
        xadj: Vec::new(),
        vwgt: Vec::new(),
        vsize: Vec::new(),
        adjncy: Vec::new(),
        adjwgt: Vec::new(),
        tvwgt: Vec::new(),
        invtvwgt: Vec::new(),
        cmap: Vec::new(),
        label: Vec::new(),
        mincut: -1,
        minvol: -1,
        where_: Vec::new(),
        pwgts: Vec::new(),
        nbnd: -1,
        bndptr: Vec::new(),
        bndind: Vec::new(),
        id: Vec::new(),
        ed: Vec::new(),
        nrinfo: Vec::new(),
        droppedewgt: 0,
        coarser: None,
    }
}

/// This function frees the refinement/partition memory stored in a graph
pub fn FreeRData(graph: &mut graph_t) {
    graph.where_ = Vec::new();
    graph.pwgts = Vec::new();
    graph.id = Vec::new();
    graph.ed = Vec::new();
    graph.bndptr = Vec::new();
    graph.bndind = Vec::new();
    graph.nrinfo = Vec::new();
}
