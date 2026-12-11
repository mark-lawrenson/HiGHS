//! Port of `extern/metis/libmetis/initpart.c`: the initial partition of the
//! coarsest graph.
use crate::ext::metis::libmetis::balance::Balance2Way;
use crate::ext::metis::libmetis::fm::FM_2WayRefine;
use crate::ext::metis::libmetis::gklib::{irandArrayPermute, irandInRange};
use crate::ext::metis::libmetis::options::Setup2WayBalMultipliers;
use crate::ext::metis::libmetis::refine::{Allocate2WayPartitionMemory, Compute2WayPartitionParams};
use crate::ext::metis::libmetis::separator::ConstructSeparator;
use crate::ext::metis::libmetis::sfm::{FM_2WayNodeRefine1Sided, FM_2WayNodeRefine2Sided};
use crate::ext::metis::libmetis::srefine::Compute2WayNodePartitionParams;
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t, nrinfo_t};
use crate::ext::metis::metis::*;

/// This function computes the initial separator of the coarsest graph
pub fn InitSeparator(ctrl: &mut ctrl_t, graph: &mut graph_t, niparts: idx_t) {
    let ntpwgts: [real_t; 2] = [0.5, 0.5];

    let dbglvl = ctrl.dbglvl;
    if ctrl.dbglvl & METIS_DBG_REFINE != 0 {
        ctrl.dbglvl -= METIS_DBG_REFINE;
    }
    if ctrl.dbglvl & METIS_DBG_MOVEINFO != 0 {
        ctrl.dbglvl -= METIS_DBG_MOVEINFO;
    }

    // this is required for the cut-based part of the refinement
    Setup2WayBalMultipliers(ctrl, graph, &ntpwgts);

    match ctrl.iptype {
        METIS_IPTYPE_EDGE => {
            if graph.nedges == 0 {
                RandomBisection(ctrl, graph, &ntpwgts, niparts);
            } else {
                GrowBisection(ctrl, graph, &ntpwgts, niparts);
            }

            Compute2WayPartitionParams(graph);
            ConstructSeparator(ctrl, graph);
        }
        METIS_IPTYPE_NODE => GrowBisectionNode(ctrl, graph, &ntpwgts, niparts),
        _ => panic!("Unknown iptype of {}", ctrl.iptype),
    }

    ctrl.dbglvl = dbglvl;
}

/// This function computes a bisection of a graph by randomly assigning
/// the vertices followed by a bisection refinement.
pub fn RandomBisection(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t], niparts: idx_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;

    Allocate2WayPartitionMemory(graph);

    let mut bestwhere = vec![0 as idx_t; n];
    let mut perm = vec![0 as idx_t; n];

    let zeromaxpwgt = (ctrl.ubfactors[0] * graph.tvwgt[0] as real_t * ntpwgts[0]) as idx_t;

    let mut bestcut: idx_t = 0;
    for inbfs in 0..niparts {
        graph.where_[..n].fill(1);

        if inbfs > 0 {
            irandArrayPermute(nvtxs, &mut perm, nvtxs / 2, 1, &mut ctrl.rng_state);
            let mut pwgts = [0 as idx_t; 2];
            pwgts[1] = graph.tvwgt[0];
            pwgts[0] = 0;

            for ii in 0..n {
                let i = perm[ii] as usize;
                if pwgts[0] + graph.vwgt[i] < zeromaxpwgt {
                    graph.where_[i] = 0;
                    pwgts[0] += graph.vwgt[i];
                    pwgts[1] -= graph.vwgt[i];
                    if pwgts[0] > zeromaxpwgt {
                        break;
                    }
                }
            }
        }

        // Do some partition refinement
        Compute2WayPartitionParams(graph);
        Balance2Way(ctrl, graph, ntpwgts);
        FM_2WayRefine(ctrl, graph, ntpwgts, 4);

        if inbfs == 0 || bestcut > graph.mincut {
            bestcut = graph.mincut;
            bestwhere[..n].copy_from_slice(&graph.where_[..n]);
            if bestcut == 0 {
                break;
            }
        }
    }

    graph.mincut = bestcut;
    graph.where_[..n].copy_from_slice(&bestwhere[..n]);
}

/// The breadth-first region growing shared by GrowBisection and
/// GrowBisectionNode. `first_check` is GrowBisection's `pwgts[0] > 0 &&`.
fn grow_region(
    ctrl: &mut ctrl_t,
    graph: &mut graph_t,
    queue: &mut [idx_t],
    touched: &mut [idx_t],
    oneminpwgt: idx_t,
    onemaxpwgt: idx_t,
    first_check: bool,
) -> [idx_t; 2] {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let where_ = &mut graph.where_;

    where_[..n].fill(1);
    touched[..n].fill(0);

    let mut pwgts = [0 as idx_t; 2];
    pwgts[1] = graph.tvwgt[0];
    pwgts[0] = 0;

    queue[0] = irandInRange(nvtxs, &mut ctrl.rng_state);
    touched[queue[0] as usize] = 1;
    let mut first: usize = 0;
    let mut last: usize = 1;
    let mut nleft = nvtxs - 1;
    let mut drain = false;

    // Start the BFS from queue to get a partition
    loop {
        if first == last {
            // Empty. Disconnected graph!
            if nleft == 0 || drain {
                break;
            }

            let mut k = irandInRange(nleft, &mut ctrl.rng_state);
            let mut i = 0usize;
            while i < n {
                // select the kth untouched vertex
                if touched[i] == 0 {
                    if k == 0 {
                        break;
                    } else {
                        k -= 1;
                    }
                }
                i += 1;
            }

            queue[0] = i as idx_t;
            touched[i] = 1;
            first = 0;
            last = 1;
            nleft -= 1;
        }

        let i = queue[first] as usize;
        first += 1;
        if (!first_check || pwgts[0] > 0) && pwgts[1] - vwgt[i] < oneminpwgt {
            drain = true;
            continue;
        }

        where_[i] = 0;
        pwgts[0] += vwgt[i];
        pwgts[1] -= vwgt[i];
        if pwgts[1] <= onemaxpwgt {
            break;
        }

        drain = false;
        for j in xadj[i]..xadj[i + 1] {
            let k = adjncy[j as usize] as usize;
            if touched[k] == 0 {
                queue[last] = k as idx_t;
                last += 1;
                touched[k] = 1;
                nleft -= 1;
            }
        }
    }
    pwgts
}

/// This function takes a graph and produces a bisection by using a region
/// growing algorithm. The resulting bisection is refined using FM.
pub fn GrowBisection(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t], niparts: idx_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;

    Allocate2WayPartitionMemory(graph);

    let mut bestwhere = vec![0 as idx_t; n];
    let mut queue = vec![0 as idx_t; n];
    let mut touched = vec![0 as idx_t; n];

    let onemaxpwgt = (ctrl.ubfactors[0] * graph.tvwgt[0] as real_t * ntpwgts[1]) as idx_t;
    let oneminpwgt =
        ((1.0 / ctrl.ubfactors[0] as f64) * graph.tvwgt[0] as f64 * ntpwgts[1] as f64) as idx_t;

    let mut bestcut: idx_t = 0;
    for inbfs in 0..niparts {
        let pwgts = grow_region(ctrl, graph, &mut queue, &mut touched, oneminpwgt, onemaxpwgt, true);

        // Check to see if we hit any bad limiting cases
        if pwgts[1] == 0 {
            let r = irandInRange(nvtxs, &mut ctrl.rng_state) as usize;
            graph.where_[r] = 1;
        }
        if pwgts[0] == 0 {
            let r = irandInRange(nvtxs, &mut ctrl.rng_state) as usize;
            graph.where_[r] = 0;
        }

        // Do some partition refinement
        Compute2WayPartitionParams(graph);
        Balance2Way(ctrl, graph, ntpwgts);
        FM_2WayRefine(ctrl, graph, ntpwgts, ctrl.niter);

        if inbfs == 0 || bestcut > graph.mincut {
            bestcut = graph.mincut;
            bestwhere[..n].copy_from_slice(&graph.where_[..n]);
            if bestcut == 0 {
                break;
            }
        }
    }

    graph.mincut = bestcut;
    graph.where_[..n].copy_from_slice(&bestwhere[..n]);
}

/// This function takes a graph and produces a tri-section into left, right,
/// and separator using a region growing algorithm. The resulting separator
/// is refined using node FM.
pub fn GrowBisectionNode(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t], niparts: idx_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;

    let mut bestwhere = vec![0 as idx_t; n];
    let mut queue = vec![0 as idx_t; n];
    let mut touched = vec![0 as idx_t; n];

    let onemaxpwgt = ((ctrl.ubfactors[0] * graph.tvwgt[0] as real_t) as f64 * 0.5) as idx_t;
    let oneminpwgt = ((1.0 / ctrl.ubfactors[0] as f64) * graph.tvwgt[0] as f64 * 0.5) as idx_t;

    // Allocate refinement memory. Allocate sufficient memory for both edge and node
    graph.pwgts = vec![0; 3];
    graph.where_ = vec![0; n];
    graph.bndptr = vec![0; n];
    graph.bndind = vec![0; n];
    graph.id = vec![0; n];
    graph.ed = vec![0; n];
    graph.nrinfo = vec![nrinfo_t::default(); n];

    let mut bestcut: idx_t = 0;
    for inbfs in 0..niparts {
        grow_region(ctrl, graph, &mut queue, &mut touched, oneminpwgt, onemaxpwgt, false);

        // Do some partition refinement
        Compute2WayPartitionParams(graph);
        Balance2Way(ctrl, graph, ntpwgts);
        FM_2WayRefine(ctrl, graph, ntpwgts, 4);

        // Construct and refine the vertex separator
        for i in 0..graph.nbnd as usize {
            let j = graph.bndind[i] as usize;
            if graph.xadj[j + 1] - graph.xadj[j] > 0 {
                // ignore islands
                graph.where_[j] = 2;
            }
        }

        Compute2WayNodePartitionParams(graph);
        FM_2WayNodeRefine2Sided(ctrl, graph, 1);
        FM_2WayNodeRefine1Sided(ctrl, graph, 4);

        if inbfs == 0 || bestcut > graph.mincut {
            bestcut = graph.mincut;
            bestwhere[..n].copy_from_slice(&graph.where_[..n]);
        }
    }

    graph.mincut = bestcut;
    graph.where_[..n].copy_from_slice(&bestwhere[..n]);
}
