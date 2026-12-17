//! Port of `extern/metis/libmetis/balance.c`: edge-based balancing. METIS
//! here has ncon == 1, so McGeneral2WayBalance is not ported.
use crate::ext::metis::libmetis::gklib::irandArrayPermute;
use crate::ext::metis::libmetis::gklib_defs::rpq_t;
use crate::ext::metis::libmetis::macros::{BNDDelete, BNDInsert};
use crate::ext::metis::libmetis::mcutil::ComputeLoadImbalanceDiff;
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::{idx_t, real_t};

/// This function is the entry point of the bisection balancing algorithms.
pub fn Balance2Way(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t]) {
    if ComputeLoadImbalanceDiff(graph, 2, &ctrl.pijbm, &ctrl.ubfactors) <= 0.0 {
        return;
    }

    if graph.ncon == 1 {
        // return right away if the balance is OK
        if (ntpwgts[0] * graph.tvwgt[0] as real_t - graph.pwgts[0] as real_t).abs()
            < (3 * graph.tvwgt[0] / graph.nvtxs) as real_t
        {
            return;
        }

        if graph.nbnd > 0 {
            Bnd2WayBalance(ctrl, graph, ntpwgts);
        } else {
            General2WayBalance(ctrl, graph, ntpwgts);
        }
    } else {
        panic!("McGeneral2WayBalance: METIS in HiGHS has one constraint");
    }
}

/// Moves vertex higain to `to` and updates id/ed and the boundary of its
/// neighbours, as the edge balancing and refinement loops do.
macro_rules! swap_id_ed {
    ($id:expr, $ed:expr, $h:expr) => {{
        let tmp = $id[$h];
        $id[$h] = $ed[$h];
        $ed[$h] = tmp;
    }};
}

/// This function balances two partitions by moving boundary nodes
/// from the domain that is overweight to the one that is underweight.
pub fn Bnd2WayBalance(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t]) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let adjwgt = &graph.adjwgt;
    let where_ = &mut graph.where_;
    let id = &mut graph.id;
    let ed = &mut graph.ed;
    let pwgts = &mut graph.pwgts;
    let bndptr = &mut graph.bndptr;
    let bndind = &mut graph.bndind;

    let mut moved = vec![0 as idx_t; n];
    let mut perm = vec![0 as idx_t; n];

    // Determine from which domain you will be moving data
    let mut tpwgts = [0 as idx_t; 2];
    tpwgts[0] = (graph.tvwgt[0] as real_t * ntpwgts[0]) as idx_t;
    tpwgts[1] = graph.tvwgt[0] - tpwgts[0];
    let mindiff = (tpwgts[0] - pwgts[0]).abs();
    let from: usize = if pwgts[0] < tpwgts[0] { 1 } else { 0 };
    let to: usize = (from + 1) % 2;

    let mut queue = rpq_t::rpqCreate(n);

    moved.fill(-1);

    // Insert the boundary nodes of the proper partition whose size is OK in the priority queue
    let mut nbnd = graph.nbnd;
    irandArrayPermute(nbnd, &mut perm, nbnd / 5, 1, &mut ctrl.rng_state);
    for ii in 0..nbnd as usize {
        let i = perm[ii] as usize;
        let b = bndind[i] as usize;
        if where_[b] == from as idx_t && vwgt[b] <= mindiff {
            queue.rpqInsert(b as idx_t, (ed[b] - id[b]) as real_t);
        }
    }

    let mut mincut = graph.mincut;
    for nswaps in 0..nvtxs {
        let higain = queue.rpqGetTop();
        if higain == -1 {
            break;
        }
        let h = higain as usize;
        if pwgts[to] + vwgt[h] > tpwgts[to] {
            break;
        }

        mincut -= ed[h] - id[h];
        pwgts[to] += vwgt[h];
        pwgts[from] -= vwgt[h];

        where_[h] = to as idx_t;
        moved[h] = nswaps;

        // Update the id[i]/ed[i] values of the affected nodes
        swap_id_ed!(id, ed, h);
        if ed[h] == 0 && xadj[h] < xadj[h + 1] {
            BNDDelete(&mut nbnd, bndind, bndptr, higain);
        }

        for j in xadj[h]..xadj[h + 1] {
            let j = j as usize;
            let k = adjncy[j] as usize;
            let kwgt = if to as idx_t == where_[k] { adjwgt[j] } else { -adjwgt[j] };
            id[k] += kwgt;
            ed[k] -= kwgt;

            // Update its boundary information and queue position
            if bndptr[k] != -1 {
                // If k was a boundary vertex
                if ed[k] == 0 {
                    // Not a boundary vertex any more
                    BNDDelete(&mut nbnd, bndind, bndptr, k as idx_t);
                    if moved[k] == -1 && where_[k] == from as idx_t && vwgt[k] <= mindiff {
                        // Remove it if in the queues
                        queue.rpqDelete(k as idx_t);
                    }
                } else {
                    // If it has not been moved, update its position in the queue
                    if moved[k] == -1 && where_[k] == from as idx_t && vwgt[k] <= mindiff {
                        queue.rpqUpdate(k as idx_t, (ed[k] - id[k]) as real_t);
                    }
                }
            } else if ed[k] > 0 {
                // It will now become a boundary vertex
                BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);
                if moved[k] == -1 && where_[k] == from as idx_t && vwgt[k] <= mindiff {
                    queue.rpqInsert(k as idx_t, (ed[k] - id[k]) as real_t);
                }
            }
        }
    }

    graph.mincut = mincut;
    graph.nbnd = nbnd;
}

/// This function balances two partitions by moving the highest gain
/// (including negative gain) vertices to the other domain.
/// It is used only when the unbalance is due to non contiguous
/// subdomains. That is, the are no boundary vertices.
pub fn General2WayBalance(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t]) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let vwgt = &graph.vwgt;
    let adjncy = &graph.adjncy;
    let adjwgt = &graph.adjwgt;
    let where_ = &mut graph.where_;
    let id = &mut graph.id;
    let ed = &mut graph.ed;
    let pwgts = &mut graph.pwgts;
    let bndptr = &mut graph.bndptr;
    let bndind = &mut graph.bndind;

    let mut moved = vec![0 as idx_t; n];
    let mut perm = vec![0 as idx_t; n];

    // Determine from which domain you will be moving data
    let mut tpwgts = [0 as idx_t; 2];
    tpwgts[0] = (graph.tvwgt[0] as real_t * ntpwgts[0]) as idx_t;
    tpwgts[1] = graph.tvwgt[0] - tpwgts[0];
    let mindiff = (tpwgts[0] - pwgts[0]).abs();
    let from: usize = if pwgts[0] < tpwgts[0] { 1 } else { 0 };
    let to: usize = (from + 1) % 2;

    let mut queue = rpq_t::rpqCreate(n);

    moved.fill(-1);

    // Insert the nodes of the proper partition whose size is OK in the priority queue
    irandArrayPermute(nvtxs, &mut perm, nvtxs / 5, 1, &mut ctrl.rng_state);
    for ii in 0..n {
        let i = perm[ii] as usize;
        if where_[i] == from as idx_t && vwgt[i] <= mindiff {
            queue.rpqInsert(i as idx_t, (ed[i] - id[i]) as real_t);
        }
    }

    let mut mincut = graph.mincut;
    let mut nbnd = graph.nbnd;
    for nswaps in 0..nvtxs {
        let higain = queue.rpqGetTop();
        if higain == -1 {
            break;
        }
        let h = higain as usize;
        if pwgts[to] + vwgt[h] > tpwgts[to] {
            break;
        }

        mincut -= ed[h] - id[h];
        pwgts[to] += vwgt[h];
        pwgts[from] -= vwgt[h];

        where_[h] = to as idx_t;
        moved[h] = nswaps;

        // Update the id[i]/ed[i] values of the affected nodes
        swap_id_ed!(id, ed, h);
        if ed[h] == 0 && bndptr[h] != -1 && xadj[h] < xadj[h + 1] {
            BNDDelete(&mut nbnd, bndind, bndptr, higain);
        }
        if ed[h] > 0 && bndptr[h] == -1 {
            BNDInsert(&mut nbnd, bndind, bndptr, higain);
        }

        for j in xadj[h]..xadj[h + 1] {
            let j = j as usize;
            let k = adjncy[j] as usize;

            let kwgt = if to as idx_t == where_[k] { adjwgt[j] } else { -adjwgt[j] };
            id[k] += kwgt;
            ed[k] -= kwgt;

            // Update the queue position
            if moved[k] == -1 && where_[k] == from as idx_t && vwgt[k] <= mindiff {
                queue.rpqUpdate(k as idx_t, (ed[k] - id[k]) as real_t);
            }

            // Update its boundary information
            if ed[k] == 0 && bndptr[k] != -1 {
                BNDDelete(&mut nbnd, bndind, bndptr, k as idx_t);
            } else if ed[k] > 0 && bndptr[k] == -1 {
                BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);
            }
        }
    }

    graph.mincut = mincut;
    graph.nbnd = nbnd;
}
