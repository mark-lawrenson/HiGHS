//! Port of `extern/metis/libmetis/fm.c`: edge-based FM refinement. METIS here
//! has ncon == 1, so the multi-constraint FM_Mc2WayCutRefine and SelectQueue
//! are not ported.
use crate::ext::metis::libmetis::gklib::irandArrayPermute;
use crate::ext::metis::libmetis::gklib_defs::rpq_t;
use crate::ext::metis::libmetis::macros::{BNDDelete, BNDInsert};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::{idx_t, real_t};

/// This function performs an edge-based FM refinement
pub fn FM_2WayRefine(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t], niter: idx_t) {
    if graph.ncon == 1 {
        FM_2WayCutRefine(ctrl, graph, ntpwgts, niter);
    } else {
        panic!("FM_Mc2WayCutRefine: METIS in HiGHS has one constraint");
    }
}

/// This function performs a cut-focused FM refinement
pub fn FM_2WayCutRefine(ctrl: &mut ctrl_t, graph: &mut graph_t, ntpwgts: &[real_t], niter: idx_t) {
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
    let mut swaps = vec![0 as idx_t; n];
    let mut perm = vec![0 as idx_t; n];

    let mut tpwgts = [0 as idx_t; 2];
    tpwgts[0] = (graph.tvwgt[0] as real_t * ntpwgts[0]) as idx_t;
    tpwgts[1] = graph.tvwgt[0] - tpwgts[0];

    // limit = gk_min(gk_max(0.01*nvtxs, 15), 100), in double
    let lim = 0.01 * nvtxs as f64;
    let lim = if lim >= 15.0 { lim } else { 15.0 };
    let lim = if lim >= 100.0 { 100.0 } else { lim };
    let limit = lim as idx_t;
    let a = (pwgts[0] + pwgts[1]) / 20;
    let b = 2 * (pwgts[0] + pwgts[1]) / nvtxs;
    let avgvwgt = if a >= b { b } else { a };

    let mut queues = [rpq_t::rpqCreate(n), rpq_t::rpqCreate(n)];

    let origdiff = (tpwgts[0] - pwgts[0]).abs();
    moved.fill(-1);
    for _pass in 0..niter {
        // Do a number of passes
        queues[0].rpqReset();
        queues[1].rpqReset();

        let mut mincutorder: idx_t = -1;
        let initcut = graph.mincut;
        let mut mincut = initcut;
        let mut newcut = initcut;
        let mut mindiff = (tpwgts[0] - pwgts[0]).abs();

        // Insert boundary nodes in the priority queues
        let mut nbnd = graph.nbnd;
        irandArrayPermute(nbnd, &mut perm, nbnd, 1, &mut ctrl.rng_state);
        for ii in 0..nbnd as usize {
            let i = perm[ii] as usize;
            let b = bndind[i] as usize;
            queues[where_[b] as usize].rpqInsert(b as idx_t, (ed[b] - id[b]) as real_t);
        }

        let mut nswaps: idx_t = 0;
        while nswaps < nvtxs {
            let from: usize = if tpwgts[0] - pwgts[0] < tpwgts[1] - pwgts[1] { 0 } else { 1 };
            let to = (from + 1) % 2;

            let higain = queues[from].rpqGetTop();
            if higain == -1 {
                break;
            }
            let h = higain as usize;

            newcut -= ed[h] - id[h];
            pwgts[to] += vwgt[h];
            pwgts[from] -= vwgt[h];

            if (newcut < mincut && (tpwgts[0] - pwgts[0]).abs() <= origdiff + avgvwgt)
                || (newcut == mincut && (tpwgts[0] - pwgts[0]).abs() < mindiff)
            {
                mincut = newcut;
                mindiff = (tpwgts[0] - pwgts[0]).abs();
                mincutorder = nswaps;
            } else if nswaps - mincutorder > limit {
                // We hit the limit, undo last move
                newcut += ed[h] - id[h];
                pwgts[from] += vwgt[h];
                pwgts[to] -= vwgt[h];
                break;
            }

            where_[h] = to as idx_t;
            moved[h] = nswaps;
            swaps[nswaps as usize] = higain;

            // Update the id[i]/ed[i] values of the affected nodes
            let tmp = id[h];
            id[h] = ed[h];
            ed[h] = tmp;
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
                        if moved[k] == -1 {
                            // Remove it if in the queues
                            queues[where_[k] as usize].rpqDelete(k as idx_t);
                        }
                    } else if moved[k] == -1 {
                        // If it has not been moved, update its position in the queue
                        queues[where_[k] as usize].rpqUpdate(k as idx_t, (ed[k] - id[k]) as real_t);
                    }
                } else if ed[k] > 0 {
                    // It will now become a boundary vertex
                    BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);
                    if moved[k] == -1 {
                        queues[where_[k] as usize].rpqInsert(k as idx_t, (ed[k] - id[k]) as real_t);
                    }
                }
            }
            nswaps += 1;
        }

        // Roll back computations
        for i in 0..nswaps as usize {
            moved[swaps[i] as usize] = -1; // reset moved array
        }
        nswaps -= 1;
        while nswaps > mincutorder {
            let higain = swaps[nswaps as usize];
            let h = higain as usize;

            where_[h] = (where_[h] + 1) % 2;
            let to = where_[h] as usize;
            let tmp = id[h];
            id[h] = ed[h];
            ed[h] = tmp;
            if ed[h] == 0 && bndptr[h] != -1 && xadj[h] < xadj[h + 1] {
                BNDDelete(&mut nbnd, bndind, bndptr, higain);
            } else if ed[h] > 0 && bndptr[h] == -1 {
                BNDInsert(&mut nbnd, bndind, bndptr, higain);
            }

            pwgts[to] += vwgt[h];
            pwgts[(to + 1) % 2] -= vwgt[h];
            for j in xadj[h]..xadj[h + 1] {
                let j = j as usize;
                let k = adjncy[j] as usize;

                let kwgt = if to as idx_t == where_[k] { adjwgt[j] } else { -adjwgt[j] };
                id[k] += kwgt;
                ed[k] -= kwgt;

                if bndptr[k] != -1 && ed[k] == 0 {
                    BNDDelete(&mut nbnd, bndind, bndptr, k as idx_t);
                }
                if bndptr[k] == -1 && ed[k] > 0 {
                    BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);
                }
            }
            nswaps -= 1;
        }

        graph.mincut = mincut;
        graph.nbnd = nbnd;

        if mincutorder <= 0 || mincut == initcut {
            break;
        }
    }
}
