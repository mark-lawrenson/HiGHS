//! Port of `extern/metis/libmetis/sfm.c`: FM-based separator refinement.
use crate::ext::metis::gklib::gk_macros::{gk_max, gk_min};
use crate::ext::metis::libmetis::gklib::irandArrayPermute;
use crate::ext::metis::libmetis::gklib_defs::rpq_t;
use crate::ext::metis::libmetis::macros::{BNDDelete, BNDInsert};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::{idx_t, real_t};

/// badmaxpwgt = (idx_t)(mult*(sum)), with mult a real_t
#[inline]
fn bad_max(mult: real_t, sum: idx_t) -> idx_t {
    (mult * sum as real_t) as idx_t
}

/// This function performs a node-based FM refinement
pub fn FM_2WayNodeRefine2Sided(ctrl: &mut ctrl_t, graph: &mut graph_t, niter: idx_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let adjncy = &graph.adjncy;
    let vwgt = &graph.vwgt;
    let bndind = &mut graph.bndind;
    let bndptr = &mut graph.bndptr;
    let where_ = &mut graph.where_;
    let pwgts = &mut graph.pwgts;
    let rinfo = &mut graph.nrinfo;

    let mut queues = [rpq_t::rpqCreate(n), rpq_t::rpqCreate(n)];

    let mut moved = vec![0 as idx_t; n];
    let mut swaps = vec![0 as idx_t; n];
    let mut mptr = vec![0 as idx_t; n + 1];
    let mut mind = vec![0 as idx_t; 2 * n];

    let mult: real_t = (0.5 * ctrl.ubfactors[0] as f64) as real_t;
    let badmaxpwgt = bad_max(mult, pwgts[0] + pwgts[1] + pwgts[2]);

    for pass in 0..niter {
        moved.fill(-1);
        queues[0].rpqReset();
        queues[1].rpqReset();

        let mut mincutorder: idx_t = -1;
        let initcut = graph.mincut;
        let mut mincut = initcut;
        let mut nbnd = graph.nbnd;

        // use the swaps array in place of the traditional perm array to save memory
        irandArrayPermute(nbnd, &mut swaps, nbnd, 1, &mut ctrl.rng_state);
        for ii in 0..nbnd as usize {
            let i = bndind[swaps[ii] as usize] as usize;
            queues[0].rpqInsert(i as idx_t, (vwgt[i] - rinfo[i].edegrees[1]) as real_t);
            queues[1].rpqInsert(i as idx_t, (vwgt[i] - rinfo[i].edegrees[0]) as real_t);
        }

        let limit = if ctrl.compress != 0 { gk_min(5 * nbnd, 400) } else { gk_min(2 * nbnd, 300) };

        // Get into the FM loop
        mptr[0] = 0;
        let mut nmind: idx_t = 0;
        let mut mindiff = (pwgts[0] - pwgts[1]).abs();
        let mut to: usize = if pwgts[0] < pwgts[1] { 0 } else { 1 };
        let mut nswaps: idx_t = 0;
        while nswaps < nvtxs {
            let u = [queues[0].rpqSeeTopVal(), queues[1].rpqSeeTopVal()];
            if u[0] != -1 && u[1] != -1 {
                let g0 = vwgt[u[0] as usize] - rinfo[u[0] as usize].edegrees[1];
                let g1 = vwgt[u[1] as usize] - rinfo[u[1] as usize].edegrees[0];

                to = if g0 > g1 {
                    0
                } else if g0 < g1 {
                    1
                } else {
                    (pass % 2) as usize
                };

                if pwgts[to] + vwgt[u[to] as usize] > badmaxpwgt {
                    to = (to + 1) % 2;
                }
            } else if u[0] == -1 && u[1] == -1 {
                break;
            } else if u[0] != -1 && pwgts[0] + vwgt[u[0] as usize] <= badmaxpwgt {
                to = 0;
            } else if u[1] != -1 && pwgts[1] + vwgt[u[1] as usize] <= badmaxpwgt {
                to = 1;
            } else {
                break;
            }

            let other = (to + 1) % 2;

            let higain = queues[to].rpqGetTop();
            let h = higain as usize;
            if moved[h] == -1 {
                // Delete if it was in the separator originally
                queues[other].rpqDelete(higain);
            }

            // The following check is to ensure we break out if there is a possibility
            // of over-running the mind array.
            if nmind + xadj[h + 1] - xadj[h] >= 2 * nvtxs - 1 {
                break;
            }

            pwgts[2] -= vwgt[h] - rinfo[h].edegrees[other];

            let newdiff = (pwgts[to] + vwgt[h] - (pwgts[other] - rinfo[h].edegrees[other])).abs();
            if pwgts[2] < mincut || (pwgts[2] == mincut && newdiff < mindiff) {
                mincut = pwgts[2];
                mincutorder = nswaps;
                mindiff = newdiff;
            } else if nswaps - mincutorder > 2 * limit
                || (nswaps - mincutorder > limit && pwgts[2] as f64 > 1.10 * mincut as f64)
            {
                pwgts[2] += vwgt[h] - rinfo[h].edegrees[other];
                break; // No further improvement, break out
            }

            BNDDelete(&mut nbnd, bndind, bndptr, higain);
            pwgts[to] += vwgt[h];
            where_[h] = to as idx_t;
            moved[h] = nswaps;
            swaps[nswaps as usize] = higain;

            // Update the degrees of the affected nodes
            for j in xadj[h]..xadj[h + 1] {
                let k = adjncy[j as usize] as usize;
                if where_[k] == 2 {
                    // For the in-separator vertices modify their edegree[to]
                    let oldgain = vwgt[k] - rinfo[k].edegrees[to];
                    rinfo[k].edegrees[to] += vwgt[h];
                    if moved[k] == -1 || moved[k] == -(2 + other as idx_t) {
                        queues[other].rpqUpdate(k as idx_t, (oldgain - vwgt[h]) as real_t);
                    }
                } else if where_[k] == other as idx_t {
                    // This vertex is pulled into the separator
                    BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);

                    mind[nmind as usize] = k as idx_t; // Keep track for rollback
                    nmind += 1;
                    where_[k] = 2;
                    pwgts[other] -= vwgt[k];

                    rinfo[k].edegrees = [0, 0];
                    for jj in xadj[k]..xadj[k + 1] {
                        let kk = adjncy[jj as usize] as usize;
                        if where_[kk] != 2 {
                            rinfo[k].edegrees[where_[kk] as usize] += vwgt[kk];
                        } else {
                            let oldgain = vwgt[kk] - rinfo[kk].edegrees[other];
                            rinfo[kk].edegrees[other] -= vwgt[k];
                            if moved[kk] == -1 || moved[kk] == -(2 + to as idx_t) {
                                queues[to].rpqUpdate(kk as idx_t, (oldgain + vwgt[k]) as real_t);
                            }
                        }
                    }

                    // Insert the new vertex into the priority queue. Only one side!
                    if moved[k] == -1 {
                        queues[to].rpqInsert(k as idx_t, (vwgt[k] - rinfo[k].edegrees[other]) as real_t);
                        moved[k] = -(2 + to as idx_t);
                    }
                }
            }
            mptr[(nswaps + 1) as usize] = nmind;
            nswaps += 1;
        }

        // Roll back computation
        nswaps -= 1;
        while nswaps > mincutorder {
            let higain = swaps[nswaps as usize];
            let h = higain as usize;

            let to = where_[h] as usize;
            let other = (to + 1) % 2;
            pwgts[2] += vwgt[h];
            pwgts[to] -= vwgt[h];
            where_[h] = 2;
            BNDInsert(&mut nbnd, bndind, bndptr, higain);

            rinfo[h].edegrees = [0, 0];
            for j in xadj[h]..xadj[h + 1] {
                let k = adjncy[j as usize] as usize;
                if where_[k] == 2 {
                    rinfo[k].edegrees[to] -= vwgt[h];
                } else {
                    rinfo[h].edegrees[where_[k] as usize] += vwgt[k];
                }
            }

            // Push nodes out of the separator
            for j in mptr[nswaps as usize]..mptr[(nswaps + 1) as usize] {
                let k = mind[j as usize] as usize;
                where_[k] = other as idx_t;
                pwgts[other] += vwgt[k];
                pwgts[2] -= vwgt[k];
                BNDDelete(&mut nbnd, bndind, bndptr, k as idx_t);
                for jj in xadj[k]..xadj[k + 1] {
                    let kk = adjncy[jj as usize] as usize;
                    if where_[kk] == 2 {
                        rinfo[kk].edegrees[other] += vwgt[k];
                    }
                }
            }
            nswaps -= 1;
        }

        graph.mincut = mincut;
        graph.nbnd = nbnd;

        if mincutorder == -1 || mincut >= initcut {
            break;
        }
    }
}

/// This function performs a node-based FM refinement.
/// Each refinement iteration is split into two sub-iterations.
/// In each sub-iteration only moves to one of the left/right partitions
/// is allowed; hence, it is one-sided.
pub fn FM_2WayNodeRefine1Sided(ctrl: &mut ctrl_t, graph: &mut graph_t, niter: idx_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let adjncy = &graph.adjncy;
    let vwgt = &graph.vwgt;
    let bndind = &mut graph.bndind;
    let bndptr = &mut graph.bndptr;
    let where_ = &mut graph.where_;
    let pwgts = &mut graph.pwgts;
    let rinfo = &mut graph.nrinfo;

    let mut queue = rpq_t::rpqCreate(n);

    let mut swaps = vec![0 as idx_t; n];
    let mut mptr = vec![0 as idx_t; n + 1];
    let mut mind = vec![0 as idx_t; 2 * n];

    let mult: real_t = (0.5 * ctrl.ubfactors[0] as f64) as real_t;
    let badmaxpwgt = bad_max(mult, pwgts[0] + pwgts[1] + pwgts[2]);

    let mut to: usize = if pwgts[0] < pwgts[1] { 1 } else { 0 };
    for pass in 0..2 * niter {
        // the 2*niter is for the two sides
        let other = to;
        to = (to + 1) % 2;

        queue.rpqReset();

        let mut mincutorder: idx_t = -1;
        let initcut = graph.mincut;
        let mut mincut = initcut;
        let mut nbnd = graph.nbnd;

        // use the swaps array in place of the traditional perm array to save memory
        irandArrayPermute(nbnd, &mut swaps, nbnd, 1, &mut ctrl.rng_state);
        for ii in 0..nbnd as usize {
            let i = bndind[swaps[ii] as usize] as usize;
            queue.rpqInsert(i as idx_t, (vwgt[i] - rinfo[i].edegrees[other]) as real_t);
        }

        let limit = if ctrl.compress != 0 { gk_min(5 * nbnd, 500) } else { gk_min(3 * nbnd, 300) };

        // Get into the FM loop
        mptr[0] = 0;
        let mut nmind: idx_t = 0;
        let mut mindiff = (pwgts[0] - pwgts[1]).abs();
        let mut nswaps: idx_t = 0;
        while nswaps < nvtxs {
            let higain = queue.rpqGetTop();
            if higain == -1 {
                break;
            }
            let h = higain as usize;

            // The following check is to ensure we break out if there is a possibility
            // of over-running the mind array.
            if nmind + xadj[h + 1] - xadj[h] >= 2 * nvtxs - 1 {
                break;
            }

            if pwgts[to] + vwgt[h] > badmaxpwgt {
                break; // No point going any further. Balance will be bad
            }

            pwgts[2] -= vwgt[h] - rinfo[h].edegrees[other];

            let newdiff = (pwgts[to] + vwgt[h] - (pwgts[other] - rinfo[h].edegrees[other])).abs();
            if pwgts[2] < mincut || (pwgts[2] == mincut && newdiff < mindiff) {
                mincut = pwgts[2];
                mincutorder = nswaps;
                mindiff = newdiff;
            } else if nswaps - mincutorder > 3 * limit
                || (nswaps - mincutorder > limit && pwgts[2] as f64 > 1.10 * mincut as f64)
            {
                pwgts[2] += vwgt[h] - rinfo[h].edegrees[other];
                break; // No further improvement, break out
            }

            BNDDelete(&mut nbnd, bndind, bndptr, higain);
            pwgts[to] += vwgt[h];
            where_[h] = to as idx_t;
            swaps[nswaps as usize] = higain;

            // Update the degrees of the affected nodes
            for j in xadj[h]..xadj[h + 1] {
                let k = adjncy[j as usize] as usize;

                if where_[k] == 2 {
                    // For the in-separator vertices modify their edegree[to]
                    rinfo[k].edegrees[to] += vwgt[h];
                } else if where_[k] == other as idx_t {
                    // This vertex is pulled into the separator
                    BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);

                    mind[nmind as usize] = k as idx_t; // Keep track for rollback
                    nmind += 1;
                    where_[k] = 2;
                    pwgts[other] -= vwgt[k];

                    rinfo[k].edegrees = [0, 0];
                    for jj in xadj[k]..xadj[k + 1] {
                        let kk = adjncy[jj as usize] as usize;
                        if where_[kk] != 2 {
                            rinfo[k].edegrees[where_[kk] as usize] += vwgt[kk];
                        } else {
                            rinfo[kk].edegrees[other] -= vwgt[k];

                            // Since the moves are one-sided this vertex has not been moved yet
                            queue.rpqUpdate(kk as idx_t, (vwgt[kk] - rinfo[kk].edegrees[other]) as real_t);
                        }
                    }

                    // Insert the new vertex into the priority queue. Safe due to one-sided moves
                    queue.rpqInsert(k as idx_t, (vwgt[k] - rinfo[k].edegrees[other]) as real_t);
                }
            }
            mptr[(nswaps + 1) as usize] = nmind;
            nswaps += 1;
        }

        // Roll back computation
        nswaps -= 1;
        while nswaps > mincutorder {
            let higain = swaps[nswaps as usize];
            let h = higain as usize;

            pwgts[2] += vwgt[h];
            pwgts[to] -= vwgt[h];
            where_[h] = 2;
            BNDInsert(&mut nbnd, bndind, bndptr, higain);

            rinfo[h].edegrees = [0, 0];
            for j in xadj[h]..xadj[h + 1] {
                let k = adjncy[j as usize] as usize;
                if where_[k] == 2 {
                    rinfo[k].edegrees[to] -= vwgt[h];
                } else {
                    rinfo[h].edegrees[where_[k] as usize] += vwgt[k];
                }
            }

            // Push nodes out of the separator
            for j in mptr[nswaps as usize]..mptr[(nswaps + 1) as usize] {
                let k = mind[j as usize] as usize;
                where_[k] = other as idx_t;
                pwgts[other] += vwgt[k];
                pwgts[2] -= vwgt[k];
                BNDDelete(&mut nbnd, bndind, bndptr, k as idx_t);
                for jj in xadj[k]..xadj[k + 1] {
                    let kk = adjncy[jj as usize] as usize;
                    if where_[kk] == 2 {
                        rinfo[kk].edegrees[other] += vwgt[k];
                    }
                }
            }
            nswaps -= 1;
        }

        graph.mincut = mincut;
        graph.nbnd = nbnd;

        if pass % 2 == 1 && (mincutorder == -1 || mincut >= initcut) {
            break;
        }
    }
}

/// This function balances the left/right partitions of a separator tri-section
pub fn FM_2WayNodeBalance(ctrl: &mut ctrl_t, graph: &mut graph_t) {
    let nvtxs = graph.nvtxs;
    let n = nvtxs as usize;
    let xadj = &graph.xadj;
    let adjncy = &graph.adjncy;
    let vwgt = &graph.vwgt;
    let bndind = &mut graph.bndind;
    let bndptr = &mut graph.bndptr;
    let where_ = &mut graph.where_;
    let pwgts = &mut graph.pwgts;
    let rinfo = &mut graph.nrinfo;

    let mult: real_t = (0.5 * ctrl.ubfactors[0] as f64) as real_t;

    let mut badmaxpwgt = bad_max(mult, pwgts[0] + pwgts[1]);
    if gk_max(pwgts[0], pwgts[1]) < badmaxpwgt {
        return;
    }
    if (pwgts[0] - pwgts[1]).abs() < 3 * graph.tvwgt[0] / nvtxs {
        return;
    }

    let to: usize = if pwgts[0] < pwgts[1] { 0 } else { 1 };
    let other = (to + 1) % 2;

    let mut queue = rpq_t::rpqCreate(n);

    let mut perm = vec![0 as idx_t; n];
    let mut moved = vec![-1 as idx_t; n];

    let mut nbnd = graph.nbnd;
    irandArrayPermute(nbnd, &mut perm, nbnd, 1, &mut ctrl.rng_state);
    for ii in 0..nbnd as usize {
        let i = bndind[perm[ii] as usize] as usize;
        queue.rpqInsert(i as idx_t, (vwgt[i] - rinfo[i].edegrees[other]) as real_t);
    }

    // Get into the FM loop
    for _nswaps in 0..nvtxs {
        let higain = queue.rpqGetTop();
        if higain == -1 {
            break;
        }
        let h = higain as usize;

        moved[h] = 1;

        let gain = vwgt[h] - rinfo[h].edegrees[other];
        badmaxpwgt = bad_max(mult, pwgts[0] + pwgts[1]);

        // break if other is now underwight
        if pwgts[to] > pwgts[other] {
            break;
        }

        // break if balance is achieved and no +ve or zero gain
        if gain < 0 && pwgts[other] < badmaxpwgt {
            break;
        }

        // skip this vertex if it will violate balance on the other side
        if pwgts[to] + vwgt[h] > badmaxpwgt {
            continue;
        }

        pwgts[2] -= gain;

        BNDDelete(&mut nbnd, bndind, bndptr, higain);
        pwgts[to] += vwgt[h];
        where_[h] = to as idx_t;

        // Update the degrees of the affected nodes
        for j in xadj[h]..xadj[h + 1] {
            let k = adjncy[j as usize] as usize;
            if where_[k] == 2 {
                // For the in-separator vertices modify their edegree[to]
                rinfo[k].edegrees[to] += vwgt[h];
            } else if where_[k] == other as idx_t {
                // This vertex is pulled into the separator
                BNDInsert(&mut nbnd, bndind, bndptr, k as idx_t);

                where_[k] = 2;
                pwgts[other] -= vwgt[k];

                rinfo[k].edegrees = [0, 0];
                for jj in xadj[k]..xadj[k + 1] {
                    let kk = adjncy[jj as usize] as usize;
                    if where_[kk] != 2 {
                        rinfo[k].edegrees[where_[kk] as usize] += vwgt[kk];
                    } else {
                        let oldgain = vwgt[kk] - rinfo[kk].edegrees[other];
                        rinfo[kk].edegrees[other] -= vwgt[k];

                        if moved[kk] == -1 {
                            queue.rpqUpdate(kk as idx_t, (oldgain + vwgt[k]) as real_t);
                        }
                    }
                }

                // Insert the new vertex into the priority queue
                queue.rpqInsert(k as idx_t, (vwgt[k] - rinfo[k].edegrees[other]) as real_t);
            }
        }
    }

    graph.mincut = pwgts[2];
    graph.nbnd = nbnd;
}
