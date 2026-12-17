//! Port of `extern/metis/libmetis/mmd.c`: multiple minimum external degree
//! (SPARSPAK's genmmd, by way of SMMS).
//!
//! The C shifts every array pointer down by one and indexes from 1. Here the
//! caller passes arrays that are already 1-based: element 0 is unused, so
//! `xadj[i]` is the C's `xadj[i]` after `xadj--`. The gotos of the Fortran
//! become labelled loops and, in mmdupd, a small state machine with the same
//! labels.
use crate::ext::metis::gklib::gk_macros::gk_min;
use crate::ext::metis::metis::idx_t;

/// genmmd -- multiple minimum external degree.
/// Caution -- the adjacency vector adjncy will be destroyed.
pub fn genmmd(
    neqns: idx_t,
    xadj: &mut [idx_t],
    adjncy: &mut [idx_t],
    invp: &mut [idx_t],
    perm: &mut [idx_t],
    delta: idx_t,
    head: &mut [idx_t],
    qsize: &mut [idx_t],
    list: &mut [idx_t],
    marker: &mut [idx_t],
    maxint: idx_t,
    ncsub: &mut idx_t,
) {
    if neqns <= 0 {
        return;
    }

    // initialization for the minimum degree algorithm
    *ncsub = 0;
    mmdint(neqns, xadj, head, invp, perm, qsize, list, marker);

    // 'num' counts the number of ordered nodes plus 1
    let mut num: idx_t = 1;

    // eliminate all isolated nodes
    let mut nextmd = head[1];
    while nextmd > 0 {
        let mdeg_node = nextmd;
        nextmd = invp[mdeg_node as usize];
        marker[mdeg_node as usize] = maxint;
        invp[mdeg_node as usize] = -num;
        num += 1;
    }

    'n1000: {
        // search for node of the minimum degree. 'mdeg' is the current
        // minimum degree; 'tag' is used to facilitate marking nodes.
        if num > neqns {
            break 'n1000;
        }
        let mut tag: idx_t = 1;
        head[1] = 0;
        let mut mdeg: idx_t = 2;

        // infinite loop here
        loop {
            while head[mdeg as usize] <= 0 {
                mdeg += 1;
            }

            // use value of 'delta' to set up 'mdlmt', which governs
            // when a degree update is to be performed.
            // the need for gk_min() was identified by jsf67
            let mdlmt = gk_min(neqns, mdeg + delta);
            let mut ehead: idx_t = 0;

            // n500
            'n900: loop {
                let mut mdeg_node = head[mdeg as usize];
                while mdeg_node <= 0 {
                    mdeg += 1;
                    if mdeg > mdlmt {
                        break 'n900;
                    }
                    mdeg_node = head[mdeg as usize];
                }

                // remove 'mdeg_node' from the degree structure
                let md = mdeg_node as usize;
                let nextmd = invp[md];
                head[mdeg as usize] = nextmd;
                if nextmd > 0 {
                    perm[nextmd as usize] = -mdeg;
                }
                invp[md] = -num;
                *ncsub += mdeg + qsize[md] - 2;
                if (num + qsize[md]) > neqns {
                    break 'n1000;
                }

                // eliminate 'mdeg_node' and perform quotient graph
                // transformation. reset 'tag' value if necessary.
                tag += 1;
                if tag >= maxint {
                    tag = 1;
                    for i in 1..=neqns as usize {
                        if marker[i] < maxint {
                            marker[i] = 0;
                        }
                    }
                }

                mmdelm(mdeg_node, xadj, adjncy, head, invp, perm, qsize, list, marker, maxint, tag);

                num += qsize[md];
                list[md] = ehead;
                ehead = mdeg_node;
                if delta < 0 {
                    break 'n900;
                }
            }

            // n900: update degrees of the nodes involved in the
            // minimum degree nodes elimination.
            if num > neqns {
                break 'n1000;
            }
            mmdupd(ehead, neqns, xadj, adjncy, delta, &mut mdeg, head, invp, perm, qsize, list, marker, maxint, &mut tag);
        }
    }

    // n1000
    mmdnum(neqns, perm, invp, qsize);
}

/// mmdelm -- multiple minimum degree elimination. Eliminates the node
/// mdeg_node of minimum degree from the adjacency structure, which is stored
/// in the quotient graph format, and transforms the quotient graph
/// representation of the elimination graph.
pub fn mmdelm(
    mdeg_node: idx_t,
    xadj: &[idx_t],
    adjncy: &mut [idx_t],
    head: &mut [idx_t],
    forward: &mut [idx_t],
    backward: &mut [idx_t],
    qsize: &mut [idx_t],
    list: &mut [idx_t],
    marker: &mut [idx_t],
    maxint: idx_t,
    tag: idx_t,
) {
    let x = |i: idx_t| xadj[i as usize];

    // find the reachable set of 'mdeg_node' and
    // place it in the data structure.
    marker[mdeg_node as usize] = tag;
    let istart = x(mdeg_node);
    let istop = x(mdeg_node + 1) - 1;

    // 'element' points to the beginning of the list of
    // eliminated nabors of 'mdeg_node', and 'rloc' gives the
    // storage location for the next reachable node.
    let mut element: idx_t = 0;
    let mut rloc = istart;
    let mut rlmt = istop;
    let mut i = istart;
    while i <= istop {
        let nabor = adjncy[i as usize];
        if nabor == 0 {
            break;
        }
        if marker[nabor as usize] < tag {
            marker[nabor as usize] = tag;
            if forward[nabor as usize] < 0 {
                list[nabor as usize] = element;
                element = nabor;
            } else {
                adjncy[rloc as usize] = nabor;
                rloc += 1;
            }
        }
        i += 1;
    }

    // merge with reachable nodes from generalized elements.
    while element > 0 {
        adjncy[rlmt as usize] = -element;
        let mut link = element;
        // n400
        loop {
            let jstart = x(link);
            let jstop = x(link + 1) - 1;
            let mut restart = false;
            let mut j = jstart;
            while j <= jstop {
                let node = adjncy[j as usize];
                link = -node;
                if node < 0 {
                    restart = true;
                    break;
                }
                if node == 0 {
                    break;
                }
                if marker[node as usize] < tag && forward[node as usize] >= 0 {
                    marker[node as usize] = tag;
                    // use storage from eliminated nodes if necessary.
                    while rloc >= rlmt {
                        link = -adjncy[rlmt as usize];
                        rloc = x(link);
                        rlmt = x(link + 1) - 1;
                    }
                    adjncy[rloc as usize] = node;
                    rloc += 1;
                }
                j += 1;
            }
            if !restart {
                break;
            }
        }
        element = list[element as usize];
    }
    if rloc <= rlmt {
        adjncy[rloc as usize] = 0;
    }

    // for each node in the reachable set, do the following.
    let mut link = mdeg_node;
    // n1100
    'n1100: loop {
        let istart = x(link);
        let istop = x(link + 1) - 1;
        let mut i = istart;
        while i <= istop {
            let rnode = adjncy[i as usize];
            link = -rnode;
            if rnode < 0 {
                continue 'n1100;
            }
            if rnode == 0 {
                return;
            }
            let r = rnode as usize;

            // 'rnode' is in the degree list structure.
            let pvnode = backward[r];
            if pvnode != 0 && pvnode != -maxint {
                // then remove 'rnode' from the structure.
                let nxnode = forward[r];
                if nxnode > 0 {
                    backward[nxnode as usize] = pvnode;
                }
                if pvnode > 0 {
                    forward[pvnode as usize] = nxnode;
                }
                let npv = -pvnode;
                if pvnode < 0 {
                    head[npv as usize] = nxnode;
                }
            }

            // purge inactive quotient nabors of 'rnode'.
            let jstart = x(rnode);
            let jstop = x(rnode + 1) - 1;
            let mut xqnbr = jstart;
            let mut j = jstart;
            while j <= jstop {
                let nabor = adjncy[j as usize];
                if nabor == 0 {
                    break;
                }
                if marker[nabor as usize] < tag {
                    adjncy[xqnbr as usize] = nabor;
                    xqnbr += 1;
                }
                j += 1;
            }

            // no active nabor after the purging.
            let nqnbrs = xqnbr - jstart;
            if nqnbrs <= 0 {
                // merge 'rnode' with 'mdeg_node'.
                qsize[mdeg_node as usize] += qsize[r];
                qsize[r] = 0;
                marker[r] = maxint;
                forward[r] = -mdeg_node;
                backward[r] = -maxint;
            } else {
                // flag 'rnode' for degree update, and
                // add 'mdeg_node' as a nabor of 'rnode'.
                forward[r] = nqnbrs + 1;
                backward[r] = 0;
                adjncy[xqnbr as usize] = mdeg_node;
                xqnbr += 1;
                if xqnbr <= jstop {
                    adjncy[xqnbr as usize] = 0;
                }
            }
            i += 1;
        }
        return;
    }
}

/// mmdint -- mult minimum degree initialization
pub fn mmdint(
    neqns: idx_t,
    xadj: &[idx_t],
    head: &mut [idx_t],
    forward: &mut [idx_t],
    backward: &mut [idx_t],
    qsize: &mut [idx_t],
    list: &mut [idx_t],
    marker: &mut [idx_t],
) -> idx_t {
    for node in 1..=neqns as usize {
        head[node] = 0;
        qsize[node] = 1;
        marker[node] = 0;
        list[node] = 0;
    }

    // initialize the degree doubly linked lists.
    for node in 1..=neqns as usize {
        let ndeg = (xadj[node + 1] - xadj[node] + 1) as usize;
        let fnode = head[ndeg];
        forward[node] = fnode;
        head[ndeg] = node as idx_t;
        if fnode > 0 {
            backward[fnode as usize] = node as idx_t;
        }
        backward[node] = -(ndeg as idx_t);
    }
    0
}

/// mmdnum --- multi minimum degree numbering
pub fn mmdnum(neqns: idx_t, perm: &mut [idx_t], invp: &mut [idx_t], qsize: &[idx_t]) {
    let n = neqns as usize;
    for node in 1..=n {
        let nqsize = qsize[node];
        if nqsize <= 0 {
            perm[node] = invp[node];
        }
        if nqsize > 0 {
            perm[node] = -invp[node];
        }
    }

    // for each node which has been merged, do the following.
    for node in 1..=n {
        if perm[node] <= 0 {
            // trace the merged tree until one which has not
            // been merged, call it root.
            let mut father = node as idx_t;
            while perm[father as usize] <= 0 {
                father = -perm[father as usize];
            }

            // number node after root.
            let root = father;
            let num = perm[root as usize] + 1;
            invp[node] = -num;
            perm[root as usize] = num;

            // shorten the merged tree.
            father = node as idx_t;
            let mut nextf = -perm[father as usize];
            while nextf > 0 {
                perm[father as usize] = -root;
                father = nextf;
                nextf = -perm[father as usize];
            }
        }
    }

    // ready to compute perm.
    for node in 1..=n {
        let num = -invp[node];
        invp[node] = num;
        perm[num as usize] = node as idx_t;
    }
}

#[derive(Clone, Copy)]
enum L {
    N100,
    N900,
    N1500,
    N1600,
    N2100,
    N2200,
    N2300,
}

/// mmdupd ---- multiple minimum degree update. Updates the degrees of nodes
/// after a multiple elimination step.
pub fn mmdupd(
    ehead: idx_t,
    neqns: idx_t,
    xadj: &[idx_t],
    adjncy: &[idx_t],
    delta: idx_t,
    mdeg: &mut idx_t,
    head: &mut [idx_t],
    forward: &mut [idx_t],
    backward: &mut [idx_t],
    qsize: &mut [idx_t],
    list: &mut [idx_t],
    marker: &mut [idx_t],
    maxint: idx_t,
    tag: &mut idx_t,
) {
    let x = |i: idx_t| xadj[i as usize];
    let a = |i: idx_t| adjncy[i as usize];

    let mdeg0 = *mdeg + delta;
    let mut element = ehead;
    let (mut mtag, mut q2head, mut qxhead, mut deg0, mut deg): (idx_t, idx_t, idx_t, idx_t, idx_t) = (0, 0, 0, 0, 0);
    let (mut enode, mut iq2, mut link): (idx_t, idx_t, idx_t) = (0, 0, 0);

    let mut lab = L::N100;
    loop {
        match lab {
            L::N100 => {
                if element <= 0 {
                    return;
                }

                // for each of the newly formed element, do the following.
                // reset tag value if necessary.
                mtag = *tag + mdeg0;
                if mtag >= maxint {
                    *tag = 1;
                    for i in 1..=neqns as usize {
                        if marker[i] < maxint {
                            marker[i] = 0;
                        }
                    }
                    mtag = *tag + mdeg0;
                }

                // create two linked lists from nodes associated with 'element':
                // one with two nabors (q2head) in the adjacency structure, and the
                // other with more than two nabors (qxhead). also compute 'deg0',
                // number of nodes in this element.
                q2head = 0;
                qxhead = 0;
                deg0 = 0;
                link = element;
                // n400
                loop {
                    let istart = x(link);
                    let istop = x(link + 1) - 1;
                    let mut restart = false;
                    let mut i = istart;
                    while i <= istop {
                        let en = a(i);
                        link = -en;
                        if en < 0 {
                            restart = true;
                            break;
                        }
                        if en == 0 {
                            break;
                        }
                        let e = en as usize;
                        if qsize[e] != 0 {
                            deg0 += qsize[e];
                            marker[e] = mtag;

                            // 'enode' requires a degree update
                            if backward[e] == 0 {
                                // place either in qxhead or q2head list.
                                if forward[e] != 2 {
                                    list[e] = qxhead;
                                    qxhead = en;
                                } else {
                                    list[e] = q2head;
                                    q2head = en;
                                }
                            }
                        }
                        i += 1;
                    }
                    if !restart {
                        break;
                    }
                }

                // for each node in q2 list, do the following.
                enode = q2head;
                iq2 = 1;
                lab = L::N900;
            }
            L::N900 => {
                if enode <= 0 {
                    lab = L::N1500;
                    continue;
                }
                if backward[enode as usize] != 0 {
                    lab = L::N2200;
                    continue;
                }
                *tag += 1;
                deg = deg0;

                // identify the other adjacent element nabor.
                let istart = x(enode);
                let mut nabor = a(istart);
                if nabor == element {
                    nabor = a(istart + 1);
                }
                link = nabor;
                if forward[nabor as usize] >= 0 {
                    // nabor is uneliminated, increase degree count.
                    deg += qsize[nabor as usize];
                    lab = L::N2100;
                    continue;
                }

                // the nabor is eliminated. for each node in the 2nd element
                // do the following.
                // n1000
                loop {
                    let istart = x(link);
                    let istop = x(link + 1) - 1;
                    let mut restart = false;
                    let mut i = istart;
                    while i <= istop {
                        let node = a(i);
                        link = -node;
                        if node != enode {
                            if node < 0 {
                                restart = true;
                                break;
                            }
                            if node == 0 {
                                break;
                            }
                            let nd = node as usize;
                            if qsize[nd] != 0 {
                                if marker[nd] < *tag {
                                    // 'node' is not yet considered.
                                    marker[nd] = *tag;
                                    deg += qsize[nd];
                                } else if backward[nd] == 0 {
                                    if forward[nd] == 2 {
                                        // 'node' is indistinguishable from 'enode'.
                                        // merge them into a new supernode.
                                        qsize[enode as usize] += qsize[nd];
                                        qsize[nd] = 0;
                                        marker[nd] = maxint;
                                        forward[nd] = -enode;
                                        backward[nd] = -maxint;
                                    } else {
                                        // 'node' is outmacthed by 'enode'
                                        if backward[nd] == 0 {
                                            backward[nd] = -maxint;
                                        }
                                    }
                                }
                            }
                        }
                        i += 1;
                    }
                    if !restart {
                        break;
                    }
                }
                lab = L::N2100;
            }
            L::N1500 => {
                // for each 'enode' in the 'qx' list, do the following.
                enode = qxhead;
                iq2 = 0;
                lab = L::N1600;
            }
            L::N1600 => {
                if enode <= 0 {
                    lab = L::N2300;
                    continue;
                }
                if backward[enode as usize] != 0 {
                    lab = L::N2200;
                    continue;
                }
                *tag += 1;
                deg = deg0;

                // for each unmarked nabor of 'enode', do the following.
                let istart = x(enode);
                let istop = x(enode + 1) - 1;
                let mut i = istart;
                while i <= istop {
                    let nabor = a(i);
                    if nabor == 0 {
                        break;
                    }
                    if marker[nabor as usize] < *tag {
                        marker[nabor as usize] = *tag;
                        link = nabor;
                        if forward[nabor as usize] >= 0 {
                            // if uneliminated, include it in deg count.
                            deg += qsize[nabor as usize];
                        } else {
                            // n1700: if eliminated, include unmarked nodes in this
                            // element into the degree count.
                            loop {
                                let jstart = x(link);
                                let jstop = x(link + 1) - 1;
                                let mut restart = false;
                                let mut j = jstart;
                                while j <= jstop {
                                    let node = a(j);
                                    link = -node;
                                    if node < 0 {
                                        restart = true;
                                        break;
                                    }
                                    if node == 0 {
                                        break;
                                    }
                                    if marker[node as usize] < *tag {
                                        marker[node as usize] = *tag;
                                        deg += qsize[node as usize];
                                    }
                                    j += 1;
                                }
                                if !restart {
                                    break;
                                }
                            }
                        }
                    }
                    i += 1;
                }
                lab = L::N2100;
            }
            L::N2100 => {
                // update external degree of 'enode' in degree structure,
                // and '*mdeg' if necessary.
                let e = enode as usize;
                deg = deg - qsize[e] + 1;
                let fnode = head[deg as usize];
                forward[e] = fnode;
                backward[e] = -deg;
                if fnode > 0 {
                    backward[fnode as usize] = enode;
                }
                head[deg as usize] = enode;
                if deg < *mdeg {
                    *mdeg = deg;
                }
                lab = L::N2200;
            }
            L::N2200 => {
                // get next enode in current element.
                enode = list[enode as usize];
                lab = if iq2 == 1 { L::N900 } else { L::N1600 };
            }
            L::N2300 => {
                // get next element in the list.
                *tag = mtag;
                element = list[element as usize];
                lab = L::N100;
            }
        }
    }
}
