//! Port of `extern/rcm/rcm.cpp`, `extern/rcm/rcm.h`: Reverse Cuthill-McKee
//! ordering from SPARSEPAK (MIT licence). The 1-based indexing of the
//! original is kept, so that the code follows the C statement by statement.
//! The diagnostic prints (HIGHS_ORDERING_PRINT) are not ported.
use crate::util::highs_int::HighsInt;

const offset: HighsInt = 1;

macro_rules! u {
    ($e:expr) => {
        ($e) as usize
    };
}

/// Computes the degrees of the nodes in the connected component.
fn Highs_rcm_degree(
    root: HighsInt,
    _adj_num: HighsInt,
    adj_row: &[HighsInt],
    adj: &[HighsInt],
    mask: &[HighsInt],
    deg: &mut [HighsInt],
    iccsze: &mut HighsInt,
    ls: &mut [HighsInt],
    node_num: HighsInt,
) {
    let mut mark = vec![1 as HighsInt; u!(node_num)];
    // The sign of mark is used to indicate the nodes that have been considered.
    ls[0] = root;
    mark[u!(root - 1)] = -1;
    let mut lvlend: HighsInt = 0;
    *iccsze = 1;
    // lbegin is the pointer to the beginning of the current level, and
    // lvlend points to the end of this level.
    loop {
        let lbegin = lvlend + 1;
        lvlend = *iccsze;
        // Find the degrees of nodes in the current level, and at the same
        // time, generate the next level.
        for i in lbegin..=lvlend {
            let node = ls[u!(i - 1)];
            let jstrt = adj_row[u!(node - 1)] + offset;
            let jstop = adj_row[u!(node)] - 1 + offset;
            let mut ideg: HighsInt = 0;
            for j in jstrt..=jstop {
                let nbr = adj[u!(j - 1)] + offset;
                if mask[u!(nbr - 1)] != 0 {
                    ideg += 1;
                    if 0 <= mark[u!(nbr - 1)] {
                        mark[u!(nbr - 1)] = -1;
                        *iccsze += 1;
                        ls[u!(*iccsze - 1)] = nbr;
                    }
                }
            }
            deg[u!(node - 1)] = ideg;
        }
        // Compute the current level width.
        let lvsize = *iccsze - lvlend;
        // If the current level width is nonzero, generate another level.
        if lvsize == 0 {
            break;
        }
    }
}

/// Reverses the elements of an I4VEC.
fn Highs_rcm_i4vec_reverse(n: HighsInt, a: &mut [HighsInt]) {
    for i in 0..u!(n / 2) {
        a.swap(i, u!(n) - 1 - i);
    }
}

/// Generates the connected level structure rooted at a given node.
fn Highs_rcm_level_set(
    root: HighsInt,
    _adj_num: HighsInt,
    adj_row: &[HighsInt],
    adj: &[HighsInt],
    mask: &mut [HighsInt],
    level_num: &mut HighsInt,
    level_row: &mut [HighsInt],
    level: &mut [HighsInt],
    _node_num: HighsInt,
) {
    mask[u!(root - 1)] = 0;
    level[0] = root;
    *level_num = 0;
    let mut lvlend: HighsInt = 0;
    let mut iccsze: HighsInt = 1;
    // lbegin is the pointer to the beginning of the current level, and
    // lvlend points to the end of this level.
    loop {
        let lbegin = lvlend + 1;
        lvlend = iccsze;
        *level_num += 1;
        level_row[u!(*level_num - 1)] = lbegin;
        // Generate the next level by finding all the masked neighbors of
        // nodes in the current level.
        for i in lbegin..=lvlend {
            let node = level[u!(i - 1)];
            let jstrt = adj_row[u!(node - 1)] + offset;
            let jstop = adj_row[u!(node)] - 1 + offset;
            for j in jstrt..=jstop {
                let nbr = adj[u!(j - 1)] + offset;
                if mask[u!(nbr - 1)] != 0 {
                    iccsze += 1;
                    level[u!(iccsze - 1)] = nbr;
                    mask[u!(nbr - 1)] = 0;
                }
            }
        }
        // Compute the current level width (the number of nodes encountered.)
        // If it is positive, generate the next level.
        let lvsize = iccsze - lvlend;
        if lvsize <= 0 {
            break;
        }
    }
    level_row[u!(*level_num)] = lvlend + 1;
    // Reset MASK to 1 for the nodes in the level structure.
    for i in 0..u!(iccsze) {
        mask[u!(level[i] - 1)] = 1;
    }
}

/// Renumbers a connected component by the reverse Cuthill McKee algorithm.
fn Highs_rcm(
    root: HighsInt,
    adj_num: HighsInt,
    adj_row: &[HighsInt],
    adj: &[HighsInt],
    mask: &mut [HighsInt],
    perm: &mut [HighsInt],
    iccsze: &mut HighsInt,
    node_num: HighsInt,
) -> HighsInt {
    // Make sure NODE_NUM is legal.
    if node_num < 1 {
        return 1;
    }
    // Make sure ROOT is legal.
    if root < 1 || node_num < root {
        return 1;
    }
    // Find the degrees of the nodes in the component specified by MASK and ROOT.
    let mut deg = vec![0 as HighsInt; u!(node_num)];
    Highs_rcm_degree(root, adj_num, adj_row, adj, mask, &mut deg, iccsze, perm, node_num);
    // Make sure ICCSZE is legal.
    if *iccsze < 1 {
        return 1;
    }
    // Set the mask value for the root.
    mask[u!(root - 1)] = 0;
    // If the connected component is a singleton, there is no ordering necessary.
    if *iccsze == 1 {
        return 0;
    }
    // Carry out the reordering.
    //
    // LBEGIN and LVLEND point to the beginning and the end of the current level.
    // LPERM points to the end of the current permutation.
    let mut lvlend: HighsInt = 0;
    let mut lnbr: HighsInt = 1;
    while lvlend < lnbr {
        let lbegin = lvlend + 1;
        lvlend = lnbr;
        for i in lbegin..=lvlend {
            // For each node in the current level...
            let node = perm[u!(i - 1)];
            let jstrt = adj_row[u!(node - 1)] + offset;
            let jstop = adj_row[u!(node)] - 1 + offset;
            // Find the unnumbered neighbors of NODE.
            // FNBR and LNBR point to the first and last neighbors
            // of the current node in PERM.
            let fnbr = lnbr + 1;
            for j in jstrt..=jstop {
                let nbr = adj[u!(j - 1)] + offset;
                if mask[u!(nbr - 1)] != 0 {
                    lnbr += 1;
                    mask[u!(nbr - 1)] = 0;
                    perm[u!(lnbr - 1)] = nbr;
                }
            }
            // If no neighbors, skip to next node in this level.
            if lnbr <= fnbr {
                continue;
            }
            // Sort the neighbors of NODE in increasing order by degree.
            // Linear insertion is used.
            let mut k = fnbr;
            while k < lnbr {
                let mut l = k;
                k += 1;
                let nbr = perm[u!(k - 1)];
                while fnbr < l {
                    let lperm = perm[u!(l - 1)];
                    if deg[u!(lperm - 1)] <= deg[u!(nbr - 1)] {
                        break;
                    }
                    perm[u!(l)] = lperm;
                    l -= 1;
                }
                perm[u!(l)] = nbr;
            }
        }
    }
    // We now have the Cuthill-McKee ordering.  Reverse it.
    Highs_rcm_i4vec_reverse(*iccsze, perm);
    0
}

/// Finds a pseudo-peripheral node.
fn Highs_rcm_root_find(
    root: &mut HighsInt,
    adj_num: HighsInt,
    adj_row: &[HighsInt],
    adj: &[HighsInt],
    mask: &mut [HighsInt],
    level_num: &mut HighsInt,
    level_row: &mut [HighsInt],
    level: &mut [HighsInt],
    node_num: HighsInt,
) {
    // Determine the level structure rooted at ROOT.
    Highs_rcm_level_set(*root, adj_num, adj_row, adj, mask, level_num, level_row, level, node_num);
    // Count the number of nodes in this level structure.
    let iccsze = level_row[u!(*level_num)] - 1;
    // Extreme case:
    //   A complete graph has a level set of only a single level.
    //   Every node is equally good (or bad).
    if *level_num == 1 {
        return;
    }
    // Extreme case:
    //   A "line graph" 0--0--0--0--0 has every node in its only level.
    //   By chance, we've stumbled on the ideal root.
    if *level_num == iccsze {
        return;
    }
    // Pick any node from the last level that has minimum degree
    // as the starting point to generate a new level set.
    loop {
        let mut mindeg = iccsze;
        let jstrt = level_row[u!(*level_num - 1)];
        *root = level[u!(jstrt - 1)];
        if jstrt < iccsze {
            for j in jstrt..=iccsze {
                let node = level[u!(j - 1)];
                let mut ndeg: HighsInt = 0;
                let kstrt = adj_row[u!(node - 1)] + offset;
                let kstop = adj_row[u!(node)] - 1 + offset;
                for k in kstrt..=kstop {
                    let nabor = adj[u!(k - 1)] + offset;
                    if 0 < mask[u!(nabor - 1)] {
                        ndeg += 1;
                    }
                }
                if ndeg < mindeg {
                    *root = node;
                    mindeg = ndeg;
                }
            }
        }
        // Generate the rooted level structure associated with this node.
        let mut level_num2: HighsInt = 0;
        Highs_rcm_level_set(*root, adj_num, adj_row, adj, mask, &mut level_num2, level_row, level, node_num);
        // If the number of levels did not increase, accept the new ROOT.
        if level_num2 <= *level_num {
            break;
        }
        *level_num = level_num2;
        // In the unlikely case that ROOT is one endpoint of a line graph,
        // we can exit now.
        if iccsze <= *level_num {
            break;
        }
    }
}

/// Computes the Reverse Cuthill-McKee ordering of a general graph, with
/// zero-based input and output. Returns 0 on success, 1 on an error.
pub fn Highs_genrcm(
    node_num: HighsInt,
    adj_num: HighsInt,
    adj_row: &[HighsInt],
    adj: &[HighsInt],
    perm: &mut [HighsInt],
) -> HighsInt {
    let mut level_row = vec![0 as HighsInt; u!(node_num + 1)];
    let mut mask = vec![1 as HighsInt; u!(node_num)];
    let mut iccsze: HighsInt = 0;
    let mut level_num: HighsInt = 0;

    let mut num: HighsInt = 1;
    for i in 0..node_num {
        // For each masked connected component...
        if mask[u!(i)] != 0 {
            let mut root = i + 1;
            // Find a pseudo-peripheral node ROOT.  The level structure found
            // by ROOT_FIND is stored starting at PERM(NUM).
            Highs_rcm_root_find(
                &mut root,
                adj_num,
                adj_row,
                adj,
                &mut mask,
                &mut level_num,
                &mut level_row,
                &mut perm[u!(num - 1)..],
                node_num,
            );
            // RCM orders the component using ROOT as the starting node.
            if Highs_rcm(root, adj_num, adj_row, adj, &mut mask, &mut perm[u!(num - 1)..], &mut iccsze, node_num) != 0 {
                return 1;
            }
            num += iccsze;
            // We can stop once every node is in one of the connected components.
            if node_num < num {
                break;
            }
        }
    }
    for i in 0..u!(node_num) {
        perm[i] -= offset;
    }
    0
}
