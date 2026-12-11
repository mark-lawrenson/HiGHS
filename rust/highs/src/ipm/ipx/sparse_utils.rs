//! Port of `highs/ipm/ipx/sparse_utils.cc`, `highs/ipm/ipx/sparse_utils.h`.

use super::ipx_internal::*;

/// `DepthFirstSearch`: depth first search in the graph of a sparse matrix
/// from istart, skipping nodes marked with marker. The nodes reached are put
/// in istack[newtop..top] in topological order and marked; returns newtop.
/// colmap maps node i to the column holding its neighbours (none if < 0);
/// without it node i's neighbours are column i.
#[allow(clippy::too_many_arguments)]
pub fn depth_first_search(
    istart: Int,
    Ap: &[Int],
    Ai: &[Int],
    colmap: Option<&[Int]>,
    mut top: Int,
    istack: &mut [Int],
    marked: &mut [Int],
    marker: Int,
    work: &mut [Int],
) -> Int {
    debug_assert!(marked[istart as usize] != marker);
    let neighbours = |i: Int| -> (Int, Int) {
        let j = match colmap {
            Some(c) => c[i as usize],
            None => i,
        };
        if j < 0 { (0, 0) } else { (Ap[j as usize], Ap[j as usize + 1]) }
    };
    let mut depth: Int = 0;
    marked[istart as usize] = marker;
    work[0] = istart;
    istack[0] = neighbours(istart).0;
    while depth >= 0 {
        let node = work[depth as usize];
        let end = neighbours(node).1;
        let mut pos = istack[depth as usize];
        while pos < end && marked[Ai[pos as usize] as usize] == marker {
            pos += 1;
        }
        if pos < end {
            let child = Ai[pos as usize];
            istack[depth as usize] = pos + 1;
            depth += 1;
            debug_assert!(depth < top);
            marked[child as usize] = marker;
            work[depth as usize] = child;
            istack[depth as usize] = neighbours(child).0;
        } else {
            depth -= 1;
            top -= 1;
            istack[top as usize] = node;
        }
    }
    top
}

/// `AugmentingPath`: searches for an augmenting path in the bipartite graph
/// of A starting at column jstart and, if found, updates the matching jmatch
/// (row -> column, -1 if unmatched).
#[allow(clippy::too_many_arguments)]
pub fn augmenting_path(
    jstart: Int,
    Ap: &[Int],
    Ai: &[Int],
    jmatch: &mut [Int],
    cheap: &mut [Int],
    marked: &mut [Int],
    work: &mut [Int],
    work2: &mut [Int],
    work3: &mut [Int],
) -> bool {
    let col_stack = work2;
    let pos_stack = work3;
    let row_stack = work;

    let take_free_row = |c: Int, cheap: &mut [Int], jmatch: &[Int]| -> Int {
        let mut p = cheap[c as usize];
        let end = Ap[c as usize + 1];
        while p < end && jmatch[Ai[p as usize] as usize] != -1 {
            p += 1;
        }
        if p == end {
            cheap[c as usize] = end;
            return -1;
        }
        cheap[c as usize] = p + 1;
        Ai[p as usize]
    };

    let mut depth: Int = 0;
    debug_assert!(marked[jstart as usize] != jstart);
    marked[jstart as usize] = jstart;
    col_stack[0] = jstart;
    pos_stack[0] = Ap[jstart as usize];
    let mut free_row = take_free_row(jstart, cheap, jmatch);

    while free_row < 0 && depth >= 0 {
        let c = col_stack[depth as usize];
        let end = Ap[c as usize + 1];
        let mut p = pos_stack[depth as usize];
        let mut next_col: Int = -1;
        while p < end {
            let partner = jmatch[Ai[p as usize] as usize];
            if partner >= 0 && marked[partner as usize] != jstart {
                next_col = partner;
                break;
            }
            p += 1;
        }
        if next_col < 0 {
            depth -= 1;
            continue;
        }
        row_stack[depth as usize] = Ai[p as usize];
        pos_stack[depth as usize] = p + 1;
        depth += 1;
        marked[next_col as usize] = jstart;
        col_stack[depth as usize] = next_col;
        pos_stack[depth as usize] = Ap[next_col as usize];
        free_row = take_free_row(next_col, cheap, jmatch);
    }
    if free_row < 0 {
        return false;
    }
    jmatch[free_row as usize] = col_stack[depth as usize];
    let mut d = depth - 1;
    while d >= 0 {
        jmatch[row_stack[d as usize] as usize] = col_stack[d as usize];
        d -= 1;
    }
    true
}
