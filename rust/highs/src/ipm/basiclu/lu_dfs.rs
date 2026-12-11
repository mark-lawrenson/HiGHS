//! Port of `highs/ipm/basiclu/lu_dfs.c`.

use super::lu_def::*;

/// Depth first search in a graph from node i. Nodes reached are marked with M
/// and stored in xi[top-1], xi[top-2], ... in topological order. Return the new
/// top. If end is null, each neighbour list is terminated by a negative index.
pub fn lu_dfs(
    i: lu_int,
    begin: P<lu_int>,
    end: P<lu_int>,
    index: P<lu_int>,
    mut top: lu_int,
    mut xi: P<lu_int>,
    mut pstack: P<lu_int>,
    mut marked: P<lu_int>,
    M: lu_int,
) -> lu_int {
    if marked[i] == M {
        return top;
    }
    let mut depth: lu_int = 0;
    marked[i] = M;
    pstack[0] = i;
    xi[0] = begin[i];
    while depth >= 0 {
        let node = pstack[depth];
        let mut pos = xi[depth];
        let child;
        // Skip neighbours that have been reached already.
        if !end.is_null() {
            while pos < end[node] && marked[index[pos]] == M {
                pos += 1;
            }
            child = if pos < end[node] { index[pos] } else { -1 };
        } else {
            while index[pos] >= 0 && marked[index[pos]] == M {
                pos += 1;
            }
            child = index[pos];
        }
        if child >= 0 {
            // Descend into child; resume node after it later.
            xi[depth] = pos + 1;
            depth += 1;
            debug_assert!(depth < top);
            marked[child] = M;
            pstack[depth] = child;
            xi[depth] = begin[child];
        } else {
            // All neighbours of node done.
            depth -= 1;
            top -= 1;
            xi[top] = node;
        }
    }
    top
}
