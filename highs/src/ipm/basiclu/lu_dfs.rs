//! Port of `highs/ipm/basiclu/lu_dfs.c`.

use super::lu_def::*;

/// Depth first search in a graph from node i. Nodes reached are marked with M
/// and stored in xi[top-1], xi[top-2], ... in topological order. Return the new
/// top. If end is null, each neighbour list is terminated by a negative index.
pub fn lu_dfs(
    i: lu_int,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    index: View<'_, lu_int>,
    mut top: lu_int,
    xi: View<'_, lu_int>,
    pstack: View<'_, lu_int>,
    marked: View<'_, lu_int>,
    M: lu_int,
) -> lu_int {
    if marked.get(i) == M {
        return top;
    }
    let mut depth: lu_int = 0;
    marked.set(i, M);
    pstack.set(0, i);
    xi.set(0, begin.get(i));
    while depth >= 0 {
        let node = pstack.get(depth);
        let mut pos = xi.get(depth);
        let child;
        // Skip neighbours that have been reached already.
        if !end.is_missing() {
            while pos < end.get(node) && marked.get(index.get(pos)) == M {
                pos += 1;
            }
            child = if pos < end.get(node) { index.get(pos) } else { -1 };
        } else {
            while index.get(pos) >= 0 && marked.get(index.get(pos)) == M {
                pos += 1;
            }
            child = index.get(pos);
        }
        if child >= 0 {
            // Descend into child; resume node after it later.
            xi.set(depth, pos + 1);
            depth += 1;
            debug_assert!(depth < top);
            marked.set(child, M);
            pstack.set(depth, child);
            xi.set(depth, begin.get(child));
        } else {
            // All neighbours of node done.
            depth -= 1;
            top -= 1;
            xi.set(top, node);
        }
    }
    top
}
